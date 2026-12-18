"""Validate component mutations and submit them through the settlement protocol."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections.abc import Callable, Collection, Generator, Mapping
from contextlib import contextmanager
from functools import cache
from typing import Any

from fastapi import APIRouter, Request, Response
from jsonschema import Draft202012Validator
from jsonschema.protocols import Validator

from dfo_apis.datasets.serving.builds import keeping
from dfo_apis.datasets.serving.builds.component_retention import (
    ComponentWithdrawn,
    ReservationCancelled,
)
from dfo_apis.presentation.components.write import (
    Edit,
    EditConflict,
    IntentAbandoned,
    PageItem,
    replay_component_write,
    write_component,
)
from dfo_apis.presentation.store.v2_component_reads import (
    ComponentRevision,
    OwnerKind,
    component_revision,
)
from dfo_apis.presentation.store.v2_components import LegacyOutOfDate, Owner, SubjectInactive
from dfo_apis.stores.artifacts.named import NamedCopies
from dfo_apis.stores.database import v2_versions
from dfo_apis.stores.database.component_counts import CountRefused
from dfo_apis.stores.database.pinned_map import pinned_version_under
from dfo_apis.stores.database.store import DatasetStore, Transaction
from dfo_apis.v2.caching import CacheClass
from dfo_apis.v2.callers import V2Caller, component_caller
from dfo_apis.v2.checks import json_body
from dfo_apis.v2.component_render import LegacyFrames, version_rows
from dfo_apis.v2.components import (
    _get,
    _missing,
    _owner,
    _owns,
    _run_read,
    component_href,
    validator_cache_control,
)
from dfo_apis.v2.contract import document
from dfo_apis.v2.known import dataset_unknown
from dfo_apis.v2.limits.admission import Admission
from dfo_apis.v2.limits.ledger import (
    WRITE_CLASS,
    Window,
    component_count_keys,
    component_count_problem,
)
from dfo_apis.v2.problems import ProblemError
from dfo_apis.v2.runtime import DatasetsRuntime
from dfo_apis.v2.versions import available_version, rebuild_request, version_problem

_COMPONENT_ID = re.compile(r"comp_[0-9A-HJKMNP-TV-Z]{26}")
_CONFLICT_DETAIL = "The component changed since you read it. Read it again, then send the change."


@cache
def _schema(name: str) -> Validator:
    return Draft202012Validator(
        {"$ref": f"#/components/schemas/{name}", "components": document()["components"]}
    )


def _validate(payload: object, schema: str) -> dict[str, Any]:
    errors = _schema(schema).iter_errors(payload)
    if error := next(iter(errors), None):
        path = "/".join(str(key).replace("~", "~0").replace("/", "~1") for key in error.path)
        raise ProblemError(
            "request_invalid",
            detail="The component request does not match the contract.",
            pointer=f"/{path}" if path else "",
        )
    assert isinstance(payload, dict)
    for key in ("title", "text"):
        value = payload.get(key)
        multiline = "\t\r\n" if key == "text" else ""
        if isinstance(value, str) and any(
            char not in multiline and unicodedata.category(char) in {"Cc", "Cs"} for char in value
        ):
            raise ProblemError(
                "request_invalid",
                detail="Use text without control characters here.",
                pointer=f"/{key}",
            )
    return payload


def _request_key(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _actor(caller: V2Caller) -> str:
    identity = _owner(caller)
    return f"{identity[0]}:{identity[1]}" if identity else f"mcp:{caller.key}"


def _required_owner(caller: V2Caller) -> None:
    if _owner(caller) is None:
        raise ProblemError("forbidden", detail="A component owner token is required.")


def _writer(request: Request, runtime: DatasetsRuntime) -> V2Caller:
    return component_caller(request, principals=runtime.principals, caller=runtime.settings.caller)


def _admission(runtime: DatasetsRuntime) -> Admission:
    return Admission(
        caller_of=lambda request: _writer(request, runtime),
        address_of=runtime.address_of,
        buckets=runtime.buckets,
        ledger=runtime.ledger,
    )


def _copies(runtime: DatasetsRuntime) -> NamedCopies:
    copies = runtime.build_services.copies
    if copies is None:
        raise ProblemError("service_unavailable", detail="The keep store is unavailable.")
    return copies


def _listed(caller: V2Caller, body: Mapping[str, Any]) -> None:
    if "listed" in body and not (caller.token and caller.may("listed")):
        raise ProblemError("forbidden", detail="The listed scope is required.", pointer="/listed")


def _source(
    runtime: DatasetsRuntime, body: dict[str, Any]
) -> tuple[str | None, str | None, str | None]:
    source = body.get("source")
    if source is None:
        return None, None, None
    dataset, fixed = source["dataset"], source.get("version")
    with runtime.store.transaction() as tx:
        mapping = v2_versions.get_id_mapping(tx, dataset)
        if fixed is not None:
            known = v2_versions.get_version(tx, fixed)
            if known is None or known.dataset_id != dataset:
                pinned = pinned_version_under(tx, dataset, fixed)
                if pinned is not None:
                    dataset, fixed = pinned.dataset_id, pinned.new_version
                elif mapping is not None:
                    dataset = mapping.new_id
            drawn = fixed
        else:
            dataset = mapping.new_id if mapping is not None else dataset
            head = v2_versions.get_head(tx, dataset)
            if head is None or head.dataset.latest_version is None:
                raise dataset_unknown(dataset)
            drawn = head.dataset.latest_version
        version = available_version(tx, dataset_id=dataset, version_id=drawn)
    body["source"] = {"dataset": dataset} | ({"version": fixed} if fixed is not None else {})
    if body["kind"] in {"line", "bar", "table", "key_number"} and not version_rows(
        runtime, version, kind=body["kind"], select=body.get("select", {})
    ):
        raise ProblemError(
            "binding_invalid", detail="The component selection draws no values.", pointer="/select"
        )
    return dataset, fixed, version.version_id


def _items(
    tx: Transaction, caller: V2Caller, ids: list[str], *, component_id: str | None
) -> tuple[PageItem, ...]:
    items: list[PageItem] = []
    for item_id in ids:
        if item_id == component_id:
            raise ProblemError(
                "request_invalid", detail="A page cannot contain itself.", pointer="/items"
            )
        item = component_revision(tx, item_id)
        if item is None or item.withdrawn_at or not (item.public or _owns(caller, item)):
            raise ProblemError("not_found", detail="A page item is unavailable.", pointer="/items")
        items.append(PageItem(id=item_id))
    return tuple(items)


def _owner_model(owner: tuple[OwnerKind | None, str | None] | None) -> Owner | None:
    if owner is None:
        return None
    kind, subject = owner
    return Owner(kind=kind, subject=subject) if kind is not None and subject is not None else None


def _candidate(
    *,
    runtime: DatasetsRuntime,
    presentation: DatasetStore,
    caller: V2Caller,
    body: dict[str, Any],
    key: str,
    current: ComponentRevision | None = None,
    previous_items: tuple[PageItem, ...] | None = None,
) -> Edit:
    identity = (current.owner_kind, current.owner) if current else _owner(caller)
    owner = _owner_model(identity)
    kind = body["kind"]
    if (kind in {"note", "page"} and "source" in body) or (kind != "page" and "items" in body):
        raise ProblemError(
            "request_invalid", detail="The source or items do not belong to this component kind."
        )
    published = body.get("published", True)
    listed = body.pop("listed", False)
    if listed and not published:
        raise ProblemError(
            "request_invalid", detail="A listed component must be published.", pointer="/listed"
        )
    if not caller.token and not published:
        raise ProblemError(
            "request_invalid", detail="A component without an owner must be published."
        )
    dataset, fixed, drawn = _source(runtime, body)
    with presentation.transaction() as tx:
        items = (
            previous_items
            if previous_items is not None
            else _items(
                tx, caller, body.get("items", []), component_id=current.id if current else None
            )
        )
    kept = owner is not None and owner.kind != "guest"
    return Edit(
        actor_key=_actor(caller),
        dedup_key=key,
        component_id=current.id if current else None,
        base_seq=current.state_seq if current else 0,
        expected_owner=owner if current else None,
        owner=owner,
        address_key=caller.key if owner is None else None,
        editing_state=body,
        listed=listed,
        source_dataset=dataset,
        source_version=fixed,
        drawn_on=drawn,
        versions=(drawn,) if kept and drawn is not None else (),
        counts=component_count_keys(caller, cite=False),
        items=items,
    )


@contextmanager
def _write_errors(runtime: DatasetsRuntime) -> Generator[None]:
    try:
        yield
    except CountRefused as refused:
        raise component_count_problem(refused) from None
    except ComponentWithdrawn as exc:
        raise ProblemError("component_withdrawn", headers={"Cache-Tag": exc.component_id}) from None
    except keeping.VersionUnknown:
        raise ProblemError("dataset_unknown", detail="The source version is unavailable.") from None
    except (keeping.VersionExpired, keeping.VersionWithdrawn) as exc:
        with runtime.store.transaction() as tx:
            found = v2_versions.get_version(tx, exc.version_id)
            dataset = found.dataset_id if found else ""
            if refused := version_problem(
                tx, dataset_id=dataset, version_id=exc.version_id, version=found
            ):
                raise refused from None
        if isinstance(exc, keeping.VersionWithdrawn):
            raise ProblemError("version_withdrawn") from None
        raise ProblemError(
            "version_expired",
            detail="The source version expired.",
            next_requests=[rebuild_request(dataset, exc.version_id)] if dataset else [],
        ) from None
    except SubjectInactive:
        raise ProblemError("forbidden", detail="The component owner is no longer active.") from None
    except (keeping.KeepUnfinished, IntentAbandoned, ReservationCancelled):
        raise ProblemError(
            "service_unavailable", detail="The component change did not finish. Retry it."
        ) from None


def _plain_request(request: Request) -> Request:
    scope = dict(request.scope)
    scope["headers"] = [pair for pair in request.scope["headers"] if pair[0] != b"if-none-match"]
    return Request(scope)


def _plain(
    request: Request,
    *,
    store: DatasetStore,
    runtime: DatasetsRuntime,
    caller: V2Caller,
    component_id: str,
    window: Window,
    legacy_frames: Callable[[], LegacyFrames | None],
) -> Response:
    return _get(
        store=store,
        request=_plain_request(request),
        caller=caller,
        component_id=component_id,
        revision=None,
        expand=False,
        format_="json",
        window=window,
        runtime=runtime,
        legacy_frames=legacy_frames,
    )


def _success(
    response: Response, *, window: Window, status: int, component_id: str | None = None
) -> Response:
    response.status_code = status
    response.headers["Cache-Control"] = validator_cache_control(CacheClass.NO_STORE)
    response.headers.update(window.headers())
    if component_id is not None:
        response.headers["Location"] = component_href(component_id)
    return response


def _if_match(request: Request) -> str:
    values = request.headers.getlist("if-match")
    if not values:
        raise ProblemError(
            "precondition_required", detail="Send the component's strong ETag in If-Match."
        )
    return values[0] if len(values) == 1 else ""


def _conflict(component_id: str, current: str | None) -> ProblemError:
    return ProblemError(
        "edit_conflict",
        detail=_CONFLICT_DETAIL,
        headers={"ETag": current} if current else None,
        current=current,
        next_requests=[{"method": "GET", "href": component_href(component_id)}],
    )


def _existing(store: DatasetStore, component_id: str) -> ComponentRevision:
    if not _COMPONENT_ID.fullmatch(component_id):
        raise _missing()
    with store.transaction() as tx:
        component = component_revision(tx, component_id)
    if component is None:
        raise _missing()
    return component


def _authorized_edit(component: ComponentRevision, caller: V2Caller) -> None:
    if not _owns(caller, component):
        raise _missing()
    if component.withdrawn_at is not None:
        raise ProblemError("component_withdrawn", headers={"Cache-Tag": component.id})


def _check_origin(request: Request, origins: frozenset[str]) -> None:
    origin = request.headers.get("origin")
    if origin is not None and origin not in origins:
        raise ProblemError("forbidden", detail="This origin may not send this request.")


def _create(
    *,
    request: Request,
    runtime: DatasetsRuntime,
    presentation: DatasetStore,
    caller: V2Caller,
    payload: dict[str, Any],
    window: Window,
    legacy_frames: Callable[[], LegacyFrames | None],
) -> Response:
    if caller.token and not caller.may("components"):
        raise ProblemError("forbidden", detail="The components scope is required.")
    _listed(caller, payload)
    if payload.get("cite"):
        raise ProblemError("request_invalid", detail="Citations are unavailable.", pointer="/cite")
    body = {"published": True, **payload}
    for optional_flag in ("listed", "cite"):
        if body.get(optional_flag) is False:
            body.pop(optional_flag)
    key = _request_key(body)
    with _write_errors(runtime):
        previous = replay_component_write(
            presentation=presentation,
            datasets=runtime.store,
            copies=_copies(runtime),
            actor_key=_actor(caller),
            dedup_key=key,
        )
        if previous is None:
            args = _candidate(
                runtime=runtime, presentation=presentation, caller=caller, body=body, key=key
            )
            result = write_component(
                presentation=presentation,
                datasets=runtime.store,
                copies=_copies(runtime),
                edit=args,
            )
        else:
            (result,) = previous
    response = _plain(
        request,
        store=presentation,
        runtime=runtime,
        caller=caller,
        component_id=result.component_id,
        window=window,
        legacy_frames=legacy_frames,
    )
    return _success(
        response,
        window=window,
        status=200 if result.replayed else 201,
        component_id=result.component_id,
    )


def _withdraw(
    *,
    request: Request,
    runtime: DatasetsRuntime,
    presentation: DatasetStore,
    caller: V2Caller,
    component_id: str,
    window: Window,
    legacy_frames: Callable[[], LegacyFrames | None],
) -> Response:
    _required_owner(caller)
    component = _existing(presentation, component_id)
    if not _owns(caller, component):
        raise _missing()
    match = _if_match(request)
    key = _request_key({"if_match": match})

    def plain() -> Response:
        return _plain(
            request,
            store=presentation,
            runtime=runtime,
            caller=caller,
            component_id=component_id,
            window=window,
            legacy_frames=legacy_frames,
        )

    try:
        with _write_errors(runtime):
            previous = replay_component_write(
                presentation=presentation,
                datasets=runtime.store,
                copies=_copies(runtime),
                actor_key=_actor(caller),
                dedup_key=key,
                component_id=component_id,
                operation="withdraw",
            )
            if previous is None:
                _authorized_edit(component, caller)
                etag = plain().headers.get("etag")
                if match != etag:
                    raise _conflict(component_id, etag)
                owner = _owner_model(_owner(caller))
                write_component(
                    presentation=presentation,
                    datasets=runtime.store,
                    copies=_copies(runtime),
                    edit=Edit(
                        actor_key=_actor(caller),
                        dedup_key=key,
                        component_id=component_id,
                        operation="withdraw",
                        base_seq=component.state_seq,
                        expected_owner=owner,
                        owner=owner,
                    ),
                )
    except (EditConflict, LegacyOutOfDate):
        raise _conflict(component_id, plain().headers.get("etag")) from None
    return Response(
        status_code=204,
        headers={
            "Cache-Control": CacheClass.NO_STORE.cache_control,
            "Cache-Tag": component_id,
            **window.headers(),
        },
    )


def component_writes_router(
    *,
    presentation: Callable[[], DatasetStore],
    datasets: Callable[[], DatasetsRuntime],
    legacy_frames: Callable[[], LegacyFrames | None],
    allowed_origins: Collection[str],
) -> APIRouter:
    """The owner write routes, mounted only when writes have been enabled."""
    router = APIRouter()
    origins = frozenset(allowed_origins)
    checked = json_body(allowed_origins=origins)

    @router.post("/v2/components")
    async def create_component(request: Request) -> Response:
        runtime = datasets()
        admitted = await _admission(runtime).admit(request, WRITE_CLASS, count_daily=False)
        payload = _validate(await checked(request), "ComponentCreateRequest")
        return await _run_read(
            _create,
            request=request,
            runtime=runtime,
            presentation=presentation(),
            caller=admitted.caller,
            payload=payload,
            window=admitted.window,
            legacy_frames=legacy_frames,
        )

    @router.delete("/v2/components/{component_id}")
    async def withdraw_component(request: Request, component_id: str) -> Response:
        _check_origin(request, origins)
        runtime = datasets()
        admitted = await _admission(runtime).admit(request, WRITE_CLASS, count_daily=False)
        return await _run_read(
            _withdraw,
            request=request,
            runtime=runtime,
            presentation=presentation(),
            caller=admitted.caller,
            component_id=component_id,
            window=admitted.window,
            legacy_frames=legacy_frames,
        )

    return router
