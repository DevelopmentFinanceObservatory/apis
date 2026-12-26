"""Validate component mutations and submit them through the settlement protocol."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
import traceback
import unicodedata
from collections import Counter, defaultdict, deque
from collections.abc import Callable, Collection, Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache
from typing import Any

from fastapi import APIRouter, Request, Response
from jsonschema import Draft202012Validator, ValidationError
from jsonschema.protocols import Validator

from dfo_apis.datasets.serving.builds import keeping
from dfo_apis.datasets.serving.builds.component_retention import (
    ComponentWithdrawn,
    ReservationCancelled,
)
from dfo_apis.presentation.components.mapping import current_alias
from dfo_apis.presentation.components.write import (
    Edit,
    EditConflict,
    IntentAbandoned,
    KeyReused,
    PageItem,
    WriteResult,
    has_account,
    keeps_drawing,
    replay_component_write,
    write_component,
    write_components,
)
from dfo_apis.presentation.shares.mapped_titles import closed_with_card
from dfo_apis.presentation.store.v2_component_reads import (
    ComponentRevision,
    OwnerKind,
    component_revision,
    external_legacy_slots,
    live_pages,
    page_items,
)
from dfo_apis.presentation.store.v2_components import LegacyOutOfDate, Owner, SubjectInactive
from dfo_apis.stores.artifacts.named import NamedCopies
from dfo_apis.stores.database import v2_versions
from dfo_apis.stores.database.component_counts import CountRefused
from dfo_apis.stores.database.pinned_map import pinned_version_under
from dfo_apis.stores.database.store import DatasetStore, Transaction
from dfo_apis.v2.access import scope_challenge
from dfo_apis.v2.caching import CacheClass
from dfo_apis.v2.callers import V2Caller, component_caller
from dfo_apis.v2.checks import _check_origin, json_body
from dfo_apis.v2.component_render import LegacyFrames, stored_payload
from dfo_apis.v2.components import (
    ReadAccess,
    _get,
    _missing,
    _owner,
    _owns,
    _run_read,
    _visible,
    component_href,
    matched_state,
    serve_component,
    state_part,
    validator_cache_control,
    withdrawal_validator,
)
from dfo_apis.v2.contract import code_rules, document
from dfo_apis.v2.frame_rows import served_rows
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
from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline, request_deadline
from dfo_data_tools.platform.telemetry.job_output import key_digest

logger = logging.getLogger(__name__)
_COMPONENT_ID = re.compile(r"comp_[0-9A-HJKMNP-TV-Z]{26}")
_IDEMPOTENCY_KEY = re.compile(r"[A-Za-z0-9_-]{16,128}")
_DRAW_MARGIN_SECONDS = 2.0
"""How long before the request deadline the drawing of a stored change gives up, which leaves
time to answer."""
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
        ) from error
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


@cache
def _contract_names() -> frozenset[str]:
    """Every member name the contract's schemas declare."""
    names: set[str] = set()
    pending: list[object] = [document()["components"]["schemas"]]
    while pending:
        node = pending.pop()
        if isinstance(node, dict):
            if isinstance(properties := node.get("properties"), dict):
                names.update(properties)
            pending.extend(node.values())
        elif isinstance(node, list):
            pending.extend(node)
    return frozenset(names)


def _logged_pointer(pointer: str | None) -> str | None:
    """`pointer` with `*` for each segment that is neither an index of up to three digits nor a
    member name of the contract, since a caller can write any key in a selection, a phone number
    included."""
    if not pointer:
        return pointer
    return "/".join(
        part
        if not part or (part.isdecimal() and len(part) <= 3) or part in _contract_names()
        else "*"
        for part in pointer.split("/")
    )


def _origin(exc: BaseException) -> BaseException:
    """The exception `exc` was first raised for, through each one raised in its place. A
    chain that comes back to an exception ends at the last new one."""
    seen = {id(exc)}
    while (earlier := exc.__cause__ or exc.__context__) is not None and id(earlier) not in seen:
        seen.add(id(earlier))
        exc = earlier
    return exc


@contextmanager
def _refusal_logged(route: str, *, component_id: str | None = None) -> Generator[None]:
    """Log `component_write_refused` at info for a write refused as the caller's mistake, a 4xx.

    The line has the problem's code and pointer, and as its cause the class of the exception it
    was first raised for, with the schema keyword a body breaks, the function that raised that
    exception and the pointer it names. The text of a refusal can quote the request, so it is
    left out."""
    try:
        yield
    except ProblemError as exc:
        if code_rules()[exc.code].status < 500:
            origin = _origin(exc)
            cause = type(origin).__name__
            if isinstance(origin, ValidationError):
                cause = f"{cause}:{origin.validator}"
            frames = traceback.extract_tb(origin.__traceback__)
            logger.info(
                "component_write_refused route=%s component_digest=%s code=%s pointer=%s "
                "cause=%s raised_in=%s cause_pointer=%s",
                route,
                key_digest("component", component_id) if component_id is not None else None,
                exc.code,
                _logged_pointer(exc.pointer),
                exc.cause or cause,
                frames[-1].name if frames else None,
                _logged_pointer(getattr(origin, "pointer", None)),
            )
        raise


def _by_value(value: object) -> object:
    """JSON numbers of one value in one form. An integral float becomes the integer it equals,
    so `10.0` and `1e1` match `10`. Every other value stays exact."""
    match value:
        case float() if value.is_integer():
            return int(value)
        case dict():
            return {key: _by_value(member) for key, member in value.items()}
        case list():
            return [_by_value(member) for member in value]
    return value


def _request_key(value: object) -> str:
    return hashlib.sha256(
        json.dumps(_by_value(value), sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _idempotency_key(request: Request) -> str:
    values = request.headers.getlist("idempotency-key")
    if len(values) != 1 or not _IDEMPOTENCY_KEY.fullmatch(values[0]):
        raise ProblemError(
            "request_invalid",
            detail=(
                "Send one Idempotency-Key header of 16 to 128 letters, digits, hyphens or "
                "underscores. Use a new random value for each create, and repeat it when you "
                "retry that create."
            ),
        )
    return values[0]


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
    with runtime.store.transaction(deadline=bounded_deadline(None)) as tx:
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
    if body["kind"] in {"line", "bar", "table", "key_number"}:
        _check_selection(runtime, version, kind=body["kind"], state=body)
    return dataset, fixed, version.version_id


def _check_selection(
    runtime: DatasetsRuntime,
    version: v2_versions.Version,
    *,
    kind: str,
    state: dict[str, Any],
) -> None:
    """Refuse, before the write stores it, a selection that the component's read would refuse
    on `version`: one that draws no value, or whose rows, projected and bounded as the read
    sends them (`frame_rows.served_rows`), pass the row or byte bound.

    Raises:
        ProblemError: `binding_invalid` for a selection that draws no value,
            `select_limit_exceeded` for one past the bound, and the label read's
            `service_unavailable` when the graph read fails.
    """
    rows = stored_payload(runtime, version, kind=kind, state=state)["rows"]
    if not rows:
        raise ProblemError(
            "binding_invalid", detail="The component selection draws no values.", pointer="/select"
        )
    served_rows(runtime, rows, version=version)


def _visible_members(
    tx: Transaction, caller: V2Caller, ids: list[str], *, component_id: str | None
) -> tuple[ComponentRevision, ...]:
    external_slots = external_legacy_slots(tx, ids, page_id=component_id)
    items: list[ComponentRevision] = []
    for item_id in ids:
        if item_id == component_id:
            raise ProblemError(
                "request_invalid", detail="A page cannot contain itself.", pointer="/items"
            )
        item = component_revision(tx, item_id)
        if (
            item_id in external_slots
            or item is None
            or item.withdrawn_at
            or not (item.public or _owns(caller, item))
        ):
            raise ProblemError("not_found", detail="A page item is unavailable.", pointer="/items")
        items.append(item)
    if closed_with_card(tx, items):
        raise ProblemError("not_found", detail="A page item is unavailable.", pointer="/items")
    return tuple(items)


def _items(members: tuple[ComponentRevision, ...]) -> tuple[PageItem, ...]:
    return tuple(PageItem(id=member.id) for member in members)


def _tie_layout(body: dict[str, Any], items: tuple[PageItem, ...]) -> None:
    """Store the layout of `body` beside the ids of the items it lays out, as
    `{"items": [...], "cards": [...]}`.

    A layout a request sends is the contract's list, one entry per item. One carried over from
    the revision before is in the stored form, and is dropped when `items` names other cards or
    another order. A read serves a layout only while its ids are those of the page, so a writer
    that does not know the member cannot put a size on the wrong card.

    Raises:
        ProblemError: `request_invalid` for a layout on another kind than a page, or with
            another number of entries than `items`.
    """
    if (layout := body.get("layout")) is None:
        return
    if body["kind"] != "page":
        raise ProblemError("request_invalid", detail="Only a page has a layout.", pointer="/layout")
    ids = [item.id for item in items]
    if isinstance(layout, list):
        if len(layout) != len(ids):
            raise ProblemError(
                "request_invalid",
                detail="Give the layout one entry per page item.",
                pointer="/layout",
            )
        body["layout"] = {"items": ids, "cards": layout}
    elif layout["items"] != ids:
        del body["layout"]


def _owner_model(owner: tuple[OwnerKind | None, str | None] | None) -> Owner | None:
    if owner is None:
        return None
    kind, subject = owner
    return Owner(kind=kind, subject=subject) if kind is not None and subject is not None else None


def _candidate(
    *,
    runtime: DatasetsRuntime,
    caller: V2Caller,
    body: dict[str, Any],
    key: str,
    current: ComponentRevision | None = None,
    items: tuple[PageItem, ...] = (),
    items_changed: bool = False,
    preserve_legacy_hold: bool = False,
) -> Edit:
    identity = (current.owner_kind, current.owner) if current else _owner(caller)
    owner = _owner_model(identity)
    kind = body["kind"]
    if (kind in {"note", "page"} and "source" in body) or (kind != "page" and "items" in body):
        raise ProblemError(
            "request_invalid", detail="The source or items do not belong to this component kind."
        )
    if "select" in body and kind not in {"line", "bar", "key_number", "table"}:
        raise ProblemError(
            "request_invalid", detail="Only charts and tables take a selection.", pointer="/select"
        )
    if "view" in body and kind not in {"line", "bar"}:
        raise ProblemError(
            "request_invalid", detail="Only a line or bar component takes a view.", pointer="/view"
        )
    _tie_layout(body, items)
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
    fallback = None
    saved: tuple[str, ...] = ()
    source = body.get("source") or {}
    prior = (current.editing_state.get("source") or {}) if current is not None else {}
    # The retention check applies to a published result and to a change of source, selection or
    # page items. An unpublish that keeps them stores no new drawing, whatever its version's
    # state.
    checked = (
        current is None
        or published
        or items_changed
        or source != prior
        or body.get("select") != current.editing_state.get("select")
    )
    if current is not None and (
        source == prior
        or (
            source.get("dataset") == prior.get("dataset")
            and source.get("version") == current.drawn_on
        )
    ):
        dataset, fixed, drawn = source.get("dataset"), source.get("version"), current.drawn_on
        saved = (drawn,) if drawn is not None else ()
        selection_changed = body.get("select") != current.editing_state.get("select")
        if fixed is None and not selection_changed:
            fallback = current.fallback
        # Only a new selection changes the rows the read sends. A title or text edit projects
        # nothing.
        if selection_changed and drawn is not None and dataset is not None:
            with runtime.store.transaction(deadline=bounded_deadline(None)) as tx:
                version = available_version(tx, dataset_id=dataset, version_id=drawn)
            _check_selection(runtime, version, kind=kind, state=body)
    else:
        dataset, fixed, drawn = _source(runtime, body)
    cite_requested = kind == "citation" and current is None
    return Edit(
        actor_key=_actor(caller),
        dedup_key=key,
        component_id=current.id if current else None,
        base_seq=current.state_seq if current else 0,
        expected_owner=owner if current else None,
        owner=owner,
        address_key=caller.key if owner is None and current is None else None,
        pin_key=None if has_account(owner) else caller.address_key or caller.key,
        editing_state=body,
        listed=listed,
        source_dataset=dataset,
        source_version=fixed,
        drawn_on=drawn,
        fallback=fallback,
        preserve_legacy_hold=preserve_legacy_hold,
        retention_checked=checked,
        versions=(drawn,) if drawn is not None and keeps_drawing(owner, body) else (),
        saved_versions=saved,
        cite=fixed if cite_requested else None,
        counts=component_count_keys(caller, cite=cite_requested),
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
        with runtime.store.transaction(deadline=bounded_deadline(None)) as tx:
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
        raise ProblemError(
            "subject_inactive", detail="The component owner is no longer active."
        ) from None
    except KeyReused:
        raise ProblemError(
            "idempotency_key_reused",
            detail=(
                "This Idempotency-Key is bound to the other body you sent it with. Send a new "
                "key to create another component."
            ),
        ) from None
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
    access: ReadAccess,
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
        access=access,
        # A write response leaves `drawn_on.stale` out.
        freshness=False,
    )


@dataclass(slots=True)
class StoredAnswer:
    """The answer to a write whose change is stored, `None` until its commit has returned."""

    response: Response | None = None


async def _answer_write(
    write: Callable[..., Response], *, component_id: str, **kwargs: Any
) -> Response:
    """Run `write`, a PATCH or a DELETE, and answer it.

    `write` puts the answer its own result supports in the `StoredAnswer` it is passed as
    `stored`, as soon as its commit returns. From then on a failure of any kind, in the
    settlement, the drawing or the components timeout, is logged and answered with that
    response, so a stored change never comes back as an error.
    """
    stored = StoredAnswer()
    try:
        return await _run_read(write, component_id=component_id, stored=stored, **kwargs)
    except Exception as exc:
        # The write's thread may outlive the timeout and change `stored`, so it is read once.
        answer = stored.response
        if answer is None:
            raise
        logger.warning(
            "component_write_answered_undrawn component_digest=%s cause=%s",
            key_digest("component", component_id),
            exc.code if isinstance(exc, ProblemError) else type(exc).__name__,
            exc_info=not isinstance(exc, ProblemError),
        )
        return answer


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
    headers = {"Cache-Control": validator_cache_control(CacheClass.NO_STORE)}
    if current is not None:
        headers["ETag"] = current
    return ProblemError(
        "edit_conflict",
        detail=_CONFLICT_DETAIL,
        headers=headers,
        current=current,
        next_requests=[{"method": "GET", "href": component_href(component_id)}],
    )


def _existing(store: DatasetStore, component_id: str, *, shown: bool = False) -> ComponentRevision:
    """The current revision of the component. With `shown`, one a read answers 404 for because its
    v1 card was withdrawn (`closed_with_card`) is missing here too."""
    if not _COMPONENT_ID.fullmatch(component_id):
        raise _missing()
    with store.transaction(deadline=bounded_deadline(None)) as tx:
        component = component_revision(tx, component_id)
        if component is None:
            raise _missing()
        # A withdrawn component answers 410, as on a read.
        if shown and component.withdrawn_at is None and closed_with_card(tx, [component]):
            raise _missing()
    return component


def _authorized_edit(component: ComponentRevision, caller: V2Caller) -> None:
    if not _owns(caller, component):
        raise _missing()
    if component.withdrawn_at is not None:
        raise ProblemError("component_withdrawn", headers={"Cache-Tag": component.id})


def _creation_items(
    presentation: DatasetStore,
    datasets: DatasetStore,
    caller: V2Caller,
    payload: dict[str, Any],
) -> tuple[PageItem, ...]:
    """Freeze only the exact drawings the caller selected for this page."""
    snapshot = payload.get("snapshot")
    ids = payload.get("items", [])
    if snapshot is not None and (payload["kind"] != "page" or len(snapshot) != len(ids)):
        raise ProblemError(
            "request_invalid", detail="Supply one drawing per page item.", pointer="/snapshot"
        )
    if not ids:
        return ()
    if payload["kind"] != "page":
        raise ProblemError(
            "request_invalid", detail="Only a page can contain items.", pointer="/items"
        )
    with presentation.transaction(deadline=bounded_deadline(None)) as tx:
        members = _visible_members(tx, caller, ids, component_id=None)
    if snapshot is None:
        return _items(members)
    items = []
    for index, (member, drawing) in enumerate(zip(members, snapshot, strict=True)):
        if not _owns(caller, member):
            raise ProblemError("forbidden", detail="Only the owner can save this drawing.")
        source = member.editing_state.get("source") or {}
        if not source.get("dataset"):
            if "version" in drawing:
                raise ProblemError(
                    "request_invalid",
                    detail="A note or a page is saved by its revision alone.",
                    pointer=f"/snapshot/{index}/version",
                )
            if member.revision != drawing["revision"]:
                raise ProblemError(
                    "request_invalid",
                    detail="The item changed. Read it again.",
                    pointer=f"/snapshot/{index}",
                )
            items.append(PageItem(id=member.id, revision=member.revision))
            continue
        if (
            member.revision != drawing["revision"]
            or "version" not in drawing
            or member.drawn_on != drawing["version"]
        ):
            raise ProblemError(
                "request_invalid",
                detail="The drawing changed. Read the card again.",
                pointer=f"/snapshot/{index}",
            )
        dataset, version = source["dataset"], member.drawn_on
        old_dataset = member.editing_state.get("legacy_frame_spec_id")
        old_version = member.editing_state.get("legacy_frame_content_version")
        if isinstance(old_dataset, str) and isinstance(old_version, str):
            with datasets.transaction(deadline=bounded_deadline(None)) as tx:
                if _saved_version(tx, old_dataset, old_version) == version:
                    dataset, version = old_dataset, old_version
        items.append(
            PageItem(
                id=member.id,
                revision=member.revision,
                frame_spec_id=dataset,
                frame_content_version=version,
            )
        )
    return tuple(items)


def _create(
    *,
    request: Request,
    runtime: DatasetsRuntime,
    presentation: DatasetStore,
    caller: V2Caller,
    payload: dict[str, Any],
    window: Window,
    legacy_frames: Callable[[], LegacyFrames | None],
    access: ReadAccess,
) -> Response:
    if caller.token and not caller.may("components"):
        raise ProblemError("forbidden", detail="The components scope is required.")
    owner = _owner(caller)
    if payload["kind"] == "citation" and (owner is None or owner[0] == "guest"):
        raise ProblemError(
            "unauthenticated",
            detail="A citation needs a signed-in account or the website's first-party token.",
            headers=scope_challenge("components"),
        )
    _listed(caller, payload)
    key = _request_key({"key": _idempotency_key(request)})
    for _ in range(2):
        try:
            return _create_or_replay(
                request=request,
                runtime=runtime,
                presentation=presentation,
                caller=caller,
                payload=payload,
                key=key,
                window=window,
                legacy_frames=legacy_frames,
                access=access,
            )
        except ProblemError as exc:
            # The key's component was withdrawn before its body was read. That frees the key,
            # so the second pass makes a new component, as a request sent later would.
            if exc.code != "component_withdrawn":
                raise
    raise ProblemError(
        "service_unavailable", detail="The component was withdrawn during the create. Retry it."
    )


def _create_or_replay(
    *,
    request: Request,
    runtime: DatasetsRuntime,
    presentation: DatasetStore,
    caller: V2Caller,
    payload: dict[str, Any],
    key: str,
    window: Window,
    legacy_frames: Callable[[], LegacyFrames | None],
    access: ReadAccess,
) -> Response:
    body = {"published": True, **payload}
    if body.get("listed") is False:
        body.pop("listed")
    body_hash = _request_key(body)
    body.pop("snapshot", None)
    with _write_errors(runtime):
        previous = replay_component_write(
            presentation=presentation,
            datasets=runtime.store,
            copies=_copies(runtime),
            allowances=runtime.pin_allowances(),
            deadline=bounded_deadline(None),
            actor_key=_actor(caller),
            dedup_key=key,
            body_hash=body_hash,
            owner=_owner_model(_owner(caller)),
        )
        if previous is None:
            items = _creation_items(presentation, runtime.store, caller, payload)
            args = _candidate(
                runtime=runtime,
                caller=caller,
                body=body,
                key=key,
                items=items,
            ).model_copy(update={"body_hash": body_hash})
            if "snapshot" in payload:
                versions = {
                    drawing["version"] for drawing in payload["snapshot"] if "version" in drawing
                }
                args = args.model_copy(update={"versions": tuple(sorted(versions))})
            result = write_component(
                presentation=presentation,
                datasets=runtime.store,
                copies=_copies(runtime),
                allowances=runtime.pin_allowances(),
                deadline=bounded_deadline(None),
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
        access=access,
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
    stored: StoredAnswer,
) -> Response:
    _required_owner(caller)
    component = _existing(presentation, component_id)
    if not _owns(caller, component):
        raise _missing()
    match = _if_match(request)
    key = _request_key({"if_match": match})
    answer = Response(
        status_code=204,
        headers={
            "Cache-Control": CacheClass.NO_STORE.cache_control,
            "Cache-Tag": component_id,
            **window.headers(),
        },
    )

    def committed(_written: tuple[WriteResult, ...]) -> None:
        stored.response = answer

    try:
        with _write_errors(runtime):
            previous = replay_component_write(
                presentation=presentation,
                datasets=runtime.store,
                copies=_copies(runtime),
                deadline=bounded_deadline(None),
                actor_key=_actor(caller),
                dedup_key=key,
                component_id=component_id,
                operation="withdraw",
                on_commit=committed,
            )
            if previous is None:
                _authorized_edit(component, caller)
                _check_state(component, match)
                owner = _owner_model(_owner(caller))
                write_component(
                    presentation=presentation,
                    datasets=runtime.store,
                    copies=_copies(runtime),
                    deadline=bounded_deadline(None),
                    edit=Edit(
                        actor_key=_actor(caller),
                        dedup_key=key,
                        component_id=component_id,
                        operation="withdraw",
                        base_seq=component.state_seq,
                        expected_owner=owner,
                        owner=owner,
                    ),
                    on_commit=committed,
                )
    except (EditConflict, LegacyOutOfDate):
        raise _stale(presentation, caller, component_id) from None
    return answer


def _check_state(component: ComponentRevision, match: str) -> None:
    """Refuse a write whose `If-Match` names a state other than the stored state of
    `component` (`components.matched_state`). Only the state part counts, so a write never
    draws the component to compare a validator, and a change in its drawing or labels alone
    never refuses one.

    Raises:
        ProblemError: `412 edit_conflict` with the current withdrawal validator.
    """
    if matched_state(match) != state_part(component.id, component.state_seq):
        raise _conflict(component.id, withdrawal_validator(component.id, component.state_seq))


def _current(presentation: DatasetStore, caller: V2Caller, component_id: str) -> ComponentRevision:
    """The component as stored now, for a caller who may still read it.

    Raises:
        ProblemError: `404 not_found` when it became private to `caller`, and
            `410 component_withdrawn` when it was withdrawn.
    """
    component = _existing(presentation, component_id)
    _visible(component, caller)
    return component


def _stale(presentation: DatasetStore, caller: V2Caller, component_id: str) -> ProblemError:
    """The conflict a write that lost a race to another write answers, with the withdrawal
    validator of the state now stored.

    Raises:
        ProblemError: as `_current`.
    """
    component = _current(presentation, caller, component_id)
    return _conflict(component_id, withdrawal_validator(component_id, component.state_seq))


def _stored_answer(written: WriteResult, *, window: Window) -> Response:
    """`204` for the change `written` stored, with the withdrawal validator of the state it
    wrote as `ETag`. It reads nothing, so a later write's state is never named here."""
    response = Response(
        headers={
            "ETag": withdrawal_validator(written.component_id, written.state_seq),
            "Cache-Tag": written.component_id,
        }
    )
    return _success(response, window=window, status=204)


def _merged(current: ComponentRevision, patch: dict[str, Any]) -> dict[str, Any]:
    if patch.get("kind", current.kind) != current.kind:
        raise ProblemError(
            "request_invalid", detail="A revision cannot change kind.", pointer="/kind"
        )
    state = {**current.editing_state, "kind": current.kind, "listed": current.listed}
    if current.kind == "page":
        # Only the immutable mapped revision may substitute the legacy slot archive.
        state = {key: value for key, value in state.items() if not key.startswith("legacy_")}
    for key, value in patch.items():
        if key in {"fix", "require_snapshot"}:
            continue
        if value is None:
            state.pop(key, None)
        elif key == "select":
            prior = state.get(key, {})
            state[key] = value if "intent" in value or "intent" in prior else {**prior, **value}
        else:
            state[key] = value
    if not state.get("published", True) and "listed" not in patch:
        state["listed"] = False
    prior_source = current.editing_state.get("source") or {}
    same_draw = current.drawn_on is not None and state.get("source") == {
        **prior_source,
        "version": current.drawn_on,
    }
    if state.get("select") != current.editing_state.get("select") or (
        state.get("source") != current.editing_state.get("source") and not same_draw
    ):
        state = {key: value for key, value in state.items() if not key.startswith("legacy_")}
    return state


def _saved_version(tx: Transaction, dataset: str, version: str) -> str:
    """Keep the canonical version while retaining the original pair for rendering."""
    pinned = pinned_version_under(tx, dataset, version)
    return pinned.new_version if pinned is not None else version


def _fixed_source(
    runtime: DatasetsRuntime, state: dict[str, Any], current: ComponentRevision
) -> bool:
    source = state.get("source")
    if source is None or "version" in source:
        return False
    if current.drawn_on is None or source != current.editing_state.get("source"):
        raise ProblemError(
            "request_invalid",
            detail="Fix the component on the version it already draws.",
            pointer="/fix",
        )
    if "legacy_frame_spec_id" in state and "legacy_frame_content_version" in state:
        with runtime.store.transaction(deadline=bounded_deadline(None)) as tx:
            original = _saved_version(
                tx, state["legacy_frame_spec_id"], state["legacy_frame_content_version"]
            )
        if original != current.drawn_on:
            # The live pass has advanced beyond the original imported frame.
            state["legacy_frame_spec_id"] = source["dataset"]
            state["legacy_frame_content_version"] = current.drawn_on
    state["source"] = {**source, "version": current.drawn_on}
    return True


def _saved_items(tx: Transaction, page: ComponentRevision) -> tuple[PageItem, ...]:
    return tuple(
        PageItem(
            id=item.item_id,
            revision=item.item_revision,
            frame_spec_id=item.frame_spec_id,
            frame_content_version=item.frame_content_version,
        )
        for item in page_items(tx, page.id, page.revision)
    )


def _edited_items(
    tx: Transaction,
    caller: V2Caller,
    page_id: str,
    refs: tuple[PageItem, ...],
    requested: list[str],
) -> tuple[PageItem, ...]:
    """Keep distinct drawings of the same card in their saved order."""
    saved: dict[str, deque[PageItem]] = defaultdict(deque)
    for item in refs:
        saved[item.id].append(item)
    counts = Counter(requested)
    new_ids = [item_id for item_id in counts if item_id not in saved]
    for member in _visible_members(tx, caller, new_ids, component_id=page_id):
        saved[member.id].append(PageItem(id=member.id))
    for item_id, count in counts.items():
        drawings = saved[item_id]
        if len(drawings) != count and len(set(drawings)) > 1:
            raise ProblemError(
                "request_invalid",
                detail="Keep all occurrences of a card with different saved drawings or remove them all.",
                pointer="/items",
            )
    result: list[PageItem] = []
    for item_id in requested:
        drawings = saved[item_id]
        result.append(drawings.popleft() if len(drawings) > 1 else drawings[0])
    return tuple(result)


def _fix_items(
    *,
    runtime: DatasetsRuntime,
    presentation: DatasetStore,
    caller: V2Caller,
    refs: tuple[PageItem, ...],
    key: str,
) -> tuple[tuple[PageItem, ...], list[Edit], tuple[str, ...]]:
    """Pin the page's unpinned items the caller owns: the pinned items, the edits that fix the
    live ones on the version they draw, and those versions, which the page must keep. An item
    whose source already names its version needs no edit, and is kept as a saved drawing is."""
    with presentation.transaction(deadline=bounded_deadline(None)) as tx:
        originals = {
            item.id: component_revision(tx, item.id) for item in refs if item.revision is None
        }
        closed = closed_with_card(tx, [each for each in originals.values() if each is not None])
    edits: list[Edit] = []
    frozen: dict[str, PageItem] = {}
    kept: set[str] = set()
    for item in refs:
        existing = originals.get(item.id)
        if (
            item.revision is not None
            or existing is None
            or existing.withdrawn_at
            or (existing.id, existing.revision) in closed
            or not _owns(caller, existing)
        ):
            continue
        if item.id in frozen:
            continue
        state: dict[str, Any] = {
            **existing.editing_state,
            "kind": existing.kind,
            "listed": existing.listed,
        }
        revision = existing.revision
        if _fixed_source(runtime, state, existing):
            edits.append(
                _candidate(
                    runtime=runtime,
                    caller=caller,
                    body=state,
                    key=_request_key([key, item.id]),
                    current=existing,
                )
            )
            revision += 1
            if existing.drawn_on is not None:
                kept.add(existing.drawn_on)
        source = state.get("source") or {}
        dataset = state.get("legacy_frame_spec_id") or source.get("dataset")
        version = state.get("legacy_frame_content_version") or existing.drawn_on
        frozen[item.id] = PageItem(
            id=item.id,
            revision=revision,
            frame_spec_id=dataset if dataset is not None and version is not None else None,
            frame_content_version=version if dataset is not None and version is not None else None,
        )
    return (
        tuple(frozen.get(item.id, item) if item.revision is None else item for item in refs),
        edits,
        tuple(sorted(kept)),
    )


def _mapped_frames(presentation: DatasetStore, page_id: str) -> set[str]:
    """The mapper keeps every saved share revision through the authority handoff."""
    with presentation.transaction(deadline=bounded_deadline(None)) as tx:
        return {
            str(row["version_id"])
            for row in tx.fetch_all(
                "SELECT DISTINCT v.version_id FROM presentation.v2_component_map m "
                "JOIN presentation.v2_component_version v ON v.comp_id = m.comp_id "
                "WHERE m.comp_id = %s AND m.kind = 'share' AND v.role = 'snapshot' "
                "AND v.revision <= m.legacy_revision",
                (page_id,),
            )
        }


def _edit_batch(
    *,
    runtime: DatasetsRuntime,
    presentation: DatasetStore,
    caller: V2Caller,
    component: ComponentRevision,
    patch: dict[str, Any],
    key: str,
) -> list[Edit]:
    body = _merged(component, patch)
    fix = patch.get("fix") is True
    require_snapshot = patch.get("require_snapshot") is True
    refs: tuple[PageItem, ...] | None = None
    saved_refs: tuple[PageItem, ...] | None = None
    if component.kind == "page":
        with presentation.transaction(deadline=bounded_deadline(None)) as tx:
            legacy_share = component.editing_state.get("legacy_share_id")
            if (
                require_snapshot
                and isinstance(legacy_share, str)
                and current_alias(tx, legacy_share) != component.id
            ):
                raise LegacyOutOfDate
            refs = saved_refs = _saved_items(tx, component)
            if "items" in patch:
                refs = _edited_items(tx, caller, component.id, refs, patch["items"])
    edits: list[Edit] = []
    versions: tuple[str, ...] = ()
    if fix and refs is not None:
        refs, edits, versions = _fix_items(
            runtime=runtime,
            presentation=presentation,
            caller=caller,
            refs=refs,
            key=key,
        )
        if require_snapshot:
            with presentation.transaction(deadline=bounded_deadline(None)) as tx:
                live = live_pages(tx, {component.id: [(item.id, item.revision) for item in refs]})
            if live:
                raise ProblemError(
                    "request_invalid",
                    detail="Every page item must have a fixed revision.",
                    pointer="/require_snapshot",
                )
    elif fix:
        if component.kind == "note":
            raise ProblemError(
                "request_invalid", detail="A note has no frame to fix.", pointer="/fix"
            )
        _fixed_source(runtime, body, component)
    preserve_legacy_hold = (
        patch.keys() == {"listed"}
        and component.owner is None
        and any(
            key in component.editing_state for key in ("legacy_component_id", "legacy_share_id")
        )
    )
    root = _candidate(
        runtime=runtime,
        caller=caller,
        body=body,
        key=key,
        current=component,
        items=refs or (),
        items_changed=refs != saved_refs,
        preserve_legacy_hold=preserve_legacy_hold,
    )
    if refs is not None and (root.owner is not None or preserve_legacy_hold):
        # Keep the mapped archive and record guest frames for the move at sign-in.
        archived = _mapped_frames(presentation, component.id)
        with runtime.store.transaction(deadline=bounded_deadline(None)) as tx:
            frozen_versions = {
                _saved_version(tx, item.frame_spec_id, item.frame_content_version)
                for item in refs
                if item.frame_spec_id and item.frame_content_version
            }
            saved = archived | frozen_versions
            carried = v2_versions.saved_frames(tx, sorted(saved)).keepable
        # Keep archived references in the index. The reservation refuses a frozen item's drawing
        # that cannot be kept.
        root = root.model_copy(
            update={
                "versions": tuple(sorted(carried.union(versions))),
                "saved_versions": tuple(sorted(carried.union(versions))),
                "snapshot_versions": tuple(sorted(saved.union(versions))),
            }
        )
    if component.public and patch == {"published": False}:
        # A takedown is not counted, as a DELETE is not. Any other member stores an edit, and a
        # repeat on a private component takes nothing down, so both count.
        root = root.model_copy(update={"counts": ()})
    # The page's foreign keys can refer to an item revision this batch inserted.
    return [*edits, root]


def _revise(
    *,
    request: Request,
    runtime: DatasetsRuntime,
    presentation: DatasetStore,
    caller: V2Caller,
    component_id: str,
    patch: dict[str, Any],
    window: Window,
    legacy_frames: Callable[[], LegacyFrames | None],
    stored: StoredAnswer,
) -> Response:
    _listed(caller, patch)
    curates = patch.keys() == {"listed"}
    if not curates:
        _required_owner(caller)
    component = _existing(presentation, component_id, shown=True)
    curator = curates and component.public
    if not curator:
        _authorized_edit(component, caller)
    elif component.withdrawn_at is not None:
        raise ProblemError("component_withdrawn", headers={"Cache-Tag": component.id})
    if component.kind == "citation":
        raise ProblemError(
            "request_invalid", detail="A citation is not revised. DELETE removes it."
        )
    batch = component.kind == "page" and patch.get("fix") is True
    require_snapshot = patch.get("require_snapshot") is True
    if require_snapshot and not batch:
        raise ProblemError(
            "request_invalid",
            detail="Use require_snapshot with fix on a page.",
            pointer="/require_snapshot",
        )
    match = _if_match(request)
    key = _request_key([component_id, match, patch])

    def committed(results: tuple[WriteResult, ...]) -> None:
        # A page is the last result of its fix batch.
        result = results[-1]
        if result.replayed:
            # An earlier request stored this change. It is confirmed only while it still stands.
            current = _current(presentation, caller, component_id)
            if current.state_seq != result.state_seq:
                raise _conflict(component_id, withdrawal_validator(component_id, current.state_seq))
        stored.response = _stored_answer(result, window=window)

    try:
        with _write_errors(runtime):
            try:
                written = replay_component_write(
                    presentation=presentation,
                    datasets=runtime.store,
                    copies=_copies(runtime),
                    allowances=runtime.pin_allowances(),
                    deadline=bounded_deadline(None),
                    actor_key=_actor(caller),
                    dedup_key=key,
                    component_id=component_id,
                    batch=batch,
                    on_commit=committed,
                )
                if written is None:
                    _check_state(component, match)
                    edits = _edit_batch(
                        runtime=runtime,
                        presentation=presentation,
                        caller=caller,
                        component=component,
                        patch=patch,
                        key=key,
                    )
                    written = write_components(
                        presentation=presentation,
                        datasets=runtime.store,
                        copies=_copies(runtime),
                        allowances=runtime.pin_allowances(),
                        deadline=bounded_deadline(None),
                        edits=edits,
                        replay_key=key if batch else None,
                        on_commit=committed,
                    )
            except keeping.VersionWithdrawn:
                # A takedown of a drawn version reached the settlement, which withdrew a
                # component of the batch, so the write is not confirmed. The item edits of a
                # page fix stay stored when the page itself is withdrawn.
                stored.response = None
                raise
    except (EditConflict, LegacyOutOfDate):
        raise _stale(presentation, caller, component_id) from None
    result = written[-1]
    answer = _stored_answer(result, window=window)
    if patch.get("published") is False:
        # An unpublish answers from its own result, so a takedown never waits for a drawing.
        return answer
    deadline = bounded_deadline(None)
    assert deadline is not None  # `_run_read` binds one
    draw_by = deadline - _DRAW_MARGIN_SECONDS
    if draw_by <= time.monotonic():
        logger.warning(
            "component_write_answered_undrawn component_digest=%s cause=no_time",
            key_digest("component", component_id),
        )
        return answer
    access = ReadAccess()
    with request_deadline(draw_by):
        response = _plain(
            request,
            store=presentation,
            runtime=runtime,
            caller=caller,
            component_id=component_id,
            window=window,
            legacy_frames=legacy_frames,
            access=access,
        )
    if access.component is None or access.component.state_seq != result.state_seq:
        # Another write came after this one, so the body shows a state this one did not store.
        return answer
    return _success(response, window=window, status=200)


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
    checked = json_body(check_origin=False)
    checked_patch = json_body(check_origin=False, media_type="application/merge-patch+json")

    @router.post("/v2/components")
    async def create_component(request: Request) -> Response:
        with _refusal_logged("POST"):
            _check_origin(request, origins)
            runtime = datasets()
            admitted = await _admission(runtime).admit(request, WRITE_CLASS, count_daily=False)
            payload = _validate(await checked(request), "ComponentCreateRequest")
            return await serve_component(
                _create,
                request=request,
                runtime=runtime,
                presentation=presentation(),
                caller=admitted.caller,
                payload=payload,
                window=admitted.window,
                legacy_frames=legacy_frames,
            )

    @router.patch("/v2/components/{component_id}")
    async def revise_component(request: Request, component_id: str) -> Response:
        with _refusal_logged("PATCH", component_id=component_id):
            _check_origin(request, origins)
            runtime = datasets()
            admitted = await _admission(runtime).admit(request, WRITE_CLASS, count_daily=False)
            patch = _validate(await checked_patch(request), "ComponentPatch")
            return await _answer_write(
                _revise,
                request=request,
                runtime=runtime,
                presentation=presentation(),
                caller=admitted.caller,
                component_id=component_id,
                patch=patch,
                window=admitted.window,
                legacy_frames=legacy_frames,
            )

    @router.delete("/v2/components/{component_id}")
    async def withdraw_component(request: Request, component_id: str) -> Response:
        _check_origin(request, origins)
        runtime = datasets()
        admitted = await _admission(runtime).admit(request, WRITE_CLASS, count_daily=False)
        return await _answer_write(
            _withdraw,
            request=request,
            runtime=runtime,
            presentation=presentation(),
            caller=admitted.caller,
            component_id=component_id,
            window=admitted.window,
        )

    return router
