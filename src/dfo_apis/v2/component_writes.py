"""Validate component mutations and submit them through the settlement protocol.

Every write answers the component as its commit left it, in the form an owner's listing gives it,
and draws nothing: a GET draws. A new source or selection is drawn before the commit, so a write
stores none that a read would refuse.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import traceback
import unicodedata
from collections import Counter, defaultdict, deque
from collections.abc import Callable, Collection, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import cache
from typing import Any

from fastapi import APIRouter, Request, Response
from jsonschema import ValidationError

from dfo_apis.contract import code_rules, document, validator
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
    page_layout,
    replay_component_write,
    write_components,
)
from dfo_apis.presentation.shares.mapped_titles import closed_with_card, without_withdrawn_titles
from dfo_apis.presentation.store.ids import mint_v2_component_id
from dfo_apis.presentation.store.v2_component_reads import (
    COMPONENT_ID,
    ROWS_KINDS,
    ComponentRevision,
    OwnerKind,
    StoredComponent,
    component_revision,
    component_revisions,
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
from dfo_apis.v2.component_page import (
    EDITING_MEMBERS,
    missing,
    response_body,
    revision_body,
)
from dfo_apis.v2.component_render import encoded, stored_payload
from dfo_apis.v2.components import (
    _owner,
    _owns,
    _run_read,
    _visible,
    component_href,
    item_problem,
    matched_state,
    state_part,
    validator_cache_control,
    withdrawal_validator,
)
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
from dfo_apis.v2.versions import (
    available_version,
    rebuild_request,
    version_problem,
    version_unknown,
)
from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline
from dfo_data_tools.platform.telemetry.job_output import key_digest

logger = logging.getLogger(__name__)
_IDEMPOTENCY_KEY = re.compile(r"[A-Za-z0-9_-]{16,128}")
_CONFLICT_DETAIL = "The component changed since you read it. Read it again, then send the change."


def _validate(payload: object, schema: str) -> dict[str, Any]:
    if error := next(iter(validator(schema).iter_errors(payload)), None):
        # The members a refused choice of schemas breaks are errors of its own.
        at = max([error, *(error.context or ())], key=lambda each: len(each.absolute_path))
        path = "/".join(str(key).replace("~", "~0").replace("/", "~1") for key in at.absolute_path)
        raise ProblemError(
            "request_invalid",
            detail="The component request does not match the contract.",
            pointer=f"/{path}" if path else "",
        ) from error
    assert isinstance(payload, dict)
    _check_text(payload)
    return payload


def _check_text(body: Mapping[str, Any]) -> None:
    for key in ("title", "text"):
        value = body.get(key)
        multiline = "\t\r\n" if key == "text" else ""
        if isinstance(value, str) and any(
            char not in multiline and unicodedata.category(char) in {"Cc", "Cs"} for char in value
        ):
            raise ProblemError(
                "request_invalid",
                detail="Use text without control characters here.",
                pointer=f"/{key}",
            )


def _items_refused(problems: Mapping[int, ProblemError]) -> ProblemError:
    """The refusal of a page for the `problems` of its items, by their places in page order: the
    first, which names its item, with every one in `params.items`."""
    listed = [
        item_problem(problem, f"/items/{place}{problem.pointer or ''}")
        for place, problem in problems.items()
    ]
    first = next(iter(problems.values()))
    first.pointer = listed[0]["pointer"]
    first.params = {**(first.params or {}), "items": listed}
    return first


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
    if body["kind"] in ROWS_KINDS:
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
    tx: Transaction, caller: V2Caller, item_ids: Collection[str], *, page_id: str | None
) -> dict[str, ComponentRevision]:
    """Those of `item_ids` that `caller` may put on a page, by id."""
    external_slots = external_legacy_slots(tx, list(item_ids), page_id=page_id)
    asked = [(item_id, None) for item_id in item_ids if item_id not in external_slots]
    members = {
        member.id: member
        for member in component_revisions(tx, asked).values()
        if not member.withdrawn_at and (member.public or _owns(caller, member))
    }
    for item_id, _ in closed_with_card(tx, list(members.values())):
        del members[item_id]
    return members


def _item_missing() -> ProblemError:
    return ProblemError("not_found", detail="A page item is unavailable.")


def _item_unpublished() -> ProblemError:
    return ProblemError(
        "request_invalid",
        detail="A published page takes only published items.",
        cause="item_unpublished",
    )


def _check_kind(body: Mapping[str, Any]) -> None:
    """Refuse a member that components of the kind of `body` do not have."""
    kind = body["kind"]
    if (kind in {"note", "page"} and "source" in body) or (kind != "page" and "items" in body):
        raise ProblemError(
            "request_invalid", detail="The source or items do not belong to this component kind."
        )
    if "select" in body and kind not in ROWS_KINDS:
        raise ProblemError(
            "request_invalid", detail="Only charts and tables take a selection.", pointer="/select"
        )
    if "view" in body and kind not in {"line", "bar"}:
        raise ProblemError(
            "request_invalid", detail="Only a line or bar component takes a view.", pointer="/view"
        )


def _tie_layout(body: dict[str, Any], items: tuple[PageItem, ...]) -> None:
    """Store the layout of `body` beside the ids of the items it lays out (`page_layout`).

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
        body["layout"] = page_layout(ids, layout)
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
    _check_kind(body)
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
    kept = owner is not None and owner.kind != "guest"
    cite_requested = kind == "citation" and current is None
    return Edit(
        actor_key=_actor(caller),
        dedup_key=key,
        component_id=current.id if current else None,
        base_seq=current.state_seq if current else 0,
        expected_owner=owner if current else None,
        owner=owner,
        address_key=caller.key if owner is None and current is None else None,
        editing_state=body,
        listed=listed,
        source_dataset=dataset,
        source_version=fixed,
        drawn_on=drawn,
        fallback=fallback,
        preserve_legacy_hold=preserve_legacy_hold,
        retention_checked=checked,
        versions=(drawn,) if kept and drawn is not None else (),
        saved_versions=saved,
        cite=fixed if cite_requested else None,
        counts=component_count_keys(caller, cite=cite_requested),
        items=items,
    )


@dataclass(slots=True)
class StoredAnswer:
    """The answer to a write whose change is stored, `None` until its commit has returned."""

    response: Response | None = None


@contextmanager
def _write_errors(
    runtime: DatasetsRuntime, stored: StoredAnswer, *, items: Sequence[PageItem] = ()
) -> Generator[None]:
    """Raise the problem of a write that fails. The one for a version that cannot be kept names
    those of the page's `items` saved on it."""
    try:
        yield
    except CountRefused as refused:
        raise component_count_problem(refused) from None
    except ComponentWithdrawn as exc:
        raise ProblemError("component_withdrawn", headers={"Cache-Tag": exc.component_id}) from None
    except keeping.VersionUnknown as exc:
        raise version_unknown(exc.version_id) from None
    except (keeping.VersionExpired, keeping.VersionWithdrawn) as exc:
        # A takedown that reaches the settlement of a stored change withdraws its component.
        stored.response = None
        with runtime.store.transaction(deadline=bounded_deadline(None)) as tx:
            places = [
                place
                for place, item in enumerate(items)
                if item.frame_spec_id
                and item.frame_content_version
                and _saved_version(tx, item.frame_spec_id, item.frame_content_version)
                == exc.version_id
            ]
            found = v2_versions.get_version(tx, exc.version_id)
            dataset = found.dataset_id if found else ""
            refused = version_problem(
                tx, dataset_id=dataset, version_id=exc.version_id, version=found
            )
        if refused is None and isinstance(exc, keeping.VersionWithdrawn):
            refused = ProblemError("version_withdrawn")
        elif refused is None:
            refused = ProblemError(
                "version_expired",
                detail="The source version expired.",
                next_requests=[rebuild_request(dataset, exc.version_id)] if dataset else [],
            )
        raise (_items_refused(dict.fromkeys(places, refused)) if places else refused) from None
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


async def _answer_write(write: Callable[..., None], **kwargs: Any) -> Response:
    """Run `write` and answer it.

    `write` puts its answer in the `StoredAnswer` it is passed as `stored` as soon as its commit
    returns. From then on a failure of any kind, in the settlement or the components timeout, is
    logged and answered with that response, so a stored change never comes back as an error.
    """
    stored = StoredAnswer()

    def run(**run_kwargs: Any) -> Response:
        write(stored=stored, **run_kwargs)
        assert stored.response is not None
        return stored.response

    try:
        return await _run_read(run, **kwargs)
    except Exception as exc:
        # The write's thread may outlive the timeout and change `stored`, so it is read once.
        answer = stored.response
        if answer is None:
            raise
        logger.warning(
            "component_write_answered_unsettled component_digest=%s cause=%s",
            key_digest("component", answer.headers["Cache-Tag"]),
            exc.code if isinstance(exc, ProblemError) else type(exc).__name__,
            exc_info=not isinstance(exc, ProblemError),
        )
        return answer


def _state_answer(stored: StoredComponent, *, window: Window, status: int = 200) -> Response:
    """The component as stored, with the validator the next write sends as `If-Match`."""
    component = stored.revision
    body = revision_body(stored, private=not component.public)
    body.pop("history", None)
    if component.withdrawn_at is not None:
        body["withdrawn"] = True
    return Response(
        encoded(response_body(body)),
        status_code=status,
        media_type="application/json",
        headers={
            "Cache-Control": validator_cache_control(CacheClass.NO_STORE),
            "Cache-Tag": component.id,
            "ETag": withdrawal_validator(component.id, component.state_seq),
            **window.headers(),
        },
    )


def _if_match(request: Request) -> str:
    values = request.headers.getlist("if-match")
    if not values:
        raise ProblemError(
            "precondition_required", detail="Send the component's strong ETag in If-Match."
        )
    return values[0] if len(values) == 1 else ""


def _conflict(component: ComponentRevision) -> ProblemError:
    """The refusal of a write under another state than that of `component`, as stored now."""
    current = withdrawal_validator(component.id, component.state_seq)
    return ProblemError(
        "edit_conflict",
        detail=_CONFLICT_DETAIL,
        headers={
            "Cache-Control": validator_cache_control(CacheClass.NO_STORE),
            "ETag": current,
        },
        current=current,
        next_requests=[{"method": "GET", "href": component_href(component.id)}],
    )


def _existing(store: DatasetStore, component_id: str, *, shown: bool = False) -> ComponentRevision:
    """The current revision of the component. With `shown`, one a read answers 404 for because its
    v1 card was withdrawn (`closed_with_card`) is missing here too."""
    if not COMPONENT_ID.fullmatch(component_id):
        raise missing()
    with store.transaction(deadline=bounded_deadline(None)) as tx:
        component = component_revision(tx, component_id)
        if component is None:
            raise missing()
        # A withdrawn component answers 410, as on a read.
        if shown and component.withdrawn_at is None and closed_with_card(tx, [component]):
            raise missing()
    return component


@dataclass(frozen=True, slots=True)
class _Member:
    """An item of a new page: how the page refers to it, the create that makes it when the page
    does, and the version the page keeps for it when it saves its drawing."""

    item: PageItem
    create: Edit | None = None
    version: str | None = None


@dataclass(frozen=True, slots=True)
class _Draft:
    """The component a new page makes for an item, and whether the page saves its drawing."""

    body: dict[str, Any]
    saved: bool


def _members(
    *,
    runtime: DatasetsRuntime,
    presentation: DatasetStore,
    caller: V2Caller,
    payload: dict[str, Any],
    key: str,
) -> list[_Member]:
    """The items of the page `payload` asks for, in order."""
    listed = payload.get("items", [])
    if not listed:
        return []
    if payload["kind"] != "page":
        raise ProblemError(
            "request_invalid", detail="Only a page can contain items.", pointer="/items"
        )
    named = {item if isinstance(item, str) else item.get("from") for item in listed} - {None}
    with presentation.transaction(deadline=bounded_deadline(None)) as tx:
        found = _visible_members(tx, caller, named, page_id=None)
    # A copy has no v1 card to lose its title with, so it takes none that may not be shown.
    shown = {
        component.id: component
        for component in without_withdrawn_titles(
            list(found.values()), presentation=presentation, datasets=runtime.store
        )
    }
    checked: list[_Member | _Draft] = []
    problems: dict[int, ProblemError] = {}
    for place, item in enumerate(listed):
        try:
            checked.append(
                _checked_item(
                    runtime, caller, shown, item, published=payload.get("published", True)
                )
            )
        except ProblemError as exc:
            problems[place] = exc
    if problems:
        raise _items_refused(problems)
    members: list[_Member] = []
    for place, item in enumerate(checked):
        if isinstance(item, _Draft):
            try:
                item = _made(
                    runtime=runtime,
                    caller=caller,
                    body=item.body,
                    key=_request_key([key, place]),
                    saved=item.saved,
                )
            except ProblemError as exc:
                raise _items_refused({place: exc}) from exc
        members.append(item)
    return members


def _checked_item(
    runtime: DatasetsRuntime,
    caller: V2Caller,
    shown: Mapping[str, ComponentRevision],
    item: str | Mapping[str, Any],
    *,
    published: bool,
) -> _Member | _Draft:
    """What a new page has for `item`, or the refusal of all that is known before anything is
    drawn. `shown` are the components the caller may put on it, and `published` is the page's."""
    if isinstance(item, Mapping) and "from" not in item:
        body = {"published": True, **{key: item[key] for key in item if key != "saved"}}
        if published and not body["published"]:
            raise _item_unpublished()
        _check_text(body)
        checked = _Draft(body, saved="saved" in item)
    else:
        component = shown.get(item if isinstance(item, str) else item["from"])
        if component is None:
            raise _item_missing()
        if published and not component.public:
            raise _item_unpublished()
        if isinstance(item, str):
            return _Member(PageItem(id=item))
        checked = _shown_as(runtime, caller, component, item)
    if isinstance(checked, _Draft):
        _check_kind(checked.body)
    return checked


def _shown_as(
    runtime: DatasetsRuntime,
    caller: V2Caller,
    component: ComponentRevision,
    item: Mapping[str, Any],
) -> _Member | _Draft:
    """The page item that shows `component` as `item` states it: `component` itself, or a copy
    `caller` owns where a word or the view differs, or where the item saves a drawing of another
    owner, who alone may keep it."""
    if item["revision"] != component.revision:
        raise ProblemError(
            "request_invalid", detail="The item changed. Read it again.", cause="item_changed"
        )
    saved = "saved" in item
    if saved and component.drawn_on is None and component.kind not in {"note", "page"}:
        raise ProblemError(
            "request_invalid", detail="The item has no drawing to save.", cause="item_undrawn"
        )
    changes = _changes(component, item)
    if not changes and not saved:
        return _Member(PageItem(id=component.id))
    if not changes and _owns(caller, component):
        return _saved(
            runtime,
            component_id=component.id,
            revision=component.revision,
            state=component.editing_state,
            drawn_on=component.drawn_on,
        )
    if component.kind in {"page", "citation"}:
        raise ProblemError(
            "request_invalid",
            detail="A page or a citation cannot be copied. Give its id to show it as it is.",
        )
    state = {
        name: component.editing_state[name]
        for name in EDITING_MEMBERS
        if name in component.editing_state
    }
    body = {**state, **changes, "kind": component.kind, "published": component.public}
    if saved and component.drawn_on is not None:
        body["source"] = {**body["source"], "version": component.drawn_on}
    if body.get("view") == component.kind:
        del body["view"]
    return _Draft(body, saved)


def _changes(component: ComponentRevision, item: Mapping[str, Any]) -> dict[str, Any]:
    """The title, text and view of `item` that differ from those of `component`, each within what
    a revision takes. A mapped component can hold longer words, which stay as they are."""
    own = {"title": "", "text": "", "view": component.kind, **component.editing_state}
    return _validate(
        {
            name: item[name]
            for name in ("title", "text", "view")
            if name in item and item[name] != own[name]
        },
        "ComponentPatch",
    )


def _made(
    *,
    runtime: DatasetsRuntime,
    caller: V2Caller,
    body: dict[str, Any],
    key: str,
    saved: bool,
) -> _Member:
    """The page item that shows a component made with the page from `body`, and with `saved` at the
    revision and version it is made at."""
    component_id = mint_v2_component_id()
    create = _candidate(runtime=runtime, caller=caller, body=body, key=key).model_copy(
        update={"component_id": component_id}
    )
    if not saved:
        return _Member(PageItem(id=component_id), create)
    member = _saved(
        runtime,
        component_id=component_id,
        revision=1,
        state=create.editing_state,
        drawn_on=create.drawn_on,
    )
    return replace(member, create=create)


def _saved(
    runtime: DatasetsRuntime,
    *,
    component_id: str,
    revision: int,
    state: Mapping[str, Any],
    drawn_on: str | None,
) -> _Member:
    """The page item that stays at `revision` of a component and at the version it draws there."""
    if drawn_on is None:
        return _Member(PageItem(id=component_id, revision=revision))
    dataset, version = state["source"]["dataset"], drawn_on
    old_dataset = state.get("legacy_frame_spec_id")
    old_version = state.get("legacy_frame_content_version")
    if isinstance(old_dataset, str) and isinstance(old_version, str):
        with runtime.store.transaction(deadline=bounded_deadline(None)) as tx:
            if _saved_version(tx, old_dataset, old_version) == version:
                dataset, version = old_dataset, old_version
    item = PageItem(
        id=component_id, revision=revision, frame_spec_id=dataset, frame_content_version=version
    )
    return _Member(item, version=drawn_on)


def _create(
    *,
    request: Request,
    runtime: DatasetsRuntime,
    presentation: DatasetStore,
    caller: V2Caller,
    payload: dict[str, Any],
    window: Window,
    stored: StoredAnswer,
) -> None:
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
                runtime=runtime,
                presentation=presentation,
                caller=caller,
                payload=payload,
                key=key,
                window=window,
                stored=stored,
            )
        except ProblemError as exc:
            # The key's component was withdrawn before its state was read. That frees the key,
            # so the second pass makes a new component, as a request sent later would.
            if exc.code != "component_withdrawn":
                raise
    raise ProblemError(
        "service_unavailable", detail="The component was withdrawn during the create. Retry it."
    )


def _create_or_replay(
    *,
    runtime: DatasetsRuntime,
    presentation: DatasetStore,
    caller: V2Caller,
    payload: dict[str, Any],
    key: str,
    window: Window,
    stored: StoredAnswer,
) -> None:
    body = {"published": True, **payload}
    if body.get("listed") is False:
        body.pop("listed")
    body_hash = _request_key(body)

    def committed(written: WriteResult, after: StoredComponent) -> None:
        _visible(after.revision, caller)
        response = _state_answer(after, window=window, status=200 if written.replayed else 201)
        response.headers["Location"] = component_href(written.component_id)
        stored.response = response

    with _write_errors(runtime, stored):
        previous = replay_component_write(
            presentation=presentation,
            datasets=runtime.store,
            copies=_copies(runtime),
            deadline=bounded_deadline(None),
            actor_key=_actor(caller),
            dedup_key=key,
            body_hash=body_hash,
            owner=_owner_model(_owner(caller)),
            on_commit=committed,
        )
        if previous is not None:
            return
        members = _members(
            runtime=runtime, presentation=presentation, caller=caller, payload=payload, key=key
        )
        items = tuple(member.item for member in members)
        creates = [member.create for member in members if member.create is not None]
        if "items" in body:
            body["items"] = [item.id for item in items]
        root = _candidate(runtime=runtime, caller=caller, body=body, key=key, items=items)
        update: dict[str, Any] = {"body_hash": body_hash}
        if creates:
            update["component_id"] = mint_v2_component_id()
        if saved := {member.version for member in members if member.version is not None}:
            update["versions"] = tuple(sorted(saved))
    with _write_errors(runtime, stored, items=items):
        write_components(
            presentation=presentation,
            datasets=runtime.store,
            copies=_copies(runtime),
            deadline=bounded_deadline(None),
            # The page's foreign keys refer to the items this batch inserts before it.
            edits=[*creates, root.model_copy(update=update)],
            on_commit=committed,
        )


def _change(
    *,
    runtime: DatasetsRuntime,
    presentation: DatasetStore,
    caller: V2Caller,
    component: ComponentRevision,
    match: str,
    key: str,
    edits: Callable[[], Sequence[Edit]],
    window: Window,
    stored: StoredAnswer,
    withdraws: bool = False,
) -> None:
    """Store `edits` of `component` under the `If-Match` value `match`, or confirm the request
    `key` names, which an earlier call stored. An edit is confirmed only while the state it stored
    still stands."""

    def committed(written: WriteResult, after: StoredComponent) -> None:
        if written.replayed and not withdraws:
            _visible(after.revision, caller)
            if after.revision.state_seq != written.state_seq:
                raise _conflict(after.revision)
        stored.response = _state_answer(after, window=window)

    try:
        with _write_errors(runtime, stored):
            previous = replay_component_write(
                presentation=presentation,
                datasets=runtime.store,
                copies=_copies(runtime),
                deadline=bounded_deadline(None),
                actor_key=_actor(caller),
                dedup_key=key,
                component_id=component.id,
                operation="withdraw" if withdraws else "edit",
                on_commit=committed,
            )
            if previous is not None:
                return
            if component.withdrawn_at is not None:
                raise ProblemError("component_withdrawn", headers={"Cache-Tag": component.id})
            _check_state(component, match)
            batch = edits()
        # The component's own edit is the last of its batch.
        with _write_errors(runtime, stored, items=batch[-1].items):
            write_components(
                presentation=presentation,
                datasets=runtime.store,
                copies=_copies(runtime),
                deadline=bounded_deadline(None),
                edits=batch,
                on_commit=committed,
            )
    except (EditConflict, LegacyOutOfDate):
        now = _existing(presentation, component.id)
        _visible(now, caller)
        raise _conflict(now) from None


def _withdraw(
    *,
    request: Request,
    runtime: DatasetsRuntime,
    presentation: DatasetStore,
    caller: V2Caller,
    component_id: str,
    window: Window,
    stored: StoredAnswer,
) -> None:
    _required_owner(caller)
    component = _existing(presentation, component_id)
    if not _owns(caller, component):
        raise missing()
    match = _if_match(request)
    key = _request_key({"if_match": match})
    owner = _owner_model(_owner(caller))
    withdrawal = Edit(
        actor_key=_actor(caller),
        dedup_key=key,
        component_id=component_id,
        operation="withdraw",
        base_seq=component.state_seq,
        expected_owner=owner,
        owner=owner,
    )
    _change(
        runtime=runtime,
        presentation=presentation,
        caller=caller,
        component=component,
        match=match,
        key=key,
        edits=lambda: [withdrawal],
        window=window,
        stored=stored,
        withdraws=True,
    )


def _check_state(component: ComponentRevision, match: str) -> None:
    """Refuse a write whose `If-Match` names a state other than the stored state of
    `component` (`components.matched_state`). Only the state part counts, so a write never
    draws the component to compare a validator, and a change in its drawing or labels alone
    never refuses one.

    Raises:
        ProblemError: `412 edit_conflict` with the current withdrawal validator.
    """
    if matched_state(match) != state_part(component.id, component.state_seq):
        raise _conflict(component)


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


def _with_readers(tx: Transaction, items: Collection[PageItem]) -> set[tuple[str, int | None]]:
    """Those of `items` that readers of a page can see, or could until they were withdrawn, which
    leaves an item its place."""
    found = component_revisions(tx, [(item.id, item.revision) for item in items])
    return {
        ref for ref, member in found.items() if member.public or member.withdrawn_at is not None
    }


def _edited_items(
    tx: Transaction,
    caller: V2Caller,
    page: ComponentRevision,
    refs: tuple[PageItem, ...],
    requested: list[str],
    *,
    published: bool,
) -> tuple[PageItem, ...]:
    """The items `requested` of `page`, which has `refs` and is `published` with them. Distinct
    drawings of the same card keep their saved order, and an item the page has already shown its
    readers keeps its place."""
    saved: dict[str, deque[PageItem]] = defaultdict(deque)
    for item in refs:
        saved[item.id].append(item)
    counts = Counter(requested)
    shown = set(saved) if page.public else set()
    added = counts.keys() - saved.keys()
    for item_id in _visible_members(tx, caller, added, page_id=page.id):
        saved[item_id].append(PageItem(id=item_id))
    for item_id, count in counts.items():
        drawings = saved[item_id]
        if len(drawings) != count and len(set(drawings)) > 1:
            raise ProblemError(
                "request_invalid",
                detail="Keep all occurrences of a card with different saved drawings or remove them all.",
                pointer="/items",
            )
    unshown = [item for item_id in counts.keys() - shown for item in saved[item_id]]
    with_readers = _with_readers(tx, unshown) if published else set()
    result: list[PageItem] = []
    problems: dict[int, ProblemError] = {}
    for place, item_id in enumerate(requested):
        drawings = saved[item_id]
        if item_id == page.id:
            problems[place] = ProblemError(
                "request_invalid", detail="A page cannot contain itself."
            )
        elif not drawings:
            problems[place] = _item_missing()
        else:
            item = drawings.popleft() if len(drawings) > 1 else drawings[0]
            if published and item_id not in shown and (item.id, item.revision) not in with_readers:
                problems[place] = _item_unpublished()
            result.append(item)
    if problems:
        raise _items_refused(problems)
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
        live = [(item.id, item.revision) for item in refs if item.revision is None]
        originals = {each.id: each for each in component_revisions(tx, live).values()}
        closed = closed_with_card(tx, list(originals.values()))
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


def _edited(
    *,
    runtime: DatasetsRuntime,
    presentation: DatasetStore,
    caller: V2Caller,
    component: ComponentRevision,
    body: dict[str, Any],
    key: str,
    items: tuple[PageItem, ...] = (),
    items_changed: bool = False,
    fixed_versions: tuple[str, ...] = (),
    preserve_legacy_hold: bool = False,
) -> Edit:
    """The edit that stores `body`, and on a page `items`, as the next revision of `component`.
    `fixed_versions` are the versions the same batch fixes its items on."""
    edit = _candidate(
        runtime=runtime,
        caller=caller,
        body=body,
        key=key,
        current=component,
        items=items,
        items_changed=items_changed,
        preserve_legacy_hold=preserve_legacy_hold,
    )
    if component.kind != "page" or (edit.owner is None and not preserve_legacy_hold):
        return edit
    # Keep the mapped archive and record guest frames for the move at sign-in.
    archived = _mapped_frames(presentation, component.id)
    with runtime.store.transaction(deadline=bounded_deadline(None)) as tx:
        saved = archived | {
            _saved_version(tx, item.frame_spec_id, item.frame_content_version)
            for item in items
            if item.frame_spec_id and item.frame_content_version
        }
        carried = v2_versions.saved_frames(tx, sorted(saved)).keepable
    kept = tuple(sorted(carried.union(fixed_versions)))
    # Keep archived references in the index. The reservation refuses a frozen item's drawing
    # that cannot be kept.
    return edit.model_copy(
        update={
            "versions": kept,
            "saved_versions": kept,
            "snapshot_versions": tuple(sorted(saved.union(fixed_versions))),
        }
    )


def _writable(
    presentation: DatasetStore, caller: V2Caller, component_id: str, *, curates: bool = False
) -> ComponentRevision:
    """The component `caller` may revise: its owner, or with `curates` a curator of a public one."""
    if not curates:
        _required_owner(caller)
    component = _existing(presentation, component_id, shown=True)
    if not (curates and component.public) and not _owns(caller, component):
        raise missing()
    if component.withdrawn_at is not None:
        raise ProblemError("component_withdrawn", headers={"Cache-Tag": component.id})
    if component.kind == "citation":
        raise ProblemError(
            "request_invalid", detail="A citation is not revised. DELETE removes it."
        )
    return component


def _revise(
    *,
    request: Request,
    runtime: DatasetsRuntime,
    presentation: DatasetStore,
    caller: V2Caller,
    component_id: str,
    patch: dict[str, Any],
    window: Window,
    stored: StoredAnswer,
) -> None:
    _listed(caller, patch)
    curates = patch.keys() == {"listed"}
    component = _writable(presentation, caller, component_id, curates=curates)
    match = _if_match(request)
    key = _request_key([component_id, match, patch])

    def edits() -> list[Edit]:
        body = _merged(component, patch)
        items = saved = ()
        if component.kind == "page":
            with presentation.transaction(deadline=bounded_deadline(None)) as tx:
                saved = _saved_items(tx, component)
                items = _edited_items(
                    tx,
                    caller,
                    component,
                    saved,
                    patch.get("items", [item.id for item in saved]),
                    published=body.get("published", True),
                )
        edit = _edited(
            runtime=runtime,
            presentation=presentation,
            caller=caller,
            component=component,
            body=body,
            key=key,
            items=items,
            items_changed=items != saved,
            preserve_legacy_hold=curates
            and component.owner is None
            and any(
                name in component.editing_state
                for name in ("legacy_component_id", "legacy_share_id")
            ),
        )
        if component.public and patch == {"published": False}:
            # A takedown is not counted, as a DELETE is not. Any other member stores an edit, and
            # a repeat on a private component takes nothing down, so both count.
            edit = edit.model_copy(update={"counts": ()})
        return [edit]

    _change(
        runtime=runtime,
        presentation=presentation,
        caller=caller,
        component=component,
        match=match,
        key=key,
        edits=edits,
        window=window,
        stored=stored,
    )


def _fix(
    *,
    request: Request,
    runtime: DatasetsRuntime,
    presentation: DatasetStore,
    caller: V2Caller,
    component_id: str,
    payload: dict[str, Any],
    window: Window,
    stored: StoredAnswer,
) -> None:
    """Fix a live component on the version it draws, and on a page each item the caller owns, in
    one batch."""
    component = _writable(presentation, caller, component_id)
    strict = "require_snapshot" in payload
    if strict and component.kind != "page":
        raise ProblemError(
            "request_invalid",
            detail="Use require_snapshot on a page.",
            pointer="/require_snapshot",
        )
    if component.kind == "note":
        raise ProblemError("request_invalid", detail="A note has no frame to fix.")
    match = _if_match(request)
    key = _request_key(["fix", component_id, match, payload])

    def edits() -> list[Edit]:
        body = _merged(component, {})
        saved: tuple[PageItem, ...] = ()
        items: tuple[PageItem, ...] = ()
        item_edits: list[Edit] = []
        versions: tuple[str, ...] = ()
        if component.kind == "page":
            with presentation.transaction(deadline=bounded_deadline(None)) as tx:
                legacy_share = component.editing_state.get("legacy_share_id")
                if (
                    strict
                    and isinstance(legacy_share, str)
                    and current_alias(tx, legacy_share) != component.id
                ):
                    raise LegacyOutOfDate
                saved = _saved_items(tx, component)
            items, item_edits, versions = _fix_items(
                runtime=runtime, presentation=presentation, caller=caller, refs=saved, key=key
            )
            if strict:
                with presentation.transaction(deadline=bounded_deadline(None)) as tx:
                    live = live_pages(
                        tx, {component.id: [(item.id, item.revision) for item in items]}
                    )
                if live:
                    raise ProblemError(
                        "request_invalid",
                        detail="Every page item must have a fixed revision.",
                        pointer="/require_snapshot",
                    )
        else:
            _fixed_source(runtime, body, component)
        page = _edited(
            runtime=runtime,
            presentation=presentation,
            caller=caller,
            component=component,
            body=body,
            key=key,
            items=items,
            items_changed=items != saved,
            fixed_versions=versions,
        )
        # The page's foreign keys refer to the item revisions this batch inserts before it.
        return [*item_edits, page]

    _change(
        runtime=runtime,
        presentation=presentation,
        caller=caller,
        component=component,
        match=match,
        key=key,
        edits=edits,
        window=window,
        stored=stored,
    )


def component_writes_router(
    *,
    presentation: Callable[[], DatasetStore],
    datasets: Callable[[], DatasetsRuntime],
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
            return await _answer_write(
                _create,
                request=request,
                runtime=runtime,
                presentation=presentation(),
                caller=admitted.caller,
                payload=payload,
                window=admitted.window,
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
            )

    @router.post("/v2/components/{component_id}/fix")
    async def fix_component(request: Request, component_id: str) -> Response:
        with _refusal_logged("FIX", component_id=component_id):
            _check_origin(request, origins)
            runtime = datasets()
            admitted = await _admission(runtime).admit(request, WRITE_CLASS, count_daily=False)
            payload = _validate(await checked(request), "ComponentFixRequest")
            return await _answer_write(
                _fix,
                request=request,
                runtime=runtime,
                presentation=presentation(),
                caller=admitted.caller,
                component_id=component_id,
                payload=payload,
                window=admitted.window,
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
