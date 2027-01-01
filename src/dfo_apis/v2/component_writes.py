"""Validate component mutations and submit them through the settlement protocol.

Every write answers with the component as its commit left it, in the form an owner's listing gives
it. The answer has no drawing, and a GET draws the component. A new source or selection is drawn
before the commit, so a write stores none that a read would refuse.
"""

from __future__ import annotations

import logging
import re
import traceback
from collections.abc import Awaitable, Callable, Collection, Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache
from typing import Any

from fastapi import APIRouter, Request, Response
from jsonschema import ValidationError

from dfo_apis.contract import code_rules, document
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
    replay_component_write,
    write_components,
)
from dfo_apis.presentation.store.ids import mint_v2_component_id
from dfo_apis.presentation.store.v2_component_reads import (
    ComponentRevision,
    StoredComponent,
    live_pages,
)
from dfo_apis.presentation.store.v2_components import LegacyOutOfDate, SubjectInactive
from dfo_apis.presentation.wire.headers import WRITE_TOKEN_HEADER
from dfo_apis.stores.artifacts.named import NamedCopies
from dfo_apis.stores.database import v2_versions
from dfo_apis.stores.database.component_counts import CountRefused
from dfo_apis.stores.database.errors import STORE_FAILURES
from dfo_apis.stores.database.store import DatasetStore
from dfo_apis.v2.access import scope_challenge
from dfo_apis.v2.caching import CacheClass
from dfo_apis.v2.callers import V2Caller, component_caller
from dfo_apis.v2.checks import check_request_origin, json_body
from dfo_apis.v2.component_access import (
    actor_key,
    check_listed,
    check_visible,
    component_owner,
    existing_component,
    matched_state,
    missing,
    owner_model,
    owns,
    require_owner,
    state_part,
    validator_cache_control,
    withdrawal_validator,
    writable_component,
)
from dfo_apis.v2.component_edits import (
    checked_body,
    component_edit,
    fix_source,
    item_frame,
    merged_state,
    original_versions,
    request_key,
    revision_edit,
    saved_versions,
)
from dfo_apis.v2.component_page import response_body, revision_body
from dfo_apis.v2.component_render import encoded
from dfo_apis.v2.components import component_href, run_read
from dfo_apis.v2.known import set_aside_datasets
from dfo_apis.v2.limits.admission import Admission
from dfo_apis.v2.limits.ledger import (
    WRITE_CLASS,
    Window,
    component_count_problem,
)
from dfo_apis.v2.page_items import (
    edited_items,
    fixed_items,
    items_refused,
    new_items,
    saved_items,
)
from dfo_apis.v2.problems import ProblemError
from dfo_apis.v2.runtime import DatasetsRuntime
from dfo_apis.v2.stored_shares import withdraw_with_token
from dfo_apis.v2.versions import (
    rebuild_request,
    version_problem,
    version_unknown,
)
from dfo_data_tools.platform.telemetry.job_output import key_digest

logger = logging.getLogger(__name__)
_IDEMPOTENCY_KEY = re.compile(r"[A-Za-z0-9_-]{16,128}")
_TAKEDOWN = {"published": False}
"""The patch that takes a published component down."""
_CONFLICT_DETAIL = "The component changed since you read it. Read it again, then send the change."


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
    """The first exception behind `exc`, found by following each `__cause__` or `__context__`. A
    chain that comes back to an exception ends at the last new one."""
    seen = {id(exc)}
    while (earlier := exc.__cause__ or exc.__context__) is not None and id(earlier) not in seen:
        seen.add(id(earlier))
        exc = earlier
    return exc


@contextmanager
def _refusal_logged(route: str, *, component_id: str | None = None) -> Generator[None]:
    """Log `component_write_refused` at info for a write refused as the caller's mistake, a 4xx.

    The line has the problem's code and pointer. Its cause is the one the problem states
    (`ProblemError.cause`), or else the class of the first exception (`_origin`), with the schema
    keyword a body breaks. The line also has the function that raised that exception and the pointer
    that the exception names. The text of a refusal can quote the request, so the line leaves it
    out."""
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


@dataclass(slots=True)
class StoredAnswer:
    """The answer to a write whose change is stored, `None` until its commit has returned."""

    response: Response | None = None


@contextmanager
def _write_errors(
    runtime: DatasetsRuntime, stored: StoredAnswer, *, items: Sequence[PageItem] = ()
) -> Generator[None]:
    """Raise the problem of a write that fails. The problem for an expired or withdrawn version
    names those of the page's `items` that are saved on that version."""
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
        with runtime.store.transaction() as tx:
            frames = [item_frame(item) for item in items]
            versions = saved_versions(tx, {frame for frame in frames if frame is not None})
            places = [
                place
                for place, frame in enumerate(frames)
                if frame is not None and versions[frame] == exc.version_id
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
        raise (items_refused(dict.fromkeys(places, refused)) if places else refused) from None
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
    """Run `write` and return its response.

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
        return await run_read(run, **kwargs)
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


def _state_answer(
    stored: StoredComponent, *, set_aside: Collection[str], window: Window, status: int = 200
) -> Response:
    """The component as stored, with the validator the next write sends as `If-Match`.
    `set_aside` is as `response_body` takes it."""
    component = stored.revision
    body = revision_body(stored, private=not component.public)
    body.pop("history", None)
    if component.withdrawn_at is not None:
        body["withdrawn"] = True
    return Response(
        encoded(response_body(body, set_aside=set_aside)),
        status_code=status,
        media_type="application/json",
        headers={
            "Cache-Control": validator_cache_control(CacheClass.NO_STORE),
            "Cache-Tag": component.id,
            "ETag": withdrawal_validator(component.id, component.state_seq),
            **window.headers(),
        },
    )


def _source_dataset(component: ComponentRevision) -> str | None:
    return (component.editing_state.get("source") or {}).get("dataset")


def _store_answer(
    stored: StoredAnswer,
    after: StoredComponent,
    *,
    runtime: DatasetsRuntime,
    set_aside: Collection[str] | None,
    answer: Callable[[Collection[str]], Response],
) -> None:
    """Put `answer` to the committed `after` in `stored`. `set_aside` has the datasets read before
    the write, or is `None` for a request that an earlier call sent, which reads them here. The
    answer is stored before that read and stands where the read fails, with the source linked as if
    its dataset were not set aside. The failure stays here, since the write settles after this."""
    stored.response = answer(set_aside or ())
    if set_aside is not None:
        return
    try:
        found = set_aside_datasets(runtime.store, {_source_dataset(after.revision)})
    except STORE_FAILURES:
        logger.warning(
            "component_write_answered_without_set_aside component_digest=%s",
            key_digest("component", after.revision.id),
            exc_info=True,
        )
        return
    stored.response = answer(found)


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
    if payload["kind"] == "citation" and not has_account(owner_model(component_owner(caller))):
        raise ProblemError(
            "unauthenticated",
            detail="A citation needs a signed-in account or the website's first-party token.",
            headers=scope_challenge("components"),
        )
    check_listed(caller, payload)
    key = request_key({"key": _idempotency_key(request)})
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
    body_hash = request_key(body)

    set_aside: set[str] | None = None

    def committed(written: WriteResult, after: StoredComponent) -> None:
        check_visible(after.revision, caller)

        def linked(aside: Collection[str]) -> Response:
            status = 200 if written.replayed else 201
            response = _state_answer(after, set_aside=aside, window=window, status=status)
            response.headers["Location"] = component_href(written.component_id)
            return response

        _store_answer(stored, after, runtime=runtime, set_aside=set_aside, answer=linked)

    with _write_errors(runtime, stored):
        previous = replay_component_write(
            presentation=presentation,
            datasets=runtime.store,
            copies=_copies(runtime),
            allowances=runtime.pin_allowances(),
            actor_key=actor_key(caller),
            dedup_key=key,
            body_hash=body_hash,
            owner=owner_model(component_owner(caller)),
            on_commit=committed,
        )
        if previous is not None:
            return
        members = new_items(
            runtime=runtime, presentation=presentation, caller=caller, payload=payload, key=key
        )
        items = tuple(member.item for member in members)
        creates = [member.create for member in members if member.create is not None]
        if "items" in body:
            body["items"] = [item.id for item in items]
        root = component_edit(runtime=runtime, caller=caller, body=body, key=key, items=items)
        update: dict[str, Any] = {"body_hash": body_hash}
        if creates:
            update["component_id"] = mint_v2_component_id()
        if saved := {member.version for member in members if member.version is not None}:
            update["versions"] = tuple(sorted(saved))
        set_aside = set_aside_datasets(runtime.store, {root.source_dataset})
    with _write_errors(runtime, stored, items=items):
        write_components(
            presentation=presentation,
            datasets=runtime.store,
            copies=_copies(runtime),
            allowances=runtime.pin_allowances(),
            # The page's foreign keys refer to the items this batch inserts before it.
            edits=[*creates, root.model_copy(update=update)],
            on_commit=committed,
        )


_CHANGE_ATTEMPTS = 3
"""How often a change is tried while other writes to the items of its page overtake it."""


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
    """Store `edits` of `component` under the `If-Match` value `match`. Where an earlier call
    stored the request that `key` names, confirm that request. An edit is confirmed only while the
    state it stored still stands. Where another write changed an item of the page and left the page
    itself as `component` has it, `match` still holds, and the edits are made again."""
    set_aside: set[str] | None = None

    def committed(written: WriteResult, after: StoredComponent) -> None:
        if written.replayed and not withdraws:
            check_visible(after.revision, caller)
            if after.revision.state_seq != written.state_seq:
                raise _conflict(after.revision)
        _store_answer(
            stored,
            after,
            runtime=runtime,
            set_aside=set_aside,
            answer=lambda aside: _state_answer(after, set_aside=aside, window=window),
        )

    for _ in range(_CHANGE_ATTEMPTS):
        try:
            with _write_errors(runtime, stored):
                previous = replay_component_write(
                    presentation=presentation,
                    datasets=runtime.store,
                    copies=_copies(runtime),
                    allowances=runtime.pin_allowances(),
                    actor_key=actor_key(caller),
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
                # A withdrawal names no source, and its answer shows the component's.
                set_aside = set_aside_datasets(
                    runtime.store, {batch[-1].source_dataset, _source_dataset(component)}
                )
            # The component's own edit is the last of its batch.
            with _write_errors(runtime, stored, items=batch[-1].items):
                write_components(
                    presentation=presentation,
                    datasets=runtime.store,
                    copies=_copies(runtime),
                    allowances=runtime.pin_allowances(),
                    edits=batch,
                    on_commit=committed,
                )
                return
        except (EditConflict, LegacyOutOfDate) as conflict:
            now = existing_component(presentation, component.id)
            check_visible(now, caller)
            if isinstance(conflict, LegacyOutOfDate) or now.state_seq != component.state_seq:
                raise _conflict(now) from None
    raise ProblemError(
        "service_unavailable", detail="Items of the page changed during the edit. Retry it."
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
) -> None:
    require_owner(caller)
    component = existing_component(presentation, component_id)
    if not owns(caller, component):
        raise missing()
    match = _if_match(request)
    key = request_key({"if_match": match})
    owner = owner_model(component_owner(caller))
    withdrawal = Edit(
        actor_key=actor_key(caller),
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
    `component` (`component_access.matched_state`). Only the state part counts, so a write never
    draws the component to compare a validator, and a change in its drawing or labels alone
    never refuses one.

    Raises:
        ProblemError: `412 edit_conflict` with the current withdrawal validator.
    """
    if matched_state(match) != state_part(component.id, component.state_seq):
        raise _conflict(component)


def _revise(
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
    check_listed(caller, payload)
    curates = payload.keys() == {"listed"}
    component = writable_component(presentation, caller, component_id, curates=curates)
    match = _if_match(request)
    key = request_key([component_id, match, payload])

    def edits() -> list[Edit]:
        body = merged_state(component, payload)
        items = saved = ()
        if component.kind == "page":
            with presentation.transaction() as tx:
                saved = saved_items(tx, component)
                items = edited_items(
                    tx,
                    caller,
                    component,
                    saved,
                    payload.get("items", [item.id for item in saved]),
                    published=body.get("published", True),
                )
        edit = revision_edit(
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
        if payload == _TAKEDOWN:
            # A takedown is not counted, as a DELETE is not. Any other member stores an edit, and
            # a repeat on a private component takes nothing down, so both count. The route has
            # counted the daily call of every other patch.
            if component.public:
                edit = edit.model_copy(update={"counts": ()})
            else:
                runtime.ledger().count_call(caller)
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
    component = writable_component(presentation, caller, component_id)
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
    key = request_key(["fix", component_id, match, payload])

    def edits() -> list[Edit]:
        body = merged_state(component, {})
        saved: tuple[PageItem, ...] = ()
        items: tuple[PageItem, ...] = ()
        item_edits: list[Edit] = []
        versions: tuple[str, ...] = ()
        if component.kind == "page":
            with presentation.transaction() as tx:
                legacy_share = component.editing_state.get("legacy_share_id")
                if (
                    strict
                    and isinstance(legacy_share, str)
                    and current_alias(tx, legacy_share) != component.id
                ):
                    raise LegacyOutOfDate
                saved = saved_items(tx, component)
            items, item_edits, versions = fixed_items(
                runtime=runtime, presentation=presentation, caller=caller, refs=saved, key=key
            )
            if strict:
                with presentation.transaction() as tx:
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
            fix_source(body, component, originals=original_versions(runtime, [body]))
        page = revision_edit(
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

    async def answer(
        request: Request,
        *,
        route: str,
        write: Callable[..., None],
        body: Callable[[Request], Awaitable[object]] | None = None,
        schema: str = "",
        **kwargs: Any,
    ) -> Response:
        """Admit `request` and answer it with `write`. A refusal at any step is logged under
        `route`. A write with a `body` takes it as `payload`, checked against `schema`. The daily
        call of an API key is counted here, a refused body's included, for every write but a
        DELETE and a patch that is `_TAKEDOWN`, which `_revise` counts when it takes nothing
        down."""
        with _refusal_logged(route, component_id=kwargs.get("component_id")):
            check_request_origin(request, origins)
            runtime = datasets()
            admission = _admission(runtime)
            admitted = await admission.admit(
                request, WRITE_CLASS, count_daily=False, count_calls=False
            )
            if body is not None:
                payload = None
                try:
                    payload = checked_body(await body(request), schema)
                finally:
                    if payload != _TAKEDOWN:
                        await admission.count_call(admitted.caller)
                kwargs["payload"] = payload
            return await _answer_write(
                write,
                request=request,
                runtime=runtime,
                presentation=presentation(),
                caller=admitted.caller,
                window=admitted.window,
                **kwargs,
            )

    @router.post("/v2/components")
    async def create_component(request: Request) -> Response:
        return await answer(
            request, route="POST", write=_create, body=checked, schema="ComponentCreateRequest"
        )

    @router.patch("/v2/components/{component_id}")
    async def revise_component(request: Request, component_id: str) -> Response:
        return await answer(
            request,
            route="PATCH",
            write=_revise,
            body=checked_patch,
            schema="ComponentPatch",
            component_id=component_id,
        )

    @router.post("/v2/components/{component_id}/fix")
    async def fix_component(request: Request, component_id: str) -> Response:
        return await answer(
            request,
            route="FIX",
            write=_fix,
            body=checked,
            schema="ComponentFixRequest",
            component_id=component_id,
        )

    @router.delete("/v2/components/{component_id}")
    async def withdraw_component(request: Request, component_id: str) -> Response:
        if (token := request.headers.get(WRITE_TOKEN_HEADER)) is not None:
            with _refusal_logged("DELETE", component_id=component_id):
                check_request_origin(request, origins)
                runtime = datasets()
                # The write token is the proof, so a caller with no account is admitted too.
                admitted = await runtime.admission.admit(
                    request, WRITE_CLASS, count_daily=False, count_calls=False
                )
                tags = await withdraw_with_token(
                    request,
                    runtime=runtime,
                    presentation=presentation(),
                    component_id=component_id,
                    token=token,
                )
            return Response(
                status_code=204,
                headers={
                    "Cache-Control": CacheClass.NO_STORE.cache_control,
                    "Cache-Tag": ",".join(tags),
                    **admitted.window.headers(),
                },
            )
        return await answer(request, route="DELETE", write=_withdraw, component_id=component_id)

    return router
