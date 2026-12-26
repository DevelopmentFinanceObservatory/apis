"""The component readers, mounted independently of durable writes.

`components_router` serves routes 17 and 18. Route 18 takes no `view=`, which answers `400
request_invalid` naming the parameter. `component_drawing_router` serves the first-party
`GET /internal/presentation/components/{id}/drawing?revision=&expand=items`, the component body
with its saved drawing, and with `expand=items` those of a page's items, in the `no-store` class,
for a caller whose principal holds the `refresh` grant (`service.first_party_route_class`). The
visitor token beside the principal names the reader, so an owner reads an unpublished component. An
old component id answers `308` to the drawing of the id it maps to. Route 18's JSON leaves out
`payload.chart`, which only the drawing serves. Every response names a source's dataset as a dataset
reference, `{id, href}`, where a request names it by id.

`component_legacy_router` serves the first-party
`GET /internal/presentation/components/{id}/legacy?revision=`, under the same grant: the
original public drawing of a component mapped from a v1 card (`legacy_card_projection`), in
the `no-store` class. It takes the component's id or the card's old `cmp_` id, whose saved
revision it translates, and answers both with the same body and no redirect. It reads public
components only, so it needs no visitor token, and answers `404 not_found` for a private
component, an old id that is not a card's, and a component with no exact original drawing.
"""

from __future__ import annotations

import asyncio
import functools
import logging
import re
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Annotated, Any, Literal, cast

import pg8000.exceptions
from dfo_spec_kit.identity import IdentityError
from fastapi import APIRouter, Query, Request, Response
from pydantic import AwareDatetime
from starlette.responses import RedirectResponse

from dfo_apis.contract import header_const
from dfo_apis.datasets.admission.principals import (
    Grant,
    Principal,
    Principals,
    granted_route_class,
)
from dfo_apis.datasets.analysis.builds.frame_facts import holds_positions
from dfo_apis.datasets.serving.builds.refusals import Refusal
from dfo_apis.datasets.serving.builds.staleness import StaleReason, dataset_stale_reasons
from dfo_apis.datasets.wire.shared_amounts import REFUSED_REASONS
from dfo_apis.presentation.components.mapping import current_alias, current_card_projection
from dfo_apis.presentation.components.selection import counted_row
from dfo_apis.presentation.config import PRESENTATION_COMPONENTS_TIMEOUT_SECONDS
from dfo_apis.presentation.shares.mapped_titles import closed_with_card, without_withdrawn_titles
from dfo_apis.presentation.store.v2_component_reads import (
    ComponentRevision,
    OwnerKind,
    ReadPageItem,
    StoredComponent,
    component_revision,
    historical_page_drawings,
    list_components,
    listing_details,
    mapped_revision,
    sample_components,
    stored_revision,
)
from dfo_apis.presentation.store.v2_components import hidden_legacy_share
from dfo_apis.stores.database import v2_versions
from dfo_apis.stores.database.errors import DatasetStoreError, PoolTimeoutError
from dfo_apis.stores.database.pinned_map import (
    equivalent_frame_versions,
    pinned_version_under,
)
from dfo_apis.stores.database.store import DatasetStore, LiveDatasetStore
from dfo_apis.stores.specs.errors import StoredBytesMismatch
from dfo_apis.v2.builds import serving_release
from dfo_apis.v2.caching import CacheClass, cached_response
from dfo_apis.v2.callers import Tier, V2Caller
from dfo_apis.v2.component_compatibility import legacy_card_projection, read_legacy_card_record
from dfo_apis.v2.component_export import component_csv, component_png
from dfo_apis.v2.component_render import (
    ROW_ENVELOPE_BYTES,
    ComponentPreview,
    LegacyFrames,
    attach_drawing,
    attach_saved_history,
    component_draw_scope,
    description_deadline,
    encoded,
    limited,
    mark_withdrawn_history,
    stating_ranks,
)
from dfo_apis.v2.jobs import json_response
from dfo_apis.v2.limits.ledger import READ_HEAVY_CLASS, Window
from dfo_apis.v2.problems import ProblemError, problem_body
from dfo_apis.v2.runtime import DatasetsRuntime
from dfo_apis.v2.service import first_party_route_class, refuse_view
from dfo_apis.v2.versions import dataset_ref, decode_page_token, encode_page_token, wire_time
from dfo_apis.v2.work import blocking
from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline, request_deadline
from dfo_data_tools.platform.web.static_response import strong_etag

SAMPLE_PATH = "/internal/components/sample"
DRAWING_PATH = "/internal/presentation/components/{component_id}/drawing"
LEGACY_PATH = "/internal/presentation/components/{component_id}/legacy"

_COMPONENT_ID = re.compile(r"comp_[0-9A-HJKMNP-TV-Z]{26}")
_OLD_ID = re.compile(r"(?:cmp_[0-9A-HJKMNP-TV-Z]{26}|[A-Za-z0-9]{8})")
EDITING_MEMBERS = ("view", "title", "text", "source", "select")

PAGE_DRAWING_BYTES = 8 * 1024 * 1024
"""The most bytes the items of a page have together in one read of its drawings."""

_PAGE_TOO_LARGE = "The component response must fit in 2 MiB. Read its items separately."
# The problems of an item that leave its id in place on a page. Any other refuses the page.
_ITEM_PROBLEMS = frozenset(
    {
        "component_withdrawn",
        "version_expired",
        "version_withdrawn",
        "version_replaced",
        "version_unknown",
        "not_found",
        "binding_invalid",
        "select_limit_exceeded",
    }
)
# The longest a read waits to state `drawn_on.stale`, inside its own deadline.
_FRESHNESS_SECONDS = 1.0

logger = logging.getLogger(__name__)


_ITEM_PROBLEM = ("code", "action", "cause", "detail", "params", "next")


def item_problem(problem: ProblemError, pointer: str) -> dict[str, Any]:
    """The contract's `ItemProblem` for the `problem` of the page item at `pointer`: the members
    of the problem that the item alone would answer (`problem_body`)."""
    stated = problem_body(
        problem.code,
        detail=problem.detail,
        cause=problem.cause,
        params=problem.params,
        next_requests=problem.next_requests,
    )
    return {"pointer": pointer} | {name: stated[name] for name in _ITEM_PROBLEM if name in stated}


def component_href(component_id: str) -> str:
    """The public component read path."""
    return f"/v2/components/{component_id}"


def _owner(caller: V2Caller) -> tuple[OwnerKind, str] | None:
    if not caller.token or caller.subject is None or not caller.may("components"):
        return None
    match caller.tier:
        case Tier.ANONYMOUS:
            return "guest", caller.subject
        case Tier.SIGNED_IN:
            return "user", caller.subject
        case Tier.FIRST_PARTY:
            return "first_party", caller.subject


def _owns(caller: V2Caller, revision: ComponentRevision) -> bool:
    return _owner(caller) == (revision.owner_kind, revision.owner)


def _may_write(caller: V2Caller, component: ComponentRevision) -> bool:
    """Whether `caller` may write `component`: its owner, or a curator of a public one."""
    return _owns(caller, component) or (component.public and caller.may("listed"))


def _missing() -> ProblemError:
    return ProblemError("not_found", detail="No readable component has that ID or revision.")


def _withdrawn(component_id: str) -> ProblemError:
    return ProblemError(
        "component_withdrawn",
        detail="This component was withdrawn.",
        headers={"Cache-Tag": component_id},
    )


def _visible(revision: ComponentRevision, caller: V2Caller) -> None:
    if not revision.public and not _owns(caller, revision):
        raise _missing()
    if revision.withdrawn_at is not None:
        raise _withdrawn(revision.id)


def _public_history(read: StoredComponent) -> list[dict[str, Any]]:
    """Start a drawing made in private at the first public revision that used it."""
    visible = {entry.revision: entry for entry in read.entries if entry.published}
    history = []
    newer = read.revision.current_revision + 1
    for drawing in read.revision.history:
        revision = drawing["revision"]
        if revision in visible:
            history.append(drawing)
        elif revision < newer:
            # Several switches can occur during one private revision. Only the
            # last can still be active when the owner publishes the component.
            first = next((entry for key, entry in visible.items() if revision < key <= newer), None)
            if first is not None and first.drawn_version == drawing["version"]:
                history.append(
                    {
                        "revision": first.revision,
                        "since": wire_time(first.created_at),
                        "version": first.drawn_version,
                    }
                )
        newer = revision
    return history


def revision_body(read: StoredComponent, *, private: bool, frozen: bool = False) -> dict[str, Any]:
    selected = read.revision
    entries = [
        {"revision": rev.revision, "created_at": wire_time(rev.created_at)}
        | ({"version": rev.drawn_version} if rev.drawn_version is not None else {})
        for rev in read.entries
        if (private or rev.published)
        and ((selected.current and not frozen) or rev.revision == selected.revision)
    ]
    body: dict[str, Any] = {
        "id": selected.id,
        "kind": selected.kind,
        "revision": selected.revision,
        "created_at": wire_time(selected.created_at),
        "published": selected.public,
        "listed": selected.listed and selected.public,
        "revisions": entries,
    } | {
        key: selected.editing_state[key] for key in EDITING_MEMBERS if key in selected.editing_state
    }
    if selected.kind == "page":
        body["items"] = [item.item_id for item in read.items]
        layout = selected.editing_state.get("layout")
        if layout is not None and layout["items"] == body["items"]:
            body["layout"] = layout["cards"]
        body["live"] = read.live
    if selected.current and not frozen and selected.drawn_on and selected.drawn_since:
        drawn: dict[str, Any] = {
            "version": selected.drawn_on,
            "since": wire_time(selected.drawn_since),
        }
        if selected.fallback is not None:
            drawn["fallback"] = selected.fallback
        history = selected.history if private else _public_history(read)
        if not private and history and history[0]["version"] == selected.drawn_on:
            drawn["since"] = history[0]["since"]
        body["drawn_on"] = drawn
        body["history"] = history
    return body


def validator_cache_control(cache: CacheClass) -> str:
    """Preserve the exact bytes named by a strong component validator."""
    if cache is CacheClass.STORED:
        return header_const("ComponentCacheStored")
    return f"{cache.cache_control}, no-transform"


STATE_HEX = 16
"""The hex width of an owner validator's state part."""

_OWNER_TAG = re.compile(rf'"([0-9a-f]{{{STATE_HEX}}})(?:[0-9a-f]{{64}})?"')


def state_part(component_id: str, state_seq: int) -> str:
    """The state part of an owner's validators of a component: a digest of its id and stored
    `state_seq`, the sequence a write compares as its `base_seq`, so a write knows it from its
    own result and a drawing that changes leaves it unchanged."""
    return strong_etag(encoded(["withdraw", component_id, state_seq]), hex_chars=STATE_HEX)[1:-1]


def withdrawal_validator(component_id: str, state_seq: int) -> str:
    """The withdrawal validator of a component at `state_seq`, its state part alone as one
    strong tag. An owner's representation `ETag` is that part followed by the body's digest."""
    return f'"{state_part(component_id, state_seq)}"'


def matched_state(if_match: str) -> str | None:
    """The state part an `If-Match` value names: one strong tag that is a withdrawal
    validator or an owner's representation `ETag`, or `None` for any other value, a public
    digest, a weak tag, a list or `*` included."""
    matched = _OWNER_TAG.fullmatch(if_match.strip())
    return matched.group(1) if matched else None


@dataclass(slots=True)
class ReadAccess:
    """What a read of one component resolved before it drew anything: the revision its body
    shows and, for a caller who may write the component, its withdrawal validator."""

    component: ComponentRevision | None = None
    validator: str | None = None

    def resolve(self, component: ComponentRevision, caller: V2Caller) -> None:
        """Record that `caller` may read `component`."""
        self.component = component
        if _may_write(caller, component):
            self.validator = withdrawal_validator(component.id, component.state_seq)


async def serve_component(read: Callable[..., Response], **kwargs: Any) -> Response:
    """Run `read`, which answers with one component, passing it a `ReadAccess` as `access`.

    Once the read has resolved the access of a caller who may write the component, every
    problem it answers has the withdrawal validator in `ETag` and `current`, so its owner can
    take down a component that cannot be drawn: a drawing's problem, the components timeout and
    a connection borrow that times out alike, for every form of the read.
    """
    access = ReadAccess()
    try:
        return await _run_read(read, access=access, **kwargs)
    except (ProblemError, PoolTimeoutError) as exc:
        if access.validator is None:
            raise
        problem = (
            exc
            if isinstance(exc, ProblemError)
            else ProblemError("service_unavailable", detail="The store had no free connection.")
        )
        problem.headers = {
            **(problem.headers or {}),
            "Cache-Control": validator_cache_control(CacheClass.NO_STORE),
            "ETag": access.validator,
        }
        problem.current = access.validator
        raise problem from exc.__cause__


def _origin_headers(cache: CacheClass, window: Window) -> Mapping[str, str]:
    return window.headers() if cache is CacheClass.NO_STORE else {}


def _cursor(token: str | None, owner: tuple[OwnerKind, str] | None) -> tuple[datetime, str] | None:
    if token is None:
        return None
    decoded = decode_page_token(token)
    mode = "owner" if owner is not None else "listed"
    if isinstance(decoded, dict) and decoded.get("mode") == mode:
        stamp, component = decoded.get("created"), decoded.get("id")
        if (
            isinstance(stamp, str)
            and isinstance(component, str)
            and _COMPONENT_ID.fullmatch(component)
        ):
            try:
                instant = datetime.fromisoformat(stamp)
                if instant.tzinfo is not None:
                    return instant.astimezone(UTC), component
            except (ValueError, OverflowError):
                pass
    raise ProblemError("request_invalid", detail="The page token is invalid for this listing.")


def _list(
    *,
    store: DatasetStore,
    datasets: DatasetStore,
    request: Request,
    caller: V2Caller,
    mine: bool,
    page_size: int,
    page_token: str | None,
    window: Window,
) -> Response:
    owner = _owner(caller) if mine else None
    if mine and owner is None:
        raise ProblemError("unauthenticated", detail="The owner listing needs a visitor token.")
    with store.transaction(deadline=bounded_deadline(None)) as tx:
        rows = list_components(
            tx, owner=owner, limit=page_size + 1, after=_cursor(page_token, owner)
        )
        page = rows[:page_size]
        if not mine:
            closed = closed_with_card(tx, page)
            page = [row for row in page if (row.id, row.revision) not in closed]
        details = listing_details(tx, page)
    if not mine:
        page = without_withdrawn_titles(page, presentation=store, datasets=datasets)
    bodies = [
        revision_body(
            StoredComponent(
                row, details[row.id].entries, details[row.id].items, details[row.id].live
            ),
            private=mine,
        )
        for row in page
    ]
    mark_withdrawn_history(bodies, store=datasets)
    items = [response_body(item) for item in bodies]
    body: dict[str, Any] = {"items": items}
    tags = [row.id for row in page]
    cache = CacheClass.NO_STORE if mine else CacheClass.SHORT
    if len(rows) > page_size:
        after = rows[page_size - 1]
        token = encode_page_token(
            {
                "mode": "owner" if mine else "listed",
                "created": after.created_at.isoformat(),
                "id": after.id,
            }
        )
        body["next_page_token"] = token
    result = cached_response(request, encoded(body), cache, tags=tags)
    result.headers.update(_origin_headers(cache, window))
    if "next_page_token" in body:
        query = request.url.include_query_params(page_token=body["next_page_token"])
        result.headers["Link"] = f'<{query.path}?{query.query}>; rel="next"'
    return result


def _bodiless[**P](read: Callable[P, Response]) -> Callable[P, Response]:
    """`read`, whose problems name no `pointer`: a component read has no request body for
    one to point into, even where the failing check is the one a write's body runs."""

    @functools.wraps(read)
    def bodiless(*args: P.args, **kwargs: P.kwargs) -> Response:
        try:
            return read(*args, **kwargs)
        except ProblemError as exc:
            exc.pointer = None
            raise

    return bodiless


def _state_staleness(cards: Sequence[dict[str, Any]], *, runtime: DatasetsRuntime) -> None:
    """State `drawn_on.stale` on each of `cards`, bodies of current reads, that follows its
    dataset's latest version: whether the card draws another version than that one, or the
    dataset's head is stale, by the rule route 6 states as `latest_version.stale`
    (`staleness.dataset_stale_reasons`). A drawn version that the pinned map names as the latest
    one (`pinned_map.pinned_version_under`) is that version. One transaction answers every card,
    and reads each dataset once. A card whose dataset has no latest version, or a withdrawn
    one, states nothing, as route 6 then has no `latest_version`. While the refusal of the dataset's
    next version stands (`StaleReason.REFUSED`), `drawn_on.stale_reason` states why
    (`shared_amounts.REFUSED_REASONS`).

    The member is a note about a drawing that is already made, so the reads for it have
    `_FRESHNESS_SECONDS`, and when the store cannot answer them in that time no card states
    it."""
    following = [
        (card["drawn_on"], dataset)
        for card in cards
        if "drawn_on" in card
        and (source := card.get("source") or {}).get("version") is None
        and isinstance(dataset := source.get("dataset"), str)
    ]
    if not following:
        return
    serving = serving_release(runtime)
    deadline = bounded_deadline(time.monotonic() + _FRESHNESS_SECONDS)
    # Every store this service runs on takes `bound_io`, which cuts a statement at `deadline`.
    store = cast(LiveDatasetStore, runtime.store)
    try:
        with store.transaction(deadline=deadline, bound_io=True) as tx:
            heads = [
                head
                for dataset in dict.fromkeys(dataset for _, dataset in following)
                if (head := v2_versions.get_head(tx, dataset)) is not None
                and head.dataset.latest_version is not None
            ]
            latest = [cast(str, head.dataset.latest_version) for head in heads]
            withdrawn = {each.version_id for each in v2_versions.withdrawals_of(tx, latest)}
            heads = [head for head in heads if head.dataset.latest_version not in withdrawn]
            reasons = dataset_stale_reasons(
                tx, heads, serving=serving, now=v2_versions.database_now(tx)
            )
            latest_of = {head.dataset.dataset_id: head.dataset.latest_version for head in heads}
            refused = {
                head.dataset.dataset_id: REFUSED_REASONS[refusal.cause]
                for head in heads
                if reasons[head.dataset.dataset_id] is StaleReason.REFUSED
                and (refusal := Refusal.of(head.dataset)) is not None
                and refusal.cause in REFUSED_REASONS
            }
            # The dataset and drawn version of each card that draws the latest version's data.
            current = set()
            for dataset, version in dict.fromkeys(
                (dataset, drawn["version"]) for drawn, dataset in following if dataset in latest_of
            ):
                mapped = (
                    None
                    if version == latest_of[dataset]
                    else pinned_version_under(tx, dataset, version)
                )
                if (version if mapped is None else mapped.new_version) == latest_of[dataset]:
                    current.add((dataset, version))
    except (
        DatasetStoreError,
        pg8000.exceptions.Error,
        OSError,
        StoredBytesMismatch,
        IdentityError,
    ) as exc:
        logger.warning(
            "component_freshness_unread datasets=%d cause=%s",
            len({dataset for _, dataset in following}),
            type(exc).__name__,
            exc_info=True,
        )
        return
    for drawn, dataset in following:
        if dataset in reasons:
            behind = (dataset, drawn["version"]) not in current
            drawn["stale"] = behind or reasons[dataset] is not None
            if dataset in refused:
                drawn["stale_reason"] = refused[dataset]


@dataclass(slots=True)
class _PageRoom:
    """The room for the items of a page as anyone reads it, 2 MiB together. An item with a problem
    of its own stays an id. The read ends once the page cannot fit: when the items drawn pass the
    bound, or at the second one refused for a drawing over it, since each was drawn in full."""

    drawn_bytes: int = 0
    oversize: int = 0

    def take(self, item: Mapping[str, Any]) -> None:
        self.drawn_bytes += _item_bytes(item)
        if self.drawn_bytes > ROW_ENVELOPE_BYTES:
            raise limited(_PAGE_TOO_LARGE)

    def leave_out(self, problem: ProblemError) -> None:
        if problem.code not in _ITEM_PROBLEMS:
            raise problem
        self.oversize += problem.code == "select_limit_exceeded"
        if self.oversize > 1 or self.drawn_bytes > ROW_ENVELOPE_BYTES:
            raise limited(_PAGE_TOO_LARGE)


@dataclass(slots=True)
class _DrawingRoom:
    """The room for the items of a page read with their charts: 2 MiB each, as a drawing read by
    itself, and `PAGE_DRAWING_BYTES` together. An item that does not fit, or has any other
    problem, stays an id, and the items after it are drawn."""

    drawn_bytes: int = 0

    def take(self, item: dict[str, Any]) -> None:
        raw = _json_within_bound(item)
        if raw is None or self.drawn_bytes + len(raw) > PAGE_DRAWING_BYTES:
            raise limited("The drawing does not fit on the page.")
        self.drawn_bytes += len(raw)

    def leave_out(self, problem: ProblemError) -> None:
        """Every problem of an item is its own, and the answer states it (`problems`)."""


@_bodiless
def _get(
    *,
    store: DatasetStore,
    request: Request,
    caller: V2Caller,
    component_id: str,
    revision: int | None,
    expand: bool,
    format_: Literal["json", "csv", "png"],
    window: Window,
    runtime: DatasetsRuntime,
    legacy_frames: Callable[[], LegacyFrames | None],
    presentation_view: bool = False,
    access: ReadAccess | None = None,
) -> Response:
    with store.transaction(deadline=bounded_deadline(None)) as tx:
        if _OLD_ID.fullmatch(component_id):
            canonical = current_alias(tx, component_id)
            if canonical is None and not component_id.startswith("cmp_"):
                canonical = hidden_legacy_share(tx, component_id)
            target = component_revision(tx, canonical) if canonical else None
            if target is None:
                raise _missing()
            _visible(target, caller)
            url = request.url
            if revision is not None:
                saved_revision = mapped_revision(tx, target.id, component_id, revision)
                if saved_revision is None:
                    raise _missing()
                url = url.include_query_params(revision=saved_revision)
            # The id mapping is permanent. Recheck access and v1 authority on each use.
            path = (
                DRAWING_PATH.format(component_id=target.id)
                if presentation_view
                else component_href(target.id)
            )
            return RedirectResponse(
                path + (f"?{url.query}" if url.query else ""),
                status_code=308,
                headers={"Cache-Control": "no-store", "Cache-Tag": target.id},
            )
        if not _COMPONENT_ID.fullmatch(component_id):
            raise _missing()
        selected = component_revision(tx, component_id, revision=revision)
        if selected is None:
            raise _missing()
        _visible(selected, caller)
        if closed_with_card(tx, [selected]):
            raise _missing()
        if format_ == "png" and not selected.public:
            raise _missing()
        row_bearing = selected.kind not in {"note", "page", "source", "citation"}
        if format_ == "csv" and not row_bearing:
            raise ProblemError("not_found", detail="This component shows no rows.")
        if access is not None:
            access.resolve(selected, caller)
        read = stored_revision(tx, selected)
        tags = [selected.id]
        if selected.current and selected.drawn_on is not None:
            tags.append(selected.drawn_on)
        # Each item with what it shows, or with the problem that an anonymous read of it answers.
        expanded: list[tuple[ReadPageItem, StoredComponent | ProblemError]] = []
        drawings = {}
        if expand and selected.kind == "page":
            next_revision = next(
                (entry for entry in read.entries if entry.revision > selected.revision), None
            )
            if any(item.item_revision is not None for item in read.items):
                drawings = historical_page_drawings(
                    tx, selected, before=next_revision.created_at if next_revision else None
                )
            found = [
                component_revision(tx, item.item_id, revision=item.item_revision)
                if item.available
                else None
                for item in read.items
            ]
            closed = closed_with_card(tx, [member for member in found if member is not None])
            for item, member in zip(read.items, found, strict=True):
                if member is None or not member.public:
                    expanded.append((item, _missing()))
                elif member.withdrawn_at is not None:
                    expanded.append((item, _withdrawn(member.id)))
                elif (member.id, member.revision) in closed:
                    expanded.append((item, _missing()))
                else:
                    expanded.append((item, stored_revision(tx, member)))
    reads = [read, *(each for _, each in expanded if isinstance(each, StoredComponent))]
    titled = without_withdrawn_titles(
        [each.revision for each in reads], presentation=store, datasets=runtime.store
    )
    read, *members = [
        replace(each, revision=shown) for each, shown in zip(reads, titled, strict=True)
    ]
    following = iter(members)
    expanded = [
        (item, next(following) if isinstance(each, StoredComponent) else each)
        for item, each in expanded
    ]
    selected = read.revision
    body = revision_body(read, private=not selected.public)
    frozen_revision = (not selected.current and format_ != "json") or (
        presentation_view and revision is not None
    )
    preview = ComponentPreview() if format_ == "png" else None
    describe_by = description_deadline() if format_ == "json" else None
    tag = attach_drawing(
        body,
        selected,
        runtime=runtime,
        legacy_frames=legacy_frames,
        frozen_revision=frozen_revision,
        preview=preview,
        describe_by=describe_by,
    )
    if tag:
        tags.append(tag)
    # The bodies a current JSON read states freshness on: the component's and its live items'.
    live_cards = [] if frozen_revision else [body]
    if expand and selected.kind == "page":
        items: list[dict[str, Any] | str] = []
        problems: list[dict[str, str]] = []
        room = _DrawingRoom() if presentation_view else _PageRoom()
        start = next(
            entry.created_at for entry in read.entries if entry.revision == selected.revision
        )
        historical_versions = {}
        if drawings:
            frames = {
                (drawing.frame_spec_id, drawing.frame_content_version)
                for timeline in drawings.values()
                for drawing in timeline
            }
            with runtime.store.transaction(deadline=bounded_deadline(None)) as tx:
                historical_versions = equivalent_frame_versions(tx, sorted(frames))
        for position, (item, member_read) in enumerate(expanded, start=1):
            frozen = item.item_revision is not None
            try:
                if isinstance(member_read, ProblemError):
                    raise member_read
                tags.append(item.item_id)
                item_body = revision_body(member_read, private=False, frozen=frozen)
                version = attach_drawing(
                    item_body,
                    member_read.revision,
                    runtime=runtime,
                    legacy_frames=legacy_frames,
                    saved=item if frozen else None,
                    describe_by=describe_by,
                )
                room.take(item_body)
            except ProblemError as exc:
                room.leave_out(exc)
                problems.append(item_problem(exc, f"/items/{len(items)}"))
                items.append(item.item_id)
                continue
            items.append(item_body)
            if not frozen:
                live_cards.append(item_body)
            if version is not None:
                tags.append(version)
            if frozen and position in drawings:
                timeline = drawings[position]
                attach_saved_history(item_body, timeline, start=start, versions=historical_versions)
                tags.extend(drawing.slot_id for drawing in timeline if drawing.slot_id is not None)
        body["items"] = items
        if presentation_view and problems:
            body["problems"] = problems
    if format_ == "json":
        _state_staleness(live_cards, runtime=runtime)
    mark_withdrawn_history(
        [body, *(item for item in body.get("items", ()) if isinstance(item, dict))],
        store=runtime.store,
    )
    if format_ != "csv" and selected.public:
        image = f"{component_href(selected.id)}?format=png"
        if not selected.current:
            image += f"&revision={selected.revision}"
        body.setdefault("links", {})["image"] = image
    if presentation_view:
        shown = response_body(body, chart=True)
        # The items are held to their own bound (`_DrawingRoom`), and the rest of a page is small.
        raw = encoded(shown) if expanded else _json_within_bound(shown)
        if raw is None:
            raise limited("The component projection must fit in 2 MiB.")
        # A saved chart is a projection of the original draw, never an edit validator.
        result = cached_response(request, raw, CacheClass.NO_STORE, tags=tags)
        result.headers.update(window.headers())
        return result
    if "payload" in body and selected.current:
        body.setdefault("links", {})["rows"] = f"{component_href(selected.id)}?format=csv"
    # The validator of a caller who may write the component, its owner or a curator of a
    # public one, leads with the stored state, which writes compare alone, so no shared cache
    # may store it. Anyone else's is the body digest, which a hidden change of state leaves
    # alone.
    etag_state = (
        state_part(selected.id, selected.state_seq) if _may_write(caller, selected) else None
    )
    # Drawn rows carry labels read from the graph when served, so a response with rows, an
    # older revision's CSV or PNG included, is short-lived.
    cache = (
        CacheClass.NO_STORE
        if etag_state is not None or not selected.public
        else CacheClass.SHORT
        if selected.current or expand or "payload" in body
        else CacheClass.STORED
    )
    match format_:
        case "csv":
            if "payload" not in body:
                if not selected.current and selected.drawn_version is not None:
                    raise ProblemError(
                        "version_expired", detail="The exact rows of this revision are unavailable."
                    )
                raise ProblemError("not_found", detail="This component shows no rows.")
            rows = body["payload"]["rows"]
            raw_body, media_type = component_csv(rows), "text/csv"
            fits = _fits(raw_body, counted=lambda: component_csv([counted_row(r) for r in rows]))
        case "png":
            if row_bearing and not body.get("payload", {}).get("rows"):
                raise ProblemError(
                    "binding_invalid", detail="This component shows no rows.", pointer="/select"
                )
            raw_body = component_png(
                body, continuation=preview.continuation if preview is not None else None
            )
            media_type = "image/png"
            fits = len(raw_body) <= ROW_ENVELOPE_BYTES
        case _:
            raw_body, media_type = _json_within_bound(response_body(body)), "application/json"
            fits = raw_body is not None
    if raw_body is None or not fits:
        raise limited(_PAGE_TOO_LARGE)
    result = cached_response(
        request,
        raw_body,
        cache,
        media_type=media_type,
        tags=tags,
        validator_on_no_store=True,
        etag_state=etag_state,
    )
    result.headers["Cache-Control"] = validator_cache_control(cache)
    result.headers.update(_origin_headers(cache, window))
    return result


def _fits(raw: bytes, *, counted: Callable[[], bytes]) -> bool:
    """Whether the response `raw` is within the 2 MiB bound, which leaves out the variable name
    of its rows. `counted` encodes the same response without those names, and runs only for a
    response over the bound with them."""
    return len(raw) <= ROW_ENVELOPE_BYTES or len(counted()) <= ROW_ENVELOPE_BYTES


def _json_within_bound(response: dict[str, Any]) -> bytes | None:
    """`response` as JSON, `None` where it is over the 2 MiB bound (`_fits`). A page over it leaves
    out the descriptions of its items, the last item's first, until the rest fits, so no card or
    row is refused for a description. The bound does not count the description of one component
    read by itself, which is always sent."""
    items = [item for item in response.get("items", ()) if isinstance(item, dict)]
    described = [item for item in items if "description" in item]
    while True:
        raw = encoded(response)
        if len(raw) <= ROW_ENVELOPE_BYTES:
            return raw
        counted = _counted_body(response)
        counted.pop("description", None)
        over = len(encoded(counted)) - ROW_ENVELOPE_BYTES
        if over <= 0:
            return raw
        if not described:
            return None
        while over > 0 and described:
            over -= len(encoded(described.pop().pop("description")))


def _counted_body(body: Mapping[str, Any]) -> dict[str, Any]:
    """`body` with the rows it and its expanded items draw cut to the members the bound counts
    (`selection.counted_row`)."""
    counted = dict(body)
    payload = body.get("payload")
    if isinstance(payload, dict) and "rows" in payload:
        counted["payload"] = {**payload, "rows": [counted_row(row) for row in payload["rows"]]}
    if "items" in body:
        counted["items"] = [
            _counted_body(item) if isinstance(item, dict) else item for item in body["items"]
        ]
    return counted


def _item_bytes(item: Mapping[str, Any]) -> int:
    """At most the bytes the bound counts of what `item` adds to an expanded page's response: its
    encoding without the drawn chart, which `response_body` drops, and without its rows'
    variable names (`_counted_body`), and with its separator. A description is not counted: it is
    left out of a response it does not fit in (`_json_within_bound`)."""
    counted = _counted_body(item)
    counted.pop("description", None)
    if isinstance(payload := counted.get("payload"), dict):
        counted["payload"] = {k: v for k, v in payload.items() if k != "chart"}
    return len(encoded(counted)) + 1


def response_body(body: dict[str, Any], *, chart: bool = False) -> dict[str, Any]:
    """`body` and its expanded items in their response form: `source.dataset` as a dataset
    reference (`versions.dataset_ref`), and without the drawn chart unless `chart`, since only
    the first-party drawing serves it."""
    source = body.get("source")
    if isinstance(source, dict) and isinstance(source.get("dataset"), str):
        body["source"] = {**source, "dataset": dataset_ref(source["dataset"])}
    payload = body.get("payload")
    if not chart and isinstance(payload, dict):
        payload.pop("chart", None)
    for item in body.get("items", ()):
        if isinstance(item, dict):
            response_body(item, chart=chart)
    return body


@_bodiless
def _legacy(
    *,
    store: DatasetStore,
    request: Request,
    component_id: str,
    revision: int | None,
    window: Window,
    runtime: DatasetsRuntime,
) -> Response:
    with store.transaction(deadline=bounded_deadline(None)) as tx:
        if component_id.startswith("cmp_") and _OLD_ID.fullmatch(component_id):
            canonical = current_alias(tx, component_id)
            if canonical is None:
                raise _missing()
            if revision is not None:
                revision = mapped_revision(tx, canonical, component_id, revision)
                if revision is None:
                    raise _missing()
            component_id = canonical
        elif not _COMPONENT_ID.fullmatch(component_id):
            raise _missing()
        selected = component_revision(tx, component_id, revision=revision)
        if selected is None or not selected.public or not current_card_projection(tx, selected.id):
            raise _missing()
        if selected.withdrawn_at is not None:
            raise _withdrawn(selected.id)
        if closed_with_card(tx, [selected]):
            raise _missing()
        record = read_legacy_card_record(tx, selected)
        if record is None:
            raise _missing()
    projection = legacy_card_projection(runtime.store, selected, record)
    if projection is None:
        raise _missing()
    if selected.drawn_version is not None:
        with runtime.store.transaction(deadline=bounded_deadline(None)) as tx:
            version = v2_versions.get_version(tx, selected.drawn_version)
        projection = stating_ranks(projection, holds_positions(version))
    raw = encoded(projection)
    if len(raw) > ROW_ENVELOPE_BYTES:
        raise limited("The legacy projection must fit in 2 MiB.")
    tags = [selected.id, selected.drawn_version] if selected.drawn_version else [selected.id]
    result = cached_response(request, raw, CacheClass.NO_STORE, tags=tags)
    result.headers.update(window.headers())
    return result


async def _run_read(fn: Callable[..., Response], **kwargs: Any) -> Response:
    """Run `fn(**kwargs)` on a worker thread under the components timeout, bound as the request
    deadline, so every store transaction it opens ends its connection borrow by that deadline
    (`request_deadline.bounded_deadline`) and a timed-out read gives up its executor slot."""

    def read() -> Response:
        runtime = kwargs.get("runtime")
        scope = nullcontext() if runtime is None else runtime.request_scope()
        with scope, component_draw_scope():
            return fn(**kwargs)

    timeout = PRESENTATION_COMPONENTS_TIMEOUT_SECONDS
    with request_deadline(time.monotonic() + timeout):
        try:
            async with asyncio.timeout(timeout):
                caller = kwargs.get("caller")
                tier = caller.tier if isinstance(caller, V2Caller) else None
                return await blocking(read, tier=tier)
        except TimeoutError:
            raise ProblemError(
                "service_unavailable", detail="The component read timed out."
            ) from None


def components_router(
    *,
    presentation: Callable[[], DatasetStore],
    datasets: Callable[[], DatasetsRuntime],
    legacy_frames: Callable[[], LegacyFrames | None],
) -> APIRouter:
    """The read side of routes 17 and 18."""
    router = APIRouter()

    @router.get("/v2/components")
    async def get_components(
        request: Request,
        owner: Literal["me"] | None = None,
        listed: bool | None = None,
        page_size: Annotated[int, Query(ge=1, le=500)] = 50,
        page_token: Annotated[str | None, Query(max_length=1024)] = None,
    ) -> Response:
        runtime = datasets()
        admitted = await runtime.admission.admit(request, READ_HEAVY_CLASS)
        if (owner == "me" and listed is not None) or (owner is None and listed is not True):
            raise ProblemError("request_invalid", detail="Use either owner=me or listed=true.")
        return await _run_read(
            _list,
            store=presentation(),
            datasets=runtime.store,
            request=request,
            caller=admitted.caller,
            mine=owner == "me",
            page_size=page_size,
            page_token=page_token,
            window=admitted.window,
        )

    @router.get("/v2/components/{component_id}")
    async def get_component(
        request: Request,
        component_id: str,
        revision: Annotated[int | None, Query(ge=1, le=2_147_483_647)] = None,
        expand: Literal["items"] | None = None,
        format: Literal["json", "csv", "png"] = "json",
    ) -> Response:
        runtime = datasets()
        admitted = await runtime.admission.admit(request, READ_HEAVY_CLASS)
        refuse_view(request)
        if expand and format != "json":
            raise ProblemError("request_invalid", detail="expand=items requires format=json.")
        return await serve_component(
            _get,
            store=presentation(),
            request=request,
            caller=admitted.caller,
            component_id=component_id,
            revision=revision,
            expand=expand == "items",
            format_=format,
            window=admitted.window,
            runtime=runtime,
            legacy_frames=legacy_frames,
        )

    return router


def component_drawing_router(
    *,
    presentation: Callable[[], DatasetStore],
    datasets: Callable[[], DatasetsRuntime],
    legacy_frames: Callable[[], LegacyFrames | None],
    principals: Callable[[], Principals],
) -> APIRouter:
    """`GET /internal/presentation/components/{id}/drawing?revision=&expand=items`, admitting a
    principal of `principals` with the `refresh` grant."""
    router = APIRouter(route_class=first_party_route_class(principals))

    @router.get(DRAWING_PATH, include_in_schema=False)
    async def get_component_drawing(
        request: Request,
        component_id: str,
        revision: Annotated[int | None, Query(ge=1, le=2_147_483_647)] = None,
        expand: Literal["items"] | None = None,
    ) -> Response:
        runtime = datasets()
        admitted = await runtime.admission.admit(request, READ_HEAVY_CLASS)
        return await _run_read(
            _get,
            store=presentation(),
            request=request,
            caller=admitted.caller,
            component_id=component_id,
            revision=revision,
            expand=expand == "items",
            format_="json",
            presentation_view=True,
            window=admitted.window,
            runtime=runtime,
            legacy_frames=legacy_frames,
        )

    return router


def _sample(
    store: DatasetStore,
    *,
    limit: int,
    pages_only: bool,
    created_after: datetime | None,
    created_before: datetime | None,
) -> Response:
    with store.transaction(deadline=bounded_deadline(None)) as tx:
        sampled = sample_components(
            tx,
            limit=limit,
            pages_only=pages_only,
            created_after=created_after,
            created_before=created_before,
        )
    return json_response(
        {"items": [{**row, "created_at": wire_time(row["created_at"])} for row in sampled]}
    )


def component_sample_router(
    *, presentation: Callable[[], DatasetStore], datasets: Callable[[], DatasetsRuntime]
) -> APIRouter:
    """The replay job's private component sample, outside the public contract."""

    def verify(request: Request) -> Principal:
        principal = datasets().principals.parse(request)
        if Grant.verify not in principal.grants:
            raise ProblemError(
                "forbidden", detail="The component sample requires the verify grant."
            )
        return principal

    router = APIRouter(route_class=granted_route_class(verify))

    @router.get(SAMPLE_PATH, include_in_schema=False)
    async def get_component_sample(
        limit: Annotated[int, Query(ge=1, le=500)] = 100,
        pages_only: bool = False,
        created_after: AwareDatetime | None = None,
        created_before: AwareDatetime | None = None,
    ) -> Response:
        try:
            if created_after is not None:
                created_after = created_after.astimezone(UTC)
            if created_before is not None:
                created_before = created_before.astimezone(UTC)
        except OverflowError:
            raise ProblemError(
                "request_invalid", detail="Date bounds must be expressible in UTC."
            ) from None
        if (
            created_after is not None
            and created_before is not None
            and created_after >= created_before
        ):
            raise ProblemError(
                "request_invalid", detail="created_after must precede created_before."
            )
        return await _run_read(
            _sample,
            store=presentation(),
            limit=limit,
            pages_only=pages_only,
            created_after=created_after,
            created_before=created_before,
        )

    return router


def component_legacy_router(
    *,
    presentation: Callable[[], DatasetStore],
    datasets: Callable[[], DatasetsRuntime],
    principals: Callable[[], Principals],
) -> APIRouter:
    """`GET /internal/presentation/components/{id}/legacy?revision=`, admitting a principal
    of `principals` with the `refresh` grant."""
    router = APIRouter(route_class=first_party_route_class(principals))

    @router.get(LEGACY_PATH, include_in_schema=False)
    async def get_component_legacy(
        request: Request,
        component_id: str,
        revision: Annotated[int | None, Query(ge=1, le=2_147_483_647)] = None,
    ) -> Response:
        runtime = datasets()
        admitted = await runtime.admission.admit(request, READ_HEAVY_CLASS)
        return await _run_read(
            _legacy,
            store=presentation(),
            request=request,
            component_id=component_id,
            revision=revision,
            window=admitted.window,
            runtime=runtime,
        )

    return router
