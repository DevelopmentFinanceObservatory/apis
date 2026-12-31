"""Serve reads of components, on routers mounted independently of durable writes.

`components_router` serves routes 17 and 18. Route 18 takes no `view=`, which answers `400
request_invalid` naming the parameter. `component_drawing_router` serves the first-party
`GET /internal/presentation/components/{id}/drawing?revision=&expand=items`: the component body
with its saved drawing, and with `expand=items` the drawings of a page's items too. It answers in
the `no-store` class, to a caller whose principal has the `refresh` grant
(`service.first_party_route_class`). The visitor token beside the principal names the reader, so
an owner reads an unpublished component. An old component id answers `308` to the drawing of the id
it maps to. Route 18's JSON leaves out `payload.chart`, which only the drawing serves. Every
response has a source's dataset as a dataset reference, `{id, href}`, where a request has its
id.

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
from collections.abc import Callable, Mapping, Sequence, Set
from contextlib import nullcontext
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Annotated, Any, Literal, cast

import pg8000.exceptions
from dfo_spec_kit.identity import IdentityError
from fastapi import APIRouter, Query, Request, Response
from pydantic import AwareDatetime
from starlette.responses import RedirectResponse

from dfo_apis.datasets.admission.principals import (
    Grant,
    Principal,
    Principals,
    granted_route_class,
)
from dfo_apis.datasets.analysis.builds.frame_facts import holds_positions
from dfo_apis.datasets.serving.builds.refusals import Refusal
from dfo_apis.datasets.serving.builds.staleness import StaleReason, dataset_stale_reasons
from dfo_apis.datasets.shared_amounts import REFUSED_REASONS
from dfo_apis.datasets.wire.records.artifact_delivery import artifact_content_disposition
from dfo_apis.presentation.components.mapping import current_alias
from dfo_apis.presentation.components.selection import counted_row
from dfo_apis.presentation.config import PRESENTATION_COMPONENTS_TIMEOUT_SECONDS
from dfo_apis.presentation.reads.withdrawn import withdrawn_among
from dfo_apis.presentation.shares.mapped_titles import closed_with_card, without_withdrawn_titles
from dfo_apis.presentation.shares.visible import share_document, visible_share
from dfo_apis.presentation.shares.withdrawn_cards import ShareWithheld
from dfo_apis.presentation.store.shares import LiveShareStore, ShareNotFound, frame_references
from dfo_apis.presentation.store.v2_component_reads import (
    COMPONENT_ID,
    ComponentRevision,
    OwnerKind,
    component_revision,
    list_components,
    mapped_revision,
    sample_components,
    stored_revisions,
)
from dfo_apis.presentation.store.v2_components import component_of_share_code, hidden_legacy_share
from dfo_apis.stores.database import saved_frames, v2_versions
from dfo_apis.stores.database.errors import DatasetStoreError, PoolTimeoutError
from dfo_apis.stores.database.pinned_map import VersionReference, pinned_versions_under
from dfo_apis.stores.database.store import DatasetStore, LiveDatasetStore
from dfo_apis.stores.specs.errors import StoredBytesMismatch
from dfo_apis.v2.builds import serving_release
from dfo_apis.v2.caching import CacheClass, cached_response
from dfo_apis.v2.callers import V2Caller
from dfo_apis.v2.component_access import (
    check_visible,
    component_owner,
    may_write,
    missing,
    state_part,
    validator_cache_control,
    withdrawal_validator,
    withdrawn,
)
from dfo_apis.v2.component_compatibility import (
    legacy_card_projection,
    original_card_projection,
    saved_card_record,
)
from dfo_apis.v2.component_export import component_csv, component_png
from dfo_apis.v2.component_page import (
    draw_component,
    item_problem,
    json_within_bound,
    read_component,
    response_body,
    revision_body,
)
from dfo_apis.v2.component_render import (
    ROW_ENVELOPE_BYTES,
    ComponentPreview,
    LegacyFrames,
    component_draw_scope,
    encoded,
    limited,
    mark_withdrawn_history,
    stating_ranks,
)
from dfo_apis.v2.jobs import json_response
from dfo_apis.v2.limits.ledger import READ_HEAVY_CLASS, Window
from dfo_apis.v2.problems import ProblemError
from dfo_apis.v2.runtime import DatasetsRuntime
from dfo_apis.v2.service import first_party_route_class, refuse_view
from dfo_apis.v2.versions import decode_page_token, encode_page_token, wire_time
from dfo_apis.v2.work import blocking
from dfo_data_tools.assembler.core.ports import RevisionRecord
from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline, request_deadline

SAMPLE_PATH = "/internal/components/sample"
DRAWING_PATH = "/internal/presentation/components/{component_id}/drawing"
LEGACY_PATH = "/internal/presentation/components/{component_id}/legacy"

_OLD_ID = re.compile(r"(?:cmp_[0-9A-HJKMNP-TV-Z]{26}|[A-Za-z0-9]{8})")
_TOO_LARGE = "The component response must fit in 2 MiB."
# The longest a read waits to state `drawn_on.stale`, inside its own deadline.
_FRESHNESS_SECONDS = 1.0

logger = logging.getLogger(__name__)


def component_href(component_id: str) -> str:
    """The public component read path."""
    return f"/v2/components/{component_id}"


@dataclass(slots=True)
class ReadAccess:
    """What a read of one component resolved before it drew anything: the revision its body
    shows and, for a caller who may write the component, its withdrawal validator."""

    component: ComponentRevision | None = None
    validator: str | None = None

    def resolve(self, component: ComponentRevision, caller: V2Caller) -> None:
        """Record that `caller` may read `component`."""
        self.component = component
        if may_write(caller, component):
            self.validator = withdrawal_validator(component.id, component.state_seq)


async def serve_component(read: Callable[..., Response], **kwargs: Any) -> Response:
    """Run `read`, which answers with one component, passing it a `ReadAccess` as `access`.

    Once the read has resolved the access of a caller who may write the component, every
    problem it answers has the withdrawal validator in `ETag` and `current`, so its owner can
    take down a component that cannot be drawn. This applies to a drawing's problem, the components
    timeout and a connection borrow that times out alike, for every form of the read.
    """
    access = ReadAccess()
    try:
        return await run_read(read, access=access, **kwargs)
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
            and COMPONENT_ID.fullmatch(component)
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
    owner = component_owner(caller) if mine else None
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
        details = stored_revisions(tx, page)
    if not mine:
        page = without_withdrawn_titles(page, presentation=store, datasets=datasets)
    bodies = [
        revision_body(replace(read, revision=row), private=mine)
        for read, row in zip(details, page, strict=True)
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
    """State `drawn_on.stale` on each of `cards` that follows its dataset's latest version.
    `cards` are bodies of current reads. The member says whether the card draws another version
    than the latest one, or the dataset's head is stale, by the rule route 6 states as
    `latest_version.stale` (`staleness.dataset_stale_reasons`). A drawn version that the pinned map
    names as the latest one (`pinned_map.pinned_versions_under`) is that version. One transaction
    answers every card, in a number of reads that does not grow with the cards. A card whose
    dataset has no latest version, or a withdrawn one, states nothing, as route 6 then has no
    `latest_version`. While the refusal of the dataset's next version stands
    (`StaleReason.REFUSED`), `drawn_on.stale_reason` states why (`shared_amounts.REFUSED_REASONS`).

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
                for head in v2_versions.get_heads(tx, {each for _, each in following}).values()
                if head.dataset.latest_version is not None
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
            drawn_versions = {
                (dataset, drawn["version"]) for drawn, dataset in following if dataset in latest_of
            }
            mapped = pinned_versions_under(
                tx, {each for each in drawn_versions if each[1] != latest_of[each[0]]}
            )
            current = {
                (dataset, version)
                for dataset, version in drawn_versions
                if (
                    pinned.new_version
                    if (pinned := mapped.get((dataset, version))) is not None
                    else version
                )
                == latest_of[dataset]
            }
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
            coded = None
            if canonical is None and not component_id.startswith("cmp_"):
                canonical = hidden_legacy_share(tx, component_id)
                if canonical is None:
                    canonical = coded = component_of_share_code(tx, component_id)
            target = component_revision(tx, canonical) if canonical else None
            if target is None:
                raise missing()
            check_visible(target, caller)
            url = request.url
            # A code leads to the page itself, whose revisions keep their numbers.
            if revision is not None and coded is None:
                saved_revision = mapped_revision(tx, target.id, component_id, revision)
                # A page made from a v1 share numbers its later revisions on from the share's.
                if (
                    saved_revision is None
                    and target.share_code == component_id
                    and component_revision(tx, target.id, revision=revision) is not None
                ):
                    saved_revision = revision
                if saved_revision is None:
                    raise missing()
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
        if not COMPONENT_ID.fullmatch(component_id):
            raise missing()
        selected = component_revision(tx, component_id, revision=revision)
        if selected is None:
            raise missing()
        check_visible(selected, caller)
        if closed_with_card(tx, [selected]):
            raise missing()
        if format_ == "png" and not selected.public:
            raise missing()
        row_bearing = selected.kind not in {"note", "page", "source", "citation"}
        if format_ == "png" and selected.kind == "page":
            raise ProblemError(
                "not_found", detail="A page has no image. Read the image of each of its items."
            )
        if format_ == "csv" and not row_bearing:
            raise ProblemError("not_found", detail="This component shows no rows.")
        if access is not None:
            access.resolve(selected, caller)
        read = read_component(tx, selected, expand=expand)
    read = read.titled(presentation=store, datasets=runtime.store)
    selected = read.component.revision
    frozen_revision = (not selected.current and format_ != "json") or (
        presentation_view and revision is not None
    )
    preview = ComponentPreview() if format_ == "png" else None
    drawing = draw_component(
        read,
        runtime=runtime,
        legacy_frames=legacy_frames,
        expand=expand,
        frozen_revision=frozen_revision,
        describe=format_ == "json",
        chart=presentation_view,
        preview=preview,
    )
    body, tags = drawing.body, drawing.tags
    if drawing.problems:
        body["problems"] = [
            item_problem(problem, f"/items/{place}")
            for place, problem in sorted(drawing.problems.items())
        ]
    if format_ == "json":
        _state_staleness(drawing.live, runtime=runtime)
    mark_withdrawn_history(
        [body, *(item for item in body.get("items", ()) if isinstance(item, dict))],
        store=runtime.store,
    )
    if format_ != "csv" and selected.public and selected.kind != "page":
        image = f"{component_href(selected.id)}?format=png"
        if not selected.current:
            image += f"&revision={selected.revision}"
        body.setdefault("links", {})["image"] = image
    if presentation_view:
        shown = response_body(body, chart=True)
        raw = _component_json(shown)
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
        state_part(selected.id, selected.state_seq) if may_write(caller, selected) else None
    )
    # Drawn rows carry labels read from the graph when served, so a response with rows, an
    # older revision's CSV or PNG included, is short-lived. A page with an item that a later read
    # can draw is not stored, so its problem reaches one reader.
    passing = any(problem["action"] == "retry" for problem in body.get("problems", ()))
    cache = (
        CacheClass.NO_STORE
        if etag_state is not None or not selected.public or passing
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
                body,
                continuation=preview.continuation if preview is not None else None,
                dataset_title=preview.dataset_title if preview is not None else None,
            )
            media_type = "image/png"
            fits = len(raw_body) <= ROW_ENVELOPE_BYTES
        case _:
            raw_body, media_type = _component_json(response_body(body)), "application/json"
            fits = raw_body is not None
    if raw_body is None or not fits:
        raise limited(_TOO_LARGE)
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
    if format_ == "csv" and result.status_code == 200:
        result.headers["Content-Disposition"] = artifact_content_disposition(
            f"{selected.id}-r{selected.revision}.csv"
        )
    return result


def _component_json(response: dict[str, Any]) -> bytes | None:
    """`response` as JSON, `None` where one component is over its bound (`json_within_bound`). The
    items of an expanded page are held to theirs as they are drawn, and the rest of it is small."""
    if any(isinstance(item, dict) for item in response.get("items", ())):
        return encoded(response)
    return json_within_bound(response)


def _fits(raw: bytes, *, counted: Callable[[], bytes]) -> bool:
    """Whether the response `raw` is within the 2 MiB bound, which leaves out the variable name
    of its rows. `counted` encodes the same response without those names, and runs only for a
    response over the bound with them."""
    return len(raw) <= ROW_ENVELOPE_BYTES or len(counted()) <= ROW_ENVELOPE_BYTES


def search_part_references(payload: object) -> dict[int, set[VersionReference]] | None:
    """The saved versions each part of a search share's `payload` names, by the part's position,
    or `None` for a payload that no reader can open: one without its lists of parts, or with a
    part that has no position of its own."""
    if not isinstance(payload, Mapping):
        return None
    groups = ("parts", "version_parts") if "version_parts" in payload else ("parts",)
    by_position: dict[int, set[VersionReference]] = {}
    for group in groups:
        parts = payload.get(group)
        if not isinstance(parts, list):
            return None
        seen: set[int] = set()
        for part in parts:
            if (
                not isinstance(part, Mapping)
                or type(part.get("part_index")) is not int
                or part["part_index"] in seen
            ):
                return None
            seen.add(part["part_index"])
            by_position.setdefault(part["part_index"], set()).update(
                frame_references(part.get("spec_id"), part.get("content_version"))
            )
    return by_position


def _withhold_search_parts(
    document: dict[str, object],
    withdrawn: Callable[[Set[VersionReference]], Set[VersionReference]],
) -> None:
    """Check all saved versions together and keep the original positions of surviving parts."""
    payload = document["payload"]
    by_position = search_part_references(payload)
    if by_position is None:
        raise missing()
    assert isinstance(payload, Mapping)
    references = {ref for refs in by_position.values() for ref in refs}
    if not references or not (removed := withdrawn(references)):
        return
    lost = {index for index, refs in by_position.items() if not refs.isdisjoint(removed)}
    # A live answer can also include a pinned copy for older readers. Withdrawing
    # that copy leaves the live reference subject to the current dataset check.
    kept = dict(payload)
    live = {
        part["part_index"]: part["spec_id"]
        for part in payload.get("version_parts", [])
        if document["mode"] == "live"
        and isinstance(part.get("spec_id"), str)
        and all(part.get(key) is None for key in ("content_version", "version", "artifact_digest"))
    }
    remaining = []
    for part in payload["parts"]:
        index = part["part_index"]
        if index not in lost:
            remaining.append(part)
        elif (
            index in live
            and live[index] == part.get("spec_id")
            and isinstance(part.get("identity"), Mapping)
        ):
            fallback = dict(part, content_version=None, artifact_digest=None)
            fallback.pop("version", None)
            remaining.append(fallback)
    kept["parts"] = remaining
    lost.difference_update(live)
    if "version_parts" in payload:
        kept["version_parts"] = [
            part for part in payload["version_parts"] if part["part_index"] not in lost
        ]
    if lost:
        document["withdrawn_parts"] = sorted(lost)
    document["payload"] = kept


@_bodiless
def _stored_share(
    *,
    store: DatasetStore,
    request: Request,
    share_id: str,
    window: Window,
    runtime: DatasetsRuntime,
) -> Response:
    """Open a pre-component share. Authorisation never implies that its data still stands."""
    if not re.fullmatch(r"[A-Za-z0-9]{8}", share_id):
        raise missing()
    shares = LiveShareStore(store=store)

    def withdrawn(references: Set[VersionReference]) -> Set[VersionReference]:
        with runtime.store.transaction(deadline=bounded_deadline(None)) as tx:
            return withdrawn_among(tx, references)

    try:
        shown = visible_share(
            shares.read_share(share_id=share_id), store=shares, withdrawn=withdrawn
        )
    except ShareNotFound:
        raise missing() from None
    except ShareWithheld:
        raise ProblemError("version_withdrawn") from None
    document = share_document(shown, served=shares.snapshot_times(shown))
    if shown.kind == "search":
        _withhold_search_parts(document, withdrawn)
    result = cached_response(request, encoded(document), CacheClass.NO_STORE)
    result.headers.update(window.headers())
    return result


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
    projection, tags = saved_drawing(
        store=store, component_id=component_id, revision=revision, runtime=runtime
    )
    raw = encoded(projection)
    if len(raw) > ROW_ENVELOPE_BYTES:
        raise limited("The legacy projection must fit in 2 MiB.")
    result = cached_response(request, raw, CacheClass.NO_STORE, tags=tags)
    result.headers.update(window.headers())
    return result


def saved_drawing(
    *, store: DatasetStore, component_id: str, revision: int | None, runtime: DatasetsRuntime
) -> tuple[dict[str, object], list[str]]:
    """Read an original revision by capability ID or verify an exact, public mapping.

    A card that has no mapping, or one behind its last revision, uses its original ID and
    revision alone (`saved_card_record`).
    """
    if not (
        COMPONENT_ID.fullmatch(component_id)
        or (component_id.startswith("cmp_") and _OLD_ID.fullmatch(component_id))
    ):
        raise missing()
    with store.transaction(deadline=bounded_deadline(None)) as tx:
        selected, record = saved_card_record(tx, component_id, revision)
    if selected is None:
        _refuse_saved_frame(runtime, record, component_id)
        projection = original_card_projection(record)
        if projection is None:
            raise missing()
        return projection, [component_id]
    projection = legacy_card_projection(runtime.store, selected, record)
    if projection is None:
        if selected.drawn_version is None:
            # A takedown of an input closes a card on a v1 calculation without its component.
            _refuse_saved_frame(runtime, record, selected.id)
        raise missing()
    if selected.drawn_version is not None:
        with runtime.store.transaction(deadline=bounded_deadline(None)) as tx:
            version = v2_versions.get_version(tx, selected.drawn_version)
        projection = stating_ranks(projection, holds_positions(version))
    tags = [selected.id, selected.drawn_version] if selected.drawn_version else [selected.id]
    return projection, tags


def _refuse_saved_frame(
    runtime: DatasetsRuntime, record: RevisionRecord, component_id: str
) -> None:
    """Refuse the card when its saved frame, or a version it was computed from, may not be shown."""
    frame = record.stored_intent.get("frame_ref")
    if frame is None:
        return
    if (
        not isinstance(frame, Mapping)
        or not isinstance(frame.get("spec_id"), str)
        or not isinstance(frame.get("content_version"), str)
    ):
        raise missing()
    with runtime.store.transaction(deadline=bounded_deadline(None)) as tx:
        refusal = saved_frames.drawing_refusal(tx, (frame["spec_id"], frame["content_version"]))
    if refusal == "quarantined":
        raise missing()
    if refusal is not None:
        raise withdrawn(component_id)


async def run_read(fn: Callable[..., Response], **kwargs: Any) -> Response:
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
        return await run_read(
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
        return await run_read(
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
        return await run_read(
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

    @router.get("/internal/presentation/shares/{share_id}", include_in_schema=False)
    async def get_stored_share(request: Request, share_id: str) -> Response:
        runtime = datasets()
        admitted = await runtime.admission.admit(request, READ_HEAVY_CLASS)
        return await run_read(
            _stored_share,
            store=presentation(),
            request=request,
            share_id=share_id,
            window=admitted.window,
            runtime=runtime,
        )

    @router.get(LEGACY_PATH, include_in_schema=False)
    async def get_component_legacy(
        request: Request,
        component_id: str,
        revision: Annotated[int | None, Query(ge=1, le=2_147_483_647)] = None,
    ) -> Response:
        runtime = datasets()
        admitted = await runtime.admission.admit(request, READ_HEAVY_CLASS)
        return await run_read(
            _legacy,
            store=presentation(),
            request=request,
            component_id=component_id,
            revision=revision,
            window=admitted.window,
            runtime=runtime,
        )

    return router
