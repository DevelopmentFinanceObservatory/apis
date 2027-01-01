"""Draw a component on its named immutable frame."""

from __future__ import annotations

import time
from collections.abc import Callable, Collection, Generator, Iterable, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from functools import partial
from io import SEEK_END
from typing import TYPE_CHECKING, Any, BinaryIO

from dfo_apis.citations import cite_as
from dfo_apis.contract import caveat_severity, warning_severity
from dfo_apis.datasets.analysis.builds.frame_facts import holds_positions
from dfo_apis.datasets.serving.builds.keeping import file_location
from dfo_apis.datasets.serving.builds.price_basis import (
    NativePrices,
    priced_unit,
    version_price_basis,
    version_prices,
)
from dfo_apis.datasets.store_errors import DatasetsStoreUnavailable
from dfo_apis.datasets.versions.manifests.description_facts import reader_warnings
from dfo_apis.presentation.components.mapped_card import draws_saved_card
from dfo_apis.presentation.components.row_projection import saved_card_rows, stored_rows
from dfo_apis.presentation.components.saved_on import OriginalBusy, saved_on
from dfo_apis.presentation.components.selection import ROW_ENVELOPE_BYTES as ROW_ENVELOPE_BYTES
from dfo_apis.presentation.components.selection import (
    FrameDiffers,
    FrameUnread,
    SelectionRejected,
    draw_selection,
    drawn_order,
    read_rows,
)
from dfo_apis.presentation.components.selection import encoded as encoded
from dfo_apis.presentation.store.store_errors import PresentationStoreUnavailable
from dfo_apis.presentation.store.v2_component_reads import (
    ROWS_KINDS,
    ComponentRevision,
    ReadPageItem,
    SavedDrawing,
)
from dfo_apis.stores.artifacts.named import ObjectMissing
from dfo_apis.stores.database.bounds import TransactionBounds
from dfo_apis.stores.database.pinned_map import (
    PinnedMapping,
    equivalent_frame_versions,
    pinned_versions_under,
)
from dfo_apis.stores.database.store import DatasetStore, Transaction
from dfo_apis.stores.database.v2_versions import (
    Version,
    Withdrawal,
    version_title,
    withdrawals_of,
)
from dfo_apis.v2.frame_rows import served_rows
from dfo_apis.v2.problems import ProblemError
from dfo_apis.v2.runtime import DatasetsRuntime
from dfo_apis.v2.versions import (
    VersionStates,
    data_href,
    is_kept,
    rebuild_request,
    retention,
    stated_warnings,
    version_href,
    version_states,
    wire_time,
)
from dfo_data_tools.assembler.catalogue import BakedReleaseRegistry
from dfo_data_tools.assembler.core.errors import (
    AssemblerRefusal,
    ReleaseMismatch,
    ResourceExhausted,
)
from dfo_data_tools.assembler.core.ports import (
    TRANSIENT_FRAME_REASONS,
    Continuation,
    DraftNotFound,
    FrameRef,
    FrameStore,
    FrameUnavailable,
)
from dfo_data_tools.assembler.pipeline.export_component import (
    ComponentExportMismatch,
    ComponentHoldsNoData,
    component_shown_rows,
)
from dfo_data_tools.platform.runtime.config import PublicSiteSettings
from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline
from dfo_data_tools.platform.wire.store_errors import store_failure_is_permanent

if TYPE_CHECKING:
    from dfo_frame_grammar import Frame

    from dfo_apis.datasets.analysis.builds.held_versions import HeldVersions
    from dfo_apis.datasets.analysis.builds.version_descriptions import DescriptionReads
    from dfo_apis.presentation.components.card_description import CardDescriber
    from dfo_data_tools.indexes.origin_catalogue.serving.graph import OriginGraphClient

# The time after which a response makes no more descriptions. Its cards share it. A card drawn after
# it has a description only where its version stores one.
_DESCRIPTION_READ_SECONDS = 2.0
# The largest Parquet whose rows a card counts for a version that stores no description. The counts
# of a larger one are unknown.
_COUNTED_BYTES = 2 * 1024 * 1024


class StoreOutage(ProblemError):
    """A store did not answer a drawing. The failure says nothing of the component drawn, so it
    fails the whole response. Any other problem of an item of a page fails that item alone."""

    def __init__(self, detail: str) -> None:
        super().__init__("service_unavailable", detail=detail)


def limited(detail: str) -> ProblemError:
    return ProblemError("select_limit_exceeded", detail=detail, pointer="/select")


def _selection_problem(exc: SelectionRejected) -> ProblemError:
    code = "select_limit_exceeded" if exc.reason == "limit_exceeded" else "binding_invalid"
    return ProblemError(code, detail=exc.detail, pointer=exc.pointer)


@contextmanager
def component_draw_scope() -> Generator[None]:
    """Keep the decoded frame cache inside one component read."""
    from dfo_apis.presentation.components.chart import component_draw_scope as chart_scope

    with chart_scope():
        yield


@contextmanager
def _frame_reader(runtime: DatasetsRuntime) -> Generator[None]:
    with runtime.page_reads.holding() as acquired:
        if not acquired:
            raise ProblemError("capacity_exhausted", detail="Component frame readers are busy.")
        yield


def version_payload(
    runtime: DatasetsRuntime,
    version: Version,
    *,
    kind: str,
    state: Mapping[str, Any],
    revision: ComponentRevision | None = None,
    reads: DrawingReads | None = None,
) -> dict[str, Any]:
    """Validate writes and render reads with the same bounded selector as live refresh. The
    selector and a chart's drawing read the Parquet's rows as stored. The payload serves route 11's
    JSON rows of them (`frame_rows.served_rows`, bounded on the projected rows without their
    variable names), read once the frame reader is free. `reads` has what the drawing reads of the
    stores, where the caller has read it."""
    ordinal = holds_positions(version)
    payload = stored_payload(
        runtime,
        version,
        kind=kind,
        state=state,
        revision=revision,
        prices=version_prices(version),
        reads=reads,
        ordinal=ordinal,
    )
    component = revision.id if revision is not None else None
    names = payload.pop("names", None)
    rows = served_rows(
        runtime,
        payload["rows"],
        version=version,
        component=component,
        names=names,
    )
    said = _ordinal(ordinal)
    if (chart := payload.get("chart")) is not None:
        payload["chart"] = stating_ranks(chart, ordinal)
    return {**payload, "rows": rows} | said


def stating_ranks(chart: Mapping[str, Any], ordinal: bool) -> dict[str, Any]:
    """`chart` with `ordinal` stated in its `resolved_payload`, the document it is drawn from, which
    a client can hold without the rows."""
    return {**chart, "resolved_payload": {**chart["resolved_payload"], **_ordinal(ordinal)}}


def _ordinal(ordinal: bool) -> dict[str, Any]:
    """The member that says that the values are ranks, left out where they are not."""
    return {"ordinal": True} if ordinal else {}


def stored_payload(
    runtime: DatasetsRuntime,
    version: Version,
    *,
    kind: str,
    state: Mapping[str, Any],
    revision: ComponentRevision | None = None,
    prices: NativePrices | None = None,
    reads: DrawingReads | None = None,
    ordinal: bool = False,
) -> dict[str, Any]:
    """`version_payload` before its rows are projected. It has the selected rows as the Parquet
    stores them, a chart's drawn rows included (`row_projection.stored_rows`), and the `names` the
    drawing gave their variables. A write reads the rows only to check that the selection draws a
    value. A chart states the `prices` of its native units where they are given. Where `reads`
    describes, the drawing of a `revision` also has the card's `description`, where its version has
    one. `ordinal` says that the values are ranks (`holds_positions`)."""
    if "parquet" not in version.files:
        raise ProblemError("service_unavailable", detail="The version's frame is not ready.")
    tier, name = file_location(version, "parquet")
    size = version.files["parquet"].bytes

    def draw(stream: BinaryIO, state: Mapping[str, Any]) -> dict[str, Any]:
        if "intent" not in state["select"]:
            rows = read_rows(
                stream,
                kind=kind,
                select=state["select"],
                continuation=partial(_continuation, runtime, version, reads),
            )
            return {"rows": drawn_order(rows, kind=kind, ordinal=ordinal)}
        from dfo_apis.presentation.components.chart import chart_intent, draw_chart

        chart = draw_chart(
            stream,
            version=version,
            kind=kind,
            intent=chart_intent(state),
            datasets=runtime.store,
            enrichment=runtime.enrichment if revision is not None else None,
            priced_unit=None if prices is None else partial(priced_unit, prices=prices),
            price_basis=None if prices is None else version_price_basis(version),
            stored_selection=revision is not None,
            saved_on=saved_on(
                revision.editing_state if revision is not None else state,
                datasets=runtime.store,
                open_file=runtime.files.open,
                code_index=lambda: runtime.definition_deps().code_index,
                # A read draws the version its component already stands on.
                settled=revision is not None,
            ),
            describer=_describer(reads.descriptions, revision, version, stream)
            if reads is not None and reads.descriptions is not None and revision is not None
            else None,
            ordinal=ordinal,
            held=None if reads is None else reads.held,
        )
        result: dict[str, Any] = {"rows": stored_rows(chart.rows)}
        if chart.change is not None:
            result["change"] = chart.change
        if revision is not None:
            result["chart"] = chart.at_revision(
                component_id=revision.id, revision=revision.revision
            ).public()
            # A drawing made without the graph has read no name.
            result["names"] = chart.names or None
        if chart.description is not None:
            result["description"] = chart.description
        return result

    try:
        with _frame_reader(runtime), runtime.files.open(tier, name, size=size) as stream:
            return draw_selection(state, partial(draw, stream))
    except SelectionRejected as exc:
        raise _selection_problem(exc) from None
    except OriginalBusy as exc:
        raise StoreOutage("The version the card was made on did not answer.") from exc
    except FrameUnread as exc:
        raise StoreOutage("The version's frame did not answer.") from exc
    except FrameDiffers as exc:
        raise ProblemError("service_unavailable", detail=str(exc)) from exc
    except MemoryError:
        raise ProblemError(
            "service_unavailable", detail="Component frame readers are busy."
        ) from None
    except ObjectMissing:
        raise ProblemError(
            "version_expired",
            detail="The frame is no longer stored. Rebuild the recorded version to read it again.",
            next_requests=[rebuild_request(version.dataset_id, version.version_id)],
        ) from None


def _continuation(
    runtime: DatasetsRuntime, version: Version, reads: DrawingReads | None
) -> Continuation | None:
    from dfo_apis.presentation.components.chart import version_continuation

    return version_continuation(
        version, datasets=runtime.store, held=None if reads is None else reads.held
    )


def description_deadline() -> float:
    """When a response that starts now stops making the descriptions that its versions do not store,
    for all its cards together."""
    return time.monotonic() + _DESCRIPTION_READ_SECONDS


def _describer(
    reads: DescriptionReads,
    revision: ComponentRevision,
    version: Version,
    stream: BinaryIO,
) -> CardDescriber:
    """The describer of `revision`, drawn from `version`, over the `reads` of its response."""
    from dfo_apis.presentation.components.card_description import CardDescriber
    from dfo_data_tools.materialise.output.formats import read_canonical_frame

    def frame() -> Frame | None:
        if stream.seek(0, SEEK_END) > _COUNTED_BYTES:
            return None
        stream.seek(0)
        return read_canonical_frame(stream.read())

    return CardDescriber(
        reads=reads,
        component_id=revision.id,
        revision=revision.revision,
        version=version,
        warnings=stated_warnings(reader_warnings(version.facts)),
        severity=caveat_severity,
        frame=frame,
    )


@dataclass(frozen=True, slots=True)
class RequestBoundStore:
    """A wrapper of `store` whose transactions borrow within the bound request deadline
    (`bounded_deadline`), or within the earlier `deadline` a caller names. The saved-card and
    frame readers `LegacyFrames` reads through are shared with v1 and name no deadline, so the
    `/v2` mount builds them over this store, and v1 keeps the plain one."""

    store: DatasetStore

    @property
    def bounds(self) -> TransactionBounds:
        """The bounds of `store`."""
        return self.store.bounds

    def transaction(self, *, deadline: float | None = None) -> AbstractContextManager[Transaction]:
        return self.store.transaction(deadline=bounded_deadline(deadline))


@dataclass(frozen=True, slots=True)
class LegacyFrames:
    """A compatibility reader that reproduces the saved card and exact frame. The `/v2` mount
    builds its readers and `presentation` over `RequestBoundStore`."""

    store: FrameStore
    presentation: DatasetStore

    def rows(self, component: ComponentRevision, frame: FrameRef) -> list[dict[str, Any]]:
        """The frame rows the saved card revision shows on `frame` (`component_shown_rows`),
        in the card's order and in the Parquet's row form (`row_projection.stored_rows`), which
        `attach_drawing` serves as route 11's rows (`frame_rows.served_rows`)."""
        from dfo_apis.presentation.store.revisions import MappedRevisionStore, SeesWithdrawn

        component_id = component.editing_state["legacy_component_id"]
        revision = component.editing_state["legacy_revision"]
        revisions = MappedRevisionStore(store=self.presentation, check=SeesWithdrawn.MAPPED)
        try:
            saved = revisions.read_revision(component_id=component_id, revision=revision)
            if saved is None:
                raise ProblemError("not_found", detail="The saved card revision is unavailable.")
            recorded = saved.stored_intent.get("frame_ref", {})
            target = (
                frame
                if recorded != {"spec_id": frame.spec_id, "content_version": frame.content_version}
                else None
            )
            shown = component_shown_rows(
                component_id=component_id,
                revision=revision,
                revision_store=revisions,
                frame_store=self.store,
                target_frame=target,
                release_registry=BakedReleaseRegistry(),
            )
        except FrameUnavailable as exc:
            if exc.reason in TRANSIENT_FRAME_REASONS:
                raise StoreOutage("The saved frame is temporarily unavailable.") from None
            if exc.reason == "revoked":
                raise ProblemError("version_withdrawn") from None
            raise ProblemError(
                "version_expired", detail="The exact rows of this saved card are unavailable."
            ) from None
        except PresentationStoreUnavailable as exc:
            if exc.sqlstate is not None and not (
                exc.connection_broken or exc.sqlstate.startswith(("08", "40", "53", "55", "57"))
            ):
                raise
            raise StoreOutage("The saved card is temporarily unavailable.") from None
        except DatasetsStoreUnavailable as exc:
            if store_failure_is_permanent(exc.sqlstate):
                raise
            raise StoreOutage("The saved frame is temporarily unavailable.") from None
        except MemoryError:
            raise ProblemError(
                "service_unavailable", detail="The saved card is temporarily unavailable."
            ) from None
        except ResourceExhausted as exc:
            raise limited(exc.detail) from None
        except AssemblerRefusal as exc:
            raise ProblemError("binding_invalid", detail=exc.detail, pointer=exc.pointer) from None
        except ReleaseMismatch:
            raise ProblemError(
                "binding_invalid", detail="This deployment cannot draw the saved chart intent."
            ) from None
        except (DraftNotFound, ComponentHoldsNoData, ComponentExportMismatch):
            raise ProblemError(
                "version_expired", detail="The exact rows of this saved card are unavailable."
            ) from None
        try:
            return saved_card_rows(shown)
        except SelectionRejected as exc:
            raise _selection_problem(exc) from None
        except MemoryError:
            raise ProblemError(
                "service_unavailable", detail="Component frame readers are busy."
            ) from None


def open_legacy_frames(*, presentation: DatasetStore) -> tuple[LegacyFrames, OriginGraphClient]:
    """Open the `/v2` component routes' reader of saved legacy cards, and return it with the graph
    client its frame store reads. The reader has a frame store over the datasets pool
    (`build_live_frame_store`) and `presentation`, each read through `RequestBoundStore`. Success
    registers one datasets pool borrow, which the caller releases with the graph client. The
    settings are read before the frame store is built, so a settings error opens neither the borrow
    nor the graph client."""
    from dfo_apis.presentation.config import PresentationSettings
    from dfo_apis.presentation.reads.live import build_live_frame_store

    settings = PresentationSettings.from_env()
    live = build_live_frame_store(settings=settings, allowances=None, wrap_store=RequestBoundStore)
    frames = LegacyFrames(store=live.frame_store, presentation=RequestBoundStore(presentation))
    return frames, live.graph


def _legacy_frame(component: ComponentRevision, saved: ReadPageItem | None) -> FrameRef | None:
    state = component.editing_state
    if "legacy_component_id" not in state:
        return None
    dataset = (saved.frame_spec_id if saved else None) or state.get("legacy_frame_spec_id")
    version = (saved.frame_content_version if saved else None) or state.get(
        "legacy_frame_content_version"
    )
    if isinstance(dataset, str) and isinstance(version, str):
        return FrameRef(spec_id=dataset, content_version=version)
    return None


@dataclass(frozen=True, slots=True)
class Card:
    """A component to draw. `saved` is the item of a page that fixes its revision, and
    `frozen_revision` draws the version its revision was made on, not the one it follows."""

    component: ComponentRevision
    saved: ReadPageItem | None = None
    frozen_revision: bool = False

    @property
    def frozen(self) -> bool:
        return self.frozen_revision or self.saved is not None

    @property
    def draws(self) -> bool:
        """Whether its body has a drawing. An older revision read by itself has none."""
        return self.component.current or self.frozen

    @property
    def dataset(self) -> str | None:
        """The dataset its source names."""
        dataset = (self.component.editing_state.get("source") or {}).get("dataset")
        return dataset if isinstance(dataset, str) else None

    @property
    def follows(self) -> bool:
        """Whether it draws a version of its own source where that differs from its v1 frame."""
        source = self.component.editing_state.get("source") or {}
        return self.frozen_revision or (self.saved is None and source.get("version") is None)

    @property
    def version_id(self) -> str | None:
        """The version recorded for its drawing."""
        if self.saved is not None:
            return self.saved.frame_content_version or self.component.drawn_version
        return self.component.drawn_version if self.frozen_revision else self.component.drawn_on


@dataclass(frozen=True, slots=True)
class Drawn:
    """The stored version a card draws, where it has one, and its v1 frame, where it was mapped
    from a v1 card."""

    version: Version | None = None
    frame: FrameRef | None = None


@dataclass(frozen=True, slots=True)
class DrawingReads:
    """What the drawings of one response read of the datasets store, read once for them all.
    `descriptions` is `None` for a response without descriptions."""

    held: HeldVersions
    descriptions: DescriptionReads | None = None


def read_drawings(
    cards: Sequence[Card],
    *,
    runtime: DatasetsRuntime,
    describe: bool,
    frames: Collection[tuple[str, str]] = (),
) -> tuple[list[Drawn | ProblemError], DrawingReads | None, dict[tuple[str, str], tuple[str, str]]]:
    """What each of `cards` draws, in order, or the problem that its version answers; what their
    drawings read; and the versions of `frames`, the v1 frames of a page's history. One transaction
    reads it all, in a number of statements that does not grow with the cards. Where no card has a
    version and `frames` is empty, no transaction is opened."""
    legacy = {
        place: frame
        for place, card in enumerate(cards)
        if card.draws and (frame := _legacy_frame(card.component, card.saved)) is not None
    }
    named = {
        version_id
        for card in cards
        if card.draws and card.dataset is not None and (version_id := card.version_id) is not None
    }
    if not legacy and not named and not frames:
        return [Drawn() for _ in cards], None, {}
    from dfo_apis.datasets.analysis.builds.held_versions import hold_versions

    with runtime.store.transaction(deadline=bounded_deadline(None)) as tx:
        history = equivalent_frame_versions(tx, sorted(frames)) if frames else {}
        mappings = pinned_versions_under(
            tx, {(frame.spec_id, frame.content_version) for frame in legacy.values()}
        )
        states = version_states(
            tx,
            named
            | {frame.content_version for frame in legacy.values()}
            | {mapping.new_version for mapping in mappings.values()},
        )
        drawn: list[Drawn | ProblemError] = []
        for place, card in enumerate(cards):
            try:
                drawn.append(_drawn(card, legacy.get(place), mappings=mappings, states=states))
            except ProblemError as exc:
                drawn.append(exc)
        # A version once, though several cards draw it.
        versions = {
            each.version.version_id: each.version
            for card, each in zip(cards, drawn, strict=True)
            if isinstance(each, Drawn)
            and each.version is not None
            and card.component.kind in ROWS_KINDS
        }
        if not versions:
            return drawn, None, history
        reads = DrawingReads(held=hold_versions(tx, versions.values()))
        if describe and (descriptions := _description_reads(runtime)) is not None:
            reads = replace(reads, descriptions=descriptions.holding(tx, versions.values()))
    return drawn, reads, history


def _description_reads(runtime: DatasetsRuntime) -> DescriptionReads | None:
    """The reads of the descriptions of a response's cards, `None` where the runtime has no labels.
    They read a stored description by the request's own deadline, and make none after
    `description_deadline`."""
    if runtime.enrichment is None:
        return None
    from dfo_apis.datasets.analysis.builds.version_descriptions import DescriptionReads

    return DescriptionReads(
        datasets=runtime.store,
        code_index=runtime.definition_deps().code_index,
        enrichment=runtime.enrichment,
        deadline=bounded_deadline(None),
        make_by=bounded_deadline(description_deadline()),
    )


def _drawn(
    card: Card,
    frame: FrameRef | None,
    *,
    mappings: Mapping[tuple[str, str], PinnedMapping],
    states: VersionStates,
) -> Drawn:
    """What `card`, whose v1 frame is `frame`, draws of the versions that were read.

    Raises:
        ProblemError: its version is not available.
    """
    if not card.draws:
        return Drawn()
    dataset, version_id = card.dataset, card.version_id
    if frame is None:
        if dataset is None or version_id is None:
            return Drawn()
        return Drawn(_available(states, dataset, version_id, recorded=card.frozen))
    mapping = mappings.get((frame.spec_id, frame.content_version))
    equivalent = mapping.new_version if mapping is not None else frame.content_version
    if card.follows and dataset is not None and version_id not in (None, equivalent):
        version = _available(states, dataset, version_id, recorded=card.frozen)
        return Drawn(
            version, FrameRef(spec_id=version.dataset_id, content_version=version.version_id)
        )
    if mapping is not None:
        return Drawn(
            _available(states, mapping.dataset_id, mapping.new_version, recorded=card.frozen), frame
        )
    recorded = states.versions.get(frame.content_version)
    if recorded is not None and recorded.dataset_id == frame.spec_id:
        return Drawn(
            states.available(dataset_id=recorded.dataset_id, version_id=recorded.version_id), frame
        )
    return Drawn(frame=frame)


def _available(
    states: VersionStates, dataset_id: str, version_id: str, *, recorded: bool
) -> Version:
    try:
        return states.available(dataset_id=dataset_id, version_id=version_id)
    except ProblemError as exc:
        if recorded and exc.code == "version_unknown":
            raise ProblemError(
                "version_expired",
                detail="The recorded version is no longer available.",
                next_requests=[rebuild_request(dataset_id, version_id)],
            ) from None
        raise


@dataclass(slots=True)
class ComponentPreview:
    """Drawing details used by the PNG without changing the JSON payload."""

    continuation: Continuation | None = None
    dataset_title: str | None = None


def attach_drawing(
    body: dict[str, Any],
    card: Card,
    drawn: Drawn,
    *,
    runtime: DatasetsRuntime,
    legacy_frames: Callable[[], LegacyFrames | None],
    reads: DrawingReads | None,
    preview: ComponentPreview | None = None,
) -> str | None:
    """Attach to `body` exactly the rows `card` draws, which are `drawn`, and the warnings of their
    version. Return the drawn version's cache tag, or `None` where there is no version. `reads` is
    what `read_drawings` read, and where it describes, attach the card's `description` too."""
    if not card.draws:
        return None
    component, version, frozen = card.component, drawn.version, card.frozen
    if component.kind in ROWS_KINDS:
        if preview is not None and version is not None:
            preview.dataset_title = version_title(version.facts)
        if drawn.frame is not None and draws_saved_card(component.editing_state):
            legacy = legacy_frames()
            if legacy is None:
                raise ProblemError(
                    "service_unavailable", detail="Saved legacy frames are unavailable."
                )
            with _frame_reader(runtime):
                rows = legacy.rows(component, drawn.frame)
            body["payload"] = {
                "rows": served_rows(
                    runtime,
                    rows,
                    version=version,
                    component=component.id,
                )
            } | _ordinal(holds_positions(version))
        elif version is not None:
            payload = version_payload(
                runtime,
                version,
                kind=component.kind,
                state=body,
                revision=component,
                reads=reads,
            )
            description = payload.pop("description", None)
            body["payload"] = payload
            if description is not None:
                body["description"] = description
            if (
                preview is not None
                and drawn.frame is None
                and component.kind == "line"
                and "chart" not in payload
            ):
                preview.continuation = _continuation(runtime, version, reads)
        elif drawn.frame is not None:
            raise ProblemError(
                "version_expired", detail="The exact rows of this saved card are unavailable."
            )
    if frozen:
        body.pop("drawn_on", None)
        body.pop("history", None)
        if version is not None:
            body["drawn_on"] = {"version": version.version_id}
    drawn_on = body.get("drawn_on")
    if version is not None and drawn_on is not None and drawn_on["version"] == version.version_id:
        drawn_on.update(retention(version))
    warnings = stated_warnings(reader_warnings(version.facts)) if version is not None else []
    # A legacy card can show rows that no stored version holds.
    keeps = is_kept(version) if version is not None else "payload" not in body
    if component.owner_kind in {None, "guest"} and not keeps:
        warning: dict[str, Any] = {
            "code": "not_kept",
            "severity": warning_severity("not_kept"),
            "detail": "The data shown here may stop being served.",
        }
        if version is not None and version.expires_at is not None:
            until = version.expires_at.astimezone(UTC)
            warning["detail"] = f"The data shown here is kept until {until.day} {until:%B %Y}."
            warning["params"] = {
                "version": version.version_id,
                "expires_at": wire_time(version.expires_at),
            }
        warnings.append(warning)
    if warnings:
        body["warnings"] = warnings
    if version is None:
        return None
    links = body.setdefault("links", {})
    links["version_data"] = data_href(version.dataset_id, version.version_id, "csv")
    if body.get("kind") == "citation":
        links["version"] = version_href(version.dataset_id, version.version_id)
    if body.get("kind") in {"citation", "source"}:
        if citation := version.facts.get("citation"):
            body["citation"] = citation
        body["cite_as"] = cite_as(version.version_id, site=PublicSiteSettings().public_site_url)
    return version.version_id


def attach_saved_history(
    body: dict[str, Any],
    drawings: Sequence[SavedDrawing],
    *,
    start: datetime,
    versions: Mapping[tuple[str, str], tuple[str, str]],
) -> None:
    """Add the served versions to a frozen item's `history` without replacing its saved drawing. A
    version withdrawn since it was served keeps its place (`mark_withdrawn_history`)."""
    dataset = (body.get("source") or {}).get("dataset")
    if not drawings or not isinstance(dataset, str):
        return

    history: list[dict[str, Any]] = []
    initial = (body.get("drawn_on") or {}).get("version")
    if (
        isinstance(initial, str)
        and drawings[-1].since > start
        and not any(drawing.truncated for drawing in drawings)
    ):
        history.append(
            {
                "version": initial,
                "since": start.astimezone(UTC).isoformat(),
                "revision": body["revision"],
            }
        )

    for drawing in reversed(drawings):
        mapped = versions.get((drawing.frame_spec_id, drawing.frame_content_version))
        if mapped is None or mapped[0] != dataset:
            continue
        version = mapped[1]
        if not history or history[-1]["version"] != version:
            history.append(
                {
                    "version": version,
                    "since": drawing.since.astimezone(UTC).isoformat(),
                    "revision": body["revision"],
                }
            )
    if history:
        body["history"] = list(reversed(history[-50:]))


def marked_history(
    history: Sequence[Mapping[str, Any]], withdrawals: Iterable[Withdrawal]
) -> list[dict[str, Any]]:
    """`history` with `withdrawn: true` on each entry whose version answers 410, withdrawn or
    replaced. Every entry keeps its place."""
    withdrawn = {w.version_id for w in withdrawals}
    return [
        {**entry, "withdrawn": True} if entry["version"] in withdrawn else dict(entry)
        for entry in history
    ]


def mark_withdrawn_history(bodies: Sequence[dict[str, Any]], *, store: DatasetStore) -> None:
    """Mark withdrawn versions in the `history` of each component body (`marked_history`), on a
    live component and a frozen page item alike."""
    versions = sorted({entry["version"] for body in bodies for entry in body.get("history", ())})
    if not versions:
        return
    with store.transaction(deadline=bounded_deadline(None)) as tx:
        withdrawals = withdrawals_of(tx, versions)
    for body in bodies:
        if "history" in body:
            body["history"] = marked_history(body["history"], withdrawals)
