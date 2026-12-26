"""Draw a component on its named immutable frame."""

from __future__ import annotations

import time
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from io import SEEK_END
from typing import TYPE_CHECKING, Any, BinaryIO, cast

from dfo_apis.citations import cite_as
from dfo_apis.datasets.analysis.builds.frame_facts import holds_positions
from dfo_apis.datasets.serving.builds.keeping import file_location
from dfo_apis.datasets.serving.builds.price_basis import (
    NativePrices,
    priced_unit,
    version_price_basis,
    version_prices,
)
from dfo_apis.datasets.versions.manifests.description_facts import reader_warnings
from dfo_apis.datasets.wire.refusals.store_errors import DatasetsStoreUnavailable
from dfo_apis.presentation.components.mapped_card import draws_saved_card
from dfo_apis.presentation.components.row_projection import saved_card_rows, stored_rows
from dfo_apis.presentation.components.saved_on import OriginalBusy, saved_on
from dfo_apis.presentation.components.selection import ROW_ENVELOPE_BYTES as ROW_ENVELOPE_BYTES
from dfo_apis.presentation.components.selection import (
    SelectionRejected,
    read_rows,
)
from dfo_apis.presentation.components.selection import encoded as encoded
from dfo_apis.presentation.store.store_errors import PresentationStoreUnavailable
from dfo_apis.presentation.store.v2_component_reads import (
    ComponentRevision,
    ReadPageItem,
    SavedDrawing,
)
from dfo_apis.stores.artifacts.named import ObjectMissing
from dfo_apis.stores.database.bounds import TransactionBounds
from dfo_apis.stores.database.pinned_map import pinned_version_under
from dfo_apis.stores.database.store import DatasetStore, Transaction
from dfo_apis.stores.database.v2_versions import Version, Withdrawal, get_version, withdrawals_of
from dfo_apis.v2.card_description import beside_rows, beside_warnings
from dfo_apis.v2.contract import warning_severity
from dfo_apis.v2.frame_rows import served_rows
from dfo_apis.v2.problems import ProblemError
from dfo_apis.v2.runtime import DatasetsRuntime
from dfo_apis.v2.versions import (
    available_version,
    data_href,
    is_kept,
    rebuild_request,
    retention,
    stated_warnings,
    version_href,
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

    from dfo_apis.presentation.components.card_description import CardDescriber
    from dfo_data_tools.indexes.origin_catalogue.serving.graph import OriginGraphClient

# The time after which a response no longer reads descriptions. Its cards share it, and one drawn
# after it has none.
_DESCRIPTION_READ_SECONDS = 2.0
# The largest Parquet whose rows a card counts for a version that stores no description. The counts
# of a larger one are unknown.
_COUNTED_BYTES = 2 * 1024 * 1024
_ROWS_KINDS = frozenset({"line", "bar", "table", "key_number"})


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
    describe_by: float | None = None,
) -> dict[str, Any]:
    """Validate writes and render reads with the same bounded selector as live refresh. The
    selector and a chart's drawing read the Parquet's rows as stored; the rows the payload
    serves are route 11's JSON rows of them (`frame_rows.served_rows`, bounded
    on the projected rows without their variable names), read once the frame
    reader is free."""
    ordinal = holds_positions(version)
    payload = stored_payload(
        runtime,
        version,
        kind=kind,
        state=state,
        revision=revision,
        prices=version_prices(version),
        describe_by=describe_by,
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
    if (description := payload.get("description")) is not None:
        payload["description"] = beside_rows(description, rows, calculation=bool(version.inputs))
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
    describe_by: float | None = None,
    ordinal: bool = False,
) -> dict[str, Any]:
    """`version_payload` before its rows are projected: the selected rows, a chart's drawn rows
    included (`row_projection.stored_rows`), as the Parquet stores them, which a write reads only to
    check that the selection draws a value, and the `names` the drawing gave their variables. A
    chart states the `prices` of its native units where they are given. With `describe_by`
    (`description_deadline`), the drawing of a `revision` also has the card's `description`,
    where its version has one. `ordinal` says that the values are ranks (`holds_positions`)."""
    select = state.get("select", {})
    if "parquet" not in version.files:
        raise ProblemError("service_unavailable", detail="The version's frame is not ready.")
    tier, name = file_location(version, "parquet")
    try:
        with _frame_reader(runtime), runtime.files.open(tier, name) as stream:
            if "intent" not in select:
                return {"rows": read_rows(stream, kind=kind, select=select)}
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
                describer=_describer(runtime, revision, stream, deadline=describe_by)
                if describe_by is not None and revision is not None
                else None,
                ordinal=ordinal,
            )
            result: dict[str, Any] = {"rows": stored_rows(chart.rows)}
            if revision is not None:
                result["chart"] = chart.at_revision(
                    component_id=revision.id, revision=revision.revision
                ).public()
                # A drawing made without the graph has read no name.
                result["names"] = chart.names or None
            if chart.description is not None:
                result["description"] = chart.description
            return result
    except SelectionRejected as exc:
        raise _selection_problem(exc) from None
    except OriginalBusy as exc:
        raise ProblemError(
            "service_unavailable", detail="The version the card was made on did not answer."
        ) from exc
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


def description_deadline() -> float:
    """When a response that starts now stops making the descriptions that its versions do not store,
    for all its cards together."""
    return time.monotonic() + _DESCRIPTION_READ_SECONDS


def _describer(
    runtime: DatasetsRuntime, revision: ComponentRevision, stream: BinaryIO, *, deadline: float
) -> CardDescriber | None:
    """The describer of `revision`. It reads a stored description by the request's own deadline and
    makes none after `deadline`."""
    if runtime.enrichment is None:
        return None
    from dfo_apis.datasets.analysis.builds.version_descriptions import DescriptionReads
    from dfo_apis.presentation.components.card_description import CardDescriber
    from dfo_data_tools.materialise.output.formats import read_canonical_frame

    reads = DescriptionReads(
        datasets=runtime.store,
        code_index=runtime.definition_deps().code_index,
        enrichment=runtime.enrichment,
        deadline=bounded_deadline(None),
        make_by=bounded_deadline(deadline),
    )

    def frame() -> Frame | None:
        if stream.seek(0, SEEK_END) > _COUNTED_BYTES:
            return None
        stream.seek(0)
        return read_canonical_frame(stream.read())

    return CardDescriber(
        reads=reads, component_id=revision.id, revision=revision.revision, frame=frame
    )


@dataclass(frozen=True, slots=True)
class RequestBoundStore:
    """`store`, each of whose transactions borrows within the bound request deadline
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
                raise ProblemError(
                    "service_unavailable", detail="The saved frame is temporarily unavailable."
                ) from None
            raise ProblemError(
                "version_expired", detail="The exact rows of this saved card are unavailable."
            ) from None
        except PresentationStoreUnavailable as exc:
            if exc.sqlstate is not None and not (
                exc.connection_broken or exc.sqlstate.startswith(("08", "40", "53", "55", "57"))
            ):
                raise
            raise ProblemError(
                "service_unavailable", detail="The saved card is temporarily unavailable."
            ) from None
        except DatasetsStoreUnavailable as exc:
            if store_failure_is_permanent(exc.sqlstate):
                raise
            raise ProblemError(
                "service_unavailable", detail="The saved frame is temporarily unavailable."
            ) from None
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
    """The `/v2` component routes' reader of saved legacy cards: a frame store over the datasets
    pool (`build_live_frame_store`) and `presentation`, each read through `RequestBoundStore`,
    with the graph client the frame store reads. Success registers one datasets pool borrow,
    which the caller releases with the graph client. The settings are read before the frame
    store is built, so a settings error opens neither the borrow nor the graph client."""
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


def _drawn_version(tx: Transaction, *, dataset_id: str, version_id: str, recorded: bool) -> Version:
    try:
        return available_version(tx, dataset_id=dataset_id, version_id=version_id)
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


def attach_drawing(
    body: dict[str, Any],
    component: ComponentRevision,
    *,
    runtime: DatasetsRuntime,
    legacy_frames: Callable[[], LegacyFrames | None],
    saved: ReadPageItem | None = None,
    frozen_revision: bool = False,
    preview: ComponentPreview | None = None,
    describe_by: float | None = None,
) -> str | None:
    """Attach exactly the rows this revision draws, and the warnings of their version, and return
    the drawn version's cache tag. With `describe_by`
    (`description_deadline`), attach the card's `description` too."""

    def draw(version: Version) -> None:
        payload = version_payload(
            runtime,
            version,
            kind=component.kind,
            state=body,
            revision=component,
            describe_by=describe_by,
        )
        description = payload.pop("description", None)
        body["payload"] = payload
        if description is not None:
            body["description"] = description

    frozen = frozen_revision or saved is not None
    if not component.current and not frozen:
        return None
    frame = _legacy_frame(component, saved)
    source = body.get("source") or {}
    version_id = (
        (saved.frame_content_version or component.drawn_version)
        if saved
        else (component.drawn_version if frozen_revision else component.drawn_on)
    )
    version: Version | None = None
    if frame is not None:
        with runtime.store.transaction(deadline=bounded_deadline(None)) as tx:
            mapping = pinned_version_under(tx, frame.spec_id, frame.content_version)
            recorded = get_version(tx, frame.content_version)
            equivalent = mapping.new_version if mapping is not None else frame.content_version
            live = saved is None and source.get("version") is None
            if (
                (live or frozen_revision)
                and version_id is not None
                and version_id != equivalent
                and isinstance(source.get("dataset"), str)
            ):
                version = _drawn_version(
                    tx, dataset_id=source["dataset"], version_id=version_id, recorded=frozen
                )
                frame = FrameRef(spec_id=version.dataset_id, content_version=version.version_id)
            elif mapping is not None:
                version = _drawn_version(
                    tx,
                    dataset_id=mapping.dataset_id,
                    version_id=mapping.new_version,
                    recorded=frozen,
                )
            elif recorded is not None and recorded.dataset_id == frame.spec_id:
                version = available_version(
                    tx, dataset_id=recorded.dataset_id, version_id=recorded.version_id
                )
        if component.kind in _ROWS_KINDS and not draws_saved_card(component.editing_state):
            if version is None:
                raise ProblemError(
                    "version_expired", detail="The exact rows of this saved card are unavailable."
                )
            draw(version)
        elif component.kind in _ROWS_KINDS:
            legacy = legacy_frames()
            if legacy is None:
                raise ProblemError(
                    "service_unavailable", detail="Saved legacy frames are unavailable."
                )
            with _frame_reader(runtime):
                rows = legacy.rows(component, frame)
            body["payload"] = {
                "rows": served_rows(runtime, rows, version=version, component=component.id)
            } | _ordinal(holds_positions(version))
    elif isinstance(version_id, str) and isinstance(source.get("dataset"), str):
        with runtime.store.transaction(deadline=bounded_deadline(None)) as tx:
            version = _drawn_version(
                tx, dataset_id=source["dataset"], version_id=version_id, recorded=frozen
            )
        if component.kind in _ROWS_KINDS:
            draw(version)
            if preview is not None and component.kind == "line" and "chart" not in body["payload"]:
                from dfo_apis.presentation.components.chart import chart_manifest
                from dfo_data_tools.assembler.core.frame_view import frame_continuation

                preview.continuation = frame_continuation(
                    manifest=chart_manifest(
                        version, datasets=runtime.store, deadline=bounded_deadline(None)
                    )
                )
    if frozen:
        body.pop("drawn_on", None)
        body.pop("history", None)
        if version is not None:
            body["drawn_on"] = {"version": version.version_id}
    drawn = body.get("drawn_on")
    if version is not None and drawn is not None and drawn["version"] == version.version_id:
        drawn.update(retention(version))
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
        if version is not None and (description := body.get("description")) is not None:
            trace = cast("Mapping[str, Any]", (version.manifest or {}).get("trace") or {})
            body["description"] = beside_warnings(description, warnings, trace=trace)
    if version is None:
        return None
    links = body.setdefault("links", {})
    links["version_data"] = data_href(version.dataset_id, version.version_id, "csv")
    if body.get("kind") == "citation":
        links["version"] = version_href(version.dataset_id, version.version_id)
        body["cite_as"] = cite_as(version.version_id, site=PublicSiteSettings().public_site_url)
    return version.version_id


def attach_saved_history(
    body: dict[str, Any],
    drawings: Sequence[SavedDrawing],
    *,
    start: datetime,
    versions: Mapping[tuple[str, str], tuple[str, str]],
) -> None:
    """Project served versions alongside a frozen item without replacing its saved drawing. A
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
