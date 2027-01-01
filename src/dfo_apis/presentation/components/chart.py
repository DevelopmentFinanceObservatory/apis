"""Resolve native v2 chart intents against the recorded Parquet frame."""

from __future__ import annotations

import functools
import hashlib
import logging
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from io import BytesIO
from typing import TYPE_CHECKING, Any, BinaryIO, cast

import pyarrow.parquet as pq
from dfo_frame_grammar import (
    STAT_VAR_COLUMN,
    STATUS_COLUMN,
    TIME_PERIOD_COLUMN,
    UNIT_COLUMN,
    VALUE_COLUMN,
    ComposedUnit,
    Frame,
    unit_cell_from_json,
    unit_cells,
    unit_codes,
)

from dfo_analysis_engine.definition.lines import STAT_VAR_PREFIX
from dfo_apis.datasets.analysis.builds.variable_names import (
    frame_codes,
    frame_variables,
    is_calculated,
    plain_labels,
    variable_labels,
    variables_here,
)
from dfo_apis.datasets.analysis.published import PUBLISH_MAX_ROWS
from dfo_apis.presentation.components.saved_on import (
    OriginalUnread,
    SavedOn,
    original_values,
    with_values,
)
from dfo_apis.presentation.components.selection import (
    CHART_PAYLOAD_BYTES,
    ROW_ENVELOPE_BYTES,
    FrameDiffers,
    SelectionRejected,
    bounded_rows,
    encoded,
    frame_stream,
)
from dfo_apis.presentation.store.v2_component_reads import COMPONENT_ID
from dfo_data_tools.assembler.catalogue import BakedReleaseRegistry, CatalogueRelease
from dfo_data_tools.assembler.core.errors import AssemblerRefusal, BindingInvalid, ResourceExhausted
from dfo_data_tools.assembler.core.frame_view import (
    compute_structural_view,
    frame_continuation,
    hashable_cell,
)
from dfo_data_tools.assembler.core.ports import (
    Continuation,
    FrameRef,
    ResolvedFrame,
    RollingAnchor,
)
from dfo_data_tools.assembler.intents.reply import build_fact_summary
from dfo_data_tools.assembler.intents.resolve import ResolvedSeries
from dfo_data_tools.assembler.intents.rolling import period_fields
from dfo_data_tools.assembler.mint.dispatch import MintedComponent
from dfo_data_tools.assembler.mint.provenance import citation_sources_by_ref
from dfo_data_tools.assembler.mint.source_refs import check_source_refs
from dfo_data_tools.assembler.mint.validate import component_registry, validate
from dfo_data_tools.assembler.pipeline.candidate import build_candidate
from dfo_data_tools.assembler.pipeline.describe_frame import get_frame_view
from dfo_data_tools.assembler.pipeline.write import series_coordinates_for_storage
from dfo_data_tools.datacommons.graph.errors import GraphReadError
from dfo_data_tools.materialise.output.formats import (
    STORED_FRAME_DECODE_ERRORS,
    canonical_frame_document,
    read_canonical_frame_table,
)
from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline

if TYPE_CHECKING:
    from dfo_apis.datasets.analysis.builds.held_versions import HeldVersions, Sources
    from dfo_apis.datasets.serving.builds.native_units import NativeBasis
    from dfo_apis.presentation.components.card_description import CardDescriber
    from dfo_apis.stores.database.store import DatasetStore
    from dfo_apis.stores.database.v2_versions import Lineage, Version
    from dfo_data_tools.materialise.reads.enrichment import EnrichmentLookup
    from dfo_data_tools.platform.wire.caller import Caller

logger = logging.getLogger(__name__)

_MEMBER = {"line": "line_chart", "bar": "bar_chart", "table": "table", "key_number": "stat_card"}
_INTENT_POINTER = "/select/intent"


@dataclass(frozen=True)
class ChartDrawing:
    """A baked drawing and its selected source observations."""

    rows: list[dict[str, object]]
    _chart: Mapping[str, object]
    names: Mapping[str, str] = field(default_factory=dict)
    """The label of each variable that `rows` are of, by its bare id."""
    description: Mapping[str, object] | None = None
    """What the card is described by (`card_description.CardDescriber`), outside the chart."""
    _identity: tuple[str, int] | None = None

    @property
    def change(self) -> Mapping[str, object] | None:
        """The change a key number states beside its figure, with the two periods it compares."""
        payload = cast("Mapping[str, Any]", self._chart["resolved_payload"])
        return payload["component"].get("change")

    def at_revision(self, *, component_id: str, revision: int) -> ChartDrawing:
        """Attach the identifier and revision read from the Presentation store."""
        if (
            not isinstance(component_id, str)
            or not COMPONENT_ID.fullmatch(component_id)
            or type(revision) is not int
            or revision < 1
        ):
            raise SelectionRejected(
                "version_incompatible", "The chart has an invalid stored component revision."
            )
        return replace(self, _identity=(component_id, revision))

    def public(self) -> dict[str, object]:
        """Emit the chart after the caller has attached its stored revision."""
        if self._identity is None:
            raise SelectionRejected(
                "version_incompatible", "A chart must have a stored revision before it is read."
            )
        component_id, revision = self._identity
        return {
            **self._chart,
            "resolved_payload": {
                **cast("Mapping[str, object]", self._chart["resolved_payload"]),
                "component_id": component_id,
                "revision": revision,
            },
        }


@dataclass(slots=True)
class _DecodedFrame:
    """What one page read keeps: the last frame drawn, and of each version its cards were made
    on the values v1's rules compare (`original_values`), or why its file cannot be read."""

    version: Version | None = None
    frame: ResolvedFrame | None = None
    originals: dict[str, ResolvedFrame | str] = field(default_factory=dict)


_decoded_frame = ContextVar[_DecodedFrame | None]("component_decoded_frame", default=None)


@contextmanager
def component_draw_scope() -> Generator[None]:
    """Reuse a decoded frame across consecutive items in a page without retaining several large
    frames, and read each version the items' cards were made on once."""
    token = _decoded_frame.set(_DecodedFrame())
    try:
        yield
    finally:
        _decoded_frame.reset(token)


@dataclass(frozen=True)
class _ChartFrameStore:
    """A read-only assembler port over one frame already resolved by the caller."""

    frame: ResolvedFrame

    def load(self, *, frame_ref: FrameRef) -> ResolvedFrame:
        if frame_ref != self.frame.frame_ref:
            raise SelectionRejected("version_incompatible", "The intent names another frame.")
        return self.frame

    def pin(
        self, *, frame_ref: FrameRef, component_id: str, caller: Caller | None = None
    ) -> bool | None:
        raise RuntimeError("The chart selector has no write access.")


def chart_intent(state: Mapping[str, object]) -> dict[str, object]:
    """Use one authored title for both the editing state and its drawing."""
    selection = cast(Mapping[str, object], state["select"])
    intent = dict(cast(Mapping[str, object], selection["intent"]))
    if "title" in state:
        intent["title"] = state["title"]
    return intent


def draw_chart(
    stream: BinaryIO,
    *,
    version: Version,
    kind: str,
    intent: Mapping[str, object],
    datasets: DatasetStore | None = None,
    enrichment: EnrichmentLookup | None = None,
    stored_selection: bool = False,
    saved_on: SavedOn | None = None,
    led: bool = True,
    priced_unit: Callable[[object, object], Mapping[str, object] | str | None] | None = None,
    describer: CardDescriber | None = None,
    ordinal: bool = False,
    price_basis: Callable[[object], NativeBasis | None] | None = None,
    held: HeldVersions | None = None,
) -> ChartDrawing:
    """Resolve and validate a drawing without changing either store. With `saved_on`, a mapped
    card's, the selection binds by v1's rules, which read the version the card was made on only
    when `version` lacks a listed value. Without `led` no label says that its values are changes or
    ranks (`variable_names.written_labels`). `priced_unit` gives the currency and prices the drawing
    states for a native unit (`ResolvedFrame.priced_unit`), and `price_basis` the basis its labels
    name a unit at (`_with_unit_labels`). `describer` describes the card drawn. `ordinal` says that
    the values are ranks (`ResolvedFrame.ordinal`). `held` has what is under `version` where the
    caller has read it, in place of reads of `datasets`."""
    member = _MEMBER.get(kind) if isinstance(kind, str) else None
    if member is None or not isinstance(intent, Mapping):
        raise SelectionRejected(
            "version_incompatible",
            "Choose a chart kind and intent object.",
            pointer=_INTENT_POINTER,
        )
    for name in ("type", "frame_ref"):
        if name in intent:
            raise SelectionRejected(
                "version_incompatible",
                "The component and its source supply the chart type and frame.",
                pointer=f"{_INTENT_POINTER}/{name}",
            )
    release = BakedReleaseRegistry().pinned()
    with _selection_errors(pointer=_INTENT_POINTER):
        read = _draw_frame if led else functools.partial(_read_frame, led=False)
        frame = read(stream, version=version, datasets=datasets, enrichment=enrichment, held=held)
        graph_names = frame.labels
        frame = replace(
            _with_unit_labels(frame, price_basis), priced_unit=priced_unit, ordinal=ordinal
        )
        load_original = None
        if saved_on is not None:
            frame = replace(frame, codes_by_label=saved_on.codes_by_label(frame))
            load_original = functools.cache(
                functools.partial(_original_frame, saved_on, drawn=frame, enrichment=enrichment)
            )
        elif datasets is not None:
            intent = _in_version(intent, frame=frame, version=version, datasets=datasets)
        patch = _patch(frame, member=member, intent=intent, mapped=saved_on is not None)
        candidate = build_candidate(
            patch=patch,
            current=None,
            is_create=True,
            release=release,
            frame_store=_ChartFrameStore(frame),
            resolved_frame=frame,
            load_stored_frame=load_original,
            clock=lambda: version.built_at,
            stored_selection=stored_selection,
        )
        _validate_drawing(candidate.minted, release=release, dated=frame.retrieved_on is not None)
        rows = _drawn_rows(candidate.series, minted=candidate.minted)
        chart = {
            "catalog_version": release.catalog_version,
            "stored_intent": dict(candidate.stored_intent),
            "resolved_payload": _payload(candidate.minted, release=release),
            "fact_summary": build_fact_summary(
                component=candidate.minted.component,
                member=member,
                stored_intent=candidate.stored_intent,
                formatter_profile=release.formatter_profile,
                series_coordinates=series_coordinates_for_storage(series=candidate.series),
                # These parameters identify diagnostics only. A candidate has no stored revision.
                component_id="",
                revision=0,
                changed=(),
                catalog_version=release.catalog_version,
                ordinal=ordinal,
            ),
            **period_fields(intent=candidate.stored_intent, component=candidate.minted.component),
        }
        if len(encoded({"chart": chart, "rows": rows})) > CHART_PAYLOAD_BYTES:
            raise SelectionRejected(
                "limit_exceeded",
                "The resolved chart and its rows must fit in the component response.",
            )
        # A reader of the rows names their variables and codes as the drawing does.
        drawn = {
            cell.removeprefix("dcid:")
            for row in rows
            for column, cell in row.items()
            if (column == "stat_var" or column.startswith(STAT_VAR_PREFIX))
            and isinstance(cell, str)
        }
        names = {ref: frame.labels[ref] for ref in sorted(drawn) if ref in frame.labels}
        return ChartDrawing(
            rows=rows,
            _chart=chart,
            names=names,
            description=describer.describe(
                candidate, frame=frame, names=names, rows=rows, graph_names=graph_names
            )
            if describer
            else None,
        )


def frame_view(
    stream: BinaryIO,
    *,
    version: Version,
    dimension: str | None = None,
    query: str | None = None,
    datasets: DatasetStore | None = None,
    enrichment: EnrichmentLookup | None = None,
    price_basis: Callable[[object], NativeBasis | None] | None = None,
) -> Mapping[str, object]:
    """Describe the canonical frame and its selectable values without a legacy frame read. Its
    labels name each unit at its `price_basis` (`_with_unit_labels`)."""
    if dimension is not None and not isinstance(dimension, str):
        raise SelectionRejected(
            "version_incompatible", "The dimension must be text.", pointer="/dimension"
        )
    if query is not None and not isinstance(query, str):
        raise SelectionRejected("version_incompatible", "The query must be text.", pointer="/query")
    with _selection_errors(pointer="/dimension"):
        frame = _with_unit_labels(
            _read_frame(stream, version=version, datasets=datasets, enrichment=enrichment),
            price_basis,
        )
        result = get_frame_view(
            frame_ref=frame.frame_ref,
            frame_store=_ChartFrameStore(frame),
            dimension=dimension,
            query=query,
        )
        if len(encoded(result)) > ROW_ENVELOPE_BYTES:
            raise SelectionRejected(
                "limit_exceeded", "The frame view must fit in 2 MiB.", pointer="/dimension"
            )
        return result


@contextmanager
def _selection_errors(*, pointer: str) -> Generator[None]:
    try:
        yield
    except ResourceExhausted as exc:
        raise SelectionRejected("limit_exceeded", exc.detail, pointer=pointer) from None
    except BindingInvalid as exc:
        raise SelectionRejected("value_unmatched", exc.detail, pointer=pointer) from None
    except AssemblerRefusal as exc:
        raise SelectionRejected("version_incompatible", exc.detail, pointer=pointer) from None
    except MemoryError:
        raise
    except (*STORED_FRAME_DECODE_ERRORS, TypeError, ValueError, KeyError, RecursionError):
        raise SelectionRejected(
            "version_incompatible",
            "The chart intent or source frame could not be read.",
            pointer=pointer,
        ) from None


def _draw_frame(
    stream: BinaryIO,
    *,
    version: Version,
    datasets: DatasetStore | None,
    enrichment: EnrichmentLookup | None,
    held: HeldVersions | None = None,
) -> ResolvedFrame:
    cache = _decoded_frame.get()
    if cache is not None and version == cache.version and cache.frame is not None:
        return cache.frame
    if cache is not None:
        cache.frame = None
    frame = _read_frame(
        stream, version=version, datasets=datasets, enrichment=enrichment, held=held
    )
    if cache is not None:
        cache.version = version
        cache.frame = frame
    return frame


def _original_frame(
    saved_on: SavedOn, *, drawn: ResolvedFrame, enrichment: EnrichmentLookup | None
) -> ResolvedFrame | None:
    """The frame a mapped card was made on, which can be the one drawn. `None`, which binds the
    listed values that are left, when it cannot be read for a card that already stands there."""
    try:
        return _read_original(saved_on, drawn=drawn, enrichment=enrichment)
    except OriginalUnread:
        # V1 draws the values that are left too, once its frame of a calculation is gone.
        if saved_on.settled or saved_on.frame.spec_id.startswith("ops_"):
            return None
        raise


def _read_original(
    saved_on: SavedOn, *, drawn: ResolvedFrame, enrichment: EnrichmentLookup | None
) -> ResolvedFrame:
    if saved_on.values is not None:
        return with_values(drawn, saved_on.values)
    version = saved_on.version()
    if version.version_id == drawn.frame_ref.content_version:
        return drawn
    cache = _decoded_frame.get()
    originals = cache.originals if cache is not None else {}
    if (found := originals.get(version.version_id)) is None:
        try:
            read = _read_frame(
                BytesIO(saved_on.file_bytes(version)),
                version=version,
                datasets=saved_on.datasets,
                enrichment=enrichment,
            )
            found = with_values(read, original_values(read))
        except OriginalUnread as exc:
            found = exc.why
        except MemoryError:
            raise
        except (SelectionRejected, FrameDiffers, *STORED_FRAME_DECODE_ERRORS):
            found = "has a file that cannot be read"
        originals[version.version_id] = found
    if isinstance(found, str):
        raise OriginalUnread(saved_on.frame, found)
    return found


def _read_frame(
    stream: BinaryIO,
    *,
    version: Version,
    datasets: DatasetStore | None,
    enrichment: EnrichmentLookup | None,
    led: bool = True,
    held: HeldVersions | None = None,
) -> ResolvedFrame:
    file = version.files.get("parquet")
    if file is None or file.bytes <= 0:
        raise SelectionRejected("version_incompatible", "The source version has no Parquet frame.")
    stream = frame_stream(stream)
    if pq.ParquetFile(stream).metadata.num_rows > PUBLISH_MAX_ROWS:
        raise SelectionRejected(
            "limit_exceeded", f"A chart can read a frame with at most {PUBLISH_MAX_ROWS} rows."
        )
    stream.seek(0)
    data = stream.read(file.bytes + 1)
    if len(data) != file.bytes or hashlib.sha256(data).hexdigest() != file.sha256:
        raise FrameDiffers("The Parquet frame does not match the recorded version.")
    table = read_canonical_frame_table(data)
    document = canonical_frame_document(table)
    # The lineage read keeps the bound request deadline, as the label read below does.
    manifest = chart_manifest(
        version, datasets=datasets, deadline=bounded_deadline(None), held=held
    )
    data_built_at = (
        _data_built_at(version, datasets=datasets)
        if held is None
        else held.data_built_at[version.version_id]
    )
    continuation = frame_continuation(manifest=manifest)
    resolved = version.resolved_periods or {}
    period, rule = resolved.get("period"), resolved.get("rule")
    labels = _labels(
        Frame(columns=tuple(table.column_names), table=table),
        version=version,
        datasets=datasets,
        enrichment=enrichment,
        led=led,
    )
    labels.update(
        (ref, label)
        for ref, source in citation_sources_by_ref(manifest).items()
        if isinstance(label := source.get("label"), str)
    )
    return ResolvedFrame(
        frame_ref=FrameRef(spec_id=version.dataset_id, content_version=version.version_id),
        frame=document,
        structural_view=compute_structural_view(frame=document, continuation=continuation),
        manifest=manifest,
        labels=labels,
        retrieved_on=None if data_built_at is None else data_built_at.astimezone(UTC).date(),
        anchor=RollingAnchor(period=period, rule=rule, left_out=None)
        if isinstance(period, str) and isinstance(rule, str)
        else None,
        continuation=continuation,
    )


def _labels(
    frame: Frame,
    *,
    version: Version,
    datasets: DatasetStore | None,
    enrichment: EnrichmentLookup | None,
    led: bool,
) -> dict[str, str]:
    """The graph's label of each node `frame` names, and the name of each variable that a step of
    `version` wrote (`variable_names.variable_labels`), under its id with `dcid:` and without. With
    `led` a series the graph misnames has its publisher's name (`with_publisher_names`)."""
    if enrichment is None:
        return {}
    from dfo_apis.datasets.serving.builds.facts import frame_refs
    from dfo_apis.datasets.serving.builds.publisher_names import with_publisher_names

    refs = frame_refs(lambda: iter((frame,)))
    try:
        facts = enrichment.lookup(refs, deadline=bounded_deadline(None))
    except GraphReadError as exc:
        logger.warning(
            "Component labels unavailable for %d references: %s", len(refs), type(exc).__name__
        )
        facts = {}
    if led:
        facts = with_publisher_names({ref: facts.get(ref, {}) for ref in refs})
    bare = {ref: values["label"] for ref, values in facts.items() if values.get("label")}
    refs, units = frame_variables(frame.table), unit_texts(frame)
    if led:
        bare |= variable_labels(refs, codes=frame_codes(frame.table), version=version, units=units)
    else:
        bare |= plain_labels(
            {ref: bare.get(ref) for ref in refs},
            version=version,
            datasets=datasets,
            enrichment=enrichment,
            deadline=bounded_deadline(None),
            units=units,
        )
    return {**bare, **{f"dcid:{ref}": label for ref, label in bare.items()}}


def _with_unit_labels(
    frame: ResolvedFrame, price_basis: Callable[[object], NativeBasis | None] | None
) -> ResolvedFrame:
    """`frame` with each unit labelled as its rows and downloads name it (`native_label`,
    `quotient_label`), "Constant 2022 US dollars, donor prices", at the `price_basis` of its
    `stat_var`. A unit whose variables give it several names keeps the graph's, as every unit does
    without `price_basis`."""
    if price_basis is None:
        return frame
    from dfo_apis.datasets.serving.builds.native_units import native_label, quotient_label

    columns = cast("Sequence[str]", frame.frame["columns"])
    unit_at, stat_var_at = columns.index(UNIT_COLUMN), columns.index(STAT_VAR_COLUMN)
    cells = {
        (cast("str", hashable_cell(row[unit_at])), row[stat_var_at]): row[unit_at]
        for row in cast("Sequence[Sequence[object]]", frame.frame["rows"])
        if row[unit_at] is not None
    }
    names: dict[str, set[str | None]] = {}
    for (text, stat_var), cell in cells.items():
        unit, basis = unit_cell_from_json(cell), price_basis(stat_var)
        names.setdefault(text, set()).add(
            quotient_label(unit, basis, frame.labels.get)
            if isinstance(unit, ComposedUnit)
            else native_label(unit, basis, frame.labels.get(text))
        )
    labels = {
        text: name for text, found in names.items() if len(found) == 1 for name in found if name
    }
    return replace(frame, labels={**frame.labels, **labels})


def _data_built_at(version: Version, *, datasets: DatasetStore | None) -> datetime | None:
    """When the data of `version` were built (`v2_versions.data_built_at`), `None` for a derived
    version with no store to read."""
    from dfo_apis.stores.database import v2_versions

    stated = v2_versions.stated_data_built_at(version)
    if stated is not None or datasets is None:
        return stated
    with datasets.transaction(deadline=bounded_deadline(None)) as tx:
        return v2_versions.data_built_at(tx, version)


def unit_texts(frame: Frame) -> list[str]:
    """The text of each distinct unit of `frame`. That of a composed unit names the variables whose
    amounts have no unit."""
    from dfo_apis.datasets.serving.builds.files import served_unit_text

    column = frame.table.column(UNIT_COLUMN)
    return [
        text for cell in unit_cells(column, unit_codes(column)) if (text := served_unit_text(cell))
    ]


def chart_manifest(
    version: Version,
    *,
    datasets: DatasetStore | None,
    deadline: float | None = None,
    held: HeldVersions | None = None,
) -> Mapping[str, object]:
    """Use recorded input lineage when a derived version has no native manifest. The lineage is what
    `held` has of it, or is read from `datasets`, whose connection borrow ends by `deadline`, a
    `time.monotonic` instant, when one is given."""
    if version.manifest is not None:
        return version.manifest
    manifest: dict[str, object] = {"computed": bool(version.inputs)}
    if not version.inputs:
        return manifest
    if held is not None:
        return manifest | _under(version, sources=held.sources)
    if datasets is None:
        return manifest

    from dfo_apis.datasets.analysis.builds.held_versions import read_sources

    with datasets.transaction(deadline=deadline) as tx:
        return manifest | _under(version, sources=functools.partial(read_sources, tx))


def version_continuation(
    version: Version, *, datasets: DatasetStore | None, held: HeldVersions | None = None
) -> Continuation | None:
    """The estimates that continue a series of `version`, from what `chart_manifest` reads."""
    manifest = chart_manifest(
        version, datasets=datasets, deadline=bounded_deadline(None), held=held
    )
    return frame_continuation(manifest=manifest)


def _under(version: Version, *, sources: Callable[[Sequence[str]], Sources]) -> dict[str, object]:
    """The continuations and the citations of the versions under `version`, in the order and with
    the names that the citation of `version` states, so that a drawing cites them as it does."""
    from dfo_apis.datasets.analysis.builds.stored_inputs import input_continuations

    citations: dict[str, Mapping[str, object]] = {}

    def read(ids: Sequence[str]) -> Mapping[str, Lineage]:
        lineages, cited = sources(ids)
        for version_id in sorted(cited):
            for ref, citation in citation_sources_by_ref(cited[version_id]).items():
                citations.setdefault(ref, citation)
        return lineages

    continuations = input_continuations(
        (version.inputs[name] for name in sorted(version.inputs)), read=read
    )
    stated = {
        ref: {**citations[ref], "label": entry["source"]}
        for entry in cast("Sequence[Mapping[str, str]]", version.facts.get("citation") or ())
        if (ref := entry.get("ref")) in citations
    }
    return {
        "continuations": [entry.as_entry() for entry in continuations],
        "citation": {
            "sources": [
                *stated.values(),
                *(each for ref, each in citations.items() if ref not in stated),
            ]
        },
    }


def _in_version(
    intent: Mapping[str, object],
    *,
    frame: ResolvedFrame,
    version: Version,
    datasets: DatasetStore,
) -> Mapping[str, object]:
    """`intent` with each calculated variable that it selects under the id the variable has in
    `version`. A selection is written with the ids of the version it was made on, and a calculation
    has others in each version (`variable_names.variables_here`). One with none here stays as it is,
    which the binding refuses."""
    selection = intent.get("select")
    if not isinstance(selection, Mapping):
        return intent
    stated = selection.get(STAT_VAR_COLUMN)
    named = stated if isinstance(stated, list) else [stated]
    calculated = [each for each in named if isinstance(each, str) and is_calculated(each)]
    if not calculated:
        return intent
    column = cast("Sequence[str]", frame.frame["columns"]).index(STAT_VAR_COLUMN)
    held = {row[column] for row in cast("Sequence[Sequence[object]]", frame.frame["rows"])}
    absent = [each.removeprefix("dcid:") for each in calculated if each not in held]
    if not absent:
        return intent
    with datasets.transaction(deadline=bounded_deadline(None)) as tx:
        found = variables_here(tx, absent, version=version)
    here = {f"dcid:{ref}": f"dcid:{own}" for ref, own in found.items()}
    renamed = [here.get(each, each) if isinstance(each, str) else each for each in named]
    return {
        **intent,
        "select": {
            **selection,
            STAT_VAR_COLUMN: renamed if isinstance(stated, list) else renamed[0],
        },
    }


def _patch(
    frame: ResolvedFrame, *, member: str, intent: Mapping[str, object], mapped: bool = False
) -> dict[str, object]:
    """`intent` with its type and frame. A selection that names no variable takes the frame's own:
    each of them when it is empty, which the assembler refuses, and the only one otherwise. A
    table draws a column for each name it selects, so a `mapped` card's table, which draws the
    columns v1 drew, keeps its selection as saved."""
    patch = dict(intent)
    selection = patch.get("select", {})
    if isinstance(selection, Mapping) and STAT_VAR_COLUMN not in selection:
        columns = cast("Sequence[str]", frame.frame["columns"])
        rows = cast("Sequence[Sequence[object]]", frame.frame["rows"])
        column = columns.index(STAT_VAR_COLUMN)
        variables = list(dict.fromkeys(row[column] for row in rows))
        if not variables:
            raise SelectionRejected("value_unmatched", "The source frame has no observations.")
        as_saved = mapped and member == "table"
        if not selection or (len(variables) == 1 and not as_saved):
            patch["select"] = {
                **selection,
                STAT_VAR_COLUMN: variables[0] if len(variables) == 1 else variables,
            }
    patch["type"] = member
    patch["frame_ref"] = {
        "spec_id": frame.frame_ref.spec_id,
        "content_version": frame.frame_ref.content_version,
    }
    return patch


def _payload(minted: MintedComponent, *, release: CatalogueRelease) -> dict[str, object]:
    return {
        "schema_version": release.schema_version,
        "catalog_version": release.catalog_version,
        "provenance": minted.provenance,
        "component": minted.component,
    }


def _validate_drawing(
    minted: MintedComponent, *, release: CatalogueRelease, dated: bool = True
) -> None:
    """Validate the baked fields before an ID and revision exist. Not `dated`, the sources need no
    `retrieved`, which a drawing leaves out where the date of its data is not known."""
    payload = _payload(minted, release=release)
    schema = release.envelope_schema if dated else _undated_schema(release.envelope_schema)
    required = cast("Sequence[str]", schema["required"])
    validate(
        schema={
            **schema,
            "required": [key for key in required if key not in {"component_id", "revision"}],
        },
        instance=payload,
        at=(),
        legal_fields=tuple(payload),
        registry=component_registry(release),
    )
    check_source_refs(payload)


def _undated_schema(schema: Mapping[str, object]) -> dict[str, object]:
    """The envelope `schema` with `retrieved` optional on a source."""
    undated = deepcopy(dict(schema))
    defs = cast("dict[str, Any]", undated["$defs"])
    defs["provenance"]["properties"]["sources"]["items"]["required"].remove("retrieved")
    return undated


def _drawn_rows(
    series: Sequence[ResolvedSeries], *, minted: MintedComponent
) -> list[dict[str, object]]:
    """The source rows of the drawing in the order it draws them, series by series and each from
    its first period to its last."""
    groups = {group.id: group for group in series}
    # A bar chart can rank its series after they are resolved.
    drawn = cast("Sequence[Mapping[str, str]]", minted.component.get("series") or ())
    order = [one["id"] for one in drawn] or list(groups)
    return bounded_rows(
        dict(row)
        for series_id in order
        for row in sorted(groups[series_id].rows, key=lambda row: str(row[TIME_PERIOD_COLUMN]))
        if row[TIME_PERIOD_COLUMN] in minted.drawn_periods.get(series_id, ())
        and row.get(STATUS_COLUMN) is None
        and row.get(VALUE_COLUMN) is not None
    )
