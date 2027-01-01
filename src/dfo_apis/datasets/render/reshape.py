"""Renders materialised frames as CSV, XLSX or Parquet. The party-totals cut, decode, groupby,
selection, enrichment and pivot run in that order. Only a cut that drops rows and a groupby
collapse mint a new version. Writers read fixed-size slices, so a rendering of the stored frame
has the bytes of one of the fresh frame.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from functools import partial
from typing import cast

import pyarrow as pa
import pyarrow.compute as pc
from dfo_frame_grammar import TIME_PERIOD_COLUMN, Frame
from dfo_frame_grammar.arrow import build_frame_from_arrow

from dfo_apis.datasets.admission.ledger import CapacityOverCeiling
from dfo_apis.datasets.frames.decode import build_decode_plan, distinct_string_cells
from dfo_apis.datasets.frames.groupby import (
    SpliceCheck,
    adds_stat_vars,
    collapse_axes,
    contributing_dcids,
    kept_axes,
    levels_in_frame,
    refuse_decode_gaps,
    refuse_frameless_sum,
    refuse_groupby_stat_vars,
    refuse_mixed_latest_sum,
    refuse_provenance_disagreement,
    refuse_stat_var_collision,
    refuse_unknown_by_axes,
    roll_up_levels,
    splices_components,
    sums_components,
    sums_stat_vars,
    unsummed_axes,
    yields_grammar_frame,
)
from dfo_apis.datasets.frames.party_totals import (
    CutFrame,
)
from dfo_apis.datasets.frames.query_options import QueryOptionsInvalid
from dfo_apis.datasets.frames.reporter_checks import (
    MemberCoverage,
    ReporterCheck,
)
from dfo_apis.datasets.models.manifest import (
    CitationSource,
    PartyTotalsLeftOutModel,
)
from dfo_apis.datasets.models.options import GroupbyOptions, MintOptions
from dfo_apis.datasets.render.collapse import (
    KEPT_AXIS_PREFIX,
    STAT_VAR_COLUMN,
    STAT_VAR_REF_PREFIX,
    STATUS_COLUMN,
    Collapsed,
    FrameSlice,
    GroupbyCollapseRendering,
    declared_frame_composite,
    groupby_population,
    monotonic,
    note_reporter_rows,
    note_splice_rows,
    noting_reporters,
    reporter_warnings,
    selected_table_rows,
)
from dfo_apis.datasets.render.renditions import FRAME_LAYOUT, logger
from dfo_apis.datasets.wire.capabilities import ENABLED_ENRICHMENTS
from dfo_apis.datasets.wire.codes.materialise import CapabilityUnavailable
from dfo_data_tools.datacommons.graph.errors import GraphReadError
from dfo_data_tools.indexes.code_index.model.composites import (
    components_splice,
)
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import (
    PartyRow,
    level_axes,
    summable_axes,
)
from dfo_data_tools.indexes.code_index.views.members import (
    absent_member_reads_zero,
    absent_reads_zero_in,
    overlapping_reporters,
    reports_overlapping_accounts,
)
from dfo_data_tools.materialise.download.bundle_sources import (
    composite_bundle_labels,
)
from dfo_data_tools.materialise.frames.content_version import (
    mint_version_from_digest,
    stream_frame_sha256,
)
from dfo_data_tools.materialise.frames.frame_build import (
    ParquetFrameChunks,
    build_frame,
    unit_cell_for_rebuild,
)
from dfo_data_tools.materialise.output.formats import (
    FORMAT_COLUMN_CAPS,
    ArrowRows,
    Table,
    WrittenArtifact,
    write_csv,
    write_excel,
    write_parquet,
)
from dfo_data_tools.materialise.output.groupby_codes import (
    CodesCollapse,
    FoldDeadlinePassed,
    GroupedTable,
    collapse_codes,
    rows_table,
)
from dfo_data_tools.materialise.output.pivot import (
    DecodePlan,
    EnrichmentPlan,
    GroupbyPlan,
    ParsedColumns,
    PivotPlan,
    ReshapePlan,
    apply_reshapes,
    check_decode_requests,
    parse_column_tokens,
)
from dfo_data_tools.materialise.output.projection import (
    axis_source_column,
    long_layout_written_tokens,
    long_output_selection,
)
from dfo_data_tools.materialise.output.reshape import (
    SUPPORTED_ENRICHMENTS,
    ColumnUnknownError,
    ExpectedPopulation,
    classify_columns,
    enrichment_unavailable_warning,
    lookup_cell,
)
from dfo_data_tools.materialise.output.reshape import Table as ReshapeTable
from dfo_data_tools.materialise.reads.enrichment import (
    PARTY_FIELDS,
    EnrichmentLookup,
)
from dfo_data_tools.materialise.vocabulary.codes import MaterialisationWarning
from dfo_data_tools.materialise.vocabulary.errors import MaterialisationUsageError
from dfo_data_tools.platform.vocabulary.columns import (
    REPORTING_ORGANISATION_COLUMN,
)
from dfo_data_tools.platform.wire.named import named_capped
from dfo_data_tools.platform.wire.problem import Alternative
from dfo_data_tools.platform.wire.validation import pointer_segment

ZIP_FIXED_DATE_TIME = (1980, 1, 1, 0, 0, 0)

FORMAT_WRITERS: Mapping[str, Callable[..., WrittenArtifact]] = {
    "csv": write_csv,
    "xlsx": write_excel,
    "parquet": write_parquet,
}

_FORMAT_COLUMN_CAP_KEYS: Mapping[str, str] = {"csv": "csv", "xlsx": "excel", "parquet": "parquet"}

COLUMN_TYPES: Mapping[str, str] = {"value": "number"}
"""Fixed so a file with no rows types `value` as a file with rows does."""


def entity_roles(role_columns: Sequence[str]) -> tuple[str, ...]:
    """Every role but the kept code axis columns a collapse adds."""
    return tuple(role for role in role_columns if not role.startswith(KEPT_AXIS_PREFIX))


@dataclass(frozen=True)
class ReshapeResult:
    """`warning_order` records decode-then-enrichment order for merging chunk warnings."""

    table: Table
    warnings: tuple[MaterialisationWarning, ...]
    collapse: GroupbyCollapseRendering | None
    warning_order: tuple[str, ...]


@dataclass(frozen=True)
class DerivedVersion:
    """A version minted by the rendering: a collapse, a party-totals cut, or a collapse of a cut.
    `content_version` is minted from `frame_sha256` alone.
    """

    frame_chunks: Callable[[], Iterator[Frame]]
    role_columns: tuple[str, ...]
    rows: int
    distinct: Mapping[str, int]
    frame_sha256: str
    content_version: str
    summed: bool
    party_totals_left_out: tuple[PartyTotalsLeftOutModel, ...]
    adds: bool = True
    groupby: GroupbyOptions | None = None
    reporters_summed: bool = False


class FrameMode(StrEnum):
    """Which minting operations a stored frame already includes, so the renderer can
    skip them (`recorded_rendering.serving_frames`).

    `RAW`: the version's rows before any minting option, the frame of a raw version or the base
    frame of a derived one. The render cuts party totals, applies the groupby and decodes as the
    version's options ask. `SUMMED`: a derived version's groupby collapse
    (`DerivedVersion.summed`). The render skips the cut and the groupby, and the frame is
    decoded. `CUT`: a derived version's party-totals cut frame. The render skips the cut and
    applies the version's groupby and decode, which sum the rows when the collapse is not a
    dedicated grammar frame (`reshape_groupby_collapse`)."""

    RAW = "raw"
    SUMMED = "summed"
    CUT = "cut"


def check_options_supported(options: MintOptions, *, code_index: CodeIndex | None) -> None:
    """Refuse an unsupported `groupby.levels` or `groupby.codes` before any resolution or read. A
    `None` index checks nothing.

    Raises:
        QueryOptionsInvalid: An unknown axis, or a code that matches no row.
    """
    if code_index is None or options.groupby is None:
        return
    summable = summable_axes(code_index.declarations)
    levels = options.groupby.levels or {}
    for code_system, listed in (options.groupby.codes or {}).items():
        pointer = f"/options/groupby/codes/{pointer_segment(code_system)}"
        if code_system not in summable:
            raise QueryOptionsInvalid(
                pointer=pointer,
                detail=f"groupby.codes names {code_system!r}, which this deployment does not "
                "declare a summable code system",
            )
        depth = levels.get(code_system)
        if unselectable := _unselectable_codes(
            listed, code_system=code_system, depth=depth, code_index=code_index
        ):
            at_depth = "" if depth is None else f" at or above levels depth {depth}"
            raise QueryOptionsInvalid(
                pointer=pointer,
                detail=f"groupby.codes lists {named_capped(unselectable)} under "
                f"{code_system!r}, which are no {code_system} code dcids{at_depth} in this "
                f"deployment's code index, so they select no row; list the dcids the "
                f"stat_var_{code_system} column holds",
            )
    if options.groupby.levels is None:
        return
    allowed = level_axes(code_index.declarations)
    for code_system in options.groupby.levels:
        if code_system not in allowed:
            raise QueryOptionsInvalid(
                pointer=f"/options/groupby/levels/{pointer_segment(code_system)}",
                detail=f"groupby.levels names {code_system!r}, which this deployment does not "
                "declare a summable hierarchical code system disjoint from its children; it "
                f"declares {sorted(allowed)!r}",
            )


def _unselectable_codes(
    listed: Sequence[str], *, code_system: str, depth: int | None, code_index: CodeIndex
) -> list[str]:
    """Codes no row can contain: not a code dcid of the system, or below the `levels` depth."""
    unselectable: list[str] = []
    for code in listed:
        row = code_index.code_by_dcid(code)
        rolled = None if depth is None else code_index.ancestor_at_depth(code, depth)
        if row is None or row.code_system != code_system or rolled not in (None, code):
            unselectable.append(code)
    return unselectable


def column_cap(format: str) -> int:
    """`None`, uncapped, maps to `sys.maxsize`."""
    cap = FORMAT_COLUMN_CAPS[_FORMAT_COLUMN_CAP_KEYS[format]]
    return cap if cap is not None else sys.maxsize


def enrichment_refs(table: Table, *, enrichments: Sequence[tuple[str, str]]) -> tuple[str, ...]:
    """Requests naming one entity column share one ref set."""
    columns = sorted({entity_column for entity_column, _field in enrichments})
    refs: list[str] = []
    seen: set[str] = set()
    for column in columns:
        for ref in distinct_string_cells(table, column):
            if ref not in seen:
                seen.add(ref)
                refs.append(ref)
    return tuple(refs)


RESHAPE_CHUNK_ROWS = 8192
"""Matches the writer and profile slices. Larger chunks would rebuild rows many times over in
`to_pylist()`.
"""


def reslice_chunks(chunks: Iterable[Frame]) -> Iterator[Table]:
    """Yields slices counted from the first row, so a rendering's bytes do not depend on how the
    frame was chunked: a writer types its columns from the first. An empty frame yields one empty
    slice. A slice converts its rows once, since each `Frame.rows` access rebuilds them.
    """
    columns: tuple[str, ...] | None = None
    pending: list[pa.Table] = []
    pending_rows = 0
    yielded = False
    for chunk in chunks:
        columns = chunk.columns
        pending.append(chunk.table)
        pending_rows += chunk.table.num_rows
        while pending_rows >= RESHAPE_CHUNK_ROWS:
            buffered = pa.concat_tables(pending)
            yield frame_rows(columns, buffered.slice(0, RESHAPE_CHUNK_ROWS))
            yielded = True
            pending = [buffered.slice(RESHAPE_CHUNK_ROWS)]
            pending_rows -= RESHAPE_CHUNK_ROWS
    if columns is not None and (pending_rows or not yielded):
        yield frame_rows(columns, pa.concat_tables(pending))


def frame_rows(columns: tuple[str, ...], table: pa.Table) -> Table:
    return cast(Table, FrameSlice(columns=columns, table=table))


class FoldPastCeiling(CapacityOverCeiling):
    """`too_many_rows` (`rows`) for a frame past the rows a groupby that sums it may fold
    (`refuse_past_fold_ceiling`). The ceiling is the process's `groupby_fold_max_rows`, derived
    from the bytes its outside class may reserve (`config.fold_rows_fitting`), or the operations
    worker's, so another instance can fold what this one refuses: it is a refusal for capacity,
    and a comparison records no verdict from it (`ledger.CapacityOverCeiling`). It answers as
    every `OverCeilingError` does."""


def refuse_past_fold_ceiling(rows: int, *, cap: int) -> None:
    """Raises:
    FoldPastCeiling: `rows` is past `cap`.
    """
    if rows > cap:
        raise FoldPastCeiling(
            f"the frame holds more than {cap} rows, past the ceiling of a groupby "
            "that sums it. Narrow the identity (another slot binding, a shorter window) "
            "to bring the frame under the ceiling.",
            ceiling_kind="rows",
            count=rows,
            cap=cap,
        )


def within_fold_ceiling(chunks: Iterable[Table], *, cap: int) -> Iterator[Table]:
    """Stands behind the up-front check, for a frame read with no row count."""
    rows = 0
    for chunk in chunks:
        rows += cast(FrameSlice, chunk).table.num_rows
        refuse_past_fold_ceiling(rows, cap=cap)
        yield chunk


def before_deadline(chunks: Iterable[Table], *, deadline: float) -> Iterator[Table]:
    for chunk in chunks:
        if monotonic() >= deadline:
            raise FoldDeadlinePassed("the move facts' deadline passed while their fold read")
        yield chunk


def known_frame_rows(
    frame_chunks: Callable[[], Iterator[Table]], *, stated: int | None, cut: CutFrame | None
) -> int | None:
    """`None` where the count is not known before reading."""
    if cut is not None:
        return cut.rows
    if isinstance(frame_chunks, ParquetFrameChunks):
        return frame_chunks.num_rows
    return stated


@dataclass(frozen=True)
class _GroupbyOutcome:
    table: Table
    decode_plan: DecodePlan | None
    warnings: tuple[MaterialisationWarning, ...]
    collapse: GroupbyCollapseRendering | None
    checked: CodesCollapse | None = None
    """Set by a check-only collapse, which builds no output."""


def reshape_groupby_collapse(
    table: Table,
    current: Table,
    *,
    decode_plan: DecodePlan | None,
    axes_to_collapse: Sequence[str],
    grammar_frame: bool,
    kept: Sequence[str],
    decoded_code_systems: Sequence[str],
    code_index: CodeIndex,
    provenance_refs: Sequence[str],
    entity_columns: Sequence[str],
    subject_id: str | None,
    frame_chunks: Iterable[Table] | None,
    warnings: list[MaterialisationWarning],
    deadline: float | None = None,
    levels: Mapping[str, int] | None = None,
    components: bool = False,
    selection: Mapping[str, frozenset[str]] | None = None,
    check_only: bool = False,
    frame_layout: bool = False,
    member_coverage: MemberCoverage | None = None,
    applied_window: Mapping[str, object] | None = None,
) -> Collapsed:
    """Collapse `stat_var`, then each axis. The checks before the folds read every row, so a
    selection refuses as the same render without one does. The fold preconditions read only
    selected rows.

    A member with no rows counts as zero where the dataset declares so, and for reporting
    organisations only in the years `member_coverage` records. A `latest` frame spanning several
    years refuses first.

    Raises:
        RollupNotSummableError: The rows cannot be summed.
    """
    refuse_provenance_disagreement(provenance_refs=provenance_refs)
    refuse_mixed_latest_sum(applied_window)
    # `refuse_provenance_disagreement` leaves at most one dataset.
    dataset = next(iter(set(provenance_refs)), None)
    composite = declared_frame_composite(code_index, provenance_refs)
    decode_lookup = decode_plan.lookup if decode_plan is not None else {}
    missing_declared_as_zero = absent_member_reads_zero(code_index, dataset)

    def refuse_gaps_and_frameless_sum() -> None:
        refuse_decode_gaps(
            lookup=decode_lookup,
            refs=decode_lookup.keys(),
            code_systems=decoded_code_systems,
        )
        if frame_layout:
            refuse_frameless_sum(
                decoded_code_systems=decoded_code_systems,
                declarations=code_index.declarations,
                lookup=decode_lookup,
                components=components,
            )

    splice = (
        SpliceCheck(
            composite,
            index=code_index,
            cell_columns=(
                *(column for column in entity_columns if column in table.columns),
                TIME_PERIOD_COLUMN,
            ),
            members=decode_lookup.keys(),
            lookup=decode_lookup,
            kept_code_systems=tuple(
                code_system
                for code_system in decoded_code_systems
                if code_system not in axes_to_collapse
            ),
            missing_reads_zero=missing_declared_as_zero,
            selection=selection,
        )
        if components and composite is not None and components_splice(composite)
        else None
    )
    reporters = (
        ReporterCheck(
            cell_columns=(
                *(column for column in entity_columns if column in table.columns),
                TIME_PERIOD_COLUMN,
            ),
            members=decode_lookup.keys(),
            lookup=decode_lookup,
            kept_code_systems=tuple(
                code_system
                for code_system in decoded_code_systems
                if code_system not in axes_to_collapse
            ),
            selection=selection,
            reads_zero=partial(
                absent_reads_zero_in,
                code_index,
                dataset,
                held_years=None
                if member_coverage is None
                else lambda provenance: member_coverage.index().provenance_years(provenance),
            )
            if missing_declared_as_zero
            else None,
            coverage=member_coverage,
            member_provenances=code_index.provenances_of(dataset) if dataset is not None else (),
            overlapping=overlapping_reporters(code_index),
        )
        if reports_overlapping_accounts(code_index, dataset)
        and REPORTING_ORGANISATION_COLUMN in table.columns
        else None
    )
    summable_columns = frozenset(
        f"{STAT_VAR_COLUMN}_{code_system}" for code_system in summable_axes(code_index.declarations)
    ) | {STAT_VAR_COLUMN}
    collapse_columns = (
        STAT_VAR_COLUMN,
        *(f"{STAT_VAR_COLUMN}_{code_system}" for code_system in axes_to_collapse),
    )
    collapsed: GroupedTable
    if check_only and frame_chunks is None:
        raise MaterialisationUsageError("a check-only collapse folds frame slices")
    if frame_chunks is not None:
        # `current` is one representative chunk, so the fold reads every slice.
        refuse_gaps_and_frameless_sum()
        population_columns, population_members = groupby_population(
            decoded_code_systems=decoded_code_systems,
            resolved_stat_var_refs=decode_lookup.keys(),
            lookup=decode_lookup,
        )
        # Coding refuses nothing, so a frame past the fold ceiling refuses before any check.
        slices = cast("Iterable[FrameSlice]", frame_chunks)
        if reporters is not None:
            slices = noting_reporters(slices, reporters)
        folded = collapse_codes(
            slices,
            axes=collapse_columns,
            summable_axes=summable_columns,
            missing_declared_as_zero=missing_declared_as_zero,
            expected_population=ExpectedPopulation(
                columns=population_columns, members=population_members
            ),
            decode_plan=decode_plan,
            selection=selection,
            splice=splice,
            after_first_stage=None if reporters is None else reporters.refuse_unknown_absence,
            refuse_stat_vars=partial(
                refuse_groupby_stat_vars,
                sums=True,
                by=(),
                decoded_code_systems=decoded_code_systems,
                index=code_index,
                composite=composite,
            ),
            # A check-only fold is the move facts', which end by their deadline.
            deadline=deadline if check_only else None,
            clock=monotonic,
        )
        if check_only:
            return Collapsed(table=current, decode_plan=None, collapse=None, checked=folded)
        warnings.extend(folded.warnings)
        decode_plan = None  # Applied by the fold.
        collapsed = folded.table()
        if not grammar_frame:
            current = cast(Table, rows_table(collapsed))
        contributors = set(folded.stat_vars)
    else:
        if decode_plan is not None:
            current, decode_warnings = apply_reshapes(current, plan=ReshapePlan(decode=decode_plan))
            current = cast(Table, current)
            warnings.extend(decode_warnings)
            decode_plan = None  # Already applied. The closing apply_reshapes skips it.
        refuse_gaps_and_frameless_sum()
        population_columns, population_members = groupby_population(
            decoded_code_systems=decoded_code_systems,
            resolved_stat_var_refs=decode_lookup.keys(),
            lookup=decode_lookup,
        )
        refuse_stat_var_collision(
            current,
            index=code_index,
            decoded_code_systems=decoded_code_systems,
            composite=composite,
        )
        if splice is not None:
            note_splice_rows(splice, current)
            splice.refuse_structure()
        if reporters is not None:
            note_reporter_rows(reporters, current)
        # Only members with rows count.
        contributors = contributing_dcids(current)
        if selection is not None:
            current = selected_table_rows(current, selection)
        # A spliced cell has one component's members, so folds read the others as no row and
        # `splice` checks the supplying component.
        missing_reads_zero = missing_declared_as_zero or splice is not None
        remaining_columns = population_columns
        collapsed = cast(ReshapeTable, current)
        for axis_index, axis in enumerate(collapse_columns):
            positions = tuple(population_columns.index(c) for c in remaining_columns)
            axis_population = ExpectedPopulation(
                columns=remaining_columns,
                members=frozenset(
                    tuple(member[p] for p in positions) for member in population_members
                ),
            )
            collapsed, _ = apply_reshapes(
                collapsed,
                plan=ReshapePlan(
                    groupby=GroupbyPlan(
                        axis=axis,
                        summable_axes=summable_columns,
                        missing_declared_as_zero=missing_reads_zero,
                        expected_population=axis_population,
                    )
                ),
            )
            if axis_index == 0 and splice is not None:
                # After the fold's preconditions, as the streamed fold checks it.
                splice.refuse_missing()
            if axis_index == 0 and reporters is not None:
                reporters.refuse_unknown_absence()
            remaining_columns = tuple(c for c in remaining_columns if c != axis)
        if not grammar_frame:
            current = cast(Table, collapsed)
    if selection is not None:
        contributors = {
            ref
            for ref in contributors
            if all(
                decode_lookup.get(ref, {}).get(axis) in codes for axis, codes in selection.items()
            )
        }
    summed_reporters = 0 if reporters is None else reporters.summed_reporters()
    framed_reporters = 0 if reporters is None else reporters.framed_reporters()
    warnings.extend(reporter_warnings(summed=summed_reporters, framed=framed_reporters))

    adds = adds_stat_vars(
        contributors,
        index=code_index,
        kept=kept,
        levels=levels or {},
        components=components,
        composite=composite,
    )
    if not grammar_frame:
        return Collapsed(table=current, decode_plan=decode_plan, collapse=None)

    # A sole contributor with no kept axis is the raw frame, so it keeps that member's dcid. An
    # empty `kept` also means no level applied.
    if len(contributors) == 1 and not kept:
        stat_var_ref = next(iter(contributors))
    else:
        if subject_id is None:
            raise ValueError(
                "a groupby collapse to a frame that is not a sole-contributor no-op "
                "requires subject_id (the family ref is f'dcid:{subject_id}'); the "
                "sole-contributor full collapse is the only one that does not need it"
            )
        stat_var_ref = f"{STAT_VAR_REF_PREFIX}{subject_id}"
    # A grammar frame has one value on each unsummed axis, so it leaves the column out.
    left_out = {STATUS_COLUMN} | {
        f"{STAT_VAR_COLUMN}_{code_system}"
        for code_system in unsummed_axes(
            decoded_code_systems=decoded_code_systems, declarations=code_index.declarations
        )
    }
    role_columns = (*entity_columns, *(f"{KEPT_AXIS_PREFIX}{axis}" for axis in kept))
    collapsed_frame = collapse_frame(
        collapsed, left_out=left_out, stat_var_ref=stat_var_ref, role_columns=role_columns
    )
    current = cast(Table, collapsed_frame)
    collapsed_frame_sha256 = stream_frame_sha256((collapsed_frame,))
    collapse_info = GroupbyCollapseRendering(
        frame=collapsed_frame,
        role_columns=role_columns,
        frame_sha256=collapsed_frame_sha256,
        content_version=mint_version_from_digest(collapsed_frame_sha256),
        stat_var_ref=stat_var_ref,
        contributing_member_count=len(contributors),
        adds=adds,
        summed_reporters=summed_reporters,
        framed_reporters=framed_reporters,
    )
    return Collapsed(table=current, decode_plan=decode_plan, collapse=collapse_info)


def collapse_frame(
    collapsed: GroupedTable,
    *,
    left_out: Collection[str],
    stat_var_ref: str,
    role_columns: Sequence[str],
) -> Frame:
    """Both builders normalise and sort alike, so their frames and hashes are equal."""
    if isinstance(collapsed, pa.Table):
        table = collapsed.select(
            [
                column
                for column in collapsed.column_names
                if column not in left_out and column != STAT_VAR_COLUMN
            ]
        ).append_column(
            STAT_VAR_COLUMN,
            pa.repeat(pa.scalar(stat_var_ref, type=pa.string()), collapsed.num_rows),
        )
        return build_frame_from_arrow(table, role_keys=role_columns)
    rows = rows_table(collapsed)
    rows_as_dicts = [
        {
            **{
                column: unit_cell_for_rebuild(value)
                for column, value in zip(rows.columns, row, strict=True)
                if column not in left_out
            },
            STAT_VAR_COLUMN: stat_var_ref,
        }
        for row in rows.rows
    ]
    return build_frame(role_keys=role_columns, rows=rows_as_dicts)


def _decoded_selection(
    groupby: GroupbyOptions, *, decoded_code_systems: Sequence[str]
) -> dict[str, frozenset[str]] | None:
    """Raises:
    QueryOptionsInvalid: A `codes` axis the frame does not decode, which would silently keep every
        row.
    """
    if groupby.codes is None:
        return None
    for code_system in groupby.codes:
        if code_system not in decoded_code_systems:
            raise QueryOptionsInvalid(
                pointer=f"/options/groupby/codes/{pointer_segment(code_system)}",
                detail=f"groupby.codes names {code_system!r}, which this frame's StatVars do "
                "not carry, so it selects no row; leave it out of groupby.codes",
            )
    return {axis: frozenset(listed) for axis, listed in groupby.codes.items()}


def reshape_groupby(
    table: Table,
    *,
    decode_plan: DecodePlan | None,
    options: MintOptions,
    code_index: CodeIndex | None,
    entity_columns: Sequence[str],
    provenance_refs: Sequence[str],
    subject_id: str | None,
    frame_chunks: Iterable[Table] | None,
    deadline: float | None = None,
    check_only: bool = False,
    member_coverage: MemberCoverage | None = None,
    applied_window: Mapping[str, object] | None = None,
) -> _GroupbyOutcome:
    """Apply `groupby` when options and a code index are set. A collapse gets a version from its
    content, so a sole contributor's full collapse shares the base's. With `check_only`, run the
    checks and return the fold.

    Raises:
        RollupNotSummableError: Several contributors and no summable axis.
        ValueError: A grammar frame lacks `subject_id`.
    """
    current: Table = table
    checked: CodesCollapse | None = None
    warnings: list[MaterialisationWarning] = []
    collapse_info: GroupbyCollapseRendering | None = None

    if options.groupby is None or code_index is None:
        return _GroupbyOutcome(table=current, decode_plan=decode_plan, warnings=(), collapse=None)

    refuse_unknown_by_axes(by=options.groupby.by, declarations=code_index.declarations)
    decoded_code_systems = (
        tuple(code_system for _entity_column, code_system in decode_plan.requests)
        if decode_plan is not None
        else ()
    )
    levels = levels_in_frame(
        levels=options.groupby.levels, decoded_code_systems=decoded_code_systems
    )
    if decode_plan is not None and levels:
        decode_plan = DecodePlan(
            requests=decode_plan.requests,
            lookup=roll_up_levels(decode_plan.lookup, index=code_index, levels=levels),
        )
    selection = _decoded_selection(options.groupby, decoded_code_systems=decoded_code_systems)
    frame_composite = declared_frame_composite(code_index, provenance_refs)
    sums = sums_stat_vars(
        by=options.groupby.by,
        levels=levels,
        decoded_code_systems=decoded_code_systems,
        declarations=code_index.declarations,
        composite=frame_composite,
    )
    if not sums:
        # `current` is the raw table here, so `contributing_dcids` counts its variables.
        refuse_groupby_stat_vars(
            contributing_dcids(current),
            sums=False,
            by=options.groupby.by,
            decoded_code_systems=decoded_code_systems,
            index=code_index,
            composite=frame_composite,
        )
    axes_to_collapse = collapse_axes(
        by=options.groupby.by,
        decoded_code_systems=decoded_code_systems,
        declarations=code_index.declarations,
    )
    components = sums_components(
        by=options.groupby.by, composite=frame_composite
    ) or splices_components(by=options.groupby.by, composite=frame_composite)
    if sums:
        kept = kept_axes(
            by=options.groupby.by,
            decoded_code_systems=decoded_code_systems,
            declarations=code_index.declarations,
        )
        current, decode_plan, collapse_info, checked = reshape_groupby_collapse(
            table,
            current,
            decode_plan=decode_plan,
            axes_to_collapse=axes_to_collapse,
            grammar_frame=yields_grammar_frame(
                decoded_code_systems=decoded_code_systems,
                declarations=code_index.declarations,
                lookup=decode_plan.lookup if decode_plan is not None else {},
                components=components,
            ),
            kept=kept,
            decoded_code_systems=decoded_code_systems,
            code_index=code_index,
            provenance_refs=provenance_refs,
            entity_columns=entity_columns,
            subject_id=subject_id,
            frame_chunks=frame_chunks,
            warnings=warnings,
            levels=levels,
            components=components,
            selection=selection,
            deadline=deadline,
            check_only=check_only,
            frame_layout=options.layout == FRAME_LAYOUT,
            member_coverage=member_coverage,
            applied_window=applied_window,
        )

    return _GroupbyOutcome(
        table=current,
        decode_plan=decode_plan,
        warnings=tuple(warnings),
        collapse=collapse_info,
        checked=checked,
    )


def reshape_select_pivot_enrich(
    current: Table,
    *,
    decode_plan: DecodePlan | None,
    options: MintOptions,
    entity_columns: Sequence[str],
    reads: RenderReads,
    pivot_max_output_cells: int,
    warnings: list[MaterialisationWarning],
    collapse: GroupbyCollapseRendering | None,
    code_index: CodeIndex | None,
) -> ReshapeResult:
    """Apply pending decode, `options.columns` and `options.pivot`. Real and decoded columns take
    precedence over enrichment tokens, and a list naming no column only adds enrichments.

    Raises:
        ColumnUnknownError: An unknown column.
        CapabilityUnavailable: A disabled enrichment field.
    """
    decoded_column_names = (
        tuple(f"{entity_column}_{field}" for entity_column, field in decode_plan.requests)
        if decode_plan is not None
        else ()
    )
    post_decode_columns = (*current.columns, *decoded_column_names)
    long_output = options.pivot is None and options.layout is None

    parsed: ParsedColumns | None = None
    named_roles: tuple[str, ...] = ()
    if options.columns is not None:
        tokens: Sequence[str] = options.columns
        if long_output:
            tokens, named_roles = _long_output_tokens(
                options.columns, table_columns=post_decode_columns, entity_columns=entity_columns
            )
        try:
            parsed = parse_column_tokens(
                tokens,
                table_columns=post_decode_columns,
                entity_columns=entity_columns,
                supported_fields=SUPPORTED_ENRICHMENTS,
            )
        except ColumnUnknownError as exc:
            exc.pointer = "/options/columns"
            exc.alternatives = [
                Alternative(ref=column, label=column) for column in post_decode_columns
            ] + list(exc.alternatives or [])
            raise
        disabled = sorted(
            {
                field
                for _entity_column, field in parsed.enrichments
                if field not in ENABLED_ENRICHMENTS
            }
        )
        if disabled:
            raise CapabilityUnavailable(
                detail=f"enrichment field(s) {disabled!r} are recognised but not enabled on "
                "this deployment",
                pointer="/options/columns",
            )

    pivot = (
        PivotPlan(
            index=options.pivot.index,
            columns=options.pivot.columns,
            column_cap=column_cap(options.format),
            cell_cap=pivot_max_output_cells,
        )
        if options.pivot is not None
        else None
    )

    select = (parsed.select or None) if parsed is not None else None
    if select is not None:
        select = (*select, *(role for role in named_roles if role not in select))
    if long_output:
        select = long_output_selection(
            select, axis_columns=_axis_columns(post_decode_columns, code_index=code_index)
        )
    elif select is not None and options.layout == FRAME_LAYOUT:
        attributes = classify_columns(current.columns).attribute_columns
        select = (*select, *sorted(attributes - set(select)))
    enrichment_plan: EnrichmentPlan | None = None
    if parsed is not None and parsed.enrichments:
        refs = enrichment_refs(current, enrichments=parsed.enrichments)
        enrichment_plan = EnrichmentPlan(
            requests=parsed.enrichments,
            lookup=reads.fields_of(refs, fields={field for _, field in parsed.enrichments}),
            parties=reads.parties,
        )
    warning_order = (
        *decoded_column_names,
        *(
            (f"{entity_column}_{field}" for entity_column, field in enrichment_plan.requests)
            if enrichment_plan is not None
            else ()
        ),
    )

    if decode_plan is None and select is None and pivot is None and enrichment_plan is None:
        return ReshapeResult(
            table=current,
            warnings=tuple(warnings),
            collapse=collapse,
            warning_order=warning_order,
        )
    if (
        decode_plan is not None
        and select is None
        and pivot is None
        and enrichment_plan is None
        and isinstance(current, FrameSlice)
        and (decoded := decode_in_arrow(current, plan=decode_plan)) is not None
    ):
        decoded_table, decode_warnings = decoded
        warnings.extend(decode_warnings)
        return ReshapeResult(
            table=cast(Table, decoded_table),
            warnings=tuple(warnings),
            collapse=collapse,
            warning_order=warning_order,
        )
    try:
        reshaped, more_warnings = apply_reshapes(
            current,
            plan=ReshapePlan(
                decode=decode_plan, select=select, enrichment=enrichment_plan, pivot=pivot
            ),
        )
    except ColumnUnknownError as exc:
        exc.pointer = "/options/pivot"
        raise
    warnings.extend(more_warnings)
    # `formats.Table` declares writable attributes, so the structural match needs a cast.
    return ReshapeResult(
        table=cast(Table, reshaped),
        warnings=tuple(warnings),
        collapse=collapse,
        warning_order=warning_order,
    )


def reshape_frame(
    table: Table,
    *,
    options: MintOptions,
    entity_columns: Sequence[str],
    reads: RenderReads,
    pivot_max_output_cells: int,
    code_index: CodeIndex | None = None,
    resolved_stat_var_refs: Sequence[str],
    provenance_refs: Sequence[str],
    subject_id: str | None = None,
    frame_chunks: Iterable[Table] | None = None,
    decoded: bool = False,
    member_coverage: MemberCoverage | None = None,
    applied_window: Mapping[str, object] | None = None,
) -> ReshapeResult:
    """`decoded` skips decoding for a frame a collapse already decoded.

    Raises:
        ColumnUnknownError, CapabilityUnavailable, RollupNotSummableError: As the steps raise.
        ValueError: A collapse lacks `subject_id`.
    """
    decode_plan = (
        build_decode_plan(table, index=code_index, extra_refs=resolved_stat_var_refs)
        if code_index is not None and not decoded
        else None
    )
    groupby_outcome = reshape_groupby(
        table,
        decode_plan=decode_plan,
        options=options,
        code_index=code_index,
        entity_columns=entity_columns,
        provenance_refs=provenance_refs,
        subject_id=subject_id,
        frame_chunks=frame_chunks,
        member_coverage=member_coverage,
        applied_window=applied_window,
    )
    return reshape_select_pivot_enrich(
        groupby_outcome.table,
        decode_plan=groupby_outcome.decode_plan,
        options=options,
        entity_columns=entity_columns,
        reads=reads,
        pivot_max_output_cells=pivot_max_output_cells,
        warnings=list(groupby_outcome.warnings),
        collapse=groupby_outcome.collapse,
        code_index=code_index,
    )


def decode_in_arrow(
    table: FrameSlice, *, plan: DecodePlan
) -> tuple[ArrowRows, tuple[MaterialisationWarning, ...]] | None:
    """`decode_columns` built in Arrow, with the same output. `None` where Arrow cannot match it.

    Raises:
        MaterialisationUsageError: From `check_decode_requests`.
    """
    check_decode_requests(table, requests=plan.requests)
    arrow = table.table
    names = [f"{entity_column}_{code_system}" for entity_column, code_system in plan.requests]
    if tuple(arrow.column_names) != table.columns or not set(names).isdisjoint(table.columns):
        return None
    warnings: list[MaterialisationWarning] = []
    for name, (entity_column, code_system) in zip(names, plan.requests, strict=True):
        refs = arrow.column(entity_column)
        if not pa.types.is_string(refs.type):
            return None
        # A null ref takes a separate dictionary entry, which `lookup_cell` reads as a miss.
        encoded = cast(
            pa.DictionaryArray, refs.combine_chunks().dictionary_encode(null_encoding="encode")
        )
        values = [
            lookup_cell(plan.lookup, ref, code_system) for ref in encoded.dictionary.to_pylist()
        ]
        missed = pa.array([value is None for value in values], pa.bool_()).take(encoded.indices)
        if missing := cast(int, pc.sum(missed.cast(pa.int64())).as_py() or 0):
            warnings.append(enrichment_unavailable_warning(column=name, count=missing))
        cells = pa.array(["" if value is None else value for value in values], pa.string())
        arrow = arrow.append_column(name, cells.take(encoded.indices))
    return ArrowRows(columns=(*table.columns, *names), table=arrow), tuple(warnings)


def known_labels(
    citations: Mapping[str, CitationSource],
    family: tuple[str, str] | None,
    *,
    code_index: CodeIndex | None,
) -> dict[str, str]:
    """A composite's bundle name comes from neither a citation nor the graph."""
    known = {ref: cited.label for ref, cited in citations.items()}
    if code_index is not None:
        known |= composite_bundle_labels(code_index)
    if family is not None:
        known[family[0]] = family[1]
    return known


def _long_output_tokens(
    columns: Sequence[str], *, table_columns: Sequence[str], entity_columns: Sequence[str]
) -> tuple[list[str], tuple[str, ...]]:
    """Drops the tokens long output writes by default. A named role keeps its entity column."""
    defaults = long_layout_written_tokens(entity_columns, table_columns=table_columns)
    dropped = {STATUS_COLUMN, *(field for field in PARTY_FIELDS if field not in table_columns)}
    tokens = [token for token in columns if token not in dropped and token not in defaults]
    named_roles = tuple(dict.fromkeys(defaults[t] for t in columns if t in defaults))
    return tokens, named_roles


def _axis_columns(columns: Sequence[str], *, code_index: CodeIndex | None) -> tuple[str, ...]:
    if code_index is None:
        return ()
    return tuple(
        column
        for code_system in sorted(code_index.declarations)
        if (column := axis_source_column(code_system)) in columns
    )


@dataclass
class RenderReads:
    """Names and enrichment fields of a render, under one deadline. After one failed read the rest
    refuse, so a graph outage costs one wait.
    """

    enrichment: EnrichmentLookup | None
    parties: Mapping[str, PartyRow]
    known: Mapping[str, str]
    deadline: float | None
    failed: bool = False
    read: bool = False

    @classmethod
    def for_render(
        cls,
        *,
        enrichment: EnrichmentLookup | None,
        parties: Mapping[str, PartyRow],
        citations: Mapping[str, CitationSource],
        family: tuple[str, str] | None,
        deadline: float | None,
        code_index: CodeIndex | None,
    ) -> RenderReads:
        known = known_labels(citations, family, code_index=code_index)
        return cls(
            enrichment=enrichment,
            parties=parties,
            known=known,
            deadline=deadline,
        )

    def lookup(self, nodes: Sequence[str]) -> Mapping[str, Mapping[str, str]]:
        """Raises:
        GraphReadError: This read or an earlier one failed.
        RuntimeError: No `enrichment` was given.
        """
        if self.enrichment is None:
            raise RuntimeError("this render reads no graph name, so it was given no lookup")
        if self.failed:
            raise GraphReadError("an earlier name read of this render failed")
        self.read = True
        try:
            return self.enrichment.lookup(nodes, deadline=self.deadline)
        except GraphReadError:
            self.failed = True
            raise

    def fields_of(
        self, nodes: Sequence[str], *, fields: Collection[str]
    ) -> dict[str, dict[str, str]]:
        """Party fields are left out, since they depend on the column's axis and come from the code
        index.
        """
        read: dict[str, dict[str, str]] = {node: {} for node in nodes}
        graph_fields = set(fields).difference(PARTY_FIELDS)
        if not graph_fields or not nodes or self.failed:
            return read
        try:
            looked_up = self.lookup(nodes)
        except GraphReadError:
            logger.warning(
                "download graph read failed; %d values keep empty enrichment cells",
                len(nodes),
                exc_info=True,
            )
            return read
        for node in nodes:
            for field_name, value in looked_up.get(node, {}).items():
                if field_name in graph_fields and value:
                    read[node][field_name] = value
        return read
