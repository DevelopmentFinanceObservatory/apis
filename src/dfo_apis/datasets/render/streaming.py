from __future__ import annotations

import itertools
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import cast

import pyarrow as pa
import pyarrow.compute as pc
from dfo_frame_grammar import TIME_PERIOD_COLUMN, Frame

from dfo_apis.datasets.frames.decode import build_decode_plan
from dfo_apis.datasets.frames.default_enrichment import with_default_enrichment
from dfo_apis.datasets.frames.groupby import (
    lacks_summable_axis,
    refuse_no_summable_axis,
    refuse_unknown_by_axes,
    sums_stat_vars,
)
from dfo_apis.datasets.frames.move_facts import RootViewUnread
from dfo_apis.datasets.frames.reporter_checks import (
    MemberCoverage,
)
from dfo_apis.datasets.render.bundle import _axis_labels, _native_price_basis, _TotalRows
from dfo_apis.datasets.render.collapse import (
    _STAT_VAR_COLUMN,
    _STAT_VAR_REF_PREFIX,
    GroupbyCollapseRendering,
    _frame_composite,
    _FrameSlice,
    _monotonic,
)
from dfo_apis.datasets.render.renditions import _SUMMED_READ, FRAME_LAYOUT
from dfo_apis.datasets.render.reshape import (
    ReshapeResult,
    _before_deadline,
    _column_cap,
    _frame_rows,
    _RenderReads,
    _reshape,
    _reshape_groupby,
    _reshape_select_pivot_enrich,
    _reslice_chunks,
    _within_fold_ceiling,
    refuse_past_fold_ceiling,
)
from dfo_apis.datasets.render.unit_labels import unit_currency, unit_label
from dfo_apis.datasets.wire.capabilities import ENABLED_ENRICHMENTS
from dfo_apis.datasets.wire.codes.materialise import CapabilityUnavailable
from dfo_apis.datasets.wire.models.mint import GroupbyOptions, MintOptions
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.materialise.frames.frame_build import ParquetFrameChunks
from dfo_data_tools.materialise.output.formats import ArrowRows, Table
from dfo_data_tools.materialise.output.groupby_codes import CodesCollapse
from dfo_data_tools.materialise.output.pivot import (
    DecodePlan,
    ParsedColumns,
    PivotPlan,
    ReshapePlan,
    apply_reshapes,
    fold_pivot_chunks,
    known_pivot_cap_violation,
    parse_column_tokens,
)
from dfo_data_tools.materialise.output.profile import OutputProfile, PivotFeasibility
from dfo_data_tools.materialise.output.projection import (
    LongProjection,
    UnitNaming,
    period_grain,
    plan_long_projection,
    split_totals,
)
from dfo_data_tools.materialise.output.reshape import (
    SUPPORTED_ENRICHMENTS,
    ColumnUnknownError,
    EnrichmentUnavailableWarning,
    classify_columns,
    enrichment_unavailable_warning,
    lookup_cell,
    select_columns,
)
from dfo_data_tools.materialise.output.reshape import Table as ReshapeTable
from dfo_data_tools.materialise.reads.enrichment import PARTY_FIELDS, pivot_party_cell
from dfo_data_tools.materialise.vocabulary.codes import MaterialisationWarning
from dfo_data_tools.platform.vocabulary.columns import PROVENANCE_COLUMN
from dfo_data_tools.platform.wire.problem import Alternative


def _nonempty_chunks(chunks: Iterable[Table]) -> Iterator[Table]:
    """`chunks` less its empty tables, or its last table when every one is empty, so a
    writer's first chunk, which types its columns, has rows whenever any chunk does. Total
    rows leave a long output's chunks, which can empty one."""
    last: Table | None = None
    yielded = False
    for chunk in chunks:
        # An Arrow-backed chunk counts its rows without building them.
        if chunk.table.num_rows if isinstance(chunk, (ArrowRows, Frame)) else chunk.rows:
            yielded = True
            yield chunk
        else:
            last = chunk
    if not yielded and last is not None:
        yield last


def _frame_period_grain(frame_chunks: Callable[[], Iterator[Frame]]) -> str | None:
    """The period grain of the whole frame stored in `frame_chunks`
    (`dfo_data_tools.materialise.output.projection.period_grain`), each distinct `time_period` read once
    (`pc.unique`). A frame had as Parquet reads that column alone of each row group
    (`ParquetFrameChunks.column_chunks`), any other its tables."""

    def periods() -> Iterator[object]:
        if isinstance(frame_chunks, ParquetFrameChunks):
            for column in frame_chunks.column_chunks(TIME_PERIOD_COLUMN):
                yield from pc.unique(column).to_pylist()
            return
        for chunk in frame_chunks():
            yield from pc.unique(chunk.table[TIME_PERIOD_COLUMN]).to_pylist()

    return period_grain(periods())


@dataclass
class _LongLayout:
    """Puts long output in its published layout (`dfo_data_tools.materialise.output.projection`) at the writer
    boundary. The layout is planned from the first table it sees, and every later chunk of the
    same render has the same columns.

    A party's kind cell is the one the code index declares
    (`dfo_data_tools.materialise.output.projection.long_kind_cell`) for the dataset and year of its row, read with no
    graph call, so the split of totals is the same in every chunk and every render of a
    version, whether or not a graph read succeeds. A whole total (`PartyRow.whole`) reads
    `whole total` in the dataset and years covered by its marker and `total` outside them. A party
    the index does not list has an empty kind cell and stays in the main table. Each chunk's
    names come from one `reads.fields_of` read before it is projected, the read the reshape
    enrichment also uses, and a value is asked for once per layout. A graph read that fails or runs out of time
    leaves the names it would have given empty and stops further reads for the whole render
    (`_RenderReads`), so the render completes with those cells empty. `warnings` then counts
    the empty name and kind cells per column as `enrichment_unavailable`.

    `grain` is the whole frame's period grain (`dfo_data_tools.materialise.output.projection.period_grain`), read by
    `render_and_store` before the first chunk. With `year` every `time_period` cell is an
    integer, and otherwise every cell stays text. With `totals` set, `apply` returns the rows of
    parties and residuals and passes the total rows to `totals`.

    A frame-layout request (`FRAME_LAYOUT`) gets a layout with `frame` set, whose `apply`
    returns each table unchanged and reads no names, so its file has the frame's grammar
    columns."""

    entity_columns: Sequence[str]
    axis_labels: Mapping[str, Mapping[str, str]]
    unit_naming: UnitNaming
    reads: _RenderReads
    grain: str | None = None
    frame: bool = False
    totals: _TotalRows | None = None
    projection: LongProjection | None = None
    names: dict[str, str] = field(default_factory=dict)
    asked: set[str] = field(default_factory=set)
    unavailable: Counter[str] = field(default_factory=Counter)

    @classmethod
    def for_render(
        cls,
        *,
        options: MintOptions,
        entity_columns: Sequence[str],
        code_index: CodeIndex | None,
        resolved_stat_var_refs: Sequence[str],
        shape_qualifier: str | None,
        reads: _RenderReads,
        grain: str | None,
        totals: _TotalRows | None,
    ) -> _LongLayout:
        if options.layout == FRAME_LAYOUT:
            return cls(
                entity_columns=entity_columns,
                axis_labels={},
                unit_naming=UnitNaming(
                    currency_of=unit_currency,
                    native_price_basis=lambda _stat_var: None,
                    label=unit_label,
                ),
                reads=reads,
                frame=True,
            )
        return cls(
            entity_columns=entity_columns,
            axis_labels=_axis_labels(code_index),
            unit_naming=UnitNaming(
                currency_of=unit_currency,
                native_price_basis=_native_price_basis(
                    code_index,
                    resolved_stat_var_refs=resolved_stat_var_refs,
                    shape_qualifier=shape_qualifier,
                ),
                label=unit_label,
            ),
            reads=reads,
            grain=grain,
            totals=totals,
        )

    def apply(self, table: Table) -> Table:
        if self.frame:
            return table
        if isinstance(table, Frame):
            # `Frame.rows` rebuilds every row on each read, and the projection reads them twice.
            table = _frame_rows(table.columns, table.table)
        if self.projection is None:
            self.projection = plan_long_projection(
                table.columns,
                entity_columns=self.entity_columns,
                axis_labels=self.axis_labels,
                unit_naming=self.unit_naming,
                grain=self.grain,
            )
        self._read_names(self.projection.refs_to_name(table))
        projected = self.projection.apply(table, names=self.names, parties=self.reads.parties)
        self.unavailable.update(projected.unavailable)
        if self.totals is None:
            return cast(Table, projected.table)
        parties, totals = split_totals(projected.table, roles=self.totals.roles)
        self.totals.add(cast(Table, totals))
        return cast(Table, parties)

    def _read_names(self, refs: Sequence[str]) -> None:
        new = [ref for ref in refs if ref not in self.asked]
        self.asked.update(new)
        to_read: list[str] = []
        for ref in new:
            if ref in self.reads.known:
                self.names[ref] = self.reads.known[ref]
            else:
                to_read.append(ref)
        if not to_read:
            return
        # `StatVar` cells include the frame's `dcid:` spelling. The graph identifies the bare dcid.
        bare = {ref: ref.removeprefix(_STAT_VAR_REF_PREFIX) for ref in to_read}
        fields = self.reads.fields_of(tuple(dict.fromkeys(bare.values())), fields=("label",))
        for ref, node in bare.items():
            if name := fields[node].get("label"):
                self.names[ref] = name

    def names_complete(self) -> bool:
        """Whether every name read of the render so far answered."""
        return not self.reads.failed

    def warnings(
        self, warnings: Sequence[MaterialisationWarning]
    ) -> tuple[MaterialisationWarning, ...]:
        """`warnings` with each `enrichment_unavailable` column named as the output names it,
        then one `enrichment_unavailable` per name or kind column with empty cells, in column
        order."""
        renamed = self.projection.renamed if self.projection is not None else {}
        out: list[MaterialisationWarning] = []
        for warning in warnings:
            if warning["code"] == "enrichment_unavailable":
                entry = cast(EnrichmentUnavailableWarning, warning)
                if entry["column"] in renamed:
                    warning = EnrichmentUnavailableWarning(
                        code="enrichment_unavailable",
                        severity=entry["severity"],
                        message=entry["message"],
                        column=renamed[entry["column"]],
                        count=entry["count"],
                    )
            out.append(warning)
        columns = self.projection.columns if self.projection is not None else ()
        out.extend(
            enrichment_unavailable_warning(column=column, count=self.unavailable[column])
            for column in columns
            if self.unavailable[column]
        )
        return tuple(out)


def _reshape_needs_whole_table(options: MintOptions) -> bool:
    """Returns true for groupby and pivot, which read across rows. Decode, selection, and
    enrichment are row-wise and can stream."""
    return options.groupby is not None or options.pivot is not None


def _merge_enrichment_warnings(
    warnings: Sequence[MaterialisationWarning],
    *,
    order: Sequence[str],
) -> tuple[MaterialisationWarning, ...]:
    """Combines `enrichment_unavailable` warnings by column, sums their counts, and orders them by
    the decode and enrichment request order. This gives chunked rendering the same counts and order
    as a whole-table reshape. Columns outside `order` follow first-seen order. Other warning
    types pass through after merged entries."""
    merged: dict[str, EnrichmentUnavailableWarning] = {}
    first_seen: list[str] = []
    passthrough: list[MaterialisationWarning] = []
    for warning in warnings:
        if warning["code"] != "enrichment_unavailable":
            passthrough.append(warning)
            continue
        entry = cast(EnrichmentUnavailableWarning, warning)
        column = entry["column"]
        if column not in merged:
            merged[column] = entry
            first_seen.append(column)
        else:
            existing = merged[column]
            merged[column] = EnrichmentUnavailableWarning(
                code="enrichment_unavailable",
                severity=existing["severity"],
                message=existing["message"],
                column=column,
                count=existing["count"] + entry["count"],
            )
    sorted_columns = [column for column in order if column in merged]
    sorted_columns.extend(column for column in first_seen if column not in order)
    return (*(merged[column] for column in sorted_columns), *passthrough)


def _stored_pivot_facts(
    output_profile: OutputProfile | None, plan: PivotPlan
) -> PivotFeasibility | None:
    """The stored profile's facts for the plan's `(index, columns)` pair, when it has them."""
    if output_profile is None:
        return None
    return next(
        (
            facts
            for facts in output_profile.pivots
            if (facts.index, facts.columns) == (plan.index, plan.columns)
        ),
        None,
    )


def refuse_pivot_over_stored_caps(
    options: MintOptions, *, output_profile: OutputProfile | None, pivot_max_output_cells: int
) -> None:
    """Raise the column-cap or cell-cap refusal that a bare pivot of the frame `output_profile`
    describes raises before its scan (`fold_pivot_chunks` with the stored facts).

    The caller applies this only where no refusal outranks the caps before the fold: a pivot
    with no `groupby` (whose collapse decision needs the frame) and no `columns` (whose parse
    refuses first).
    """
    assert options.pivot is not None, "refuse_pivot_over_stored_caps requires options.pivot"
    plan = PivotPlan(
        index=options.pivot.index,
        columns=options.pivot.columns,
        column_cap=_column_cap(options.format),
        cell_cap=pivot_max_output_cells,
    )
    violation = known_pivot_cap_violation(
        _stored_pivot_facts(output_profile, plan),
        column_cap=plan.column_cap,
        cell_cap=plan.cell_cap,
    )
    if violation is not None:
        raise violation


def _stream_bare_pivot(
    frame_chunks: Iterable[Table],
    *,
    options: MintOptions,
    entity_columns: Sequence[str],
    reads: _RenderReads,
    pivot_max_output_cells: int,
    code_index: CodeIndex | None,
    resolved_stat_var_refs: Sequence[str],
    provenance_refs: Sequence[str],
    subject_id: str,
    output_profile: OutputProfile | None = None,
    decoded: bool = False,
) -> ReshapeResult:
    """Folds pivot output from chunked rows in one pass. Decode and selection run per chunk, and
    the output stays within `column_cap` and `cell_cap`. A frame a collapse already decoded
    (`decoded`) is not decoded again.

    A groupby that collapses nothing still validates `by`. When `stat_var` is omitted, multiple
    contributors require a decoded summable axis. This refusal runs before pivot, as in whole-table
    processing. `distinct_dcids` gathers the required refs during the fold.

    The fold counts rows per enrichment ref, and one `_RenderReads.fields_of` read after it
    gives the whole-table missing-value warnings. A party field counts as a pivot reads it,
    over the datasets the fold finds the party in (`pivot_party_cell`). Pivot output includes
    the index and pivoted values.

    `output_profile` describes the frame these chunks include. Its facts for the requested pair let
    the fold refuse a cap before scanning and name the `varying` columns of a non-unique pair. A
    request whose `no_summable_axis` refusal can apply ignores them, since that refusal reads every
    chunk.
    """
    frame_chunks_iter = iter(frame_chunks)
    first_chunk = next(frame_chunks_iter, None)
    assert first_chunk is not None, (
        "_stream_bare_pivot requires frame_chunks to yield at least one chunk"
    )
    rest_of_frame_chunks = itertools.chain((first_chunk,), frame_chunks_iter)

    if options.groupby is not None and code_index is not None:
        refuse_unknown_by_axes(by=options.groupby.by, declarations=code_index.declarations)

    decode_plan = (
        build_decode_plan(first_chunk, index=code_index, extra_refs=resolved_stat_var_refs)
        if code_index is not None and not decoded
        else None
    )
    decoded_column_names = (
        tuple(
            f"{entity_column}_{code_system}" for entity_column, code_system in decode_plan.requests
        )
        if decode_plan is not None
        else ()
    )
    post_decode_columns = (*first_chunk.columns, *decoded_column_names)

    parsed: ParsedColumns | None = None
    if options.columns is not None:
        try:
            parsed = parse_column_tokens(
                options.columns,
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
                "this deployment; GET /api/datasets/capabilities names the enrichment fields "
                "that are live",
                pointer="/options/columns",
            )

    # Classify pre-decode columns, matching the whole-table path.
    classification = classify_columns(first_chunk.columns)
    select = (parsed.select or None) if parsed is not None else None
    assert options.pivot is not None, "_stream_bare_pivot requires options.pivot to be set"
    pivot_plan = PivotPlan(
        index=options.pivot.index,
        columns=options.pivot.columns,
        column_cap=_column_cap(options.format),
        cell_cap=pivot_max_output_cells,
    )

    warnings: list[MaterialisationWarning] = []
    distinct_dcids: set[str] = set()
    stat_var_pos: list[int] = []

    enrichment_entity_columns = (
        sorted({entity_column for entity_column, _field in parsed.enrichments})
        if parsed is not None
        else ()
    )
    # Count rows per distinct ref and requested entity column for missing-value warnings.
    enrichment_ref_counts: dict[str, dict[str, int]] = {ec: {} for ec in enrichment_entity_columns}
    # Non-string entity cells count as lookup misses for every field. Count them once per entity
    # column, separate from the ref counts.
    enrichment_non_string_counts: dict[str, int] = dict.fromkeys(enrichment_entity_columns, 0)
    # The datasets each party is served from, which its one pivot cell reads its kind over,
    # gathered only for the columns a party field is asked of.
    party_columns = frozenset(
        entity_column
        for entity_column, field in (parsed.enrichments if parsed is not None else ())
        if field in PARTY_FIELDS
    )
    party_datasets: dict[tuple[str, str], set[str]] = {}

    def _decoded_selected_chunks() -> Iterator[Table]:
        for chunk in rest_of_frame_chunks:
            if decode_plan is not None:
                decoded, decode_warnings = apply_reshapes(
                    chunk, plan=ReshapePlan(decode=decode_plan)
                )
                decoded = cast(Table, decoded)
                warnings.extend(decode_warnings)
            else:
                decoded = chunk
            if options.groupby is not None:
                if not stat_var_pos:
                    stat_var_pos.append(decoded.columns.index(_STAT_VAR_COLUMN))
                pos = stat_var_pos[0]
                for row in decoded.rows:
                    cell = row[pos]
                    if isinstance(cell, str):
                        distinct_dcids.add(cell)
            provenance_pos = (
                decoded.columns.index(PROVENANCE_COLUMN)
                if PROVENANCE_COLUMN in decoded.columns
                else None
            )
            for entity_column in enrichment_entity_columns:
                entity_pos = decoded.columns.index(entity_column)
                counts = enrichment_ref_counts[entity_column]
                gathered = provenance_pos if entity_column in party_columns else None
                for row in decoded.rows:
                    ref = row[entity_pos]
                    if isinstance(ref, str):
                        counts[ref] = counts.get(ref, 0) + 1
                        provenance = None if gathered is None else row[gathered]
                        if isinstance(provenance, str):
                            party_datasets.setdefault((entity_column, ref), set()).add(provenance)
                    else:
                        enrichment_non_string_counts[entity_column] += 1
            if select is not None:
                decoded = select_columns(decoded, keep=select, classification=classification)
            yield decoded

    # The refusal needs every contributing `StatVar`, so a fold that reads one chunk and stops on a
    # stored cap fact would decide it on a prefix. Such a request reads the whole stream.
    rollup_unsummable = (
        options.groupby is not None
        and code_index is not None
        and lacks_summable_axis(
            by=options.groupby.by,
            decoded_code_systems=_decoded_code_systems(decode_plan),
            declarations=code_index.declarations,
        )
    )

    try:
        outcome = fold_pivot_chunks(
            _decoded_selected_chunks(),
            index=pivot_plan.index,
            columns=pivot_plan.columns,
            column_cap=pivot_plan.column_cap,
            cell_cap=pivot_plan.cell_cap,
            classification=classification,
            value_column=pivot_plan.value_column,
            known=None if rollup_unsummable else _stored_pivot_facts(output_profile, pivot_plan),
        )
    except ColumnUnknownError as exc:
        exc.pointer = "/options/pivot"
        raise

    if rollup_unsummable:
        assert options.groupby is not None and code_index is not None
        refuse_no_summable_axis(
            by=options.groupby.by,
            decoded_code_systems=_decoded_code_systems(decode_plan),
            declarations=code_index.declarations,
            contributors=len(distinct_dcids),
        )

    if outcome.violation is not None:
        raise outcome.violation
    assert outcome.table is not None
    pivoted = outcome.table

    enrichment_warnings: tuple[MaterialisationWarning, ...] = ()
    if enrichment_entity_columns:
        assert parsed is not None
        all_refs = sorted({ref for counts in enrichment_ref_counts.values() for ref in counts})
        lookup = reads.fields_of(all_refs, fields={field for _, field in parsed.enrichments})
        missing_counts: dict[tuple[str, str], int] = {}
        for entity_column, field_name in parsed.enrichments:
            total_missing = enrichment_non_string_counts.get(entity_column, 0)
            for ref, row_count in enrichment_ref_counts.get(entity_column, {}).items():
                cell = (
                    pivot_party_cell(
                        field_name,
                        ref,
                        role=entity_column,
                        parties=reads.parties,
                        datasets=party_datasets.get((entity_column, ref), ()),
                    )
                    if field_name in PARTY_FIELDS
                    else lookup_cell(lookup, ref, field_name)
                )
                if cell is None:
                    total_missing += row_count
            if total_missing:
                missing_counts[(entity_column, field_name)] = total_missing
        enrichment_warnings = tuple(
            enrichment_unavailable_warning(
                column=f"{entity_column}_{field_name}",
                count=missing_counts[(entity_column, field_name)],
            )
            for entity_column, field_name in parsed.enrichments
            if (entity_column, field_name) in missing_counts
        )

    merged_decode_warnings = _merge_enrichment_warnings(warnings, order=decoded_column_names)
    return ReshapeResult(
        table=cast(Table, pivoted),
        warnings=(*merged_decode_warnings, *enrichment_warnings),
        collapse=None,
        warning_order=(),
    )


@dataclass(frozen=True)
class _StreamedRender:
    """Includes writer chunks and their result callback. Call `finish` after the writer drains. It
    reads accumulated table and warnings and may raise a deferred `no_summable_axis` refusal.
    Callers run it inside `open_put` so that refusal aborts the artefact. `names_complete`,
    read after the writer drains, is `False` when a long output's name read failed
    (`_LongLayout`), so the caller links the artefact as incomplete."""

    chunks_for_writer: Iterable[Table]
    collapse: GroupbyCollapseRendering | None
    finish: Callable[[], tuple[Table, tuple[MaterialisationWarning, ...]]]
    names_complete: Callable[[], bool] = lambda: True


def _reshape_stream_plain(
    frame_chunks: Iterable[Table],
    *,
    options: MintOptions,
    entity_columns: Sequence[str],
    pivot_max_output_cells: int,
    code_index: CodeIndex | None,
    resolved_stat_var_refs: Sequence[str],
    provenance_refs: Sequence[str],
    shape_qualifier: str | None,
    name_reads: _RenderReads,
    grain: str | None,
    totals: _TotalRows | None,
    decoded: bool = False,
) -> _StreamedRender:
    """Streams row-wise decode, selection, and enrichment by reshaping each chunk and putting it
    in the long layout before passing it to the writer. `_merge_enrichment_warnings` combines
    per-chunk counts. A frame a collapse already decoded (`decoded`) is not decoded again."""
    layout = _LongLayout.for_render(
        options=options,
        entity_columns=entity_columns,
        code_index=code_index,
        resolved_stat_var_refs=resolved_stat_var_refs,
        shape_qualifier=shape_qualifier,
        reads=name_reads,
        grain=grain,
        totals=totals,
    )
    collected_warnings: list[MaterialisationWarning] = []
    first_reshaped_chunk: list[Table] = []
    first_warning_order: list[tuple[str, ...]] = []

    def _projected_chunks() -> Iterator[Table]:
        for raw_chunk in frame_chunks:
            chunk_result = _reshape(
                raw_chunk,
                options=options,
                entity_columns=entity_columns,
                reads=name_reads,
                pivot_max_output_cells=pivot_max_output_cells,
                code_index=code_index,
                resolved_stat_var_refs=resolved_stat_var_refs,
                provenance_refs=provenance_refs,
                decoded=decoded,
            )
            collected_warnings.extend(chunk_result.warnings)
            if not first_warning_order:
                first_warning_order.append(chunk_result.warning_order)
            yield layout.apply(chunk_result.table)

    def _reshaped_chunks() -> Iterator[Table]:
        for chunk in _nonempty_chunks(_projected_chunks()):
            if not first_reshaped_chunk:
                first_reshaped_chunk.append(chunk)
            yield chunk

    def _finish() -> tuple[Table, tuple[MaterialisationWarning, ...]]:
        assert first_reshaped_chunk, (
            "render_and_store requires frame_chunks to yield at least one chunk"
        )
        return (
            first_reshaped_chunk[0],
            layout.warnings(
                _merge_enrichment_warnings(collected_warnings, order=first_warning_order[0])
            ),
        )

    return _StreamedRender(
        chunks_for_writer=_reshaped_chunks(),
        collapse=None,
        finish=_finish,
        names_complete=layout.names_complete,
    )


def _probe_groupby_collapse(
    first_chunk: Table,
    *,
    options: MintOptions,
    code_index: CodeIndex | None,
    resolved_stat_var_refs: Sequence[str],
    provenance_refs: Sequence[str],
) -> tuple[bool, DecodePlan | None]:
    """Whether `options.groupby` sums the `stat_var` of the frame whose first chunk is
    `first_chunk`, so a render folds it across chunks (`sums_stat_vars`), and the chunk's
    decode plan, `None` with no groupby or no `dfo_data_tools.indexes.code_index`."""
    if options.groupby is None or code_index is None:
        return False, None
    decode_plan = build_decode_plan(
        first_chunk, index=code_index, extra_refs=resolved_stat_var_refs
    )
    sums = sums_stat_vars(
        by=options.groupby.by,
        levels=options.groupby.levels,
        decoded_code_systems=_decoded_code_systems(decode_plan),
        declarations=code_index.declarations,
        composite=_frame_composite(code_index, provenance_refs),
    )
    return sums, decode_plan


def _decoded_code_systems(decode_plan: DecodePlan | None) -> tuple[str, ...]:
    """The code systems `decode_plan` decodes."""
    if decode_plan is None:
        return ()
    return tuple(code_system for _entity_column, code_system in decode_plan.requests)


def groupby_collapse_sha256(
    frame_chunks: Callable[[], Iterator[Frame]],
    *,
    options: MintOptions,
    code_index: CodeIndex,
    entity_columns: Sequence[str],
    resolved_stat_var_refs: Sequence[str],
    provenance_refs: Sequence[str],
    subject_id: str,
    member_coverage: MemberCoverage | None = None,
    applied_window: Mapping[str, object] | None = None,
) -> str | None:
    """The hash of the frame `options.groupby` collapses the frame `frame_chunks` passes over
    to, folded as `render_and_store` folds it, or `None` when the groupby sums no `stat_var` or
    its sum is no grammar frame. Reads no graph name and stores nothing. Raises
    `RollupNotSummableError` as a render's groupby does."""
    chunks = _reslice_chunks(frame_chunks())
    first_chunk = next(chunks, None)
    if first_chunk is None:
        return None
    sums, decode_plan = _probe_groupby_collapse(
        first_chunk,
        options=options,
        code_index=code_index,
        resolved_stat_var_refs=resolved_stat_var_refs,
        provenance_refs=provenance_refs,
    )
    if not sums:
        return None
    outcome = _reshape_groupby(
        first_chunk,
        decode_plan=decode_plan,
        options=options,
        code_index=code_index,
        entity_columns=entity_columns,
        provenance_refs=provenance_refs,
        subject_id=subject_id,
        frame_chunks=itertools.chain((first_chunk,), chunks),
        member_coverage=member_coverage,
        applied_window=applied_window,
    )
    return outcome.collapse.frame_sha256 if outcome.collapse is not None else None


_MOVE_FACTS_BUDGET_S = 8.0
"""The longest a render's move facts may take: the tap's reading of the row groups its writer
hands it (`MoveFactsTap.reading_s`), which stops at it, and the steps once its file is written
(`move_facts_deadline`), whose deadline it moves earlier by that reading. The type read stops
at it; the summed read checks it before each slice it codes and each stage it folds; and the
facts check
it again once the fold ends and before each of the engine's checks (`move_facts.MoveFactsTap`,
`calls.move_facts`). A check that finds it passed skips the facts. A step that starts before it
can end past it, so the facts end at most one step late: a stage of the fold, the longest
0.73 s at 2,000,000 CRS rows of 40 StatVars (its slices take 17 to 77 ms at most), or one of
the engine's checks over at most 100,000 cells, the longest a growth run of 86 ms.

8 s keeps the facts of a 2,000,000-row CRS-like frame in place: reading plus facts took 2.7 to
7.4 s over three runs at that size (median 4.3 s), the slowest 7.4 s leaving an 8% margin. A
shorter budget deferred such frames from about 1.2M rows, paying the time and then repeating the
work in the worker's refill. The facts take 15 to 19% of a CRS-like mint, and the budget moves
no memory."""


_MOVE_FACTS_MARGIN_S = 9.0
"""The time a render's move facts leave before the render's deadline, for their one late step
(`_MOVE_FACTS_BUDGET_S`) and the mint's own work after the render. The heaviest is a derived
version's: its series statistics, output profile, canonical frame and statistics artifact
(`current._store_head_hit_derived`) take at most 3.52 s over a derived frame of 2,000,000 rows (median
2.40 to 3.04 s), and the longest fold stage 0.73 s, the slowest of 20 runs each over CRS and
two-StatVar frames on a laptop. Together they make 4.25 s. Both scale with the host's speed,
so the margin is twice 4.25 s, rounded up to 9 s. With less left the facts, which no read
needs, are skipped, and the file states none."""


def with_root_enrichment(
    cells: pa.Table,
    *,
    roles: Sequence[str],
    entity_columns: Sequence[str],
    reads: _RenderReads,
    code_index: CodeIndex | None,
    deadline: float,
) -> pa.Table | None:
    """`cells`, rows of a frame-layout file of a frame of the roles `entity_columns`, with each
    column of the default enrichment of `roles`, the version's, they lack
    (`default_enrichment.with_default_enrichment`), the columns a root that leaves its columns
    to the default reads (`analysis_roots.record_options`). `cells` with every one come back
    as they are. Each missing cell is read as that root's render reads it, by
    `_reshape_select_pivot_enrich` through `reads`, from the row's roles, `time_period` and
    `provenance`.

    A graph field is read against `deadline`, the deadline for the facts (`move_facts_deadline`), and only
    when the render read a separate name (`_RenderReads.read`), so a render that reads no
    name, as a frame-layout file of no enrichment column, does not make any graph read for its facts;
    party fields come from the code index whatever the deadline and whatever `reads` failed.
    `None` when a graph field is missing and its read fails before `deadline`, or an earlier
    read of `reads` did.

    Raises:
        TimeoutError: A graph field is missing and `deadline` passes before or during its read.
        RootViewUnread: A graph field is missing and the render read no name.
    """
    tokens = with_default_enrichment(None, roles=roles)
    if tokens is None:
        return cells
    keys = tuple(
        name
        for name in (*entity_columns, TIME_PERIOD_COLUMN, PROVENANCE_COLUMN)
        if name in cells.column_names
    )
    missing = [
        (entity_column, field_name)
        for entity_column, field_name in parse_column_tokens(
            tokens,
            table_columns=keys,
            entity_columns=entity_columns,
            supported_fields=SUPPORTED_ENRICHMENTS,
        ).enrichments
        if f"{entity_column}_{field_name}" not in cells.column_names
    ]
    if not missing:
        return cells
    reads_graph = any(field_name not in PARTY_FIELDS for _, field_name in missing)
    if reads_graph and not reads.read:
        raise RootViewUnread
    if reads_graph:
        if deadline <= _monotonic():
            raise TimeoutError("the move facts' deadline passed before their type read")
        reads = replace(reads, deadline=deadline)
    narrow = ReshapeTable(
        columns=keys,
        rows=tuple(zip(*(cells.column(name).to_pylist() for name in keys), strict=True)),
    )
    enriched = _reshape_select_pivot_enrich(
        cast(Table, narrow),
        decode_plan=None,
        options=MintOptions(
            format="parquet",
            bundle=False,
            layout=FRAME_LAYOUT,
            columns=[f"{entity_column}_{field_name}" for entity_column, field_name in missing],
        ),
        entity_columns=entity_columns,
        reads=reads,
        pivot_max_output_cells=0,
        warnings=[],
        collapse=None,
        code_index=code_index,
    ).table
    # Party fields read no graph, so only a graph field reads a failure, this read's or an
    # earlier one of the render's.
    if reads_graph and reads.failed:
        if deadline <= _monotonic():
            raise TimeoutError("the move facts' deadline passed during their type read")
        return None
    for position, name in enumerate(enriched.columns):
        if name not in keys:
            cells = cells.append_column(
                name, pa.array([row[position] for row in enriched.rows], pa.string())
            )
    return cells


def check_summed_read(
    frame_chunks: Iterable[Frame],
    *,
    code_index: CodeIndex,
    entity_columns: Sequence[str],
    resolved_stat_var_refs: Sequence[str],
    provenance_refs: Sequence[str],
    subject_id: str,
    fold_max_rows: int,
    frame_rows: int | None,
    deadline: float | None,
    stat_vars: int | None = None,
    member_coverage: MemberCoverage | None = None,
    applied_window: Mapping[str, object] | None = None,
) -> CodesCollapse | None:
    """Runs the checks of the summed read an analysis root makes of the frame `frame_chunks`
    passes over (`_SUMMED_READ`), as `_reshape_stream` runs them for a render of that groupby,
    and returns the fold of a sum that passes them. It builds no output. `None`
    when the frame has no row, or the groupby sums no `stat_var` and the frame's statistical variables
    with rows number one at most: `stat_vars` of them when the caller counted them, as the tap
    does over the file's rows, else as a second pass of the frame counts them. It waits for
    nothing: its caller's reservation prices its fold (`pricing.render_with_facts` where
    `RenderAsk.sums_facts`, or the refill charge from `pricing.facts_refill`), and it ends by `deadline`: its fold stops
    within one slice or one stage of it. `member_coverage` dates an absent member of a dataset
    of reporting organisations as the render's sum dates it (`_reshape_groupby_collapse`).

    Raises:
        RollupNotSummableError: As the summed read refuses, before or during its fold.
        ValueError: A group the expected population does not describe, as the read raises.
        OverCeilingError: The frame has more than `fold_max_rows` rows.
        FoldDeadlinePassed: `deadline` passed while the fold ran.
    """
    chunks = _reslice_chunks(frame_chunks)
    first_chunk = next(chunks, None)
    # An empty frame is one empty slice.
    if first_chunk is None or not cast(_FrameSlice, first_chunk).table.num_rows:
        return None
    rest_of_frame_chunks: Iterable[Table] = itertools.chain((first_chunk,), chunks)
    if deadline is not None:
        rest_of_frame_chunks = _before_deadline(rest_of_frame_chunks, deadline=deadline)
    groupby = cast(GroupbyOptions, _SUMMED_READ.groupby)
    sums, decode_plan = _probe_groupby_collapse(
        first_chunk,
        options=_SUMMED_READ,
        code_index=code_index,
        resolved_stat_var_refs=resolved_stat_var_refs,
        provenance_refs=provenance_refs,
    )
    if not sums:
        # The passthrough path's checks (`_reshape_stream`).
        refuse_unknown_by_axes(by=groupby.by, declarations=code_index.declarations)
        if stat_vars is None:
            held: set[str] = set()
            for chunk in rest_of_frame_chunks:
                column = cast(_FrameSlice, chunk).table.column(_STAT_VAR_COLUMN)
                held.update(cast("list[str]", pc.unique(column).drop_null().to_pylist()))
            stat_vars = len(held)
        refuse_no_summable_axis(
            by=groupby.by,
            decoded_code_systems=_decoded_code_systems(decode_plan),
            declarations=code_index.declarations,
            contributors=stat_vars,
        )
        return None
    if frame_rows is not None:
        refuse_past_fold_ceiling(frame_rows, cap=fold_max_rows)
    return _reshape_groupby(
        first_chunk,
        decode_plan=decode_plan,
        options=_SUMMED_READ,
        code_index=code_index,
        entity_columns=entity_columns,
        provenance_refs=provenance_refs,
        subject_id=subject_id,
        frame_chunks=_within_fold_ceiling(rest_of_frame_chunks, cap=fold_max_rows),
        deadline=deadline,
        check_only=True,
        member_coverage=member_coverage,
        applied_window=applied_window,
    ).checked
