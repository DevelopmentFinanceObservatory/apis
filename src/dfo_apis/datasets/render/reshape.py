"""Renders materialised frames as CSV, XLSX, or Parquet, optionally packaged as a Frictionless
Data Package. The party-totals cut, decode, groupby, selection, enrichment, and pivot run before
the writer, in that order. Selection, enrichment and pivot preserve the version's
`content_version`. A cut that leaves rows out (`options.without_party_totals`,
`dfo_apis.datasets.frames.party_totals`) and a groupby collapse to a frame of its each mint a version of
their separate versions (`DerivedVersion`). A groupby over a cut frame sums the rows the cut kept.

Decode runs first and adds `stat_var_{code_system}` columns, so selection and pivot can name them.
`options.columns` resolves a token to a real or decoded column first, then to an enabled
`{entity_column}_{field}` enrichment (for example `recipient_iso3`). Table and decoded columns
select. A list that names none keeps every default column and only adds the enrichments. Unknown
tokens list the parseable qualified tokens as `alternatives`.

Decoded `stat_var_<code_system>` cells have code dcids (`dfo_apis.datasets.frames.decode`). Long (unpivoted)
output is written in the layout `dfo_data_tools.materialise.output.projection` defines: each decoded
`stat_var_<code_system>` column becomes a `<code_system>` code column and a `<code_system>_label`
column with the code's `dfo_data_tools.indexes.code_index` label, each entity, `measurementMethod` and `provenance` gets
a `_label` name column (and `stat_var` one when no axis decodes), `unit` splits into `unit`,
`unit_label`, `currency`, `price_basis` and `base_year`, enrichments sit beside their entity, the
order is fixed whatever order `columns` names, and `status` is left out. Names are cited source
labels, else graph names read per chunk within the render's deadline (`_LongLayout`). A missing name
or a failed or late read leaves the cell empty and adds `enrichment_unavailable`. A failed read also
links the artefact as incomplete (`incomplete_rendering`). `measurementMethod_label` has only a
name that differs from the method's dcid and does not raise any warning. A selection keeps every decoded
column unless it names some, and `status` and `<role>_label` tokens are accepted and ignored.
Requests, pivot output, frames and collapse frames keep the grammar names, and so does a bare
parquet file requested with `options.layout = "frame"` (`FRAME_LAYOUT`), which is written as
reshaped, with no projection and no name read.

Long output gives each party role one `<role>_kind` column in words
(`dfo_data_tools.materialise.output.projection.long_kind_cell`): `official` or `private` for a provider, `country or
organisation` for a recipient, `total`, `whole total` or `unallocated`. Pivot output and the
frame layout write the machine cells instead, each only when a token asks for it: `party_kind`
(`party`, `total` or `residual`), `party_class` (`official`, `private`, `residual` or empty) and
`party_whole` (`true` on a row whose total is whole for the row's dataset and year, `false`
otherwise).

A long CSV or XLSX keeps total rows out of its main table (`_TotalRows`). A row is a total when a
role that can have a total (`dfo_apis.datasets.frames.output_options.movable_totals_roles`, the rule the
options document's `long_layout_totals` reads) has a party the code index declares a `total`,
whole or not. A role bound to one entity does not make any total row, and residuals and private parties
stay with the parties. A bundle's CSV writes the totals as a second data file
(`data/<slug>-totals.csv`), an XLSX on a second sheet (`totals`), and a bare CSV leaves them
out. Parquet, pivot output and the frame layout keep every row.

`groupby` and `pivot` read across chunks. Other reshapes stream rows to the writer. A recognised but
disabled enrichment token raises `capability_unavailable`. Unknown tokens raise `column_unknown`.

Every mint also streams the version's canonical frame to the store
(`render_and_store_canonical_frame`), an unsigned internal rendering on the version record that
Presentation, the observations door and every later rendering of the version read
(`servable_frame_location`). Every writer reads its input in 8,192-row slices cut the same way
from any chunking (`_reslice_chunks`), so a rendering made from the stored frame has the bytes of
one made from the fresh frame. Observation-group statistics are stored separately from the requested
rendering.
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

# `complete_rendering`, `is_statistics_rendering` and `METADATA_KEY` live in `frame_name`, which
# `version_store` imports, and are re-exported here for the render's callers.
from dfo_apis.datasets.frames.frame_name import (
    METADATA_KEY as METADATA_KEY,
)
from dfo_apis.datasets.frames.frame_name import (
    complete_rendering as complete_rendering,
)
from dfo_apis.datasets.frames.frame_name import (
    is_statistics_rendering as is_statistics_rendering,
)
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
from dfo_apis.datasets.render.collapse import (
    _KEPT_AXIS_PREFIX,
    _STAT_VAR_COLUMN,
    _STAT_VAR_REF_PREFIX,
    _STATUS_COLUMN,
    GroupbyCollapseRendering,
    _Collapsed,
    _frame_composite,
    _FrameSlice,
    _groupby_population,
    _monotonic,
    _note_reporter_rows,
    _note_splice_rows,
    _noting_reporters,
    _selected_table_rows,
    reporter_warnings,
)
from dfo_apis.datasets.render.renditions import FRAME_LAYOUT, logger
from dfo_apis.datasets.wire.capabilities import ENABLED_ENRICHMENTS
from dfo_apis.datasets.wire.codes.materialise import CapabilityUnavailable
from dfo_apis.datasets.wire.models.manifest import (
    CitationSource,
    PartyTotalsLeftOutModel,
)
from dfo_apis.datasets.wire.models.mint import GroupbyOptions, MintOptions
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

_ZIP_FIXED_DATE_TIME = (1980, 1, 1, 0, 0, 0)

_FORMAT_WRITERS: Mapping[str, Callable[..., WrittenArtifact]] = {
    "csv": write_csv,
    "xlsx": write_excel,
    "parquet": write_parquet,
}

# The writer map uses `excel` for Excel. The wire option uses `xlsx`.
_FORMAT_COLUMN_CAP_KEYS: Mapping[str, str] = {"csv": "csv", "xlsx": "excel", "parquet": "parquet"}

_COLUMN_TYPES: Mapping[str, str] = {"value": "number"}
"""The column types every rendering fixes (`Rendering.column_types`). The grammar types `value`
as float64 in every frame (`canonical_frame_schema`), so a file with no rows types it as a file
with rows does."""


def entity_roles(role_columns: Sequence[str]) -> tuple[str, ...]:
    """The entity roles among a frame's `role_columns`: every role but the kept code axis
    columns a collapse adds (`GroupbyCollapseRendering.role_columns`). The render that wrote a
    collapse read those columns as decoded codes beside the roles of the frame it collapsed, so
    a render of the stored collapse reads them the same way."""
    return tuple(role for role in role_columns if not role.startswith(_KEPT_AXIS_PREFIX))


@dataclass(frozen=True)
class ReshapeResult:
    """Includes the reshaped table, warnings, and optional collapse frame. `warning_order`
    records decode-then-enrichment order for merging chunk warnings."""

    table: Table
    warnings: tuple[MaterialisationWarning, ...]
    collapse: GroupbyCollapseRendering | None
    warning_order: tuple[str, ...]


@dataclass(frozen=True)
class DerivedVersion:
    """A version minted by the rendering, separate from the version it read: a
    `groupby` collapse's frame, the frame `without_party_totals` cut (`dfo_apis.datasets.frames.party_totals`),
    or a collapse of the cut frame. `frame_chunks` returns a fresh pass over its frame, whose
    role columns are `role_columns`. `rows` counts its rows and `distinct` the distinct values of
    each coverage dimension the cut changed, empty for a collapse of an uncut frame.
    `frame_sha256` hashes the frame and `content_version` is minted from that hash alone.
    `summed` is set when the frame is a collapse, which sums the definition's variables.
    `party_totals_left_out` has the trace entries of the totals the cut left out
    (`PartyTotalsCut.trace_entries`), empty when none. `adds` says whether a collapse added
    statistical variables together (`GroupbyCollapseRendering.adds`). `groupby` is the groupby that summed a
    collapse, whose `codes` select the statistical variables it adds, `None` for a cut alone.
    `reporters_summed` says a total of a collapse adds the rows of two or more reporting
    organisations (`GroupbyCollapseRendering.reporters_summed`), never for a cut alone."""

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
    dedicated grammar frame (`_reshape_groupby_collapse`)."""

    RAW = "raw"
    SUMMED = "summed"
    CUT = "cut"


def check_options_supported(options: MintOptions, *, code_index: CodeIndex | None) -> None:
    """Refuses a `groupby.levels` axis outside `dfo_data_tools.indexes.code_index`'s level axes (`level_axes`), and a
    `groupby.codes` axis outside its summable code systems (`summable_axes`) or listing a code
    that matches no row of its axis (`_unselectable_codes`), with `QueryOptionsInvalid`, before
    any resolution or read. A `None` index decodes nothing, so it checks nothing.
    Frame-dependent refusals run in `_reshape`. Groupby, decode, and disabled-enrichment checks
    need the materialised frame."""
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
                "declare a summable hierarchical code system disjoint from its children; GET "
                f"/api/datasets/capabilities lists them as groupby_level_axes: {sorted(allowed)!r}",
            )


def _unselectable_codes(
    listed: Sequence[str], *, code_system: str, depth: int | None, code_index: CodeIndex
) -> list[str]:
    """The entries of `listed`, a `groupby.codes` list on `code_system`, that no row of the
    rendering can contain, so they would select nothing: each that is no dcid of a `code_system`
    code in `dfo_data_tools.indexes.code_index` (a publisher code, a label, a `dcid:`-prefixed dcid), and, with a
    `levels` `depth`, each code below that depth, which the roll-up rewrites to its ancestor
    (`groupby.roll_up_levels`). A code shallower than the depth keeps its dcid, so it
    stays selectable."""
    unselectable: list[str] = []
    for code in listed:
        row = code_index.code_by_dcid(code)
        rolled = None if depth is None else code_index.ancestor_at_depth(code, depth)
        if row is None or row.code_system != code_system or rolled not in (None, code):
            unselectable.append(code)
    return unselectable


def _column_cap(format: str) -> int:
    """Returns the format's pivot-width cap as an integer. `None` means uncapped and maps to
    `sys.maxsize`, above any table width."""
    cap = FORMAT_COLUMN_CAPS[_FORMAT_COLUMN_CAP_KEYS[format]]
    return cap if cap is not None else sys.maxsize


def _enrichment_refs(table: Table, *, enrichments: Sequence[tuple[str, str]]) -> tuple[str, ...]:
    """The distinct string cell values, first-seen order, that `enrichments`'
    entity columns continue `table`. This is the ref set `EnrichmentLookup
    .lookup` needs, collected once across every requested entity column,
    since two requests naming the same entity column share one ref set.
    """
    columns = sorted({entity_column for entity_column, _field in enrichments})
    refs: list[str] = []
    seen: set[str] = set()
    for column in columns:
        for ref in distinct_string_cells(table, column):
            if ref not in seen:
                seen.add(ref)
                refs.append(ref)
    return tuple(refs)


_RESHAPE_CHUNK_ROWS = 8192
"""The 8,192-row reshape cap matches writer and profile slices. `dfo_data_tools.materialise.output.reshape` avoids the
frame-grammar import, so this door re-slices Arrow frames before row-reading reshapes. A 100,000-row
chunk can otherwise trigger a `to_pylist()` rebuild about 12 times larger than writer chunks."""


def _reslice_chunks(chunks: Iterable[Frame]) -> Iterator[Table]:
    """Yields `_FrameSlice`s of `_RESHAPE_CHUNK_ROWS` rows counted from the first row, cut from
    the frame's chunks with the tables of short chunks joined. A writer types its columns from
    its first chunk, so the cut keeps a rendering's bytes independent of how the materialiser
    chunked the frame. An empty frame yields one empty slice, since an empty materialisation
    can yield one. `_reshape_stream` applies the bound before each streaming path.

    The readers downstream (decode, enrichment, groupby and the long layout) each read `rows`,
    and each `Frame.rows` access rebuilds the rows as Python objects, so a frame slice
    converts its rows once, on first read. The streamed groupby collapse reads
    the slice's Arrow table and never builds them."""
    columns: tuple[str, ...] | None = None
    pending: list[pa.Table] = []
    pending_rows = 0
    yielded = False
    for chunk in chunks:
        columns = chunk.columns
        pending.append(chunk.table)
        pending_rows += chunk.table.num_rows
        while pending_rows >= _RESHAPE_CHUNK_ROWS:
            buffered = pa.concat_tables(pending)
            yield _frame_rows(columns, buffered.slice(0, _RESHAPE_CHUNK_ROWS))
            yielded = True
            pending = [buffered.slice(_RESHAPE_CHUNK_ROWS)]
            pending_rows -= _RESHAPE_CHUNK_ROWS
    if columns is not None and (pending_rows or not yielded):
        yield _frame_rows(columns, pa.concat_tables(pending))


def _frame_rows(columns: tuple[str, ...], table: pa.Table) -> Table:
    """The canonical frame `table` as a slice whose rows are those `Frame.rows` gives."""
    return cast(Table, _FrameSlice(columns=columns, table=table))


class FoldPastCeiling(CapacityOverCeiling):
    """`over_ceiling` (`rows`) for a frame past the rows a groupby that sums it may fold
    (`refuse_past_fold_ceiling`). The ceiling is the process's `groupby_fold_max_rows`, derived
    from the bytes its outside class may reserve (`config.fold_rows_fitting`), or the operations
    worker's, so another instance can fold what this one refuses: it is a refusal for capacity,
    and a comparison records no verdict from it (`ledger.CapacityOverCeiling`). It answers as
    every `OverCeilingError` does."""


def refuse_past_fold_ceiling(rows: int, *, cap: int) -> None:
    """Raises `FoldPastCeiling` (`rows`) when a frame of `rows` rows is past `cap`, the frame
    rows a groupby that sums a frame may fold."""
    if rows > cap:
        raise FoldPastCeiling(
            f"the frame holds more than {cap} rows, past the ceiling of a groupby "
            "that sums it. Narrow the identity (another slot binding, a shorter window) "
            "to bring the frame under the ceiling.",
            ceiling_kind="rows",
            count=rows,
            cap=cap,
        )


def _within_fold_ceiling(chunks: Iterable[Table], *, cap: int) -> Iterator[Table]:
    """`chunks` in order, raising `FoldPastCeiling` (`rows`) at the chunk that includes the
    frame past `cap`. A frame whose row count is known refuses before it is read
    (`_reshape_stream`), so this check stands behind it for a frame read with no count. The
    collapse codes each slice as it arrives and checks nothing until the last has
    (`groupby_codes.collapse_codes`), so on such a frame the refusal comes at the slice that
    crosses `cap`, before every refusal of the collapse, and the fold has the codes of the
    slices before it alone."""
    rows = 0
    for chunk in chunks:
        rows += cast(_FrameSlice, chunk).table.num_rows
        refuse_past_fold_ceiling(rows, cap=cap)
        yield chunk


def _before_deadline(chunks: Iterable[Table], *, deadline: float) -> Iterator[Table]:
    """`chunks` in order, raising `groupby_codes.FoldDeadlinePassed` before the first chunk
    read once `deadline` has passed, so a fold over them stops within one chunk of it."""
    for chunk in chunks:
        if _monotonic() >= deadline:
            raise FoldDeadlinePassed("the move facts' deadline passed while their fold read")
        yield chunk


def _known_frame_rows(
    frame_chunks: Callable[[], Iterator[Table]], *, stated: int | None, cut: CutFrame | None
) -> int | None:
    """The rows of the frame a render reads, when known before it is read: a cut's counted
    rows, the Parquet footer's count, or the caller's `stated` count of the uncut frame."""
    if cut is not None:
        return cut.rows
    if isinstance(frame_chunks, ParquetFrameChunks):
        return frame_chunks.num_rows
    return stated


@dataclass(frozen=True)
class _GroupbyOutcome:
    """Includes the groupby table, pending decode plan, warnings, and optional collapse
    frame."""

    table: Table
    decode_plan: DecodePlan | None
    warnings: tuple[MaterialisationWarning, ...]
    collapse: GroupbyCollapseRendering | None
    checked: CodesCollapse | None = None
    """The fold of a check-only collapse (`_reshape_groupby`'s `check_only`), which builds no
    output."""


def _reshape_groupby_collapse(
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
) -> _Collapsed:
    """Collapses `stat_var` then each requested axis. With `selection`, a `groupby.codes`
    selection on axes the frame decodes, a sum checks the groups it sums. `provenance_refs`
    and the rows' `provenance` cells name datasets. Every row of a declared dataset's member
    provenances includes the dataset's id (`dfo_data_tools.materialise.frames.columnar.dataset_cells`), so a total
    over rows of several members includes that id. The checks before the folds read every row: provenance disagreement, decode gaps (which refuse a level
    roll-up's missing ancestor), `StatVar` collision and, for a spliced composite's components,
    a `StatVar` no one component serves or a cell with rows of two components
    (`groupby.SpliceCheck.refuse_structure`), so they refuse as the same render without a
    selection does. A sum written as a frame-layout file (`frame_layout`) refuses after the
    decode-gap check when it is no grammar frame, with `components` as
    `groupby.yields_grammar_frame` reads it (`groupby.refuse_frameless_sum`). A splice's missing-member check
    (`groupby.SpliceCheck.refuse_missing`) runs after the `stat_var` fold's preconditions, on
    the whole-table and streamed paths alike. Then only the rows whose `stat_var_<axis>` cell is
    a selected code reach the folds (`_selected_table_rows`), so a fold precondition
    (facet homogeneity, missing members, a finite total, the expected population, a unique
    grain) reads the selected groups alone, and a fault in a group the selection leaves out
    refuses nothing. Each kept axis is a key of every sum, so a selected group's rows and total
    are those of the same group without a selection. The contributors are the selected statistical variables
    with rows, so the collapse counts and adds only what its rows have.

    Frame slices (`frame_chunks`) fold through `dfo_data_tools.materialise.output.groupby_codes.collapse_codes`, which
    runs these checks in this order over integer codes and gives the outputs, totals and
    refusals of the folds over the frame had as rows. With `check_only` the collapse stops once
    that fold passes and returns it (`_Collapsed.checked`), building no output; it needs frame
    slices and ends by the move-facts `deadline`. Its caller's reservation prices it
    (`check_summed_read`).

    With `grammar_frame`, it restores `stat_var` on every row and builds a frame whose roles are
    `entity_columns` plus the `stat_var_{code_system}` column of each `kept` axis. That frame leaves out the column of each
    decoded axis the sum does not collapse (`groupby.unsummed_axes`), which `grammar_frame`
    is constrained to one value. A member with no rows counts as zero when the frame's dataset declares
    it (`absent_member_reads_zero`). A dataset declaring `members_report_overlapping_accounts`
    reads it as zero only in the years the member provenance filing its observation group has, as the
    release's coverage records both (`member_coverage`,
    `groupby.ReporterCheck.refuse_unknown_absence`), and a total of rows two or more of its
    reporting organisations filed raises `reporters_summed` (`groupby.ReporterCheck`), and a
    frame with rows two or more of them filed, with no such total, raises
    `reporters_combined` (`reporter_warnings`). Appends
    decode, streaming and reporter warnings to `warnings` and returns any unconsumed decode
    plan. A grammar frame requires `subject_id` unless one member
    contributed and `kept` is empty.

    `applied_window` is the applied window the frame's version stored (`coverage.window`). A
    stored `latest` frame whose window spans several years refuses the sum first
    (`groupby.refuse_mixed_latest_sum`)."""
    refuse_provenance_disagreement(provenance_refs=provenance_refs)
    refuse_mixed_latest_sum(applied_window)
    # `refuse_provenance_disagreement` leaves one dataset at most: the one the frame was served
    # from, which is the elected one for an index-resolved family, or the composite its
    # components were composed into.
    dataset = next(iter(set(provenance_refs)), None)
    composite = _frame_composite(code_index, provenance_refs)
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
        f"{_STAT_VAR_COLUMN}_{code_system}"
        for code_system in summable_axes(code_index.declarations)
    ) | {_STAT_VAR_COLUMN}
    collapse_columns = (
        _STAT_VAR_COLUMN,
        *(f"{_STAT_VAR_COLUMN}_{code_system}" for code_system in axes_to_collapse),
    )
    collapsed: GroupedTable
    if check_only and frame_chunks is None:
        raise MaterialisationUsageError("a check-only collapse folds frame slices")
    if frame_chunks is not None:
        # `current` is one representative chunk, so the fold reads every slice. Decode-gap
        # checks use only `decode_lookup` and run before it.
        refuse_gaps_and_frameless_sum()
        population_columns, population_members = _groupby_population(
            decoded_code_systems=decoded_code_systems,
            resolved_stat_var_refs=decode_lookup.keys(),
            lookup=decode_lookup,
        )
        # The fold codes each slice as it arrives and keeps none, and coding refuses
        # nothing, so a frame past the fold ceiling refuses at the slice that crosses it
        # (`_within_fold_ceiling`), before any check.
        slices = cast("Iterable[_FrameSlice]", frame_chunks)
        if reporters is not None:
            slices = _noting_reporters(slices, reporters)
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
            clock=_monotonic,
        )
        if check_only:
            return _Collapsed(table=current, decode_plan=None, collapse=None, checked=folded)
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
        population_columns, population_members = _groupby_population(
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
            _note_splice_rows(splice, current)
            splice.refuse_structure()
        if reporters is not None:
            _note_reporter_rows(reporters, current)
        # `contributing_dcids` counts members with rows. Resolved zero-row members stay out.
        contributors = contributing_dcids(current)
        if selection is not None:
            current = _selected_table_rows(current, selection)
        # A spliced cell has one component's members, so every fold reads the others'
        # absence there as no row, and `splice` checks the members of the component that supplies the cell.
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
        return _Collapsed(table=current, decode_plan=decode_plan, collapse=None)

    # A sole contributor's full collapse is the raw frame unchanged, so it keeps that member's
    # dcid. A frame that keeps a code axis is new, so it names the family. Every level axis is
    # in `kept`, so an empty `kept` also means no level applied.
    if len(contributors) == 1 and not kept:
        stat_var_ref = next(iter(contributors))
    else:
        if subject_id is None:
            raise ValueError(
                "a groupby collapse to a frame that is not a sole-contributor no-op "
                "requires subject_id (the family ref is f'dcid:{subject_id}'); the "
                "sole-contributor full collapse is the only one that does not need it"
            )
        stat_var_ref = f"{_STAT_VAR_REF_PREFIX}{subject_id}"
    # A grammar frame constrains each unsummed axis to one value, so its column describes the
    # family and the frame leaves it out.
    left_out = {_STATUS_COLUMN} | {
        f"{_STAT_VAR_COLUMN}_{code_system}"
        for code_system in unsummed_axes(
            decoded_code_systems=decoded_code_systems, declarations=code_index.declarations
        )
    }
    role_columns = (*entity_columns, *(f"{_KEPT_AXIS_PREFIX}{axis}" for axis in kept))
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
    return _Collapsed(table=current, decode_plan=decode_plan, collapse=collapse_info)


def collapse_frame(
    collapsed: GroupedTable,
    *,
    left_out: Collection[str],
    stat_var_ref: str,
    role_columns: Sequence[str],
) -> Frame:
    """The grammar frame of a collapse's output `collapsed`: every column but `left_out`, with
    `stat_var_ref` in `stat_var` on every row, keyed by `role_columns`. An Arrow table, which
    the streamed fold gives (`groupby_codes.collapse_codes`), is built column by column
    (`build_frame_from_arrow`). A table of tuple rows is built row by row (`Frame.build`), with
    each `UnitRequest` cell unwrapped to the JSON `Frame.build` accepts. Both builders normalise
    and sort each cell alike, so the frames, their bytes and their hashes are equal
    (`tests/apis/datasets/render/test_render_collapse_frame_columnar.py`)."""
    if isinstance(collapsed, pa.Table):
        table = collapsed.select(
            [
                column
                for column in collapsed.column_names
                if column not in left_out and column != _STAT_VAR_COLUMN
            ]
        ).append_column(
            _STAT_VAR_COLUMN,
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
            _STAT_VAR_COLUMN: stat_var_ref,
        }
        for row in rows.rows
    ]
    return build_frame(role_keys=role_columns, rows=rows_as_dicts)


def _decoded_selection(
    groupby: GroupbyOptions, *, decoded_code_systems: Sequence[str]
) -> dict[str, frozenset[str]] | None:
    """The `groupby.codes` selection of `groupby` as sets, `None` with none.

    Raises:
        QueryOptionsInvalid: A `codes` axis this frame does not decode, at
            `/options/groupby/codes/<axis>`. Its rows have no code to select on, so the
            selection would keep every row, which a caller could not tell from a selection
            that applied.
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


def _reshape_groupby(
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
    """Applies `groupby` when options and `dfo_data_tools.indexes.code_index` are set. Otherwise inputs pass through.
    Unknown `by` axes fail before frame classification. The collapse set is the frame's decoded,
    declared-summable axes absent from `by`. `groupby.levels` first rewrites each level axis's
    decoded codes to their depth ancestors' dcids (`groupby.roll_up_levels`). A code above the
    depth keeps its original identifier. A `by` that leaves out `stat_var` and keeps every decoded summable axis
    collapses `stat_var` alone, each kept tuple with one `StatVar`, so the frame is keyed by
    the kept axes under one `stat_var` as any other sum's is (`groupby.rekeys_stat_vars`).

    For a collapse or a level roll-up, decode includes resolved statistical variables with zero rows. It checks
    decode gaps, `StatVar` collisions, and provenance agreement before summing each axis in order,
    with `stat_var` first. Each sum uses its expected population and the source's
    absent-observation rule. Naming `stat_var` and all decoded axes in `by` with no level is a
    no-op. With no
    summable axis, omitting `stat_var` with multiple contributors raises
    `RollupNotSummableError`.

    `frame_chunks` streams the `stat_var` collapse over all input rows. Later axes use the reduced
    output. The streamed path preserves whole-table refusal order. When every unsummed axis has
    one value (`groupby.yields_grammar_frame`), the sum becomes a grammar frame: `stat_var` is
    the sole contributor's dcid on a full collapse and `dcid:{subject_id}` otherwise, and each
    kept code axis is a role column. A grammar frame requires `subject_id`
    unless it is a sole contributor's full collapse.
    The frame gets a version from its content. A sole-contributor full collapse leaves the
    frame unchanged and so shares the base version.

    With `check_only` a collapse of frame slices runs its checks and returns its fold
    (`_GroupbyOutcome.checked`) with `table` unchanged, building no output, by `deadline`
    (`_reshape_groupby_collapse`).

    Raises `RollupNotSummableError` when a family has multiple contributors and no summable axis,
    or `ValueError` when a grammar frame lacks `subject_id`.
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
    frame_composite = _frame_composite(code_index, provenance_refs)
    sums = sums_stat_vars(
        by=options.groupby.by,
        levels=levels,
        decoded_code_systems=decoded_code_systems,
        declarations=code_index.declarations,
        composite=frame_composite,
    )
    if not sums:
        # A family rollup needs a decoded summable axis. `current` is the raw table here, so
        # `contributing_dcids` counts its statistical variables. A sum checks its sources and statistical variables as
        # it collapses (`_reshape_groupby_collapse`).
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
    # A stacked composite's components are added and a spliced one's spliced. Either collapse
    # runs the loop below.
    components = sums_components(
        by=options.groupby.by, composite=frame_composite
    ) or splices_components(by=options.groupby.by, composite=frame_composite)
    if sums:
        kept = kept_axes(
            by=options.groupby.by,
            decoded_code_systems=decoded_code_systems,
            declarations=code_index.declarations,
        )
        current, decode_plan, collapse_info, checked = _reshape_groupby_collapse(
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


def _reshape_select_pivot_enrich(
    current: Table,
    *,
    decode_plan: DecodePlan | None,
    options: MintOptions,
    entity_columns: Sequence[str],
    reads: _RenderReads,
    pivot_max_output_cells: int,
    warnings: list[MaterialisationWarning],
    collapse: GroupbyCollapseRendering | None,
    code_index: CodeIndex | None,
) -> ReshapeResult:
    """Applies pending decode, `options.columns`, and `options.pivot`. Real and decoded columns take
    precedence over enrichment tokens. Enabled `{entity}_{field}` tokens read their values through
    `reads` (`_RenderReads.fields_of`): a party's kind from the code index, the rest in one
    batched graph read against the render's deadline, whose failure leaves cells empty.
    Recognised disabled fields raise `CapabilityUnavailable`, and unknown tokens raise
    `ColumnUnknownError` with alternatives. Decode, selection, then pivot run in that order. A token
    list with no table or decoded column does not select, so every default column stays.

    Without a pivot the output is long and `long_output_selection` widens the selection: decoded
    axis columns come with `stat_var` unless the list names some of them. Long output leaves out
    `status` and writes each role's `<role>_label` by default (`dfo_data_tools.materialise.output.projection`), so both
    tokens are accepted and ignored there, as are the party field tokens and `<role>_kind`,
    which its `<role>_kind` column answers, and a selection naming `<role>_label` keeps `<role>`.
    A frame-layout request (`FRAME_LAYOUT`) is not long output: its selection is the list as
    parsed, as for pivot output, plus each attribute column the frame has
    (`classify_columns(...).attribute_columns`, its `reporting_organisation`), so an analysis
    step over the file can count the reporting organisations it adds.

    `warning_order` preserves decode-request then enrichment-request order for merging chunk
    warnings. Raises `ColumnUnknownError` for unknown columns and `CapabilityUnavailable` for
    disabled enrichment fields.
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
                "this deployment; GET /api/datasets/capabilities names the enrichment fields "
                "that are live",
                pointer="/options/columns",
            )

    pivot = (
        PivotPlan(
            index=options.pivot.index,
            columns=options.pivot.columns,
            column_cap=_column_cap(options.format),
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
        refs = _enrichment_refs(current, enrichments=parsed.enrichments)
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
        and isinstance(current, _FrameSlice)
        and (decoded := _decode_in_arrow(current, plan=decode_plan)) is not None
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
    # `reshape.Table` satisfies `formats.Table` structurally (the same
    # `.columns`/`.rows` shape `Frame`/`dfo_data_tools.materialise.run.request.ConcatenatedFrameChunks`
    # both do) but not per strict Protocol variance, since `formats.Table`
    # declares its members as plain (writable) attributes rather than
    # read-only properties, hence the `cast(Table, ...)` below.
    return ReshapeResult(
        table=cast(Table, reshaped),
        warnings=tuple(warnings),
        collapse=collapse,
        warning_order=warning_order,
    )


def _reshape(
    table: Table,
    *,
    options: MintOptions,
    entity_columns: Sequence[str],
    reads: _RenderReads,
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
    """Applies decode, groupby, selection, enrichment, and pivot before rendering. Inert transforms
    leave the input table unchanged.

    A supplied `dfo_data_tools.indexes.code_index` enables decode-plan construction even when no decode option is set.
    `None` skips decoding, as does `decoded`, set for a frame a collapse already decoded.
    `resolved_stat_var_refs` supplies zero-row members to groupby population checks, and
    `provenance_refs` govern its source-wide missing-as-zero rule, which `member_coverage` dates
    for a dataset of reporting organisations (`_reshape_groupby_collapse`). `subject_id` is used
    only for the collapse frame's `stat_var`. `frame_chunks` streams the first
    collapse axis. `None` processes `table` in memory.

    Raises `ColumnUnknownError` for unknown columns, `CapabilityUnavailable` for disabled
    enrichment, `RollupNotSummableError` when a family has no summable axis, and `ValueError` when
    a collapse to a frame lacks `subject_id`.
    """
    decode_plan = (
        build_decode_plan(table, index=code_index, extra_refs=resolved_stat_var_refs)
        if code_index is not None and not decoded
        else None
    )
    groupby_outcome = _reshape_groupby(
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
    return _reshape_select_pivot_enrich(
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


def _decode_in_arrow(
    table: _FrameSlice, *, plan: DecodePlan
) -> tuple[ArrowRows, tuple[MaterialisationWarning, ...]] | None:
    """`dfo_data_tools.materialise.output.pivot.decode_columns` of `table`, its decoded columns built in Arrow: each
    request's cells are `lookup_cell` of each distinct ref of its entity column, taken back to
    the rows, a ref the lookup gives nothing for an empty cell. The result's rows, warnings and
    refusals are those `decode_columns` gives, and the writers read it without building a row.

    `None` leaves the decode to `decode_columns` where the Arrow table cannot have its output:
    a decoded name that repeats a column, a table whose columns are not `table.columns`, or an
    entity column that is not plain text.

    Raises:
        MaterialisationUsageError: What `check_decode_requests` raises.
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


def _known_labels(
    citations: Mapping[str, CitationSource],
    family: tuple[str, str] | None,
    *,
    code_index: CodeIndex | None,
) -> dict[str, str]:
    """The names a render gives outright: each cited source's label. Each declared
    composite's bundle name (`dfo_data_tools.materialise.download.bundle_sources.composite_bundle_labels`), which
    neither a citation nor the graph has, so its `provenance` cells and codes-table row
    name it apart from its tables, and a collapsed family's `(ref, label)`."""
    known = {ref: cited.label for ref, cited in citations.items()}
    if code_index is not None:
        known |= composite_bundle_labels(code_index)
    if family is not None:
        known[family[0]] = family[1]
    return known


def _long_output_tokens(
    columns: Sequence[str], *, table_columns: Sequence[str], entity_columns: Sequence[str]
) -> tuple[list[str], tuple[str, ...]]:
    """The `options.columns` tokens a long output parses, and the roles whose name or kind the
    requested list. Long output writes `status` nowhere, and writes each role's `<role>_label`
    and each party role's `<role>_kind` by default, and `<role>_kind` reads every party field
    (`PARTY_FIELDS`), so those tokens (`long_layout_written_tokens`) and the bare party field
    tokens are dropped. A list that selects keeps each named role's entity column, which its
    name and kind sit beside."""
    defaults = long_layout_written_tokens(entity_columns, table_columns=table_columns)
    dropped = {_STATUS_COLUMN, *(field for field in PARTY_FIELDS if field not in table_columns)}
    tokens = [token for token in columns if token not in dropped and token not in defaults]
    named_roles = tuple(dict.fromkeys(defaults[t] for t in columns if t in defaults))
    return tokens, named_roles


def _axis_columns(columns: Sequence[str], *, code_index: CodeIndex | None) -> tuple[str, ...]:
    """The decoded `stat_var_<code_system>` columns among `columns`, in code-system order."""
    if code_index is None:
        return ()
    return tuple(
        column
        for code_system in sorted(code_index.declarations)
        if (column := axis_source_column(code_system)) in columns
    )


@dataclass
class _RenderReads:
    """Where a render's names and enrichment fields come from, shared by the reshape
    enrichment, the long layout and the bundle's codes table. `known` names a cell value
    outright: a cited source's label, a summed family's label. Every other value is read
    through `enrichment` by `lookup` against one absolute `deadline`, the render's. After one
    read fails, `lookup` refuses without reading, so a graph outage costs the render at most
    one read's wait. `read` is whether `lookup` was asked to read, whatever it gave. A party's
    fields come from `parties`, the code index's party rows. `enrichment` is `None` for a render
    that reads no graph name (`render_and_store_frame_file`), whose `lookup` raises."""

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
    ) -> _RenderReads:
        known = _known_labels(citations, family, code_index=code_index)
        return cls(
            enrichment=enrichment,
            parties=parties,
            known=known,
            deadline=deadline,
        )

    def lookup(self, nodes: Sequence[str]) -> Mapping[str, Mapping[str, str]]:
        """`enrichment`'s fields of `nodes`. Raises `GraphReadError` when this read fails or
        an earlier one of the render did, and `RuntimeError` for a render given no
        `enrichment`, which reads no name."""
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
        """Each of `nodes` mapped to those of its enrichment graph `fields` that could be read.
        The party fields (`PARTY_FIELDS`) are left out. A party's cells depend on the axis of
        the column that has it, so readers take them from the code index per column
        (`dfo_data_tools.materialise.reads.enrichment.row_party_cell`). One `lookup` reads the graph fields of every
        node, and runs only when one is asked for. A read that fails, or follows a failed one,
        leaves those fields out. An absent field's cells stay empty and count as
        `enrichment_unavailable`."""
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
