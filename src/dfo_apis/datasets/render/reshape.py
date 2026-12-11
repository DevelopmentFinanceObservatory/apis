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

import hashlib
import itertools
import json
import logging
import pickle
import re
import sys
import tempfile
import time
import zipfile
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from enum import StrEnum
from functools import partial
from typing import IO, NamedTuple, cast
from urllib.parse import urlencode

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from dfo_frame_grammar import TIME_PERIOD_COLUMN, Frame, derive_columns, frame_sha256
from dfo_frame_grammar.arrow import build_frame_from_arrow
from pydantic import ValidationError

from dfo_apis.datasets.admission.ledger import CapacityOverCeiling
from dfo_apis.datasets.frames.decode import build_decode_plan, distinct_string_cells
from dfo_apis.datasets.frames.default_enrichment import resolve_enrichment, with_default_enrichment

# `complete_rendering`, `is_statistics_rendering` and `METADATA_KEY` live in `frame_name`, which
# `version_store` imports, and are re-exported here for the render's callers.
from dfo_apis.datasets.frames.frame_name import (
    METADATA_KEY as METADATA_KEY,
)
from dfo_apis.datasets.frames.frame_name import (
    STATISTICS_RENDERING_KEY,
    STATISTICS_RENDERING_VALUE,
)
from dfo_apis.datasets.frames.frame_name import (
    complete_rendering as complete_rendering,
)
from dfo_apis.datasets.frames.frame_name import (
    is_statistics_rendering as is_statistics_rendering,
)
from dfo_apis.datasets.frames.groupby import (
    SUMMED_READ_BY,
    MemberCoverage,
    ReporterCheck,
    SpliceCheck,
    adds_stat_vars,
    collapse_axes,
    contributing_dcids,
    kept_axes,
    lacks_summable_axis,
    levels_in_frame,
    refuse_decode_gaps,
    refuse_frameless_sum,
    refuse_groupby_stat_vars,
    refuse_mixed_latest_sum,
    refuse_no_summable_axis,
    refuse_provenance_disagreement,
    refuse_stat_var_collision,
    refuse_unknown_by_axes,
    roll_up_levels,
    selected_contributors,
    splices_components,
    sums_components,
    sums_stat_vars,
    unsummed_axes,
    yields_grammar_frame,
)
from dfo_apis.datasets.frames.move_facts import (
    MOVE_FACTS_SKIPPED_MARKER,
    UNCELLED,
    MoveFactsTap,
    RootViewUnread,
    judged_digest,
)
from dfo_apis.datasets.frames.output_options import movable_totals_roles
from dfo_apis.datasets.frames.party_totals import (
    CutFrame,
    PartyTotalsCut,
    cut_frame,
    cut_party_totals,
    open_party_roles,
)
from dfo_apis.datasets.frames.query_options import QueryOptionsInvalid
from dfo_apis.datasets.identities.adapter import (
    identity_composite,
    pinned_member_ref,
    provenance_pin,
    shape_measurement_qualifier,
)
from dfo_apis.datasets.render.unit_labels import unit_currency, unit_label
from dfo_apis.datasets.runtime.config import (
    Frame1DecodeSettings,
)
from dfo_apis.datasets.runtime.timings import phase
from dfo_apis.datasets.versions.storage.version_store import (
    current_rendering_keys,
    enriched_rendering_key,
)
from dfo_apis.datasets.wire.capabilities import ENABLED_ENRICHMENTS
from dfo_apis.datasets.wire.codes.materialise import CapabilityUnavailable
from dfo_apis.datasets.wire.models.manifest import (
    ArtifactEntryModel,
    CitationModel,
    CitationSource,
    FactsKey,
    Manifest,
    MoveFactsModel,
    PartyTotalsLeftOutModel,
    facts_row_under,
    linked_move_facts,
)
from dfo_apis.datasets.wire.models.mint import GroupbyOptions, MintOptions
from dfo_apis.datasets.wire.records.artifact_delivery import (
    FRAME_FILE_KIND,
    STATISTICS_FILE_KIND,
    artifact_download_path,
    artifact_file_name,
)
from dfo_apis.datasets.wire.records.versions import (
    ArtifactRecord,
    carries_party_kind,
    enrichment_stamp,
    link_digest,
)
from dfo_apis.datasets.wire.refusals.store_errors import (
    StoredFrameUnreadable,
    read_stored_frame,
)
from dfo_apis.datasets.wire.warnings import (
    REPORTERS_COMBINED,
    REPORTERS_SUMMED,
    reporters_combined_message,
    reporters_summed_message,
)
from dfo_apis.stores.artifacts.errors import (
    ArtifactIntegrityError,
    ArtifactNotFoundError,
    ArtifactRecordConflictError,
)
from dfo_apis.stores.artifacts.store import (
    ArtifactStore,
    StoredArtifact,
    Tier,
)
from dfo_apis.stores.dataset_records.snapshot import (
    StoredArtifactLocation,
    select_servable_locations,
)
from dfo_data_tools.datacommons.graph.errors import GraphReadError
from dfo_data_tools.indexes.code_index.model.composites import (
    DECLARED_COMPOSITES,
    components_splice,
)
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_measure_index
from dfo_data_tools.indexes.code_index.model.types import (
    CompositeDeclaration,
    PartyRow,
    level_axes,
    summable_axes,
)
from dfo_data_tools.indexes.code_index.views.labels import PRICES_BY_QUALIFIER, family_label
from dfo_data_tools.indexes.code_index.views.members import (
    absent_member_reads_zero,
    absent_reads_zero_in,
    overlapping_reporters,
    reports_overlapping_accounts,
)
from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
from dfo_data_tools.indexes.statvar_members.types import FiveTuple
from dfo_data_tools.materialise.download.bundle import (
    ArtifactEntry as BundleArtifactEntry,
)
from dfo_data_tools.materialise.download.bundle import (
    BundleContext,
    BundleLinks,
    CodeEntry,
    CompositeNote,
    MemberProvenance,
    ReproducingCall,
    SourceProvenance,
    assemble_bundle,
)
from dfo_data_tools.materialise.download.bundle_columns import (
    BundleCodes,
    TableScan,
    bundle_codes,
    column_docs,
    summary_line,
    year_window,
)
from dfo_data_tools.materialise.download.bundle_naming import heading, member_slugs, sources_slug
from dfo_data_tools.materialise.download.bundle_sources import (
    composite_bundle_labels,
    composite_notes,
    source_provenance,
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
    DATA_SHEET_TITLE,
    FORMAT_COLUMN_CAPS,
    FRAME1_MEDIA_TYPE,
    TOTALS_SHEET_TITLE,
    ArrowRows,
    Rendering,
    Sink,
    Table,
    WrittenArtifact,
    frame_entity_columns,
    table_schema_for,
    write_canonical_frame,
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
    fold_pivot_chunks,
    known_pivot_cap_violation,
    parse_column_tokens,
)
from dfo_data_tools.materialise.output.profile import OutputProfile, PivotFeasibility
from dfo_data_tools.materialise.output.projection import (
    LongProjection,
    PriceBasis,
    UnitNaming,
    axis_source_column,
    long_layout_written_tokens,
    long_output_selection,
    period_grain,
    plan_long_projection,
    split_totals,
)
from dfo_data_tools.materialise.output.reshape import (
    SUPPORTED_ENRICHMENTS,
    ColumnUnknownError,
    EnrichmentUnavailableWarning,
    ExpectedPopulation,
    classify_columns,
    enrichment_unavailable_warning,
    lookup_cell,
    select_columns,
)
from dfo_data_tools.materialise.output.reshape import Table as ReshapeTable
from dfo_data_tools.materialise.reads.enrichment import (
    PARTY_FIELDS,
    EnrichmentLookup,
    pivot_party_cell,
)
from dfo_data_tools.materialise.vocabulary.codes import MaterialisationWarning
from dfo_data_tools.materialise.vocabulary.errors import MaterialisationUsageError
from dfo_data_tools.platform.runtime.config import PublicSiteSettings
from dfo_data_tools.platform.telemetry.cloud_logging import JSON_FIELDS_ATTR
from dfo_data_tools.platform.vocabulary.columns import (
    PROVENANCE_COLUMN,
    REPORTING_ORGANISATION_COLUMN,
)
from dfo_data_tools.platform.wire.named import named_capped
from dfo_data_tools.platform.wire.problem import Alternative
from dfo_data_tools.platform.wire.validation import pointer_segment

logger = logging.getLogger(__name__)

_ZIP_FIXED_DATE_TIME = (1980, 1, 1, 0, 0, 0)

_FORMAT_WRITERS: Mapping[str, Callable[..., WrittenArtifact]] = {
    "csv": write_csv,
    "xlsx": write_excel,
    "parquet": write_parquet,
}

# The writer map uses `excel` for Excel. The wire option uses `xlsx`.
_FORMAT_COLUMN_CAP_KEYS: Mapping[str, str] = {"csv": "csv", "xlsx": "excel", "parquet": "parquet"}

_STAT_VAR_COLUMN = "stat_var"
"""Shared with decode and groupby. A non-empty collapse set includes `stat_var`."""

_STAT_VAR_REF_PREFIX = "dcid:"
"""Mirrors `datasets_api.groupby`'s own constant of the same name -- the
family ref a collapse to a frame mints when more than one member contributed
rows."""

_COLUMN_TYPES: Mapping[str, str] = {"value": "number"}
"""The column types every rendering fixes (`Rendering.column_types`). The grammar types `value`
as float64 in every frame (`canonical_frame_schema`), so a file with no rows types it as a file
with rows does."""

_STATUS_COLUMN = "status"
"""`Frame.build` reserves `status`. `_full_collapse_frame` strips it before rebuilding. The local
constant avoids importing the grammar package for one name."""


@dataclass(frozen=True)
class GroupbyCollapseRendering:
    """The canonical frame from a collapse, with `stat_var` restored on every row and each kept
    code axis as a string grain column. `role_columns` names the frame's roles, each kept code
    axis's column included. It is independent of selected columns, pivot, and format.
    `frame_sha256` is the hash of `frame`. `content_version` is the version `frame` is: minted
    from that hash alone, or the base version's token when `frame` is the base frame
    (`render_and_store`).
    `contributing_member_count` counts distinct statistical variables with rows that a `groupby.codes`
    selection keeps, every one with no selection. Callers use it to warn about sums. `adds` says
    whether the collapse added those statistical variables together (`groupby.adds_stat_vars`). A re-key
    that keeps each `StatVar` in a tuple of its adds none. `summed_reporters` counts the
    reporting organisations of the totals adding the rows of two or more of them, 0 when none
    does (`groupby.ReporterCheck.summed_reporters`), the count the `reporters_summed` warning
    states. `framed_reporters` counts the reporting organisations whose rows the frame has
    (`groupby.ReporterCheck.framed_reporters`), the count the `reporters_combined` warning
    states. Both are 0 for a frame of a dataset declaring no overlap."""

    frame: Frame
    role_columns: tuple[str, ...]
    frame_sha256: str
    content_version: str
    stat_var_ref: str
    contributing_member_count: int
    adds: bool = True
    summed_reporters: int = 0
    framed_reporters: int = 0

    @property
    def reporters_summed(self) -> bool:
        """Whether a total adds the rows of two or more reporting organisations."""
        return self.summed_reporters > 0


_KEPT_AXIS_PREFIX = f"{_STAT_VAR_COLUMN}_"
"""The prefix of the role column a collapse keeps a code axis in (`stat_var_<code_system>`)."""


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


def _groupby_population(
    *,
    decoded_code_systems: Sequence[str],
    resolved_stat_var_refs: Iterable[str],
    lookup: Mapping[str, Mapping[str, str]],
) -> tuple[tuple[str, ...], frozenset[tuple[object, ...]]]:
    """Projects each resolved `StatVar` to `(stat_var, decoded values...)` for groupby population
    checks. It uses the same decode lookup as the table. `refuse_decode_gaps` must run first because
    this function indexes every requested code system directly."""
    columns = (_STAT_VAR_COLUMN, *(f"{_STAT_VAR_COLUMN}_{cs}" for cs in decoded_code_systems))
    members = frozenset(
        (ref, *(lookup[ref][cs] for cs in decoded_code_systems)) for ref in resolved_stat_var_refs
    )
    return columns, members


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


@dataclass(frozen=True)
class _FrameSlice(ArrowRows):
    """A slice of a canonical frame: its Arrow `table`, and the tuple rows `Frame.rows` gives
    built on first read of `rows`. A decoded slice (`_decode_in_arrow`) is an `ArrowRows` that
    has more than a frame's columns, so it is no `_FrameSlice`."""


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


class Frame1PastDecodeBound(CapacityOverCeiling):
    """`over_ceiling` (`bytes`) for a frame1 document recorded past the decode bound
    (`refuse_frame1_past_decode_bound`). The bound is the process's
    `Frame1DecodeSettings.frame1_decode_max_bytes`, derived from its flat charge, so another
    instance can read what this one refuses: it is a refusal for capacity, and a comparison
    records no verdict from it (`ledger.CapacityOverCeiling`) and moves no replay key
    (`analysis._replayed`). It answers as every `OverCeilingError` does."""


def refuse_frame1_past_decode_bound(location: StoredArtifactLocation, *, max_bytes: int) -> None:
    """Raises `Frame1PastDecodeBound` (`bytes`) when `location` has a frame1 document past
    `max_bytes` (`config.Frame1DecodeSettings.frame1_decode_max_bytes`), on its recorded size,
    before its object is requested. A canonical frame passes: its rows are bounded where they
    are read."""
    if location.media_type != FRAME1_MEDIA_TYPE:
        return
    if location.size_bytes > max_bytes:
        raise Frame1PastDecodeBound(
            f"the stored frame holds more than {max_bytes} bytes, past the ceiling of a read "
            "that decodes it. Narrow the identity (another slot binding, a shorter window) "
            "to bring the frame under the ceiling.",
            ceiling_kind="bytes",
            count=location.size_bytes,
            cap=max_bytes,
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


class _Collapsed(NamedTuple):
    """`_reshape_groupby_collapse`'s result: the collapsed table, any decode plan it left, its
    grammar frame, and the fold of a check-only collapse, which builds none of the others."""

    table: Table
    decode_plan: DecodePlan | None
    collapse: GroupbyCollapseRendering | None
    checked: CodesCollapse | None = None


def member_coverage(
    index: Callable[[], CoverageIndex] | None,
    *,
    identity: Mapping[str, object],
    code_index: CodeIndex,
) -> MemberCoverage | None:
    """The release coverage a collapse of `identity`'s frame reads an absent member's observation groups
    from (`groupby.MemberCoverage`): `index`, read only when a total misses a member, scoped
    to the member provenances `identity` pins (`adapter.provenance_pin`). A composite
    identity pins no member, so it reads every member. None without `index`."""
    if index is None:
        return None
    if identity_composite(identity, code_index=code_index) is not None:
        return MemberCoverage(index=index)
    return MemberCoverage(index=index, scope=provenance_pin(identity, code_index=code_index))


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


def reporter_warnings(*, summed: int, framed: int) -> list[MaterialisationWarning]:
    """The reporter warning of a collapse whose totals adding two or more reporting
    organisations name `summed` of them and whose frame has the rows of `framed`:
    `reporters_summed` when a total adds two or more, which already says the frame has
    several, else `reporters_combined` when the frame sets two or more side by side, else
    none. Each states its count in `reporting_organisation_count`."""
    if summed >= 2:
        return [
            {
                "code": REPORTERS_SUMMED,
                "severity": "warn",
                "message": reporters_summed_message(),
                "reporting_organisation_count": summed,
            }
        ]
    if framed >= 2:
        return [
            {
                "code": REPORTERS_COMBINED,
                "severity": "warn",
                "message": reporters_combined_message(framed),
                "reporting_organisation_count": framed,
            }
        ]
    return []


def _note_splice_rows(splice: SpliceCheck, table: Table) -> None:
    """Note every row of `table` in `splice`: from its Arrow table when it is a frame slice
    (`_FrameSlice`), else from its tuple rows, a non-string `stat_var` cell noted as none."""
    if isinstance(table, _FrameSlice):
        _note_splice_arrow(splice, table.table)
        return
    stat_var = table.columns.index(_STAT_VAR_COLUMN)
    splice.note(
        pa.array(
            [row[stat_var] if isinstance(row[stat_var], str) else None for row in table.rows],
            pa.string(),
        ),
        pa.table(
            {
                column: [row[table.columns.index(column)] for row in table.rows]
                for column in splice.cell_columns
            }
        ),
    )


def _note_splice_arrow(splice: SpliceCheck, table: pa.Table) -> None:
    """Note every row of the frame slice `table` in `splice`."""
    splice.note(table.column(_STAT_VAR_COLUMN), table.select(list(splice.cell_columns)))


def _note_reporter_rows(reporters: ReporterCheck, table: Table) -> None:
    """Note every row of `table` in `reporters`: from its Arrow table when it is a frame
    slice (`_FrameSlice`), else from its tuple rows, a non-string `stat_var` cell noted as
    none."""
    if isinstance(table, _FrameSlice):
        _note_reporter_arrow(reporters, table.table)
        return
    stat_var = table.columns.index(_STAT_VAR_COLUMN)
    reporter = table.columns.index(REPORTING_ORGANISATION_COLUMN)
    reporters.note(
        pa.array(
            [row[stat_var] if isinstance(row[stat_var], str) else None for row in table.rows],
            pa.string(),
        ),
        pa.array([row[reporter] for row in table.rows], pa.string()),
        pa.table(
            {
                column: [row[table.columns.index(column)] for row in table.rows]
                for column in reporters.cell_columns
            }
        ),
    )


def _note_reporter_arrow(reporters: ReporterCheck, table: pa.Table) -> None:
    """Note every row of the frame slice `table` in `reporters`."""
    reporters.note(
        table.column(_STAT_VAR_COLUMN),
        table.column(REPORTING_ORGANISATION_COLUMN),
        table.select(list(reporters.cell_columns)),
    )


def _noting_reporters(
    slices: Iterable[_FrameSlice], reporters: ReporterCheck
) -> Iterator[_FrameSlice]:
    """`slices`, each noted in `reporters` from its Arrow table as it passes."""
    for frame_slice in slices:
        _note_reporter_arrow(reporters, frame_slice.table)
        yield frame_slice


def _selected_table_rows(table: Table, selection: Mapping[str, frozenset[str]]) -> Table:
    """The rows of the decoded `table` whose `stat_var_<axis>` cell is one of `selection`'s
    codes on each of its axes, in their order."""
    positions = {
        table.columns.index(f"{_KEPT_AXIS_PREFIX}{axis}"): codes
        for axis, codes in selection.items()
    }
    return cast(
        Table,
        ReshapeTable(
            columns=table.columns,
            rows=tuple(
                row
                for row in table.rows
                if all(row[position] in codes for position, codes in positions.items())
            ),
        ),
    )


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


def _sources(
    provenance_refs: Sequence[str], citations: Mapping[str, CitationSource]
) -> tuple[SourceProvenance, ...]:
    """The distinct sources of `provenance_refs`, in first-seen order."""
    return tuple(
        source_provenance(
            ref,
            cited.model_dump(mode="json") if (cited := citations.get(ref)) is not None else None,
        )
        for ref in dict.fromkeys(provenance_refs)
    )


def _source_names(sources: Sequence[SourceProvenance]) -> list[str]:
    return list(dict.fromkeys(source.name for source in sources))


def cited_source_names(
    provenance_refs: Sequence[str], citations: Mapping[str, CitationSource]
) -> list[str]:
    """The distinct cited names of `provenance_refs` in first-seen order. A ref the citation
    lacks stands as its name. A version's bundle headings and download file names derive
    from these names."""
    return _source_names(_sources(provenance_refs, citations))


def stored_artifact_file_name(
    location: StoredArtifactLocation,
    *,
    citation: CitationModel,
    prepared_at: datetime,
    content_version: str,
) -> str:
    """Name a linked artefact from its version's cited source names, `prepared_at` and
    `content_version`, as the mint names it.

    A definition's sources are its citation's. A ref the citation lacks stands as its name.
    """
    refs = [source.ref for source in citation.sources]
    return artifact_file_name(
        source_names=cited_source_names(refs, citation.sources_by_ref()),
        prepared_at=prepared_at,
        content_version=content_version,
        media_type=location.media_type,
        rendering=location.rendering,
        kind=_file_kind(location.rendering),
        shape=_file_shape(location.rendering),
    )


def linked_under(manifest: Manifest, subject_id: str) -> Manifest:
    """`manifest` with every artefact's download link naming `subject_id`, the id the request
    named. A click on the link then checks the revocations the request honoured: a request
    naming the served id honours revocations under it, and a request naming a posted id
    honours those under the posted and the served id (`doors.snapshot.read_under_served_id`).
    """
    return manifest.model_copy(
        update={
            "artifacts": [
                artifact.model_copy(
                    update={
                        "url": artifact_download_path(
                            subject_id=subject_id,
                            content_version=manifest.content_version,
                            artifact_digest=artifact.artifact_digest,
                        )
                    }
                )
                for artifact in manifest.artifacts
            ]
        }
    )


def _file_kind(rendering: Mapping[str, object]) -> str | None:
    """The file-name kind of a linked artefact: the statistics file's or the canonical frame's,
    else `None` for a requested rendering."""
    if is_statistics_rendering(rendering):
        return STATISTICS_FILE_KIND
    if is_canonical_frame_rendering(rendering):
        return FRAME_FILE_KIND
    return None


# A text value identifies its field in a file name only when it is a short lowercase word.
_SHAPE_WORD = re.compile(r"[a-z][a-z0-9]{0,15}")


def _file_shape(rendering: Mapping[str, object]) -> str | None:
    """The file-name shape token of a requested rendering, `None` for the default long table
    and for a file with a `_file_kind`.

    The shaping fields are the rendering without the keys every requested rendering includes
    whatever its shape (`format`, `bundle`, a bundle's `RENDITION_KEY` and a bare file's
    `LAYOUT_KEY = DATA_LAYOUT_VERSION`), so the default table keeps its name. The token names
    each field in key order, by its value when that is a short lowercase word (`frame`, `incomplete`) and by its
    key otherwise (`columns`, `groupby`, `pivot`), then the first six hex characters of a
    SHA-256 over the fields' sorted JSON, so two renderings that differ in any field, such as two
    pivots on other axes, take two names: `pivot-1a2b3c`, `frame-4d5e6f`. The hash covers the
    fields alone and omits the `versions.RENDER_FORMAT` salt that `rendering_key` adds to a
    frame-layout file's key, so a file's name stays the same when its format changes."""
    if _file_kind(rendering) is not None:
        return None
    shaping = {
        key: value
        for key, value in rendering.items()
        if key not in ("format", "bundle", RENDITION_KEY)
        and not (key == LAYOUT_KEY and value == DATA_LAYOUT_VERSION)
    }
    if not shaping:
        return None
    words = [
        value if isinstance(value, str) and _SHAPE_WORD.fullmatch(value) else key
        for key, value in sorted(shaping.items())
    ]
    canonical = json.dumps(shaping, sort_keys=True, default=str)
    return "-".join([*words, hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:6]])


def stored_artifact_entry(
    location: StoredArtifactLocation,
    *,
    subject_id: str,
    content_version: str,
    enrichment_digest: str | None,
    facts_key: FactsKey | None = None,
) -> ArtifactEntryModel:
    """The manifest entry of one linked artefact location, with its stable download link.
    Building it signs nothing.

    `enrichment_digest` is the serving code index's (`CodeIndex.enrichment_digest`). The entry
    includes it as `enrichment_stamp` when the location is linked under the key it salts
    (`version_store.enriched_rendering_key`), which only a file with party-kind cells read
    under it is (`versions.link_digest`). A file linked under any other key states no
    stamp: the key does not say which index an older file was rendered under.

    `facts_key` is the serving key of the version's move facts: the serving code index's facts
    stamp and the digest of the version's judged inputs (`move_facts.stored_judged`). The
    entry of a file that states move facts (`states_rendered_move_facts`) includes the facts of
    the row stored for its bytes under that key (`manifest_models.facts_row_under`), with the
    key's stamp when a row is stored, facts or none, and the key's `judged` whether or not, so
    an analysis root's read of an entry with no row queues its refill
    (`operations.move_facts_refill`). With no key it includes none."""
    stamped = (
        enrichment_digest is not None
        and carries_party_kind(location.rendering)
        and location.rendering_key == enriched_rendering_key(location.rendering, enrichment_digest)
    )
    states = facts_key is not None and states_rendered_move_facts(location.rendering)
    row = facts_row_under(location.move_facts, facts_key) if states else None
    return ArtifactEntryModel(
        artifact_digest=location.artifact_digest,
        rendering=dict(location.rendering),
        bytes=location.size_bytes,
        media_type=location.media_type,
        # The manifest uses first-sighting time. Retention uses this tier's `stored_at`, and
        # pinning does not reset creation time.
        created_at=location.created_at.isoformat(),
        tier=location.tier,
        url=artifact_download_path(
            subject_id=subject_id,
            content_version=content_version,
            artifact_digest=location.artifact_digest,
        ),
        enrichment_stamp=enrichment_digest if stamped else None,
        move_facts=linked_move_facts(
            row, subject_id=subject_id, artifact_digest=location.artifact_digest
        ),
        move_facts_stamp=facts_key.stamp if facts_key is not None and row is not None else None,
        move_facts_judged=facts_key.judged if facts_key is not None and states else None,
    )


def states_rendered_move_facts(rendering: Mapping[str, object]) -> bool:
    """Whether a file of `rendering`, a linked file's, states move facts: a bare frame-layout
    Parquet file, as `states_move_facts` reads a rendering's options."""
    return (
        rendering.get(LAYOUT_KEY) == FRAME_LAYOUT
        and rendering.get("format") == "parquet"
        and not rendering.get("bundle")
    )


def _data_paths(
    member_sources: Sequence[Sequence[SourceProvenance]], *, format_: str
) -> tuple[str, ...]:
    """Each member's data file path, `data/<slug>.<format>`, slugged from its sources with
    `bundle_naming.member_slugs`, which keeps slugs distinct and clear of the codes table."""
    slugs = member_slugs([_source_names(sources) for sources in member_sources])
    return tuple(f"data/{slug}.{format_}" for slug in slugs)


def _sources_heading(names: Sequence[str], window: tuple[int, int] | None) -> str:
    if not names:
        return "Data"
    start, end = window if window is not None else (None, None)
    return heading(source_names=names, start_year=start, end_year=end)


def _member_provenance(
    *,
    spec_id: str,
    written: WrittenArtifact,
    frame: Table,
    rendering: Rendering,
    data_path: str,
    sources: Sequence[SourceProvenance],
    scan: TableScan,
    code_index: CodeIndex | None,
    description: str | None,
    composites: tuple[CompositeNote, ...],
) -> MemberProvenance:
    """One bundle member, titled by its sources and years, with each column documented from
    `scan`, naming the `composites` its rows include."""
    entry = BundleArtifactEntry(
        path=data_path,
        bytes=written.size_bytes,
        digest=written.digest,
        media_type=written.media_type,
        table_schema=table_schema_for(frame, rendering=rendering),
    )
    code_system_names = (
        {name: declaration.plain_name for name, declaration in code_index.declarations.items()}
        if code_index is not None
        else {}
    )
    return MemberProvenance(
        spec_id=spec_id,
        title=_sources_heading(_source_names(sources), year_window((scan,))),
        artifact=entry,
        sources=tuple(sources),
        columns=column_docs(scan, code_system_names=code_system_names, rendering=rendering),
        description=description,
        composites=composites,
    )


@dataclass(frozen=True)
class _TotalsFile:
    """A bundle's second CSV data file, with the total rows (`_TotalRows`): its path, the
    written file, its scan and the first table written, which types its schema."""

    path: str
    written: WrittenArtifact
    scan: TableScan
    frame: Table


def _totals_path(data_path: str) -> str:
    """The totals file beside `data_path`: `data/<slug>-totals.<format>`."""
    stem, extension = data_path.rsplit(".", 1)
    return f"{stem}-totals.{extension}"


def _write_data(
    chunks: Iterable[Table],
    *,
    options: MintOptions,
    rendering: Rendering,
    sink: Sink,
    totals: Callable[[], Iterable[Table]] | None,
    observe: Callable[[pa.Table], None] | None = None,
) -> WrittenArtifact:
    """Writes one data file in `options.format` with its writer in `_FORMAT_WRITERS`, the one
    dispatch. An XLSX file writes `totals`, called once its data sheet is written, on its second
    sheet (`formats.write_excel`). A Parquet file calls `observe` with each row group's Arrow
    table (`formats.write_parquet`). The CSV writer takes neither."""
    extras: dict[str, object] = {}
    if options.format == "xlsx":
        extras["totals"] = totals
    elif options.format == "parquet":
        extras["observe"] = observe
    return _FORMAT_WRITERS[options.format](chunks, rendering=rendering, sink=sink, **extras)


def _write_totals_entry(
    zf: zipfile.ZipFile,
    totals: _TotalRows,
    *,
    data_path: str,
    rendering: Rendering,
    scan: TableScan,
) -> _TotalsFile | None:
    """Writes the total rows as the CSV entry `_totals_path(data_path)` of `zf`, scanned by
    `scan`. `None`, writing nothing, when no row is a total."""
    if totals.first is None:
        return None
    path = _totals_path(data_path)
    with zf.open(
        zipfile.ZipInfo(path, date_time=_ZIP_FIXED_DATE_TIME), mode="w", force_zip64=True
    ) as entry:
        written = write_csv(scan.observe(totals.tables()), rendering=rendering, sink=entry)
    return _TotalsFile(path=path, written=written, scan=scan, frame=totals.first)


_OBSERVATION_DESCRIPTION = "One row per observation."


def _members(
    *,
    spec_id: str,
    written: WrittenArtifact,
    frame: Table,
    rendering: Rendering,
    data_path: str,
    sources: Sequence[SourceProvenance],
    scan: TableScan,
    options: MintOptions,
    code_index: CodeIndex | None,
    totals: _TotalRows | None,
    totals_file: _TotalsFile | None,
    composites: tuple[CompositeNote, ...] = (),
) -> tuple[MemberProvenance, ...]:
    """The bundle's members: the data file, then the totals file when the total rows are
    written as one (`_write_totals_entry`). Each description indicates where the total rows are,
    and the data file's says when it has no row because every row is a total. An XLSX file
    has both sheets, so when its data sheet has no row the totals sheet's first table
    types its schema."""
    if (
        options.format == "xlsx"
        and not frame.rows
        and totals is not None
        and totals.first is not None
    ):
        frame = totals.first
    main = _member_provenance(
        spec_id=spec_id,
        written=written,
        frame=frame,
        rendering=rendering,
        data_path=data_path,
        sources=sources,
        scan=scan,
        code_index=code_index,
        description=_data_description(
            options,
            scan=scan,
            totals=totals,
            totals_path=totals_file.path if totals_file is not None else None,
        ),
        composites=composites,
    )
    if totals_file is None:
        return (main,)
    return (
        main,
        _member_provenance(
            spec_id=spec_id,
            written=totals_file.written,
            frame=totals_file.frame,
            rendering=rendering,
            data_path=totals_file.path,
            sources=sources,
            scan=totals_file.scan,
            code_index=code_index,
            description=(
                "One row per observation of a total, a party that holds other parties' "
                "figures, such as a regional total. Adding these rows to those of "
                f"{data_path} counts those figures twice."
            ),
            composites=composites,
        ),
    )


def _data_description(
    options: MintOptions, *, scan: TableScan, totals: _TotalRows | None, totals_path: str | None
) -> str | None:
    """What one row of the data file has, `None` for a pivot, which spreads observations
    across columns. With total rows set apart, it names where they are: `totals_path` for a
    CSV, the second sheet for an XLSX, whose `scan` covers both sheets."""
    if options.pivot is not None:
        return None
    if totals is None or not totals.rows:
        return _OBSERVATION_DESCRIPTION
    if totals_path is not None:
        if not scan.rows:
            return f"No rows: every observation is of a total, and the totals are in {totals_path}."
        return (
            "One row per observation of a party or a residual. The rows of totals are in "
            f"{totals_path}."
        )
    if scan.rows == totals.rows:
        return (
            f"No rows on the sheet {DATA_SHEET_TITLE}: every observation is of a total, and the "
            f"totals are on the sheet {TOTALS_SHEET_TITLE}."
        )
    return (
        f"One row per observation of a party or a residual, on the sheet {DATA_SHEET_TITLE}. "
        f"The rows of totals are on the sheet {TOTALS_SHEET_TITLE}."
    )


def _table_scan(
    role_columns: Sequence[str], *, options: MintOptions, code_index: CodeIndex | None
) -> TableScan:
    """A scan of one data file written under `options`, told the pivot that shaped it and the
    axis code columns the file can have, each code taking its code system's plain name as its
    kind: `<code_system>` in long output and `stat_var_<code_system>` in pivot output."""
    pivot = options.pivot
    axis_kinds: dict[str, str] = {}
    if code_index is not None:
        for name, declaration in code_index.declarations.items():
            column = name if pivot is None else axis_source_column(name)
            axis_kinds[column] = declaration.plain_name
    return TableScan(
        role_columns=role_columns,
        axis_kinds=axis_kinds,
        pivot_index=pivot.index if pivot is not None else None,
        pivot_columns=pivot.columns if pivot is not None else None,
    )


def _refuse_composite_without_index(
    provenance_refs: Sequence[str], *, code_index: CodeIndex | None
) -> None:
    """Raise `MaterialisationUsageError` when `provenance_refs` name a declared composite
    (`dfo_data_tools.indexes.code_index.model.composites.DECLARED_COMPOSITES`) and there is no `dfo_data_tools.indexes.code_index` to name and
    describe it from."""
    if code_index is not None:
        return
    composites = sorted({ref for ref in provenance_refs if ref in DECLARED_COMPOSITES})
    if composites:
        raise MaterialisationUsageError(
            f"a render of the composites {composites!r} needs the code index to name them"
        )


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


def _codes(
    scans: Sequence[TableScan],
    *,
    citations: Mapping[str, CitationSource],
    family: tuple[str, str] | None,
    code_index: CodeIndex | None,
    reads: _RenderReads,
) -> BundleCodes:
    """The codes table of the scanned files. Cited sources take their cited names, a collapsed
    family's `(ref, label)` takes its label, and an axis code, in a cell or a pivot heading,
    takes its `dfo_data_tools.indexes.code_index` label, the name a long file's `<code_system>_label` cell has. The
    graph identifies every other code through the
    render's `reads`, so the read shares the render's deadline and makes none after a failed
    name read."""
    known = _known_labels(citations, family, code_index=code_index)
    if code_index is not None:
        for scan in scans:
            codes = [code for column in scan.axis_kinds for code in scan.codes(column)]
            if scan.pivot_columns in scan.axis_kinds and scan.heading_kind is not None:
                codes.extend(scan.headings)
            for code in codes:
                if (row := code_index.code_by_dcid(code)) is not None:
                    known[code] = row.label
    return bundle_codes(scans, known_labels=known, lookup=reads.lookup)


def _family(
    stat_var_ref: str | None, *, subject_id: str, subject_label: str | None
) -> tuple[str, str] | None:
    """The `(ref, label)` of `stat_var_ref`, the ref a collapse writes in `stat_var`, when it is
    the summed family's ref, `None` when it is absent or a member's ref, or without a label."""
    if stat_var_ref is None or subject_label is None:
        return None
    if stat_var_ref != f"{_STAT_VAR_REF_PREFIX}{subject_id}":
        return None
    return stat_var_ref, subject_label


def _rebuild_request(spec: Mapping[str, object], options: MintOptions) -> dict[str, object]:
    """The `POST /api/datasets` body that mints a standalone definition again: its `spec_id`
    with the canonical definition, and these options."""
    return {
        "schema_version": 1,
        "input": {"kind": "spec_id", "spec_id": spec.get("spec_id"), "definition": dict(spec)},
        "options": options.model_dump(mode="json", exclude_none=True),
    }


def _site_replayable(spec: Mapping[str, object]) -> bool:
    """Whether the website can open `spec`: its identity is a described arm, the only arm
    Search's `dataset_resubmit` replays."""
    return pinned_member_ref(cast("Mapping[str, object]", spec.get("identity", {}))) is None


def _bundle_context(
    *,
    spec: Mapping[str, object],
    content_version: str,
    members: Sequence[MemberProvenance],
    scans: Sequence[TableScan],
    codes: Sequence[CodeEntry],
    options: MintOptions,
    prepared_at: datetime,
    site: PublicSiteSettings,
) -> BundleContext:
    """The bundle context of one version: headed and named by its distinct sources and years,
    summarised from `scans`, and linked under the public site. The website link (when
    `site.site_dataset_links` is on) goes only to a definition with a described identity: the
    website replays the identity through Search's `dataset_resubmit`, which refuses the pinned
    arm (`kind: "stat_var"`) that `statvar_set` mints."""
    subject_id = str(spec.get("spec_id"))
    names = _source_names([source for member in members for source in member.sources])
    origin = site.public_site_url
    site_link = (
        f"{origin}/data?{urlencode({'spec': subject_id, 'v': content_version})}"
        if site.site_dataset_links and _site_replayable(spec)
        else None
    )
    return BundleContext(
        heading=_sources_heading(names, year_window(scans)),
        summary=summary_line(scans, codes=codes),
        slug=sources_slug(names),
        version=content_version,
        prepared_at=prepared_at,
        site_url=origin,
        links=BundleLinks(
            version=f"{origin}/api/datasets/{subject_id}/{content_version}",
            latest=f"{origin}/api/datasets/{subject_id}",
            site=site_link,
        ),
        rebuild_request=_rebuild_request(spec, options),
    )


def _store_artifact(
    *,
    data: bytes,
    media_type: str,
    rendering: Mapping[str, object],
    subject_id: str,
    content_version: str,
    artifact_store: ArtifactStore,
    phase_name: str,
) -> ArtifactEntryModel:
    """Store `data` as a working-tier artefact, timing the write under `phase_name`."""
    with phase(phase_name):
        try:
            stored = artifact_store.put(data, tier=Tier.working)
        except ArtifactRecordConflictError as exc:
            # `ArtifactRecordConflictError` has typed subject/version fields. This call has both
            # values, which the mint classifier reads for its reconciliation log.
            exc.subject_id = subject_id
            exc.content_version = content_version
            raise
    return _commit_stored(
        stored,
        media_type=media_type,
        rendering=rendering,
        subject_id=subject_id,
        content_version=content_version,
    )


def _commit_stored(
    stored: StoredArtifact,
    *,
    media_type: str,
    rendering: Mapping[str, object],
    subject_id: str,
    content_version: str,
) -> ArtifactEntryModel:
    """Builds the `ArtifactEntryModel` of a committed `put` or `open_put` result, with its
    stable download link. Streaming writes pass the committed sink result directly, avoiding a
    whole-artefact buffer."""
    return ArtifactEntryModel(
        artifact_digest=stored.digest,
        rendering=dict(rendering),
        bytes=stored.size_bytes,
        media_type=media_type,
        created_at=datetime.now(UTC).isoformat(),
        tier="working",
        url=artifact_download_path(
            subject_id=subject_id,
            content_version=content_version,
            artifact_digest=stored.digest,
        ),
    )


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


def _axis_labels(code_index: CodeIndex | None) -> dict[str, dict[str, str]]:
    """Each declared code system's `{code dcid: label}`, the lookup a long output's axis label
    columns read (`dfo_data_tools.materialise.output.projection.plan_long_projection`)."""
    if code_index is None:
        return {}
    labels: dict[str, dict[str, str]] = {code_system: {} for code_system in code_index.declarations}
    for row in code_index.codes:
        if (by_dcid := labels.get(row.code_system)) is not None:
            by_dcid[row.dcid] = row.label
    return labels


def _native_price_basis(
    code_index: CodeIndex | None,
    *,
    resolved_stat_var_refs: Sequence[str],
    shape_qualifier: str | None,
) -> Callable[[object], PriceBasis | None]:
    """The price basis of a native currency unit on a row, from the row's `stat_var`: the
    `measurementQualifier` the code index records for that `StatVar` (`PRICES_BY_QUALIFIER`).
    A summed family ref takes the basis every resolved `StatVar` shares, when the index knows
    them all and they agree. Any other row takes `shape_qualifier`, the identity shape's
    `measurementQualifier`, which every member shares. The code index has the CRS statistical variables
    only, so an observation group from another source gets its basis from the shape."""
    shape_basis = PRICES_BY_QUALIFIER.get(shape_qualifier) if shape_qualifier else None
    if code_index is None:
        return lambda _stat_var: shape_basis
    by_bare = {ref.removeprefix(_STAT_VAR_REF_PREFIX): ref for ref in resolved_stat_var_refs}
    by_ref: dict[object, PriceBasis | None] = {
        by_bare[row.dcid]: PRICES_BY_QUALIFIER.get(row.measurement_qualifier or "")
        for row in code_index.statvars
        if row.dcid in by_bare
    }
    bases = set(by_ref.values())
    shared = next(iter(bases)) if len(bases) == 1 and len(by_ref) == len(by_bare) else shape_basis
    return lambda stat_var: by_ref.get(stat_var, shared)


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


_TOTALS_SPOOL_MEMORY_BYTES = 16 * 1024 * 1024
"""Total rows held in memory before `_TotalRows` moves them to a temporary file."""

_TOTALS_FORMATS = frozenset(("csv", "xlsx"))
"""The formats whose long output keeps total rows out of its main table."""


class _TotalRows:
    """The total rows a long CSV or XLSX render keeps out of its main table
    (`dfo_data_tools.materialise.output.projection.split_totals`): the rows where one of `roles` has a party of
    kind `total`, its `<role>_kind` cell reading `total` or `whole total`. Parties and
    residuals stay in the main table.
    `roles` are the roles that can have a total
    (`dfo_apis.datasets.frames.output_options.movable_totals_roles`), the ones the options document's
    `long_layout_totals` names, read from the definition before the first chunk, since the
    layout streams.

    With `keep` set the rows are spooled, one pickled table per chunk, in memory up to
    `_TOTALS_SPOOL_MEMORY_BYTES` and in a temporary file beyond it, so they wait out the main
    table without storing a large share of the data in memory. A bare CSV has no place for
    them and keeps none. `rows` counts the rows set apart either way, and `first` has the
    first non-empty table kept, which types the totals file's schema."""

    def __init__(self, *, roles: Sequence[str], keep: bool) -> None:
        self.roles = tuple(roles)
        self.rows = 0
        self.first: Table | None = None
        # The spool outlives this call: `render_and_store` closes it once the bundle is written.
        self._spool = (
            tempfile.SpooledTemporaryFile(max_size=_TOTALS_SPOOL_MEMORY_BYTES)  # noqa: SIM115
            if keep
            else None
        )

    @classmethod
    def for_render(
        cls,
        options: MintOptions,
        *,
        identity: object,
        entity_columns: Sequence[str],
        parties: Mapping[str, PartyRow],
        datasets: Collection[str],
    ) -> _TotalRows | None:
        """The total rows of a render under `options`, or `None` for a format outside
        `_TOTALS_FORMATS`, a pivot, or a definition with no role that can have a total, read
        over the code index's `parties` and the provenances the definition read, `datasets`."""
        if options.format not in _TOTALS_FORMATS or options.pivot is not None:
            return None
        if not isinstance(identity, Mapping):
            return None
        roles = movable_totals_roles(
            cast("Mapping[str, object]", identity),
            entity_columns,
            parties=parties,
            datasets=datasets,
        )
        if not roles:
            return None
        return cls(roles=roles, keep=options.bundle or options.format == "xlsx")

    def add(self, table: Table) -> None:
        if not table.rows:
            return
        self.rows += len(table.rows)
        if self._spool is None:
            return
        if self.first is None:
            self.first = table
        pickle.dump(table, self._spool, protocol=pickle.HIGHEST_PROTOCOL)

    def tables(self) -> Iterator[Table]:
        """The kept tables in the order they were added."""
        if self._spool is None:
            return
        self._spool.seek(0)
        while True:
            try:
                yield pickle.load(self._spool)
            except EOFError:
                return

    def close(self) -> None:
        if self._spool is not None:
            self._spool.close()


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


def _frame_composite(
    code_index: CodeIndex, provenance_refs: Sequence[str]
) -> CompositeDeclaration | None:
    """The declared composite a frame's rows include as their one provenance, or `None` for a
    frame of a dataset or of several provenances."""
    distinct = set(provenance_refs)
    return code_index.composite(next(iter(distinct))) if len(distinct) == 1 else None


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


def requests_default_enrichment_alone(
    columns: Sequence[str] | None, *, roles: Sequence[str], entity_columns: Sequence[str]
) -> bool:
    """Whether a frame-layout file of the roles `entity_columns` requested with `columns` has
    the frame and part of the default enrichment of `roles` alone: `columns` parse, as the
    render parses them (`parse_column_tokens`), to no selection and to enrichment requests the
    default enrichment's tokens parse to, so a token qualifying a role
    (`financingRecipient_party_kind`) counts as the bare one it is part of."""
    if not columns:
        return True

    def parsed(tokens: Sequence[str]) -> ParsedColumns:
        return parse_column_tokens(
            tokens,
            table_columns=derive_columns(tuple(entity_columns)),
            entity_columns=entity_columns,
            supported_fields=SUPPORTED_ENRICHMENTS,
        )

    try:
        requested = parsed(columns)
        default = parsed(with_default_enrichment(None, roles=roles) or ())
    except ColumnUnknownError:
        return False
    return not requested.select and set(requested.enrichments) <= set(default.enrichments)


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


def _monotonic() -> float:
    return time.monotonic()


def move_facts_deadline(deadline: float | None, *, subject_id: str) -> float | None:
    """When the move facts of a render of `subject_id` must end, read once its file is
    written: the earlier of `deadline` less `_MOVE_FACTS_MARGIN_S` and `_MOVE_FACTS_BUDGET_S`
    from now. `None`, which skips the facts and logs `MOVE_FACTS_SKIPPED_MARKER`, when less
    than the margin is left."""
    now = _monotonic()
    if deadline is not None and deadline - now < _MOVE_FACTS_MARGIN_S:
        logger.info(
            "%s subject_id=%s left_s=%.2f",
            MOVE_FACTS_SKIPPED_MARKER,
            subject_id,
            deadline - now,
        )
        return None
    budget = now + _MOVE_FACTS_BUDGET_S
    return budget if deadline is None else min(deadline - _MOVE_FACTS_MARGIN_S, budget)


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


def _reshape_stream(
    frame_chunks: Iterable[Frame],
    *,
    options: MintOptions,
    entity_columns: Sequence[str],
    pivot_max_output_cells: int,
    fold_max_rows: int,
    frame_rows: int | None,
    code_index: CodeIndex | None,
    resolved_stat_var_refs: Sequence[str],
    provenance_refs: Sequence[str],
    subject_id: str,
    shape_qualifier: str | None,
    name_reads: _RenderReads,
    grain: str | None,
    totals: _TotalRows | None,
    output_profile: OutputProfile | None = None,
    decoded: bool = False,
    member_coverage: MemberCoverage | None = None,
    applied_window: Mapping[str, object] | None = None,
) -> _StreamedRender:
    """Reslices chunks, then dispatches the frame through one of four paths:

    - Plain decode, selection, and enrichment stream each reshaped chunk to the writer.
    - A collapsing groupby folds `stat_var` across chunks, then writes the reduced table.
    - A bare pivot folds output within its width and cell caps.
    - A no-op groupby streams per chunk and checks its refusal after the writer drains.

    Groupby and pivot folds bound output size. Other paths retain chunk-sized row data. A frame
    a collapse already decoded (`decoded`, with no `groupby`) takes the plain or the bare pivot
    path with no decode. A collapsing groupby refuses a frame past `fold_max_rows`: before it
    folds when `frame_rows`, the frame's row count, is given, and otherwise as it reads the
    frame (`_within_fold_ceiling`).
    """
    frame_chunks_iter = iter(_reslice_chunks(frame_chunks))
    first_chunk = next(frame_chunks_iter, None)
    rest_of_frame_chunks = (
        itertools.chain((first_chunk,), frame_chunks_iter) if first_chunk is not None else iter(())
    )

    if not _reshape_needs_whole_table(options):
        return _reshape_stream_plain(
            rest_of_frame_chunks,
            options=options,
            entity_columns=entity_columns,
            pivot_max_output_cells=pivot_max_output_cells,
            code_index=code_index,
            resolved_stat_var_refs=resolved_stat_var_refs,
            provenance_refs=provenance_refs,
            shape_qualifier=shape_qualifier,
            name_reads=name_reads,
            grain=grain,
            totals=totals,
            decoded=decoded,
        )

    will_stream_groupby_collapse, probe_decode_plan = (
        _probe_groupby_collapse(
            first_chunk,
            options=options,
            code_index=code_index,
            resolved_stat_var_refs=resolved_stat_var_refs,
            provenance_refs=provenance_refs,
        )
        if first_chunk is not None
        else (False, None)
    )
    probe_decoded_code_systems = _decoded_code_systems(probe_decode_plan)

    if will_stream_groupby_collapse and first_chunk is not None:
        if frame_rows is not None:
            refuse_past_fold_ceiling(frame_rows, cap=fold_max_rows)
        # `_reshape` recomputes this decision from the same inputs. A chained pivot runs on the
        # reduced output groups.
        result = _reshape(
            first_chunk,
            options=options,
            entity_columns=entity_columns,
            reads=name_reads,
            pivot_max_output_cells=pivot_max_output_cells,
            code_index=code_index,
            resolved_stat_var_refs=resolved_stat_var_refs,
            provenance_refs=provenance_refs,
            subject_id=subject_id,
            frame_chunks=_within_fold_ceiling(rest_of_frame_chunks, cap=fold_max_rows),
            member_coverage=member_coverage,
            applied_window=applied_window,
        )
        if options.pivot is not None:
            return _StreamedRender(
                chunks_for_writer=(result.table,),
                collapse=result.collapse,
                finish=lambda: (result.table, result.warnings),
            )
        # The collapse frame keeps its grammar columns. Only the written table is projected.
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
        collapsed = layout.apply(result.table)
        collapsed_warnings = layout.warnings(result.warnings)
        return _StreamedRender(
            chunks_for_writer=(collapsed,),
            collapse=result.collapse,
            finish=lambda: (collapsed, collapsed_warnings),
            names_complete=layout.names_complete,
        )

    if first_chunk is not None and options.pivot is not None and not will_stream_groupby_collapse:
        # Stream bare pivots and pivots after a no-op groupby. The fold checks that groupby families
        # with multiple contributors include a summable axis.
        result = _stream_bare_pivot(
            rest_of_frame_chunks,
            options=options,
            entity_columns=entity_columns,
            reads=name_reads,
            pivot_max_output_cells=pivot_max_output_cells,
            code_index=code_index,
            resolved_stat_var_refs=resolved_stat_var_refs,
            provenance_refs=provenance_refs,
            subject_id=subject_id,
            output_profile=output_profile,
            decoded=decoded,
        )
        return _StreamedRender(
            chunks_for_writer=(result.table,),
            collapse=result.collapse,
            finish=lambda: (result.table, result.warnings),
        )

    if options.groupby is not None and code_index is not None:
        refuse_unknown_by_axes(by=options.groupby.by, declarations=code_index.declarations)
    passthrough_options = (
        options.model_copy(update={"groupby": None}) if options.groupby is not None else options
    )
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
    distinct_dcids: set[str] = set()
    stat_var_pos: list[int] = []

    def _projected_chunks() -> Iterator[Table]:
        for raw_chunk in rest_of_frame_chunks:
            if options.groupby is not None and code_index is not None:
                if not stat_var_pos and _STAT_VAR_COLUMN in raw_chunk.columns:
                    stat_var_pos.append(raw_chunk.columns.index(_STAT_VAR_COLUMN))
                if stat_var_pos:
                    pos = stat_var_pos[0]
                    for row in raw_chunk.rows:
                        cell = row[pos]
                        if isinstance(cell, str):
                            distinct_dcids.add(cell)
            chunk_result = _reshape(
                raw_chunk,
                options=passthrough_options,
                entity_columns=entity_columns,
                reads=name_reads,
                pivot_max_output_cells=pivot_max_output_cells,
                code_index=code_index,
                resolved_stat_var_refs=resolved_stat_var_refs,
                provenance_refs=provenance_refs,
            )
            collected_warnings.extend(chunk_result.warnings)
            if not first_warning_order:
                first_warning_order.append(chunk_result.warning_order)
            yield layout.apply(chunk_result.table)

    def _groupby_passthrough_chunks() -> Iterator[Table]:
        for chunk in _nonempty_chunks(_projected_chunks()):
            if not first_reshaped_chunk:
                first_reshaped_chunk.append(chunk)
            yield chunk

    def _finish() -> tuple[Table, tuple[MaterialisationWarning, ...]]:
        if options.groupby is not None and code_index is not None:
            refuse_no_summable_axis(
                by=options.groupby.by,
                decoded_code_systems=probe_decoded_code_systems,
                declarations=code_index.declarations,
                contributors=len(distinct_dcids),
            )
        assert first_reshaped_chunk, (
            "render_and_store requires frame_chunks to yield at least one chunk"
        )
        merged = _merge_enrichment_warnings(collected_warnings, order=first_warning_order[0])
        return first_reshaped_chunk[0], layout.warnings(merged)

    return _StreamedRender(
        chunks_for_writer=_groupby_passthrough_chunks(),
        collapse=None,
        finish=_finish,
        names_complete=layout.names_complete,
    )


@dataclass(frozen=True)
class RenderedDefinition:
    """The `render_and_store` result. `collapse` is set for a groupby collapse to a frame.
    `derived` is set when the artefact belongs to a separate version (`DerivedVersion`), and
    `dfo_apis.datasets.serving.reads.serve` and `dfo_apis.datasets.serving.reads.frame_rendering` use it to write that version's canonical
    frame, statistics and version record.
    `labels_complete` is `False` when a bundle's code label read
    (`BundleCodes.label_read_complete`) or a long output's name read failed, and the caller
    then links the artefact as incomplete (`incomplete_rendering`)."""

    artifact: ArtifactEntryModel
    warnings: tuple[MaterialisationWarning, ...]
    collapse: GroupbyCollapseRendering | None
    labels_complete: bool = True
    derived: DerivedVersion | None = None


def render_and_store(
    *,
    frame_chunks: Callable[[], Iterator[Frame]],
    options: MintOptions,
    spec: dict[str, object],
    provenance_refs: list[str],
    citations: Mapping[str, CitationSource],
    reproducing_call: ReproducingCall | None,
    content_version: str,
    prepared_at: datetime,
    site: PublicSiteSettings,
    artifact_store: ArtifactStore,
    entity_columns: Sequence[str],
    enrichment: EnrichmentLookup | None,
    pivot_max_output_cells: int,
    groupby_fold_max_rows: int,
    code_index: CodeIndex | None = None,
    resolved_stat_var_refs: Sequence[str],
    output_profile: OutputProfile | None = None,
    frame_rows: int | None = None,
    deadline: float | None = None,
    base_frame_sha256: Callable[[], str | None] | None = None,
    frame_mode: FrameMode = FrameMode.RAW,
    citation_refs: Sequence[str] | None = None,
    recorded_cut: PartyTotalsCut | None = None,
    partial_years: Collection[int] | None = None,
    stated_five_tuples: Mapping[str, FiveTuple] | None = None,
    version_roles: Sequence[str] | None = None,
    facts_sum_priced: bool = False,
    move_facts: bool = True,
    member_coverage: MemberCoverage | None = None,
    applied_window: Mapping[str, object] | None = None,
    facts_stamp: str | None,
) -> RenderedDefinition:
    """Renders one definition to a stored artefact and returns its reshape warnings.
    `frame_chunks` returns a fresh pass over the materialised frame's `Frame` chunks in order. Long
    output reads the frame's period grain first (`_frame_period_grain`), which types every
    `time_period` cell of the file alike, and every render reads one pass to write.

    A bundle is built from the version's facts: `citations` (the version's
    `CitationModel.sources_by_ref()`, with empty documentation and licence fields filled by
    `dfo_apis.datasets.versions.manifests.manifest.healed_citation`) names and documents each source, and `prepared_at`
    is the version's first-mint instant. Its data file is `data/<sources slug>.<format>`, its
    columns are documented and its codes listed from the rows the writer streams, and the codes
    are named by one batched graph read through `enrichment`. Every graph name read of the
    render shares `deadline`, and a failed read stops the rest (`_RenderReads`). `enrichment`
    is `None` for a render that reads no name, which raises should it try. A fresh render of one
    version therefore matches the artefact linked for it while the sources' documentation and
    the graph's code names are unchanged. `site` supplies the origin of every link.

    Decode, selection, and enrichment stream one chunk at a time. Enrichment warnings merge into
    one count per column. Groupby folds across chunks. Pivot folds to bounded output. No-op groupby
    also streams, so wide results can exceed 1,000,000 rows. The raw-fetch guard allows 1.5 times
    the coverage estimate. A groupby that sums the frame refuses `over_ceiling` (`rows`) when the
    frame has more than `groupby_fold_max_rows` rows, since its fold contains codes for every
    row. The refusal comes before the fold whenever the frame's rows are known first
    (`_known_frame_rows`): a cut's count, a Parquet frame's footer, or `frame_rows`, the
    caller's count of the frame stored in `frame_chunks`.

    `dfo_data_tools.indexes.code_index` controls decoding and gives the party rows (`CodeIndex.parties`) that every
    party cell, cut of totals and split of totals reads. A render without one reads no party
    row. The artefact includes its `enrichment_digest` as `enrichment_stamp` when it includes
    party-kind cells (`versions.enrichment_stamp`, over the role columns of the frame it
    renders). `resolved_stat_var_refs` and `provenance_refs`
    support groupby population and source checks: `provenance_refs` are the provenances the
    frame's rows include. `member_coverage` names the member provenance filing each observation group and
    the years each covers (`groupby.MemberCoverage`), which a sum over a dataset of reporting
    organisations reads an absent member by. Without it such a sum reads every absent member
    unknown. `facts_stamp` is the facts stamp the caller serves, which the file's move facts are
    keyed by (`move_facts.facts_stamp`), `None` for a render with no `dfo_data_tools.indexes.code_index`, which reads
    none. `citation_refs` are the sources the bundle names and the datasets whose
    totals the file splits out, `provenance_refs` when `None`. A composite's rows include its
    provenance and its citation identifies its component tables
    (`dfo_apis.datasets.versions.manifests.manifest.source_refs_of`). A collapse frame mints its version,
    which its artefact uses. Every other artefact uses `content_version`. `serve` writes
    version records.

    A collapse frame that is the base frame is the base version, so its collapse includes
    `content_version`. The frames are compared by hash. `base_frame_sha256` gives the hash of
    the frame stored in `frame_chunks` (`stored_frame_sha256`), given when that frame is read back
    from the store, whose version may include a token of an earlier frame grammar. It is called
    only for a collapse of as many rows as `frame_rows` counts, so a collapse that changes the
    row count, or a render that refuses before its collapse, hashes no stored frame.
    Without it `content_version` is the token minted from `frame_chunks`, which equals the
    collapse's exactly when the frames are equal.
    The family ref a summed collapse writes in `stat_var` is labelled with
    `dfo_data_tools.indexes.code_index.views.labels.family_label` over `spec`'s identity.

    `options.without_party_totals` cuts the group totals of the open party roles of `spec`'s
    identity out of the frame before any reshape (`dfo_apis.datasets.frames.party_totals`), reading the
    kinds from the code index's party rows. A cut that leaves rows out renders from the cut frame,
    which is a separate version, so the artefact and any collapse of it belong to a version
    minted from their frame (`RenderedDefinition.derived`). A cut that leaves nothing out
    renders the frame as it is. `recorded_cut` is the cut a derived version's trace records
    (`recorded_rendering.recorded_party_cut`), which a render of that version from its base
    frame replays in place of deriving the cut afresh, so the cut frame hashes to the version
    its mint recorded.

    `frame_mode` says which frame `frame_chunks` stores for the version (`FrameMode`). A derived
    version's stored frame is not cut again, and a summed one is not collapsed again either
    and mints no version. `options` keep the version's minting options, so they still name the
    rendering, the reproducing call and the bundle's description, and a collapse's family ref
    keeps its label.

    A composite's rows are named and described from its declaration over the code index
    (`dfo_data_tools.materialise.download.bundle_sources.composite_notes`), so a render of a frame whose rows include a
    declared composite raises `MaterialisationUsageError` without `dfo_data_tools.indexes.code_index`, which would
    write its bundle with no word of the composite.

    A bare frame-layout Parquet file rendered with `dfo_data_tools.indexes.code_index`, a `groupby` sum's included,
    includes the move facts of the frame an analysis root reads of it
    (`dfo_apis.datasets.frames.move_facts.MoveFactsTap`, `ArtifactEntryModel.move_facts`), read from the
    row groups its writer writes with the default enrichment the file lacks read for their
    cells through the render's reads (`with_root_enrichment`). That enrichment is the one of
    `version_roles`, the roles of the version's coverage (`default_enrichment.coverage_roles`),
    which a root that leaves its columns to the default is read with
    (`analysis_roots.record_options`), and of `entity_columns` when `None`. A file of a raw
    or cut frame with no `groupby` and several statistical variables describes the summed read such a root makes
    when it sums, once its checks pass over a fresh pass of `frame_chunks`
    (`check_summed_read`), which builds none of the read's output, when `facts_sum_priced` says
    the caller's reservation has that read's fold (`pricing.render_with_facts`). Otherwise
    the file defers its facts to the worker's refill. The facts are read by
    `move_facts_deadline(deadline)`, and skipped when it gives none. `partial_years` are the
    years the frame serves partly reported or projected (`move_facts.served_partial_years`),
    where its complete periods stop, `None` when the version states none.
    `stated_five_tuples` are the `statType` and `measurementDenominator` arcs the version's
    trace states for its statistical variables (`dfo_data_tools.materialise.vocabulary.trace.stated_five_tuples`), which its
    additivity reads beside the code index. `move_facts` false reads no move facts, for a
    rendering no link keeps (`current.render_unstored`).

    Raises:
        ValueError: `dfo_data_tools.indexes.code_index` is given with no `facts_stamp`.
    """
    if code_index is not None and facts_stamp is None:
        raise ValueError("a render under a code index needs the facts_stamp its caller serves")
    check_options_supported(options, code_index=code_index)
    _refuse_composite_without_index(provenance_refs, code_index=code_index)
    parties = code_index.parties if code_index is not None else {}
    cited_refs = list(citation_refs) if citation_refs is not None else provenance_refs
    subject_id = str(spec.get("spec_id"))
    identity = spec.get("identity")
    party_cut = (
        (
            recorded_cut
            if recorded_cut is not None
            else cut_party_totals(
                frame_chunks,
                roles=open_party_roles(identity, entity_columns),
                parties=parties,
            )
        )
        if options.without_party_totals and frame_mode is FrameMode.RAW
        else None
    )
    cut = (
        cut_frame(frame_chunks, party_cut, role_columns=entity_columns)
        if party_cut is not None and party_cut.left_out
        else None
    )
    if cut is not None:
        frame_chunks = cut.frame_chunks
    subject_label = (
        family_label(
            cast("Mapping[str, object]", identity),
            index=code_index,
            measure_index=get_measure_index(),
        )
        if code_index is not None and isinstance(identity, Mapping)
        else None
    )
    name_reads = _RenderReads.for_render(
        enrichment=enrichment,
        parties=parties,
        code_index=code_index,
        citations=citations,
        family=(
            (f"{_STAT_VAR_REF_PREFIX}{subject_id}", subject_label)
            if subject_label is not None
            else None
        ),
        deadline=deadline,
    )
    totals = _TotalRows.for_render(
        options,
        identity=identity,
        entity_columns=entity_columns,
        parties=parties,
        datasets=cited_refs,
    )
    with phase("render"):
        rendering = Rendering(column_types=_COLUMN_TYPES)
        long_output = options.pivot is None and options.layout is None
        grain = _frame_period_grain(frame_chunks) if long_output else None
        streamed = _reshape_stream(
            frame_chunks(),
            options=(
                options.model_copy(update={"groupby": None})
                if frame_mode is FrameMode.SUMMED
                else options
            ),
            entity_columns=entity_columns,
            pivot_max_output_cells=pivot_max_output_cells,
            fold_max_rows=groupby_fold_max_rows,
            frame_rows=_known_frame_rows(frame_chunks, stated=frame_rows, cut=cut),
            code_index=code_index,
            resolved_stat_var_refs=resolved_stat_var_refs,
            provenance_refs=provenance_refs,
            subject_id=subject_id,
            shape_qualifier=(
                shape_measurement_qualifier(cast("Mapping[str, object]", identity))
                if isinstance(identity, Mapping)
                else None
            ),
            name_reads=name_reads,
            grain=grain,
            totals=totals,
            output_profile=output_profile,
            # A summed frame's collapse decoded its codes.
            decoded=frame_mode is FrameMode.SUMMED and options.groupby is not None,
            member_coverage=member_coverage,
            applied_window=applied_window,
        )
        chunks_for_writer = streamed.chunks_for_writer
        stated_rows = _known_frame_rows(frame_chunks, stated=frame_rows, cut=cut)

        tap = (
            move_facts_tap(
                options=options,
                frame_chunks=frame_chunks,
                frame_rows=stated_rows,
                frame_mode=frame_mode,
                code_index=code_index,
                resolved_stat_var_refs=resolved_stat_var_refs,
                provenance_refs=provenance_refs,
                partial_years=partial_years,
                subject_id=subject_id,
                identity=identity,
                stated_five_tuples=stated_five_tuples or {},
                entity_columns=entity_columns,
                version_roles=version_roles,
                name_reads=name_reads,
                groupby_fold_max_rows=groupby_fold_max_rows,
                sum_priced=facts_sum_priced,
                member_coverage=member_coverage,
                applied_window=applied_window,
                reading_budget_s=_MOVE_FACTS_BUDGET_S,
                reading_deadline=(
                    deadline - _MOVE_FACTS_MARGIN_S if deadline is not None else None
                ),
            )
            if move_facts and code_index is not None and states_move_facts(options)
            else None
        )
        collapse = streamed.collapse
        if (
            collapse is not None
            and base_frame_sha256 is not None
            and (frame_rows is None or collapse.frame.table.num_rows == frame_rows)
            and collapse.frame_sha256 == base_frame_sha256()
        ):
            collapse = replace(collapse, content_version=content_version)
        derived = _derived_version(
            collapse,
            cut=cut,
            content_version=content_version,
            entity_columns=entity_columns,
            groupby=options.groupby,
        )
        effective_content_version = (
            derived.content_version if derived is not None else content_version
        )
        if collapse is not None:
            summed_ref: str | None = collapse.stat_var_ref
        elif frame_mode is FrameMode.SUMMED and options.groupby is not None:
            # The family ref a summed frame's collapse wrote. A ref no file has is not listed.
            summed_ref = f"{_STAT_VAR_REF_PREFIX}{subject_id}"
        else:
            summed_ref = None

    sources = _sources(cited_refs, citations)
    with phase("store_rendering"):
        try:
            with artifact_store.open_put(tier=Tier.working) as sink:
                if options.bundle:
                    # Streamed: the member's data entry is written
                    # first (`force_zip64=True` since its size is unknown
                    # until the writer finishes -- see `artifact_store
                    # .store.ArtifactSink`'s never-seekable shape, which
                    # is what makes `zf`'s `_seekable` probe land False
                    # and every entry use a data descriptor regardless), so
                    # `datapackage.json` (built from the member's
                    # digest/size, only known afterwards) can be written
                    # last, into the same still-open archive.
                    # `ArtifactSink` provides `write`/`tell` and checks seekability at construction.
                    # Cast it to `IO[bytes]` for `zipfile`'s nominal parameter type.
                    with zipfile.ZipFile(cast(IO[bytes], sink), "w") as zf:
                        (data_path,) = _data_paths((sources,), format_=options.format)
                        scan = _table_scan(entity_columns, options=options, code_index=code_index)
                        with zf.open(
                            zipfile.ZipInfo(data_path, date_time=_ZIP_FIXED_DATE_TIME),
                            mode="w",
                            force_zip64=True,
                        ) as entry:
                            written = _write_data(
                                scan.observe(chunks_for_writer),
                                options=options,
                                rendering=rendering,
                                sink=entry,
                                totals=(
                                    (lambda: scan.observe(totals.tables()))
                                    if totals is not None
                                    else None
                                ),
                            )
                        # `streamed.finish()` runs while `sink`/`zf` are
                        # still open, so a refusal it raises (the deferred
                        # `no_summable_axis` check) still aborts this write
                        # -- see `_StreamedRender`'s docstring.
                        table, warnings = streamed.finish()
                        totals_file = (
                            _write_totals_entry(
                                zf,
                                totals,
                                data_path=data_path,
                                rendering=rendering,
                                scan=_table_scan(
                                    entity_columns, options=options, code_index=code_index
                                ),
                            )
                            if totals is not None and options.format == "csv"
                            else None
                        )
                        scans = (scan,) if totals_file is None else (scan, totals_file.scan)
                        bundle_codes_read = _codes(
                            scans,
                            citations=citations,
                            family=_family(
                                summed_ref, subject_id=subject_id, subject_label=subject_label
                            ),
                            code_index=code_index,
                            reads=name_reads,
                        )
                        labels_complete = (
                            bundle_codes_read.label_read_complete and streamed.names_complete()
                        )
                        codes = bundle_codes_read.entries
                        members = _members(
                            spec_id=subject_id,
                            written=written,
                            frame=table,
                            rendering=rendering,
                            data_path=data_path,
                            sources=sources,
                            scan=scan,
                            options=options,
                            code_index=code_index,
                            totals=totals,
                            totals_file=totals_file,
                            composites=(
                                ()
                                if code_index is None
                                else composite_notes(provenance_refs, index=code_index)
                            ),
                        )
                        files = assemble_bundle(
                            spec=spec,
                            members=members,
                            reproducing_call=reproducing_call,
                            context=_bundle_context(
                                spec=spec,
                                content_version=effective_content_version,
                                members=members,
                                scans=scans,
                                codes=codes,
                                options=options,
                                prepared_at=prepared_at,
                                site=site,
                            ),
                            codes=codes,
                        )
                        for name in sorted(files):
                            zf.writestr(
                                zipfile.ZipInfo(name, date_time=_ZIP_FIXED_DATE_TIME),
                                files[name],
                            )
                    media_type = "application/zip"
                else:
                    written = _write_data(
                        chunks_for_writer,
                        options=options,
                        rendering=rendering,
                        sink=sink,
                        totals=totals.tables if totals is not None else None,
                        observe=tap.add if tap is not None else None,
                    )
                    table, warnings = streamed.finish()
                    media_type = written.media_type
                    labels_complete = streamed.names_complete()
            stored = sink.result()
        except ArtifactRecordConflictError as exc:
            # See `_store_artifact`'s identical clause: this call sites
            # the same conflict context (`subject_id`/`content_version`)
            # onto the exception before it propagates.
            exc.subject_id = subject_id
            exc.content_version = effective_content_version
            raise
        finally:
            if totals is not None:
                totals.close()

    artifact = _commit_stored(
        stored,
        media_type=media_type,
        rendering=artifact_rendering(options, site=site),
        subject_id=subject_id,
        content_version=effective_content_version,
    )
    if tap is not None:
        assert code_index is not None
        with phase("move_facts"):
            facts_deadline = move_facts_deadline(deadline, subject_id=subject_id)
            if facts_deadline is not None:
                # The budget counts the tap's reading of the row groups the writer handed it.
                facts_deadline -= tap.reading_s
            facts = tap.facts(deadline=facts_deadline) if facts_deadline is not None else None
            # Facts left unread for want of time, of a price that has the summed read
            # (`pricing.RenderAsk.sums_facts`), of a fold within the process's ceiling or
            # of a graph read have no stamp, so nothing is stored and the render's caller
            # queues the refill (`operations.move_facts_refill`). A file that cannot state
            # facts is a read of none.
            unread = tap.states_facts and (facts_deadline is None or tap.deferred)
            artifact = artifact.model_copy(
                update={
                    "move_facts": None if unread else facts,
                    "move_facts_stamp": None if unread else facts_stamp,
                    "move_facts_judged": judged_digest(partial_years),
                }
            )
    stamp = enrichment_stamp(
        artifact.rendering,
        role_columns=derived.role_columns if derived is not None else entity_columns,
        enrichment_digest=code_index.enrichment_digest if code_index is not None else None,
    )
    return RenderedDefinition(
        artifact=artifact.model_copy(update={"enrichment_stamp": stamp}),
        warnings=warnings,
        collapse=collapse,
        labels_complete=labels_complete,
        derived=derived,
    )


def move_facts_tap(
    *,
    options: MintOptions,
    frame_chunks: Callable[[], Iterable[Frame]],
    frame_rows: int | None,
    frame_mode: FrameMode,
    code_index: CodeIndex,
    resolved_stat_var_refs: Sequence[str],
    provenance_refs: Sequence[str],
    partial_years: Collection[int] | None,
    subject_id: str,
    identity: object,
    stated_five_tuples: Mapping[str, FiveTuple],
    entity_columns: Sequence[str],
    version_roles: Sequence[str] | None,
    name_reads: _RenderReads,
    groupby_fold_max_rows: int,
    reading_budget_s: float | None = None,
    reading_deadline: float | None = None,
    sum_priced: bool = False,
    member_coverage: MemberCoverage | None = None,
    applied_window: Mapping[str, object] | None = None,
) -> MoveFactsTap:
    """The tap that reads the move facts of a frame-layout file of `options` rendered from the
    frame `frame_chunks` passes over (`render_and_store`, `file_move_facts`), with its
    `reading_budget_s` and `reading_deadline` (`MoveFactsTap`): the default
    enrichment of `version_roles` read for its cells through `name_reads`
    (`with_root_enrichment`), and, for a file of a raw or cut frame with no `groupby`, the
    summed read over a fresh pass of the frame (`check_summed_read`). The read runs only when
    `sum_priced` says the caller's reservation priced its fold. Otherwise a file of two or more
    statistical variables defers its facts to the worker's refill (`MoveFactsTap.deferred`). A file of a
    `groupby` sum reads the arcs of the statistical variables its sum adds
    (`groupby.selected_contributors`). `member_coverage` reaches the summed read."""
    roles = version_roles if version_roles is not None else entity_columns

    def summed_read(facts_deadline: float, stat_vars: int) -> CodesCollapse | None:
        # The read an analysis root of several statistical variables makes, over a fresh pass. The tap
        # counted the statistical variables the file has, so a read that sums nothing reads no more.
        return check_summed_read(
            frame_chunks(),
            code_index=code_index,
            entity_columns=entity_columns,
            resolved_stat_var_refs=resolved_stat_var_refs,
            provenance_refs=provenance_refs,
            subject_id=subject_id,
            fold_max_rows=groupby_fold_max_rows,
            frame_rows=frame_rows,
            deadline=facts_deadline,
            stat_vars=stat_vars,
            member_coverage=member_coverage,
            applied_window=applied_window,
        )

    def root_enrichment(cells: pa.Table, facts_deadline: float) -> pa.Table | None:
        return with_root_enrichment(
            cells,
            roles=roles,
            entity_columns=entity_columns,
            reads=name_reads,
            code_index=code_index,
            deadline=facts_deadline,
        )

    return MoveFactsTap(
        code_index=code_index,
        resolved_stat_var_refs=resolved_stat_var_refs,
        partial_years=partial_years,
        subject_id=subject_id,
        identity=identity,
        stated_five_tuples=stated_five_tuples,
        entity_columns=entity_columns,
        default_enrichment_alone=requests_default_enrichment_alone(
            options.columns, roles=roles, entity_columns=entity_columns
        ),
        enrich=root_enrichment,
        # A cut version's frame is the frame its mint read after the cut, so a render
        # from it makes the summed read the mint made.
        summed_read=(
            summed_read if options.groupby is None and frame_mode is not FrameMode.SUMMED else None
        ),
        clock=_monotonic,
        sum_deferred=not sum_priced,
        reading_budget_s=reading_budget_s,
        reading_deadline=reading_deadline,
        summed_stat_var_refs=(
            selected_contributors(
                resolved_stat_var_refs,
                index=code_index,
                codes=options.groupby.codes,
                levels=options.groupby.levels,
            )
            if options.groupby is not None
            else None
        ),
    )


@dataclass(frozen=True)
class FileMoveFacts:
    """The move facts `file_move_facts` read of a file, whether they were left unread for want
    of time, of a fold within the ceiling or of a graph read (`MoveFactsTap.deferred`), and
    whether the summed read's fold passed the ceiling (`MoveFactsTap.past_fold_ceiling`)."""

    facts: MoveFactsModel | None
    deferred: bool
    past_fold_ceiling: bool = False


def file_move_facts(
    data: bytes,
    *,
    frame: Frame,
    frame_mode: FrameMode,
    options: MintOptions,
    code_index: CodeIndex,
    enrichment: EnrichmentLookup,
    resolved_stat_var_refs: Sequence[str],
    provenance_refs: Sequence[str],
    partial_years: Collection[int] | None,
    subject_id: str,
    identity: object,
    stated_five_tuples: Mapping[str, FiveTuple],
    version_roles: Sequence[str],
    groupby_fold_max_rows: int,
    deadline: float,
    member_coverage: MemberCoverage | None = None,
    applied_window: Mapping[str, object] | None = None,
) -> FileMoveFacts:
    """The move facts of `data`, a frame-layout Parquet file of `options` linked to a version
    served by the stored frame `frame`, which has what `frame_mode` says of the version
    (`recorded_rendering.serving_frames`), read with no render: its row groups go through the
    tap the render's writer feeds (`move_facts_tap`), as the writer wrote them, and the summed
    read runs over `frame`, less the party totals a cut version leaves out when `frame` is its
    base version's, as `render_and_store` cuts them. The caller's reservation prices the
    summed read's fold (`pricing.facts_refill`), so it runs whenever the file needs it
    (`check_summed_read`). The default enrichment
    the cells lack reads the graph only when the file's columns name a graph field
    (`reads_graph_names`), as the render that wrote the file then read a name. The
    facts end by `deadline`: the row groups are read with the columns the facts keep, every
    one but those in `move_facts.UNCELLED`, and a deadline passed before a row group defers
    them."""
    # A collapse's kept code axes render as the decoded codes its mint wrote them as.
    entity_columns = entity_roles(frame_entity_columns(frame.columns))
    name_reads = _RenderReads.for_render(
        enrichment=enrichment,
        parties=code_index.parties,
        citations={},
        family=None,
        deadline=deadline,
        code_index=code_index,
    )
    name_reads.read = reads_graph_names(options.columns, entity_columns=entity_columns)
    parquet = pq.ParquetFile(pa.BufferReader(data))
    schema = parquet.schema_arrow

    def frame_chunks() -> Iterator[Frame]:
        return iter((frame,))

    chunks: Callable[[], Iterator[Frame]] = frame_chunks
    rows: int | None = frame.table.num_rows
    if options.without_party_totals and frame_mode is FrameMode.RAW:
        party_cut = cut_party_totals(
            frame_chunks,
            roles=open_party_roles(identity, entity_columns),
            parties=code_index.parties,
        )
        if party_cut.left_out:
            cut = cut_frame(frame_chunks, party_cut, role_columns=entity_columns)
            chunks, rows = cut.frame_chunks, cut.rows
    tap = move_facts_tap(
        options=options,
        frame_chunks=chunks,
        frame_rows=rows,
        frame_mode=frame_mode,
        code_index=code_index,
        resolved_stat_var_refs=resolved_stat_var_refs,
        provenance_refs=provenance_refs,
        partial_years=partial_years,
        subject_id=subject_id,
        identity=identity,
        stated_five_tuples=stated_five_tuples,
        entity_columns=entity_columns,
        version_roles=version_roles,
        name_reads=name_reads,
        groupby_fold_max_rows=groupby_fold_max_rows,
        sum_priced=True,
        member_coverage=member_coverage,
        applied_window=applied_window,
    )
    columns = [name for name in schema.names if name not in UNCELLED]
    for index in range(parquet.num_row_groups):
        if _monotonic() >= deadline:
            logger.info(
                "%s subject_id=%s: the deadline passed before row group %d of %d",
                MOVE_FACTS_SKIPPED_MARKER,
                subject_id,
                index,
                parquet.num_row_groups,
            )
            return FileMoveFacts(facts=None, deferred=True)
        tap.add(parquet.read_row_group(index, columns=columns))
    facts = tap.facts(deadline=deadline)
    return FileMoveFacts(
        facts=facts, deferred=tap.deferred, past_fold_ceiling=tap.past_fold_ceiling
    )


def reads_graph_names(columns: Sequence[str] | None, *, entity_columns: Sequence[str]) -> bool:
    """Whether a frame-layout file of the roles `entity_columns` requested with `columns`
    reads names from the graph: its columns, parsed as the render parses them
    (`parse_column_tokens`), request an enrichment field outside the code index's party fields
    (`PARTY_FIELDS`). A render of such a file with rows reads a separate name
    (`_RenderReads.read`), so its move facts may read the graph fields of the default
    enrichment its cells lack (`with_root_enrichment`). The refill reads the same flag from the
    link's rendering (`file_move_facts`)."""
    if not columns:
        return False
    try:
        parsed = parse_column_tokens(
            columns,
            table_columns=derive_columns(tuple(entity_columns)),
            entity_columns=entity_columns,
            supported_fields=SUPPORTED_ENRICHMENTS,
        )
    except ColumnUnknownError:
        return False
    return any(field not in PARTY_FIELDS for _, field in parsed.enrichments)


def states_move_facts(options: MintOptions) -> bool:
    """Whether a file rendered under `options` states move facts: a bare frame-layout Parquet
    file, the one an analysis root reads."""
    return options.layout == FRAME_LAYOUT and options.format == "parquet" and not options.bundle


def _derived_version(
    collapse: GroupbyCollapseRendering | None,
    *,
    cut: CutFrame | None,
    content_version: str,
    entity_columns: Sequence[str],
    groupby: GroupbyOptions | None = None,
) -> DerivedVersion | None:
    """The version a render's artefact belongs to when it is not `content_version`, the version
    of the frame the render read: the collapse when it is a separate frame, summed by
    `groupby`, else the cut frame, else `None`. A collapse equal to the frame it summed (one contributor, nothing
    kept) is that frame, so a collapse of the cut frame equal to it is the cut frame."""
    if collapse is not None and collapse.content_version == content_version:
        return None
    cut_version = mint_version_from_digest(cut.frame_sha256) if cut is not None else None
    left_out = cut.left_out if cut is not None else ()
    if collapse is not None and collapse.content_version != cut_version:
        frame = collapse.frame
        return DerivedVersion(
            frame_chunks=lambda: iter((frame,)),
            role_columns=collapse.role_columns,
            rows=frame.num_rows,
            distinct={},
            frame_sha256=collapse.frame_sha256,
            content_version=collapse.content_version,
            summed=True,
            party_totals_left_out=left_out,
            adds=collapse.adds,
            groupby=groupby,
            reporters_summed=collapse.reporters_summed,
        )
    if cut is None or cut_version is None:
        return None
    return DerivedVersion(
        frame_chunks=cut.frame_chunks,
        role_columns=tuple(entity_columns),
        rows=cut.rows,
        distinct=cut.distinct,
        frame_sha256=cut.frame_sha256,
        content_version=cut_version,
        summed=False,
        party_totals_left_out=left_out,
    )


BUNDLE_LAYOUT_VERSION = 5
"""The bundle layout `rendition_token` hashes. Bump it with any change to a bundle's files or
their contents for unchanged data and settings (a file added, renamed or reworded, a column or
code described differently), so every version renders and links a new bundle on its next
request while each old bundle stays listed under its own rendering key. Version 3 writes
integer years and keeps total rows out of a CSV or XLSX data table (`_TotalRows`). Version 4
writes each party role's kind in words as `<role>_kind` in place of `<role>_party_kind`. Version 5
writes a pivot's decoded `stat_var_<code_system>` cells as code dcids, describes that column as a
code and names its codes in the codes table."""

_WITHOUT_PARTY_TOTALS_KEY = "without_party_totals"
"""The rendering key `options.without_party_totals` is recorded under, present only when true."""

RENDITION_KEY = "rendition"
"""The bundle rendering's rendition token (`rendition_token`). A bare rendering has none."""

LAYOUT_KEY = "layout"
"""The bare rendering's data layout (`DATA_LAYOUT_VERSION`). A bundle has none, since its
rendition token covers the layout of the data file inside it."""

METADATA_INCOMPLETE = "incomplete"
"""The `METADATA_KEY` value of an artifact rendered without its sources' documentation or
without graph names, because the read failed."""

DATA_LAYOUT_VERSION = 5
"""The column layout of a bare data file. Bump it with any change to a bare file's columns or
cells for unchanged data and options, so a request renders a new file under a new rendering key
and cannot match one written in the old layout. Version 2 is the long layout of
`dfo_data_tools.materialise.output.projection`. Version 3 adds integer years and keeps total rows out of the main
table (`_TotalRows`): a bundle's CSV writes them to a second file, a bare CSV drops them, and an
XLSX moves them to a second sheet. Version 4 writes each party role's kind in words as
`<role>_kind` in place of `<role>_party_kind`. Version 5 writes a pivot's decoded
`stat_var_<code_system>` cells as code dcids. A rendering without `LAYOUT_KEY` predates
version 2."""

FRAME_LAYOUT = "frame"
"""The `options.layout` value that asks for a bare parquet file in the frame layout: the
frame's grammar columns as reshaped (`stat_var`, the roles, decoded `stat_var_<code_system>` axes
holding code dcids, `time_period`, `value`, `unit` with a converted unit as its JCS request text,
`measurementMethod`, `provenance`, `reporting_organisation` where the frame names a reporter,
`status`), the file machine readers parse. A selecting `columns` list keeps a present
`reporting_organisation`, the grammar's optional attribute column, which a frame read needs. Its
rendering carries `LAYOUT_KEY = FRAME_LAYOUT` from the request and no `DATA_LAYOUT_VERSION` stamp. A change to its
columns ships under a new value. A change to its cells for unchanged data and options changes
`versions.RENDER_FORMAT`, which salts the file's link key, so its rendering stays the one a caller
selects it by."""

_SUMMED_READ = MintOptions(
    format="parquet",
    bundle=False,
    layout=FRAME_LAYOUT,
    groupby=GroupbyOptions(by=list(SUMMED_READ_BY), op="sum"),
)
"""The options of the summed read an analysis root of two or more StatVars makes of a frame
that states no `groupby` (`analysis_roots.implied_groupby`) when its steps name no axis: the
frame-layout file the root reads, so the read refuses as a render of that file refuses,
`unsummed_axis_values` included (`groupby.refuse_frameless_sum`)."""


def rendition_token(site: PublicSiteSettings) -> str:
    """`v<BUNDLE_LAYOUT_VERSION>-` and 12 hex characters of a SHA-256 over the bundle layout
    version, `site.public_site_url` and `site.site_dataset_links`, the settings a bundle's
    bytes depend on besides its version and options."""
    canonical = json.dumps(
        [BUNDLE_LAYOUT_VERSION, site.public_site_url, site.site_dataset_links],
        separators=(",", ":"),
    )
    return f"v{BUNDLE_LAYOUT_VERSION}-{hashlib.sha256(canonical.encode()).hexdigest()[:12]}"


def artifact_rendering(options: MintOptions, *, site: PublicSiteSettings) -> dict[str, object]:
    """The `rendering` an artefact rendered under `options` is stored, linked and matched under.

    It is `options` without unset fields (`exclude_none=True`, so a defaulted `format` or
    `bundle` always appears and an unset reshape never does) and without a false
    `without_party_totals`, so a rendering that does not leave any totals out has the key of the same
    options with no such field, plus `RENDITION_KEY` for a bundle
    and `LAYOUT_KEY = DATA_LAYOUT_VERSION` for a bare file in the long layout. A frame-layout
    request's `options` already include `LAYOUT_KEY = FRAME_LAYOUT`, so its rendering is the
    options dump as sent. The rendering key hashes this dict
    (`version_store.rendering_key`), so a layout or settings change gives new artefacts a new
    key and leaves old links matching only themselves.

    Raises:
        ValueError: `options` has an unresolved `enrichment`, which names no rendering until
            it is resolved against a version (`default_enrichment.resolve_enrichment`).
    """
    if options.enrichment is not None:
        raise ValueError(f"enrichment {options.enrichment!r} is unresolved, so it keys no file")
    rendering = options.model_dump(mode="json", exclude_none=True)
    if not options.without_party_totals:
        del rendering[_WITHOUT_PARTY_TOTALS_KEY]
    if options.bundle:
        rendering[RENDITION_KEY] = rendition_token(site)
    elif options.layout is None:
        rendering[LAYOUT_KEY] = DATA_LAYOUT_VERSION
    return rendering


def incomplete_rendering(rendering: Mapping[str, object]) -> dict[str, object]:
    """The `rendering` an artefact is stored and linked under when a graph metadata read of
    its render failed: `rendering` plus `METADATA_KEY`.

    Its rendering key differs from `rendering`'s, so the artefact is linked and downloadable
    while no request's key matches it (`artifact_rendering_keys`), and the next render of
    `rendering` reads the graph again and links its artefact beside this one.
    """
    return {**rendering, METADATA_KEY: METADATA_INCOMPLETE}


def is_incomplete_rendering(rendering: Mapping[str, object]) -> bool:
    """Whether `rendering` is one `incomplete_rendering` made."""
    return rendering.get(METADATA_KEY) == METADATA_INCOMPLETE


def artifact_rendering_keys(
    options: MintOptions, *, site: PublicSiteSettings, enrichment_digest: str | None
) -> tuple[str, ...]:
    """The rendering keys a current artefact rendered under `options` can be linked under: the
    keys (`version_store.current_rendering_keys`) of `artifact_rendering(options, site=site)`.
    The definition door's currency check, the bundle-link check and the operations poll all
    derive a request's keys here, so they narrow a version to the same rendering.

    `enrichment_digest` is the serving code index's (`CodeIndex.enrichment_digest`). A
    rendering that asks for a party-kind cell has two keys, salted with the digest and with
    `versions.NO_PARTY_ROLE`, and its file is linked under the one its frame's roles pick;
    any other rendering has one. The salt stays out of `artifact_rendering`, so the rendering
    a caller selects an artefact by is the same under every digest.
    """
    return current_rendering_keys(artifact_rendering(options, site=site), enrichment_digest)


def resolved_rendering_keys(
    options: MintOptions, *, site: PublicSiteSettings, enrichment_digest: str | None
) -> Callable[[Manifest], tuple[str, ...]]:
    """`artifact_rendering_keys` as a function of the version it is read on: `options`, a
    default enrichment among them, resolve against that version's coverage
    (`default_enrichment.resolve_enrichment`), so its one read also picks its rendering."""

    def keys(version: Manifest) -> tuple[str, ...]:
        return artifact_rendering_keys(
            resolve_enrichment(options, coverage=version.coverage),
            site=site,
            enrichment_digest=enrichment_digest,
        )

    return keys


def current_enrichment_locations(
    locations: Sequence[StoredArtifactLocation], *, enrichment_digest: str
) -> list[StoredArtifactLocation]:
    """`locations` without the files that a re-render under `enrichment_digest` has replaced.

    After a change to a party's kind a version has both generations of a file with party-kind
    cells, with equal `rendering` dicts, and a caller selecting by `rendering` takes the first
    it meets. A file is hidden when it is linked under no current key
    (`version_store.current_rendering_keys`) and a file of the same `rendering` is linked under
    one. That is the only case: a stale file with no current twin stays, so an old layout, a
    superseded or pre-rendition bundle, an incomplete file and a pinned file linked before the
    digest existed are listed unchanged. A hidden link stays downloadable by its digest.
    """
    current = [
        location.rendering_key in current_rendering_keys(location.rendering, enrichment_digest)
        for location in locations
    ]
    # A rendering identifies itself by its unsalted key: `enriched_rendering_key` with no digest.
    renderings_under_current = {
        enriched_rendering_key(location.rendering, None)
        for location, is_current in zip(locations, current, strict=True)
        if is_current
    }
    return [
        location
        for location, is_current in zip(locations, current, strict=True)
        if is_current
        or enriched_rendering_key(location.rendering, None) not in renderings_under_current
    ]


def rendering_options(
    rendering: Mapping[str, object], *, site: PublicSiteSettings
) -> MintOptions | None:
    """The `MintOptions` this build renders `rendering` under, or `None` when no options do.

    `rendering` round-trips through `artifact_rendering`, so `None` covers the stored frame
    (canonical or frame1) and statistics renderings, a bundle of a superseded rendition, a
    bare file in an old layout and an incomplete rendering (`incomplete_rendering`), whose
    `METADATA_KEY` no options produce. The options of an incomplete rendering's complete
    form (`complete_rendering`) render the artefact its request named.
    """
    fields = dict(rendering)
    fields.pop(RENDITION_KEY, None)
    if fields.get(LAYOUT_KEY) == DATA_LAYOUT_VERSION:
        del fields[LAYOUT_KEY]
    try:
        options = MintOptions.model_validate(fields)
    except ValidationError:
        return None
    return options if artifact_rendering(options, site=site) == dict(rendering) else None


CANONICAL_FRAME_RENDERING: Mapping[str, object] = {"format": "frame"}
"""Fixed rendering key for the canonical frame, independent of request options. Mints with
different options therefore reuse the same `version_artifact` row for one frame's bytes."""

_FRAME1_RENDERING: Mapping[str, object] = {"format": "frame1"}
"""The rendering of the frame1 document a version stored before canonical frames holds."""


def is_canonical_frame_rendering(rendering: Mapping[str, object]) -> bool:
    """Matches the canonical frame rendering, which every version's canonical frame includes."""
    return dict(rendering) == CANONICAL_FRAME_RENDERING


def is_frame1_rendering(rendering: Mapping[str, object]) -> bool:
    """Matches the frame1 rendering of a version's stored frame1 document."""
    return dict(rendering) == _FRAME1_RENDERING


def stored_frame_location(
    locations: Sequence[StoredArtifactLocation],
) -> StoredArtifactLocation | None:
    """The version's stored frame among `locations`: its canonical frame, else its frame1
    document, else `None`. Read the bytes with `dfo_apis.datasets.wire.refusals.store_errors.read_stored_frame`
    and the location's media type."""
    canonical = next(
        (location for location in locations if is_canonical_frame_rendering(location.rendering)),
        None,
    )
    if canonical is not None:
        return canonical
    return next(
        (location for location in locations if location.media_type == FRAME1_MEDIA_TYPE), None
    )


def stored_frame_sha256(
    read: Callable[[], Frame | None],
    *,
    recorded: str | None,
    locations: Sequence[StoredArtifactLocation] = (),
) -> str | None:
    """The frame hash (`dfo_frame_grammar.frame_sha256`) of a stored version, in this order:
    `recorded`, the hash on its record (`StoredVersion.frame_sha256`); else the hash of the
    stored frame `read` returns, as `dfo_apis.datasets.wire.refusals.store_errors.read_stored_frame` reads it;
    else, when `read` returns none, the digest of a frame1 document among `locations`, its
    links. Else `None`. `read` is called only when the record has no hash.

    The frame is read before the digest is taken because a frame1 document's digest is its
    frame's hash only for a whole document: one that predates a column the frame has
    (`dfo_data_tools.materialise.output.formats._FRAME1_OPTIONAL_COLUMNS`) has another. A digest names the frame
    only when no bytes are left to read."""
    if recorded is not None:
        return recorded
    frame = read()
    if frame is not None:
        return frame_sha256(frame)
    frame1 = next((link for link in locations if link.media_type == FRAME1_MEDIA_TYPE), None)
    return None if frame1 is None else frame1.artifact_digest.removeprefix("sha256:")


def servable_frame_location(
    locations: Sequence[StoredArtifactLocation], *, now: datetime
) -> StoredArtifactLocation | None:
    """The servable location of the version's stored frame (`stored_frame_location`).
    Servability follows `select_servable_locations`, so a pinned location wins over a working
    one."""
    return stored_frame_location(select_servable_locations(locations, now=now))


def _configured_frame1_max_bytes() -> int:
    """The process's `Frame1DecodeSettings.frame1_decode_max_bytes`, read from the environment
    on each call, since a read reaches it only for a version recording no frame hash."""
    return Frame1DecodeSettings.from_env().frame1_decode_max_bytes


def linked_stored_frame(
    locations: Sequence[StoredArtifactLocation],
    *,
    artifact_store: ArtifactStore,
    now: datetime,
    frame1_max_bytes: int | None = None,
) -> Frame | None:
    """The version's stored frame read from `artifact_store` at the first of its links
    `locations` whose object a tier still has and reads as a frame, or `None` when no tier
    has one. Its servable locations come first, then those past retention, whose objects may
    outlive it; within each, its canonical frame comes before its frame1 document
    (`stored_frame_location`). An object that does not hash to its digest is passed over as a
    missing one is, as the stored-frame reads in `current` do, and so is one that does not
    decode. Each such copy logs a WARNING (`STORED_FRAME_COPY_PASSED_OVER`).

    A frame1 copy recorded past `frame1_max_bytes`, the process's
    `Frame1DecodeSettings.frame1_decode_max_bytes` unless given, is passed over before its
    object is requested, so a later canonical copy still reads. When no other copy reads, the
    read refuses.

    The caller has a reservation priced on every copy the read may request
    (`pricing.stored_frame_compare`) before it calls this.

    Raises:
        Frame1PastDecodeBound: `bytes`, when a frame1 copy past the cap was passed over and no
            other copy reads.
        StoredFrameUnreadable: A copy does not decode as a stored frame and no later copy reads.
    """
    max_bytes = _configured_frame1_max_bytes() if frame1_max_bytes is None else frame1_max_bytes
    unreadable: StoredFrameUnreadable | None = None
    past_cap: Frame1PastDecodeBound | None = None
    servable = select_servable_locations(locations, now=now)
    aged_out = [link for link in locations if link not in servable]
    for group in (servable, aged_out):
        frames = sorted(
            (
                link
                for link in group
                if is_canonical_frame_rendering(link.rendering)
                or link.media_type == FRAME1_MEDIA_TYPE
            ),
            key=lambda link: not is_canonical_frame_rendering(link.rendering),
        )
        for link in frames:
            try:
                refuse_frame1_past_decode_bound(link, max_bytes=max_bytes)
            except Frame1PastDecodeBound as exc:
                past_cap = exc
                continue
            try:
                data = artifact_store.get(
                    artifact_digest=link.artifact_digest, tier=Tier(link.tier)
                )
            except ArtifactNotFoundError:
                continue
            except ArtifactIntegrityError as exc:
                _log_passed_over(link, reason="integrity", computed_digest=exc.computed_digest)
                continue
            try:
                return read_stored_frame(
                    data, media_type=link.media_type, digest=link.artifact_digest
                )
            except StoredFrameUnreadable as exc:
                _log_passed_over(link, reason="undecodable", computed_digest=None)
                unreadable = exc
    if past_cap is not None:
        raise past_cap
    if unreadable is not None:
        raise unreadable
    return None


STORED_FRAME_COPY_PASSED_OVER = "datasets_stored_frame_copy_passed_over"
"""The event of the WARNING `linked_stored_frame` logs for each stored frame copy it passes over,
so storage corruption a later copy hides still shows."""


def _log_passed_over(
    link: StoredArtifactLocation, *, reason: str, computed_digest: str | None
) -> None:
    """Log `link` as a stored frame copy `linked_stored_frame` passed over: `reason` is
    `integrity` for an object that does not hash to its digest, with the digest it hashes to,
    or `undecodable` for one that does not decode as a frame."""
    logger.warning(
        "stored frame copy passed over artifact_digest=%s tier=%s reason=%s",
        link.artifact_digest,
        link.tier,
        reason,
        extra={
            JSON_FIELDS_ATTR: {
                "event": STORED_FRAME_COPY_PASSED_OVER,
                "artifact_digest": link.artifact_digest,
                "tier": link.tier,
                "reason": reason,
                "computed_digest": computed_digest,
            }
        },
    )


STATISTICS_MEDIA_TYPE = "application/vnd.apache.parquet"
"""Both `series-statistics/1` and requested Parquet use `application/vnd.apache.parquet`. Rendering
metadata identifies statistics with `{"statistics": "series"}`."""

_STATISTICS_RENDERING: Mapping[str, object] = {STATISTICS_RENDERING_KEY: STATISTICS_RENDERING_VALUE}
"""Fixed rendering key for series statistics, independent of request options."""


def render_and_store_series_statistics(
    *,
    data: bytes,
    subject_id: str,
    content_version: str,
    artifact_store: ArtifactStore,
) -> ArtifactEntryModel:
    """Stores each materialisation's `series-statistics/1` Parquet as a listable artefact,
    independent of the requested format. Manifests list it when `series_count` is set."""
    return _store_artifact(
        data=data,
        media_type=STATISTICS_MEDIA_TYPE,
        rendering=_STATISTICS_RENDERING,
        subject_id=subject_id,
        content_version=content_version,
        artifact_store=artifact_store,
        phase_name="store_statistics",
    )


def render_and_store_canonical_frame(
    *,
    frame_chunks: Iterable[Frame],
    subject_id: str,
    content_version: str,
    artifact_store: ArtifactStore,
) -> ArtifactRecord:
    """Streams the canonical frame of `frame_chunks` into the store as an unsigned artefact,
    with at most one row group (`dfo_data_tools.materialise.output.formats.write_canonical_frame`), whatever the
    frame's size. Readers find it on the version record by `CANONICAL_FRAME_RENDERING`. Encoding
    runs inside the `store_frame` phase, which overlaps the requested write's `store_rendering`
    when the two run side by side."""
    with phase("store_frame"):
        try:
            with artifact_store.open_put(tier=Tier.working) as sink:
                written = write_canonical_frame(frame_chunks, sink=sink)
            stored = sink.result()
        except ArtifactRecordConflictError as exc:
            exc.subject_id = subject_id
            exc.content_version = content_version
            raise
    return ArtifactRecord(
        artifact_digest=stored.digest,
        rendering=dict(CANONICAL_FRAME_RENDERING),
        media_type=written.media_type,
    )


FRAME_FILE_OPTIONS = MintOptions(format="parquet", bundle=False, layout=FRAME_LAYOUT)
"""The bare frame-layout Parquet file a derived frame stores beside its canonical frame
(`render_and_store_frame_file`), the file `?format=parquet&bundle=false&layout=frame` selects."""


def frame_file_rendering(site: PublicSiteSettings) -> dict[str, object]:
    """The rendering a frame file (`FRAME_FILE_OPTIONS`) is stored and linked under. It is
    the same under any `site`, which only a bundle's rendition token reads."""
    return artifact_rendering(FRAME_FILE_OPTIONS, site=site)


def frame_file_location(
    locations: Sequence[StoredArtifactLocation], *, site: PublicSiteSettings
) -> StoredArtifactLocation | None:
    """The version's frame file (`frame_file_rendering`) among `locations`, else `None`."""
    rendering = frame_file_rendering(site)
    return next((location for location in locations if location.rendering == rendering), None)


def render_and_store_frame_file(
    *,
    frame_chunks: Callable[[], Iterator[Frame]],
    subject_id: str,
    content_version: str,
    prepared_at: datetime,
    site: PublicSiteSettings,
    artifact_store: ArtifactStore,
) -> ArtifactRecord:
    """Store the frame stored in `frame_chunks` as a version's file of `FRAME_FILE_OPTIONS`,
    rendered by `render_and_store` as a dataset version's file of those options is, so `unit`
    is text (a ref as its string, a converted or composed unit as its JCS text). Returns the
    record a version links it under.

    The frame layout reshapes nothing, reads no names and cuts no totals, so the render does
    not take any code index and no enrichment lookup, and reads no graph while its caller has the
    frame's bytes (`pricing`, rule 3). `prepared_at` and `site` reach no byte, because only a
    bundle writes the date or a link. The same frame stores the same digest whenever it is
    published."""
    rendered = render_and_store(
        frame_chunks=frame_chunks,
        options=FRAME_FILE_OPTIONS,
        spec={"spec_id": subject_id},
        provenance_refs=[],
        citations={},
        reproducing_call=None,
        content_version=content_version,
        prepared_at=prepared_at,
        site=site,
        artifact_store=artifact_store,
        entity_columns=frame_entity_columns(next(frame_chunks()).columns),
        enrichment=None,
        # The frame layout refuses a pivot, and `FRAME_FILE_OPTIONS` asks for no groupby, so
        # no fold ceiling is read.
        pivot_max_output_cells=0,
        groupby_fold_max_rows=0,
        resolved_stat_var_refs=(),
        facts_stamp=None,
    )
    artifact = rendered.artifact
    return ArtifactRecord(
        artifact_digest=artifact.artifact_digest,
        rendering=artifact.rendering,
        media_type=artifact.media_type,
        enrichment_digest=link_digest(artifact.rendering, stamp=artifact.enrichment_stamp),
    )
