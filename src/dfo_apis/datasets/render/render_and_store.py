from __future__ import annotations

import itertools
import zipfile
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from typing import IO, cast

import pyarrow as pa
import pyarrow.parquet as pq
from dfo_frame_grammar import Frame, derive_columns

from dfo_apis.datasets.frames.default_enrichment import with_default_enrichment
from dfo_apis.datasets.frames.groupby import (
    refuse_no_summable_axis,
    refuse_unknown_by_axes,
    selected_contributors,
)
from dfo_apis.datasets.frames.move_facts import (
    MOVE_FACTS_SKIPPED_MARKER,
    UNCELLED,
    MoveFactsTap,
    judged_digest,
)
from dfo_apis.datasets.frames.party_totals import (
    CutFrame,
    PartyTotalsCut,
    cut_frame,
    cut_party_totals,
    open_party_roles,
)
from dfo_apis.datasets.frames.reporter_checks import (
    MemberCoverage,
)
from dfo_apis.datasets.identities.adapter import shape_measurement_qualifier
from dfo_apis.datasets.render.bundle import (
    _bundle_context,
    _codes,
    _commit_stored,
    _data_paths,
    _family,
    _members,
    _refuse_composite_without_index,
    _sources,
    _store_artifact,
    _table_scan,
    _TotalRows,
    _write_data,
    _write_totals_entry,
)
from dfo_apis.datasets.render.collapse import (
    _STAT_VAR_COLUMN,
    _STAT_VAR_REF_PREFIX,
    GroupbyCollapseRendering,
    _monotonic,
)
from dfo_apis.datasets.render.renditions import (
    _STATISTICS_RENDERING,
    CANONICAL_FRAME_RENDERING,
    FRAME_FILE_OPTIONS,
    FRAME_LAYOUT,
    STATISTICS_MEDIA_TYPE,
    artifact_rendering,
    logger,
)
from dfo_apis.datasets.render.reshape import (
    _COLUMN_TYPES,
    _ZIP_FIXED_DATE_TIME,
    DerivedVersion,
    FrameMode,
    _known_frame_rows,
    _RenderReads,
    _reshape,
    _reslice_chunks,
    _within_fold_ceiling,
    check_options_supported,
    entity_roles,
    refuse_past_fold_ceiling,
)
from dfo_apis.datasets.render.streaming import (
    _MOVE_FACTS_BUDGET_S,
    _MOVE_FACTS_MARGIN_S,
    _decoded_code_systems,
    _frame_period_grain,
    _LongLayout,
    _merge_enrichment_warnings,
    _nonempty_chunks,
    _probe_groupby_collapse,
    _reshape_needs_whole_table,
    _reshape_stream_plain,
    _stream_bare_pivot,
    _StreamedRender,
    check_summed_read,
    with_root_enrichment,
)
from dfo_apis.datasets.runtime.timings import phase
from dfo_apis.datasets.wire.models.manifest import (
    ArtifactEntryModel,
    CitationSource,
    MoveFactsModel,
)
from dfo_apis.datasets.wire.models.mint import GroupbyOptions, MintOptions
from dfo_apis.datasets.wire.records.versions import ArtifactRecord, enrichment_stamp, link_digest
from dfo_apis.stores.artifacts.errors import ArtifactRecordConflictError
from dfo_apis.stores.artifacts.store import ArtifactStore, Tier
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_measure_index
from dfo_data_tools.indexes.code_index.views.labels import family_label
from dfo_data_tools.indexes.statvar_members.types import FiveTuple
from dfo_data_tools.materialise.download.bundle import ReproducingCall, assemble_bundle
from dfo_data_tools.materialise.download.bundle_sources import composite_notes
from dfo_data_tools.materialise.frames.content_version import mint_version_from_digest
from dfo_data_tools.materialise.output.formats import (
    Rendering,
    Table,
    frame_entity_columns,
    write_canonical_frame,
)
from dfo_data_tools.materialise.output.groupby_codes import CodesCollapse
from dfo_data_tools.materialise.output.pivot import ParsedColumns, parse_column_tokens
from dfo_data_tools.materialise.output.profile import OutputProfile
from dfo_data_tools.materialise.output.reshape import SUPPORTED_ENRICHMENTS, ColumnUnknownError
from dfo_data_tools.materialise.reads.enrichment import PARTY_FIELDS, EnrichmentLookup
from dfo_data_tools.materialise.vocabulary.codes import MaterialisationWarning
from dfo_data_tools.platform.runtime.config import PublicSiteSettings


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
