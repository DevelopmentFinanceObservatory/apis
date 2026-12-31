"""The first build's version records, written for tests of what this build reads from them.
`serve_definition` builds a version, describes it and records it, in three stages, and renders
nothing.

1. Build (`build_version`), inside one ledger reservation of the build charge
   (`RecordingServeDeps.materialise_ledger`, `pricing.build`): materialise the resolved requests, then
   store the canonical frame and the observation-group statistics. It returns a `BuiltVersion` containing
   no frame, so the frame is freed before the reservation is given back. With nothing, the
   serve then writes the inventory rows the two stores owe in their transaction
   (`VersionRecordWriter.write_inventory`).
2. Describe (`describe_version`), with nothing: read the output profile's labels
   (`labelled_profile`), recording why when the read fails, so the stored work is still
   recorded, read the stored version when the caller's head
   names the result, read the citation and the origin findings from the graph, judge the rows
   (`manifest.judged_record`), count the year coverage (`manifest.year_coverage`), assemble the
   manifest and read the description record's labels (`version_descriptions.mint_describers`).
3. Record, with nothing: write the version and its canonical frame and statistics links in
   one transaction (`VersionRecordWriter.write_version`), then record the run and advance the
   head (`_record_run`).

No graph read runs under the build charge but materialisation's graph reads (`materialise_scoped`),
whose SDMX and graph reads produce the rows the charge prices, the empty-probe refusal checks
included. Group members materialise across `member_concurrency` workers. The materialise timing
covers the full fan-out, and the build records output-profile CPU in a separate `Server-Timing`
phase. The canonical frame streams into the store from every frame chunk under `store_frame`,
and the statistics under `store_statistics`.

A serve's store work is a fixed set of transactions, each with one `dataset_store` borrow at
a time: the head read and the block read its caller makes, a read of the stored version only when that head names
the result's `content_version`, one write transaction for the inventory rows of the canonical
frame and statistics, one for the version record and their links, and one for the
materialisation row and head advance. Artifacts are stored through a `deferred` view of the
artefact store, whose writes add their inventory rows to an `InventoryBatch` and read no
inventory for new bytes, so the build's reservation waits on no record write. A failed
canonical frame write logs `CANONICAL_FRAME_STORE_FAILED_MARKER` and records nothing, so a head
names a version only once its canonical frame, statistics and materialisation row are durable.
A describe or record stage that raises leaves the stored frame and statistics inventoried and
unlinked, which the reconciliation sweep reports as neither orphaned nor missing, and a retry's
write of the same bytes deduplicates against them. A version a concurrent
first mint recorded first is found by the write transaction, which links this call's frame and
statistics beside its record and answers its stored body.

Every run records one `datasets.materialisation` row (`MaterialisationRecord`) after the version
record commits: the trigger, release, code index, catalogue, coverage and graph generation it ran
under, its dependency fingerprint, selection and conversion. The head advances in the same
transaction as that insert, so the head names the run that produced it and includes its
fingerprint. A worker run's operation claim
(`RecordingServeDeps.head_fence`) is checked under a row lock in that transaction, and a claim another
attempt has taken raises `HeadFenceLost` with neither row written. The version write and this one
each refuse with `SnapshotRevoked` while a takedown blocks the dataset
(`version_store.refuse_blocked_build`), so a build a takedown overtakes records nothing after it.
A build that makes withdrawn rows again, after the block is lifted, is stored revoked. The head
advances to it and the serve then refuses with `SnapshotRevoked`, so the next reads refuse from
the head and build nothing. The caller reads the head before
materialising and passes its `content_version`, or `None`, for compare-and-set, and
`serve_definition` returns the head it wrote (`ServedDefinition`).

`RecordingServeDeps.deadline` bounds every SDMX, graph and metadata read of a serve. `RecordingServeDeps.work_deadline`
bounds a whole worker run. A serve checks it before it stores the canonical frame, after it writes
the inventory rows of what it stored, and before the version record, and raises
`WorkDeadlinePassed` once it has passed. The inventory rows are written whatever the deadline
says, since their bytes are stored, so a run past its deadline leaves nothing it stored
uninventoried and starts no other write.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field, fields, replace
from datetime import datetime
from typing import cast

from dfo_frame_grammar import Frame

from dfo_apis.datasets.admission import pricing
from dfo_apis.datasets.admission.admission import bounded_materialise_slot
from dfo_apis.datasets.admission.ledger import ByteLedger
from dfo_apis.datasets.frames.frame_name import complete_rendering
from dfo_apis.datasets.frames.move_facts import stored_judged
from dfo_apis.datasets.frames.withheld import checked_rows, refused_rows
from dfo_apis.datasets.identities.adapter import (
    family_basis,
    pinned_provenance_scope,
)
from dfo_apis.datasets.models.manifest import (
    ArtifactEntryModel,
    FactsKey,
    Manifest,
    WarningModel,
    year_coverage_counted,
)
from dfo_apis.datasets.render.bundle import stored_artifact_entry
from dfo_apis.datasets.render.render_and_store import (
    render_and_store_canonical_frame,
    render_and_store_series_statistics,
)
from dfo_apis.datasets.render.renditions import incomplete_rendering
from dfo_apis.datasets.render.reporter_counts import FramedReporters
from dfo_apis.datasets.render.reshape import (
    DerivedVersion,
)
from dfo_apis.datasets.runtime.timings import count, phase, record_elapsed
from dfo_apis.datasets.serving.reads.definition_deps import DefinitionDeps, serve_deps
from dfo_apis.datasets.serving.reads.other_amounts import other_amounts_caution
from dfo_apis.datasets.serving.reads.persisted_responses import (
    ServeDeps,
    refs_from_resolved_stat_vars,
)
from dfo_apis.datasets.serving.reads.serve import (
    LabelsIncomplete,
    OriginFindings,
    _ComponentRun,
    component_findings,
    labelled_profile,
    materialise_definition,
    origin_findings,
    prepared_now,
)
from dfo_apis.datasets.versions.manifests.coverage import (
    JudgedIncompleteAfter,
    judged_record,
    with_held_back,
    year_coverage,
    year_members,
)
from dfo_apis.datasets.versions.manifests.manifest import (
    assemble_manifest,
    coverage_facts_of,
    definition_version_record,
    persisted_manifest,
    recorded_output_options,
    with_stat_vars_within_trace,
)
from dfo_apis.datasets.versions.manifests.origin import (
    catalogue_build_id,
)
from dfo_apis.datasets.versions.manifests.version_descriptions import mint_describers
from dfo_apis.datasets.versions.storage.version_store import current_rendering_keys
from dfo_apis.datasets.wire.records.versions import (
    ArtifactRecord,
    BuildStart,
    HeadFence,
    HeadStore,
    MaterialisationRecord,
    NullHeadWriter,
    NullVersionRecordWriter,
    SubjectHead,
    Trigger,
    VersionDescriber,
    VersionRecord,
    VersionRecordWriter,
    VersionWrite,
    link_digest,
)
from dfo_apis.datasets.wire.warnings import with_rebuilt_warnings
from dfo_apis.stores.artifacts.errors import ArtifactStoreError
from dfo_apis.stores.artifacts.inventory import InventoryBatch, InventoryEntry
from dfo_apis.stores.artifacts.store import ArtifactStore
from dfo_apis.stores.database.withheld_rows import RowsChecked, WithheldRows
from dfo_apis.stores.dataset_records.snapshot import (
    ManifestFacts,
    Revocation,
    SnapshotReader,
    SnapshotRevoked,
    StoredArtifactLocation,
    StoredVersion,
    VersionState,
    select_servable_locations,
)
from dfo_apis.stores.dataset_records.trace_sources import provenance_refs_of, source_refs_of
from dfo_apis.stores.specs.reader import StoredDefinition
from dfo_data_tools.indexes.binding.catalogue import (
    UnBlockedPlaces,
    current_catalogue,
)
from dfo_data_tools.indexes.code_index.model.types import PartyRow
from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
from dfo_data_tools.materialise.conversion.series_conversion import SeriesConversion, SeriesKey
from dfo_data_tools.materialise.facets.candidates import (
    CollectionFacetProbe,
)
from dfo_data_tools.materialise.facets.held_runs import HeldRun
from dfo_data_tools.materialise.frames.reported_share import YearTotals
from dfo_data_tools.materialise.frames.statistics import (
    SeriesFigures,
    SeriesStatisticsFile,
    SeriesStatisticsSink,
    compute_series_statistics_table,
)
from dfo_data_tools.materialise.output.profile import (
    MeasuredProfile,
    OutputProfile,
    measure_output_profile_from_chunks,
)
from dfo_data_tools.materialise.reads.enrichment import (
    EnrichmentLookup,
)
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.materialise.reads.provenance_doc import (
    SourceCitation,
    read_source_citations,
)
from dfo_data_tools.materialise.run.dependencies import Dependencies
from dfo_data_tools.materialise.run.request import (
    MaterialisationRequest,
    MaterialisationResult,
)
from dfo_data_tools.materialise.vocabulary.codes import MaterialisationWarning
from dfo_data_tools.materialise.vocabulary.continued_series import ContinuedSeries
from dfo_data_tools.materialise.vocabulary.progress import (
    RowProgress,
)
from dfo_data_tools.materialise.vocabulary.trace import ManifestTrace, StatedFamily
from dfo_data_tools.materialise.vocabulary.window import Coverage, LatestYear, ReadSeries
from dfo_data_tools.platform.telemetry.request_metrics import current_metrics

logger = logging.getLogger(__name__)


# Logs every canonical frame store failure once, with `spec_id` and `content_version`, whether it
# fails the serve alone or beside another write's failure. The value is the name the alert matches.
CANONICAL_FRAME_STORE_FAILED_MARKER = "frame1_store_failed"


# Logs an artefact linked as incomplete because a graph metadata read failed, with the subject,
# `content_version` and cited refs. The next render of that version reads again and links a
# complete artefact beside it on success.
BUNDLE_LINKED_INCOMPLETE_MARKER = "bundle_linked_incomplete"


class WorkDeadlinePassed(RuntimeError):
    """The run's work deadline passed before a write could start. It is unclassified, so the
    worker takes its transient path."""


@dataclass(frozen=True, kw_only=True)
class RecordingServeDeps(ServeDeps):
    """`ServeDeps` with the stores a recorded build writes and what bounds its writes."""

    artifact_store: ArtifactStore
    version_writer: VersionRecordWriter = field(default_factory=NullVersionRecordWriter)
    # Reads the version record `version_writer` persists, when the caller's head names the
    # result's version, so a re-mint describes from the stored record (`persisted_state`).
    # `None` reads nothing.
    snapshot_reader: SnapshotReader | None = None
    # Records each run and advances the head to it. Callers read the head before materialising.
    head_store: HeadStore = field(default_factory=NullHeadWriter)
    # A serve reserves one reservation of the build charge for its frame's whole life. `None`
    # disables the bound.
    materialise_ledger: ByteLedger | None = None
    # Absolute monotonic deadline of a whole worker run, checked before the canonical frame write
    # and before the version record. `None` checks nothing.
    work_deadline: float | None = None
    # A worker run's operation claim, checked in the head advance's transaction
    # (`HeadWriter.advance_head`). `None` fences nothing.
    head_fence: HeadFence | None = None


def recording_serve_deps(deps: DefinitionDeps, *, head_store: HeadStore) -> RecordingServeDeps:
    """The `serve_definition` view of `deps`, advancing the heads of `head_store`."""
    base = serve_deps(deps)
    return RecordingServeDeps(
        **{f.name: getattr(base, f.name) for f in fields(base)},
        artifact_store=deps.artifact_store,
        version_writer=deps.version_writer,
        snapshot_reader=deps.snapshot_reader,
        materialise_ledger=deps.materialise_ledger,
        head_store=head_store,
    )


def check_work_deadline(deps: RecordingServeDeps, step: str) -> None:
    """Raise `WorkDeadlinePassed` when `deps.work_deadline` has passed before `step`."""
    if deps.work_deadline is not None and time.monotonic() >= deps.work_deadline:
        raise WorkDeadlinePassed(f"the run's work deadline passed before {step}")


@dataclass(frozen=True)
class SeriesStatisticsFacts:
    """The facts of a stored `series-statistics/1` file the describe stage reads: its observation-group
    count and the numbers folded from it, without the file's bytes
    (`manifest.StatisticsFacts`)."""

    series_count: int
    figures: SeriesFigures


@dataclass(frozen=True)
class _BuildFacts:
    """The members `BuiltVersion` and `LabelledVersion` share: every one but
    `output_profile`, which `LabelledVersion` stores labelled."""

    content_version: str
    frame_sha256: str
    trace: ManifestTrace
    coverage: Coverage
    warnings: tuple[MaterialisationWarning, ...]
    series_statistics: SeriesStatisticsFacts
    dependencies: Dependencies
    series_conversions: Mapping[SeriesKey, SeriesConversion]
    default_scope: tuple[str, ...]
    probe_empty: bool
    latest_years: Mapping[str, LatestYear]
    year_members: Mapping[str, object]
    read_series: Mapping[str, ReadSeries]
    year_totals: Mapping[tuple[str | None, str], YearTotals]
    held_runs: tuple[HeldRun, ...]
    un_blocked: UnBlockedPlaces | None
    component_runs: tuple[_ComponentRun, ...] | None
    frame_record: ArtifactRecord
    statistics_artifact: ArtifactEntryModel
    inventory: tuple[InventoryEntry, ...]
    reporter_policy_key: str
    read_at: datetime
    rows_checked: RowsChecked


@dataclass(frozen=True)
class BuiltVersion(_BuildFacts):
    """What a build hands on once its canonical frame and observation-group statistics are stored
    (`build_version`). It has no frame, no table and no `MaterialisationResult`, so the build's
    reservation ends with the frame freed and the stages after it have nothing.

    The members a manifest, a version record and a judged record read of the materialisation
    (`manifest.MintFacts`) keep `MaterialisationResult`'s names. `un_blocked` is the UN reads a
    plain identity's run recorded as unserved, and `component_runs` what a composite's
    component runs read (`_ComponentRun`). Each is `None` for the other kind of identity. The
    origin reads of the describe stage take them (`origin_findings`, `component_findings`).
    `frame_record` and `statistics_artifact` are the stored canonical frame and statistics, and
    `inventory` the inventory rows their writes owe, which the serve writes once the build's
    reservation ends (`VersionRecordWriter.write_inventory`). `output_profile` is the frame's
    measured profile, whose labels the describe stage reads (`LabelledVersion`).
    `reporter_policy_key` is the key of the overlap policy `warnings`' reporter verdict was
    counted under (`reporter_counts.FramedReporters.policy_key`), which the version row stores.
    `year_members` is the frame's year coverage (`manifest.year_members`), counted from the
    observation groups the `latest` read served while the build had them, so no served table outlives
    the build. `read_at` is when the build began reading its sources, by the store's clock
    (`VersionRecordWriter.refuse_blocked`), which a takedown's block is
    compared with when the version and the run are recorded (`VersionWrite.read_at`), and
    `rows_checked` what the build compared its rows with (`VersionWrite.rows_checked`).
    """

    output_profile: MeasuredProfile


@dataclass(frozen=True)
class LabelledVersion(_BuildFacts):
    """A built version whose output profile's labels are read (`_labelled`), the
    `manifest.MintFacts` the describe and record stages read. `labels_incomplete` says why the
    read failed, `None` when it did not (`labelled_profile`)."""

    output_profile: OutputProfile
    labels_incomplete: LabelsIncomplete | None


def _labelled(
    built: BuiltVersion, *, subject_id: str, enrichment: EnrichmentLookup, deadline: float | None
) -> LabelledVersion:
    """`built` with its output profile's graph fields read through `enrichment`, within
    `deadline` (`labelled_profile`), stating whether every `StatVar` of its frame is one its
    trace resolved (`OutputProfile.stat_vars_within_trace`), which bounds a groupby's groups
    (`groupby.recorded_fold_groups`). Every build's profile is labelled here, once, with
    nothing."""
    profile, labels_incomplete = labelled_profile(
        built.output_profile,
        enrichment=enrichment,
        deadline=deadline,
        subject_id=subject_id,
        content_version=built.content_version,
        resolved_stat_vars=refs_from_resolved_stat_vars(built.trace.resolved_stat_vars),
    )
    facts = {member.name: getattr(built, member.name) for member in fields(_BuildFacts)}
    return LabelledVersion(**facts, output_profile=profile, labels_incomplete=labels_incomplete)


@dataclass(frozen=True)
class DescribedVersion:
    """A built version with what the describe stage read and assembled for its record
    (`describe_version`). `manifest` is the response a call with no rendering answers while
    the version is not on record, with no artefacts.

    `built`'s trace records the places its origin warnings name. `persisted` is the stored
    version and its links when the caller's head names this version (`persisted_state`), else
    `None`. `judged` is how complete the rows are, judged per source against the catalogue
    bound to the mint, with the `held_back` runs judged with it (`manifest.judged_record`),
    `None` when it could not be judged. `provenance_refs` are the provenance refs the rows
    include (`provenance_refs_of`), the composite's provenance. `describer` describes the version in the
    transaction that writes it (`version_descriptions.mint_describers`), `None` when building
    it failed.
    """

    stored: StoredDefinition
    built: LabelledVersion
    manifest: Manifest
    persisted: VersionState | None
    judged: JudgedIncompleteAfter | None
    provenance_refs: list[str]
    describer: VersionDescriber | None


def _mint_citations(
    graph: GraphReader,
    refs: Sequence[str],
    *,
    documented: bool,
    deadline: float | None,
    coverage_index: CoverageIndex | None,
) -> dict[str, SourceCitation]:
    """A mint's `read_source_citations` over `refs`, within `deadline`. A documentation read
    that fails leaves the source's documentation fields empty on the record, so a bundle render
    reads them again (`healed_citation`)."""
    return read_source_citations(
        graph,
        refs,
        catalogue=current_catalogue(),
        deadline=deadline,
        documented=documented,
        coverage_facts_of=coverage_facts_of(coverage_index),
    )


_NO_ORIGIN_FINDINGS = OriginFindings(warnings=(), gaps=())


def build_version(
    *,
    stored: StoredDefinition,
    requests: Sequence[MaterialisationRequest],
    deps: RecordingServeDeps,
    ceiling: int,
    start: BuildStart,
    precomputed_probe: CollectionFacetProbe | None = None,
    coverage_index: CoverageIndex | None = None,
    progress: RowProgress | None = None,
) -> BuiltVersion:
    """Materialise one pinned request or the resolved members of a described-arm spec into one
    frame, version and trace, store its canonical frame and observation-group statistics, and return what
    the stages after the build read (`BuiltVersion`), which has no frame. The caller has a
    ledger reservation of the build charge across this call (`serve_definition`), and the frame
    is freed when it returns.

    A supplied `precomputed_probe` reuses a facet probe the caller already made. `deps.deadline`
    bounds SDMX fetches and graph reads, and `deps.member_concurrency` limits concurrent member
    fetches. `ceiling` is the raw-fetch guard. Role-bearing requests require `coverage_index`.
    its absence raises `MaterialisationUsageError` before fetching. Subject-only requests may
    omit it. `progress` forwards worker progress. Profile CPU is recorded separately from
    materialisation.

    A result whose facet probe was empty (`MaterialisationResult.probe_empty`) refuses here,
    before anything is written, when the UN could not serve its places, the registry
    withholds their data, or the read that would tell failed
    (`origin.refuse_unserved_empty_probe`). Otherwise it is the empty result, with zero rows,
    `empty_result`, and a citation with no source. A member's `default_facet_undefined`
    refusal becomes the UN or registry refusal by the same two checks
    (`origin.refuse_unserved_selection`).

    Every read runs under the identity's pinned provenances
    (`adapter.pinned_provenance_scope`), so a pinned source is admitted before DFO
    precedence. A composite identity's requests materialise per component, each under its
    component identity's pins, and compose into one frame (`materialise_components`), and its
    rows include the composite's provenance. `precomputed_probe` serves a plain identity alone.

    The canonical frame streams into the store from every frame chunk, which counts the
    reporting organisations of an overlapping-accounts dataset it sets side by side
    (`reporter_counts.FramedReporters`) and adds `reporters_combined` to the version's stored
    warnings when it names two or more. A definition that asks for a unit nothing converts its series
    to adds `unit_not_as_stated` (`_unit_warnings`). Then the statistics are stored, both through a
    `deferred` view of the artefact store, whose inventory rows the caller writes once the reservation ends (`BuiltVersion.inventory`). A failed canonical
    frame write logs `CANONICAL_FRAME_STORE_FAILED_MARKER` and propagates. `deps.work_deadline`
    is checked before either write. A build that read source rows an operator named is refused
    before both (`refused_rows`). `start` has those rows, read before the build takes its
    reservation, under which no transaction may run.

    Raises:
        RowsWithheld: The build read such rows.
    """
    materialised = materialise_definition(
        stored=stored,
        requests=requests,
        deps=deps,
        ceiling=ceiling,
        precomputed_probe=precomputed_probe,
        coverage_index=coverage_index,
        progress=progress,
    )
    result = materialised.result
    un_blocked = materialised.un_blocked
    runs = materialised.component_runs
    if start.withheld:
        read = refused_rows(
            (chunk.table for chunk in result.frame_chunks()),
            start.withheld,
            trace=result.trace,
            index=deps.code_index,
            variables=result.output_profile.stat_vars,
        )
        if read is not None:
            raise RowsWithheld(read)
    record_elapsed("profile", result.output_profile_seconds)
    # Beside the SDMX rows the fetch read (`sdmx_rows`), so the timings line states how many of
    # the rows a build fetched it kept.
    count("build_rows_kept", result.coverage.rows)
    check_work_deadline(deps, "storing the canonical frame and the series statistics")
    batch = InventoryBatch()
    artifact_store = deps.artifact_store.deferred(batch)
    reporters = FramedReporters(deps.code_index)
    frame_record = store_canonical_frame(
        result,
        frames=reporters.tap(result.frame_chunks()),
        subject_id=stored.spec_id,
        artifact_store=artifact_store,
    )
    statistics_artifact = render_and_store_series_statistics(
        data=result.series_statistics.data,
        subject_id=stored.spec_id,
        content_version=result.content_version,
        artifact_store=artifact_store,
    )
    return BuiltVersion(
        content_version=result.content_version,
        frame_sha256=result.frame_sha256,
        trace=result.trace,
        coverage=result.coverage,
        warnings=(*result.warnings, *reporters.warnings(), *_unit_warnings(stored, requests)),
        series_statistics=SeriesStatisticsFacts(
            series_count=result.series_statistics.series_count,
            figures=result.series_statistics.figures,
        ),
        output_profile=result.output_profile,
        dependencies=result.dependencies,
        series_conversions=result.series_conversions,
        default_scope=result.default_scope,
        probe_empty=result.probe_empty,
        latest_years=result.latest_years,
        year_members=year_members(result, requests=requests, index=coverage_index),
        read_series=result.read_series,
        year_totals=result.year_totals,
        held_runs=result.held_runs,
        un_blocked=un_blocked,
        component_runs=runs,
        frame_record=frame_record,
        statistics_artifact=statistics_artifact,
        inventory=tuple(batch.entries),
        reporter_policy_key=reporters.policy_key,
        read_at=start.read_at,
        rows_checked=checked_rows(start.withheld, [result.output_profile.stat_vars]),
    )


def _unit_warnings(
    stored: StoredDefinition, requests: Sequence[MaterialisationRequest]
) -> Iterator[MaterialisationWarning]:
    """The warning that the figures of `requests` are not in the unit that `stored` asks for."""
    shape = cast("Mapping[str, object]", stored.identity.get("shape") or {})
    if (caution := other_amounts_caution(requests, shape)) is not None:
        yield cast(
            "MaterialisationWarning",
            {
                "code": caution["code"],
                "severity": caution["severity"],
                "message": caution["detail"],
            },
        )


def store_canonical_frame(
    result: MaterialisationResult,
    *,
    frames: Iterable[Frame],
    subject_id: str,
    artifact_store: ArtifactStore,
) -> ArtifactRecord:
    """Store `frames`, a pass over the canonical frame of `result`
    (`render.render_and_store_canonical_frame`). An `ArtifactStoreError` from its write is
    logged as `CANONICAL_FRAME_STORE_FAILED_MARKER` before it propagates."""
    try:
        return render_and_store_canonical_frame(
            frame_chunks=frames,
            subject_id=subject_id,
            content_version=result.content_version,
            artifact_store=artifact_store,
        )
    except ArtifactStoreError:
        logger.error(
            "%s spec_id=%s content_version=%s",
            CANONICAL_FRAME_STORE_FAILED_MARKER,
            subject_id,
            result.content_version,
            exc_info=True,
        )
        raise


def describe_version(
    built: BuiltVersion,
    *,
    stored: StoredDefinition,
    requests: Sequence[MaterialisationRequest],
    deps: RecordingServeDeps,
    coverage_stamp: str | None = None,
    coverage_index: CoverageIndex | None = None,
    head_content_version: str | None = None,
    documented: bool = True,
) -> DescribedVersion:
    """Describe `built` for its record, with no reservation: read its output profile's
    labels (`_labelled`), a failed read giving a profile without them and its reason, so the
    version is recorded all the same, then read the stored version when
    the caller's head names it (`head_content_version`, `persisted_state`), the citation of
    the sources its numbers come from (`trace_sources.source_refs_of`), with each source's
    documentation only when `documented` and the version is not on record, and the origin
    findings of its reads when it is not on record (`origin_findings`, `component_findings`).
    Then judge its rows (`manifest.judged_record`), count its year coverage
    (`manifest.year_coverage`), assemble its manifest with no artefacts, and read the labels
    its description record names (`version_descriptions.mint_describers`). Every graph read is
    bounded by `deps.deadline`.

    A plain identity's reads run under its pinned provenances
    (`adapter.pinned_provenance_scope`), so the withheld re-reads name no source the pin
    leaves out, and a composite's origin reads under each component identity's. A
    composite's citation identifies its component tables. `coverage_stamp` adds lineage, and
    `coverage_index` is the snapshot materialisation read, for the documentation read and the
    year coverage. A documentation read that fails is recorded on the citation, so the next
    render of the version reads again.
    """
    labelled = _labelled(
        built, subject_id=stored.spec_id, enrichment=deps.enrichment, deadline=deps.deadline
    )
    with (
        pinned_provenance_scope(stored.identity, code_index=deps.code_index)
        if labelled.component_runs is None
        else nullcontext()
    ):
        persisted = persisted_state(
            deps.snapshot_reader,
            subject_id=stored.spec_id,
            content_version=labelled.content_version,
            head_content_version=head_content_version,
        )
        citation_refs = source_refs_of(labelled.trace)
        with phase("citation"):
            source_citations = _mint_citations(
                deps.graph,
                citation_refs,
                documented=documented and persisted is None,
                deadline=deps.deadline,
                coverage_index=coverage_index,
            )
        # A version on record serves the origin findings it recorded (`persisted_manifest`).
        if persisted is not None:
            origin = _NO_ORIGIN_FINDINGS
        elif labelled.component_runs is not None:
            origin = component_findings(
                labelled.component_runs,
                graph=deps.graph,
                code_index=deps.code_index,
                deadline=deps.deadline,
                coverage_index=coverage_index,
            )
        else:
            assert labelled.un_blocked is not None
            origin = origin_findings(
                requests,
                probe_empty=labelled.probe_empty,
                coverage=labelled.coverage,
                default_scope=labelled.default_scope,
                un_blocked=labelled.un_blocked,
                graph=deps.graph,
                deadline=deps.deadline,
                coverage_index=coverage_index,
                code_index=deps.code_index,
            )
        # Every manifest built from `labelled` records the places those warnings name.
        labelled = replace(
            labelled,
            trace=replace(
                labelled.trace, origin_gaps=tuple(gap.as_trace_entry() for gap in origin.gaps)
            ),
        )
        judged = judged_record(labelled, requests=requests)
        years = year_coverage(
            labelled, requests=requests, members=labelled.year_members, judged=judged
        )
        manifest = assemble_manifest(
            stored=stored,
            materialisation=labelled,
            artifacts=[],
            provenance_refs=citation_refs,
            source_citations=source_citations,
            prepared_at=prepared_now(),
            capability_version=deps.capability_version,
            materialiser_build=deps.materialiser_build,
            code_index=deps.code_index,
            settings=deps.settings,
            extra_warnings=origin.warnings,
            coverage_stamp=coverage_stamp,
            year_coverage=years,
        )
    described = DescribedVersion(
        stored=stored,
        built=labelled,
        manifest=manifest,
        persisted=persisted,
        judged=judged,
        provenance_refs=provenance_refs_of(labelled.trace.facets),
        describer=None,
    )
    describers = mint_describers(
        _base_record(described, artifacts=()),
        figures=labelled.series_statistics.figures,
        collapsed=None,
        code_index=deps.code_index,
        enrichment=deps.enrichment,
        deadline=deps.deadline,
    )
    return replace(described, describer=describers.version)


@dataclass(frozen=True)
class ServedDefinition:
    """A serve's response, the head its run advanced to, `None` when a concurrent writer
    advanced it first, the member family the run's trace states, and the raw version the run
    materialised, which the response is or was derived from. The response states that family
    whatever version it serves, derived ones included, and whichever writer won the head."""

    manifest: Manifest
    head: SubjectHead | None
    family: StatedFamily
    content_version: str


class RowsWithheld(Exception):
    """A build read `rows`, which an operator named as wrong. It leaves the build's reservation,
    under which no transaction may run, before the refusal that names the version taken down is
    read (`VersionRecordWriter.rows_refusal`)."""

    def __init__(self, rows: WithheldRows) -> None:
        super().__init__(rows)
        self.rows = rows


class ScopeFellBack(Exception):
    """A rebuild took the countries with data because a read of the full list of places timed
    out or failed, and the head it would replace has the full list and can answer, so nothing
    was recorded."""


def serve_definition(
    *,
    stored: StoredDefinition,
    requests: Sequence[MaterialisationRequest],
    deps: RecordingServeDeps,
    trigger: Trigger,
    start: BuildStart,
    trace_id: str | None = None,
    expected_head: SubjectHead | None = None,
    precomputed_probe: CollectionFacetProbe | None = None,
    ceiling: int | None = None,
    coverage_stamp: str | None = None,
    coverage_index: CoverageIndex | None = None,
    progress: RowProgress | None = None,
    keep_head: Callable[[], bool] | None = None,
) -> ServedDefinition:
    """Build the version (`build_version`), describe it (`describe_version`) and record it with
    its canonical frame and statistics, then record the run as a materialisation under
    `trigger`, advancing the head in the same transaction as that record. It renders nothing
    and returns the described manifest with no artefacts, or the stored body
    (`persisted_manifest`) when the version is on record. The caller reads the head and passes
    it as `expected_head` (`None` for no head). The head advances only while it names the run
    `expected_head` names, and the describe stage reads the stored version only when that head
    names the result. `start`, `precomputed_probe` and `progress` are forwarded.

    `ceiling` overrides the raw-fetch guard. `None` uses `deps.ceiling`. `coverage_stamp` adds
    manifest lineage, while `coverage_index` feeds materialisation.

    The build has one ledger reservation of the build charge, waiting up to the earlier of
    `settings.materialise_wait_seconds` and `deps.deadline`. A full ledger, or a swap that
    replaced the request's bound release, raises retryable `MintBackpressure` (503) before
    anything is fetched. The build returns a `BuiltVersion`, which has no frame, so the frame
    is freed before the reservation is given back, and the describe and record stages, which
    wait on the graph and the store, have nothing. The inventory rows the build's stores owe are
    written before the describe stage, whatever the work deadline says (`_record_inventory`), so
    a work deadline that passed during the build, or a describe or record stage that raises,
    leaves the stored bytes inventoried.

    Raises:
        ScopeFellBack: The run's default place scope was the countries fallback
            (`Dependencies.scope_unsettled`) and `keep_head`, asked only then, says the head
            stays. No version or run is recorded.
        RowsWithheld: The build read source rows an operator named. Nothing is stored.
    """
    with bounded_materialise_slot(
        deps.materialise_ledger,
        charge=pricing.build(deps.settings.materialise_build_charge_bytes),
        wait_seconds=deps.settings.materialise_wait_seconds,
        deadline=deps.deadline,
    ):
        built = build_version(
            stored=stored,
            requests=requests,
            deps=deps,
            ceiling=ceiling if ceiling is not None else deps.ceiling,
            start=start,
            precomputed_probe=precomputed_probe,
            coverage_index=coverage_index,
            progress=progress,
        )
    _record_inventory(built, subject_id=stored.spec_id, deps=deps)
    if built.dependencies.scope_unsettled and keep_head is not None and keep_head():
        raise ScopeFellBack(stored.spec_id)
    described = describe_version(
        built,
        stored=stored,
        requests=requests,
        deps=deps,
        coverage_stamp=coverage_stamp,
        coverage_index=coverage_index,
        head_content_version=expected_head.content_version if expected_head is not None else None,
    )
    metrics = current_metrics.get()
    manifest, created, revocation = record_version(described, deps=deps, trace_id=trace_id)
    head = _record_run(
        described,
        deps=deps,
        trigger=trigger,
        trace_id=trace_id,
        coverage_stamp=coverage_stamp,
        expected_materialisation_id=(
            expected_head.materialisation_id if expected_head is not None else None
        ),
    )
    if revocation is not None:
        raise SnapshotRevoked(
            id=stored.spec_id, content_version=built.content_version, reason=revocation.reason
        )
    if metrics is not None and created and head is not None:
        metrics.fields.update(built_subject=stored.spec_id, built_version=built.content_version)
    return ServedDefinition(
        manifest=manifest,
        head=head,
        family=built.trace.family_statement,
        content_version=built.content_version,
    )


def _record_inventory(built: BuiltVersion, *, subject_id: str, deps: RecordingServeDeps) -> None:
    """Write the inventory rows `built`'s stores owe in their transaction
    (`VersionRecordWriter.write_inventory`), for `subject_id`, whatever the work deadline says,
    since the bytes are already stored, then check the deadline. The version write links
    them."""
    if built.inventory:
        with phase("record"):
            deps.version_writer.write_inventory(
                built.inventory, subject_id=subject_id, content_version=built.content_version
            )
    check_work_deadline(deps, "describing the version")


def _base_record(
    described: DescribedVersion,
    *,
    artifacts: Sequence[ArtifactRecord],
    describer: VersionDescriber | None = None,
) -> VersionRecord:
    """The version record of `described`, linking `artifacts` and described by `describer`.
    It takes the stored body when the version is on record (`DescribedVersion.persisted`),
    else this call's. A stored body whose year coverage was never counted
    (`year_coverage_counted`) takes this call's year members, every stored body takes this
    call's judged record (`_judged_facts`), which the write stores on the version unless an
    older build judged it than the one that judged the stored record
    (`VersionRecordWriter.write_version`), and every stored body takes the reads this call's
    build made of the frame again (`with_rebuilt_reads`), which the write stores too unless
    the stored record was judged by a later build than this call's judgement, or this call
    judged none (`VersionWrite.judged_built_at`)."""
    judged = described.judged
    record = definition_version_record(
        manifest=described.manifest,
        stored=described.stored,
        materialisation=described.built,
        artifacts=[],
        record_only_artifacts=artifacts,
        incomplete_after=None if judged is None else judged.entries,
        incomplete_after_built_at=None if judged is None else judged.built_at,
        labels_incomplete=described.built.labels_incomplete,
        reporter_policy_key=described.built.reporter_policy_key,
    )
    record = replace(record, describer=describer)
    persisted = described.persisted
    if persisted is None:
        return record
    facts = persisted.version.facts
    if not isinstance(facts, ManifestFacts):
        return replace(record, facts=facts)
    if not year_coverage_counted(facts.coverage):
        assert isinstance(record.facts, ManifestFacts)
        stored_runs = facts.coverage.get("held_back")
        coverage = with_held_back(
            record.facts.coverage,
            cast("Sequence[Mapping[str, object]]", stored_runs or []),
        )
        facts = replace(facts, coverage=coverage)
    assert isinstance(record.facts, ManifestFacts)
    return replace(record, facts=_judged_facts(with_rebuilt_reads(facts, record.facts), judged))


def with_rebuilt_reads(stored: ManifestFacts, rebuilt: ManifestFacts) -> ManifestFacts:
    """`stored` with what a build of the same frame reads again (`rebuilt`): the members its
    trace resolved (`resolved_stat_vars`) and the rows its coverage counts (`rows`), each where
    `rebuilt` states it, and `rebuilt`'s output profile and marker (`labels_incomplete`) only
    when the stored profile's labels were not read and `rebuilt`'s were. Every other pair keeps
    the stored profile and marker, so a build whose label read failed never puts its
    profile over a stored one. A rebuild exists to replace what the stored record cannot serve,
    such as a trace written before traces included the members, and the write stores the members
    and rows on the version (`version_store._refresh_rebuilt_reads`), and the profile it takes
    here (`version_store._refresh_labelled_profile`). The reporter verdict is `rebuilt`'s, in
    place of the stored one: the build counted the frame's reporters under the policy the
    record is stamped with, and the write stores the two together. So is the warning that the
    figures are not in the unit asked for (`version_store.refresh_rebuilt_warnings`).

    A kept profile takes `rebuilt`'s word on whether every `StatVar` of the frame is among the
    members (`OutputProfile.stat_vars_within_trace`) with those members, since the stored
    word was said of the members they replace (`with_stat_vars_within_trace`)."""
    trace, coverage = dict(stored.trace), dict(stored.coverage)
    profile = stored.output_profile
    if "resolved_stat_vars" in rebuilt.trace:
        trace["resolved_stat_vars"] = rebuilt.trace["resolved_stat_vars"]
        profile = with_stat_vars_within_trace(profile, of=rebuilt.output_profile)
    if "rows" in rebuilt.coverage:
        coverage["rows"] = rebuilt.coverage["rows"]
    warnings = with_rebuilt_warnings(stored.warnings, rebuilt.warnings)
    stored = replace(
        stored, trace=trace, coverage=coverage, output_profile=profile, warnings=warnings
    )
    if stored.labels_incomplete is None or rebuilt.labels_incomplete is not None:
        return stored
    return replace(stored, output_profile=rebuilt.output_profile, labels_incomplete=None)


def _judged_facts(facts: ManifestFacts, judged: JudgedIncompleteAfter | None) -> ManifestFacts:
    """`facts`, a stored version's, stating `judged`, this call's judged record, in place of
    their `incomplete_after`, the build that judged it and `coverage.held_back`, as they
    stand when this call judged none. The frame's rows can be the same while its sources'
    partial marks moved, so a version stored before versions stated runs, or under an earlier
    mark, states this call's."""
    if judged is None:
        return facts
    return replace(
        facts,
        coverage=with_held_back(facts.coverage, judged.held_back or []),
        incomplete_after=judged.entries,
        incomplete_after_built_at=judged.built_at,
    )


def record_version(
    described: DescribedVersion, *, deps: RecordingServeDeps, trace_id: str | None
) -> tuple[Manifest, bool, Revocation | None]:
    """Write the version record of `described` and its canonical frame and statistics links in
    one transaction (`VersionRecordWriter.write_version`). Return the manifest, whether this
    call inserted the version, and the version's revocation. An insert returns the described
    manifest. If the version was already on record or a concurrent mint inserted it, return the
    stored body (`persisted_manifest`) with the options its stored profile offers
    (`recorded_output_options`)."""
    built = described.built
    check_work_deadline(deps, "recording the version")
    with phase("record"):
        written = deps.version_writer.write_version(
            VersionWrite(
                record=_base_record(
                    described,
                    artifacts=_option_free(built.statistics_artifact, built.frame_record),
                    describer=described.describer,
                ),
                judged_built_at=None if described.judged is None else described.judged.built_at,
                read_at=built.read_at,
                rows_checked=built.rows_checked,
            ),
            trace_id=trace_id,
        )
    if written.created:
        return described.manifest, True, written.state.revocation
    stored = written.state.version
    served = described.manifest.model_copy(
        update={
            "output_options": recorded_output_options(
                stored,
                served=described.manifest.output_options,
                capability_version=deps.capability_version,
                materialiser_build=deps.materialiser_build,
                code_index=deps.code_index,
                settings=deps.settings,
            )
        }
    )
    return persisted_manifest(stored=stored, served=served), False, written.state.revocation


def _option_free(
    statistics_artifact: ArtifactEntryModel, frame_record: ArtifactRecord
) -> tuple[ArtifactRecord, ...]:
    """The artefacts every write links, whoever recorded the version. They are the observation-group statistics
    and the canonical frame."""
    return (_artifact_record(statistics_artifact), frame_record)


def _artifact_record(artifact: ArtifactEntryModel) -> ArtifactRecord:
    """The link of `artifact`, rendered by this call, under the key its `enrichment_stamp`
    salts (`versions.link_digest`)."""
    return ArtifactRecord(
        artifact_digest=artifact.artifact_digest,
        rendering=artifact.rendering,
        media_type=artifact.media_type,
        enrichment_digest=link_digest(artifact.rendering, stamp=artifact.enrichment_stamp),
        move_facts=artifact.stored_move_facts(),
    )


def measured_derived_profile(
    derived: DerivedVersion, *, parties: Mapping[str, PartyRow]
) -> MeasuredProfile:
    """The output profile of `derived`'s frame over its role columns, its graph fields still
    to read (`MeasuredProfile.labelled`)."""
    return measure_output_profile_from_chunks(
        derived.frame_chunks, role_columns=derived.role_columns, parties=parties
    )


def materialisation_record(
    described: DescribedVersion,
    *,
    deps: RecordingServeDeps,
    trigger: Trigger,
    trace_id: str | None,
    coverage_stamp: str | None,
) -> MaterialisationRecord:
    """The `datasets.materialisation` row of the run in `described`."""
    built = described.built
    trace = built.trace
    return MaterialisationRecord(
        subject_id=described.stored.spec_id,
        content_version=built.content_version,
        trigger=trigger,
        materialiser_build=deps.materialiser_build,
        frame_grammar_version=trace.frame_grammar_version,
        code_index_stamp=deps.code_index.stamp.content_hash,
        origin_catalogue_build_id=catalogue_build_id(),
        coverage_stamp=coverage_stamp,
        graph_generation=trace.graph_revision,
        dependencies=built.dependencies.as_json(),
        selection={"facets": list(trace.facets)},
        conversion={"entries": list(trace.conversion)} if trace.conversion is not None else None,
        trace_id=trace_id,
        read_at=built.read_at,
    )


def _record_run(
    described: DescribedVersion,
    *,
    deps: RecordingServeDeps,
    trigger: Trigger,
    trace_id: str | None,
    coverage_stamp: str | None,
    expected_materialisation_id: int | None,
) -> SubjectHead | None:
    """Record the run and advance the subject's head to its version, with the family its trace
    states and the member-resolution inputs it was resolved under (`adapter.family_basis`), by
    compare-and-set on the observed run in the same transaction, returning the head written. A
    lost race keeps the run's row, leaves the head the winner wrote, and returns `None`. An invalid worker `deps.head_fence` raises `HeadFenceLost` before either write."""
    built = described.built
    with phase("head_advance"):
        materialisation = materialisation_record(
            described,
            deps=deps,
            trigger=trigger,
            trace_id=trace_id,
            coverage_stamp=coverage_stamp,
        )
        written = deps.head_store.advance_head(
            materialisation=materialisation,
            family=built.trace.family_statement,
            basis=family_basis(deps),
            expected_materialisation_id=expected_materialisation_id,
            fence=deps.head_fence,
        )
    if written is None:
        logger.debug(
            "head advance lost the race spec_id=%s expected_materialisation_id=%s "
            "content_version=%s",
            materialisation.subject_id,
            expected_materialisation_id,
            built.content_version,
        )
    return written


def persisted_state(
    snapshot_reader: SnapshotReader | None,
    *,
    subject_id: str,
    content_version: str,
    head_content_version: str | None,
) -> VersionState | None:
    """The stored version and its linked locations when the head names `content_version`, so
    the version is on record, else `None` with no read.

    A version on record that the head does not name, such as one a concurrent first mint recently
    recorded, is found by the write transaction instead (`VersionRecordWriter.write_version`).
    """
    if snapshot_reader is None or content_version != head_content_version:
        return None
    with phase("snapshot_read"):
        return snapshot_reader.read_version_state(subject_id, content_version)


def persisted_response(
    *,
    subject_id: str,
    persisted: StoredVersion,
    locations: Sequence[StoredArtifactLocation],
    served: Manifest,
    reshape_warnings: Sequence[WarningModel],
    now: datetime,
    enrichment_digest: str | None,
    move_facts_stamp: str | None = None,
) -> Manifest:
    """What a write returns when its version record already existed: the stored version.

    The response then equals a snapshot read of that version (`persisted_manifest`).
    `persisted` is the stored record and `locations` the locations linked to it, read after
    this write's links.

    The record stays as stored. The write still links this call's artefacts, each
    under its `rendering_key`. An existing key keeps its artefact while that one is
    servable, and the response lists whichever the store links (`with_linked_artifacts`).
    `enrichment_digest` and `move_facts_stamp` are `with_linked_artifacts`'s.
    """
    return with_linked_artifacts(
        persisted_manifest(stored=persisted, served=served, reshape_warnings=reshape_warnings),
        subject_id=subject_id,
        locations=locations,
        now=now,
        enrichment_digest=enrichment_digest,
        move_facts_stamp=move_facts_stamp,
        judged=stored_judged(persisted),
    )


def with_linked_artifacts(
    manifest: Manifest,
    *,
    subject_id: str,
    locations: Sequence[StoredArtifactLocation],
    now: datetime,
    enrichment_digest: str | None,
    move_facts_stamp: str | None = None,
    judged: str | None = None,
) -> Manifest:
    """`manifest` with each artefact replaced by the one linked under its rendering key in
    `locations`, the version's linked locations, when that one is servable
    (`select_servable_locations`), listed as a snapshot read lists it. An artefact whose key
    has no servable link stays as this call rendered it. An incomplete artefact
    (`incomplete_artifact`) gives way to a servable artefact linked under its complete
    rendering, and otherwise to the one linked under the version being served.

    `enrichment_digest` is the serving code index's (`CodeIndex.enrichment_digest`). A file
    with party-kind cells is looked up under the keys it salts
    (`version_store.current_rendering_keys`), so one linked under an older digest is not
    listed: this call's render of it, linked under the current one, is. Each listed file
    includes the digest as its `enrichment_stamp` when it contains party-kind cells read under it
    (`render.stored_artifact_entry`), as this call's render does. With no digest the keys are
    unsalted and no file includes a stamp.

    A linked artefact stays linked while it is servable, so every mint, re-mint and head hit of
    a version lists the same bytes under one key, whatever this call's render read from the
    graph; once it is not, the next linked render replaces it (`version_store`). Every write
    renders from the stored record, so a linked artefact includes the record's `prepared_at` and
    citation whichever writer linked it. A linked artefact includes the move facts stored for its
    bytes under `move_facts_stamp`, the serving code index's (`move_facts.facts_stamp`), and
    the judged digest this call's render read under, else `judged`, the version's
    (`move_facts.stored_judged`), or this call's when none is stored under that key and it
    has the bytes this call rendered.
    """
    if not manifest.artifacts:
        return manifest
    servable = {
        location.rendering_key: location
        for location in select_servable_locations(locations, now=now)
    }
    artifacts: list[ArtifactEntryModel] = []
    for artifact in manifest.artifacts:
        location = next(
            (
                servable[key]
                for rendering in (complete_rendering(artifact.rendering), artifact.rendering)
                for key in current_rendering_keys(rendering, enrichment_digest)
                if key in servable
            ),
            None,
        )
        if location is None:
            artifacts.append(artifact)
            continue
        read_under = artifact.move_facts_judged or judged
        linked = stored_artifact_entry(
            location,
            subject_id=subject_id,
            content_version=manifest.content_version,
            enrichment_digest=enrichment_digest,
            facts_key=(
                FactsKey(stamp=move_facts_stamp, judged=read_under)
                if move_facts_stamp is not None and read_under is not None
                else None
            ),
        )
        if (
            linked.move_facts_stamp is None
            and artifact.move_facts_stamp is not None
            and linked.artifact_digest == artifact.artifact_digest
        ):
            # The same bytes have the same frame, whose facts this call read.
            linked = linked.model_copy(
                update={
                    "move_facts": artifact.move_facts,
                    "move_facts_stamp": artifact.move_facts_stamp,
                    "move_facts_judged": artifact.move_facts_judged,
                }
            )
        artifacts.append(linked)
    return manifest.model_copy(update={"artifacts": artifacts})


def incomplete_artifact(
    artifact: ArtifactEntryModel,
    *,
    subject_id: str,
    content_version: str,
    refs: Sequence[str],
    documentation_complete: bool,
    labels_complete: bool,
) -> ArtifactEntryModel:
    """`artifact`, rendered with a failed graph metadata read, under its incomplete rendering
    (`render.incomplete_rendering`), with a `BUNDLE_LINKED_INCOMPLETE_MARKER` warning logged.

    The caller links it under that rendering, so the download link the response lists
    resolves and the digest can be pinned. No request's rendering key matches it, so the next
    render of the version reads the graph again and links a complete artefact beside it.
    """
    logger.warning(
        "%s subject_id=%s content_version=%s refs=%s documentation_read_complete=%s "
        "label_read_complete=%s",
        BUNDLE_LINKED_INCOMPLETE_MARKER,
        subject_id,
        content_version,
        list(refs),
        documentation_complete,
        labels_complete,
    )
    return artifact.model_copy(update={"rendering": incomplete_rendering(artifact.rendering)})


def derived_statistics_file(
    derived: DerivedVersion, *, continuing: Sequence[ContinuedSeries]
) -> SeriesStatisticsFile:
    """The `series-statistics/1` file of `derived`'s frame, one statistics table per chunk,
    with `continuing` the continuations of its base's observation groups."""
    sink = SeriesStatisticsSink(continuing=continuing)
    for chunk in derived.frame_chunks():
        sink.write(compute_series_statistics_table(chunk))
    return sink.finish()
