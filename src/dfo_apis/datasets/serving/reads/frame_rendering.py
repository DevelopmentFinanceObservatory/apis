"""`serve_current` serves the current version of a served definition. Every entry point that
can materialise calls it: the mint, `GET /api/datasets/{id}`, `/options`, the frame refresh,
and the operations worker.

`serve_current` owns the head rule. It reads the subject's head, decides whether the head is
current, and either serves the stored version the head names or materialises, records the
version and the run (`versions.MaterialisationRecord`), and advances the head by
compare-and-set in the run's transaction (`HeadStore.advance_head`). Every head,
version, and operation is keyed on the served definition's `spec_id`, the one
`kinds.spec_id.resolve_served_definition` returns.

A head whose run was keyed on an import (`imported_data`, the release's import key that
`dfo_data_tools.materialise.run.dependencies.run_imported_data` records) rebuilds once the bound graph release
includes another key, inside the recheck window or past it. Otherwise a head is current for
`head_recheck_interval` after it was confirmed, with no read. Past that window, a head whose
`materialised_at` is older than its maximum age rebuilds: `head_max_age`, or
`head_imported_data_max_age_seconds` for a head keyed on the bound release's import.
Otherwise one graph read of the `lastDataRefreshDate` of every source and conversion source the head's
dependency fingerprint names builds the fingerprint a run would record now
(`dfo_data_tools.materialise.run.dependencies.refreshed_dependencies`), and `dependency_changes` compares it with
the head's source by source: a match confirms and serves the head, a difference rebuilds. A
head with no fingerprint rebuilds once. The fingerprint of a `latest` head also has the year
the coverage index elected for each member, and the check elects again from the call's
coverage snapshot over the run's counted observation groups, so the head rebuilds when the index elects
another year. A `latest` head whose fingerprint records no year rebuilds once when the index
elects one for a member, and remains valid when it elects none, as for a member outside the index. A
current head whose version is a frame of one year stored before versions recorded year coverage
(`manifest_models.year_coverage_counted`) rebuilds once too, inside the recheck window or past
it, and the rebuild stores that coverage on the version when it makes the same one
(`version_store.LiveVersionRecordWriter`). The graph serving revision is never compared, since it
moves on every graph restart, and neither is the member family the definition admits, since the
run's bytes depend only on the members it serves. A confirmation stores the family the check
resolved on the head, and each run stores a new result with the confirmation it was stated at and the
basis it was resolved under (`adapter.family_basis`). The family decides no freshness. A head
serve states the head's family only while it was stated at the head's `confirmed_at` under the
serving basis, and states it unknown otherwise, as on a head written before families were
recorded, one an image recording no family moved, or one whose family another basis resolved. The
head's next recheck or run states it afresh. A rebuild states its run's family
(`ServedDefinition.family`), derived renderings included. Both replace the version record's, which
keeps the first mint's. A rebuild materialises the definition (`serve.serve_definition`), sharing
one rebuild per subject in this process (`admission.RebuildFlights`), and breaks a single-place
facet tie on the process's whole-variable breadth (`DefinitionDeps.variable_breadth`).

A call with no rendering (`options` `None`, the `/options` route) loads the head's version
without its artefacts. A rebuild records the version, its canonical frame and statistics, and
advances the head, rendering nothing (`serve.serve_definition`). Once its shared turn has ended,
a call that asks for a rendering answers from the version its rebuild recorded as a head hit
answers (`_minted_rendering`), so a first mint, a re-mint and a mint that lost a concurrent write
render through one path. A head hit whose requested rendering is not linked renders it from the
stored frame (`render.servable_frame_location`) under a separate ledger reservation.
`serve_fresh_head` answers from a current head alone and never renders, so it runs on the read
executor and hands every other call to the work executor. `serve_stored_head`, which the GET uses,
also answers from a head past the recheck window, up to `head_serve_stale_max_age_seconds` since
its last materialisation, and submits the head's check to the worker as an operation
(`operations.head_check`), whose run is `serve_current`. A check that failed for good hands
the GET to the work executor.

Each serve sets the `trigger` and `served_from` labels of the call's `datasets.timings` line, the
`rebuild_reason` label of a rebuild, and starts the counts the clients, the store, the signer and
the ledger wait add to (`dfo_data_tools.platform.telemetry.timings.count`): `sdmx_requests`, `graph_requests`,
`db_transactions`, `sign_blob_calls` and `permit_wait_ms`. `sdmx_requests` counts every SDMX
request sent, hedge duplicates included. A read that hedges also counts `sdmx_hedges`, the
duplicates' share, and `sdmx_hedge_wins`, the duplicates whose 2xx CSV response won
(`SdmxClient`). The reason is the fingerprint members that differed, joined by commas
(`dependency_changes`), `schema` for a head with no readable fingerprint, `imported_data`
for a head keyed on an import the bound release does not include, `max_age`, `no_head`,
`labels_incomplete` for a head whose version's profile labels were not read, at most once per
recheck window (`_labels_repair_due`), or `unservable` for a current head that cannot answer the
call.

A rebuild whose trigger is not `worker`, which ran on a request thread and won the head, queues
the render ahead from the raw version it materialised for the worker once the head's transaction
has committed,
when an analysis root read a rendering of the dataset within the render-ahead window
(`operations.render_ahead_queue`). A worker run renders ahead itself.
"""

from __future__ import annotations

import functools
import hashlib
import io
import logging
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from typing import TypeGuard, cast

from dfo_frame_grammar import Frame

from dfo_apis.datasets.admission import pricing
from dfo_apis.datasets.admission.admission import (
    RebuildFlights,
    bounded_materialise_slot,
    elected_provenances,
    identity_role_keys,
    refuse_excel_over_estimate,
    refuse_excel_over_stored_rows,
    refuse_inline_over_ceiling,
    sync_estimate,
    within_sync_budget,
    xlsx_splits_totals,
)
from dfo_apis.datasets.admission.ledger import ByteLedger, holding
from dfo_apis.datasets.admission.pricing import Price
from dfo_apis.datasets.frames.default_enrichment import coverage_roles, resolve_enrichment
from dfo_apis.datasets.frames.groupby import (
    SUMMED_READ_BY,
    recorded_fold_groups,
    recorded_stat_var_bound,
    refuse_stored_mixed_latest_sum,
)
from dfo_apis.datasets.frames.move_facts import (
    coverage_key,
    facts_stamp,
    served_partial_years,
    stored_judged,
)
from dfo_apis.datasets.frames.output_options import derive_output_options
from dfo_apis.datasets.frames.party_totals import PartyTotalsCut
from dfo_apis.datasets.frames.query_options import encode_query_options
from dfo_apis.datasets.identities.adapter import (
    definition_read_scope,
    family_basis,
    identity_composite,
)
from dfo_apis.datasets.render.collapse import (
    member_coverage,
)
from dfo_apis.datasets.render.recorded_rendering import serving_frames
from dfo_apis.datasets.render.render_and_store import (
    RenderedDefinition,
    render_and_store,
    render_and_store_canonical_frame,
    render_and_store_series_statistics,
    states_move_facts,
)
from dfo_apis.datasets.render.renditions import (
    artifact_rendering_keys,
    is_incomplete_rendering,
    refuse_frame1_past_decode_bound,
    resolved_rendering_keys,
    servable_frame_location,
    stored_frame_location,
    stored_frame_sha256,
)
from dfo_apis.datasets.render.reporter_counts import FramedReporters
from dfo_apis.datasets.render.reshape import (
    DerivedVersion,
    FrameMode,
    entity_roles,
    is_statistics_rendering,
)
from dfo_apis.datasets.render.streaming import (
    refuse_pivot_over_stored_caps,
)
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.runtime.timings import count, label, phase
from dfo_apis.datasets.serving.operations.head_check import (
    HeadFreshness,
    head_check_operation,
    request_head_check,
    submit_head_check,
)
from dfo_apis.datasets.serving.operations.move_facts_sweep import SweptFiles
from dfo_apis.datasets.serving.operations.render_ahead_queue import queue_render_ahead
from dfo_apis.datasets.serving.operations.renewal import renew_location
from dfo_apis.datasets.serving.operations.store import (
    NullOperationStore,
    OperationBacklogFull,
    OperationStore,
)
from dfo_apis.datasets.serving.operations.submit import OperationSubmitted, submit_over_budget
from dfo_apis.datasets.serving.operations.task_client import NullTaskClient, TaskClient
from dfo_apis.datasets.serving.operations.task_create_pool import InlineTaskCreates, TaskCreates
from dfo_apis.datasets.serving.reads.move_facts_refill import queue_move_facts_refill
from dfo_apis.datasets.serving.reads.serve import (
    ServedDefinition,
    ServeDeps,
    bundle_citations,
    derived_statistics_file,
    incomplete_artifact,
    labelled_profile,
    measured_derived_profile,
    persisted_response,
    raw_fetch_guard,
    refs_from_resolved_stat_vars,
    serve_definition,
    with_linked_artifacts,
)
from dfo_apis.datasets.serving.reads.snapshots import (
    read_snapshot_currency,
    read_snapshot_manifest,
    read_stored_version,
)
from dfo_apis.datasets.versions.manifests.manifest import (
    collapsed_head_manifest,
    collapsed_incomplete_after,
    frame_code_systems,
    merged_warnings,
    provenance_refs_of,
    record_collapsed_head_version,
    recorded_output_options,
    reshape_warning_models,
    source_refs_of,
    stored_manifest_facts,
    stored_output_profile,
)
from dfo_apis.datasets.versions.manifests.version_descriptions import collapse_describer
from dfo_apis.datasets.wire.capabilities import build_capabilities
from dfo_apis.datasets.wire.codes.materialise import ExcludedByRegistry
from dfo_apis.datasets.wire.models.manifest import (
    ArtifactEntryModel,
    CitationSource,
    Manifest,
    WarningModel,
    year_coverage_counted,
)
from dfo_apis.datasets.wire.models.mint import GroupbyOptions, MintOptions
from dfo_apis.datasets.wire.records.versions import (
    ArtifactRecord,
    HeadFence,
    HeadStore,
    NullHeadWriter,
    NullVersionRecordWriter,
    SubjectHead,
    Trigger,
    VersionLister,
    VersionRecordWriter,
    link_digest,
    rendering_stamp,
)
from dfo_apis.datasets.wire.refusals.store_errors import DatasetsStoreUnavailable, read_stored_frame
from dfo_apis.datasets.wire.warnings import REPORTER_CODES
from dfo_apis.stores.artifacts.errors import ArtifactIntegrityError, ArtifactNotFoundError
from dfo_apis.stores.artifacts.inventory import InventoryBatch
from dfo_apis.stores.artifacts.store import ArtifactSink, ArtifactStore, StoredArtifact, Tier
from dfo_apis.stores.database.clock import Clock, utc_now
from dfo_apis.stores.dataset_records.snapshot import (
    ManifestFacts,
    SnapshotReader,
    StoredArtifactLocation,
    StoredVersion,
    select_servable_locations,
    stamped_reader,
)
from dfo_apis.stores.specs.reader import SpecReader, StoredDefinition
from dfo_apis.stores.specs.registry import SpecRegistry
from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from dfo_data_tools.indexes.binding.release import bound_release_or_none, current_release
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.series_coverage.coverage_types import Estimate
from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot, ServedCoverage
from dfo_data_tools.indexes.statvar_members.cache import MemberEnumerator
from dfo_data_tools.materialise.download.bundle import ReproducingCall
from dfo_data_tools.materialise.facets.candidates import (
    VariableBreadthReader,
    bound_variable_breadth,
)
from dfo_data_tools.materialise.frames.statistics import SeriesFigures
from dfo_data_tools.materialise.output.formats import frame_entity_columns
from dfo_data_tools.materialise.output.profile import MeasuredProfile, OutputProfile
from dfo_data_tools.materialise.output.projection import totals_axes
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from dfo_data_tools.materialise.reads.enrichment import (
    EnrichmentLookup,
)
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.materialise.run.dependencies import (
    decode_dependencies,
    dependency_changes,
    refreshed_dependencies,
    run_imported_data,
    serves_several_latest_periods,
    unstamped_donor_membership,
)
from dfo_data_tools.materialise.run.request import (
    MaterialisationRequest,
    definition_family,
)
from dfo_data_tools.materialise.vocabulary.codes import MaterialisationWarning
from dfo_data_tools.materialise.vocabulary.continued_series import continued_series_of_trace
from dfo_data_tools.materialise.vocabulary.errors import (
    DefaultFacetUndefinedError,
    FacetNotAvailableError,
)
from dfo_data_tools.materialise.vocabulary.progress import (
    RowProgress,
)
from dfo_data_tools.materialise.vocabulary.trace import (
    StatedFamily,
    family_stated_at,
    stated_five_tuples,
    with_family,
)
from dfo_data_tools.platform.wire.problem import Refusal

logger = logging.getLogger(__name__)


@dataclass(kw_only=True)
class DefinitionDeps:
    """What `serve_current` and the definition, refresh, and worker paths read and write.

    Serving updates `head_store` and `version_writer`, and `registry` registers a served
    identity `kinds.spec_id.resolve_served_definition` finds unregistered.
    `doors.definition.definition_deps` builds one per request from the surface's `Deps`, the
    mint builds one from its `MintDeps`, and the worker builds a separate one.
    """

    registry: SpecRegistry
    spec_reader: SpecReader
    graph: GraphReader
    sdmx: SdmxClient
    artifact_store: ArtifactStore
    materialiser_build: str
    capability_version: str
    ceiling: int
    member_concurrency: int
    # The process's shared member enumerator (`dfo_data_tools.indexes.statvar_members.cache.shared_enumerator`).
    enumerator: MemberEnumerator
    # Process-wide country-code and label cache, built with the graph and passed to `ServeDeps`.
    enrichment: EnrichmentLookup
    # The code index this request or run reads, passed to `ServeDeps`.
    code_index: CodeIndex
    # Shared by re-materialisations and passed to `ServeDeps`.
    rate_cache: RateTableCache
    # Used for coverage estimates before any SDMX call.
    coverage: ServedCoverage
    version_writer: VersionRecordWriter = field(default_factory=NullVersionRecordWriter)
    # Freshness reads and confirms the head, and a rebuild advances it. Re-materialisation receives
    # the observed head as `expected_head` to prevent overwriting a concurrent update. The null
    # default makes every request re-materialise.
    head_store: HeadStore = field(default_factory=NullHeadWriter)
    # Loads head responses through the snapshot route's loader, preserving manifest and
    # artefact-selection behaviour.
    snapshot_reader: SnapshotReader = field(default_factory=lambda: cast(SnapshotReader, None))
    # Bounds re-materialisations across doors sharing this ledger. `None` means unbounded.
    materialise_ledger: ByteLedger | None = None
    # How long a confirmed head serves with no read, and the age past which it rebuilds
    # regardless, from resolved settings, converted to `timedelta` at door construction.
    head_recheck_interval: timedelta
    head_max_age: timedelta
    # Injectable clock for freshness age comparisons.
    now: Clock = utc_now
    # Per-request monotonic deadline forwarded to SDMX. The earlier of it and the transport
    # timeout applies.
    deadline: float | None = None
    # A worker run's absolute monotonic work deadline, passed to `ServeDeps.work_deadline` and
    # checked before every write. `None` checks nothing.
    work_deadline: float | None = None
    # A worker run's operation claim, passed to `ServeDeps.head_fence` so the head advance
    # refuses once another attempt owns the operation. `None` fences nothing.
    head_fence: HeadFence | None = None
    # Records over-budget operations. The task client dispatches them.
    operation_store: OperationStore = field(default_factory=NullOperationStore)
    task_client: TaskClient = field(default_factory=NullTaskClient)
    # Takes the task create of a head check a stored read past the recheck window recorded
    # (`head_check.request_head_check`). The surface's pool creates it beside the read, which
    # its door joins. The default creates it in the caller's thread.
    task_creates: TaskCreates = field(default_factory=InlineTaskCreates)
    # Supplies sync/async budgets, ledger wait time, and pivot cell cap. Door construction
    # injects it. The default serves direct `DefinitionDeps` callers.
    settings: DatasetsBuildSettings = field(default_factory=DatasetsBuildSettings.from_env)
    # One head-advancing rebuild per subject at a time in this process (`serve_current`).
    # Per-request copies of these deps share it.
    rebuilds: RebuildFlights = field(default_factory=RebuildFlights)
    # Lists a subject's stored versions for the frame refresh, which looks up the collapsed
    # version already recorded under a head. `None` lists nothing.
    version_lister: VersionLister | None = None
    # Bound around each materialisation, so a request binding one place breaks a facet tie on
    # each facet's places across the whole variable (`dfo_apis.datasets.runtime.profile_breadth`). None
    # leaves the tie to the unit's name.
    variable_breadth: VariableBreadthReader | None = None
    # Selects the files a move facts sweep reads (`operations.move_facts_sweep`), on a worker
    # run. `None` selects nothing, so a sweep finishes at once.
    swept_files: SweptFiles | None = None
    # Whether a rebuild of a rendering call within the sync budget runs inline. False submits
    # every such rebuild as an operation (`submit_over_budget`), for a caller that has spent
    # its inline work (`analysis_roots.settle_heads`).
    inline_rebuilds: bool = True
    # The key of the coverage of the release this request or run serves
    # (`move_facts.coverage_key`), read from the release bound where the deps are built, so
    # work this request hands to a separate context, as the refill queue the task create pool
    # runs, reads the stamp the request serves (`facts_stamp`).
    facts_coverage: str | None = None

    def __post_init__(self) -> None:
        """Read the bound release's coverage key when none is given, and read the move facts
        rows of `facts_stamp` alone through `snapshot_reader` (`stamped_reader`).

        Raises:
            dfo_data_tools.indexes.binding.release.ReleaseNotBound: No `facts_coverage` is given and no
                release is bound.
        """
        if self.facts_coverage is None:
            self.facts_coverage = coverage_key(current_release())
        if self.snapshot_reader is not None:
            self.snapshot_reader = stamped_reader(self.snapshot_reader, self.facts_stamp)

    @property
    def facts_stamp(self) -> str:
        """The facts stamp this request or run serves (`move_facts.facts_stamp`): of its code
        index and its release's coverage."""
        return facts_stamp(self.code_index, cast(str, self.facts_coverage))


# Loads the stored manifest that answers a call from the head at the given content version.
# `None` means the head cannot answer it, and the caller re-materialises.
HeadLoader = Callable[[str, CoverageSnapshot], Manifest | None]


def serve_deps(deps: DefinitionDeps) -> ServeDeps:
    """The `serve.serve_definition` view of `deps`."""
    return ServeDeps(
        sdmx=deps.sdmx,
        graph=deps.graph,
        artifact_store=deps.artifact_store,
        materialiser_build=deps.materialiser_build,
        capability_version=deps.capability_version,
        ceiling=deps.ceiling,
        member_concurrency=deps.member_concurrency,
        enrichment=deps.enrichment,
        code_index=deps.code_index,
        rate_cache=deps.rate_cache,
        version_writer=deps.version_writer,
        snapshot_reader=deps.snapshot_reader,
        head_store=deps.head_store,
        materialise_ledger=deps.materialise_ledger,
        deadline=deps.deadline,
        work_deadline=deps.work_deadline,
        head_fence=deps.head_fence,
        settings=deps.settings,
        operation_store=deps.operation_store,
        task_client=deps.task_client,
    )


class StoredTraceMissingResolvedStatVars(Refusal):
    """Older traces may omit `resolved_stat_vars`. A render from the stored frame uses it for
    `groupby` completeness, so `plan_stored_render` raises this error before any frame is
    read, which prevents publication of a partial total.

    It maps to non-retryable `internal_error`, 500.
    """

    code = "internal_error"

    def __init__(self, *, subject_id: str, content_version: str) -> None:
        self.subject_id = subject_id
        self.content_version = content_version
        super().__init__(
            f"stored manifest trace for {subject_id!r}@{content_version!r} carries no "
            "resolved_stat_vars key"
        )


def without_pointers[E: Refusal](exc: E) -> E:
    """Mark a materialisation refusal raised on a retrieval route, whose request has no body for
    its pointers to name."""
    exc.strip_pointer = True
    return exc


DEFINITION_ROUTE_LIVE = True
"""Whether the definition retrieval route (`GET /api/datasets/{id}`) is
mounted on this deployment. A bundle's reproducing call is only published
once that route exists to serve it. `datasets_api.doors.definition`
mounts it unconditionally, so this is `True` for every deployment that
composes `datasets_api.app.datasets_surface`."""

# Logs a call whose rebuild recorded a version that then answered nothing, as when its stored
# frame's bytes are missing or corrupt, with `subject_id` and `content_version`. The call answers
# a retryable store failure.
MINTED_VERSION_UNREADABLE_MARKER = "minted_version_unreadable"

# The refusals a rebuild's admission and materialisation raise that point into a mint body.
_BODY_POINTING_REFUSALS = (DefaultFacetUndefinedError, FacetNotAvailableError, ExcludedByRegistry)


def stamp_trace(
    manifest: Manifest,
    *,
    served_from: str,
    confirmed_at: datetime,
    family: StatedFamily,
    coverage_stamp: str | None,
) -> Manifest:
    """Stamp the serving outcome, confirmation time, member family, and current coverage
    snapshot onto a fresh copy. `family` replaces the stored version's family fields. A head
    serve passes the head's latest admission (`_head_family`) and a rebuild the run's
    (`ServedDefinition.family`). `UNKNOWN_FAMILY` states the family unknown.

    Head responses need this step because their stored manifest includes a prior coverage stamp.
    Materialised responses already include the same snapshot's stamp. This stamp records the request's
    admission estimate. Artifact records retain their write-time metadata.
    """
    trace = with_family(
        served_trace(manifest.trace, served_from=served_from, confirmed_at=confirmed_at), family
    )
    return manifest.model_copy(update={"trace": trace, "series_coverage_stamp": coverage_stamp})


def served_trace(
    trace: Mapping[str, object], *, served_from: str, confirmed_at: datetime
) -> dict[str, object]:
    """`trace` with the currency pair a mint, a definition retrieval and a `done` operation poll
    report: `served_from` and `confirmed_at` as RFC 3339 text."""
    return {**trace, "served_from": served_from, "confirmed_at": confirmed_at.isoformat()}


def _head_family(head: SubjectHead, *, basis: str) -> StatedFamily:
    """The family a serve of `head` states: its latest admission's when that was stated at the
    head's `confirmed_at` under `basis`, the serving one (`adapter.family_basis`), and
    `UNKNOWN_FAMILY` otherwise, as on a head written before families were recorded, one an
    image recording no family moved, or one whose family another basis resolved. Freshness does
    not read it, so such a head states unknown until its next recheck or run."""
    return family_stated_at(head.family, confirmed_at=head.confirmed_at, basis=basis)


def trace_confirmed_at(trace: Mapping[str, object]) -> datetime:
    """The `confirmed_at` instant `served_trace` wrote into `trace`."""
    return datetime.fromisoformat(cast(str, trace["confirmed_at"]))


def load_stored(
    *,
    subject_id: str,
    content_version: str,
    deps: DefinitionDeps,
    include_artifacts: bool,
    rendering_keys: Callable[[Manifest], tuple[str, ...]] | None = None,
    revoked_under: Sequence[str] = (),
) -> Manifest:
    """Load a stored version of the served definition through the snapshot loaders.

    The caller has read the definition, so the loaders read no registry row. Both check the
    version and its revocation through `read_servable_version`, in one transaction, under
    `subject_id` and every id in `revoked_under`: a request naming the served id honours
    revocations under it, and a request naming a posted id passes that id, so it honours
    both.
    `include_artifacts=True` uses `read_snapshot_manifest`, which lists servable artefacts under
    their download links and refuses an expired version. Optional `rendering_keys` narrow
    artefacts to the requested rendering. `False` uses `read_snapshot_currency`, which does not return any
    artefacts. A fresh head relies on this as its only existence check. Both time under
    `snapshot_state`.

    Its artefacts have the party-kind files linked under the code index's digest only, each
    including it as `enrichment_stamp` (`read_snapshot_manifest`).
    """
    with phase("snapshot_state"):
        if not include_artifacts:
            return read_snapshot_currency(
                id=subject_id,
                content_version=content_version,
                spec_reader=None,
                snapshot_reader=deps.snapshot_reader,
                now=deps.now,
                settings=deps.settings,
                code_index=deps.code_index,
                revoked_under=revoked_under,
            )
        return read_snapshot_manifest(
            id=subject_id,
            content_version=content_version,
            spec_reader=None,
            snapshot_reader=deps.snapshot_reader,
            now=deps.now,
            settings=deps.settings,
            rendering_keys=rendering_keys,
            revoked_under=revoked_under,
            enrichment_digest=deps.code_index.enrichment_digest,
            move_facts_stamp=deps.facts_stamp,
            code_index=deps.code_index,
        )


@dataclass(frozen=True)
class _PendingDerived:
    """A head-hit derived version (`render.DerivedVersion`) whose canonical frame and statistics
    are stored, with what recording it takes and no frame (`_store_head_hit_derived`).
    `manifest` is its response before it is recorded, without the output options its profile's
    labels decide, `artifact` the rendering linked under it, `profile` its measured output
    profile, whose labels the record reads (`_record_head_hit_derived`)."""

    manifest: Manifest
    artifact: ArtifactEntryModel
    reshape_warnings: tuple[WarningModel, ...]
    subject_id: str
    schema_version: int
    base_content_version: str
    content_version: str
    profile: MeasuredProfile
    frame_sha256: str
    frame_record: ArtifactRecord
    figures: SeriesFigures
    summed: bool
    adds: bool
    groupby: GroupbyOptions | None
    reporters_summed: bool
    # The key of the overlap policy its reporter verdict was counted under
    # (`reporter_counts.FramedReporters.policy_key`).
    reporter_policy_key: str


def _store_head_hit_derived(
    *,
    manifest: Manifest,
    derived: DerivedVersion,
    artifact: ArtifactEntryModel,
    reshape_warnings: tuple[MaterialisationWarning, ...],
    subject_id: str,
    schema_version: int,
    base_content_version: str,
    deps: DefinitionDeps,
    artifact_store: ArtifactStore,
) -> _PendingDerived:
    """Store the canonical frame and statistics of a head-hit derived version
    (`render.DerivedVersion`) to `artifact_store`, the render's `deferred` view of the store: a
    groupby collapse, a party-totals cut, or a collapse of the cut, rendered from the base
    version `manifest` describes, measure its output profile, and build its response, which
    takes `artifact`, this render's file, and the base's body (`collapsed_head_manifest`), with
    no output options. It returns what `_record_head_hit_derived` records, which has no
    frame, and reads no graph and writes no record, so a render under its reservation
    writes the inventory rows, reads the profile's labels and records after the reservation
    ends.

    The reporter warning describes the derived version: a collapse's verdict on the
    rows it read (`groupby.ReporterCheck`, among `reshape_warnings`) where the rendering
    collapsed, else the count of the derived frame's rows as they stream
    (`reporter_counts.FramedReporters`)."""
    reporters = FramedReporters(deps.code_index)
    derived_frame_record = render_and_store_canonical_frame(
        frame_chunks=reporters.tap(derived.frame_chunks()),
        subject_id=subject_id,
        content_version=derived.content_version,
        artifact_store=artifact_store,
    )
    derived_statistics = derived_statistics_file(
        derived, continuing=continued_series_of_trace(manifest.trace)
    )
    derived_statistics_artifact = render_and_store_series_statistics(
        data=derived_statistics.data,
        subject_id=subject_id,
        content_version=derived.content_version,
        artifact_store=artifact_store,
    )
    reshape_models = reshape_warning_models(reshape_warnings)
    collapsed = [model for model in reshape_models if model.code in REPORTER_CODES]
    verdict = (
        collapsed if collapsed or derived.summed else reshape_warning_models(reporters.warnings())
    )
    derived_manifest = collapsed_head_manifest(
        manifest=manifest,
        derived=derived,
        artifact=artifact,
        statistics_artifact=derived_statistics_artifact,
        series_count=derived_statistics.series_count,
        output_options=None,
        extra_warnings=reshape_models,
        reporter_warnings=verdict,
    )
    return _PendingDerived(
        manifest=derived_manifest,
        artifact=artifact,
        reshape_warnings=tuple(reshape_models),
        subject_id=subject_id,
        schema_version=schema_version,
        base_content_version=base_content_version,
        content_version=derived.content_version,
        profile=measured_derived_profile(derived, parties=deps.code_index.parties),
        frame_sha256=derived.frame_sha256,
        frame_record=derived_frame_record,
        figures=derived_statistics.figures,
        summed=derived.summed,
        adds=derived.adds,
        groupby=derived.groupby,
        reporters_summed=derived.reporters_summed,
        reporter_policy_key=reporters.policy_key,
    )


def _record_head_hit_derived(
    pending: _PendingDerived, *, deps: DefinitionDeps, trace_id: str | None
) -> Manifest:
    """Record and return the head-hit derived version in `pending`
    (`_store_head_hit_derived`).

    Read its output profile's labels first (`serve.labelled_profile`), which decide the
    response's output options while the version is not on record. A version already on record
    answers the options its stored profile offers (`recorded_output_options`). A read that
    fails records the profile without them and why, so the call answers and a later write of
    the version replaces it
    (`version_store._refresh_labelled_profile`). Link its artefact under its rendering, which is an incomplete
    one when its graph metadata
    reads failed (`incomplete_artifact`). Recording the same pair again is harmless. When the
    derived version is already on record, return it as a repeat mint does
    (`persisted_response`): its stored body with the artefacts linked for it, so its stored
    warnings stand. An incomplete render gives way to a complete artefact a concurrent call
    linked under the derived version (`with_linked_artifacts`). The base record precedes the
    render, so every writer dates and cites the derived version as the base does, and the
    derived version's `incomplete_after` derives from the base version's stored one
    (`collapsed_incomplete_after`) and takes its build's `built_at`. The derived version's
    description record derives from the base version's in the transaction that records it
    (`version_descriptions.collapse_describer`), whose labels are read from the graph first.
    It reads no frame.
    """
    subject_id = pending.subject_id
    output_profile, labels_incomplete = labelled_profile(
        pending.profile,
        enrichment=deps.enrichment,
        deadline=deps.deadline,
        subject_id=subject_id,
        content_version=pending.content_version,
    )
    capabilities = build_capabilities(
        capability_version=deps.capability_version,
        build=deps.materialiser_build,
        code_index_stamp=deps.code_index.stamp,
        exported_at=current_release().exported_at,
        declarations=deps.code_index.declarations,
        settings=deps.settings,
    )
    manifest = pending.manifest.model_copy(
        update={
            "output_options": derive_output_options(
                output_profile,
                identity=pending.manifest.definition.identity,
                capabilities=capabilities,
                parties=deps.code_index.parties,
                datasets=source_refs_of(pending.manifest.trace),
                code_systems=frame_code_systems(pending.manifest.trace, index=deps.code_index),
            )
        }
    )
    with phase("snapshot_state"):
        base = deps.snapshot_reader.read_version(subject_id, pending.base_content_version)
    created = record_collapsed_head_version(
        manifest=manifest,
        subject_id=subject_id,
        schema_version=pending.schema_version,
        base_content_version=pending.base_content_version,
        output_profile=output_profile,
        frame_sha256=pending.frame_sha256,
        frame_summed=pending.summed,
        code_index_stamp=rendering_stamp(deps.code_index.stamp.content_hash),
        reporter_policy_key=pending.reporter_policy_key,
        incomplete_after=collapsed_incomplete_after(
            None if base is None else base.facts.incomplete_after, pending.figures
        ),
        incomplete_after_built_at=(
            base.facts.incomplete_after_built_at
            if base is not None and isinstance(base.facts, ManifestFacts)
            else None
        ),
        labels_incomplete=labels_incomplete,
        record_only_artifacts=[pending.frame_record],
        version_writer=deps.version_writer,
        trace_id=trace_id,
        describer_for=functools.partial(
            collapse_describer,
            figures=pending.figures,
            code_index=deps.code_index,
            enrichment=deps.enrichment,
            deadline=deps.deadline,
            summed=pending.summed,
            adds=pending.adds,
            groupby=pending.groupby,
            reporters_summed=pending.reporters_summed,
        ),
    )
    queue_move_facts_refill(
        deps,
        subject_id=subject_id,
        content_version=pending.content_version,
        artifact=ArtifactRecord(
            artifact_digest=pending.artifact.artifact_digest,
            rendering=pending.artifact.rendering,
            media_type=pending.artifact.media_type,
            enrichment_digest=link_digest(
                pending.artifact.rendering, stamp=pending.artifact.enrichment_stamp
            ),
            move_facts=pending.artifact.stored_move_facts(),
        ),
        judged=pending.artifact.move_facts_judged,
    )
    if created and not is_incomplete_rendering(pending.artifact.rendering):
        return manifest
    with phase("snapshot_state"):
        state = deps.snapshot_reader.read_version_state(subject_id, pending.content_version)
    if state is None:
        return manifest
    if created:
        return with_linked_artifacts(
            manifest,
            subject_id=subject_id,
            locations=state.locations,
            now=deps.now(),
            enrichment_digest=deps.code_index.enrichment_digest,
            move_facts_stamp=deps.facts_stamp,
            judged=stored_judged(state.version),
        )
    served = manifest.model_copy(
        update={
            "output_options": recorded_output_options(
                state.version,
                served=manifest.output_options,
                capability_version=deps.capability_version,
                materialiser_build=deps.materialiser_build,
                code_index=deps.code_index,
                settings=deps.settings,
            )
        }
    )
    return persisted_response(
        subject_id=subject_id,
        persisted=state.version,
        locations=state.locations,
        served=served,
        reshape_warnings=pending.reshape_warnings,
        now=deps.now(),
        enrichment_digest=deps.code_index.enrichment_digest,
        move_facts_stamp=deps.facts_stamp,
    )


@dataclass(frozen=True)
class StoredFrame:
    """A version's stored frame (`render.servable_frame_location`) and the frame its verified
    bytes read as (`read_located_frame`)."""

    location: StoredArtifactLocation
    frame: Frame


def render_folds(options: MintOptions, plan: StoredRenderPlan) -> bool:
    """Whether a render of `options` from a stored frame `plan` reads may fold it: a groupby of
    a frame it has not collapsed. This is conservative. Whether the groupby sums
    (`render._probe_groupby_collapse`) reads the code axes of the `stat_var` cells and the
    composite of the `provenance` cells of the frame's first chunk, and the record does not
    bound either: a frame's `stat_var` cells can differ from the trace's
    `resolved_stat_vars`. So a groupby that will collapse nothing still pays the fold's share of
    its charge."""
    return options.groupby is not None and plan.frame_mode is not FrameMode.SUMMED


def refuse_located_frame_past_decode_bound(
    location: StoredArtifactLocation, *, deps: DefinitionDeps
) -> None:
    """Refuse a render from the frame1 document at `location` past
    `DatasetsBuildSettings.frame1_decode_max_bytes`. Its recorded size decides it, so a caller
    makes it before it takes a ledger reservation or requests the object, as
    `plan_stored_render` makes the refusals it decides.

    Raises:
        OverCeilingError: `bytes`, for a frame1 document past the bound.
    """
    refuse_frame1_past_decode_bound(location, max_bytes=deps.settings.frame1_decode_max_bytes)


def located_frame_charge(
    location: StoredArtifactLocation,
    *,
    options: MintOptions,
    plan: StoredRenderPlan,
    rows: int,
    deps: DefinitionDeps,
) -> tuple[Price, StoredRenderPlan]:
    """The price of a render of `options` from the stored frame at `location`, of `rows`
    recorded rows (`pricing.render_with_facts`), by whether the render folds it
    (`render_folds`), its fold priced up to `groupby_fold_max_rows` rows and the groups the
    plan's records bound it to keep (`StoredRenderPlan.fold_groups`), with `plan` stating
    whether that price has the summed read of the file's move facts
    (`StoredRenderPlan.sums_facts`), which the render then runs and otherwise defers. Every
    render from a stored frame prices itself here before it reserves.

    Raises:
        OverCeilingError: `rows`, past the cap of the caller's class (`pricing.render`).
    """
    ask = pricing.render_with_facts(
        location,
        rows=rows,
        folds=render_folds(options, plan),
        fold_max_rows=deps.settings.groupby_fold_max_rows,
        ledger=deps.materialise_ledger,
        groups=plan.fold_groups,
        facts_fold=plan.facts_fold,
        facts_groups=plan.facts_groups,
    )
    return ask.price, replace(plan, sums_facts=ask.sums_facts)


def read_located_frame(
    location: StoredArtifactLocation, *, read: Callable[[], bytes | None]
) -> StoredFrame | None:
    """The stored frame at `location`, its bytes read by `read`, or `None` when `read` finds
    none. The caller has refused a frame1 document past the decode bound before its reservation
    (`refuse_located_frame_past_decode_bound`). The bytes are dropped once decoded, so a
    render has the frame alone.

    Raises:
        StoredFrameUnreadable: The bytes do not read as a frame.
    """
    data = read()
    if data is None:
        return None
    return StoredFrame(
        location=location,
        frame=read_stored_frame(
            data, media_type=location.media_type, digest=location.artifact_digest
        ),
    )


@dataclass(frozen=True)
class StoredRenderPlan:
    """What `plan_stored_render` read from a stored version before its frame is read: the
    stored output profile a pivot reads, the recorded frame hash a groupby compares its
    collapse with (`StoredVersion.frame_sha256`), and how a render reads the version's
    stored frame (`render.FrameMode`), as the version's serving frames say
    (`recorded_rendering.serving_frames`). `frame_mode` is `None` when the version's frame
    does not serve it, so the version renders from its base version's frame alone.
    `partial_years` are the years the version's frame serves partly reported or projected, read
    from the coverage and judged record the version stores (`move_facts.served_partial_years`),
    as the mint read them, for a file that states move facts (`render.states_move_facts`).
    `fold_groups` is the most groups a groupby's fold keeps as the records bound them
    (`groupby.recorded_fold_groups`), `None` where they bound none, which prices one a row.
    `facts_fold` is whether the render's file states move facts read summed
    (`render.move_facts_tap`): a bare frame-layout Parquet file with no `groupby` of a frame
    that is no sum, whose records bound more than one `StatVar` or none. `facts_groups` bounds
    that read's groups as `fold_groups` bounds a groupby's. `sums_facts` is whether the
    render's price has that read's fold (`located_frame_charge`), so the render runs it."""

    output_profile: OutputProfile | None
    frame_sha256: str | None
    frame_mode: FrameMode | None = FrameMode.RAW
    partial_years: frozenset[int] | None = None
    fold_groups: int | None = None
    facts_fold: bool = False
    facts_groups: int | None = None
    sums_facts: bool = False


def plan_stored_render(
    manifest: Manifest,
    *,
    options: MintOptions,
    subject_id: str,
    content_version: str,
    read_version: Callable[[], StoredVersion | None],
    read_locations: Callable[[], Iterable[StoredArtifactLocation]],
    deps: DefinitionDeps,
) -> StoredRenderPlan:
    """Decide from the stored version alone whether its stored frame can render `options`, so
    a refusal is made before any frame is read, re-uploaded or decoded and before a
    ledger reservation is taken.

    Raise `StoredTraceMissingResolvedStatVars` for a trace without `resolved_stat_vars`,
    which a render needs for the groupby population. A pivot, a groupby, a party-totals cut, a
    file that states move facts (`render.states_move_facts`), whose partial years the version's
    judged record determines, or a plain long `xlsx` whose identity has an axis to split reads the
    version record once (`read_version`). A groupby or a cut reads whether the version is a
    derived one, and a derived one reads its links (`read_locations`) for its serving frames. A
    groupby of a version that is no derived one bounds its fold's groups from the version's
    stored output profile (`_recorded_fold_groups`). With
    no `groupby`, no `columns` and no party-totals cut, a pivot refuses its caps from the
    stored pivot facts (`refuse_pivot_over_stored_caps`). A plain long `xlsx` (no `groupby`,
    no `pivot`, no `columns`, no party-totals cut) refuses `excel_limit` from the stored row
    count (`refuse_excel_over_stored_rows`), since the stored count is then the count the
    writer writes. Where totals can take a second sheet (`_stored_xlsx_splits_totals`), only a
    count past two sheets' room refuses and the writer judges each sheet; a groupby, a cut or a
    pivot changes that count, `columns` refusals come first, and the render decides those.
    """
    if manifest.trace.get("resolved_stat_vars") is None:
        raise StoredTraceMissingResolvedStatVars(
            subject_id=subject_id, content_version=content_version
        )
    reshapes_stored = (
        options.pivot is not None or options.groupby is not None or options.without_party_totals
    )
    stored = read_version() if reshapes_stored or states_move_facts(options) else None
    output_profile: OutputProfile | None = None
    # A groupby, `columns` or a party-totals cut changes what the stored facts count.
    reshaped = (
        options.groupby is not None or options.columns is not None or options.without_party_totals
    )
    if options.pivot is not None:
        output_profile = (
            stored_output_profile(stored_manifest_facts(stored)) if stored is not None else None
        )
        if not reshaped:
            refuse_pivot_over_stored_caps(
                options,
                output_profile=output_profile,
                pivot_max_output_cells=deps.settings.pivot_max_output_cells,
            )
    elif not reshaped and options.format == "xlsx":
        # The writer refuses at the first row past a sheet's limit and names that row.
        refuse_excel_over_stored_rows(
            manifest.coverage.rows,
            splits_totals=_stored_xlsx_splits_totals(
                manifest, options=options, read_version=read_version, deps=deps
            ),
        )
    frame_mode: FrameMode | None = FrameMode.RAW
    if reshapes_stored and stored is not None and stored.base_content_version is not None:
        frames = serving_frames(
            stored, renderings=[location.rendering for location in read_locations()]
        )
        frame_mode = next(
            (frame.mode for frame in frames if frame.content_version == content_version), None
        )
    facts_fold = _facts_fold(manifest, options=options, stored=stored, frame_mode=frame_mode)
    return StoredRenderPlan(
        output_profile=output_profile,
        frame_sha256=stored.frame_sha256 if stored is not None else None,
        frame_mode=frame_mode,
        partial_years=(
            served_partial_years(
                manifest.coverage,
                incomplete_after=(
                    stored.facts.incomplete_after
                    if stored is not None and isinstance(stored.facts, ManifestFacts)
                    else None
                ),
            )
            if states_move_facts(options)
            else None
        ),
        fold_groups=_recorded_fold_groups(
            manifest, groupby=options.groupby, stored=stored, deps=deps
        ),
        facts_fold=facts_fold,
        facts_groups=(
            facts_fold_groups(manifest, stored=stored, deps=deps) if facts_fold else None
        ),
    )


def facts_fold_groups(
    manifest: Manifest, *, stored: StoredVersion | None, deps: DefinitionDeps
) -> int | None:
    """The most groups the summed read of a file's move facts keeps of the stored frame of the
    version `manifest` (`render.check_summed_read`, by `groupby.SUMMED_READ_BY`), as its records
    bound them (`_recorded_fold_groups`), `None` where they bound none."""
    return _recorded_fold_groups(
        manifest,
        groupby=GroupbyOptions(by=list(SUMMED_READ_BY), op="sum"),
        stored=stored,
        deps=deps,
    )


def _facts_fold(
    manifest: Manifest,
    *,
    options: MintOptions,
    stored: StoredVersion | None,
    frame_mode: FrameMode | None,
) -> bool:
    """Whether a render of `options` writes a file whose move facts read its frame summed
    (`render.move_facts_tap`): a bare frame-layout Parquet file (`render.states_move_facts`)
    with no `groupby`, of a frame that is no sum, whose records bound more than one `StatVar` or
    none (`groupby.recorded_stat_var_bound`). The tap sums only a file of two or more."""
    if not states_move_facts(options) or options.groupby is not None:
        return False
    if frame_mode is FrameMode.SUMMED:
        return False
    profile = stored_output_profile(stored_manifest_facts(stored)) if stored is not None else None
    resolved = manifest.trace.get("resolved_stat_vars")
    bound = recorded_stat_var_bound(
        profile, traced=lambda: len(resolved) if isinstance(resolved, list) else None
    )
    return bound is None or bound > 1


def _recorded_fold_groups(
    manifest: Manifest,
    *,
    groupby: GroupbyOptions | None,
    stored: StoredVersion | None,
    deps: DefinitionDeps,
) -> int | None:
    """The most groups `groupby` keeps of the stored frame of the version `manifest`, from its
    stored output profile (`groupby.recorded_fold_groups`). `None`, which prices one group a
    row, with no groupby, for a version stored without a profile, and for a derived version,
    whose profile counts its rows and not those of the frame it renders from."""
    if groupby is None or stored is None or stored.base_content_version is not None:
        return None
    profile = stored_output_profile(stored_manifest_facts(stored))
    if profile is None:
        return None
    return recorded_fold_groups(
        by=groupby.by,
        levels=groupby.levels,
        rows=manifest.coverage.rows,
        profile=profile,
        resolved_stat_var_refs=refs_from_resolved_stat_vars(
            cast("list[dict[str, object]]", manifest.trace["resolved_stat_vars"])
        ),
        index=deps.code_index,
    )


def _stored_xlsx_splits_totals(
    manifest: Manifest,
    *,
    options: MintOptions,
    read_version: Callable[[], StoredVersion | None],
    deps: DefinitionDeps,
) -> bool:
    """`xlsx_splits_totals` for a render of the stored version `manifest`, with the inputs the
    render splits by: the trace's provenances and the stored profile's role columns
    (`stored_output_profile`). A version minted before versions stored a profile takes the
    identity's role keys (`identity_role_keys`), which name the same axes. An identity with no
    axis to split keeps every row on one sheet without reading the version."""
    identity = manifest.definition.identity
    if not totals_axes(identity):
        return False
    stored = read_version()
    profile = stored_output_profile(stored_manifest_facts(stored)) if stored is not None else None
    role_columns = (
        [column.name for column in profile.columns if column.kind == "role"]
        if profile is not None
        else identity_role_keys(identity)
    )
    return xlsx_splits_totals(
        options,
        identity=identity,
        role_columns=role_columns,
        parties=deps.code_index.parties,
        datasets=source_refs_of(manifest.trace),
    )


type RenderCitations = tuple[dict[str, CitationSource], bool]
"""The sources a render from a stored frame cites by ref, and whether the graph reads behind
them answered (`render_citations`)."""


def render_citations(
    manifest: Manifest,
    *,
    options: MintOptions,
    deps: DefinitionDeps,
    coverage_index: CoverageIndex,
) -> RenderCitations:
    """The sources a head-hit render of `options` from the stored version `manifest` cites,
    and whether the graph reads behind them answered (`serve.bundle_citations`): a bundle's
    stored citation with its empty fields filled by a live graph read within the request
    deadline, and the stored citation unread for any other rendering. It reads records alone,
    so a render reads it before it takes a ledger reservation, and the holder waits on no
    graph read."""
    return bundle_citations(
        manifest.citation,
        options=options,
        graph=deps.graph,
        deadline=deps.deadline,
        coverage_index=coverage_index,
    )


def _rendered_from_frame(
    *,
    subject_id: str,
    content_version: str,
    options: MintOptions,
    manifest: Manifest,
    deps: DefinitionDeps,
    coverage_index: CoverageIndex,
    frame: StoredFrame,
    plan: StoredRenderPlan,
    artifact_store: ArtifactStore,
    recorded_cut: PartyTotalsCut | None,
    citations: RenderCitations,
    move_facts: bool = True,
) -> tuple[RenderedDefinition, bool]:
    """The rendering `options` names, rendered from the stored frame `frame` of the version
    `manifest` and written to `artifact_store` citing `citations`, read before the frame
    (`render_citations`), and whether its bundle documentation is complete. `_render_frame`
    describes the render."""
    # The callers read no frame of a version its frame does not serve.
    assert plan.frame_mode is not None
    table = frame.frame
    # A collapse's kept code axes render as the decoded codes its mint wrote them as.
    entity_columns = entity_roles(frame_entity_columns(table.columns))
    facets = cast("list[dict[str, object]]", manifest.trace.get("facets", []))
    provenance_refs = provenance_refs_of(facets)
    # `plan_stored_render` refused a trace without `resolved_stat_vars`.
    resolved_stat_vars = cast("list[dict[str, object]]", manifest.trace["resolved_stat_vars"])
    resolved_stat_var_refs = refs_from_resolved_stat_vars(resolved_stat_vars)
    spec_dict: dict[str, object] = {
        "schema_version": manifest.definition.schema_version,
        "spec_id": manifest.definition.spec_id,
        "identity": manifest.definition.identity,
    }
    sources, documentation_complete = citations
    rendered = render_and_store(
        facts_stamp=deps.facts_stamp,
        frame_chunks=lambda: iter((table,)),
        frame_rows=table.table.num_rows,
        options=options,
        spec=spec_dict,
        provenance_refs=provenance_refs,
        citation_refs=source_refs_of(manifest.trace),
        citations=sources,
        reproducing_call=(
            ReproducingCall(
                path=f"/api/datasets/{subject_id}",
                options=encode_query_options(options),
            )
            if DEFINITION_ROUTE_LIVE
            else None
        ),
        content_version=content_version,
        prepared_at=manifest.prepared_at,
        site=deps.settings.site,
        artifact_store=artifact_store,
        entity_columns=entity_columns,
        enrichment=deps.enrichment,
        pivot_max_output_cells=deps.settings.pivot_max_output_cells,
        groupby_fold_max_rows=deps.settings.groupby_fold_max_rows,
        code_index=deps.code_index,
        resolved_stat_var_refs=resolved_stat_var_refs,
        # A pivot reads the stored pivot facts. They check its caps before the scan and let a
        # non-unique refusal name the varying columns.
        output_profile=plan.output_profile,
        deadline=deps.deadline,
        # Only a groupby of a frame it has not collapsed yields a collapse frame to compare
        # with the stored one.
        base_frame_sha256=(
            functools.partial(stored_frame_sha256, lambda: table, recorded=plan.frame_sha256)
            if render_folds(options, plan)
            else None
        ),
        frame_mode=plan.frame_mode,
        recorded_cut=recorded_cut,
        partial_years=plan.partial_years,
        facts_sum_priced=plan.sums_facts,
        stated_five_tuples=stated_five_tuples(resolved_stat_vars),
        version_roles=coverage_roles(manifest.coverage),
        move_facts=move_facts,
        member_coverage=member_coverage(
            lambda: coverage_index,
            identity=manifest.definition.identity,
            code_index=deps.code_index,
        ),
        applied_window=manifest.coverage.window,
    )
    return rendered, documentation_complete


@dataclass(frozen=True)
class _PendingArtifact:
    """A head-hit rendering of the version itself, stored, with what linking it takes and no
    frame (`_render_frame`). `manifest` is the version's response the render read and
    `reshape_warnings` the render's warnings."""

    manifest: Manifest
    artifact: ArtifactEntryModel
    reshape_warnings: tuple[MaterialisationWarning, ...]
    subject_id: str
    content_version: str


def _link_head_hit_artifact(
    pending: _PendingArtifact, *, deps: DefinitionDeps, trace_id: str | None
) -> Manifest:
    """Link the rendering in `pending` under its version and return the version's response
    listing it, its reshape warnings added, beside the artefacts the response listed. The
    response lists the artefact linked under the request's rendering key when a concurrent call
    linked one first (`with_linked_artifacts`). It reads no frame, so a render records it once
    its reservation has ended."""
    artifact, manifest = pending.artifact, pending.manifest
    link = ArtifactRecord(
        artifact_digest=artifact.artifact_digest,
        rendering=artifact.rendering,
        media_type=artifact.media_type,
        enrichment_digest=link_digest(artifact.rendering, stamp=artifact.enrichment_stamp),
        move_facts=artifact.stored_move_facts(),
    )
    deps.version_writer.record_artifact(
        subject_id=pending.subject_id,
        content_version=pending.content_version,
        artifact=link,
        trace_id=trace_id,
    )
    queue_move_facts_refill(
        deps,
        subject_id=pending.subject_id,
        content_version=pending.content_version,
        artifact=link,
        judged=artifact.move_facts_judged,
    )
    # Keep any stored `series-statistics/1` artefact. This rendering shares its content version.
    rendered_manifest = manifest.model_copy(
        update={
            "artifacts": [artifact],
            "warnings": merged_warnings(
                manifest.warnings, reshape_warning_models(pending.reshape_warnings)
            ),
        }
    )
    linked_manifest = with_linked_artifacts(
        rendered_manifest,
        subject_id=pending.subject_id,
        locations=deps.snapshot_reader.read_artifact_locations(
            pending.subject_id, pending.content_version
        ),
        now=deps.now(),
        enrichment_digest=deps.code_index.enrichment_digest,
        move_facts_stamp=deps.facts_stamp,
    )
    return linked_manifest.model_copy(
        update={"artifacts": [*linked_manifest.artifacts, *manifest.artifacts]}
    )


def _render_frame(
    read: Callable[[], StoredFrame | None],
    *,
    subject_id: str,
    content_version: str,
    options: MintOptions,
    manifest: Manifest,
    deps: DefinitionDeps,
    coverage_index: CoverageIndex,
    plan: StoredRenderPlan,
    citations: RenderCitations,
    artifact_store: ArtifactStore,
    recorded_cut: PartyTotalsCut | None = None,
) -> _PendingArtifact | _PendingDerived | None:
    """Render a missing request format on a head hit from the stored frame `read` returns, and
    store it to `artifact_store`, the caller's `deferred` view of the store, returning what
    recording it takes, which has no frame, or `None` when `read` returns none. The caller
    has a ledger reservation from before the read to after this returns, read `citations`
    before it (`render_citations`), and writes the inventory rows the stores owe and records
    the rendering once the reservation has ended (`_link_head_hit_artifact`,
    `_record_head_hit_derived`). The frame is bound here alone, so it is freed when this
    returns.

    Use the same provenance, definition, resolved-member population, and `ReproducingCall` as
    fresh rendering. The full population keeps `groupby` completeness checks consistent,
    including zero-row members. `plan` is what `plan_stored_render` read from the stored
    version: a pivot reads its stored output profile, a groupby compares its collapse with the
    recorded frame hash, and its frame mode says how the render reads `frame`. `recorded_cut`
    is the party-totals cut a derived version rendered from this base frame replays
    (`render.render_and_store`).

    When groupby or a party-totals cut changes the frame (`render.DerivedVersion`), store the
    derived version's frame and statistics (`_store_head_hit_derived`). A derived version's
    frame (`StoredRenderPlan.frame_mode` other than `RAW`) renders under the version itself. A
    render of it that gives another version records nothing and returns `None`, so the caller
    falls back to the base frame. That happens when the code index changed since the mint, and
    recording it would let a version derived from a derived one escape its raw version's
    revocation. A groupby that leaves the frame unchanged is the base version, whatever frame
    grammar minted its token (`render_and_store`), and its artefact, as every other one, is
    linked under the base version. A party-totals cut is cut from the stored frame, a frame1
    document's included. Render errors propagate to the shared classifier.

    A bundle cites the stored citation with its empty fields filled by a live read
    (`render_citations`). A render whose graph metadata reads failed is linked as incomplete
    (`incomplete_artifact`).
    """
    # The callers read no frame of a version its frame does not serve.
    assert plan.frame_mode is not None
    frame = read()
    if frame is None:
        return None
    rendered, documentation_complete = _rendered_from_frame(
        subject_id=subject_id,
        content_version=content_version,
        options=options,
        manifest=manifest,
        deps=deps,
        coverage_index=coverage_index,
        frame=frame,
        plan=plan,
        artifact_store=artifact_store,
        recorded_cut=recorded_cut,
        citations=citations,
    )
    artifact, reshape_warnings, derived = (
        rendered.artifact,
        rendered.warnings,
        rendered.derived,
    )
    if derived is not None and plan.frame_mode is not FrameMode.RAW:
        logger.warning(
            "stored frame render gave another version; falling back to the base frame "
            "subject_id=%s content_version=%s derived_content_version=%s rendering=%s",
            subject_id,
            content_version,
            derived.content_version,
            encode_query_options(options),
        )
        return None
    rendered_content_version = derived.content_version if derived is not None else content_version
    if not (documentation_complete and rendered.labels_complete):
        artifact = incomplete_artifact(
            artifact,
            subject_id=subject_id,
            content_version=rendered_content_version,
            refs=provenance_refs_of(
                cast("list[dict[str, object]]", manifest.trace.get("facets", []))
            ),
            documentation_complete=documentation_complete,
            labels_complete=rendered.labels_complete,
        )
    if derived is not None:
        return _store_head_hit_derived(
            manifest=manifest,
            derived=derived,
            artifact=artifact,
            reshape_warnings=reshape_warnings,
            subject_id=subject_id,
            schema_version=manifest.definition.schema_version,
            base_content_version=content_version,
            deps=deps,
            artifact_store=artifact_store,
        )
    return _PendingArtifact(
        manifest=manifest,
        artifact=artifact,
        reshape_warnings=tuple(reshape_warnings),
        subject_id=subject_id,
        content_version=content_version,
    )


def _located_read(
    location: StoredArtifactLocation,
    *,
    deps: DefinitionDeps,
    on_unreadable: Callable[[StoredArtifactLocation], None] | None,
) -> Callable[[], StoredFrame | None]:
    """A read of the stored frame at `location`, one of the version's links
    (`read_located_frame`), returning `None` for missing or corrupt frame bytes, which
    `on_unreadable` is told of with `location`."""

    def read() -> bytes | None:
        try:
            return deps.artifact_store.get(
                artifact_digest=location.artifact_digest, tier=Tier(location.tier)
            )
        except (ArtifactNotFoundError, ArtifactIntegrityError):
            if on_unreadable is not None:
                on_unreadable(location)
            return None

    return functools.partial(read_located_frame, location, read=read)


def _render_read_frame(
    read: Callable[[], StoredFrame | None],
    *,
    charge: Price,
    subject_id: str,
    content_version: str,
    options: MintOptions,
    manifest: Manifest,
    deps: DefinitionDeps,
    trace_id: str | None,
    coverage_index: CoverageIndex,
    plan: StoredRenderPlan,
    recorded_cut: PartyTotalsCut | None,
) -> Manifest | None:
    """Render `options` of the version `manifest` describes from the frame `read` returns, and
    record the rendering, or return `None` when `read` returns none or the render falls back
    (`_render_frame`). A bundle's citations are read first (`render_citations`). One ledger
    reservation of `charge` covers work from the read to the end of the render's store writes, and
    only `_render_frame` binds the frame, so it is freed before the reservation is given
    back. The render stores through a `deferred` view of the artefact store, so its writes
    read no inventory for new bytes. Once the reservation has ended, the inventory rows its
    stores owe are written in their transaction (`_record_render_inventory`) and the
    rendering is recorded, a derived version with its profile's labels
    (`_link_head_hit_artifact`, `_record_head_hit_derived`), so the holder waits on no graph
    read but the render's label reads and on no record write. A full ledger raises
    retryable `MintBackpressure` (503) once the wait runs out or once a swap replaced the
    request's bound release (`bounded_materialise_slot`)."""
    cited = render_citations(manifest, options=options, deps=deps, coverage_index=coverage_index)
    batch = InventoryBatch()
    with bounded_materialise_slot(
        deps.materialise_ledger,
        charge=charge,
        wait_seconds=deps.settings.materialise_wait_seconds,
        deadline=deps.deadline,
    ):
        rendered = _render_frame(
            read,
            subject_id=subject_id,
            content_version=content_version,
            options=options,
            manifest=manifest,
            deps=deps,
            coverage_index=coverage_index,
            plan=plan,
            citations=cited,
            artifact_store=deps.artifact_store.deferred(batch),
            recorded_cut=recorded_cut,
        )
    _record_render_inventory(
        batch,
        subject_id=subject_id,
        content_version=content_version if rendered is None else rendered.content_version,
        deps=deps,
    )
    if isinstance(rendered, _PendingDerived):
        return _record_head_hit_derived(rendered, deps=deps, trace_id=trace_id)
    if isinstance(rendered, _PendingArtifact):
        return _link_head_hit_artifact(rendered, deps=deps, trace_id=trace_id)
    return None


def _record_render_inventory(
    batch: InventoryBatch, *, subject_id: str, content_version: str, deps: DefinitionDeps
) -> None:
    """Write the inventory rows a render's stores owe (`batch`) in their transaction
    (`VersionRecordWriter.write_inventory`), for the version `subject_id` and
    `content_version` name, before anything links them. A render that fell back after storing
    its file still writes them, so its object is inventoried and linked by no version, which
    the reconciliation sweep counts as neither orphaned nor missing."""
    entries = batch.entries
    if not entries:
        return
    with phase("record"):
        deps.version_writer.write_inventory(
            entries, subject_id=subject_id, content_version=content_version
        )


def _render_stored_rendering(
    *,
    subject_id: str,
    content_version: str,
    options: MintOptions,
    manifest: Manifest,
    deps: DefinitionDeps,
    trace_id: str | None,
    coverage_snapshot: CoverageSnapshot,
    recorded_cut: PartyTotalsCut | None = None,
    on_unreadable: Callable[[StoredArtifactLocation], None] | None = None,
) -> Manifest | None:
    """Render a missing request format from the version's servable stored frame
    (`servable_frame_location`) under one ledger reservation, priced by the frame's recorded
    rows (`located_frame_charge`), and record it after the reservation (`_render_read_frame`,
    with `recorded_cut`). Return `None` for a missing frame location or missing or corrupt
    frame bytes, telling `on_unreadable` of the location whose bytes are missing or corrupt.

    Once a servable frame location exists, and before the reservation and the frame read,
    `plan_stored_render` makes every refusal the stored version determines, and
    `refuse_located_frame_past_decode_bound` refuses a frame1 document past the decode bound on
    its recorded size. A version with no servable frame returns `None` before any plan, so its
    caller rebuilds as it would without the stored record's refusals. Whether a servable
    location's bytes are still in the store is known only by fetching them, so a refusal the
    plan makes also answers a version whose location row is servable and whose object is gone,
    which `datasets-maintenance sweep` reports as a missing object. A plan whose version's
    frame does not serve it (`StoredRenderPlan.frame_mode` `None`) returns `None` before the
    reservation and the frame read.
    """
    locations = deps.snapshot_reader.read_artifact_locations(subject_id, content_version)
    location = servable_frame_location(locations, now=deps.now())
    if location is None:
        return None
    plan = plan_stored_render(
        manifest,
        options=options,
        subject_id=subject_id,
        content_version=content_version,
        read_version=functools.partial(
            deps.snapshot_reader.read_version, subject_id, content_version
        ),
        read_locations=lambda: locations,
        deps=deps,
    )
    if plan.frame_mode is None:
        return None
    refuse_located_frame_past_decode_bound(location, deps=deps)
    charge, plan = located_frame_charge(
        location, options=options, plan=plan, rows=manifest.coverage.rows, deps=deps
    )
    # The frame loads whole, so the load and the render share the ledger that bounds a
    # mint's materialisation.
    return _render_read_frame(
        _located_read(location, deps=deps, on_unreadable=on_unreadable),
        charge=charge,
        subject_id=subject_id,
        content_version=content_version,
        options=options,
        manifest=manifest,
        deps=deps,
        trace_id=trace_id,
        coverage_index=coverage_snapshot.index,
        plan=plan,
        recorded_cut=recorded_cut,
    )


def render_frame_read(
    read: Callable[[], StoredFrame | None],
    *,
    subject_id: str,
    content_version: str,
    options: MintOptions,
    deps: DefinitionDeps,
    trace_id: str | None,
    coverage_snapshot: CoverageSnapshot,
    plan: StoredRenderPlan,
    charge: Price,
    revoked_under: Sequence[str] = (),
    recorded_cut: PartyTotalsCut | None = None,
) -> Manifest | None:
    """`head_rendering` of `options` from a stored frame the caller reads with `read`, as the
    files door reads a renewed object (`doors.files`): load the version narrowed to the
    rendering (`load_stored`, under `revoked_under`), which answers when it lists the
    rendering, and otherwise render it from the frame `read` returns under one ledger
    reservation of `charge` and record it after the reservation (`_render_read_frame`, with
    `recorded_cut`), sharing one render with every caller asking the version for it
    (`_rendered_once`). `plan` is the `plan_stored_render` decision the caller made from this
    version. It returns `None` when `read` does not return any frame, the plan's frame does not serve
    the rendering, or the render falls back (`_render_frame`)."""
    manifest = _narrowed_stored(
        subject_id=subject_id,
        content_version=content_version,
        deps=deps,
        options=options,
        revoked_under=revoked_under,
    )
    if _lists_rendering(manifest):
        return manifest
    if plan.frame_mode is None:
        return None
    resolved = resolve_enrichment(options, coverage=manifest.coverage)
    return _rendered_once(
        functools.partial(
            _render_read_frame,
            read,
            charge=charge,
            subject_id=subject_id,
            content_version=content_version,
            options=resolved,
            deps=deps,
            trace_id=trace_id,
            coverage_index=coverage_snapshot.index,
            plan=plan,
            recorded_cut=recorded_cut,
        ),
        manifest=manifest,
        subject_id=subject_id,
        content_version=content_version,
        options=options,
        resolved=resolved,
        deps=deps,
        revoked_under=revoked_under,
    )


class _MemorySink(io.BytesIO):
    """An `ArtifactSink` that keeps its bytes (`_HeldInMemory`)."""

    def __init__(self) -> None:
        super().__init__()
        self.stored: StoredArtifact | None = None

    def result(self) -> StoredArtifact:
        if self.stored is None:
            raise RuntimeError("result() is read once the open_put block commits")
        return self.stored


class _HeldInMemory:
    """The write half of an `ArtifactStore` that keeps each object in `objects` by digest, so
    a render written through it stores nothing (`render_unstored`). `render.render_and_store`
    and `render.render_and_store_canonical_frame` write through `open_put` alone."""

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    @contextmanager
    def open_put(self, *, tier: Tier) -> Generator[ArtifactSink]:
        sink = _MemorySink()
        yield sink
        data = sink.getvalue()
        digest = "sha256:" + hashlib.sha256(data).hexdigest()
        self.objects[digest] = data
        sink.stored = StoredArtifact(
            digest=digest,
            tier=tier,
            bucket="",
            object_name=digest,
            size_bytes=len(data),
            deduplicated=False,
        )


@dataclass(frozen=True)
class UnstoredFile:
    """A stored frame `render_unstored` made in memory: its media type, digest and bytes."""

    media_type: str
    digest: str
    data: bytes


@dataclass(frozen=True)
class UnstoredRendering:
    """A rendering `render_unstored` made in memory. `content_version` is the version it
    answers: the derived one (`render.DerivedVersion`) when a groupby collapse or a
    party-totals cut changes the frame, else the version read. `artifact` is the rendering's
    entry and `data` its bytes. `rows` counts the rows of the version it answers. `frame` is
    the derived version's canonical frame, `None` when the rendering answers the version
    read. `warnings` are the warnings its render raised, as a stored rendering's manifest
    adds them (`reshape_warning_models`)."""

    content_version: str
    artifact: ArtifactEntryModel
    data: bytes
    rows: int
    frame: UnstoredFile | None
    warnings: tuple[WarningModel, ...] = ()


@dataclass(frozen=True)
class UnstoredPlan:
    """What `plan_unstored` decided from records: the options with a default enrichment
    resolved, the stored frame the render reads, the render plan, and the ledger bytes the
    render has (`located_frame_charge`), which the verification that makes it reserves."""

    options: MintOptions
    location: StoredArtifactLocation
    plan: StoredRenderPlan
    charge: Price


def plan_unstored(
    *,
    subject_id: str,
    content_version: str,
    options: MintOptions,
    manifest: Manifest,
    deps: DefinitionDeps,
) -> UnstoredPlan | None:
    """The records half of an in-memory rendering (`render_unstored`): the version's servable
    stored frame, the render plan of `options` over it and the render's ledger charge, which
    has no move facts' summed read (`StoredRenderPlan.facts_fold` off), with every refusal
    they decide made, before any reservation or frame read. `None` where no
    rendering can be made from records: no servable stored frame, or the version's frame
    does not serve the rendering.

    Raises:
        As `plan_stored_render`, `refuse_located_frame_past_decode_bound` and
        `located_frame_charge`.
    """
    options = resolve_enrichment(options, coverage=manifest.coverage)
    locations = deps.snapshot_reader.read_artifact_locations(subject_id, content_version)
    location = servable_frame_location(locations, now=deps.now())
    if location is None:
        return None
    plan = plan_stored_render(
        manifest,
        options=options,
        subject_id=subject_id,
        content_version=content_version,
        read_version=functools.partial(
            deps.snapshot_reader.read_version, subject_id, content_version
        ),
        read_locations=lambda: locations,
        deps=deps,
    )
    if plan.frame_mode is None:
        return None
    refuse_located_frame_past_decode_bound(location, deps=deps)
    # An in-memory rendering is stored nowhere, so no record states its move facts: its price
    # has no summed read, and a verification's total has no facts' fold.
    charge, plan = located_frame_charge(
        location,
        options=options,
        plan=replace(plan, facts_fold=False, facts_groups=None),
        rows=manifest.coverage.rows,
        deps=deps,
    )
    return UnstoredPlan(options=options, location=location, plan=plan, charge=charge)


def render_unstored(
    *,
    subject_id: str,
    content_version: str,
    planned: UnstoredPlan,
    manifest: Manifest,
    deps: DefinitionDeps,
    coverage_snapshot: CoverageSnapshot,
) -> UnstoredRendering | None:
    """The rendering `planned` names of the stored version `manifest`, rendered in memory from
    the stored frame it located as `_render_stored_rendering` renders it. `planned` is what
    `plan_unstored` decided from records, taken before the caller's reservation, so this reads
    no record. It stores and records nothing: no artefact, link or derived version. Its reads
    move no object between tiers (`ArtifactStore.get`). The rendering's bytes outlive this
    call, so the caller reserves `planned.charge` until it has read them (`analysis.verify_analysis`), and with a
    ledger and no reservation in the current context it raises `RuntimeError` before it reads
    anything.

    Returns `None` when the stored frame's bytes are gone or corrupt, or a derived version's
    frame renders another version (`_render_frame` falls back to the base frame then).

    Raises:
        RuntimeError: `deps` has a ledger and the context has no reservation of it.
        As `_render_stored_rendering`.
    """
    if deps.materialise_ledger is not None and not holding():
        raise RuntimeError("an in-memory rendering was asked outside a ledger reservation")
    options, location, plan = planned.options, planned.location, planned.plan

    def read() -> bytes | None:
        try:
            return deps.artifact_store.get(
                artifact_digest=location.artifact_digest, tier=Tier(location.tier)
            )
        except (ArtifactNotFoundError, ArtifactIntegrityError):
            return None

    held = _HeldInMemory()
    # The render writes through `open_put` alone, which `_HeldInMemory` keeps in memory.
    memory = cast("ArtifactStore", held)
    stored_frame = read_located_frame(location, read=read)
    if stored_frame is None:
        return None
    rendered, _ = _rendered_from_frame(
        subject_id=subject_id,
        content_version=content_version,
        options=options,
        manifest=manifest,
        deps=deps,
        coverage_index=coverage_snapshot.index,
        frame=stored_frame,
        plan=plan,
        artifact_store=memory,
        recorded_cut=None,
        # The caller's reservation is active here. Its renderings are unbundled analysis roots,
        # whose citations read no graph.
        citations=render_citations(
            manifest, options=options, deps=deps, coverage_index=coverage_snapshot.index
        ),
        # No link keeps an in-memory rendering's facts.
        move_facts=False,
    )
    derived = rendered.derived
    if derived is None:
        frame = None
    elif plan.frame_mode is not FrameMode.RAW:
        return None
    else:
        record = render_and_store_canonical_frame(
            frame_chunks=derived.frame_chunks(),
            subject_id=subject_id,
            content_version=derived.content_version,
            artifact_store=memory,
        )
        frame = UnstoredFile(
            media_type=record.media_type,
            digest=record.artifact_digest,
            data=held.objects[record.artifact_digest],
        )
    return UnstoredRendering(
        content_version=content_version if derived is None else derived.content_version,
        artifact=rendered.artifact,
        data=held.objects[rendered.artifact.artifact_digest],
        rows=manifest.coverage.rows if derived is None else derived.rows,
        frame=frame,
        warnings=reshape_warning_models(rendered.warnings),
    )


def head_rendering(
    *,
    subject_id: str,
    content_version: str,
    deps: DefinitionDeps,
    options: MintOptions | None,
    trace_id: str | None,
    coverage_snapshot: CoverageSnapshot,
    render: bool = True,
    revoked_under: Sequence[str] = (),
    recorded_cut: PartyTotalsCut | None = None,
    on_unreadable: Callable[[StoredArtifactLocation], None] | None = None,
) -> Manifest | None:
    """Load the stored version, narrowed to the rendering `options` names. `options` `None`
    loads the version without its artefacts. `revoked_under` is `load_stored`'s. Options asking
    for the default enrichment resolve against the version this one read returns
    (`resolve_enrichment`).

    A rendering not linked to the version renders from the stored frame when `render`
    (`_render_stored_rendering`). Return `None`
    when neither the stored nor that rendering can
    serve the request, or the rendering is missing and `render` is false. The caller then
    re-materialises or hands the call on. `coverage_snapshot` feeds an on-demand bundle's
    documentation read.

    The render takes one ledger reservation. Callers asking one version for one rendering
    share one render (`deps.rebuilds`, keyed by `render_flight_key`): a caller arriving while
    another renders it waits for that render, up to its deadline, then reads the version
    again and answers from the rendering it linked, or renders it itself when that render
    linked none. A caller asking for another rendering, or for none, never waits on it. A
    caller with a ledger reservation renders beside it without waiting on another caller's
    render, since a holder waits on no other holder (`pricing`, rule 3).

    A `recorded_cut` argument is the party-totals cut a derived version's trace records, which
    a render of that version from this, its base version's frame, replays
    (`render.render_and_store`). `on_unreadable` is told of a servable stored frame location
    the render found missing or corrupt (`_render_stored_rendering`).

    Raises:
        MintBackpressure: The render this caller waited on still runs at its deadline
            (`admission.RebuildFlights.turn`).
    """
    manifest = _narrowed_stored(
        subject_id=subject_id,
        content_version=content_version,
        deps=deps,
        options=options,
        revoked_under=revoked_under,
    )
    if options is None or _lists_rendering(manifest):
        return manifest
    if not render:
        return None
    resolved = resolve_enrichment(options, coverage=manifest.coverage)
    return _rendered_once(
        functools.partial(
            _render_stored_rendering,
            subject_id=subject_id,
            content_version=content_version,
            options=resolved,
            deps=deps,
            trace_id=trace_id,
            coverage_snapshot=coverage_snapshot,
            recorded_cut=recorded_cut,
            on_unreadable=on_unreadable,
        ),
        manifest=manifest,
        subject_id=subject_id,
        content_version=content_version,
        options=options,
        resolved=resolved,
        deps=deps,
        revoked_under=revoked_under,
    )


def _rendered_once(
    render: Callable[..., Manifest | None],
    *,
    manifest: Manifest,
    subject_id: str,
    content_version: str,
    options: MintOptions,
    resolved: MintOptions,
    deps: DefinitionDeps,
    revoked_under: Sequence[str],
) -> Manifest | None:
    """`render(manifest=...)` of the rendering `options` names, `resolved` with its default
    enrichment resolved, from the stored version `manifest`, which does not list it, shared
    with every caller rendering it in this process (`head_rendering`, `render_frame_read`).
    A caller that waited on another's render reads the version narrowed to the rendering
    again, under `revoked_under`, and answers from it when it lists the rendering. A caller
    with a ledger reservation renders without waiting."""
    if holding():
        return render(manifest=manifest)
    with deps.rebuilds.turn(
        render_flight_key(subject_id, content_version, options=resolved, deps=deps),
        deadline=deps.deadline,
        wait_seconds=deps.settings.materialise_wait_seconds,
    ) as waited:
        if waited:
            manifest = _narrowed_stored(
                subject_id=subject_id,
                content_version=content_version,
                deps=deps,
                options=options,
                revoked_under=revoked_under,
            )
            if _lists_rendering(manifest):
                return manifest
        return render(manifest=manifest)


def render_flight_key(
    subject_id: str, content_version: str, *, options: MintOptions, deps: DefinitionDeps
) -> tuple[str, str, str, tuple[str, ...]]:
    """The key one render of the rendering `options` names, its default enrichment resolved,
    from the stored version `content_version` of `subject_id` shares (`head_rendering`): the
    subject, the version and the keys the rendering is linked under
    (`render.artifact_rendering_keys`). A subject's rebuild is keyed by its id alone, so the
    two never meet."""
    keys = artifact_rendering_keys(
        options, site=deps.settings.site, enrichment_digest=deps.code_index.enrichment_digest
    )
    return ("render", subject_id, content_version, keys)


def _narrowed_stored(
    *,
    subject_id: str,
    content_version: str,
    deps: DefinitionDeps,
    options: MintOptions | None,
    revoked_under: Sequence[str],
) -> Manifest:
    """The stored version, its artefacts narrowed to the rendering `options` names, or with no
    artefacts for `options` `None` (`load_stored`, under `revoked_under`). Every stored read
    of a rendering, linked or rendered now, passes here, so a `groupby` sum of a stored
    `latest` frame whose window spans several years refuses before it is served
    (`groupby.refuse_stored_mixed_latest_sum`).

    Raises:
        RollupNotSummableError: `options` sums the statistical variables of such a frame.
    """
    keys = (
        resolved_rendering_keys(
            options, site=deps.settings.site, enrichment_digest=deps.code_index.enrichment_digest
        )
        if options is not None
        else None
    )
    manifest = load_stored(
        subject_id=subject_id,
        content_version=content_version,
        deps=deps,
        include_artifacts=options is not None,
        rendering_keys=keys,
        revoked_under=revoked_under,
    )
    if options is not None:
        refuse_stored_mixed_latest_sum(options.groupby, manifest.coverage.window)
    return manifest


def _lists_rendering(manifest: Manifest) -> bool:
    """Whether the narrowed stored version `manifest` lists the rendering it was narrowed to.
    The snapshot loader keeps `series-statistics/1` even when that rendering is absent, so this
    looks for an artefact of another rendering."""
    return any(not is_statistics_rendering(a.rendering) for a in manifest.artifacts)


@dataclass(frozen=True)
class HeadRead:
    """The served definition and its head as read from the head store, `head` `None` when the
    subject has none. `verdict` is the freshness verdict a caller already reached on it
    (`serve_current_head`), so `serve_current` neither reads nor judges the head again."""

    stored: StoredDefinition
    head: SubjectHead | None
    verdict: _Freshness | None = None


def _rebuild_mark(head: SubjectHead | None) -> tuple[str, datetime] | None:
    """What a rebuild writes to a head and a confirmation leaves alone."""
    return None if head is None else (head.content_version, head.materialised_at)


def _head_import(head: SubjectHead) -> str | None:
    """The `imported_data` digest `head`'s run was keyed on (`run_imported_data`), or `None`."""
    keyed = head.dependencies.get("imported_data") if head.dependencies is not None else None
    return keyed if isinstance(keyed, str) else None


def _import_replaced(head: SubjectHead) -> bool:
    """Whether `head` is keyed on an import other than the one the bound graph release
    includes. A head keyed on none, or a call with no release bound, has none to compare."""
    keyed = _head_import(head)
    bound = bound_release_or_none()
    return keyed is not None and bound is not None and keyed != bound.imported_data


def _serves_mixed_latest_years(head: SubjectHead) -> bool:
    """Whether `head`'s version serves its `latest` members at different periods: its
    fingerprint records them served at more than one (`serves_several_latest_periods`, read
    whatever the fingerprint's schema), or, with no fingerprint, its version record stores a
    `latest` window spanning several years (`SubjectHead.mixed_latest_window`). Such a
    version was minted before a `latest` read served one period, and its next mint
    rebuilds."""
    if head.dependencies is None:
        return head.mixed_latest_window
    return serves_several_latest_periods(head.dependencies)


def _donor_membership_moved(head: SubjectHead) -> bool:
    """Whether `head`'s run read DAC2a or the CRS under a provider membership other than the one
    deployed now (`dfo_data_tools.materialise.run.dependencies.unstamped_donor_membership`): it read private
    providers' rows where an ODA provider side now lists official providers alone. Such a head does not
    serve on any head path, and its next mint rebuilds."""
    return unstamped_donor_membership(head.dependencies)


def _max_age(head: SubjectHead, *, deps: DefinitionDeps) -> timedelta:
    """The age past which `head` rebuilds: `head_imported_data_max_age_seconds` for a head
    keyed on the bound release's import, `head_max_age` for any other."""
    if _head_import(head) is not None and bound_release_or_none() is not None:
        return timedelta(seconds=deps.settings.head_imported_data_max_age_seconds)
    return deps.head_max_age


def _head_is_fresh(head: SubjectHead, *, now: datetime, deps: DefinitionDeps) -> bool:
    """Whether `head` was confirmed inside the recheck window and the import it is keyed
    on, if any, is still the bound release's."""
    return now - head.confirmed_at < deps.head_recheck_interval and not _import_replaced(head)


def _labels_repair_due(head: SubjectHead, *, now: datetime, deps: DefinitionDeps) -> bool:
    """Whether `head` rebuilds to read its version's labels: its version's record has a
    profile whose labels were not read (`SubjectHead.labels_incomplete`) and the head was
    materialised at least `head_recheck_interval` ago. Every rebuild moves `materialised_at`,
    one that fails the read again included, so a version whose labels keep failing rebuilds at
    most once per recheck window, and the rebuild that reads them clears the marker
    (`version_store._refresh_labelled_profile`)."""
    return bool(head.labels_incomplete) and now - head.materialised_at >= deps.head_recheck_interval


def _head_serves_fresh(head: SubjectHead, *, now: datetime, deps: DefinitionDeps) -> bool:
    """Whether `head` serves by its recheck window alone (`_head_is_fresh`) with no label
    repair due (`_labels_repair_due`) and its provider membership current
    (`_donor_membership_moved`)."""
    return (
        _head_is_fresh(head, now=now, deps=deps)
        and not _labels_repair_due(head, now=now, deps=deps)
        and not _donor_membership_moved(head)
    )


def stored_head_servable(
    head: SubjectHead | None,
    *,
    now: datetime,
    recheck_interval: timedelta,
    serve_stale_max_age: timedelta,
) -> TypeGuard[SubjectHead]:
    """Whether a stored read serves from `head` at `now` by its head rule alone, before its
    version's revocation is read: a head keyed on no import, or on the one the bound release
    includes, confirmed inside `recheck_interval` or materialised less than
    `serve_stale_max_age` (`head_serve_stale_max_age_seconds`) ago. No head, a replaced import,
    a version serving its `latest` members at different years (`_serves_mixed_latest_years`),
    a run read under another provider membership (`_donor_membership_moved`) and a head past that
    ceiling do not serve.

    `serve_stored_head`, `stored_head_version` and the stored-head check
    (`stored_heads.dataset_heads`) judge a head by this one rule, so the check answers the
    version a `latest: "stored"` read serves."""
    if (
        head is None
        or _import_replaced(head)
        or _serves_mixed_latest_years(head)
        or _donor_membership_moved(head)
    ):
        return False
    return (
        now - head.confirmed_at < recheck_interval
        or now - head.materialised_at < serve_stale_max_age
    )


# The rebuild reasons that name no fingerprint member (`serve_current`).
_NO_HEAD = "no_head"
_MAX_AGE = "max_age"
_IMPORTED_DATA = "imported_data"
_UNSERVABLE = "unservable"
_YEAR_COVERAGE = "year_coverage"
_LABELS_INCOMPLETE = "labels_incomplete"
# A head whose members serve at different `latest` years rebuilds under the fingerprint
# member that records those years, the reason the fingerprint check gives the same cause.
_LATEST_YEARS = "latest_years"
# A head whose run read DAC2a or the CRS under another provider membership rebuilds under the
# fingerprint member that records it.
_DONOR_MEMBERSHIP = "donor_membership"


def _fingerprint_changes(
    head: SubjectHead,
    requests: Sequence[MaterialisationRequest],
    *,
    graph: GraphReader,
    coverage: CoverageIndex,
    code_index: CodeIndex,
) -> tuple[str, ...]:
    """The members of `head`'s dependency fingerprint that differ from the one a run over
    `requests` would record now, read in one graph call, elected from `coverage` and digested
    under `dfo_data_tools.indexes.code_index` (`refreshed_dependencies`). A head with no readable fingerprint differs
    on `schema` and reads nothing."""
    stored = decode_dependencies(head.dependencies) if head.dependencies is not None else None
    if stored is None:
        return ("schema",)
    return dependency_changes(
        head.dependencies,
        refreshed_dependencies(
            stored, requests, graph=graph, coverage=coverage, code_index=code_index
        ),
    )


def _catalogue_unkeys(head: SubjectHead, requests: Sequence[MaterialisationRequest]) -> bool:
    """Whether `head` is keyed on an import the bound origin catalogue would not key a
    run over `requests` on: `run_imported_data` over their statistical variables and the head's sources and
    rate tables differs from the head's key, as when a catalogue built since lists base Data
    Commons as with a member. Reads memory alone."""
    keyed = _head_import(head)
    stored = decode_dependencies(head.dependencies) if head.dependencies is not None else None
    if keyed is None or stored is None:
        return False
    current = run_imported_data(
        stat_vars=(request.stat_var for request in requests),
        provenances=[ref for ref, _ in (*stored.sources, *stored.conversion_sources)],
    )
    return current != keyed


@dataclass(frozen=True)
class _Freshness:
    """A head freshness verdict: the head to serve, or `None` and why the call rebuilds."""

    head: SubjectHead | None
    rebuild_reason: str | None = None


def _judge_head(
    head: SubjectHead | None,
    *,
    stored: StoredDefinition,
    requests: Callable[[], Sequence[MaterialisationRequest]],
    now: datetime,
    deps: DefinitionDeps,
    coverage: CoverageIndex,
) -> _Freshness:
    """Whether `head`, the head of the served definition `stored`, is current (`serve_current`'s
    head rule). A head whose version serves its `latest` members at different years
    (`_serves_mixed_latest_years`) rebuilds under `latest_years`, and one read under another
    provider membership (`_donor_membership_moved`) under `donor_membership`, fresh or not, as
    `stored_head_servable` refuses both. A head keyed on an import the bound release does not include rebuilds, and so
    does one the bound catalogue would key on none now (`_catalogue_unkeys`). A head past the
    recheck window and younger than its maximum age (`_max_age`) whose fingerprint matches is
    confirmed, and the verdict serves the head the confirmation wrote,
    or the head a concurrent update left. The confirmation writes the family the check resolved
    under the serving basis. The fingerprint read and its election from
    `coverage` run under the definition's pinned provenances
    (`adapter.definition_read_scope`), as its materialisation does. A head whose version's
    labels were not read rebuilds once it has stood a recheck window (`_labels_repair_due`),
    fresh or not, with no fingerprint read."""
    subject_id = stored.spec_id
    if head is None:
        return _Freshness(head=None, rebuild_reason=_NO_HEAD)
    if _serves_mixed_latest_years(head):
        return _Freshness(head=None, rebuild_reason=_LATEST_YEARS)
    if _donor_membership_moved(head):
        return _Freshness(head=None, rebuild_reason=_DONOR_MEMBERSHIP)
    if _head_serves_fresh(head, now=now, deps=deps):
        return _Freshness(head=head)
    if _import_replaced(head):
        return _Freshness(head=None, rebuild_reason=_IMPORTED_DATA)
    if now - head.materialised_at >= _max_age(head, deps=deps):
        return _Freshness(head=None, rebuild_reason=_MAX_AGE)
    if _labels_repair_due(head, now=now, deps=deps):
        return _Freshness(head=None, rebuild_reason=_LABELS_INCOMPLETE)
    with (
        definition_read_scope(stored.identity, code_index=deps.code_index),
        phase("fingerprint"),
    ):
        resolved = requests()
        if _catalogue_unkeys(head, resolved):
            return _Freshness(head=None, rebuild_reason=_IMPORTED_DATA)
        changes = _fingerprint_changes(
            head, resolved, graph=deps.graph, coverage=coverage, code_index=deps.code_index
        )
    if changes:
        return _Freshness(head=None, rebuild_reason=",".join(changes))
    written = deps.head_store.confirm_head(
        subject_id=subject_id,
        content_version=head.content_version,
        family=definition_family(resolved),
        basis=family_basis(deps),
    )
    # A concurrent update won. Serve its head.
    winner = written if written is not None else deps.head_store.read_head(subject_id)
    if winner is None:
        return _Freshness(head=None, rebuild_reason=_NO_HEAD)
    return _Freshness(head=winner)


def _serve_head(
    served_head: SubjectHead,
    *,
    subject_id: str,
    deps: DefinitionDeps,
    coverage_snapshot: CoverageSnapshot,
    options: MintOptions | None,
    trace_id: str | None,
    load_head: HeadLoader | None,
    render: bool = True,
    revoked_under: Sequence[str] = (),
) -> Manifest | str:
    """The stored manifest answering the call from `served_head`, stamped `served_from: head`,
    or the reason the call rebuilds: `_UNSERVABLE` when the head cannot answer it, and
    `_YEAR_COVERAGE` when its version is a frame of one year whose year coverage was never
    counted (`year_coverage_counted`). The rebuild counts it, on the stored version when it
    makes the same one (`VersionRecordWriter.write_version`), so a head rebuilds once for it.
    `load_head` replaces `head_rendering`, and `revoked_under` is `load_stored`'s."""
    if load_head is not None:
        manifest = load_head(served_head.content_version, coverage_snapshot)
    else:
        manifest = head_rendering(
            subject_id=subject_id,
            content_version=served_head.content_version,
            deps=deps,
            options=options,
            trace_id=trace_id,
            coverage_snapshot=coverage_snapshot,
            render=render,
            revoked_under=revoked_under,
        )
    if manifest is None:
        return _UNSERVABLE
    if _year_coverage_uncounted(manifest):
        return _YEAR_COVERAGE
    return stamp_trace(
        manifest,
        served_from="head",
        confirmed_at=served_head.confirmed_at,
        family=_head_family(
            served_head,
            basis=family_basis(deps),
        ),
        coverage_stamp=coverage_snapshot.stamp,
    )


def _year_coverage_uncounted(manifest: Manifest) -> bool:
    """Whether `manifest` is a frame of one year whose year coverage was never counted
    (`year_coverage_counted`), which a head rebuilds once to count."""
    window = manifest.coverage.window or {}
    return (
        window.get("start_year") is not None
        and window.get("start_year") == window.get("end_year")
        and not year_coverage_counted(manifest.coverage.model_dump(mode="json"))
    )


# The counts every serve's timings line includes: upstream requests, store transactions,
# `signBlob` calls and the milliseconds spent waiting for a ledger reservation.
_SERVE_COUNTS = (
    "sdmx_requests",
    "graph_requests",
    "db_transactions",
    "sign_blob_calls",
    "permit_wait_ms",
)


def _serve_judged_head(
    verdict: _Freshness,
    *,
    subject_id: str,
    deps: DefinitionDeps,
    coverage_snapshot: CoverageSnapshot,
    options: MintOptions | None,
    trace_id: str | None,
    load_head: HeadLoader | None,
    revoked_under: Sequence[str],
) -> Manifest | str:
    """`_serve_head` on the head `verdict` serves, or the reason the call rebuilds."""
    if verdict.head is None:
        return cast(str, verdict.rebuild_reason)
    return _serve_head(
        verdict.head,
        subject_id=subject_id,
        deps=deps,
        coverage_snapshot=coverage_snapshot,
        options=options,
        trace_id=trace_id,
        load_head=load_head,
        revoked_under=revoked_under,
    )


def _labelled(manifest: Manifest, *, trigger: Trigger) -> Manifest:
    label("trigger", trigger)
    label("served_from", cast(str, manifest.trace["served_from"]))
    # Start every count, so a serve that did not send any request logs zero.
    for name in _SERVE_COUNTS:
        count(name, 0)
    return manifest


def serve_fresh_head(
    stored: StoredDefinition,
    *,
    deps: DefinitionDeps,
    options: MintOptions | None,
    trigger: Trigger,
    trace_id: str | None,
    revoked_under: Sequence[str] = (),
) -> Manifest | HeadRead:
    """The head's answer when the head is current and has the requested rendering, or the
    head it read. `revoked_under` is `load_stored`'s.

    This is `serve_current`'s recheck-window branch without rendering. It reads no graph, renders
    nothing, and materialises nothing, so it runs on the read executor. A `HeadRead` hands the call
    to the work executor, whose `serve_current` starts from that head.
    """
    with phase("coverage"):
        coverage_snapshot = deps.coverage.snapshot()
    with phase("head_read"):
        head = deps.head_store.read_head(stored.spec_id)
    if head is None or not _head_serves_fresh(head, now=deps.now(), deps=deps):
        return HeadRead(stored=stored, head=head)
    served = _serve_head(
        head,
        subject_id=stored.spec_id,
        deps=deps,
        coverage_snapshot=coverage_snapshot,
        options=options,
        trace_id=trace_id,
        load_head=None,
        render=False,
        revoked_under=revoked_under,
    )
    if isinstance(served, str):
        return HeadRead(stored=stored, head=head)
    return _labelled(served, trigger=trigger)


@dataclass(frozen=True)
class StoredHeadAnswer:
    """A stored head's answer to `GET /api/datasets/{id}` and the `x-dfo-freshness` it states
    (`serve_stored_head`)."""

    manifest: Manifest
    freshness: HeadFreshness


def serve_stored_head(
    stored: StoredDefinition,
    *,
    deps: DefinitionDeps,
    options: MintOptions,
    trigger: Trigger,
    trace_id: str | None,
    revoked_under: Sequence[str] = (),
) -> StoredHeadAnswer | HeadRead:
    """The head's answer when it has the requested rendering and can serve without a check,
    with its freshness, or the head it read. `revoked_under` is `load_stored`'s.

    `serve_fresh_head` with a stale branch, for the GET alone. A head confirmed inside the
    recheck window answers `current`. Past the window, a head whose import is not replaced and
    whose `materialised_at` is younger than `head_serve_stale_max_age_seconds` answers too, past
    `head_max_age` included, and its check runs on the worker as an operation
    (`submit_head_check`): `pending` while it runs or its task is created or its submission is
    younger than the time the create is given, `stale` when it could not be recorded or its task
    is still not created after that time (`head_check_state`). The read records the check's
    row, and the door joins the create before its response leaves. No head, a replaced import, a
    head past that ceiling, a missing rendering, an uncounted year coverage (`_serve_head`), or
    a check that failed for good hand the call to the work executor, as `serve_fresh_head` does,
    so the refusal that ended the check reaches the caller. It reads no graph, renders nothing,
    and materialises nothing.
    """
    with phase("coverage"):
        coverage_snapshot = deps.coverage.snapshot()
    with phase("head_read"):
        head = deps.head_store.read_head(stored.spec_id)
    now = deps.now()
    if not stored_head_servable(
        head,
        now=now,
        recheck_interval=deps.head_recheck_interval,
        serve_stale_max_age=timedelta(seconds=deps.settings.head_serve_stale_max_age_seconds),
    ):
        return HeadRead(stored=stored, head=head)
    fresh = _head_is_fresh(head, now=now, deps=deps)
    served = _serve_head(
        head,
        subject_id=stored.spec_id,
        deps=deps,
        coverage_snapshot=coverage_snapshot,
        options=options,
        trace_id=trace_id,
        load_head=None,
        render=False,
        revoked_under=revoked_under,
    )
    if isinstance(served, str):
        return HeadRead(stored=stored, head=head)
    freshness: HeadFreshness = "current"
    if not fresh:
        check = submit_head_check(
            subject_id=stored.spec_id,
            coverage_stamp=coverage_snapshot.stamp,
            operation_store=deps.operation_store,
            task_client=deps.task_client,
            backlog_max=deps.settings.operation_backlog_max,
            task_creates=deps.task_creates,
        )
        if check == "failed":
            return HeadRead(stored=stored, head=head)
        freshness = check
    label("freshness", freshness)
    return StoredHeadAnswer(manifest=_labelled(served, trigger=trigger), freshness=freshness)


@dataclass(frozen=True)
class StoredHeadVersion:
    """The dataset version a stored head names and the freshness the head GET states for it
    (`stored_head_version`)."""

    content_version: str
    freshness: HeadFreshness


def stored_head_version(
    stored: StoredDefinition, *, deps: DefinitionDeps, revoked_under: Sequence[str] = ()
) -> StoredHeadVersion:
    """The version the stored head of `stored` names, judged by `serve_stored_head`'s rules
    from the head and version records alone, for an analysis root under `latest: "stored"`. It
    renders nothing, reads no frame and no graph, and never waits on a rebuild while a head
    exists. A head confirmed inside the recheck window is `current`. Past the window and inside
    `head_serve_stale_max_age_seconds` since its materialisation, the head's check is submitted
    as the GET submits it (`request_head_check`), its task create handed to
    `deps.task_creates`, with the freshness the GET states for it (`head_check_state`). No
    head, a head keyed on an import the bound release does not include,
    and a head past that ceiling queue the rebuild, the head check operation the worker runs
    through `serve_current` (`head_check_operation`), in place of a rebuild in the request.
    `revoked_under` is `load_stored`'s.

    One difference from the GET is deliberate: a head whose version is a frame of one year
    whose year coverage was never counted serves as it stands, where the GET rebuilds it once
    (`_serve_head`'s `_YEAR_COVERAGE`). That rebuild counts the coverage on the version it
    makes, the same version, so the version a root reads and its key do not change.

    A head keyed on the bound release's import whose `head_imported_data_max_age_seconds`
    is at or past the ceiling answers 202 on every request once past the ceiling, since its
    check rebuilds it only past that max age. Only settings with that ceiling at or below the
    imported max age reach it.

    Raises:
        OperationSubmitted: The rebuild is queued, its row pending or running, or a check or
            rebuild failed for good, its row `failed`.
        SnapshotRevoked: The head's version is taken down.
        OperationBacklogFull, DatasetsStoreUnavailable: A rebuild could not be queued.
    """
    with phase("coverage"):
        coverage_stamp = deps.coverage.snapshot().stamp
    with phase("head_read"):
        head = deps.head_store.read_head(stored.spec_id)
    queue = functools.partial(
        head_check_operation,
        subject_id=stored.spec_id,
        coverage_stamp=coverage_stamp,
        operation_store=deps.operation_store,
        task_client=deps.task_client,
        backlog_max=deps.settings.operation_backlog_max,
    )
    now = deps.now()
    if not stored_head_servable(
        head,
        now=now,
        recheck_interval=deps.head_recheck_interval,
        serve_stale_max_age=timedelta(seconds=deps.settings.head_serve_stale_max_age_seconds),
    ):
        raise OperationSubmitted(operation=queue())
    fresh = _head_is_fresh(head, now=now, deps=deps)
    # The version's existence and revocation, as `load_stored` checks them, with no manifest,
    # which no caller here reads.
    with phase("snapshot_state"):
        read_stored_version(
            id=stored.spec_id,
            content_version=head.content_version,
            spec_reader=None,
            snapshot_reader=deps.snapshot_reader,
            now=deps.now(),
            revoked_under=revoked_under,
        )
    if fresh:
        return StoredHeadVersion(content_version=head.content_version, freshness="current")
    try:
        state, operation = request_head_check(
            subject_id=stored.spec_id,
            coverage_stamp=coverage_stamp,
            operation_store=deps.operation_store,
            task_client=deps.task_client,
            backlog_max=deps.settings.operation_backlog_max,
            task_creates=deps.task_creates,
        )
    except (OperationBacklogFull, DatasetsStoreUnavailable):
        logger.warning(
            "Datasets head check for %r not submitted; resolving the head as stale",
            stored.spec_id,
            exc_info=True,
        )
        return StoredHeadVersion(content_version=head.content_version, freshness="stale")
    if state == "failed":
        raise OperationSubmitted(operation=operation)
    return StoredHeadVersion(content_version=head.content_version, freshness=state)


def settled_version(
    subject_id: str, content_version: str, *, deps: DefinitionDeps, unusable: str | None = None
) -> Manifest | None:
    """The record of the version `content_version` of the served definition `subject_id`
    when a newest analysis root can read it from its stored frame: the frame servable now, or
    aged out of the working tier with its object still present, which renews in place
    (`operations.renewal.renew_location`, a server-side copy) so the root reads it
    servable. An aged frame of a head whose year coverage was never counted
    (`_year_coverage_uncounted`) stays aged, since the serve rebuilds that head. `None` when no
    linked frame survives, for which a serve rebuilds the head (`doors.definition.settle_head`).
    `None` too when the version links `unusable`, the digest of a servable stored frame whose
    bytes a read found missing or corrupt (`analysis.HeadFrameUnreadable`), since every read
    of the version locates that frame first and only a rebuild stores its bytes again. It
    renders nothing.

    Raises:
        SnapshotRevoked: The version is taken down under `subject_id`.
        As `renew_location`.
    """
    manifest = load_stored(
        subject_id=subject_id, content_version=content_version, deps=deps, include_artifacts=False
    )
    locations = deps.snapshot_reader.read_artifact_locations(subject_id, content_version)
    if any(link.artifact_digest == unusable for link in locations):
        return None
    servable = select_servable_locations(locations, now=deps.now())
    if stored_frame_location(servable) is not None:
        return manifest
    aged = stored_frame_location([link for link in locations if link not in servable])
    if aged is None:
        return None
    if _year_coverage_uncounted(manifest):
        # The serve rebuilds this head to count its year coverage, so its frame stays aged.
        return manifest
    renew_location(
        subject_id=subject_id,
        content_version=content_version,
        digest=aged.artifact_digest,
        queued_stored_at=aged.stored_at,
        deps=deps,
    )
    # The renewal reports whether it copied, and a concurrent renewal it adopted copies
    # nothing, so the frame is judged by its links as they stand now.
    locations = deps.snapshot_reader.read_artifact_locations(subject_id, content_version)
    if servable_frame_location(locations, now=deps.now()) is None:
        return None
    return manifest


def judge_settled_head(
    stored: StoredDefinition,
    *,
    requests: Callable[[], Sequence[MaterialisationRequest]],
    deps: DefinitionDeps,
    trace_id: str | None,
    unusable: str | None = None,
) -> Manifest | HeadRead:
    """The head of the served definition `stored` judged as `serve_current` judges it for a
    newest analysis root, with no rebuild: the manifest of the version a kept head serves,
    its frame renewed when aged (`settled_version`, given `unusable`), or the head read with a
    verdict naming why it rebuilds. `serve_current` given that `HeadRead` rebuilds at once,
    reading and judging the head no more. `requests` resolves the definition's members once,
    for the fingerprint comparison here and the rebuild after.

    Raises:
        SnapshotRevoked: The head's version is taken down under the served id.
        As `settled_version` and the fingerprint comparison.
    """
    snapshot = deps.coverage.snapshot()
    with phase("head_read"):
        head = deps.head_store.read_head(stored.spec_id)
    verdict = _judge_head(
        head, stored=stored, requests=requests, now=deps.now(), deps=deps, coverage=snapshot.index
    )
    served = _serve_judged_head(
        verdict,
        subject_id=stored.spec_id,
        deps=deps,
        coverage_snapshot=snapshot,
        options=None,
        trace_id=trace_id,
        load_head=lambda content_version, _snapshot: settled_version(
            stored.spec_id, content_version, deps=deps, unusable=unusable
        ),
        revoked_under=(),
    )
    if isinstance(served, str):
        return HeadRead(
            stored=stored, head=head, verdict=_Freshness(head=None, rebuild_reason=served)
        )
    return _labelled(served, trigger="get")


def fresh_head_version(stored: StoredDefinition, *, deps: DefinitionDeps) -> str | None:
    """The version the head of the served definition `stored` serves by its records alone,
    as `serve_current` serves a head inside its recheck window: a head confirmed inside
    `head_recheck_interval` whose import the bound release still includes, with no label repair
    due (`_labels_repair_due`), whose version's stored frame is servable now and whose year
    coverage is counted. `None` for any other head, which only a settle can judge
    (`settled_version`), an aged-out frame included. It reads no graph, no frame, renders
    nothing and waits on nothing.

    Raises:
        SnapshotRevoked: The head's version is taken down under the served id.
    """
    with phase("head_read"):
        head = deps.head_store.read_head(stored.spec_id)
    if head is None or not _head_serves_fresh(head, now=deps.now(), deps=deps):
        return None
    manifest = load_stored(
        subject_id=stored.spec_id,
        content_version=head.content_version,
        deps=deps,
        include_artifacts=False,
    )
    locations = deps.snapshot_reader.read_artifact_locations(stored.spec_id, head.content_version)
    if servable_frame_location(locations, now=deps.now()) is None:
        return None
    if _year_coverage_uncounted(manifest):
        return None
    return head.content_version


def serve_current_head(
    stored: StoredDefinition,
    *,
    requests: Sequence[MaterialisationRequest],
    options: MintOptions,
    trigger: Trigger,
    deps: DefinitionDeps,
    trace_id: str | None,
    coverage_snapshot: CoverageSnapshot,
    revoked_under: Sequence[str] = (),
) -> Manifest | HeadRead:
    """The head's answer when the head is current by `serve_current`'s rule and links the
    rendering `options` names, or the head it read with its verdict. `revoked_under` is
    `load_stored`'s.

    A mint calls this before admission, so a repeat mint of a current head answers from it
    without estimating or submitting an operation, and passes a `HeadRead` on to
    `serve_current`. It renders and materialises nothing. Past the recheck window it makes the
    one graph read the fingerprint comparison needs.
    """
    with phase("head_read"):
        head = deps.head_store.read_head(stored.spec_id)
    verdict = _judge_head(
        head,
        stored=stored,
        requests=lambda: requests,
        now=deps.now(),
        deps=deps,
        coverage=coverage_snapshot.index,
    )
    if verdict.head is None:
        return HeadRead(stored=stored, head=head, verdict=verdict)
    served = _serve_head(
        verdict.head,
        subject_id=stored.spec_id,
        deps=deps,
        coverage_snapshot=coverage_snapshot,
        options=options,
        trace_id=trace_id,
        load_head=None,
        render=False,
        revoked_under=revoked_under,
    )
    if isinstance(served, str):
        return HeadRead(stored=stored, head=head, verdict=verdict)
    return _labelled(served, trigger=trigger)


def serve_current(
    stored: StoredDefinition,
    *,
    resolve_requests: Callable[[], Sequence[MaterialisationRequest]],
    options: MintOptions | None,
    trigger: Trigger,
    deps: DefinitionDeps,
    trace_id: str | None,
    admitted: Estimate | None = None,
    coverage_snapshot: CoverageSnapshot | None = None,
    progress: RowProgress | None = None,
    load_head: HeadLoader | None = None,
    head_read: HeadRead | None = None,
    strip_pointer: bool = False,
    revoked_under: Sequence[str] = (),
    on_materialised: Callable[[str], None] | None = None,
) -> Manifest:
    """Serve the current version of the served definition `stored`, materialising and advancing
    the head when the head cannot answer. A head answers under `load_stored`'s
    `revoked_under`.

    One coverage snapshot serves each pass's head check, admission estimate, fetch, and response
    stamp: `coverage_snapshot` when given, else the service's. A head confirmed within
    `head_recheck_interval` serves with no read and skips rehydration. A missing rendering may
    need artefact-store reads. Past that window a head older than `head_max_age` rebuilds,
    which catches corrections no fingerprint member sees. Otherwise `resolve_requests` runs
    once and one graph read compares the head's dependency fingerprint: a match confirms the
    head and serves it, or the winner when another call advanced it first. A head with no
    fingerprint, a changed fingerprint, or a head that cannot render the request rebuilds with
    the observed head as `expected_head`, so a concurrent head update is never overwritten. The
    rebuild names its `rebuild_reason` on the timings line.

    Admission runs before any fetch. A caller that admitted the request passes its estimate as
    `admitted`, which sizes the raw-fetch guard. Otherwise an `options` call refuses an estimate
    over `deps.ceiling` (`refuse_inline_over_ceiling`), and a rendering call refuses Excel over
    its row cap and submits work over the sync budget, or any work when `deps.inline_rebuilds`
    is false, as an operation (`submit_over_budget`).
    A submission the operation backlog refuses reads the head again and answers from it when it
    now serves the call, as it does when that operation's run completed in between, so the
    backlog refusal stands only on a head read that follows it.

    Rebuilds share one run per subject in this process (`deps.rebuilds`). Every other caller
    waits for that run until its request deadline, then reads the head again and is served
    from it. The run ends once the head advances, so a waiter needing no rendering, or another
    one, never waits on the rendering the rebuilding caller asked for, and callers asking for
    the same rendering share one render of it (`head_rendering`). When the run ended without
    advancing the head, each waiter re-materialises itself and answers with its result or
    refusal.

    `load_head` replaces how a head answers the call: it returns the stored manifest to serve for
    the head's content version, or `None` to re-materialise. Omitted, the head serves the rendering
    `options` names (`head_rendering`). `head_read` is the head `serve_fresh_head` or
    `serve_current_head` read, with the verdict the latter reached; the first pass starts from it
    and later passes read the head. A rebuild that took its turn without waiting builds from the
    head it read, and stamps the confirmation of the head its run wrote. `progress` receives the
    materialiser's row progress. `strip_pointer` marks the refusals a rebuild's admission and
    materialisation raise (`without_pointers`) for a retrieval route, whose request has no body;
    refusals from a head hit keep their pointers. `on_materialised` receives the raw version a
    rebuild of this call materialised (`ServedDefinition.content_version`), the one its answer
    is or was derived from, whichever writer won the head.

    Returns a manifest stamped by `stamp_trace`.
    """
    while True:
        check = functools.partial(
            _check_currency,
            stored,
            resolve_requests=resolve_requests,
            options=options,
            trigger=trigger,
            deps=deps,
            trace_id=trace_id,
            admitted=admitted,
            progress=progress,
            load_head=load_head,
            head_read=head_read,
            strip_pointer=strip_pointer,
            revoked_under=revoked_under,
            on_materialised=on_materialised,
        )
        manifest = check(
            coverage_snapshot if coverage_snapshot is not None else deps.coverage.snapshot()
        )
        if manifest is not None:
            return _labelled(manifest, trigger=trigger)
        head_read = None


def _check_currency(
    stored: StoredDefinition,
    snapshot: CoverageSnapshot,
    *,
    resolve_requests: Callable[[], Sequence[MaterialisationRequest]],
    options: MintOptions | None,
    trigger: Trigger,
    deps: DefinitionDeps,
    trace_id: str | None,
    admitted: Estimate | None,
    progress: RowProgress | None,
    load_head: HeadLoader | None,
    head_read: HeadRead | None,
    strip_pointer: bool,
    revoked_under: Sequence[str],
    on_materialised: Callable[[str], None] | None = None,
) -> Manifest | None:
    """One pass of `serve_current` on the coverage snapshot `snapshot`. `None` means another
    caller rebuilt the subject while this one waited, so the head is read again."""
    subject_id = stored.spec_id
    if head_read is not None:
        head = head_read.head
    else:
        with phase("head_read"):
            head = deps.head_store.read_head(subject_id)
    now = deps.now()
    requests = functools.cache(resolve_requests)

    verdict = (
        head_read.verdict
        if head_read is not None and head_read.verdict is not None
        else _judge_head(
            head, stored=stored, requests=requests, now=now, deps=deps, coverage=snapshot.index
        )
    )
    answer_from_head = functools.partial(
        _serve_judged_head,
        subject_id=subject_id,
        deps=deps,
        coverage_snapshot=snapshot,
        options=options,
        trace_id=trace_id,
        load_head=load_head,
        revoked_under=revoked_under,
    )
    rebuild_reason = answer_from_head(verdict)
    if not isinstance(rebuild_reason, str):
        return rebuild_reason
    rebuild_requests = requests()
    with deps.rebuilds.turn(
        subject_id,
        deadline=deps.deadline,
        wait_seconds=deps.settings.materialise_wait_seconds,
    ) as waited:
        # A rebuild that ended while this caller waited advanced the head. One that failed
        # left it, and this caller then rebuilds as it would have alone.
        if waited:
            with phase("head_read"):
                current = deps.head_store.read_head(subject_id)
            if _rebuild_mark(current) != _rebuild_mark(head):
                return None
        label("rebuild_reason", rebuild_reason)
        try:
            served = _materialise_and_record(
                stored,
                requests=rebuild_requests,
                options=options,
                trigger=trigger,
                deps=deps,
                trace_id=trace_id,
                expected_head=head,
                coverage_snapshot=snapshot,
                admitted=admitted,
                progress=progress,
                strip_pointer=strip_pointer,
            )
        except OperationBacklogFull:
            # The refusal stands only on a head read that follows it.
            with phase("head_read"):
                current = deps.head_store.read_head(subject_id)
            recheck = answer_from_head(
                _judge_head(
                    current,
                    stored=stored,
                    requests=requests,
                    now=deps.now(),
                    deps=deps,
                    coverage=snapshot.index,
                )
            )
            if isinstance(recheck, str):
                raise
            return recheck
    # The turn ends once the head has advanced, so a caller that waited on it answers from the
    # head whatever rendering it asks for. The rendering this call asks for takes a render
    # separate flight (`head_rendering`), which a waiter asking for it joins.
    if on_materialised is not None:
        on_materialised(served.content_version)
    if trigger != "worker" and served.head is not None:
        # Only a store that won the head queues, since a render ahead renders from the head.
        _queue_render_ahead(subject_id, served.content_version, snapshot=snapshot, deps=deps)
    written = served.head
    if written is None:
        # A concurrent update won the head. Stamp its confirmation.
        with phase("head_read"):
            written = deps.head_store.read_head(subject_id)
    manifest = served.manifest
    if options is not None:
        manifest = _minted_rendering(
            served,
            subject_id=subject_id,
            options=options,
            deps=deps,
            coverage_snapshot=snapshot,
            trace_id=trace_id,
            revoked_under=revoked_under,
            strip_pointer=strip_pointer,
        )
    return stamp_trace(
        manifest,
        served_from="materialise",
        confirmed_at=written.confirmed_at if written is not None else now,
        family=served.family,
        coverage_stamp=snapshot.stamp,
    )


def _minted_rendering(
    served: ServedDefinition,
    *,
    subject_id: str,
    options: MintOptions,
    deps: DefinitionDeps,
    coverage_snapshot: CoverageSnapshot,
    trace_id: str | None,
    revoked_under: Sequence[str],
    strip_pointer: bool,
) -> Manifest:
    """The answer to a call asking for `options` from the version its rebuild only recorded
    (`ServedDefinition.content_version`), made as a head answers it (`head_rendering`, under
    `load_stored`'s `revoked_under`): a linked rendering, or one rendered from the stored frame
    under a separate reservation (`render` price), its citations read before it. It includes
    the rebuild's diagnostics (`ServedDefinition.manifest`), which say how the response was
    produced, under the catalogue bound to this call, whatever the stored record's read
    states. A caller's
    `HeadLoader` is not asked, since it decides whether a head answers before any rebuild, as
    the frame refresh's does (`doors.refresh`), and the rebuild has settled that. The rebuild's
    reservation and its turn have ended, so the render waits on the ledger as any head hit does
    and may raise retryable `MintBackpressure`, after which the retry is a head hit. It shares
    one render with every caller asking the version for the same rendering
    (`head_rendering`), the callers that waited on the rebuild among them. A render that
    refuses leaves the version recorded and the head advanced, and with
    `strip_pointer` a body-pointing refusal is marked `without_pointers`, as the rebuild's
    are.

    Raises:
        DatasetsStoreUnavailable: The version answers nothing, as when its stored frame's bytes
            are missing or corrupt, logged as `MINTED_VERSION_UNREADABLE_MARKER`. It is
            retryable, and the call does not rebuild again.
    """
    content_version = served.content_version
    try:
        manifest = head_rendering(
            subject_id=subject_id,
            content_version=content_version,
            deps=deps,
            options=options,
            trace_id=trace_id,
            coverage_snapshot=coverage_snapshot,
            revoked_under=revoked_under,
        )
    except _BODY_POINTING_REFUSALS as exc:
        if strip_pointer:
            without_pointers(exc)
        raise
    if manifest is None:
        logger.error(
            "%s subject_id=%s content_version=%s",
            MINTED_VERSION_UNREADABLE_MARKER,
            subject_id,
            content_version,
        )
        raise DatasetsStoreUnavailable(
            f"the version {content_version} this call recorded has no readable stored frame"
        )
    return manifest.model_copy(update={"diagnostics": list(served.manifest.diagnostics)})


def _queue_render_ahead(
    subject_id: str, content_version: str, *, snapshot: CoverageSnapshot, deps: DefinitionDeps
) -> None:
    """Queue the render ahead from `content_version`, which a rebuild on a request thread recently
    stored, for the worker (`operations.render_ahead_queue`), when an analysis root read a
    rendering of the dataset within the render-ahead window. A failure is logged and fails
    nothing."""
    settings = deps.settings
    lister = deps.version_lister
    if lister is None or settings.render_ahead_per_head <= 0:
        return
    since = deps.now() - timedelta(seconds=settings.render_ahead_read_window_seconds)
    try:
        with phase("render_ahead_queue"):
            if not lister.renderings_read_since(subject_id, read_since=since):
                return
            queue_render_ahead(
                subject_id=subject_id,
                head_content_version=content_version,
                coverage_stamp=snapshot.stamp,
                operation_store=deps.operation_store,
                task_client=deps.task_client,
                backlog_max=settings.operation_backlog_max,
            )
    except Exception:
        logger.warning(
            "Datasets: queueing the render ahead of %r from %r failed",
            subject_id,
            content_version,
            exc_info=True,
        )


def _admitted_ceiling(
    stored: StoredDefinition,
    *,
    requests: Sequence[MaterialisationRequest],
    options: MintOptions | None,
    deps: DefinitionDeps,
    coverage_snapshot: CoverageSnapshot,
    admitted: Estimate | None,
) -> int:
    """Admit a materialisation and return its raw-fetch guard (`serve_current`)."""
    if admitted is not None:
        return raw_fetch_guard(admitted, floor=deps.ceiling)
    estimate = sync_estimate(
        requests,
        index=coverage_snapshot.index,
        member_concurrency=deps.member_concurrency,
        composite=identity_composite(stored.identity, code_index=deps.code_index),
    )
    if options is None:
        refuse_inline_over_ceiling(estimate, ceiling=deps.ceiling)
        return deps.ceiling
    refuse_excel_over_estimate(
        estimate,
        format=options.format,
        splits_totals=xlsx_splits_totals(
            options,
            identity=stored.identity,
            role_columns=identity_role_keys(stored.identity),
            parties=deps.code_index.parties,
            datasets=elected_provenances(requests),
        ),
    )
    submit_over_budget(
        subject_id=stored.spec_id,
        options=options,
        estimate=estimate,
        coverage_stamp=coverage_snapshot.stamp,
        operation_store=deps.operation_store,
        task_client=deps.task_client,
        within_budget=deps.inline_rebuilds
        and within_sync_budget(
            estimate,
            sync_budget_rows=deps.settings.sync_budget_rows,
            sync_budget_requests=deps.settings.sync_budget_requests,
        ),
        async_max_rows=deps.settings.async_max_rows,
        async_max_requests=deps.settings.async_max_requests,
        members=[request.stat_var for request in requests],
    )
    return raw_fetch_guard(estimate, floor=deps.ceiling)


def _materialise_and_record(
    stored: StoredDefinition,
    *,
    requests: Sequence[MaterialisationRequest],
    options: MintOptions | None,
    trigger: Trigger,
    deps: DefinitionDeps,
    trace_id: str | None,
    expected_head: SubjectHead | None,
    coverage_snapshot: CoverageSnapshot,
    admitted: Estimate | None,
    progress: RowProgress | None,
    strip_pointer: bool,
) -> ServedDefinition:
    """Admit, materialise, record the version and the run under `trigger`, and advance the head
    from `expected_head`. With `strip_pointer` a body-pointing refusal is marked
    `without_pointers`.

    The materialisation reads under `deps.variable_breadth` with `refuse_unread`, since the
    version stores its election: a single-place tie the breadth would decide refuses
    `VariableBreadthUnreadError` when the breadth cannot be read, so every trigger of one
    definition elects one facet."""
    try:
        ceiling = _admitted_ceiling(
            stored,
            requests=requests,
            options=options,
            deps=deps,
            coverage_snapshot=coverage_snapshot,
            admitted=admitted,
        )
        with bound_variable_breadth(deps.variable_breadth, refuse_unread=True):
            return serve_definition(
                stored=stored,
                requests=requests,
                deps=serve_deps(deps),
                trigger=trigger,
                trace_id=trace_id,
                expected_head=expected_head,
                ceiling=ceiling,
                coverage_stamp=coverage_snapshot.stamp,
                coverage_index=coverage_snapshot.index,
                progress=progress,
            )
    except _BODY_POINTING_REFUSALS as exc:
        if strip_pointer:
            without_pointers(exc)
        raise


__all__ = [
    "DefinitionDeps",
    "HeadLoader",
    "HeadRead",
    "StoredHeadAnswer",
    "StoredHeadVersion",
    "StoredRenderPlan",
    "StoredTraceMissingResolvedStatVars",
    "Trigger",
    "UnstoredFile",
    "UnstoredPlan",
    "UnstoredRendering",
    "facts_fold_groups",
    "fresh_head_version",
    "head_rendering",
    "judge_settled_head",
    "load_stored",
    "plan_stored_render",
    "plan_unstored",
    "render_citations",
    "render_unstored",
    "serve_current",
    "serve_current_head",
    "serve_deps",
    "serve_fresh_head",
    "serve_stored_head",
    "settled_version",
    "stamp_trace",
    "stored_head_servable",
    "stored_head_version",
    "without_pointers",
]
