from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import cast

from dfo_apis.datasets.admission.admission import RebuildFlights
from dfo_apis.datasets.admission.ledger import ByteLedger
from dfo_apis.datasets.frames.move_facts import coverage_key, facts_stamp
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.serving.operations.move_facts_sweep import SweptFiles
from dfo_apis.datasets.serving.operations.store import NullOperationStore, OperationStore
from dfo_apis.datasets.serving.operations.task_client import NullTaskClient, TaskClient
from dfo_apis.datasets.serving.operations.task_create_pool import InlineTaskCreates, TaskCreates
from dfo_apis.datasets.serving.reads.persisted_responses import ServeDeps
from dfo_apis.datasets.wire.codes.materialise import ExcludedByRegistry
from dfo_apis.datasets.wire.models.manifest import Manifest
from dfo_apis.datasets.wire.records.versions import (
    HeadFence,
    HeadStore,
    NullHeadWriter,
    NullVersionRecordWriter,
    SubjectHead,
    VersionLister,
    VersionRecordWriter,
)
from dfo_apis.stores.artifacts.store import ArtifactStore
from dfo_apis.stores.database.clock import Clock, utc_now
from dfo_apis.stores.dataset_records.snapshot import SnapshotReader, stamped_reader
from dfo_apis.stores.specs.reader import SpecReader
from dfo_apis.stores.specs.registry import SpecRegistry
from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from dfo_data_tools.indexes.binding.release import current_release
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot, ServedCoverage
from dfo_data_tools.indexes.statvar_members.cache import MemberEnumerator
from dfo_data_tools.materialise.facets.candidates import VariableBreadthReader
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from dfo_data_tools.materialise.reads.enrichment import EnrichmentLookup
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.materialise.vocabulary.errors import (
    DefaultFacetUndefinedError,
    FacetNotAvailableError,
)
from dfo_data_tools.materialise.vocabulary.trace import StatedFamily, family_stated_at, with_family
from dfo_data_tools.platform.wire.problem import Refusal

__all__ = [
    "DefinitionDeps",
    "HeadLoader",
    "StoredTraceMissingResolvedStatVars",
    "serve_deps",
    "stamp_trace",
    "without_pointers",
]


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
