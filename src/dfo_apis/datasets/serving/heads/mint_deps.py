"""Dependencies shared by the mint door and its kind resolvers.

The mint door builds one per request from the surface's `Deps` (`dfo_apis.datasets.doors.minting.mint`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta
from typing import cast

from dfo_apis.datasets.admission.admission import RebuildFlights
from dfo_apis.datasets.admission.ledger import ByteLedger
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.serving.operations.store import NullOperationStore, OperationStore
from dfo_apis.datasets.serving.operations.task_client import NullTaskClient, TaskClient
from dfo_apis.datasets.serving.reads.definition_deps import DefinitionDeps
from dfo_apis.datasets.wire.records.versions import (
    HeadStore,
    NullHeadWriter,
    NullVersionRecordWriter,
    VersionLister,
    VersionRecordWriter,
)
from dfo_apis.stores.artifacts.store import ArtifactStore
from dfo_apis.stores.database.clock import Clock, utc_now
from dfo_apis.stores.dataset_records.snapshot import SnapshotReader
from dfo_apis.stores.specs.reader import SpecReader
from dfo_apis.stores.specs.registry import SpecRegistry
from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.series_coverage.shared import ServedCoverage
from dfo_data_tools.indexes.statvar_members.cache import MemberEnumerator
from dfo_data_tools.materialise.facets.candidates import VariableBreadthReader
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from dfo_data_tools.materialise.reads.enrichment import EnrichmentLookup
from dfo_data_tools.materialise.reads.graph import GraphReader


@dataclass
class MintDeps:
    registry: SpecRegistry
    spec_reader: SpecReader
    sdmx: SdmxClient
    graph: GraphReader
    artifact_store: ArtifactStore
    materialiser_build: str
    capability_version: str
    ceiling: int
    member_concurrency: int
    # The process's shared enumerator (`dfo_data_tools.indexes.statvar_members.cache.shared_enumerator`), which has no
    # graph. Direct kind resolvers use it.
    enumerator: MemberEnumerator
    # Shares `graph` and caches country-code and label lookups for the process lifetime.
    enrichment: EnrichmentLookup
    # The code index this request reads decodes `StatVar`-declared code systems during rendering.
    code_index: CodeIndex
    # One process-wide cache shared by materialisations.
    rate_cache: RateTableCache
    # Process-wide service used by admission before SDMX calls. It stays outside `ServeDeps`.
    coverage: ServedCoverage
    version_writer: VersionRecordWriter = field(default_factory=NullVersionRecordWriter)
    # Passed to `dfo_apis.datasets.serving.reads.persisted_responses.ServeDeps.snapshot_reader`.
    snapshot_reader: SnapshotReader | None = None
    # The serve path reads this before materialisation and advances it after each rebuild.
    head_store: HeadStore = field(default_factory=NullHeadWriter)
    # `None` means materialisation concurrency is unbounded.
    materialise_ledger: ByteLedger | None = None
    # Absolute monotonic deadline for this request's SDMX work. The door sets
    # it on the per-request dependency copy.
    deadline: float | None = None
    # Over-budget submissions use these clients. Inline requests keep the Null defaults.
    operation_store: OperationStore = field(default_factory=NullOperationStore)
    task_client: TaskClient = field(default_factory=NullTaskClient)
    # Shared limits for admission, async ceilings, and serving. Resolvers read them here.
    settings: DatasetsBuildSettings = field(default_factory=DatasetsBuildSettings.from_env)
    # The currency clock, and the surface's one rebuild per subject at a time, shared with the
    # definition and refresh doors.
    now: Clock = utc_now
    rebuilds: RebuildFlights = field(default_factory=RebuildFlights)
    # Bound around each materialisation, so a mint binding one place breaks a facet tie on each
    # facet's places across the whole variable. None leaves the tie to the unit's name.
    variable_breadth: VariableBreadthReader | None = None
    # Lists a subject's versions and the renderings analysis roots read, so a rebuild queues
    # the render ahead of the version it stored (`operations.render_ahead_queue`). `None`
    # queues none.
    version_lister: VersionLister | None = None

    def to_definition_deps(self) -> DefinitionDeps:
        """The `current.serve_current` view of this bundle. The head recheck interval and
        maximum age come from `settings`."""
        return DefinitionDeps(
            registry=self.registry,
            spec_reader=self.spec_reader,
            graph=self.graph,
            sdmx=self.sdmx,
            artifact_store=self.artifact_store,
            materialiser_build=self.materialiser_build,
            capability_version=self.capability_version,
            ceiling=self.ceiling,
            member_concurrency=self.member_concurrency,
            enumerator=self.enumerator,
            enrichment=self.enrichment,
            code_index=self.code_index,
            rate_cache=self.rate_cache,
            coverage=self.coverage,
            version_writer=self.version_writer,
            head_store=self.head_store,
            snapshot_reader=cast(SnapshotReader, self.snapshot_reader),
            materialise_ledger=self.materialise_ledger,
            head_recheck_interval=timedelta(seconds=self.settings.head_recheck_seconds),
            head_max_age=timedelta(seconds=self.settings.head_max_age_seconds),
            now=self.now,
            deadline=self.deadline,
            operation_store=self.operation_store,
            task_client=self.task_client,
            settings=self.settings,
            rebuilds=self.rebuilds,
            variable_breadth=self.variable_breadth,
            version_lister=self.version_lister,
        )
