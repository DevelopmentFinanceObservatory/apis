from __future__ import annotations

from dataclasses import dataclass, field
from typing import cast

from dfo_apis.datasets.admission.ledger import ByteLedger
from dfo_apis.datasets.frames.move_facts import coverage_key, facts_stamp
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.serving.reads.persisted_responses import ServeDeps
from dfo_apis.datasets.wire.records.versions import (
    VersionLister,
)
from dfo_apis.stores.artifacts.store import ArtifactStore
from dfo_apis.stores.database.clock import Clock, utc_now
from dfo_apis.stores.dataset_records.snapshot import SnapshotReader, stamped_reader
from dfo_apis.stores.specs.reader import SpecReader
from dfo_apis.stores.specs.registry import SpecRegistry
from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from dfo_data_tools.indexes.binding.release import current_release
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.series_coverage.shared import ServedCoverage
from dfo_data_tools.indexes.statvar_members.cache import MemberEnumerator
from dfo_data_tools.materialise.facets.candidates import VariableBreadthReader
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from dfo_data_tools.materialise.reads.enrichment import EnrichmentLookup
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.platform.wire.problem import Refusal

__all__ = [
    "DefinitionDeps",
    "StoredTraceMissingResolvedStatVars",
    "serve_deps",
]


@dataclass(kw_only=True)
class DefinitionDeps:
    """What resolving, estimating and building a definition reads and writes."""

    registry: SpecRegistry
    spec_reader: SpecReader
    graph: GraphReader
    sdmx: SdmxClient
    artifact_store: ArtifactStore
    materialiser_build: str
    capability_version: str
    ceiling: int
    member_concurrency: int
    enumerator: MemberEnumerator
    enrichment: EnrichmentLookup
    code_index: CodeIndex
    rate_cache: RateTableCache
    coverage: ServedCoverage
    snapshot_reader: SnapshotReader = field(default_factory=lambda: cast(SnapshotReader, None))
    # `None` means unbounded.
    materialise_ledger: ByteLedger | None = None
    now: Clock = utc_now
    # The earlier of this and the transport timeout applies.
    deadline: float | None = None
    # The default serves direct `DefinitionDeps` callers.
    settings: DatasetsBuildSettings = field(default_factory=DatasetsBuildSettings.from_env)
    # `None` lists nothing.
    version_lister: VersionLister | None = None
    # Breaks a facet tie for one place on coverage across the whole `StatVar`; `None` leaves it to
    # the unit's name.
    variable_breadth: VariableBreadthReader | None = None
    # Read where the deps are built, so that work handed to another context reads the release this
    # request serves.
    facts_coverage: str | None = None

    def __post_init__(self) -> None:
        """Raises:
        ReleaseNotBound: no `facts_coverage` is given and no release is bound.
        """
        if self.facts_coverage is None:
            self.facts_coverage = coverage_key(current_release())
        if self.snapshot_reader is not None:
            self.snapshot_reader = stamped_reader(self.snapshot_reader, self.facts_stamp)

    @property
    def facts_stamp(self) -> str:
        return facts_stamp(self.code_index, cast(str, self.facts_coverage))


def serve_deps(deps: DefinitionDeps) -> ServeDeps:
    return ServeDeps(
        sdmx=deps.sdmx,
        graph=deps.graph,
        materialiser_build=deps.materialiser_build,
        capability_version=deps.capability_version,
        ceiling=deps.ceiling,
        member_concurrency=deps.member_concurrency,
        enrichment=deps.enrichment,
        code_index=deps.code_index,
        rate_cache=deps.rate_cache,
        deadline=deps.deadline,
        settings=deps.settings,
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
