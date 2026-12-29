from __future__ import annotations

from dataclasses import dataclass, field
from typing import cast

from dfo_apis.datasets.admission.ledger import ByteLedger
from dfo_apis.datasets.frames.move_facts import coverage_key, facts_stamp
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.serving.reads.persisted_responses import ServeDeps
from dfo_apis.datasets.wire.records.versions import (
    NullVersionRecordWriter,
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
    """What resolving, estimating and building a definition reads and writes.

    `registry` registers a served identity `served_definition.resolve_served_definition` finds
    unregistered. `execution.definition.definition_deps` builds one per request from the
    surface's `Deps`, and the worker builds a separate one.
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
    # Reads stored versions and the artefacts linked to them.
    snapshot_reader: SnapshotReader = field(default_factory=lambda: cast(SnapshotReader, None))
    # Bounds re-materialisations across doors sharing this ledger. `None` means unbounded.
    materialise_ledger: ByteLedger | None = None
    # Injectable clock.
    now: Clock = utc_now
    # Per-request monotonic deadline forwarded to SDMX. The earlier of it and the transport
    # timeout applies.
    deadline: float | None = None
    # Supplies sync/async budgets, ledger wait time, and pivot cell cap. Door construction
    # injects it. The default serves direct `DefinitionDeps` callers.
    settings: DatasetsBuildSettings = field(default_factory=DatasetsBuildSettings.from_env)
    # Lists a subject's stored versions. `None` lists nothing.
    version_lister: VersionLister | None = None
    # Bound around each materialisation, so a request binding one place breaks a facet tie on
    # each facet's places across the whole variable (`dfo_apis.datasets.runtime.profile_breadth`). None
    # leaves the tie to the unit's name.
    variable_breadth: VariableBreadthReader | None = None
    # The key of the coverage of the release this request or run serves
    # (`move_facts.coverage_key`), read from the release bound where the deps are built, so
    # work this request hands to a separate context reads the stamp the request serves
    # (`facts_stamp`).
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


def serve_deps(deps: DefinitionDeps) -> ServeDeps:
    """The `serve.materialise_definition` view of `deps`."""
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
        materialise_ledger=deps.materialise_ledger,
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
