"""The Datasets surface's process-level dependencies. Doors build no client and no store.

A dependency the caller supplies is used as given and never closed here. The class executors drain
before anything is closed, so no client or store closes under a running call.
"""

from __future__ import annotations

import functools
from collections.abc import AsyncGenerator, Callable
from contextlib import AsyncExitStack, asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace

from dfo_apis.datasets.admission.allowance import (
    LiveAllowanceLedger,
    SharedAllowanceLedger,
    allowance_limits,
)
from dfo_apis.datasets.admission.ledger import ByteLedger
from dfo_apis.datasets.analysis.recipes.store import LiveRecipeStore, RecipeReader
from dfo_apis.datasets.frames.move_facts import coverage_key, facts_stamp
from dfo_apis.datasets.models.recipe import MAX_ROWS
from dfo_apis.datasets.runtime.config import (
    DatasetsBuildSettings,
    DatasetsSettings,
    check_pool_covers_holders,
)
from dfo_apis.datasets.runtime.generation import (
    PLACE_SCOPE_MEMO_NAME,
    enter_shared_generation,
    register_place_scope_memo,
)
from dfo_apis.datasets.runtime.profile_breadth import open_profile_breadth
from dfo_apis.datasets.serving.builds.keeping import KeepingDeps
from dfo_apis.datasets.serving.operations.task_client import (
    TaskClient,
    TaskClientSettings,
    build_live_task_client,
)
from dfo_apis.datasets.versions.storage.reference_store import LiveArtifactReferenceWriter
from dfo_apis.datasets.versions.storage.version_lister import (
    LiveVersionLister,
)
from dfo_apis.datasets.wire.records.versions import VersionLister
from dfo_apis.stores.artifacts.inventory import LiveArtifactInventory
from dfo_apis.stores.artifacts.store import ArtifactStore, LiveArtifactStore, Tier
from dfo_apis.stores.database.capped_place_lists import open_capped_place_lists
from dfo_apis.stores.database.clock import Clock, utc_now
from dfo_apis.stores.database.provider import close_shared_pool, shared_pool
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_apis.stores.dataset_records.snapshot import (
    EVERY_FACTS_ROW,
    ArtifactReferenceWriter,
    LiveSnapshotReader,
    SnapshotReader,
    stamped_reader,
)
from dfo_apis.stores.specs.reader import LiveSpecReader, SpecReader
from dfo_apis.stores.specs.registry import LiveSpecRegistry, SpecRegistry
from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from dfo_data_tools.datacommons.sdmx.hedge import DATA_HEDGE_AFTER_SECONDS
from dfo_data_tools.indexes.binding.release import current_release
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.origin_catalogue.serving.graph_options import build_graph_client
from dfo_data_tools.indexes.origin_catalogue.serving.service import CatalogueService
from dfo_data_tools.indexes.series_coverage.shared import ServedCoverage
from dfo_data_tools.materialise.facets.candidates import VariableBreadthReader
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from dfo_data_tools.materialise.reads.enrichment import EnrichmentLookup
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.platform.runtime.build import build_commit
from dfo_data_tools.release.serving.service import Release, ReleaseService

# Bounds raw fetches for requests that lack a coverage estimate.
MATERIALISE_RAW_FETCH_GUARD_ROWS = MAX_ROWS


@dataclass(frozen=True, kw_only=True)
class Deps:
    settings: DatasetsBuildSettings
    registry: SpecRegistry
    spec_reader: SpecReader
    snapshot_reader: SnapshotReader
    version_lister: VersionLister
    recipe_store: RecipeReader
    reference_writer: ArtifactReferenceWriter
    allowances: SharedAllowanceLedger
    graph: GraphReader
    sdmx: SdmxClient
    artifact_store: ArtifactStore
    task_client: TaskClient
    coverage: ServedCoverage
    rate_cache: RateTableCache
    code_index_source: Callable[[], CodeIndex]
    enrichment: EnrichmentLookup
    materialiser_build: str
    now: Clock
    # Breaks a facet tie for a single place on coverage across the whole variable. `None` with an
    # injected graph, which leaves the tie to the unit's name.
    variable_breadth: VariableBreadthReader | None
    # Bounds the bytes of frames alive at once. A release swap takes the whole ledger. An error's
    # traceback can keep a frame alive until the error is answered.
    materialise_ledger: ByteLedger
    keeping: KeepingDeps | None = None

    @property
    def code_index(self) -> CodeIndex:
        """A request's dependency views take it once, since it can change between requests."""
        return self.code_index_source()

    def serving(self) -> Deps:
        """This bundle with its `snapshot_reader` limited to the move facts of the request's facts
        stamp.

        Raises:
            dfo_data_tools.indexes.binding.release.ReleaseNotBound: No release is bound.
        """
        release = current_release()
        code_index = self.code_index
        held = _SERVING.get()
        if held is not None and held[0] is self and held[1] is release and held[2] is code_index:
            return held[3]
        view = replace(
            self,
            snapshot_reader=stamped_reader(
                self.snapshot_reader, facts_stamp(code_index, coverage_key(release))
            ),
        )
        _SERVING.set((self, release, code_index, view))
        return view


_SERVING: ContextVar[tuple[Deps, Release, CodeIndex, Deps] | None] = ContextVar(
    "datasets_serving_deps", default=None
)


class DepsNotStarted(Exception):
    """The `Deps` are read before the lifespan has set them."""


class DepsCell:
    """Routes read the bundle per request through `get`, so none reaches a snapshot reader that
    reads every move facts row.
    """

    def __init__(self, deps: Deps | None = None) -> None:
        self._deps = deps

    def bundle(self) -> Deps:
        """The unserved bundle, for surface middleware, which runs before a release is bound. Its
        `snapshot_reader` reads every move facts row, so use `get` where a release is bound.

        Raises:
            DepsNotStarted: The lifespan has not started.
        """
        if self._deps is None:
            raise DepsNotStarted("the Datasets surface's dependencies are read before its lifespan")
        return self._deps

    def get(self) -> Deps:
        """Raises:
        DepsNotStarted: The lifespan has not started.
        dfo_data_tools.indexes.binding.release.ReleaseNotBound: No release is bound.
        """
        return self.bundle().serving()

    def set(self, deps: Deps) -> None:
        self._deps = deps


@dataclass(frozen=True, kw_only=True)
class DepsOverrides:
    """Dependencies the caller supplies in place of live ones. `None` builds the live one."""

    coverage: ServedCoverage
    rate_cache: RateTableCache
    release: ReleaseService
    code_index: CodeIndex | None = None
    registry: SpecRegistry | None = None
    spec_reader: SpecReader | None = None
    snapshot_reader: SnapshotReader | None = None
    version_lister: VersionLister | None = None
    recipe_store: RecipeReader | None = None
    reference_writer: ArtifactReferenceWriter | None = None
    allowances: SharedAllowanceLedger | None = None
    graph: GraphReader | None = None
    sdmx: SdmxClient | None = None
    artifact_store: ArtifactStore | None = None
    task_client: TaskClient | None = None
    keeping: KeepingDeps | None = None
    now: Clock = utc_now

    def needs_store(self) -> bool:
        return any(
            value is None
            for value in (
                self.registry,
                self.spec_reader,
                self.snapshot_reader,
                self.version_lister,
                self.recipe_store,
                self.reference_writer,
                self.allowances,
                self.artifact_store,
            )
        )


def _given_or[T](given: T | None, build: Callable[[], T]) -> T:
    return given if given is not None else build()


def index_source(given: CodeIndex | None) -> Callable[[], CodeIndex]:
    return get_index if given is None else lambda: given


def build_ledger(settings: DatasetsBuildSettings) -> ByteLedger:
    """Raises:
    DatasetsConfigError: The dataset store pool cannot serve every holder the ledger admits.
    """
    ledger = ByteLedger(
        budget_bytes=settings.materialise_budget_bytes,
        studio_reserve_bytes=settings.materialise_studio_reserve_bytes,
        background_cap_bytes=settings.materialise_background_cap_bytes,
        build_charge=settings.materialise_build_charge_bytes,
        flat_charge=settings.materialise_flat_charge_bytes,
    )
    check_pool_covers_holders(holders=ledger.most_holders, pool_size=settings.store_pool_size)
    return ledger


@asynccontextmanager
async def open_deps(
    *,
    settings: DatasetsBuildSettings,
    overrides: DepsOverrides,
    catalogue: CatalogueService | None,
) -> AsyncGenerator[Deps]:
    """Build the surface's `Deps` and close what was built here on exit, also when building fails
    part way.
    """
    live = functools.cache(DatasetsSettings.from_env)
    async with AsyncExitStack() as stack:
        store: LiveDatasetStore | None = None
        if overrides.needs_store():
            connections = shared_pool()
            stack.callback(close_shared_pool)
            store = LiveDatasetStore(connections=connections)

        graph = overrides.graph
        variable_breadth: VariableBreadthReader | None = None
        if graph is None:
            generation = await enter_shared_generation(
                stack,
                catalogue=catalogue,
                release=overrides.release,
                graph_base_url=live().graph_base_url,
            )
            register_place_scope_memo(stack, generation, name=PLACE_SCOPE_MEMO_NAME)
            if store is not None:
                stack.enter_context(open_capped_place_lists())
            live_graph = build_graph_client(
                base_url=live().graph_base_url,
                token=settings.graph_token,
                generation=generation,
                un_base_url=live().un_graph_base_url,
                un_availability=SdmxClient(
                    base_url=live().un_graph_base_url, timeout=settings.sdmx_timeout_seconds
                ),
                **live().graph_cache_options(),
            )
            stack.callback(live_graph.close)
            graph = live_graph
            variable_breadth = open_profile_breadth(
                stack,
                settings=settings,
                live_settings=live(),
                generation=generation,
                coverage=overrides.coverage,
            )

        sdmx = overrides.sdmx
        if sdmx is None:
            sdmx = SdmxClient(
                base_url=live().sdmx_base_url,
                token=settings.graph_token,
                timeout=settings.sdmx_timeout_seconds,
                hedge_after=DATA_HEDGE_AFTER_SECONDS,
                total_concurrency=settings.mint_member_max_concurrency,
            )
            stack.callback(sdmx.close)

        task_client = overrides.task_client
        if task_client is None:
            task_settings = TaskClientSettings.from_env()
            live_task_client = build_live_task_client(
                queue=task_settings.tasks_queue,
                background_queue=task_settings.tasks_background_queue,
                worker_url=task_settings.worker_url,
                worker_invoker_service_account=task_settings.worker_invoker_service_account,
            )
            stack.callback(live_task_client.close)
            task_client = live_task_client

        def _store() -> LiveDatasetStore:
            assert store is not None  # `needs_store` opened it for every omitted store
            return store

        artifact_store = overrides.artifact_store
        if artifact_store is None:
            artifact_store = LiveArtifactStore(
                buckets={
                    Tier.working: live().artifact_bucket_working,
                    Tier.pinned: live().artifact_bucket_pinned,
                },
                inventory=LiveArtifactInventory(store=_store()),
            )

        materialise_ledger = build_ledger(settings)
        # A release swap takes the whole ledger, so new views never load beside a reserved frame. A
        # request confirms its bound release once it has its bytes.
        stack.callback(overrides.release.register_swap_guard(materialise_ledger.exclusive))

        code_index_source = index_source(overrides.code_index)

        keeping = overrides.keeping
        if keeping is None and store is not None and isinstance(artifact_store, LiveArtifactStore):
            keeping = KeepingDeps(
                store=store,
                copies=artifact_store.named_copies(source=Tier.working, target=Tier.pinned),
                objects={tier: artifact_store.named_objects(tier) for tier in Tier},
            )

        yield Deps(
            settings=settings,
            registry=_given_or(overrides.registry, lambda: LiveSpecRegistry(store=_store())),
            spec_reader=_given_or(overrides.spec_reader, lambda: LiveSpecReader(store=_store())),
            snapshot_reader=_given_or(
                overrides.snapshot_reader,
                lambda: LiveSnapshotReader(store=_store(), facts_stamp=EVERY_FACTS_ROW),
            ),
            version_lister=_given_or(
                overrides.version_lister, lambda: LiveVersionLister(store=_store())
            ),
            recipe_store=_given_or(
                overrides.recipe_store,
                lambda: LiveRecipeStore(store=_store()),
            ),
            reference_writer=_given_or(
                overrides.reference_writer, lambda: LiveArtifactReferenceWriter(store=_store())
            ),
            allowances=_given_or(
                overrides.allowances,
                lambda: LiveAllowanceLedger(store=_store(), limits=allowance_limits(settings)),
            ),
            graph=graph,
            sdmx=sdmx,
            artifact_store=artifact_store,
            task_client=task_client,
            coverage=overrides.coverage,
            rate_cache=overrides.rate_cache,
            code_index_source=code_index_source,
            enrichment=EnrichmentLookup(graph),
            materialiser_build=build_commit(),
            now=overrides.now,
            variable_breadth=variable_breadth,
            materialise_ledger=materialise_ledger,
            keeping=keeping,
        )


__all__ = [
    "MATERIALISE_RAW_FETCH_GUARD_ROWS",
    "Deps",
    "DepsCell",
    "DepsOverrides",
    "build_ledger",
    "open_deps",
]
