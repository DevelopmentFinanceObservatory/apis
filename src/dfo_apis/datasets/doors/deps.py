"""The Datasets surface's process-level dependencies.

`open_deps` builds one `Deps` for the surface's lifespan, and every door reads it through the
surface's `DepsCell`. Doors build no client and no store. The bundle has one graph client, one
SDMX client, one artefact store, the stores over one `dataset_store` pool borrow, the task client,
the limit ledger, the pool that creates head checks' tasks off the request path, the coverage service and rate cache, the source of the code index each request reads, the
whole-variable breadth reader, one byte ledger, and four executors.

The analysis executor runs analysis trees (`dfo_apis.datasets.doors.computed.analysis`), so a long
computation queues behind no mint and delays no read. The analysis key executor keys each run
and reads its stored answer before the run takes an analysis thread, so a stored answer waits
behind no computation. The read executor runs snapshot, description, observations, operations polls, members, pin, register,
recipe, and head-hit reads. The work executor runs mints, definition rebuilds, frame refreshes,
and publishes, which parse and write frames of up to 250,000 rows, so a queue of builds cannot
delay a poll or a download. A
`GET /api/datasets/{id}` or `/options` call starts on the read executor and hands the call to
the work executor only when the head cannot answer it (`dfo_apis.datasets.doors.minting.definition`).

A dependency the caller supplies in `DepsOverrides` is used as given and never closed here.
Every other one is built live from `DatasetsSettings` and closed when the lifespan ends, after
the four executors and then the task create pool drain within one `ShutdownBudget`. The pool
waits at least `TASK_CREATE_DRAIN_RESERVE_SECONDS` for its running creates, even when the
executors spent the budget, so the task client and the store close under no create.
"""

from __future__ import annotations

import asyncio
import functools
from collections.abc import AsyncGenerator, Callable
from contextlib import AsyncExitStack, asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace

from dfo_apis.datasets.admission.admission import RebuildFlights
from dfo_apis.datasets.admission.allowance import (
    LiveAllowanceLedger,
    SharedAllowanceLedger,
    allowance_limits,
)
from dfo_apis.datasets.admission.door_executor import ClassSeats, DoorExecutor, build_door_executor
from dfo_apis.datasets.admission.ledger import ByteLedger
from dfo_apis.datasets.analysis.recipes.store import LiveRecipeStore, RecipeStore
from dfo_apis.datasets.frames.move_facts import coverage_key, facts_stamp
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
from dfo_apis.datasets.runtime.shutdown import ShutdownBudget
from dfo_apis.datasets.serving.builds.keeping import KeepingDeps, keeping_enabled
from dfo_apis.datasets.serving.builds.stored_v2 import V2Files
from dfo_apis.datasets.serving.operations.store import LiveOperationStore, OperationStore
from dfo_apis.datasets.serving.operations.task_client import (
    TaskClient,
    TaskClientSettings,
    build_live_task_client,
)
from dfo_apis.datasets.serving.operations.task_create_pool import TaskCreatePool, TaskCreates
from dfo_apis.datasets.versions.storage.description_store import LiveDescriptionStore
from dfo_apis.datasets.versions.storage.export_store import ExportStore, LiveExportStore
from dfo_apis.datasets.versions.storage.head_store import (
    LiveHeadStore,
)
from dfo_apis.datasets.versions.storage.reference_store import LiveArtifactReferenceWriter
from dfo_apis.datasets.versions.storage.version_lister import (
    LiveVersionLister,
)
from dfo_apis.datasets.versions.storage.version_store import (
    LiveVersionRecordWriter,
)
from dfo_apis.datasets.wire.models.publish import MAX_ROWS
from dfo_apis.datasets.wire.records.versions import HeadStore, VersionLister, VersionRecordWriter
from dfo_apis.stores.artifacts.inventory import LiveArtifactInventory
from dfo_apis.stores.artifacts.store import ArtifactStore, LiveArtifactStore, Tier
from dfo_apis.stores.database import v2_state
from dfo_apis.stores.database.clock import Clock, utc_now
from dfo_apis.stores.database.errors import PoolTimeoutError
from dfo_apis.stores.database.provider import close_shared_pool, shared_pool
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_apis.stores.dataset_records.snapshot import (
    EVERY_FACTS_ROW,
    ArtifactReferenceWriter,
    LiveSnapshotReader,
    SnapshotReader,
    stamped_reader,
)
from dfo_apis.stores.specs.errors import SpecRegistryStoreError, SpecRegistryUnavailable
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
from dfo_data_tools.platform.wire.store_errors import safe_diagnostics
from dfo_data_tools.release.serving.service import Release, ReleaseService

# Raw-fetch floor for mint and definition materialisation. `raw_fetch_guard` scales it to each
# request's coverage estimate. Requests lacking a coverage row still need a bound. The floor
# reuses the `publish_models.MAX_ROWS` backstop.
MATERIALISE_RAW_FETCH_GUARD_ROWS = MAX_ROWS


@dataclass(frozen=True, kw_only=True)
class Deps:
    """Everything a Datasets door calls, built once per surface lifespan."""

    settings: DatasetsBuildSettings
    registry: SpecRegistry
    spec_reader: SpecReader
    snapshot_reader: SnapshotReader
    version_writer: VersionRecordWriter
    head_store: HeadStore
    version_lister: VersionLister
    operation_store: OperationStore
    recipe_store: RecipeStore
    # Prepared exports (`dfo_apis.datasets.doors.computed.export_files`), read by the export link.
    export_store: ExportStore
    description_store: LiveDescriptionStore
    reference_writer: ArtifactReferenceWriter
    # The daily limits of callers without a grant (`dfo_apis.datasets.admission.allowance`).
    allowances: SharedAllowanceLedger
    graph: GraphReader
    sdmx: SdmxClient
    artifact_store: ArtifactStore
    task_client: TaskClient
    # Creates the tasks of head checks stored reads recorded, off the request path
    # (`operations.task_create_pool`).
    task_creates: TaskCreates
    coverage: ServedCoverage
    rate_cache: RateTableCache
    # The code index a request reads (`dfo_data_tools.indexes.code_index`): the caller's when it supplied one, else
    # `get_index()`, which can change between requests.
    code_index_source: Callable[[], CodeIndex]
    # Wraps `graph` and caches country-code and label lookups for the lifespan.
    enrichment: EnrichmentLookup
    materialiser_build: str
    now: Clock
    # Read by every serve that elects a facet, so a request binding one place breaks a facet tie
    # on each facet's places across the whole variable (`dfo_apis.datasets.runtime.profile_breadth`). None
    # with an injected graph, which leaves the tie to the unit's name.
    variable_breadth: VariableBreadthReader | None
    # Bounds the bytes of the frames alive at once across mints, rebuilds, head renders,
    # observation reads, analysis runs and publishes. Each reserves its charge for as
    # long as its frame's work runs (`admission.bounded_materialise_slot`), and a release swap
    # has the whole ledger. An error's traceback can keep a frame until the door has answered
    # the error.
    materialise_ledger: ByteLedger
    # One head-advancing rebuild per subject at a time, shared by definition and refresh.
    rebuilds: RebuildFlights
    read_executor: DoorExecutor
    work_executor: DoorExecutor
    # Runs analysis trees (`dfo_apis.datasets.doors.computed.analysis`), apart from mints and reads.
    analysis_executor: DoorExecutor
    # Keys analysis runs and reads their stored answers (`dfo_apis.datasets.doors.computed.analysis`), apart
    # from the analysis executor, so a stored answer does not take any analysis thread.
    analysis_key_executor: DoorExecutor
    # What the pin door keeps a v2 version with while `DFO_V2_KEEPING` is on
    # (`dfo_apis.datasets.doors.stored.pin`). None when the setting was off at start-up, or the
    # store or artefact store is not live.
    keeping: KeepingDeps | None = None
    # What the version, observations and download doors read a v2 version through when the v1
    # records have no such version (`dfo_apis.datasets.serving.builds.stored_v2`), which they
    # take through `stored_v2_files`. None when the store or artefact store is not live.
    v2_files: V2Files | None = None

    def stored_v2_files(self) -> V2Files | None:
        """`v2_files` once any v2 version exists (`v2_state.v2_state_exists`), else `None`, so a
        v1 miss does not make a v2 query, and answers its v1 refusal, before any v2 version exists.

        Raises:
            SpecRegistryUnavailable: The store had no connection free in time (retryable 503).
            SpecRegistryStoreError: The store failed (503), as a failed v2 version read does.
        """
        files = self.v2_files
        if files is None:
            return None
        try:
            exists = v2_state.v2_state_exists(files.store)
        except PoolTimeoutError as exc:
            raise SpecRegistryUnavailable(
                f"reading whether v2 state exists failed: {safe_diagnostics(exc)}"
            ) from None
        except Exception as exc:
            raise SpecRegistryStoreError(
                f"reading whether v2 state exists failed: {safe_diagnostics(exc)}"
            ) from None
        return files if exists else None

    @property
    def code_index(self) -> CodeIndex:
        """The code index this request reads. A request's dependency views take it once."""
        return self.code_index_source()

    def serving(self) -> Deps:
        """This bundle as the request it is read in serves it: its `snapshot_reader` reads the
        move facts rows of the request's facts stamp alone (`move_facts.serving_facts_stamp`,
        `dfo_apis.stores.dataset_records.snapshot.stamped_reader`), the stamp of the request's code index and
        bound release. The view is built once per request context and release.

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
"""The `Deps.serving` view the running request built, with what it was built of."""


class DepsNotStarted(Exception):
    """The Datasets surface's `Deps` are read before its lifespan has set them."""


class DepsCell:
    """The surface's `Deps`, set when its lifespan starts.

    Doors are built before the lifespan opens their dependencies, so each route reads the bundle
    from the cell when it serves a request, as that request serves it (`get`, `Deps.serving`):
    no route reaches a snapshot reader that reads every move facts row. Surface middleware runs
    before the request scope binds a release and reads the bundle as it stands (`bundle`).
    """

    def __init__(self, deps: Deps | None = None) -> None:
        self._deps = deps

    def bundle(self) -> Deps:
        """The bundle as the lifespan built it, unserved, for surface middleware, which runs
        before the request scope binds a release. Its `snapshot_reader` reads every move facts
        row, so read through `get` where a release is bound.

        Raises:
            DepsNotStarted: The surface's lifespan has not started.
        """
        if self._deps is None:
            raise DepsNotStarted("the Datasets surface's dependencies are read before its lifespan")
        return self._deps

    def get(self) -> Deps:
        """The bundle as the request serves it (`Deps.serving`).

        Raises:
            DepsNotStarted: The surface's lifespan has not started.
            dfo_data_tools.indexes.binding.release.ReleaseNotBound: No release is bound.
        """
        return self.bundle().serving()

    def set(self, deps: Deps) -> None:
        self._deps = deps


@dataclass(frozen=True, kw_only=True)
class DepsOverrides:
    """Dependencies the caller supplies in place of live ones. `None` builds the live one.

    `coverage` and `rate_cache` are process-wide services the surface resolves when it is
    built. A given `dfo_data_tools.indexes.code_index` serves every request, and `None` reads `get_index()` per
    request. `release` is the process's graph release service.
    """

    coverage: ServedCoverage
    rate_cache: RateTableCache
    release: ReleaseService
    code_index: CodeIndex | None = None
    registry: SpecRegistry | None = None
    spec_reader: SpecReader | None = None
    snapshot_reader: SnapshotReader | None = None
    version_writer: VersionRecordWriter | None = None
    head_store: HeadStore | None = None
    version_lister: VersionLister | None = None
    operation_store: OperationStore | None = None
    recipe_store: RecipeStore | None = None
    export_store: ExportStore | None = None
    description_store: LiveDescriptionStore | None = None
    reference_writer: ArtifactReferenceWriter | None = None
    allowances: SharedAllowanceLedger | None = None
    graph: GraphReader | None = None
    sdmx: SdmxClient | None = None
    artifact_store: ArtifactStore | None = None
    task_client: TaskClient | None = None
    task_creates: TaskCreates | None = None
    keeping: KeepingDeps | None = None
    v2_files: V2Files | None = None
    now: Clock = utc_now

    def needs_store(self) -> bool:
        """Whether any omitted dependency reads or writes the dataset store."""
        return any(
            value is None
            for value in (
                self.registry,
                self.spec_reader,
                self.snapshot_reader,
                self.version_writer,
                self.head_store,
                self.version_lister,
                self.operation_store,
                self.recipe_store,
                self.export_store,
                self.description_store,
                self.reference_writer,
                self.allowances,
                self.artifact_store,
            )
        )


def _given_or[T](given: T | None, build: Callable[[], T]) -> T:
    return given if given is not None else build()


def index_source(given: CodeIndex | None) -> Callable[[], CodeIndex]:
    """The code index a request reads: `given` for every request, else `get_index()` per
    request."""
    return get_index if given is None else lambda: given


def build_executors(settings: DatasetsBuildSettings) -> tuple[DoorExecutor, DoorExecutor]:
    """The read and work executors, sized by `read_max_concurrency` and
    `work_max_concurrency`, the work executor seated by caller class
    (`DatasetsBuildSettings.work_outside_seats`, `work_background_seats`)."""
    return (
        build_door_executor(settings.read_max_concurrency, "read"),
        build_door_executor(
            settings.work_max_concurrency,
            "work",
            seats=ClassSeats(
                outside=settings.work_outside_seats, background=settings.work_background_seats
            ),
        ),
    )


def build_ledger(settings: DatasetsBuildSettings) -> ByteLedger:
    """The process's byte ledger, sized by the `materialise_*_bytes` settings.

    Raises:
        DatasetsConfigError: The dataset store pool cannot serve every holder the ledger
            admits (`config.check_pool_covers_holders`).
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


def build_analysis_executor(settings: DatasetsBuildSettings) -> DoorExecutor:
    """The analysis executor, sized by `analysis_max_concurrency`."""
    return build_door_executor(settings.analysis_max_concurrency, "analysis")


def build_analysis_key_executor(settings: DatasetsBuildSettings) -> DoorExecutor:
    """The analysis key executor, sized by `analysis_key_max_concurrency`."""
    return build_door_executor(settings.analysis_key_max_concurrency, "analysis-key")


@asynccontextmanager
async def open_deps(
    *,
    settings: DatasetsBuildSettings,
    overrides: DepsOverrides,
    catalogue: CatalogueService | None,
) -> AsyncGenerator[Deps]:
    """Build the surface's `Deps` and close what was built here when the context exits.

    `DatasetsSettings` is validated once a live graph, SDMX client, or artefact store is built.
    An omitted graph is a live origin client keyed on the process-wide graph generation,
    acquired against `catalogue`, with the default-scope memo registered on it, and with it the
    process's shared facet profile cache, whose reader is `variable_breadth`. Shutdown
    cancels queued calls on both executors, waits for running ones within one budget, then
    closes the clients and the pool borrow. A failure while building closes whatever was
    already built.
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
            # Registered before the drain, so the profiles are released after it.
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
        # A release swap has the whole ledger, so it loads the new release's views beside no
        # frame a reservation covers. A request that has a reservation confirmed at admission
        # that the service still serves its bound release (`admission.bounded_materialise_slot`),
        # so it builds its frame beside the one release the service serves. A request waiting
        # for bytes or a rebuild turn refuses within one wait slice of the swap
        # (`admission.STALE_CHECK_SECONDS`). Before it waits, a request can have a replaced
        # release for as long as its head checks, its graph reads, member resolution, the
        # estimate and the budget decision take, beside the frames other requests build.
        stack.callback(overrides.release.register_swap_guard(materialise_ledger.exclusive))

        read_executor, work_executor = build_executors(settings)
        analysis_executor = build_analysis_executor(settings)
        analysis_key_executor = build_analysis_key_executor(settings)
        executors = (analysis_key_executor, analysis_executor, work_executor, read_executor)
        budget = ShutdownBudget()
        code_index_source = index_source(overrides.code_index)

        task_creates = overrides.task_creates
        task_create_pool: TaskCreatePool | None = None
        if task_creates is None:
            task_create_pool = TaskCreatePool()
            task_creates = task_create_pool

        async def _drain() -> None:
            for executor in executors:
                executor.executor.shutdown(wait=False, cancel_futures=True)
            for executor in executors:
                await asyncio.to_thread(executor.drain, budget)
            # After the doors, which offer it creates, and before the task client closes, with
            # its reserved slice when the executors spent the budget.
            if task_create_pool is not None:
                await asyncio.to_thread(task_create_pool.shutdown, budget)

        # Registered last, so the drain runs before any client or the pool closes.
        stack.push_async_callback(_drain)

        keeping = overrides.keeping
        if (
            keeping is None
            and keeping_enabled()
            and store is not None
            and isinstance(artifact_store, LiveArtifactStore)
        ):
            keeping = KeepingDeps(
                store=store,
                copies=artifact_store.named_copies(source=Tier.working, target=Tier.pinned),
                objects={tier: artifact_store.named_objects(tier) for tier in Tier},
            )

        v2_files = overrides.v2_files
        if v2_files is None and store is not None and isinstance(artifact_store, LiveArtifactStore):
            v2_files = V2Files(
                store=store, objects={tier: artifact_store.named_objects(tier) for tier in Tier}
            )

        yield Deps(
            settings=settings,
            registry=_given_or(overrides.registry, lambda: LiveSpecRegistry(store=_store())),
            spec_reader=_given_or(overrides.spec_reader, lambda: LiveSpecReader(store=_store())),
            snapshot_reader=_given_or(
                overrides.snapshot_reader,
                lambda: LiveSnapshotReader(store=_store(), facts_stamp=EVERY_FACTS_ROW),
            ),
            version_writer=_given_or(
                overrides.version_writer, lambda: LiveVersionRecordWriter(store=_store())
            ),
            head_store=_given_or(overrides.head_store, lambda: LiveHeadStore(store=_store())),
            version_lister=_given_or(
                overrides.version_lister, lambda: LiveVersionLister(store=_store())
            ),
            operation_store=_given_or(
                overrides.operation_store,
                lambda: LiveOperationStore(store=_store(), settings=settings),
            ),
            recipe_store=_given_or(
                overrides.recipe_store,
                lambda: LiveRecipeStore(store=_store(), write_fence=settings.recipe_write_fence),
            ),
            export_store=_given_or(overrides.export_store, lambda: LiveExportStore(store=_store())),
            description_store=_given_or(
                overrides.description_store,
                lambda: LiveDescriptionStore(store=_store(), now=overrides.now),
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
            task_creates=task_creates,
            coverage=overrides.coverage,
            rate_cache=overrides.rate_cache,
            code_index_source=code_index_source,
            enrichment=EnrichmentLookup(graph),
            materialiser_build=build_commit(),
            now=overrides.now,
            variable_breadth=variable_breadth,
            materialise_ledger=materialise_ledger,
            rebuilds=RebuildFlights(),
            read_executor=read_executor,
            work_executor=work_executor,
            analysis_executor=analysis_executor,
            analysis_key_executor=analysis_key_executor,
            keeping=keeping,
            v2_files=v2_files,
        )


__all__ = [
    "MATERIALISE_RAW_FETCH_GUARD_ROWS",
    "Deps",
    "DepsCell",
    "DepsOverrides",
    "build_analysis_executor",
    "build_analysis_key_executor",
    "build_executors",
    "build_ledger",
    "open_deps",
]
