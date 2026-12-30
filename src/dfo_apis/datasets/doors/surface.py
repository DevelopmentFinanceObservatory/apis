"""The Datasets surface: the lifespan that opens the shared `Deps` (`dfo_apis.datasets.execution.deps`)
`/v2` and Presentation's live share slots read, as one `dfo_data_tools.platform.web.app.Surface`.

It serves no route. The prefix stays reserved, so a request under it answers the platform's 404.
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import asynccontextmanager, contextmanager
from typing import TYPE_CHECKING

from fastapi import APIRouter, FastAPI

from dfo_apis.datasets.admission.allowance import SharedAllowanceLedger
from dfo_apis.datasets.analysis.recipes.store import RecipeStore

if TYPE_CHECKING:
    from dfo_apis.datasets.analysis.runner.runtime import RunningAnalyses

from dfo_apis.datasets.execution.deps import DepsCell, DepsOverrides, open_deps
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.serving.operations.move_facts_sweep import follow_stamp_moves
from dfo_apis.datasets.serving.operations.store import (
    OperationStore,
)
from dfo_apis.datasets.serving.operations.task_client import TaskClient
from dfo_apis.datasets.serving.operations.task_create_pool import TaskCreates
from dfo_apis.datasets.serving.reads.move_facts_refill import ServedRefillQueue
from dfo_apis.datasets.store_errors import DatasetsStoreUnavailable, classify_store_exception
from dfo_apis.datasets.versions.storage.description_store import LiveDescriptionStore
from dfo_apis.datasets.versions.storage.export_store import ExportStore
from dfo_apis.datasets.wire.codes.catalogue import DATASETS_CODE_CATALOGUE
from dfo_apis.datasets.wire.records.versions import HeadStore, VersionLister, VersionRecordWriter
from dfo_apis.datasets.wire.version import DATASETS_CAPABILITY_VERSION
from dfo_apis.stores.artifacts.store import ArtifactStore
from dfo_apis.stores.database.clock import Clock, utc_now
from dfo_apis.stores.dataset_records.snapshot import ArtifactReferenceWriter, SnapshotReader
from dfo_apis.stores.specs.errors import SpecRegistryStoreError
from dfo_apis.stores.specs.reader import SpecReader
from dfo_apis.stores.specs.registry import SpecRegistry
from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from dfo_data_tools.indexes.binding.catalogue import bound_catalogue
from dfo_data_tools.indexes.binding.release import bound_served_release
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.origin_catalogue.serving.service import (
    CatalogueService,
    get_catalogue_service,
)
from dfo_data_tools.indexes.series_coverage.shared import ServedCoverage, get_coverage_service
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.platform.web.app import Surface
from dfo_data_tools.release.serving.service import ReleaseService, get_release_service


def datasets_surface(
    *,
    settings: DatasetsBuildSettings | None = None,
    registry: SpecRegistry | None = None,
    spec_reader: SpecReader | None = None,
    snapshot_reader: SnapshotReader | None = None,
    version_writer: VersionRecordWriter | None = None,
    head_writer: HeadStore | None = None,
    version_lister: VersionLister | None = None,
    operation_store: OperationStore | None = None,
    recipe_store: RecipeStore | None = None,
    export_store: ExportStore | None = None,
    description_store: LiveDescriptionStore | None = None,
    reference_writer: ArtifactReferenceWriter | None = None,
    allowances: SharedAllowanceLedger | None = None,
    graph: GraphReader | None = None,
    sdmx: SdmxClient | None = None,
    artifact_store: ArtifactStore | None = None,
    task_client: TaskClient | None = None,
    task_creates: TaskCreates | None = None,
    code_index: CodeIndex | None = None,
    rate_cache: RateTableCache | None = None,
    coverage: ServedCoverage | None = None,
    now: Clock = utc_now,
    catalogue: CatalogueService | None = None,
    release: ReleaseService | None = None,
    deps_cell: DepsCell | None = None,
    running_analyses: RunningAnalyses | None = None,
) -> Surface:
    """Build the Datasets `Surface`.

    `settings` defaults to `DatasetsBuildSettings.from_env()` and sizes the read and work
    executors and the byte ledger. Each dependency keyword replaces the live one the
    lifespan would build (`dfo_apis.datasets.execution.deps.open_deps`). The caller owns what it passes. A
    store left out is built over one `dataset_store` pool borrow shared by every omitted store.
    `head_writer` is the head store. `task_creates` defaults to a `TaskCreatePool` the lifespan
    builds and drains. `now` is the clock every reader of the `Deps` shares.

    A given `dfo_data_tools.indexes.code_index` serves every request. Left out, each request reads
    `get_index()`, which can change between requests.
    `coverage` defaults to the
    bound release's coverage (`dfo_data_tools.indexes.series_coverage.shared.ReleaseCoverage`).
    `rate_cache` defaults to a separate cache. Pass Search's when composing both.

    Each request binds `catalogue`'s loaded snapshot. It defaults to the process-wide service,
    so a missing or unloadable `ORIGIN_CATALOGUE_URI` fails startup. Without an injected `graph`,
    the lifespan acquires the process-wide graph generation the live graph client keys its
    caches on, and registers the default-scope memo on it.

    Each request also binds `release`'s served release, and a swap has the whole
    ledger. `release` defaults to the process-wide service, so an unset `GRAPH_RELEASE_URI` or
    an unreadable release fails startup. With neither `operation_store` nor `task_client`
    given, the lifespan ensures the move facts sweep of the stamp the served release serves,
    at startup and after each swap (`operations.move_facts_sweep.follow_stamp_moves`).

    `deps_cell` is the cell the lifespan sets the surface's `Deps` in, given when another
    surface reads them too (`dfo_apis.app` gives Presentation's live share slots the same cell).
    `running_analyses` is the analysis keys the process is computing, given with `deps_cell` so
    the live share slots and `POST /api/datasets/analysis` compute one key once. Left out, the
    analysis door has a separate set.
    """
    _settings = settings if settings is not None else DatasetsBuildSettings.from_env()
    _catalogue = catalogue if catalogue is not None else get_catalogue_service()
    _release = release if release is not None else get_release_service()
    cell = deps_cell if deps_cell is not None else DepsCell()
    overrides = DepsOverrides(
        coverage=coverage if coverage is not None else get_coverage_service(),
        rate_cache=rate_cache if rate_cache is not None else RateTableCache(),
        code_index=code_index,
        release=_release,
        registry=registry,
        spec_reader=spec_reader,
        snapshot_reader=snapshot_reader,
        version_writer=version_writer,
        head_store=head_writer,
        version_lister=version_lister,
        operation_store=operation_store,
        recipe_store=recipe_store,
        export_store=export_store,
        description_store=description_store,
        reference_writer=reference_writer,
        allowances=allowances,
        graph=graph,
        sdmx=sdmx,
        artifact_store=artifact_store,
        task_client=task_client,
        task_creates=task_creates,
        now=now,
    )

    @contextmanager
    def request_scope() -> Generator[None]:
        with bound_catalogue(_catalogue.snapshot()), bound_served_release(_release):
            yield

    # A surface whose lifespan builds the live operation store and task client sweeps the
    # move facts of the stamp each release it opens serves. One given either reads no sweep.
    follows_stamp = operation_store is None and task_client is None

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        async with open_deps(settings=_settings, overrides=overrides, catalogue=_catalogue) as deps:
            # The bundle stays in the cell after shutdown, so a late request meets the shut-down
            # executors and refuses with its route's backpressure refusal.
            cell.set(deps)
            if not follows_stamp:
                yield
                return
            # The first ensure runs on a daemon thread, so startup waits for no store.
            stop_following = follow_stamp_moves(_release, lambda: ServedRefillQueue.of(deps))
            try:
                yield
            finally:
                stop_following()

    return Surface(
        name="datasets",
        description="Register and mint datasets, poll their operations, and read versions, observations and files.",
        prefix="/api/datasets",
        router=APIRouter(),
        capability_version=DATASETS_CAPABILITY_VERSION,
        codes=DATASETS_CODE_CATALOGUE,
        classify=classify_store_exception,
        exception_types=(DatasetsStoreUnavailable, SpecRegistryStoreError),
        exception_exemplars=(
            DatasetsStoreUnavailable("exemplar"),
            SpecRegistryStoreError("exemplar"),
        ),
        lifespan=lifespan,
        request_scope=request_scope,
    )
