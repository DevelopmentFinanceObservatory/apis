"""The Datasets surface: the lifespan that opens the shared `Deps`. It serves no route, and the
prefix stays reserved, so a request under it answers the platform's 404.
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import asynccontextmanager, contextmanager

from fastapi import APIRouter, FastAPI

from dfo_apis.datasets.admission.allowance import SharedAllowanceLedger
from dfo_apis.datasets.analysis.recipes.store import RecipeReader
from dfo_apis.datasets.execution.deps import DepsCell, DepsOverrides, open_deps
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.serving.operations.task_client import TaskClient
from dfo_apis.datasets.store_errors import DatasetsStoreUnavailable, classify_store_exception
from dfo_apis.datasets.wire.codes.catalogue import DATASETS_CODE_CATALOGUE
from dfo_apis.datasets.wire.records.versions import VersionLister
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
    version_lister: VersionLister | None = None,
    recipe_store: RecipeReader | None = None,
    reference_writer: ArtifactReferenceWriter | None = None,
    allowances: SharedAllowanceLedger | None = None,
    graph: GraphReader | None = None,
    sdmx: SdmxClient | None = None,
    artifact_store: ArtifactStore | None = None,
    task_client: TaskClient | None = None,
    code_index: CodeIndex | None = None,
    rate_cache: RateTableCache | None = None,
    coverage: ServedCoverage | None = None,
    now: Clock = utc_now,
    catalogue: CatalogueService | None = None,
    release: ReleaseService | None = None,
    deps_cell: DepsCell | None = None,
) -> Surface:
    """Build the Datasets `Surface`.

    A dependency left out is built live by the lifespan, and the caller owns what it passes. A
    missing or unloadable `ORIGIN_CATALOGUE_URI` or `GRAPH_RELEASE_URI` fails startup. Share
    Search's `rate_cache` when composing both. `deps_cell` is given when another surface reads the
    `Deps` too.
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
        version_lister=version_lister,
        recipe_store=recipe_store,
        reference_writer=reference_writer,
        allowances=allowances,
        graph=graph,
        sdmx=sdmx,
        artifact_store=artifact_store,
        task_client=task_client,
        now=now,
    )

    @contextmanager
    def request_scope() -> Generator[None]:
        with bound_catalogue(_catalogue.snapshot()), bound_served_release(_release):
            yield

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        async with open_deps(settings=_settings, overrides=overrides, catalogue=_catalogue) as deps:
            # The bundle stays in the cell after shutdown, so a late request meets the shut-down
            # executors and refuses with backpressure.
            cell.set(deps)
            yield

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
