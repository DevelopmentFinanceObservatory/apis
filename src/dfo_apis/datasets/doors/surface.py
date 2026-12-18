"""Compose the Datasets API doors into one `dfo_data_tools.platform.web.app.Surface`.

`datasets_surface()` combines each door's router, classifier, exception types, and admission
checks, and owns the one lifespan that builds the doors' shared `Deps` (`dfo_apis.datasets.doors.deps`). The
meta door mounts first. Static paths are disjoint from subject-id routes. Those routes accept only
`spec_` ids, but for the description routes and the derived door's, which take an `ops_` id.

Routes include `GET /api/datasets/healthz`, `/api/datasets/json-schema`,
`/api/datasets/capabilities`, `/api/datasets/operations/{operation_id}`,
`GET /api/datasets/{spec_id}/{content_version}/definition`,
`GET /api/datasets/{spec_id}/{content_version}/observations`,
`GET /api/datasets/{spec_id}/{content_version}/files/{digest}`,
`GET /api/datasets/{spec_id}/{content_version}/file`,
`GET /api/datasets/{id}/{content_version}/description` and its `/values` page for a `spec_` or
`ops_` id, `POST /api/datasets/register`,
`POST /api/datasets`, `POST /api/datasets/frames/publish`, `POST /api/datasets/frames/refresh`,
the recipe door's
`PUT` and `GET /api/datasets/frames/{spec_id}/{content_version}/recipe` and
`GET /api/datasets/recipes/replays/{replay_key}`, `POST /api/datasets/analysis` and its
`/anchor` route, the derived door's `GET /api/datasets/derived/{ops_id}/{content_version}` and its
`/file`, `GET /api/datasets/{spec_id}/versions` and the versions door's
`GET /api/datasets/{spec_id}/renderings/{content_version}`, the stored-head check
`GET /api/datasets/heads`, and the exports door's `POST /api/datasets/exports` and
`GET /api/datasets/exports/{export_id}`.
Registration stores definitions for later materialisation. The mint route handles four input
kinds. Publish records derived `ops_`/`ocv_` frames, and the recipe door keeps their recipes.
The versions door mounts before the snapshot door, whose
`GET /api/datasets/{spec_id}/{content_version}` would otherwise read `versions` as a content
version. The heads door mounts before the definition door, and the grammar refusal of a
malformed id reserves `heads`, so `GET /api/datasets/heads` never reads `heads` as an id. Unknown operation ids return `operation_not_found`. Other errors use RFC 9457
problem details.

Callers reach the API through the website's proxy, which answers `429` once an IP passes its
limit, 120 calls a minute on `/api/*` by default, counted in a fixed window that every proxy
instance shares in Postgres. A call whose count fails goes through. The proxy passes
`Authorization` upstream unread. The deployment bounds request bodies. Publish checks
its `Content-Length` ceiling at admission, before reading the body.
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import asynccontextmanager, contextmanager

from fastapi import FastAPI

from dfo_apis.datasets.admission.allowance import SharedAllowanceLedger
from dfo_apis.datasets.analysis.recipes.store import RecipeStore
from dfo_apis.datasets.doors.computed.analysis import (
    RunningAnalyses,
    classify_analysis_exception,
)
from dfo_apis.datasets.doors.computed.analysis_routes import (
    build_analysis_door,
)
from dfo_apis.datasets.doors.computed.derived import build_derived_door, build_derived_files_door
from dfo_apis.datasets.doors.computed.exports import build_export_link_door, build_exports_door
from dfo_apis.datasets.doors.computed.publish import build_publish_door, classify_publish_exception
from dfo_apis.datasets.doors.computed.recipe import build_recipe_door, classify_recipe_exception
from dfo_apis.datasets.doors.deps import DepsCell, DepsOverrides, open_deps
from dfo_apis.datasets.doors.meta import build_meta_door, classify_meta_exception
from dfo_apis.datasets.doors.minting.definition import (
    build_definition_door,
    classify_definition_exception,
)
from dfo_apis.datasets.doors.minting.heads import build_heads_door
from dfo_apis.datasets.doors.minting.mint import build_mint_door
from dfo_apis.datasets.doors.minting.refresh import build_refresh_door, classify_refresh_exception
from dfo_apis.datasets.doors.minting.register import (
    RegistryBackpressure as RegistryBackpressure,  # Tests import this exception from this module.
)
from dfo_apis.datasets.doors.minting.register import (
    build_register_door,
    classify_register_exception,
)
from dfo_apis.datasets.doors.routing import build_id_grammar_refusal_router
from dfo_apis.datasets.doors.stored.description import build_description_door
from dfo_apis.datasets.doors.stored.files import build_files_door, classify_files_exception
from dfo_apis.datasets.doors.stored.observations import (
    build_observations_door,
    classify_observations_exception,
)
from dfo_apis.datasets.doors.stored.pin import build_pin_door, classify_pin_exception
from dfo_apis.datasets.doors.stored.snapshot import build_snapshot_door
from dfo_apis.datasets.doors.stored.versions import build_versions_door
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.serving.operations.move_facts_sweep import follow_stamp_moves
from dfo_apis.datasets.serving.operations.store import (
    OperationStore,
    classify_operation_store_exception,
)
from dfo_apis.datasets.serving.operations.task_client import TaskClient
from dfo_apis.datasets.serving.operations.task_create_pool import TaskCreates
from dfo_apis.datasets.serving.reads.move_facts_refill import ServedRefillQueue
from dfo_apis.datasets.versions.storage.description_store import LiveDescriptionStore
from dfo_apis.datasets.versions.storage.export_store import ExportStore
from dfo_apis.datasets.wire.codes.catalogue import DATASETS_CODE_CATALOGUE
from dfo_apis.datasets.wire.records.versions import HeadStore, VersionLister, VersionRecordWriter
from dfo_apis.datasets.wire.refusals.mint import classify_mint_exception
from dfo_apis.datasets.wire.refusals.store_errors import classify_store_exception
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
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.origin_catalogue.serving.service import (
    CatalogueService,
    get_catalogue_service,
)
from dfo_data_tools.indexes.series_coverage.shared import ServedCoverage, get_coverage_service
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.platform.web.app import Surface
from dfo_data_tools.platform.web.doors import (
    DoorContribution,
    check_endpoint_exemplars,
    combine_classifiers,
    endpoint_exemplars,
    flatten,
)
from dfo_data_tools.release.serving.service import ReleaseService, get_release_service

# Classifiers depend only on exception types, so the module-level combination does not need any Surface.
# Store and operation-store exceptions span multiple doors and join the door classifiers here.
classify_datasets_exception = combine_classifiers(
    classify_meta_exception,
    classify_register_exception,
    classify_mint_exception,
    classify_definition_exception,
    classify_files_exception,
    classify_observations_exception,
    classify_pin_exception,
    classify_publish_exception,
    classify_recipe_exception,
    classify_refresh_exception,
    classify_analysis_exception,
    classify_store_exception,
    classify_operation_store_exception,
)


def datasets_doors(
    *,
    deps: DepsCell,
    settings: DatasetsBuildSettings,
    code_index: CodeIndex | None = None,
    running_analyses: RunningAnalyses | None = None,
    pin_allowed_principals: frozenset[str] | None = None,
    publish_allowed_principals: frozenset[str] | None = None,
) -> tuple[DoorContribution, ...]:
    """Every Datasets door over `deps`, in route order, as `datasets_surface` composes them.
    `dfo_data_tools.indexes.code_index` is the index every request reads, `None` for `get_index()` per request. The
    doors read the code index as they are built, so call this under a bound release."""
    return (
        build_meta_door(deps=deps, settings=settings, code_index=code_index),
        build_register_door(deps=deps),
        build_mint_door(deps=deps),
        build_heads_door(deps=deps),
        build_definition_door(deps=deps),
        build_refresh_door(deps=deps, settings=settings),
        build_analysis_door(
            deps=deps,
            running=running_analyses if running_analyses is not None else RunningAnalyses(),
        ),
        build_derived_door(deps=deps),
        build_derived_files_door(deps=deps),
        build_recipe_door(
            deps=deps, settings=settings, allowed_principals=publish_allowed_principals
        ),
        build_versions_door(deps=deps),
        build_snapshot_door(deps=deps),
        build_description_door(deps=deps),
        build_files_door(deps=deps),
        build_observations_door(deps=deps),
        build_pin_door(deps=deps, settings=settings, allowed_principals=pin_allowed_principals),
        build_publish_door(
            deps=deps, settings=settings, allowed_principals=publish_allowed_principals
        ),
        build_exports_door(deps=deps, settings=settings, allowed_principals=pin_allowed_principals),
        build_export_link_door(deps=deps),
    )


def datasets_surface(
    *,
    with_doors: bool = True,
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
    pin_allowed_principals: frozenset[str] | None = None,
    publish_allowed_principals: frozenset[str] | None = None,
    catalogue: CatalogueService | None = None,
    release: ReleaseService | None = None,
    deps_cell: DepsCell | None = None,
    running_analyses: RunningAnalyses | None = None,
) -> Surface:
    """Build the Datasets `Surface` from its doors.

    `settings` defaults to `DatasetsBuildSettings.from_env()` and sizes the read and work
    executors and the byte ledger. Each dependency keyword replaces the live one the
    lifespan would build (`dfo_apis.datasets.doors.deps.open_deps`). The caller owns what it passes. A
    store left out is built over one `dataset_store` pool borrow shared by every omitted store.
    `head_writer` is the head store. `task_creates` defaults to a `TaskCreatePool` the lifespan
    builds and drains. `now` is the clock every door reads.

    A given `dfo_data_tools.indexes.code_index` serves every request. Left out, each request reads
    `get_index()`, which can change between requests. When `with_doors` is enabled, construction
    reads the index under the served release and fails if that release lacks one. With
    `with_doors=False`, the Datasets lifespan still publishes the dependencies for v2 callers.
    `coverage` defaults to the
    bound release's coverage (`dfo_data_tools.indexes.series_coverage.shared.ReleaseCoverage`).
    `rate_cache` defaults to a separate cache. Pass Search's when composing both.

    `pin_allowed_principals` and `publish_allowed_principals` set separate allowlists,
    defaulting to `DATASETS_PIN_FIRST_PARTY_PRINCIPAL` and `DATASETS_FIRST_PARTY_PRINCIPAL`.
    Pinning has no delete route, so publish permission grants no pin permission. The exports
    door reads the pin allowlist as the pin door does: its holders spend the daily pin budget
    alone. The recipe door admits the publish allowlist. The frame refresh door admits
    `settings.live_refresh_principal` alone.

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

    Raises:
        LookupError: A door's exemplars do not cover the endpoints it binds and the types it
            declares, or the code registry maps no one status for a code on the endpoint whose
            routes raise it (`dfo_data_tools.platform.web.doors.check_endpoint_exemplars`).
    """
    _settings = settings if settings is not None else DatasetsBuildSettings.from_env()
    _catalogue = catalogue if catalogue is not None else get_catalogue_service()
    _release = release if release is not None else get_release_service()
    cell = deps_cell if deps_cell is not None else DepsCell()
    doors: tuple[DoorContribution, ...] = ()
    if with_doors:
        # The doors read the code index as they are built, so they are built under the release a
        # request would bind, and keep none of what they read.
        with bound_served_release(_release):
            if code_index is None:
                get_index()
            doors = datasets_doors(
                deps=cell,
                settings=_settings,
                code_index=code_index,
                running_analyses=running_analyses,
                pin_allowed_principals=pin_allowed_principals,
                publish_allowed_principals=publish_allowed_principals,
            )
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

    # Store classifiers cover errors shared across doors. Grammar refusals fall through to the
    # platform's `StarletteHTTPException` handling.
    classify = combine_classifiers(
        *(door.classify for door in doors),
        classify_store_exception,
        classify_operation_store_exception,
    )
    check_endpoint_exemplars(doors, classify)

    router = flatten(doors)

    # Append grammar refusals after real routes. The converter excludes valid ids.
    if with_doors:
        router.routes.extend(build_id_grammar_refusal_router().routes)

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
            # executors and refuses with its door's backpressure refusal.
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
        router=router,
        capability_version=DATASETS_CAPABILITY_VERSION,
        codes=DATASETS_CODE_CATALOGUE,
        classify=classify,
        # A spec registry store fault can reach any door that reads or writes the registry, so
        # the surface declares it once.
        exception_types=(
            *(exc_type for door in doors for exc_type in door.exception_types),
            SpecRegistryStoreError,
        ),
        exception_exemplars=(*endpoint_exemplars(doors), SpecRegistryStoreError("exemplar")),
        lifespan=lifespan,
        middleware=tuple(check for door in doors for check in door.middleware),
        registry_endpoints={
            key: endpoint for door in doors for key, endpoint in door.registry_endpoints.items()
        },
        request_scope=request_scope,
    )
