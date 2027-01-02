"""Standalone ASGI app that runs queued jobs, at `POST /internal/datasets/operations/{id}/run`.

It is a separate Cloud Run deployment with concurrency 1, selected by `DFO_WORKER_SURFACE`. Cloud
Tasks reads only the status: 2xx ends a delivery and anything else retries.

Release and catalogue are rechecked only before a job is claimed, since a swap started during a run
could still be running after the response, when the instance has no CPU. A task whose id lacks
`JOB_ID_PREFIX` names a v1 operation, which nothing runs, and answers 200 so the queue drops it.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections.abc import Callable, Mapping
from contextlib import AsyncExitStack, asynccontextmanager
from functools import partial

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import Field, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

from dfo_apis.datasets.admission.ledger import ByteLedger
from dfo_apis.datasets.admission.oidc import (
    LiveOidcVerifier,
    OidcRejected,
    OidcUnavailable,
    OidcVerifier,
)
from dfo_apis.datasets.execution.v2_jobs import JOB_RUNNERS, JobRunner
from dfo_apis.datasets.models.recipe import MAX_ROWS as _MATERIALISE_RAW_FETCH_GUARD_ROWS
from dfo_apis.datasets.runtime.config import (
    DatasetsBuildSettings,
    DatasetsConfigError,
    DatasetsSettings,
    check_pool_covers_holders,
    refuse_ledger_past_memory,
)
from dfo_apis.datasets.runtime.generation import enter_shared_generation, register_place_scope_memo
from dfo_apis.datasets.runtime.profile_breadth import open_profile_breadth
from dfo_apis.datasets.serving.builds.build import BuildServices, JobDispatch
from dfo_apis.datasets.serving.operations.dispatch import dispatch_job_if_due, dispatch_waiters
from dfo_apis.datasets.serving.operations.jobs import (
    JOB_ID_PREFIX,
    JobKind,
    JobStore,
    LiveJobStore,
)
from dfo_apis.datasets.serving.operations.task_client import (
    LiveTaskClient,
    TaskClient,
    build_live_task_client,
)
from dfo_apis.datasets.serving.reads.definition_deps import DefinitionDeps
from dfo_apis.datasets.versions.storage.version_lister import (
    LiveVersionLister,
)
from dfo_apis.datasets.wire.version import DATASETS_CAPABILITY_VERSION
from dfo_apis.stores.artifacts.inventory import LiveArtifactInventory
from dfo_apis.stores.artifacts.store import (
    ArtifactStore,
    LiveArtifactStore,
    Tier,
)
from dfo_apis.stores.database.capped_place_lists import open_capped_place_lists
from dfo_apis.stores.database.provider import close_shared_pool, shared_pool
from dfo_apis.stores.database.store import DatasetStore, LiveDatasetStore
from dfo_apis.stores.dataset_records.snapshot import EVERY_FACTS_ROW, LiveSnapshotReader
from dfo_apis.stores.specs.reader import LiveSpecReader
from dfo_apis.stores.specs.registry import LiveSpecRegistry
from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from dfo_data_tools.datacommons.sdmx.hedge import DATA_HEDGE_AFTER_SECONDS
from dfo_data_tools.indexes.binding.catalogue import bound_catalogue
from dfo_data_tools.indexes.binding.release import bound_served_release
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.origin_catalogue.serving.graph import (
    OriginGraphClient,
)
from dfo_data_tools.indexes.origin_catalogue.serving.graph_options import (
    build_graph_client,
)
from dfo_data_tools.indexes.origin_catalogue.serving.service import (
    CatalogueService,
    get_catalogue_service,
)
from dfo_data_tools.indexes.series_coverage.shared import ServedCoverage, get_coverage_service
from dfo_data_tools.indexes.statvar_members.cache import shared_enumerator
from dfo_data_tools.materialise.facets.candidates import VariableBreadthReader
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from dfo_data_tools.materialise.reads.enrichment import EnrichmentLookup
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.platform.runtime.build import build_commit
from dfo_data_tools.platform.runtime.config import (
    env_validation_error_message,
    request_metrics_enabled,
)
from dfo_data_tools.platform.telemetry.cloud_logging import JSON_FIELDS_ATTR
from dfo_data_tools.platform.telemetry.trace import continuing_cloud_trace
from dfo_data_tools.platform.web.request_metrics import RequestMetricsMiddleware
from dfo_data_tools.release.serving.service import ReleaseService, get_release_service

logger = logging.getLogger(__name__)

monotonic = time.monotonic

WORKER_PLACE_SCOPE_MEMO_NAME = "datasets_worker.default_place_scope"
REFRESH_TIMEOUT_SECONDS = 120.0
"""With `lease.RUN_DEADLINE_SECONDS` this stays under Cloud Tasks' 1,800-second dispatch deadline.
"""

RUN_ROUTE_PATH = "/internal/datasets/operations/{operation_id}/run"


def _file_job_dispatch(
    job_store: LiveJobStore, task_client: TaskClient | None
) -> JobDispatch | None:
    """`None` without a task client, which leaves the file jobs to the `recover` task."""
    if task_client is None:
        return None
    return partial(dispatch_job_if_due, job_store=job_store, task_client=task_client)


def live_deps_factory(
    *,
    store: DatasetStore,
    graph: GraphReader,
    sdmx: SdmxClient,
    artifact_store: ArtifactStore,
    coverage: ServedCoverage,
    materialise_ledger: ByteLedger,
    variable_breadth: VariableBreadthReader | None = None,
    settings: DatasetsBuildSettings | None = None,
) -> partial[DefinitionDeps]:
    """Assemble a run's dependencies without I/O, as a partial that a run completes with
    `code_index=`.

    The settings must match the mint and definition doors, so admission estimates and execution
    limits agree. The fold ceiling is the larger worker one, safe only with one frame at a time
    (`ByteLedger.single`).

    Raises:
        DatasetsConfigError: `worker_groupby_fold_max_rows` is below `async_max_rows`.
    """
    _settings = settings if settings is not None else DatasetsBuildSettings.from_env()
    _settings = _settings.model_copy(
        update={"groupby_fold_max_rows": _settings.one_holder_fold_max_rows()}
    )
    return partial(
        DefinitionDeps,
        registry=LiveSpecRegistry(store=store),
        spec_reader=LiveSpecReader(store=store),
        graph=graph,
        sdmx=sdmx,
        artifact_store=artifact_store,
        materialiser_build=build_commit(),
        capability_version=DATASETS_CAPABILITY_VERSION,
        ceiling=_MATERIALISE_RAW_FETCH_GUARD_ROWS,
        member_concurrency=_settings.mint_member_max_concurrency,
        enumerator=shared_enumerator(),
        enrichment=EnrichmentLookup(graph),
        rate_cache=RateTableCache(),
        coverage=coverage,
        snapshot_reader=LiveSnapshotReader(store=store, facts_stamp=EVERY_FACTS_ROW),
        version_lister=LiveVersionLister(store=store),
        materialise_ledger=materialise_ledger,
        variable_breadth=variable_breadth,
        settings=_settings,
    )


class WorkerSettings(BaseSettings):
    """No-safe-default env this module reads on its own, independent of
    `DatasetsSettings.from_env()`. `DFO_TASKS_QUEUE` is optional: with it the worker creates
    the tasks of the jobs a run leaves on that queue, and without it the `recover` task creates
    them. `DFO_TASKS_BACKGROUND_QUEUE`, also optional, is the queue the worker's dispatch of a
    background build goes to (`dispatch.job_queue`).
    """

    model_config = SettingsConfigDict()

    worker_url: str = Field(min_length=1, validation_alias="DFO_WORKER_URL")
    worker_invoker_service_account: str = Field(
        min_length=1, validation_alias="DFO_WORKER_INVOKER_SERVICE_ACCOUNT"
    )
    tasks_queue: str | None = Field(default=None, min_length=1, validation_alias="DFO_TASKS_QUEUE")
    tasks_background_queue: str | None = Field(
        default=None, min_length=1, validation_alias="DFO_TASKS_BACKGROUND_QUEUE"
    )

    @classmethod
    def from_env(cls) -> WorkerSettings:
        try:
            return cls()
        except ValidationError as exc:
            raise DatasetsConfigError(
                env_validation_error_message(exc, env_prefix="", settings=cls)
            ) from None


class TaskQueueSettings(BaseSettings):
    """`DFO_TASKS_QUEUE` and `DFO_TASKS_BACKGROUND_QUEUE` alone, for a worker whose URL and
    invoker account were injected."""

    model_config = SettingsConfigDict()

    tasks_queue: str | None = Field(default=None, min_length=1, validation_alias="DFO_TASKS_QUEUE")
    tasks_background_queue: str | None = Field(
        default=None, min_length=1, validation_alias="DFO_TASKS_BACKGROUND_QUEUE"
    )

    @classmethod
    def from_env(cls) -> TaskQueueSettings:
        try:
            return cls()
        except ValidationError as exc:
            raise DatasetsConfigError(
                env_validation_error_message(exc, env_prefix="", settings=cls)
            ) from None


def _live_build_services(
    *,
    store: DatasetStore,
    artifact_store: LiveArtifactStore,
    settings: DatasetsBuildSettings,
    task_client: LiveTaskClient | None,
) -> BuildServices:
    return BuildServices(
        store=store,
        objects=artifact_store.named_objects(Tier.working),
        reads={
            Tier.working: artifact_store.named_objects(Tier.working),
            Tier.pinned: artifact_store.named_objects(Tier.pinned),
        },
        copies=artifact_store.named_copies(source=Tier.working, target=Tier.pinned),
        dispatch=_file_job_dispatch(LiveJobStore(store=store, settings=settings), task_client),
    )


def _bearer_token(request: Request) -> str | None:
    header = request.headers.get("authorization", "")
    if not header.startswith("Bearer "):
        return None
    return header.removeprefix("Bearer ").strip()


async def _task_submission_count(request: Request) -> int | None:
    """The `submission_count`, or `None` if missing or malformed."""
    try:
        body = await request.json()
    except ValueError:
        return None
    value = body.get("submission_count") if isinstance(body, dict) else None
    # `bool` is a subclass of `int`.
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def build_worker_app(
    *,
    settings: DatasetsBuildSettings | None = None,
    deps: DefinitionDeps | None = None,
    oidc_verifier: OidcVerifier | None = None,
    worker_url: str | None = None,
    worker_invoker_service_account: str | None = None,
    catalogue: CatalogueService | None = None,
    release: ReleaseService | None = None,
    job_store: JobStore | None = None,
    job_runners: Mapping[JobKind, JobRunner] = JOB_RUNNERS,
    build_services: BuildServices | None = None,
    on_close: Callable[[], None] | None = None,
) -> FastAPI:
    """Build the worker app, resolving omitted dependencies in its lifespan.

    A missing or unloadable `ORIGIN_CATALOGUE_URI` or `GRAPH_RELEASE_URI`, or a
    `worker_groupby_fold_max_rows` below `async_max_rows`, fails construction. Startup also fails on
    a missing or malformed code index, or a ledger past the container's memory limit. Injected
    `deps` serve every run as given.
    """
    _settings = settings if settings is not None else DatasetsBuildSettings.from_env()
    _settings.one_holder_fold_max_rows()
    _job_store: JobStore | None = job_store
    _build_services: BuildServices | None = build_services
    _make_build_services: Callable[[], BuildServices] | None = None
    _deps: DefinitionDeps | None = deps
    _deps_for_index: partial[DefinitionDeps] | None = None
    _oidc_verifier: OidcVerifier = (
        oidc_verifier if oidc_verifier is not None else LiveOidcVerifier()
    )
    _worker_url = worker_url
    _worker_invoker_service_account = worker_invoker_service_account
    _catalogue = catalogue if catalogue is not None else get_catalogue_service()
    _release = release if release is not None else get_release_service()
    _release.recheck_only_on_refresh()
    _catalogue.recheck_only_on_refresh()
    _lock = threading.Lock()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        nonlocal _job_store, _deps, _deps_for_index, _worker_url, _build_services
        nonlocal _make_build_services
        nonlocal _worker_invoker_service_account
        async with AsyncExitStack() as stack:
            pool_opened_here = False
            store: LiveDatasetStore | None = None
            graph: OriginGraphClient | None = None
            sdmx: SdmxClient | None = None
            live_task_client: LiveTaskClient | None = None

            def _close_live() -> None:
                if on_close is not None:
                    on_close()
                if graph is not None:
                    graph.close()
                if sdmx is not None:
                    sdmx.close()
                if live_task_client is not None:
                    live_task_client.close()
                if pool_opened_here:
                    close_shared_pool()

            try:
                worker_settings: WorkerSettings | None = None
                if _worker_url is None or _worker_invoker_service_account is None:
                    worker_settings = WorkerSettings.from_env()
                    if _worker_url is None:
                        _worker_url = worker_settings.worker_url
                    if _worker_invoker_service_account is None:
                        _worker_invoker_service_account = (
                            worker_settings.worker_invoker_service_account
                        )

                if _deps is None and _deps_for_index is None:
                    # Refuse a ledger the container cannot hold before any pool or client opens.
                    if refuse_ledger_past_memory(_settings) is None:
                        logger.warning(
                            "Datasets worker: the container memory limit is unknown, so the "
                            "one-holder ledger is not checked against it",
                            extra={
                                JSON_FIELDS_ATTR: {
                                    "event": "datasets_memory_limit_unknown",
                                    "ledger_bytes": _settings.single_holder_bytes,
                                    "idle_bytes": _settings.process_idle_bytes,
                                }
                            },
                        )
                    # With the URL and invoker injected, the required pair is not demanded from the
                    # environment.
                    queues = (
                        worker_settings
                        if worker_settings is not None
                        else TaskQueueSettings.from_env()
                    )
                    if queues.tasks_queue is None:
                        logger.warning(
                            "Datasets worker: DFO_TASKS_QUEUE is unset, so the jobs a run "
                            "leaves wait for the recover task"
                        )
                    else:
                        live_task_client = build_live_task_client(
                            queue=queues.tasks_queue,
                            background_queue=queues.tasks_background_queue,
                            worker_url=_worker_url,
                            worker_invoker_service_account=_worker_invoker_service_account,
                        )
                    live_settings = DatasetsSettings.from_env()
                    connections = shared_pool()
                    pool_opened_here = True
                    store = LiveDatasetStore(connections=connections)
                    generation = await enter_shared_generation(
                        stack,
                        catalogue=_catalogue,
                        release=_release,
                        graph_base_url=live_settings.graph_base_url,
                    )
                    register_place_scope_memo(stack, generation, name=WORKER_PLACE_SCOPE_MEMO_NAME)
                    stack.enter_context(open_capped_place_lists())
                    graph = build_graph_client(
                        base_url=live_settings.graph_base_url,
                        token=_settings.graph_token,
                        generation=generation,
                        un_base_url=live_settings.un_graph_base_url,
                        un_availability=SdmxClient(
                            base_url=live_settings.un_graph_base_url,
                            timeout=_settings.sdmx_timeout_seconds,
                        ),
                        **live_settings.graph_cache_options(),
                    )
                    sdmx = SdmxClient(
                        base_url=live_settings.sdmx_base_url,
                        token=_settings.graph_token,
                        timeout=_settings.sdmx_timeout_seconds,
                        hedge_after=DATA_HEDGE_AFTER_SECONDS,
                        total_concurrency=_settings.mint_member_max_concurrency,
                    )
                    artifact_store = LiveArtifactStore(
                        buckets={
                            Tier.working: live_settings.artifact_bucket_working,
                            Tier.pinned: live_settings.artifact_bucket_pinned,
                        },
                        inventory=LiveArtifactInventory(store=store),
                    )
                    coverage = get_coverage_service()
                    # One run has a frame at a time, sized to the largest charge a run prices.
                    materialise_ledger = ByteLedger.single(_settings.single_holder_bytes)
                    check_pool_covers_holders(
                        holders=materialise_ledger.most_holders,
                        pool_size=_settings.store_pool_size,
                    )
                    # A release swap takes the whole ledger, so a run builds its frame beside one
                    # release only. A run confirms its bound release before and after it waits for
                    # bytes.
                    stack.callback(_release.register_swap_guard(materialise_ledger.exclusive))
                    # Parsed now, so a missing or malformed index fails startup.
                    with bound_served_release(_release):
                        get_index()
                    if _build_services is None:
                        # Made at a job's first run, so startup does not touch the artefact store.
                        _make_build_services = partial(
                            _live_build_services,
                            store=store,
                            artifact_store=artifact_store,
                            settings=_settings,
                            task_client=live_task_client,
                        )
                    _deps_for_index = live_deps_factory(
                        store=store,
                        graph=graph,
                        sdmx=sdmx,
                        artifact_store=artifact_store,
                        coverage=coverage,
                        materialise_ledger=materialise_ledger,
                        variable_breadth=open_profile_breadth(
                            stack,
                            settings=_settings,
                            live_settings=live_settings,
                            generation=generation,
                            coverage=coverage,
                        ),
                        settings=_settings,
                    )
                if _job_store is None and store is not None:
                    _job_store = LiveJobStore(store=store, settings=_settings)
            except BaseException:
                _close_live()
                raise
            try:
                yield
            finally:
                _close_live()

    def _refresh_serving() -> None:
        """A release recheck still running at the cap leaves the catalogue's to a later delivery, so
        no catalogue loads beside a release's view build.
        """
        started = monotonic()
        if not _release.refresh(timeout=REFRESH_TIMEOUT_SECONDS):
            return
        spent = monotonic() - started
        _catalogue.refresh(timeout=max(0.0, REFRESH_TIMEOUT_SECONDS - spent))

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    if request_metrics_enabled():
        app.add_middleware(RequestMetricsMiddleware)

    async def _run_job(job_id: str, *, submission_count: int) -> JSONResponse:
        """Claim a job and run its kind's entry point.

        A terminal or superseded job answers 200, so the task stops, and a failed one first
        dispatches its waiters. A kind no entry point runs answers 200 without a claim, so an image
        that runs it can take it. A live lease answers 409. A crash answers 500 and leaves the lease
        to lapse.
        """
        nonlocal _build_services
        if _build_services is None and _make_build_services is not None:
            with _lock:
                if _build_services is None:
                    _build_services = _make_build_services()
        if _job_store is None or _build_services is None:
            return JSONResponse({"detail": "no job store or build services"}, status_code=503)
        job = _job_store.claim(job_id, submission_count=submission_count, kinds=list(job_runners))
        if job is None:
            current = _job_store.get(job_id)
            if current is None:
                return JSONResponse({"detail": "unknown job"}, status_code=404)
            if current.submission_count != submission_count:
                return JSONResponse({"status": "superseded"}, status_code=200)
            if current.state in ("done", "failed"):
                if current.state == "failed" and _build_services.dispatch is not None:
                    dispatch_waiters(
                        job_id, job_store=_job_store, dispatch=_build_services.dispatch
                    )
                return JSONResponse({"status": current.status}, status_code=200)
            if current.kind not in job_runners:
                logger.warning(
                    "Datasets worker: job %r has kind %r, which no entry point here runs; "
                    "left for an image that runs it",
                    job_id,
                    current.kind,
                )
                return JSONResponse({"status": "unsupported"}, status_code=200)
            return JSONResponse(
                {"detail": f"job {job_id!r} is claimed by a live attempt"}, status_code=409
            )
        runner = job_runners[job.kind]
        logger.info(
            "Datasets worker: claimed job %r (kind=%s, dataset=%r), attempt %d",
            job_id,
            job.kind,
            job.dataset,
            job.attempt_count,
        )
        try:
            # One catalogue version and one release serve the whole build. `to_thread` carries the
            # bindings.
            with bound_catalogue(_catalogue.snapshot()), bound_served_release(_release):
                if _deps is not None:
                    run_deps = _deps
                else:
                    assert _deps_for_index is not None
                    run_deps = _deps_for_index(code_index=get_index())
                await asyncio.to_thread(
                    runner,
                    job=job,
                    job_store=_job_store,
                    deps=run_deps,
                    services=_build_services,
                )
        except Exception:
            logger.exception("Datasets worker: job %r crashed unexpectedly", job_id)
            return JSONResponse({"detail": "unexpected worker failure"}, status_code=500)
        final = _job_store.get(job_id)
        return JSONResponse(
            {"status": final.status if final is not None else "succeeded"}, status_code=200
        )

    @app.post(RUN_ROUTE_PATH)
    async def run(operation_id: str, request: Request) -> JSONResponse:
        with continuing_cloud_trace(request.headers):
            return await _run(operation_id, request)

    async def _run(operation_id: str, request: Request) -> JSONResponse:
        token = _bearer_token(request)
        if token is None:
            return JSONResponse({"detail": "missing bearer token"}, status_code=401)
        assert _worker_url is not None and _worker_invoker_service_account is not None
        try:
            await asyncio.to_thread(
                _oidc_verifier.verify,
                token,
                audience=_worker_url,
                expected_email=_worker_invoker_service_account,
            )
        except OidcRejected as exc:
            return JSONResponse({"detail": exc.reason}, status_code=401)
        except OidcUnavailable as exc:
            return JSONResponse({"detail": str(exc)}, status_code=503, headers={"Retry-After": "1"})

        if not operation_id.startswith(JOB_ID_PREFIX):
            logger.warning(
                "Datasets worker: task for %r names no v2 job; dropped without running",
                operation_id,
            )
            return JSONResponse({"status": "unsupported"}, status_code=200)
        submission_count = await _task_submission_count(request)
        if submission_count is None:
            logger.error(
                "Datasets worker: task for operation %r has no valid submission_count",
                operation_id,
            )
            return JSONResponse({"detail": "missing or invalid submission_count"}, status_code=400)
        # Before the claim, so the wait spends none of the lease, and before the ledger reservation,
        # which a release swap takes whole.
        await asyncio.to_thread(_refresh_serving)
        return await _run_job(operation_id, submission_count=submission_count)

    return app


__all__ = ["RUN_ROUTE_PATH", "WorkerSettings", "build_worker_app"]
