"""Standalone ASGI app for `POST /internal/datasets/operations/{operation_id}/run`.

The worker is a separate deployment: `dfo_apis.app` builds this app instead of the API surfaces
when `DFO_WORKER_SURFACE` is truthy, and the main app never mounts it. It bypasses `Surface`,
whose prefixes must start with `/api/`, so the route sits under `/internal/` for Cloud Run's
internal ingress and has no problem-details envelope or trace id. Cloud Tasks uses HTTP status
only. A 2xx ends a delivery. Other statuses retry. Cloud Run concurrency 1 allows one request per
instance.

The lifespan builds the dependencies every run shares once per process: one artefact store, one
graph client, one SDMX client, the whole-variable breadth reader over the process's facet profile
cache (`dfo_apis.datasets.runtime.profile_breadth`), and one byte ledger that admits one build at a time
(`ledger.ByteLedger.single`), which every operation's materialisation reserves from. Each run's
`DefinitionDeps` pairs them with the code index read under the run's bindings. Materialisation runs in a worker thread.

Before it claims an operation or a v2 job, the route waits for a due recheck of the graph
release and then of the origin catalogue (`ReleaseService.refresh`, `CatalogueService.refresh`),
so a swap runs while the delivery is open and Cloud Run gives the instance CPU. The two share `REFRESH_TIMEOUT_SECONDS`.
A recheck that fails keeps what the process serves, and one that outlasts the cap runs on
beside the run. While the release's is still running the catalogue's does not start, so no
catalogue loads beside a release's view build. The delivery claims its row in every case. Both
services recheck only there (`recheck_only_on_refresh`), since a swap that starts during a run
can still be running after the response, when the instance has no CPU.

A run's log lines have the Cloud Trace ID its task includes (`task_client`), the one of the request
that queued it.

The route verifies the OIDC token and claims the row (`OperationStore.claim`) for the task's
submission, with a static lease of `LEASE_SECONDS`, under Cloud Tasks' 1,800-second dispatch
deadline. A delivery that finds the row inside another attempt's lease answers 409. A delivery that
finds the row past the operation deadline fails it retryable (`OperationStore.abandon`) and answers
200 without running it. The run's work deadline ends at most `RUN_DEADLINE_SECONDS` after the stored
`claimed_at`: it is counted on this process's monotonic clock from before the claim call, so neither
the round trip nor this process's wall clock moves it later. The lease outlasts it by 120 s for the
writes that started before it. A write whose commit stalls past that margin is the one case that
lands outside the lease. The operation runs under one origin catalogue build. It is the loaded build
when it is the one the row names, otherwise the published build
(`CatalogueService.snapshot_current`), so an operation submitted under a build newer than this
instance's loaded one runs under the newer admission. A row with no build also takes the published
build. A failed catalogue read is a transient failure of the claimed attempt. With
`GRAPH_RELEASE_URI` set, the operation also runs under the release the process serves after that
recheck, whichever release served its submission, and a release swap has the run's
permit.

A run's place in the attempt cap (`DATASETS_OPERATION_MAX_ATTEMPTS`) is the larger of two counts:
Cloud Tasks' retry count header, and the claims the submission has made
(`Operation.submission_attempts`), which the row keeps across tasks. The claim itself stores the
run as the last (`Operation.final_delivery`) when either reaches the cap, so a run that crashes
on its last allowed attempt leaves a row the poll fails. A claim past the cap fails the row
retryable without running it.

A transient failure releases the row (`run_operation`, or a failed catalogue read here). The
route then schedules the operation's next run as a new task (`RetryTaskClient.enqueue_retry`),
named for the failed claim's place in the submission, and answers 200 `retrying`, so Cloud Tasks
does not also retry the delivery after its 1,680-second backoff. The retry after a submission's
first run is due `DATASETS_OPERATION_RETRY_DELAY_SECONDS` (60) ahead, and every later one
`DATASETS_OPERATION_RETRY_LATER_DELAY_SECONDS` (900) ahead, so three runs span about 16 minutes
of an outage. A release that finds the row moved on schedules nothing and answers 200
`superseded`. The retry task includes the submission's `submission_count`, so it claims like any
delivery: a row that completed, failed or moved to a new submission meanwhile answers it 200
without running. When the create fails, or the process has no retry client, the route answers
503 as before and the queue's backoff retries the delivery. A run that crashes leaves its
lease live and answers 500, and the queue's backoff, longer than the lease, retries it. Every
kind of operation on the queue (mints, exports and head checks, renewals, render-aheads) takes
the same path, since each one's transient failure is a released row that any delivery can claim.
A run that moved its row to a new submission (`OperationRequeued`, a move facts sweep that
yields or backs off) has the route create that submission's first task, named `-retry0` after it, the
delay it asks ahead, record its dispatch, and answer 200 `requeued`. When that create fails,
it creates the submission's first-delivery task at once instead. With no retry client, or when
both creates fail, the row stays `pending` with no dispatch, which the next queue of the sweep
recovers (`move_facts_sweep.recover_sweep`, `ensure_sweep`).

Tests can inject every dependency. With dependencies omitted, `build_worker_app` resolves live
services in its lifespan from shared and worker-specific settings.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections.abc import Callable, Mapping
from contextlib import AsyncExitStack, asynccontextmanager
from datetime import timedelta
from functools import partial

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import Field, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

from dfo_apis.datasets.admission.admission import RebuildFlights
from dfo_apis.datasets.admission.ledger import ByteLedger
from dfo_apis.datasets.admission.oidc import (
    LiveOidcVerifier,
    OidcRejected,
    OidcUnavailable,
    OidcVerifier,
)
from dfo_apis.datasets.doors.worker.runner import (
    OperationRequeued,
    OperationSuperseded,
    OperationTransientFailure,
    logged_subject,
    operation_kind,
    run_operation,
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
from dfo_apis.datasets.serving.builds.build import BuildServices
from dfo_apis.datasets.serving.operations.dispatch import dispatch_job_if_due, dispatch_waiters
from dfo_apis.datasets.serving.operations.jobs import (
    JOB_ID_PREFIX,
    Job,
    JobKind,
    JobStore,
    LiveJobStore,
)
from dfo_apis.datasets.serving.operations.lease import LEASE_SECONDS, RUN_DEADLINE_SECONDS
from dfo_apis.datasets.serving.operations.move_facts_sweep import LiveSweptFiles
from dfo_apis.datasets.serving.operations.store import (
    LiveOperationStore,
    Operation,
    OperationStore,
)
from dfo_apis.datasets.serving.operations.task_client import (
    LiveTaskClient,
    RetryTaskClient,
    TaskClient,
    build_live_task_client,
)
from dfo_apis.datasets.serving.reads.definition_deps import DefinitionDeps
from dfo_apis.datasets.versions.storage.head_store import (
    LiveHeadStore,
)
from dfo_apis.datasets.versions.storage.version_lister import (
    LiveVersionLister,
)
from dfo_apis.datasets.versions.storage.version_store import (
    LiveVersionRecordWriter,
)
from dfo_apis.datasets.wire.version import DATASETS_CAPABILITY_VERSION
from dfo_apis.stores.artifacts.inventory import LiveArtifactInventory
from dfo_apis.stores.artifacts.store import (
    ArtifactStore,
    LiveArtifactStore,
    Tier,
    named_reads,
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
from dfo_data_tools.platform.telemetry.request_metrics import current_metrics
from dfo_data_tools.platform.telemetry.trace import continuing_cloud_trace
from dfo_data_tools.platform.web.request_metrics import RequestMetricsMiddleware
from dfo_data_tools.release.serving.service import ReleaseService, get_release_service

logger = logging.getLogger(__name__)

# The clock the run's work deadline and the refresh cap are counted on.
monotonic = time.monotonic

WORKER_PLACE_SCOPE_MEMO_NAME = "datasets_worker.default_place_scope"
"""The default-scope memo's registration name on the shared graph generation."""

REFRESH_TIMEOUT_SECONDS = 120.0
"""The longest a delivery waits for the release and catalogue rechecks before it claims. With
`LEASE_SECONDS` it stays under Cloud Tasks' 1,800-second dispatch deadline."""

RUN_ROUTE_PATH = "/internal/datasets/operations/{operation_id}/run"


def _file_job_dispatch(
    job_store: LiveJobStore, task_client: TaskClient | None
) -> Callable[[Job], object] | None:
    """The dispatch of the file jobs a publication leaves, on `task_client`, or `None`
    without one, which leaves them to the `recover` task."""
    if task_client is None:
        return None
    return lambda job: dispatch_job_if_due(job, job_store=job_store, task_client=task_client)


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
    """Assembles a run's dependencies without I/O, and returns the `DefinitionDeps` partial
    that a run completes with the code index it reads (`code_index=`).

    The ceiling, member concurrency, build and capability version match the mint and definition
    doors, keeping admission estimates and execution limits aligned and recording each run
    under the release that produced it. The snapshot reader reads the same store, so a worker
    render serves as the synchronous path does: a version on record keeps its stored citation and
    `prepared_at`, the response lists the artefact already linked under each rendering key, and
    `run_operation` checks that the request's rendering is servable before completing. A
    run breaks a single-place facet tie on `variable_breadth`, as a sync mint of the spec does,
    so both elect one facet.

    The version lister reads the renderings analysis roots read, which a run that materialised
    a version renders ahead (`render_ahead.render_ahead`).

    The factory has no code index, so a run reads the one its bindings give
    (`build_worker_app`), party kinds included.
    It has the process's `RebuildFlights`, so every run shares one.

    Its runs fold up to `worker_groupby_fold_max_rows`, the ceiling of a process with
    one frame at a time (`ByteLedger.single`), the worker's and a maintenance run's, in place
    of the serving surface's `groupby_fold_max_rows`, which the settings keep within a ledger
    class cap. The copy skips that check, which bounds a shared ledger alone.

    Raises:
        DatasetsConfigError: `worker_groupby_fold_max_rows` is set below `async_max_rows`
            (`DatasetsBuildSettings.one_holder_fold_max_rows`).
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
        version_writer=LiveVersionRecordWriter(store=store, reads=named_reads(artifact_store)),
        head_store=LiveHeadStore(store=store),
        snapshot_reader=LiveSnapshotReader(store=store, facts_stamp=EVERY_FACTS_ROW),
        version_lister=LiveVersionLister(store=store),
        swept_files=LiveSweptFiles(store=store),
        materialise_ledger=materialise_ledger,
        rebuilds=RebuildFlights(),
        head_recheck_interval=timedelta(seconds=_settings.head_recheck_seconds),
        head_max_age=timedelta(seconds=_settings.head_max_age_seconds),
        variable_breadth=variable_breadth,
        settings=_settings,
    )


class WorkerSettings(BaseSettings):
    """No-safe-default env this module reads on its own, independent of
    `DatasetsSettings.from_env()`. `DFO_TASKS_QUEUE` is optional: with it the worker schedules
    a transient failure's retry as a new task on that queue, and without it the queue's own
    backoff retries the delivery. `DFO_TASKS_BACKGROUND_QUEUE`, also optional, is the queue
    the worker's dispatch of a background build goes to (`dispatch.job_queue`).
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


class RetryQueueSettings(BaseSettings):
    """`DFO_TASKS_QUEUE` and `DFO_TASKS_BACKGROUND_QUEUE` alone, for a worker whose URL and
    invoker account were injected."""

    model_config = SettingsConfigDict()

    tasks_queue: str | None = Field(default=None, min_length=1, validation_alias="DFO_TASKS_QUEUE")
    tasks_background_queue: str | None = Field(
        default=None, min_length=1, validation_alias="DFO_TASKS_BACKGROUND_QUEUE"
    )

    @classmethod
    def from_env(cls) -> RetryQueueSettings:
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
    retry_client: LiveTaskClient | None,
) -> BuildServices:
    """The dataset store, the buckets a v2 build reads and writes, and the file job dispatch."""
    return BuildServices(
        store=store,
        objects=artifact_store.named_objects(Tier.working),
        reads={
            Tier.working: artifact_store.named_objects(Tier.working),
            Tier.pinned: artifact_store.named_objects(Tier.pinned),
        },
        copies=artifact_store.named_copies(source=Tier.working, target=Tier.pinned),
        dispatch=_file_job_dispatch(LiveJobStore(store=store, settings=settings), retry_client),
    )


def _bearer_token(request: Request) -> str | None:
    header = request.headers.get("authorization", "")
    if not header.startswith("Bearer "):
        return None
    return header.removeprefix("Bearer ").strip()


def _cloud_tasks_retry_count(request: Request) -> int:
    """Returns Cloud Tasks' retry count, starting at 0. Missing or invalid headers also return 0,
    so parsing errors cannot mark a task as final.
    """
    raw = request.headers.get("X-CloudTasks-TaskRetryCount")
    if raw is None:
        return 0
    try:
        return int(raw)
    except ValueError:
        return 0


async def _task_submission_count(request: Request) -> int | None:
    """Returns a non-negative integer `submission_count`, or `None` if missing or malformed.

    Booleans are invalid counts. The route rejects malformed bodies with 400. `superseded` is
    reserved for tasks from an older submission.
    """
    try:
        body = await request.json()
    except ValueError:
        return None
    value = body.get("submission_count") if isinstance(body, dict) else None
    # Python treats booleans as integers, but task counts require JSON integers.
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def build_worker_app(
    *,
    settings: DatasetsBuildSettings | None = None,
    operation_store: OperationStore | None = None,
    deps: DefinitionDeps | None = None,
    oidc_verifier: OidcVerifier | None = None,
    worker_url: str | None = None,
    worker_invoker_service_account: str | None = None,
    max_attempts: int | None = None,
    retry_client: RetryTaskClient | None = None,
    retry_delay_seconds: int | None = None,
    retry_later_delay_seconds: int | None = None,
    run_in_thread: Callable[..., None] = run_operation,
    catalogue: CatalogueService | None = None,
    release: ReleaseService | None = None,
    job_store: JobStore | None = None,
    job_runners: Mapping[JobKind, JobRunner] = JOB_RUNNERS,
    build_services: BuildServices | None = None,
    on_close: Callable[[], None] | None = None,
) -> FastAPI:
    """Builds the worker app, resolving omitted dependencies in its lifespan.

    Tests can inject all dependencies and a `run_in_thread` stub. The runner receives the claimed
    operation, dependencies, the run's absolute monotonic work deadline, and the final-attempt flag.
    The work deadline is counted from before the claim call (see the module docstring). After
    a normal return, the route reads the stored terminal state and answers 2xx so Cloud Tasks does
    not retry completed or failed work. `catalogue` defaults to the process-wide service, so a
    missing or unloadable `ORIGIN_CATALOGUE_URI` fails construction. `release` defaults to the
    process-wide graph release service, so an unset `GRAPH_RELEASE_URI` or an unreadable release
    fails construction. `retry_client` schedules a transient failure's next run; when omitted, a
    lifespan that builds live dependencies builds one on `DFO_TASKS_QUEUE`, with
    `DFO_TASKS_BACKGROUND_QUEUE` as its background queue, if it is set, and
    otherwise transient failures answer 503. Injected `deps` serve every run as given. Deps the
    lifespan builds take the code index each run reads under its bindings, since it can change
    between runs. The lifespan reads it once under the served release, so a missing or malformed
    index fails startup, and keeps none. A `worker_groupby_fold_max_rows` set below `async_max_rows`
    fails construction (`DatasetsBuildSettings.one_holder_fold_max_rows`). A lifespan that builds
    live dependencies first refuses a one-holder ledger that, beside the idle process, passes the
    container's memory limit (`config.refuse_ledger_past_memory`), and logs one
    `datasets_memory_limit_unknown` line where the limit is unknown.

    A task for a `job_` id runs a v2 job: the route claims it through `job_store`
    (`LiveJobStore.claim`) with the kinds `job_runners` names, and runs the entry point for its
    kind, under the catalogue and release a v1 run binds, with the run's deps and `build_services`. `job_store`
    defaults to a `LiveJobStore` on the lifespan's store, and `build_services` to that store,
    the working bucket of the lifespan's artefact store (`LiveArtifactStore.named_objects`) for
    writes, both buckets for reads, the copies to the pinned bucket, and the dispatch of file
    jobs on the retry queue's client when the lifespan builds one. `on_close` runs as the
    lifespan closes what it opened, for what a runner of `job_runners` opened itself.
    """
    _settings = settings if settings is not None else DatasetsBuildSettings.from_env()
    _settings.one_holder_fold_max_rows()
    _max_attempts = max_attempts if max_attempts is not None else _settings.operation_max_attempts
    _retry_delay_seconds = (
        retry_delay_seconds
        if retry_delay_seconds is not None
        else _settings.operation_retry_delay_seconds
    )
    _retry_later_delay_seconds = (
        retry_later_delay_seconds
        if retry_later_delay_seconds is not None
        else _settings.operation_retry_later_delay_seconds
    )
    _retry_client: RetryTaskClient | None = retry_client
    _operation_store: OperationStore | None = operation_store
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
        nonlocal _operation_store, _job_store, _deps, _deps_for_index, _worker_url, _build_services
        nonlocal _make_build_services
        nonlocal _worker_invoker_service_account, _retry_client
        async with AsyncExitStack() as stack:
            pool_opened_here = False
            store: LiveDatasetStore | None = None
            graph: OriginGraphClient | None = None
            sdmx: SdmxClient | None = None
            live_retry_client: LiveTaskClient | None = None

            def _close_live() -> None:
                if on_close is not None:
                    on_close()
                if graph is not None:
                    graph.close()
                if sdmx is not None:
                    sdmx.close()
                if live_retry_client is not None:
                    live_retry_client.close()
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
                    # Refuse a ledger the container cannot store before any pool or client opens.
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
                    if _retry_client is None:
                        # With the URL and invoker injected, only the optional queue is read
                        # from the environment, so the required pair is never demanded.
                        queues = (
                            worker_settings
                            if worker_settings is not None
                            else RetryQueueSettings.from_env()
                        )
                        if queues.tasks_queue is None:
                            logger.warning(
                                "Datasets worker: DFO_TASKS_QUEUE is unset, so a transient "
                                "failure waits for the queue's own retry backoff"
                            )
                        else:
                            live_retry_client = build_live_task_client(
                                queue=queues.tasks_queue,
                                background_queue=queues.tasks_background_queue,
                                worker_url=_worker_url,
                                worker_invoker_service_account=_worker_invoker_service_account,
                            )
                            _retry_client = live_retry_client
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
                    # A release swap has the run's ledger, as on the API surface. The run
                    # confirms that the service still serves its bound release before and
                    # while it waits for its bytes and once it has them, so it builds its
                    # frame beside the one release the service serves and refuses within one
                    # wait slice of the swap (`admission.STALE_CHECK_SECONDS`), as it does
                    # while it waits its turn at a shared rebuild. Before it waits, a run can
                    # have a replaced release for as long as its head checks, its graph reads,
                    # member resolution, the estimate and the budget decision take.
                    stack.callback(_release.register_swap_guard(materialise_ledger.exclusive))
                    # Run state uses the top-level store. This worker only runs tasks.
                    # Dependency defaults stay inert.
                    # Parsed now, so a missing or malformed index fails startup.
                    with bound_served_release(_release):
                        get_index()
                    if _build_services is None:
                        # The working bucket's handle is made at a job's first run, so
                        # startup does not touch the artefact store.
                        _make_build_services = partial(
                            _live_build_services,
                            store=store,
                            artifact_store=artifact_store,
                            settings=_settings,
                            retry_client=live_retry_client,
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
                if _operation_store is None:
                    if store is None:
                        connections = shared_pool()
                        pool_opened_here = True
                        store = LiveDatasetStore(connections=connections)
                    _operation_store = LiveOperationStore(store=store, settings=_settings)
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
        """Waits for a due release recheck, then a due catalogue recheck, under one cap. Leaves
        the catalogue's to a later delivery while the release's is still running."""
        started = monotonic()
        if not _release.refresh(timeout=REFRESH_TIMEOUT_SECONDS):
            return
        spent = monotonic() - started
        _catalogue.refresh(timeout=max(0.0, REFRESH_TIMEOUT_SECONDS - spent))

    async def _schedule_retry(
        operation: Operation,
        *,
        subject_id: str | None,
        detail: str,
    ) -> JSONResponse:
        """Schedule the released operation's next run and answer 200 `retrying`, or answer 503
        so the queue's backoff retries the delivery when there is no retry client or the
        create fails."""
        retry_client = _retry_client
        if retry_client is None:
            return JSONResponse({"detail": detail}, status_code=503)
        delay_seconds = (
            _retry_delay_seconds
            if operation.submission_attempts <= 1
            else _retry_later_delay_seconds
        )
        try:
            await asyncio.to_thread(
                retry_client.enqueue_retry,
                operation_id=operation.id,
                submission_count=operation.submission_count,
                generation=operation.submission_attempts,
                delay_seconds=delay_seconds,
            )
        except Exception:
            logger.warning(
                "Datasets worker: could not schedule the retry of operation %r "
                "(subject_id=%r); leaving it to the queue's own backoff",
                operation.id,
                subject_id,
                exc_info=True,
            )
            return JSONResponse({"detail": detail}, status_code=503)
        logger.info(
            "Datasets worker: operation %r (subject_id=%r) released after attempt %d; its "
            "retry runs in %d s",
            operation.id,
            subject_id,
            operation.submission_attempts,
            delay_seconds,
        )
        return JSONResponse({"status": "retrying"}, status_code=200)

    async def _schedule_requeued(
        operation: Operation, *, requeued: OperationRequeued, subject_id: str | None
    ) -> JSONResponse:
        """Create the first task of the submission a run moved its row to
        (`OperationRequeued`), `delay_seconds` ahead, record its dispatch and answer 200
        `requeued`. When that create fails, the route creates the submission's first-delivery
        task at once (`TaskClient.enqueue`), when the retry client makes one. With no retry
        client, or when both creates fail, the row stays `pending` with no dispatch, which the
        next queue of the operation recovers. A create whose dispatch record fails is logged
        apart, and the recovery may create a second task, which the claim admits once."""
        retry_client = _retry_client
        operation_store = _operation_store
        assert operation_store is not None
        if retry_client is None:
            logger.warning(
                "Datasets worker: operation %r (subject_id=%r) was requeued with no retry "
                "client; the next queue of it creates its task",
                operation.id,
                subject_id,
            )
            return JSONResponse({"status": "requeued"}, status_code=200)
        delay_seconds = requeued.delay_seconds
        try:
            await asyncio.to_thread(
                retry_client.enqueue_retry,
                operation_id=operation.id,
                submission_count=requeued.submission_count,
                generation=0,
                delay_seconds=delay_seconds,
            )
        except Exception:
            logger.warning(
                "Datasets worker: could not schedule requeued operation %r (subject_id=%r) "
                "%d s ahead; creating its first delivery at once",
                operation.id,
                subject_id,
                delay_seconds,
                exc_info=True,
            )
            if not isinstance(retry_client, TaskClient):
                return JSONResponse({"status": "requeued"}, status_code=200)
            try:
                await asyncio.to_thread(
                    retry_client.enqueue,
                    operation_id=operation.id,
                    submission_count=requeued.submission_count,
                )
            except Exception:
                logger.warning(
                    "Datasets worker: could not create the first delivery of requeued "
                    "operation %r (subject_id=%r); the next queue of it creates its task",
                    operation.id,
                    subject_id,
                    exc_info=True,
                )
                return JSONResponse({"status": "requeued"}, status_code=200)
            delay_seconds = 0
        try:
            await asyncio.to_thread(
                operation_store.mark_dispatched,
                operation.id,
                submission_count=requeued.submission_count,
            )
        except Exception:
            logger.warning(
                "Datasets worker: requeued operation %r (subject_id=%r) has its task, but "
                "recording its dispatch failed; a later queue may create a second, which the "
                "claim admits once",
                operation.id,
                subject_id,
                exc_info=True,
            )
            return JSONResponse({"status": "requeued"}, status_code=200)
        logger.info(
            "Datasets worker: operation %r (subject_id=%r) requeued as submission %d; it runs "
            "in %d s",
            operation.id,
            subject_id,
            requeued.submission_count,
            delay_seconds,
        )
        return JSONResponse({"status": "requeued"}, status_code=200)

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    if request_metrics_enabled():
        app.add_middleware(RequestMetricsMiddleware)

    async def _run_job(job_id: str, *, submission_count: int) -> JSONResponse:
        """Claims a v2 job of a kind `job_runners` names for this delivery and runs its kind's
        entry point. A delivery that finds the job terminal or moved to a later submission
        answers 200, so the task stops, and one that finds it failed, as the claim's settle of
        a lapsed lease leaves it at its attempt cap, first dispatches the jobs that wait on it
        (`dispatch_waiters`). One for a job of a kind no entry point runs answers 200
        `unsupported` and leaves the job as it was: no claim, no attempt, no failure, so an
        image that runs the kind takes it. One inside another attempt's lease answers 409. An
        entry point that raises answers 500 and leaves its lease to lapse."""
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
            # One catalogue version and one release serve the whole build. `to_thread`
            # includes the bindings.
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

        assert _operation_store is not None
        assert _deps is not None or _deps_for_index is not None
        submission_count = await _task_submission_count(request)
        if submission_count is None:
            # Reject malformed tasks before claiming.
            logger.error(
                "Datasets worker: task for operation %r has no valid submission_count",
                operation_id,
            )
            return JSONResponse({"detail": "missing or invalid submission_count"}, status_code=400)
        # Before the claim, so the wait spends none of the lease, and before the run reserves
        # from the ledger, which a release swap takes whole. A v2 job's delivery waits too, since
        # both services recheck only here.
        await asyncio.to_thread(_refresh_serving)
        if operation_id.startswith(JOB_ID_PREFIX):
            return await _run_job(operation_id, submission_count=submission_count)
        retry_count = _cloud_tasks_retry_count(request)
        final_delivery = retry_count >= _max_attempts - 1
        # Protects tests that issue concurrent claims through a thread pool.
        with _lock:
            # The claim records whether a later run is due, which decides whether a poll past
            # the lease fails the row or waits for that run: none is once this is the task's
            # last delivery or the submission's claims reach the cap.
            claim_started = monotonic()
            operation = _operation_store.claim(
                operation_id,
                submission_count=submission_count,
                lease_seconds=LEASE_SECONDS,
                final_delivery=final_delivery,
                max_attempts=_max_attempts,
            )
        if operation is None:
            current = _operation_store.get(operation_id)
            if current is None:
                return JSONResponse({"detail": "unknown operation"}, status_code=404)
            if current.submission_count > submission_count:
                # This task belongs to an older submission. A 2xx stops its retries.
                return JSONResponse({"status": "superseded"}, status_code=200)
            if current.submission_count < submission_count:
                # The task names a future submission, so reject it as malformed with 400.
                logger.error(
                    "Datasets worker: task for operation %r names submission_count %r"
                    " ahead of the row's %r",
                    operation_id,
                    submission_count,
                    current.submission_count,
                )
                return JSONResponse(
                    {"detail": "submission_count ahead of the operation's own"}, status_code=400
                )
            if current.state in ("done", "failed"):
                # The operation is terminal. A 2xx stops duplicate task retries.
                return JSONResponse({"status": current.state}, status_code=200)
            # A row past the operation deadline is unclaimable and abandoned. Failing it here
            # ends the submission without a poll, and the 2xx stops the task's deliveries.
            abandoned = _operation_store.abandon(operation_id, attempt=current.attempt_count)
            if abandoned is not None:
                logger.warning(
                    "Datasets worker: operation %r is abandoned; failed without running",
                    operation_id,
                )
                return JSONResponse({"status": abandoned.state}, status_code=200)
            return JSONResponse(
                {"detail": f"operation {operation_id!r} is claimed by a live attempt"},
                status_code=409,
            )
        if (metrics := current_metrics.get()) is not None:
            metrics.fields["submission_attempt"] = operation.submission_attempts
            if operation.claimed_at is not None and operation.submission_attempts == 1:
                queued = operation.submitted_at
                metrics.fields["submission_to_claim_ms"] = round(
                    (operation.claimed_at - queued).total_seconds() * 1000
                )
        subject_id = logged_subject(operation)
        logger.info(
            "Datasets worker: claimed operation %r (subject_id=%r, kind=%s), attempt %d of %d "
            "for its submission, Cloud Tasks retry count %d",
            operation_id,
            subject_id,
            operation_kind(operation),
            operation.submission_attempts,
            _max_attempts,
            retry_count,
        )
        if operation.submission_attempts > _max_attempts:
            # A retry task's redelivery, after a crash, can claim past the cap.
            logger.warning(
                "Datasets worker: operation %r (subject_id=%r) has used its %d attempts; "
                "failing it without running",
                operation_id,
                subject_id,
                _max_attempts,
            )
            _operation_store.fail(
                operation_id,
                attempt=operation.attempt_count,
                refusal_code="internal_error",
                retryable=True,
            )
            return JSONResponse({"status": "failed"}, status_code=200)
        is_final_attempt = bool(operation.final_delivery)

        # The lease runs from `claimed_at`, which the claim statement stamped, and this process
        # started the claim before that statement began. Counting the work deadline from that
        # start ends it no later than `claimed_at + RUN_DEADLINE_SECONDS`, however long the round
        # trip took and whatever this process's wall clock reads.
        deadline = claim_started + RUN_DEADLINE_SECONDS

        catalogue = _catalogue.snapshot()
        if catalogue.build_id != operation.origin_catalogue_build_id:
            try:
                catalogue = await asyncio.to_thread(_catalogue.snapshot_current)
            except Exception:
                logger.exception(
                    "Datasets worker: could not read the published origin catalogue"
                    " for operation %r",
                    operation_id,
                )
                if is_final_attempt:
                    _operation_store.fail(
                        operation_id,
                        attempt=operation.attempt_count,
                        refusal_code="internal_error",
                        retryable=True,
                    )
                    return JSONResponse({"status": "failed"}, status_code=200)
                if _operation_store.release(operation_id, attempt=operation.attempt_count) is None:
                    return JSONResponse({"status": "superseded"}, status_code=200)
                return await _schedule_retry(
                    operation, subject_id=subject_id, detail="origin catalogue unavailable"
                )
        try:
            # One catalogue version and one release serve the whole operation. `to_thread`
            # includes the bindings.
            with bound_catalogue(catalogue), bound_served_release(_release):
                if _deps is not None:
                    run_deps = _deps
                else:
                    assert _deps_for_index is not None
                    run_deps = _deps_for_index(code_index=get_index())
                await asyncio.to_thread(
                    run_in_thread,
                    operation=operation,
                    deps=run_deps,
                    operation_store=_operation_store,
                    deadline=deadline,
                    is_final_attempt=is_final_attempt,
                )
        except OperationSuperseded:
            # Another attempt owns the work. A 2xx stops this delivery.
            return JSONResponse({"status": "superseded"}, status_code=200)
        except OperationRequeued as requeued:
            return await _schedule_requeued(operation, requeued=requeued, subject_id=subject_id)
        except OperationTransientFailure:
            return await _schedule_retry(
                operation, subject_id=subject_id, detail="transient worker failure"
            )
        except Exception:
            logger.exception("Datasets worker: operation %r crashed unexpectedly", operation_id)
            return JSONResponse({"detail": "unexpected worker failure"}, status_code=500)
        # Report the stored terminal state. Any terminal result gets 2xx to stop retries.
        final = _operation_store.get(operation_id)
        status = final.state if final is not None else "done"
        return JSONResponse({"status": status}, status_code=200)

    return app


__all__ = ["RUN_ROUTE_PATH", "WorkerSettings", "build_worker_app"]
