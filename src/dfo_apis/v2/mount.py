"""Mount the `/v2` route groups on the composed app.

`/v2` is a separate FastAPI app with the `/v2` problem handlers (`dfo_apis.v2.problems`), so a
`/v2` failure answers with a `/v2` problem and never with v1's envelope. `mount_v2` routes
every HTTP request whose path is `/v2` or under it to that app from the innermost layer of the
composed app's middleware, so the platform's outer layers (the build commit in `x-dfo-commit`,
HSTS, CORS, compression and the request log) run on `/v2` as they do on v1, and enters the
`/v2` app's lifespan inside the composed app's. An old dataset id the id map has answers its
`308` (`known.install_moved_handler`).

`mount_v2` also sends to the `/v2` app each exact private path it declares
(`app.state.private_paths`) and every path under a first-party operation prefix it claims
(`app.state.private_prefixes`): `/internal/presentation/` while the service, datasets or
components group mounts, `/internal/graph/` with Graph, and `/internal/search/` with Search. A path under a
claimed prefix that no route serves answers the `/v2` app's `404 not_found`. The datasets
group also claims `/v/`, the citation links `GET /v/{cv}` and `GET /v/{cv}/data`, which any
origin may read (`public_read_paths`). The routers outside `/v2` join by name in
`OPERATION_ROUTERS`, each included while its group mounts (`include_operations`). Every other
path, the worker's `POST /internal/datasets/operations/{operation_id}/run` among them, goes on
to the composed app.

The `/v2` app writes one `v2_request` line per request (`RequestLine`) and mirrors its phases
in `Server-Timing`. The phases are the ones that code on the request's path records on the shared
collector (`dfo_data_tools.platform.telemetry.timings.phase`), the store layers included.
Every 401 it answers carries a `WWW-Authenticate` challenge,
`access.INVALID_TOKEN_CHALLENGE` unless the refusal names another.

Every `/v2` request issues identity version 2 (`stores.specs.issued`). New version 2 definitions
are stored only while `DFO_V2_IDENTITY` is on, a setting fixed per process. With it off, the
datasets group does not declare route 5, `POST /v2/datasets` (`definitions.definitions_router`),
and route 4, `POST /v2/search/resolve`, answers a stored `base` alone (`answer.route`). Every
other route, route 7 among them, only reads stored definitions and is served either way. Stored
version 2 datasets are read and built either way too, so the app's startup fails when the
packaged identity taxonomy (`stores.specs.runtime.runtime_rules`) does not load, naming the
missing file, and a revision without it never serves.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import AsyncGenerator, Callable, Collection
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from fastapi import APIRouter, Depends, FastAPI
from fastapi.routing import APIRoute
from starlette.datastructures import MutableHeaders
from starlette.middleware import Middleware
from starlette.types import ASGIApp, Message, Receive, Scope, Send

import dfo_apis.search.runtime.config as search_config
from dfo_apis.contract import request_headers as contract_request_headers
from dfo_apis.contract import served_openapi_bytes
from dfo_apis.datasets.admission.classes import install_class_admission
from dfo_apis.datasets.admission.principals import Principals
from dfo_apis.datasets.execution.deps import DepsCell
from dfo_apis.stores.artifacts.store import ArtifactStore
from dfo_apis.stores.database.store import DatasetStore, LiveDatasetStore
from dfo_apis.stores.specs import runtime as identity_runtime
from dfo_apis.stores.specs.issued import IdentityAdmission
from dfo_apis.v2.access import INVALID_TOKEN_CHALLENGE, token_verifier
from dfo_apis.v2.api_keys import ApiKeyVerifier, VerifyApiKey, api_key_verifier
from dfo_apis.v2.callers import resolved_caller
from dfo_apis.v2.checks import (
    CITATION_PREFIX,
    refuse_undeclared_query,
    refuse_zero_character,
)
from dfo_apis.v2.datasets import datasets_router
from dfo_apis.v2.definitions import definitions_router, imports_router, stored_edit_checks
from dfo_apis.v2.edit_checks import EditChecks
from dfo_apis.v2.head import HeadAsGet
from dfo_apis.v2.jobs import jobs_router
from dfo_apis.v2.known import install_moved_handler
from dfo_apis.v2.limits.prices import SpendSettings, check_priced
from dfo_apis.v2.limits.spend import close_live_ledger
from dfo_apis.v2.problems import (
    PROBLEM_JSON,
    ProblemError,
    include_routes,
    install_problem_handlers,
)
from dfo_apis.v2.runtime import (
    DatasetsRuntime,
    RuntimeCell,
    RuntimeNotStarted,
    open_live_runtime,
)
from dfo_apis.v2.search import scope_router, search_router, service_catalogue
from dfo_apis.v2.service import ServedRelease, service_router
from dfo_data_tools.platform.telemetry.cloud_logging import JSON_FIELDS_ATTR, log_event
from dfo_data_tools.platform.telemetry.timings import PhaseTimings, collecting
from dfo_data_tools.platform.web.app import within_prefix
from search.engine.deps import SearchDepsCell

if TYPE_CHECKING:
    # Route 4 imports the Search engine, which the search group alone loads.
    from dfo_apis.graph.reads.deps import GraphDepsCell
    from dfo_apis.v2.answer.route import AnswerServices
    from dfo_apis.v2.component_render import LegacyFrames

PREFIX = "/v2"
PRESENTATION_PREFIX = "/internal/presentation/"
GRAPH_PREFIX = "/internal/graph/"
RECORDS_PREFIX = "/internal/datasets/records/"
IMPORTS_PREFIX = "/internal/datasets/imports"
SEARCH_PREFIX = "/internal/search/"

logger = logging.getLogger(__name__)


class RouteGroup(StrEnum):
    """A `/v2` route group. Each group has one mount setting."""

    SERVICE = "service"
    DATASETS = "datasets"
    JOBS = "jobs"
    SEARCH = "search"
    GRAPH = "graph"
    COMPONENTS = "components"


_PREFIX_GROUPS: dict[str, frozenset[RouteGroup]] = {
    PRESENTATION_PREFIX: frozenset(
        {RouteGroup.SERVICE, RouteGroup.DATASETS, RouteGroup.COMPONENTS}
    ),
    GRAPH_PREFIX: frozenset({RouteGroup.GRAPH}),
    RECORDS_PREFIX: frozenset({RouteGroup.DATASETS}),
    IMPORTS_PREFIX: frozenset({RouteGroup.DATASETS}),
    SEARCH_PREFIX: frozenset({RouteGroup.SEARCH}),
    CITATION_PREFIX: frozenset({RouteGroup.DATASETS}),
}
"""The groups whose routes sit under each prefix outside `/v2`: the first-party operations,
and the citation links `GET /v/{cv}` and `GET /v/{cv}/data`."""


@dataclass(frozen=True, slots=True, kw_only=True)
class OperationDeps:
    """What the routers outside `/v2` read: the Datasets runtime's cell, the component store
    and legacy frames, the graph cell, and the principals that admit a first-party caller."""

    cell: RuntimeCell
    presentation: Callable[[], DatasetStore]
    legacy_frames: Callable[[], LegacyFrames | None]
    graph_deps: GraphDepsCell | None
    read_principals: Principals | None = None

    def first_party_reads(self) -> Principals:
        """Use the running service's grants, or standalone grants for Search and Graph alone."""
        if self.read_principals is not None and not self.cell.is_set:
            return self.read_principals
        return self.principals()

    def principals(self) -> Principals:
        """The Datasets runtime's principals.

        Raises:
            ProblemError: `service_unavailable` when no runtime is set.
        """
        try:
            return self.cell.get().principals
        except RuntimeNotStarted:
            raise ProblemError(
                "service_unavailable", detail="The first-party principals are not available."
            ) from None


OPERATION_ROUTERS: tuple[str, ...] = (
    "catalogue",
    "component_drawing",
    "component_legacy",
    "stored_shares",
    "records",
    "stored_files",
    "dataset_drawing",
    "internal_graph",
    "explorer",
    "stated_scope",
    "citation",
)
"""The routers outside `/v2` the app includes, by name, each while its group mounts
(`_OPERATION_GROUPS`)."""

_OPERATION_GROUPS: dict[str, RouteGroup] = {
    "catalogue": RouteGroup.SERVICE,
    "component_drawing": RouteGroup.COMPONENTS,
    "component_legacy": RouteGroup.COMPONENTS,
    "stored_shares": RouteGroup.COMPONENTS,
    "records": RouteGroup.DATASETS,
    "stored_files": RouteGroup.DATASETS,
    "dataset_drawing": RouteGroup.DATASETS,
    "internal_graph": RouteGroup.GRAPH,
    "explorer": RouteGroup.GRAPH,
    "stated_scope": RouteGroup.SEARCH,
    "citation": RouteGroup.DATASETS,
}


def operation_router(name: str, deps: OperationDeps) -> APIRouter:
    """The router `name` in `OPERATION_ROUTERS`, built over `deps`.

    Raises:
        KeyError: no router has the name.
    """
    match name:
        case "catalogue":
            from dfo_apis.v2.service import catalogue_router

            return catalogue_router(principals=deps.principals)
        case "component_drawing":
            from dfo_apis.v2.components import component_drawing_router

            return component_drawing_router(
                presentation=deps.presentation,
                datasets=deps.cell.get,
                legacy_frames=deps.legacy_frames,
                principals=deps.principals,
            )
        case "component_legacy":
            from dfo_apis.v2.components import component_legacy_router

            return component_legacy_router(
                presentation=deps.presentation, datasets=deps.cell.get, principals=deps.principals
            )
        case "records":
            from dfo_apis.v2.records import records_router

            return records_router(deps.cell, principals=deps.principals)
        case "stored_files":
            from dfo_apis.v2.stored_files import stored_files_router

            return stored_files_router(deps.cell, principals=deps.principals)
        case "stored_shares":
            from dfo_apis.v2.stored_shares import stored_shares_router

            return stored_shares_router(
                presentation=deps.presentation, datasets=deps.cell.get, principals=deps.principals
            )
        case "dataset_drawing":
            from dfo_apis.v2.datasets import drawing_router

            return drawing_router(deps.cell, principals=deps.principals)
        case "explorer":
            from dfo_apis.v2.graph import explorer_router

            if deps.graph_deps is None:
                raise RuntimeError("Graph Explorer needs the Graph surface")
            return explorer_router(deps.graph_deps, principals=deps.first_party_reads)
        case "stated_scope":
            return scope_router(deps.first_party_reads)
        case "internal_graph":
            from dfo_apis.v2.graph import internal_graph_router

            if deps.graph_deps is None:
                raise RuntimeError("the internal graph operations need the Graph surface")
            return internal_graph_router(deps.graph_deps, principals=deps.first_party_reads)
        case "citation":
            from dfo_apis.v2.citation_links import citation_router
            from dfo_data_tools.platform.runtime.config import PublicSiteSettings

            return citation_router(deps.cell, site=PublicSiteSettings().public_site_url)
    raise KeyError(name)


def include_operations(
    app: FastAPI,
    groups: Collection[RouteGroup],
    deps: OperationDeps,
    *,
    names: Collection[str] = OPERATION_ROUTERS,
) -> None:
    """Include in `app` each router of `names` whose group is in `groups`."""
    for name in names:
        if _OPERATION_GROUPS[name] in groups:
            include_routes(app, operation_router(name, deps))


def operation_prefixes(groups: Collection[RouteGroup]) -> frozenset[str]:
    """The first-party operation prefixes the `/v2` app serving `groups` claims: each prefix
    one of its groups has an operation under."""
    return frozenset(prefix for prefix, owners in _PREFIX_GROUPS.items() if owners & set(groups))


def build_v2_app(
    groups: Collection[RouteGroup],
    *,
    release_id: Callable[[], str | None] | None = None,
    datasets: DatasetsRuntime | None = None,
    datasets_deps: object | None = None,
    search_deps: SearchDepsCell | None = None,
    read_principals: Principals | None = None,
    graph_deps: GraphDepsCell | None = None,
    graph_artifacts: Callable[[], ArtifactStore] | None = None,
    search_answers: AnswerServices | None = None,
    edit_checks: Callable[[], EditChecks] | None = None,
    component_store: DatasetStore | None = None,
    component_writes: bool = False,
    legacy_frames: LegacyFrames | None = None,
    allowed_origins: Collection[str] = (),
    shared_class_admission: bool = False,
    api_keys: ApiKeyVerifier | None = None,
) -> FastAPI:
    """The `/v2` app serving `groups`.

    `release_id` returns the id of the graph release the process serves. When it is omitted
    and the service group mounts, the app acquires the process's release service for its
    lifespan and reads the id from it.

    The datasets and jobs groups read `datasets`, the runtime a test passes. Omitted, the app's
    lifespan builds the live runtime from `datasets_deps`, the Datasets surface's dependency
    cell (`runtime.open_live_runtime`), and its startup fails without one. `allowed_origins` is
    the first-party allow-list every `Origin` check reads: a route that refuses a foreign
    `Origin` refuses one outside it.

    The search group reads `search_deps`, the cell the Search surface's lifespan fills. Building
    the group without a cell raises `RuntimeError`, and so does the app's startup when the cell
    is unset, since that lifespan runs before this app's (`mount_v2`). The group's startup raises
    `UnpricedModel` when the price table lacks the engine, Jev or decision model the Search
    settings name, since route 4 cannot reserve their spend. Its shutdown releases the
    process's spend ledger (`limits.spend.close_live_ledger`). Route 4 reads
    `search_answers`, built from the environment when omitted (`search.search_router`).
    Route 4's `base` body and the options route read stored definitions from the Datasets
    runtime, and route 4 writes its definition rows there unless
    `search_answers` names another store: `datasets`, or the live runtime built from
    `datasets_deps` when given. With neither, those reads answer `503 service_unavailable`.

    The graph group needs the Graph surface's `graph_deps` cell before it starts.
    `graph_artifacts` supplies the indicator export store. By default the Datasets
    surface supplies it when that surface mounts.

    Routes 4 and 7 check every edit they offer by `edit_checks`. Omitted, they check by the
    checks route 5 stores by (`definitions.stored_edit_checks`) over `datasets` when it is a
    `DatasetsRuntime`, or over the live runtime built from `datasets_deps`. Building the search
    group with none of the three raises `RuntimeError`, so no app offers edits it cannot check.

    `api_keys` verifies the API key sent with a request (`api_keys.VerifyApiKey`). Omitted, it is
    the one the environment configures, and with none configured every key is refused. The app's
    startup logs whether keys are checked (`v2_api_key_checks`), and its shutdown closes the
    verifier.

    Route 2 serves the packaged document cut to the method and path pairs of the routes the app
    includes (`contract.served_openapi_bytes`), computed once as the app is built.
    """
    serves_graph = RouteGroup.GRAPH in groups
    if serves_graph and graph_deps is None:
        raise RuntimeError("the /v2 graph group needs the Graph surface (DFO_GRAPH_SURFACE)")
    if graph_artifacts is None and isinstance(datasets_deps, DepsCell):
        deps = datasets_deps

        def graph_artifacts() -> ArtifactStore:
            return deps.bundle().artifact_store

    served: ServedRelease | None = None
    if RouteGroup.SERVICE in groups and release_id is None:
        served = ServedRelease()
        release_id = served.release_id
    serves_components = RouteGroup.COMPONENTS in groups
    builds = RouteGroup.DATASETS in groups or RouteGroup.JOBS in groups or serves_components
    origins = frozenset(allowed_origins)
    verifier = api_keys or api_key_verifier()
    cell = RuntimeCell(datasets)
    searches = RouteGroup.SEARCH in groups
    # Route 7 reads stored definitions through the same runtime when the Datasets surface runs.
    live = (builds or (searches and datasets_deps is not None)) and datasets is None
    if searches and search_deps is None:
        raise RuntimeError("the /v2 search group needs the Search surface's dependency cell")
    if searches and edit_checks is None:
        if not (isinstance(datasets, DatasetsRuntime) or (datasets is None and live)):
            raise RuntimeError(
                "the /v2 search group needs a Datasets runtime or explicit edit checks"
            )

        def edit_checks() -> EditChecks:
            return _edit_checks_of(cell)

    def _clear_presentation_store() -> None:
        nonlocal component_store, legacy_frames
        component_store = legacy_frames = None

    def saved_frames() -> LegacyFrames | None:
        return legacy_frames

    def presentation() -> DatasetStore:
        if component_store is None:
            raise ProblemError("service_unavailable", detail="The component store is not ready.")
        return component_store

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        nonlocal component_store, legacy_frames
        if graph_deps is not None and serves_graph and not graph_deps.is_set:
            raise RuntimeError("the /v2 graph group starts before the Graph surface's lifespan")
        token_verifier()
        if search_deps is not None and searches and not search_deps.is_set:
            raise RuntimeError(
                "the /v2 search group starts before the Search surface's lifespan set its "
                "dependencies"
            )
        if searches:
            settings = search_config.settings()
            check_priced(
                [
                    settings.engine_model,
                    settings.parser_fallback_model,
                    settings.jev_model,
                    settings.move_decision_model,
                ]
            )
            # The ledger reads its settings at the first question. A value outside its bounds
            # raises here, so the service does not start with it.
            SpendSettings()
        async with AsyncExitStack() as stack:
            if verifier is not None:
                stack.callback(verifier.close)
            log_event(
                logger,
                logging.INFO,
                "v2_api_key_checks",
                api_key_checks="off" if verifier is None else "on",
            )
            if serves_components and component_store is None:
                from dfo_apis.presentation.store.provider import close_shared_pool, shared_pool
                from dfo_apis.stores.database.provider import (
                    close_shared_pool as close_datasets_pool,
                )
                from dfo_apis.v2.component_render import open_legacy_frames

                pool = shared_pool()
                stack.callback(close_shared_pool)
                stack.callback(_clear_presentation_store)
                component_store = LiveDatasetStore(connections=pool)
                legacy_frames, graph = open_legacy_frames(presentation=component_store)
                stack.callback(close_datasets_pool)
                stack.callback(graph.close)
            if searches:
                stack.callback(close_live_ledger)
            _check_identity_rules()
            if served is not None:
                await stack.enter_async_context(served.lifespan(app))
            if live:
                if datasets_deps is None:
                    raise RuntimeError(
                        "the /v2 datasets and jobs groups need the Datasets surface "
                        "(DFO_DATASETS_SURFACE)"
                    )
                await stack.enter_async_context(open_live_runtime(cell, datasets=datasets_deps))
            yield

    app = FastAPI(
        openapi_url=None,
        docs_url=None,
        redoc_url=None,
        # A path with a slash too many answers the contract's 404 problem.
        redirect_slashes=False,
        lifespan=lifespan,
        dependencies=[Depends(refuse_zero_character), Depends(refuse_undeclared_query)],
    )
    app.state.offered_routes = ()
    app.add_middleware(IdentityAdmission, version=2)
    if verifier is not None:
        app.add_middleware(VerifyApiKey, verifier=verifier)
    app.add_middleware(RequestLine, runtime=cell, release_id=release_id)
    app.add_middleware(HeadAsGet)
    if not shared_class_admission:
        install_class_admission(app)
    install_problem_handlers(app)
    install_moved_handler(app)
    if RouteGroup.SERVICE in groups:
        assert release_id is not None  # set above whenever the service group mounts
        # A deployment without the search group offers no search to describe.
        searched = search_deps if searches else None
        include_routes(
            app,
            service_router(
                release_id=release_id,
                catalogue=lambda: None if searched is None else service_catalogue(searched),
            ),
        )
    if RouteGroup.DATASETS in groups:
        include_routes(app, datasets_router(cell, allowed_origins=origins))
        if identity_runtime.opens_new_definitions():
            include_routes(app, definitions_router(cell))
    if RouteGroup.JOBS in groups:
        include_routes(app, jobs_router(cell))
    operation_deps = OperationDeps(
        cell=cell,
        presentation=presentation,
        legacy_frames=saved_frames,
        graph_deps=graph_deps,
        read_principals=read_principals,
    )
    if RouteGroup.DATASETS in groups and identity_runtime.opens_new_definitions():
        include_routes(app, imports_router(cell, principals=operation_deps.principals))
    if search_deps is not None and searches:

        def store() -> DatasetStore:
            return _dataset_store(cell)

        assert edit_checks is not None  # set above whenever the search group mounts
        include_routes(
            app,
            search_router(
                search_deps,
                store=store,
                checks=edit_checks,
                principals=operation_deps.first_party_reads,
                buckets=cell.buckets,
                answers=search_answers,
                allowed_origins=origins,
            ),
        )
    if graph_deps is not None and serves_graph:
        from dfo_apis.v2.graph import graph_router

        include_routes(app, graph_router(graph_deps, artifacts=graph_artifacts))
    if serves_components:
        from dfo_apis.v2.component_accounts import (
            DELETE_ACCOUNT,
            KEY_USAGE,
            MOVE_GUEST,
            RESET_KEY_USAGE,
            account_router,
        )
        from dfo_apis.v2.components import SAMPLE_PATH, component_sample_router, components_router

        app.state.private_paths = frozenset(
            {SAMPLE_PATH, DELETE_ACCOUNT, MOVE_GUEST, KEY_USAGE, RESET_KEY_USAGE}
        )
        include_routes(
            app,
            account_router(presentation=presentation, datasets=cell.get, writes=component_writes),
        )
        include_routes(app, component_sample_router(presentation=presentation, datasets=cell.get))
        include_routes(
            app,
            components_router(
                presentation=presentation, datasets=cell.get, legacy_frames=saved_frames
            ),
        )
        if component_writes:
            from dfo_apis.v2.component_writes import component_writes_router

            include_routes(
                app,
                component_writes_router(
                    presentation=presentation,
                    datasets=cell.get,
                    allowed_origins=origins,
                ),
            )
    include_operations(app, groups, operation_deps)
    app.state.private_prefixes = operation_prefixes(groups)
    app.state.route_groups = frozenset(groups)
    app.state.openapi_bytes = served_openapi_bytes(
        [
            (method, route.path)
            for route in app.state.offered_routes
            if isinstance(route, APIRoute)
            for method in route.methods
        ]
    )
    return app


def _dataset_store(cell: RuntimeCell) -> DatasetStore:
    """The dataset store of the runtime in `cell`.

    Raises:
        ProblemError: `service_unavailable` when no runtime is set, as when the search group
            mounts without the Datasets surface.
    """
    try:
        return cell.get().store
    except RuntimeNotStarted:
        raise ProblemError(
            "service_unavailable", detail="The dataset store is not available on this service."
        ) from None


def _edit_checks_of(cell: RuntimeCell) -> EditChecks:
    """The checks route 5 stores by (`definitions.stored_edit_checks`), over the runtime in
    `cell`, which routes 4 and 7 check every edit they offer by.

    Raises:
        ProblemError: `service_unavailable` when no runtime is set, as before the live
            runtime's startup.
    """
    try:
        runtime = cell.get()
    except RuntimeNotStarted:
        raise ProblemError(
            "service_unavailable", detail="The edit checks are not available on this service."
        ) from None
    return stored_edit_checks(runtime)


def public_read_paths(app: FastAPI) -> tuple[str, ...]:
    """The path of every `GET` route of `app`, the `/v2` app, under `/v2` or `/v/`: the reads
    any origin may make, which the composed app's CORS layer answers with
    `Access-Control-Allow-Origin: *`."""
    return tuple(
        route.path
        for route in app.state.offered_routes
        if isinstance(route, APIRoute)
        and "GET" in route.methods
        and (within_prefix(route.path, PREFIX) or route.path.startswith(CITATION_PREFIX))
    )


def request_headers(app: FastAPI, *, methods: Collection[str]) -> tuple[str, ...]:
    """The request headers a browser may send to the `/v2` operations of `app` that take one of
    `methods`: the ones the contract documents on them, and `traceparent`, which every request
    may carry."""
    operations = [
        (method, route.path)
        for route in app.state.offered_routes
        if isinstance(route, APIRoute) and within_prefix(route.path, PREFIX)
        for method in route.methods & set(methods)
    ]
    return ("traceparent", *sorted(contract_request_headers(operations)))


def _check_identity_rules() -> None:
    """Load the identity taxonomy identity version 2 reads.

    Raises:
        RuntimeError: a taxonomy file is missing, naming it.
    """
    try:
        identity_runtime.runtime_rules()
    except FileNotFoundError as exc:
        raise RuntimeError(f"the identity taxonomy file {exc.filename} is missing") from exc


_PROBLEM_BYTES = 16_384
"""The most bytes of a problem body the request line reads for its code and cause."""


class RequestLine:
    """Write one `v2_request` line for each HTTP request the `/v2` app serves, and add
    `Server-Timing` and a 401's `WWW-Authenticate` to its response.

    The line carries the matched route, method, status, the problem's code and cause, the
    resolved caller's tier, credential and key, the instance's age, the served release, the
    inline build slots in use and the waits open, the duration, the time to the first byte of
    the body, the processor time the process used meanwhile (`process_cpu_ms`, which
    `cpu_shared` says other requests' work is part of), what the route put in its state's
    `answer_fields` (route 4's model use and cache outcome), and each phase the request
    recorded (`telemetry.timings.phase`) in milliseconds: the pool's `db_pool_wait`,
    `db_connect` and `db_ping`, the job store's `pg_job`, the answer memo's `pg_memo`, the
    version reads and writes' `pg_version` and the spend ledger's `ledger`. `Server-Timing`
    holds each phase recorded before the response started and `app`, the time to the
    response's start.
    """

    def __init__(
        self,
        app: ASGIApp,
        *,
        runtime: RuntimeCell,
        release_id: Callable[[], str | None] | None = None,
    ) -> None:
        self.app = app
        self.runtime = runtime
        self.release_id = release_id
        self.started = time.monotonic()
        self._open = 0
        self._arrived = 0

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        scope.setdefault("state", {})
        started = time.perf_counter()
        cpu_started = time.process_time()
        first_byte_ms: float | None = None
        joined = self._open > 0
        self._open += 1
        self._arrived += 1
        arrived = self._arrived
        status = 500
        problem = bytearray()
        reads_problem = False

        timings = PhaseTimings()
        with collecting(timings):

            async def respond(message: Message) -> None:
                nonlocal status, reads_problem, first_byte_ms
                if message["type"] == "http.response.start":
                    status = message["status"]
                    headers = MutableHeaders(scope=message)
                    reads_problem = headers.get("content-type", "").startswith(PROBLEM_JSON)
                    if status == 401 and "www-authenticate" not in headers:
                        headers["WWW-Authenticate"] = INVALID_TOKEN_CHALLENGE
                    headers.append(
                        "Server-Timing",
                        server_timing({**timings.snapshot(), "app": _ms_since(started)}),
                    )
                elif (
                    message["type"] == "http.response.body"
                    and reads_problem
                    and len(problem) < _PROBLEM_BYTES
                ):
                    problem.extend(message.get("body", b""))
                await send(message)
                if first_byte_ms is None and message.get("body"):
                    first_byte_ms = _ms_since(started)

            try:
                await self.app(scope, receive, respond)
            finally:
                self._open -= 1
                fields = self._fields(scope, status, bytes(problem), timings.snapshot(), started)
                fields["first_byte_ms"] = first_byte_ms
                fields["process_cpu_ms"] = round((time.process_time() - cpu_started) * 1000, 1)
                fields["cpu_shared"] = joined or self._arrived != arrived
                logger.info(
                    "v2_request", extra={JSON_FIELDS_ATTR: {"event": "v2_request", **fields}}
                )

    def _fields(
        self,
        scope: Scope,
        status: int,
        problem: bytes,
        phases: dict[str, float],
        started: float,
    ) -> dict[str, object]:
        route = scope.get("route")
        fields: dict[str, object] = {
            "route": getattr(route, "path", None),
            "method": scope.get("method"),
            "status": status,
            "duration_ms": _ms_since(started),
            "instance_age_s": round(time.monotonic() - self.started),
            **{f"{phase}_ms": round(ms, 1) for phase, ms in phases.items()},
        }
        body = _problem(problem)
        fields["code"] = body.get("code")
        fields["cause"] = body.get("cause")
        caller = resolved_caller(scope.get("state") or {})
        if caller is not None:
            fields["tier"] = caller.tier.value
            fields["credential"] = caller.credential.value
            fields["caller_key"] = caller.key
        answer = (scope.get("state") or {}).get("answer_fields")
        if answer is not None:
            fields.update(answer())
        if self.release_id is not None:
            fields["release"] = self.release_id()
        try:
            runtime = self.runtime.get()
        except RuntimeNotStarted:
            return fields
        if isinstance(runtime, DatasetsRuntime):
            fields["inline_busy"] = runtime.slots.busy
            fields["open_waits"] = runtime.waits.total
        return fields


def server_timing(phases: dict[str, float]) -> str:
    """The `Server-Timing` value (W3C Server Timing) of `phases`, milliseconds by name."""
    return ", ".join(f"{phase};dur={ms:.1f}" for phase, ms in phases.items())


def _ms_since(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 1)


def _problem(body: bytes) -> dict[str, Any]:
    if not body:
        return {}
    try:
        parsed = json.loads(body)
    except ValueError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def serves_path(v2: FastAPI, path: str) -> bool:
    """Whether the composed app sends an HTTP request for `path` to `v2`, the `/v2` app: a
    path under `PREFIX`, an exact private path `v2` declares, or a path under a first-party
    operation prefix it claims (`operation_prefixes`)."""
    return (
        within_prefix(path, PREFIX)
        or path in getattr(v2.state, "private_paths", frozenset())
        or any(path.startswith(prefix) for prefix in getattr(v2.state, "private_prefixes", ()))
    )


class _Dispatch:
    """Send the HTTP requests `serves_path` names to the `/v2` app and every other scope
    onwards."""

    def __init__(self, app: ASGIApp, *, v2: FastAPI) -> None:
        self.app = app
        self.v2 = v2

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and serves_path(self.v2, scope["path"]):
            # A copy, so the `/v2` app's `scope["app"]` stays out of the outer layers' scope.
            await self.v2(dict(scope), receive, send)
        else:
            await self.app(scope, receive, send)


def mount_v2(app: FastAPI, v2: FastAPI) -> None:
    """Serve `v2` for `/v2` on `app`, and run `v2`'s lifespan inside `app`'s. Call before
    `app` serves its first request."""
    app.user_middleware.append(Middleware(_Dispatch, v2=v2))
    outer = app.router.lifespan_context

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncGenerator[None]:
        async with outer(application), AsyncExitStack() as stack:
            if RouteGroup.COMPONENTS in getattr(v2.state, "route_groups", ()):
                from dfo_apis.presentation.shares.operations import SHARES_DEPS_SLOT

                # Both apps serve the same records under the same executor and budgets.
                shares = getattr(application.state, SHARES_DEPS_SLOT.name, None)
                if shares is not None:
                    SHARES_DEPS_SLOT.set(v2, shares)
                    stack.callback(SHARES_DEPS_SLOT.clear, v2)
            await stack.enter_async_context(v2.router.lifespan_context(v2))
            yield

    app.router.lifespan_context = lifespan
