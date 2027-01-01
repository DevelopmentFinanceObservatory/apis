"""Mount the `/v2` route groups on the composed app.

`/v2` is a separate FastAPI app, so a `/v2` failure answers with a `/v2` problem. The composed app
hands it requests from the innermost layer of its middleware, so the platform's outer layers (build
commit header, HSTS, CORS, compression, request log) run on `/v2`, and runs the `/v2` lifespan
inside its own. The `/v2` app also serves the private first-party paths and prefixes it claims,
where an unserved path answers its `404 not_found`.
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
from dfo_apis.datasets.admission.classes import (
    WorkClass,
    current_classes,
    install_class_admission,
)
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
    """A `/v2` route group, mounted with the surfaces it reads (`app.v2_route_groups`)."""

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


@dataclass(frozen=True, slots=True, kw_only=True)
class OperationDeps:
    cell: RuntimeCell
    presentation: Callable[[], DatasetStore]
    legacy_frames: Callable[[], LegacyFrames | None]
    graph_deps: GraphDepsCell | None
    read_principals: Principals | None = None

    def first_party_reads(self) -> Principals:
        """Search and Graph alone have no running service, so they use standalone grants."""
        if self.read_principals is not None and not self.cell.is_set:
            return self.read_principals
        return self.principals()

    def principals(self) -> Principals:
        """Raises `ProblemError` (`service_unavailable`) when no runtime is set."""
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
    for name in names:
        if _OPERATION_GROUPS[name] in groups:
            include_routes(app, operation_router(name, deps))


def operation_prefixes(groups: Collection[RouteGroup]) -> frozenset[str]:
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
    legacy_frames: LegacyFrames | None = None,
    allowed_origins: Collection[str] = (),
    shared_class_admission: bool = False,
    api_keys: ApiKeyVerifier | None = None,
) -> FastAPI:
    """The `/v2` app serving `groups`.

    The app builds from the environment whatever is omitted. The search group raises `RuntimeError`
    without `search_deps` (also at startup when the cell is unset) or without a runtime for its edit
    checks, so no app offers edits it cannot check, and its startup raises `UnpricedModel` for a
    model the price table lacks, since its spend could not be reserved. The datasets and jobs groups
    fail at startup without a runtime, and the graph group needs `graph_deps`. With no API key
    verifier configured, every key is refused.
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
            # Reading the settings here stops the service starting with a value outside its bounds.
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
    if RouteGroup.DATASETS in groups:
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
        from dfo_apis.v2.component_writes import component_writes_router
        from dfo_apis.v2.components import SAMPLE_PATH, component_sample_router, components_router

        app.state.private_paths = frozenset(
            {SAMPLE_PATH, DELETE_ACCOUNT, MOVE_GUEST, KEY_USAGE, RESET_KEY_USAGE}
        )
        include_routes(
            app,
            account_router(
                presentation=presentation,
                datasets=cell.get,
                principals=operation_deps.principals,
            ),
        )
        include_routes(
            app,
            component_sample_router(
                presentation=presentation, principals=operation_deps.principals
            ),
        )
        include_routes(
            app,
            components_router(
                presentation=presentation, datasets=cell.get, legacy_frames=saved_frames
            ),
        )
        include_routes(
            app,
            component_writes_router(
                presentation=presentation, datasets=cell.get, allowed_origins=origins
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
    """Raises `ProblemError` (`service_unavailable`) when no runtime is set, as when the search
    group mounts without the Datasets surface.
    """
    try:
        return cell.get().store
    except RuntimeNotStarted:
        raise ProblemError(
            "service_unavailable", detail="The dataset store is not available on this service."
        ) from None


def _edit_checks_of(cell: RuntimeCell) -> EditChecks:
    """The checks route 5 stores by, which routes 4 and 7 apply to every edit they offer.

    Raises `ProblemError` (`service_unavailable`) before the live runtime's startup.
    """
    try:
        runtime = cell.get()
    except RuntimeNotStarted:
        raise ProblemError(
            "service_unavailable", detail="The edit checks are not available on this service."
        ) from None
    return stored_edit_checks(runtime)


def public_read_paths(app: FastAPI) -> tuple[str, ...]:
    """The `GET` paths under `/v2` or `/v/` that any origin may read."""
    return tuple(
        route.path
        for route in app.state.offered_routes
        if isinstance(route, APIRoute)
        and "GET" in route.methods
        and (within_prefix(route.path, PREFIX) or route.path.startswith(CITATION_PREFIX))
    )


def request_headers(app: FastAPI, *, methods: Collection[str]) -> tuple[str, ...]:
    operations = [
        (method, route.path)
        for route in app.state.offered_routes
        if isinstance(route, APIRoute) and within_prefix(route.path, PREFIX)
        for method in route.methods & set(methods)
    ]
    return ("traceparent", *sorted(contract_request_headers(operations)))


def _check_identity_rules() -> None:
    """Raise `RuntimeError` naming a missing identity taxonomy file, so such a revision never
    serves.
    """
    try:
        identity_runtime.runtime_rules()
    except FileNotFoundError as exc:
        raise RuntimeError(f"the identity taxonomy file {exc.filename} is missing") from exc


_PROBLEM_BYTES = 16_384


class RequestLine:
    """Write one `v2_request` line per `/v2` request, and add `Server-Timing` and a 401's
    `WWW-Authenticate` to its response.

    `process_cpu_ms` is the whole process's, so `cpu_shared` flags that other requests are in it.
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
            classes = current_classes()
            fields["inline_busy"] = classes.busy(WorkClass.build)
            fields["open_waits"] = classes.busy(WorkClass.wait)
        return fields


def server_timing(phases: dict[str, float]) -> str:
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
    return (
        within_prefix(path, PREFIX)
        or path in getattr(v2.state, "private_paths", frozenset())
        or any(path.startswith(prefix) for prefix in getattr(v2.state, "private_prefixes", ()))
    )


class _Dispatch:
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
    """Serve `v2` for `/v2` on `app`. Call before `app` serves its first request."""
    app.user_middleware.append(Middleware(_Dispatch, v2=v2))
    outer = app.router.lifespan_context

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncGenerator[None]:
        async with outer(application), AsyncExitStack() as stack:
            if RouteGroup.COMPONENTS in getattr(v2.state, "route_groups", ()):
                from dfo_apis.presentation.shares.operations import SHARES_DEPS_SLOT

                shares = getattr(application.state, SHARES_DEPS_SLOT.name, None)
                if shares is not None:
                    SHARES_DEPS_SLOT.set(v2, shares)
                    stack.callback(SHARES_DEPS_SLOT.clear, v2)
            await stack.enter_async_context(v2.router.lifespan_context(v2))
            yield

    app.router.lifespan_context = lifespan
