"""Compose the API surfaces onto `dfo_data_tools.platform`.

Search always mounts. `DFO_DATASETS_SURFACE`, `DFO_GRAPH_SURFACE`,
`DFO_PRESENTATION_SURFACE`, and `DFO_SKILLS_SURFACE` gate the other surfaces.
`DFO_V2_MOUNT_SERVICE`, `DFO_V2_MOUNT_DATASETS`, `DFO_V2_MOUNT_JOBS` and `DFO_V2_MOUNT_SEARCH` mount one `/v2` route group apiece (`dfo_apis.v2`). With all four off, `/v2` is not served. The
search group reads the `SearchDeps` the Search surface's lifespan sets in a `SearchDepsCell`.
`build_presentation_surface` builds the Presentation surface for any app that composes it.
Datasets requires `DATASET_STORE_RUNTIME_DB_USER` and Graph requires
`GRAPH_DCP_BASE_URL`. Presentation requires its runtime database user and
the datasets runtime user. Skills uses Search's shared graph index.
Gated packages load only when their flags enable them, keeping optional dependencies such
as the Datasets `pg8000` driver out of engine-only installs.

When Datasets and Presentation both mount, they share a `DatasetsLink`: the Datasets dependency
cell, so a live share slot checks for newer data through Datasets' frame refresh and analysis
runner in process (`dfo_apis.presentation.reads.newest_frames`), and the analysis keys the process is
computing, so a slot check and `POST /api/datasets/analysis` of one key compute it once.

`all_surfaces()` includes every surface for platform conformance tests.
`deployed_surfaces()` returns live mounts. `DFO_WORKER_SURFACE` bypasses
this composition and serves the worker's `/internal/` route from a separate
ASGI app. The API app serves `GET /internal/refresh` beside its surfaces
(`dfo_apis.serving_refresh`).
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

from fastapi import FastAPI, Request, Response
from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from dfo_apis.serving_refresh import install_serving_refresh
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from dfo_data_tools.platform.runtime.config import parse_cors_origins
from dfo_data_tools.platform.runtime.flags import lenient_bool
from dfo_data_tools.platform.telemetry.cloud_logging import log_event
from dfo_data_tools.platform.web.app import CORS_EXPOSE_HEADERS, Surface
from dfo_data_tools.platform.web.app import create_app as platform_create_app
from dfo_data_tools.platform.wire.caller import CLIENT_HEADER
from search.engine.app import search_surface
from search.engine.deps import SearchDepsCell

if TYPE_CHECKING:
    from dfo_apis.datasets.analysis.runner.runtime import RunningAnalyses
    from dfo_apis.datasets.execution.deps import DepsCell
    from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
    from dfo_apis.datasets.serving.operations.jobs import Job
    from dfo_apis.datasets.serving.operations.task_client import TaskClient
    from dfo_apis.graph.reads.deps import GraphDepsCell
    from dfo_apis.stores.specs.issued import IdentityVersion

logger = logging.getLogger(__name__)

_TRUTHY_VALUES = frozenset({"1", "true"})
_FALSY_VALUES = frozenset({"", "0", "false"})


class _SurfaceFlags(BaseSettings):
    """Read mount flags on each call. Only `1` and `true` enable a flag, ignoring case
    and surrounding whitespace. Unset and unrecognised values are false, except that an
    unrecognised `public_edge` is refused. The worker flag selects a separate ASGI app for its
    `/internal/` route, outside the platform `Surface` prefix.
    """

    model_config = SettingsConfigDict(env_prefix="DFO_")

    datasets_surface: bool = False
    graph_surface: bool = False
    presentation_surface: bool = False
    skills_surface: bool = False
    worker_surface: bool = False
    graph_cold_on_missing: bool = False
    warm_cold_fallback: bool = False
    warm_before_ready: bool = False
    public_edge: bool = False
    startup_timings: bool = False
    v2_mount_service: bool = False
    v2_mount_datasets: bool = False
    v2_mount_jobs: bool = False
    v2_mount_search: bool = False
    v2_mount_graph: bool = False
    v2_mount_components: bool = False
    admission: Literal["modules", "classes"] = "modules"

    @field_validator(
        "datasets_surface",
        "graph_surface",
        "presentation_surface",
        "skills_surface",
        "worker_surface",
        "graph_cold_on_missing",
        "warm_cold_fallback",
        "warm_before_ready",
        "startup_timings",
        "v2_mount_service",
        "v2_mount_datasets",
        "v2_mount_jobs",
        "v2_mount_search",
        "v2_mount_graph",
        "v2_mount_components",
        mode="before",
    )
    @classmethod
    def _parse_flag(cls, value: object) -> object:
        return lenient_bool(truthy=_TRUTHY_VALUES, strip=True)(value)

    @field_validator("public_edge", mode="before")
    @classmethod
    def _parse_public_edge(cls, value: object) -> object:
        """Refuse a value that is neither on nor off. Read as off, a misspelt one would leave a
        service that anyone can reach without its checks."""
        if isinstance(value, str) and value.strip().lower() not in _TRUTHY_VALUES | _FALSY_VALUES:
            raise ValueError("DFO_PUBLIC_EDGE is true or false")
        return cls._parse_flag(value)


@dataclass(frozen=True, slots=True)
class DatasetsLink:
    """What a mounted Datasets surface shares with Presentation's live share slots: its
    dependency cell, and the analysis keys the process is computing."""

    cell: DepsCell
    running_analyses: RunningAnalyses | None

    def dispatch_pass(self, job: Job) -> object:
        """Create the task of the pass job `job` a share write's settle inserted, on the
        Datasets surface's task client, and record it through its store
        (`dispatch.dispatch_job_if_due`). Returns the job as it now stands.

        Raises:
            DepsNotStarted: The Datasets surface's lifespan has not started.
            RuntimeError: The Datasets surface does not keep v2 versions (`DFO_V2_KEEPING`
                was off at its start).
        """
        from dfo_apis.datasets.serving.operations.dispatch import dispatch_job_if_due
        from dfo_apis.datasets.serving.operations.jobs import LiveJobStore

        deps = self.cell.bundle()
        if deps.keeping is None:
            raise RuntimeError("the Datasets surface keeps no v2 version")
        return dispatch_job_if_due(
            job,
            job_store=LiveJobStore(store=deps.keeping.store, settings=deps.settings),
            task_client=deps.task_client,
        )


def datasets_link() -> DatasetsLink:
    """A new `DatasetsLink`, for one app's Datasets surface and the Presentation surface beside
    it."""
    from dfo_apis.datasets.analysis.runner.runtime import RunningAnalyses
    from dfo_apis.datasets.execution.deps import DepsCell

    return DatasetsLink(cell=DepsCell(), running_analyses=RunningAnalyses())


@dataclass(frozen=True, slots=True)
class _Shared:
    """What the gated surfaces of one app share: Search's rate cache, and the `DatasetsLink`
    when the Datasets surface mounts. `datasets_settings` is the Datasets surface's settings
    when the app reads them first, `None` to have the surface read them. `task_client` is the
    Datasets surface's, `None` to have the surface build the live one."""

    rate_cache: RateTableCache
    datasets: DatasetsLink | None
    datasets_settings: DatasetsBuildSettings | None = None
    task_client: TaskClient | None = None
    graph_cold_on_missing: bool = False
    warm_deadline: float | None = None
    warm_before_ready: bool = False
    graph_deps: GraphDepsCell | None = None
    with_doors: bool = True
    stored_shares: bool = False


def _datasets_factory(shared: _Shared) -> Surface:
    from dfo_apis.datasets.doors.surface import datasets_surface

    link = shared.datasets
    assert link is not None  # `datasets` is set whenever the Datasets surface mounts
    return datasets_surface(
        with_doors=shared.with_doors,
        settings=shared.datasets_settings,
        rate_cache=shared.rate_cache,
        deps_cell=link.cell,
        running_analyses=link.running_analyses,
        task_client=shared.task_client,
    )


def _graph_factory(shared: _Shared) -> Surface:
    from dfo_apis.graph.app import graph_surface

    return graph_surface(
        with_doors=shared.with_doors,
        warm_before_ready=shared.warm_before_ready,
        cold_on_mixer_mismatch=shared.warm_before_ready,
        cold_on_missing=shared.graph_cold_on_missing,
        deps_cell=shared.graph_deps,
        warm_deadline=shared.warm_deadline,
    )


def build_presentation_surface(
    rate_cache: RateTableCache,
    *,
    with_doors: bool = True,
    stored_shares: bool = False,
    datasets: DatasetsLink | None = None,
    settings: DatasetsBuildSettings | None = None,
) -> Surface:
    """Build the Presentation surface `create_app` mounts under `DFO_PRESENTATION_SURFACE`,
    with its render routes admitting the Datasets live-refresh principal and its share import
    route the share import principal, both from the environment.
    `datasets` is the mounted Datasets surface's link, which live share slots check for newer
    data through, and which dispatches the pass job a share write's settle inserts
    (`DatasetsLink.dispatch_pass`). Without one they serve their cards' frames as stale, and
    such a pass job waits for the `recover` task.
    Presentation reads no rate tables, so `rate_cache` is taken only to fit the gated-surface
    factory signature."""
    from dfo_apis.datasets.admission.live_refresh import LiveRefreshPrincipal
    from dfo_apis.datasets.admission.principals import Principals
    from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
    from dfo_apis.presentation.app import presentation_surface
    from dfo_apis.presentation.config import PRESENTATION_COMPONENTS_TIMEOUT_SECONDS

    newest = None
    if (with_doors or stored_shares) and datasets is not None:
        from dfo_apis.presentation.reads.newest_frames import DatasetsNewestFrames

        assert datasets.running_analyses is not None
        # Reserve half the share request for drawing the card.
        newest = DatasetsNewestFrames(
            datasets.cell,
            running=datasets.running_analyses,
            budget_seconds=PRESENTATION_COMPONENTS_TIMEOUT_SECONDS / 2,
        )

    # The render routes admit the principal the Datasets frame refresh admits, read from the
    # same settings, whether or not the Datasets surface is mounted.
    settings = settings or DatasetsBuildSettings.from_env()
    return presentation_surface(
        stored_shares=stored_shares,
        with_doors=with_doors,
        live_refresh=LiveRefreshPrincipal.resolve(settings=settings),
        principals=Principals.resolve(settings=settings),
        newest_frames=newest,
        dispatch_pass=datasets.dispatch_pass if datasets is not None else None,
    )


def _presentation_factory(shared: _Shared) -> Surface:
    return build_presentation_surface(
        shared.rate_cache,
        stored_shares=shared.stored_shares,
        datasets=shared.datasets,
        settings=shared.datasets_settings,
        with_doors=shared.with_doors,
    )


def _skills_factory() -> Surface:
    from dfo_apis.skills.app import skills_surface

    return skills_surface()


@dataclass(frozen=True, slots=True)
class _GatedSurface:
    """Map a `_SurfaceFlags` field to a lazily imported surface factory."""

    flag: str
    factory: Callable[[_Shared], Surface]


_GATED_SURFACES: tuple[_GatedSurface, ...] = (
    _GatedSurface("datasets_surface", _datasets_factory),
    _GatedSurface("graph_surface", _graph_factory),
    _GatedSurface("presentation_surface", _presentation_factory),
)


_V2_GROUP_FLAGS: tuple[tuple[str, str], ...] = (
    ("v2_mount_service", "service"),
    ("v2_mount_datasets", "datasets"),
    ("v2_mount_jobs", "jobs"),
    ("v2_mount_search", "search"),
    ("v2_mount_graph", "graph"),
    ("v2_mount_components", "components"),
)


def v2_route_groups() -> tuple[str, ...]:
    """The `/v2` route groups (`dfo_apis.v2.mount.RouteGroup` values) whose mount settings are
    on, in mount order."""
    flags = _SurfaceFlags()
    return tuple(group for flag, group in _V2_GROUP_FLAGS if getattr(flags, flag))


def question_version() -> IdentityVersion:
    """The identity version new questions are answered at: 2 once `/v2` search is mounted and
    takes them (`DFO_V2_MOUNT_SEARCH` and `DFO_V2_IDENTITY`), and `spec1` while `/api` does."""
    from dfo_apis.stores.specs.runtime import opens_new_definitions

    return 2 if "search" in v2_route_groups() and opens_new_definitions() else "spec1"


def all_surfaces() -> list[Surface]:
    """Build every surface for platform conformance tests, regardless of deployment flags."""
    # One process-wide RateTableCache, shared by Search and the Datasets
    # surface's mint door below, so neither loads the same tables twice.
    rate_cache = RateTableCache()
    shared = _Shared(rate_cache=rate_cache, datasets=datasets_link())
    return [
        search_surface(rate_cache=rate_cache),
        *(gated.factory(shared) for gated in _GATED_SURFACES),
        _skills_factory(),
    ]


def deployed_surfaces(
    *,
    with_doors: bool = True,
    datasets_settings: DatasetsBuildSettings | None = None,
    datasets: DatasetsLink | None = None,
    search_deps: SearchDepsCell | None = None,
    graph_deps: GraphDepsCell | None = None,
    task_client: TaskClient | None = None,
) -> list[Surface]:
    """Return enabled surfaces in mount order for `create_app()` to compose. The Datasets
    surface runs under `datasets_settings`, read from the environment when omitted, and shares
    `datasets`, a new link when omitted. The Search surface's lifespan fills `search_deps`.
    `task_client` replaces the Datasets surface's live one."""
    rate_cache = RateTableCache()
    flags = _SurfaceFlags()
    # Reserve the last minute of the startup probe for provisioning and required surfaces.
    deadline = time.monotonic() + 180.0 if flags.warm_cold_fallback else None
    shared = _Shared(
        rate_cache=rate_cache,
        datasets=(datasets or datasets_link()) if flags.datasets_surface else None,
        datasets_settings=datasets_settings,
        task_client=task_client,
        warm_before_ready=flags.warm_before_ready,
        graph_cold_on_missing=flags.graph_cold_on_missing,
        warm_deadline=deadline,
        graph_deps=graph_deps,
        stored_shares=flags.v2_mount_components,
        with_doors=with_doors,
    )
    surfaces = [
        search_surface(
            with_doors=with_doors,
            rate_cache=rate_cache,
            warm_before_ready=flags.warm_before_ready,
            warm_deadline=deadline,
            first_search_version=question_version(),
            # Cloud Run sets `K_SERVICE` on every service. Local runs, the gates and Cloud Run
            # jobs have none, so they ask no search of their own.
            first_search=bool(os.environ.get("K_SERVICE")),
            stated_scope_admits=(
                _publish_admits(datasets_settings) if flags.v2_mount_search else None
            ),
            deps_cell=search_deps,
        )
    ]
    surfaces.extend(
        gated.factory(shared) for gated in _GATED_SURFACES if getattr(flags, gated.flag)
    )
    # Search owns the guide index. The separate Skills router serves only v1.
    if with_doors and flags.skills_surface:
        surfaces.append(_skills_factory())
    return [_timed(surface) for surface in surfaces] if flags.startup_timings else surfaces


def _publish_admits(settings: DatasetsBuildSettings | None) -> Callable[[Request], bool]:
    """Whether a request has the Datasets principal that grants `publish`, the one `ai`
    sends, read from `settings` or the environment."""
    from dfo_apis.datasets.admission.principals import Grant, Principals
    from dfo_apis.datasets.runtime.config import DatasetsBuildSettings

    principals = Principals.resolve(settings=settings or DatasetsBuildSettings.from_env())
    return lambda request: Grant.publish in principals.parse(request).grants


def _timed(surface: Surface) -> Surface:
    """Time entry only, keeping each surface's cleanup on the platform exit stack."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        assert surface.lifespan is not None
        started = time.monotonic()
        async with surface.lifespan(app):
            log_event(
                logger,
                logging.INFO,
                "apis_surface_started",
                surface=surface.name,
                duration_ms=round((time.monotonic() - started) * 1000),
            )
            yield

    return replace(surface, lifespan=lifespan) if surface.lifespan is not None else surface


def _install_readiness(app: FastAPI) -> None:
    """Admit probes only inside the fully entered platform lifespan."""
    platform_lifespan = app.router.lifespan_context
    ready = False

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncGenerator[None]:
        nonlocal ready
        async with platform_lifespan(application):
            ready = True
            try:
                yield
            finally:
                ready = False

    app.router.lifespan_context = lifespan

    @app.get("/readyz", include_in_schema=False)
    async def readiness() -> Response:
        return Response(status_code=200 if ready else 503, headers={"Cache-Control": "no-store"})


def create_v2_app(*, task_client: TaskClient | None = None) -> FastAPI:
    """Zero-argument server factory for an image built without the public v1 packages.
    `task_client` is `create_app`'s."""
    return create_app(with_doors=False, task_client=task_client)


def create_app(*, with_doors: bool = True, task_client: TaskClient | None = None) -> FastAPI:
    """Build the service app. `DFO_WORKER_SURFACE` selects the separate worker app with
    `POST /internal/datasets/operations/{operation_id}/run` and its Presentation pass runners
    for v1 slots and v2 components. Enabled API surfaces
    share the platform's RFC 9457 envelope, code registry, and trace id, and the API app serves
    `GET /internal/refresh` (`install_serving_refresh`). When Datasets mounts,
    the platform names each request's delivery identity under the caller settings the Datasets
    surface resolves callers under, read once. The service app refuses to build with a
    setting that does nothing (`dfo_apis.v2.runtime.refuse_idle_settings`). `task_client`
    replaces the live one the Datasets surface creates tasks with, and that surface then sweeps
    no move facts at startup.

    Logs `apis_startup_begin` as the process starts building the app and `apis_app_built`
    with the build's duration. The surfaces' startup loads take most of that time.
    """
    started = time.monotonic()
    log_event(logger, logging.INFO, "apis_startup_begin")
    flags = _SurfaceFlags()
    if flags.worker_surface:
        from dfo_apis.datasets.doors.worker.app import build_worker_app
        from dfo_apis.datasets.execution.v2_jobs import JOB_RUNNERS
        from dfo_apis.presentation.components.component_pass import LiveComponentPass
        from dfo_apis.presentation.shares.slot_pass import LiveSlotPass

        # The slot pass draws cards and writes slot checks in Presentation's database, which
        # the Datasets worker cannot import, so the composed app adds its entry point.
        slot_pass = LiveSlotPass()
        component_pass = LiveComponentPass()

        def close_passes() -> None:
            try:
                slot_pass.close()
            finally:
                component_pass.close()

        app = build_worker_app(
            job_runners={**JOB_RUNNERS, "pass": slot_pass, "component_pass": component_pass},
            on_close=close_passes,
        )
    else:
        from dfo_apis.v2.runtime import refuse_idle_settings

        groups = v2_route_groups()
        refuse_idle_settings(components_mounted="components" in groups)
        component_writes = False
        if "components" in groups:
            from dfo_apis.stores.database.component_live import ComponentWriteSettings

            component_writes = ComponentWriteSettings().v2_component_writes
        settings: DatasetsBuildSettings | None = None
        link: DatasetsLink | None = None
        search_deps = SearchDepsCell() if "search" in groups else None
        graph_deps = None
        if "graph" in groups and flags.graph_surface:
            from dfo_apis.graph.reads.deps import GraphDepsCell

            graph_deps = GraphDepsCell()
        if flags.datasets_surface or flags.presentation_surface or flags.v2_mount_search:
            from dfo_apis.datasets.runtime.config import DatasetsBuildSettings

            settings = DatasetsBuildSettings.from_env()
        grant_settings = settings
        if grant_settings is None and flags.v2_mount_graph:
            from dfo_apis.datasets.runtime.config import PrincipalSettings

            grant_settings = PrincipalSettings()
        if flags.public_edge:
            from dfo_apis.public_edge import check_settings
            from dfo_data_tools.platform.runtime.config import CallerSettings

            edge_caller = settings.caller if settings is not None else CallerSettings.from_env()
            check_settings(principals=grant_settings, caller=edge_caller)
        if flags.datasets_surface:
            link = datasets_link()
        v2: FastAPI | None = None
        v2_reads: tuple[str, ...] = ()
        v2_headers: tuple[str, ...] = ()
        cors_methods = ("GET", "POST", "OPTIONS")
        cors_headers = ("Content-Type", CLIENT_HEADER)
        # Owner reads still need a visitor token while writes are frozen.
        read_headers = ("Authorization",) if "components" in groups else ()
        if component_writes:
            cors_methods = (*cors_methods, "PATCH", "DELETE")
            cors_headers = (*cors_headers, "Authorization")
        if groups:
            from dfo_apis.datasets.admission.principals import Principals
            from dfo_apis.v2.limits.ledger import RATE_LIMIT_HEADERS
            from dfo_apis.v2.mount import (
                RouteGroup,
                build_v2_app,
                public_read_paths,
                request_headers,
            )

            # The datasets and jobs groups read the Datasets surface's `Deps`, the search group
            # Search's `SearchDeps`, and every `Origin` check reads the `DFO_CORS_ORIGINS`
            # allow-list.
            v2 = build_v2_app(
                [RouteGroup(group) for group in groups],
                datasets_deps=link.cell if link is not None else None,
                component_writes=component_writes,
                search_deps=search_deps,
                read_principals=Principals.resolve(settings=grant_settings)
                if (flags.v2_mount_search or flags.v2_mount_graph) and grant_settings is not None
                else None,
                graph_deps=graph_deps,
                allowed_origins=parse_cors_origins(),
                shared_class_admission=True,
            )
            # The platform's CORS layer runs outside `/v2`: every `/v2` read, the service and
            # OpenAPI documents included, allows any origin, and browser scripts read the
            # `/v2` rate headers and the wait a refusal states.
            v2_reads, v2_headers = public_read_paths(v2), (*RATE_LIMIT_HEADERS, "Retry-After")
            read_headers = (*read_headers, *request_headers(v2, methods=("GET",)))
            cors_headers = (*cors_headers, *request_headers(v2, methods=cors_methods))
        if component_writes:
            v2_headers = (*v2_headers, "ETag", "Location")
        app = platform_create_app(
            deployed_surfaces(
                with_doors=with_doors,
                datasets_settings=settings,
                datasets=link,
                search_deps=search_deps,
                graph_deps=graph_deps,
                task_client=task_client,
            ),
            caller_settings=settings.caller if settings is not None else None,
            # One `DFO_CORS_ORIGINS` allowlist applies to every mounted surface.
            cors_origins=parse_cors_origins(),
            cors_methods=cors_methods,
            cors_headers=cors_headers,
            cors_expose_headers=(*CORS_EXPOSE_HEADERS, *v2_headers),
            public_paths=v2_reads,
            public_read_headers=read_headers,
            title="DFO APIs",
            version="1.0",
        )
        if flags.public_edge:
            from dfo_apis.datasets.admission.principals import Principals
            from dfo_apis.public_edge import RequireServiceAccount

            assert grant_settings is not None  # refused above without the settings it needs
            app.add_middleware(
                RequireServiceAccount,
                principals=Principals.resolve(settings=grant_settings, record_reads=True),
                caller=edge_caller,
            )
        if grant_settings is not None and grant_settings.service_token_audience:
            from dfo_apis.datasets.admission.principals import (
                ObserveServiceAccount,
                Principals,
                service_account_unavailable_response,
            )
            from dfo_apis.v2.mount import serves_path
            from dfo_apis.v2.problems import problem_response

            def service_account_unavailable(path: str, detail: str) -> Response:
                if v2 is not None and serves_path(v2, path):
                    return problem_response("service_unavailable", detail=detail)
                return service_account_unavailable_response(detail)

            app.add_middleware(
                ObserveServiceAccount,
                principals=Principals.resolve(settings=grant_settings),
                unavailable=service_account_unavailable,
            )
        if v2 is not None:
            from dfo_apis.v2.mount import mount_v2

            mount_v2(app, v2)
        if flags.admission == "classes":
            from dfo_apis.datasets.admission.classes import install_class_admission

            install_class_admission(app)
        install_serving_refresh(app)
        if graph_deps is not None and flags.v2_mount_service and flags.v2_mount_search:
            from dfo_apis.readiness import install_readiness_probes

            install_readiness_probes(app, graph_deps)
        if flags.warm_before_ready:
            _install_readiness(app)
        if flags.public_edge:
            from dfo_apis.public_edge import install_client_address

            install_client_address(app)
    log_event(
        logger,
        logging.INFO,
        "apis_app_built",
        duration_ms=round((time.monotonic() - started) * 1000),
    )
    return app
