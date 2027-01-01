"""Compose the `/v2` routes and the surfaces behind them onto `dfo_data_tools.platform`.

A surface loads what the routes read and serves no route. Gated packages are imported only when
their flags enable them, which keeps optional dependencies such as `pg8000` out of engine-only
installs.
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from fastapi import FastAPI, Response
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
    from dfo_apis.datasets.execution.deps import DepsCell
    from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
    from dfo_apis.datasets.serving.operations.jobs import Job
    from dfo_apis.datasets.serving.operations.task_client import TaskClient
    from dfo_apis.graph.reads.deps import GraphDepsCell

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
    worker_surface: bool = False
    graph_cold_on_missing: bool = False
    warm_cold_fallback: bool = False
    warm_before_ready: bool = False
    public_edge: bool = False
    startup_timings: bool = False

    @field_validator(
        "datasets_surface",
        "graph_surface",
        "presentation_surface",
        "worker_surface",
        "graph_cold_on_missing",
        "warm_cold_fallback",
        "warm_before_ready",
        "startup_timings",
        mode="before",
    )
    @classmethod
    def _parse_flag(cls, value: object) -> object:
        return lenient_bool(truthy=_TRUTHY_VALUES, strip=True)(value)

    @field_validator("public_edge", mode="before")
    @classmethod
    def _parse_public_edge(cls, value: object) -> object:
        """Refuse an unknown value: read as off, a misspelt one would leave a public service
        unchecked.
        """
        if isinstance(value, str) and value.strip().lower() not in _TRUTHY_VALUES | _FALSY_VALUES:
            raise ValueError("DFO_PUBLIC_EDGE is true or false")
        return cls._parse_flag(value)


@dataclass(frozen=True, slots=True)
class DatasetsLink:
    cell: DepsCell

    def dispatch_pass(self, job: Job) -> object:
        """Dispatch the pass job a share write's settle inserted, on the Datasets task client.

        Raises:
            DepsNotStarted: The Datasets lifespan has not started.
            RuntimeError: The Datasets surface has no live store or artefact store.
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
    from dfo_apis.datasets.execution.deps import DepsCell

    return DatasetsLink(cell=DepsCell())


@dataclass(frozen=True, slots=True)
class _Shared:
    """What the gated surfaces of one app share. A `None` field is built by the Datasets surface."""

    rate_cache: RateTableCache
    datasets: DatasetsLink | None
    datasets_settings: DatasetsBuildSettings | None = None
    task_client: TaskClient | None = None
    graph_cold_on_missing: bool = False
    warm_deadline: float | None = None
    warm_before_ready: bool = False
    graph_deps: GraphDepsCell | None = None


def _datasets_factory(shared: _Shared) -> Surface:
    from dfo_apis.datasets.doors.surface import datasets_surface

    link = shared.datasets
    assert link is not None  # `datasets` is set whenever the Datasets surface mounts
    return datasets_surface(
        settings=shared.datasets_settings,
        rate_cache=shared.rate_cache,
        deps_cell=link.cell,
        task_client=shared.task_client,
    )


def _graph_factory(shared: _Shared) -> Surface:
    from dfo_apis.graph.app import graph_surface

    return graph_surface(
        warm_before_ready=shared.warm_before_ready,
        cold_on_mixer_mismatch=shared.warm_before_ready,
        cold_on_missing=shared.graph_cold_on_missing,
        deps_cell=shared.graph_deps,
        warm_deadline=shared.warm_deadline,
    )


def build_presentation_surface(
    rate_cache: RateTableCache,
    *,
    datasets: DatasetsLink | None = None,
) -> Surface:
    """Without `datasets`, a share write's pass job waits for the `recover` task. `rate_cache` is
    unused and only fits the factory signature.
    """
    from dfo_apis.presentation.app import presentation_surface

    return presentation_surface(
        dispatch_pass=datasets.dispatch_pass if datasets is not None else None,
    )


def _presentation_factory(shared: _Shared) -> Surface:
    return build_presentation_surface(
        shared.rate_cache,
        datasets=shared.datasets,
    )


@dataclass(frozen=True, slots=True)
class _GatedSurface:
    flag: str
    factory: Callable[[_Shared], Surface]


_GATED_SURFACES: tuple[_GatedSurface, ...] = (
    _GatedSurface("datasets_surface", _datasets_factory),
    _GatedSurface("graph_surface", _graph_factory),
    _GatedSurface("presentation_surface", _presentation_factory),
)


_V2_GROUP_SURFACES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("service", ()),
    ("datasets", ("datasets_surface",)),
    ("jobs", ("datasets_surface",)),
    ("search", ("datasets_surface",)),
    ("graph", ("graph_surface",)),
    ("components", ("datasets_surface", "presentation_surface")),
)
"""The order is the mount order. The search group needs Datasets to store and check definitions."""


def v2_route_groups() -> tuple[str, ...]:
    flags = _SurfaceFlags()
    return tuple(
        group
        for group, surfaces in _V2_GROUP_SURFACES
        if all(getattr(flags, surface) for surface in surfaces)
    )


def all_surfaces() -> list[Surface]:
    # Shared, so Search and the mint door do not load the same tables twice.
    rate_cache = RateTableCache()
    shared = _Shared(rate_cache=rate_cache, datasets=datasets_link())
    return [
        search_surface(rate_cache=rate_cache),
        *(gated.factory(shared) for gated in _GATED_SURFACES),
    ]


def deployed_surfaces(
    *,
    datasets_settings: DatasetsBuildSettings | None = None,
    datasets: DatasetsLink | None = None,
    search_deps: SearchDepsCell | None = None,
    graph_deps: GraphDepsCell | None = None,
    task_client: TaskClient | None = None,
) -> list[Surface]:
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
    )
    surfaces = [
        search_surface(
            rate_cache=rate_cache,
            warm_before_ready=flags.warm_before_ready,
            warm_deadline=deadline,
            # Cloud Run sets `K_SERVICE` on services only, so local runs and jobs ask no search of
            # their own.
            first_search=bool(os.environ.get("K_SERVICE")),
            deps_cell=search_deps,
        )
    ]
    surfaces.extend(
        gated.factory(shared) for gated in _GATED_SURFACES if getattr(flags, gated.flag)
    )
    return [_timed(surface) for surface in surfaces] if flags.startup_timings else surfaces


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
    return create_app(task_client=task_client)


def create_app(*, task_client: TaskClient | None = None) -> FastAPI:
    """Build the service app, or the worker app when `DFO_WORKER_SURFACE` is set."""
    started = time.monotonic()
    log_event(logger, logging.INFO, "apis_startup_begin")
    flags = _SurfaceFlags()
    if flags.worker_surface:
        from dfo_apis.datasets.doors.worker.app import build_worker_app
        from dfo_apis.datasets.execution.v2_jobs import JOB_RUNNERS
        from dfo_apis.presentation.components.component_pass import LiveComponentPass
        from dfo_apis.presentation.shares.slot_pass import LiveSlotPass

        # Added here because the Datasets worker cannot import Presentation's database code.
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
        from dfo_apis.datasets.admission.classes import install_class_admission
        from dfo_apis.datasets.admission.principals import Principals, check_first_party_callers
        from dfo_apis.datasets.runtime.config import PrincipalSettings
        from dfo_apis.v2.limits.ledger import RATE_LIMIT_HEADERS
        from dfo_apis.v2.mount import (
            RouteGroup,
            build_v2_app,
            mount_v2,
            public_read_paths,
            request_headers,
        )

        groups = v2_route_groups()
        settings: DatasetsBuildSettings | None = None
        link: DatasetsLink | None = None
        search_deps = SearchDepsCell() if "search" in groups else None
        graph_deps = None
        if flags.graph_surface:
            from dfo_apis.graph.reads.deps import GraphDepsCell

            graph_deps = GraphDepsCell()
        if flags.datasets_surface or flags.presentation_surface:
            from dfo_apis.datasets.runtime.config import DatasetsBuildSettings

            settings = DatasetsBuildSettings.from_env()
        grant_settings = settings if settings is not None else PrincipalSettings()
        # A Cloud Run service that admits no first-party caller would refuse its own website and
        # `ai`.
        if os.environ.get("K_SERVICE"):
            check_first_party_callers(grant_settings, needed_by="The API service")
        if flags.public_edge:
            from dfo_apis.public_edge import check_settings
            from dfo_data_tools.platform.runtime.config import CallerSettings

            edge_caller = settings.caller if settings is not None else CallerSettings.from_env()
            check_settings(principals=grant_settings, caller=edge_caller)
        if flags.datasets_surface:
            link = datasets_link()
        v2 = build_v2_app(
            [RouteGroup(group) for group in groups],
            datasets_deps=link.cell if link is not None else None,
            search_deps=search_deps,
            read_principals=Principals.resolve(settings=grant_settings)
            if "search" in groups or "graph" in groups
            else None,
            graph_deps=graph_deps,
            allowed_origins=parse_cors_origins(),
            shared_class_admission=True,
        )
        v2_headers = (*RATE_LIMIT_HEADERS, "Retry-After")
        cors_methods = ("GET", "POST", "OPTIONS")
        cors_headers = ("Content-Type", CLIENT_HEADER)
        # An owner's reads name the visitor by token from any origin.
        read_headers = request_headers(v2, methods=("GET",))
        if "components" in groups:
            from dfo_apis.presentation.wire.headers import WRITE_TOKEN_HEADER

            cors_methods = (*cors_methods, "PATCH", "DELETE")
            cors_headers = (*cors_headers, "Authorization", WRITE_TOKEN_HEADER)
            read_headers = ("Authorization", *read_headers)
        cors_headers = (*cors_headers, *request_headers(v2, methods=cors_methods))
        if "components" in groups:
            v2_headers = (*v2_headers, "ETag", "Location")
        app = platform_create_app(
            deployed_surfaces(
                datasets_settings=settings,
                datasets=link,
                search_deps=search_deps,
                graph_deps=graph_deps,
                task_client=task_client,
            ),
            caller_settings=settings.caller if settings is not None else None,
            cors_origins=parse_cors_origins(),
            cors_methods=cors_methods,
            cors_headers=cors_headers,
            # The CORS layer runs outside `/v2`: browser scripts on any origin may read the rate and
            # wait headers.
            cors_expose_headers=(*CORS_EXPOSE_HEADERS, *v2_headers),
            public_paths=public_read_paths(v2),
            public_read_headers=read_headers,
            title="DFO APIs",
            version="1.0",
        )
        if flags.public_edge:
            from dfo_apis.public_edge import RequireServiceAccount

            app.add_middleware(
                RequireServiceAccount,
                principals=Principals.resolve(settings=grant_settings, record_reads=True),
                caller=edge_caller,
            )
        if grant_settings.service_token_audience:
            from dfo_apis.datasets.admission.principals import (
                ObserveServiceAccount,
                service_account_unavailable_response,
            )
            from dfo_apis.v2.mount import serves_path
            from dfo_apis.v2.problems import problem_response

            def service_account_unavailable(path: str, detail: str) -> Response:
                if serves_path(v2, path):
                    return problem_response("service_unavailable", detail=detail)
                return service_account_unavailable_response(detail)

            app.add_middleware(
                ObserveServiceAccount,
                principals=Principals.resolve(settings=grant_settings),
                unavailable=service_account_unavailable,
            )
        mount_v2(app, v2)
        install_class_admission(app)
        install_serving_refresh(app)
        if graph_deps is not None and "search" in groups:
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
