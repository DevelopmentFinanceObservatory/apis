"""Mount the `/v2` route groups on the composed app.

`/v2` is a separate FastAPI app with the `/v2` problem handlers (`dfo_apis.v2.problems`), so a
`/v2` failure answers with a `/v2` problem and never with v1's envelope. `mount_v2` routes
every HTTP request whose path is `/v2` or under it to that app from the innermost layer of the
composed app's middleware, so the platform's outer layers (the build commit in `x-dfo-commit`,
HSTS, CORS, compression and the request log) run on `/v2` as they do on v1, and enters the
`/v2` app's lifespan inside the composed app's.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator, Callable, Collection
from contextlib import asynccontextmanager
from enum import StrEnum

from fastapi import FastAPI
from starlette.middleware import Middleware
from starlette.types import ASGIApp, Receive, Scope, Send

from dfo_apis.v2.datasets import datasets_router
from dfo_apis.v2.jobs import jobs_router
from dfo_apis.v2.problems import include_routes, install_problem_handlers
from dfo_apis.v2.service import ServedRelease, service_router
from dfo_data_tools.platform.web.app import within_prefix

PREFIX = "/v2"


class RouteGroup(StrEnum):
    """A `/v2` route group. Each group has one mount setting."""

    SERVICE = "service"
    DATASETS = "datasets"
    JOBS = "jobs"


def build_v2_app(
    groups: Collection[RouteGroup], *, release_id: Callable[[], str | None] | None = None
) -> FastAPI:
    """The `/v2` app serving `groups`.

    `release_id` returns the id of the graph release the process serves. When it is omitted
    and the service group mounts, the app acquires the process's release service for its
    lifespan and reads the id from it.
    """
    served: ServedRelease | None = None
    if RouteGroup.SERVICE in groups and release_id is None:
        served = ServedRelease()
        release_id = served.release_id
    app = FastAPI(
        openapi_url=None,
        docs_url=None,
        redoc_url=None,
        lifespan=served.lifespan if served is not None else None,
    )
    install_problem_handlers(app)
    if RouteGroup.SERVICE in groups:
        assert release_id is not None  # set above whenever the service group mounts
        include_routes(app, service_router(release_id=release_id))
    if RouteGroup.DATASETS in groups:
        include_routes(app, datasets_router())
    if RouteGroup.JOBS in groups:
        include_routes(app, jobs_router())
    app.state.route_groups = frozenset(groups)
    return app


class _Dispatch:
    """Send HTTP requests under `PREFIX` to the `/v2` app and every other scope onwards."""

    def __init__(self, app: ASGIApp, *, v2: ASGIApp) -> None:
        self.app = app
        self.v2 = v2

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and within_prefix(scope["path"], PREFIX):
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
        async with outer(application), v2.router.lifespan_context(v2):
            yield

    app.router.lifespan_context = lifespan
