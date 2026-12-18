"""The search route group, mounted by `DFO_V2_MOUNT_SEARCH`.

The group's routes read Search's dependencies from the `SearchDepsCell` the Search surface's
lifespan fills. They bind every request through `bound_search_deps`: the surface's request scope,
a fresh generation stamp, and the same `SearchDeps` the v1 Search routes read. The group serves
route 4, `POST /v2/search/resolve`, and route 7, `GET /v2/datasets/{id}/options`, both admitted
by the one `Admission` of route 4's services.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

from fastapi import APIRouter

from dfo_apis.stores.database.store import DatasetStore
from dfo_apis.v2.problems import ProblemError
from search.engine.deps import SearchDeps, SearchDepsCell

if TYPE_CHECKING:
    # Route 4 imports `bound_search_deps` from this module.
    from dfo_apis.v2.answer.route import AnswerServices
    from dfo_apis.v2.edit_checks import EditChecks


@asynccontextmanager
async def bound_search_deps(cell: SearchDepsCell) -> AsyncGenerator[SearchDeps]:
    """Bind one `/v2` request to Search's dependencies (`SearchDepsCell.bound`).

    Raises:
        ProblemError: `service_unavailable` when the Search surface's lifespan has not set the
            cell, or has exited.
    """
    if not cell.is_set:
        raise ProblemError(
            "service_unavailable", detail="Search is starting or stopping. Retry shortly."
        )
    async with cell.bound() as deps:
        yield deps


def search_router(
    cell: SearchDepsCell,
    *,
    store: Callable[[], DatasetStore],
    checks: Callable[[], EditChecks],
    answers: AnswerServices | None = None,
    allowed_origins: frozenset[str] = frozenset(),
) -> APIRouter:
    """The search group's routes, reading Search's dependencies from `cell`: route 4
    (`dfo_apis.v2.answer.route`) and route 7 (`dfo_apis.v2.options`). `store` returns the
    dataset store a `base` body's and an options read's stored definition is read from.
    `answers` is what route 4 reads besides them and the admission both routes take, its
    callers read from the environment when omitted. `allowed_origins` is the first-party
    allow-list route 4's `Origin` check reads. `checks` returns the checks route 5 stores by,
    which both routes check every edit they offer by, unless `answers.checks` names others."""
    from dfo_apis.v2.answer.route import AnswerCallers, AnswerServices, answer_router
    from dfo_apis.v2.options import options_router

    services = answers or AnswerServices(callers=AnswerCallers.from_env())
    checks = services.checks or checks
    router = APIRouter()
    router.include_router(
        answer_router(cell, services, store=store, checks=checks, allowed_origins=allowed_origins)
    )
    router.include_router(
        options_router(cell, store=store, checks=checks, admission=services.admission)
    )
    return router
