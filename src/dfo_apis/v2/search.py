"""The search route group, mounted by `DFO_V2_MOUNT_SEARCH`.

The group's routes read Search's dependencies from the `SearchDepsCell` the Search surface's
lifespan fills, and bind each request through `bound_search_deps`: the surface's request scope,
a fresh generation stamp, and the same `SearchDeps` the v1 Search routes read.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import APIRouter

from dfo_apis.v2.problems import ProblemError
from search.engine.deps import SearchDeps, SearchDepsCell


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


def search_router(cell: SearchDepsCell) -> APIRouter:
    """The search group's routes, reading Search's dependencies from `cell`. The group declares
    no route yet."""
    return APIRouter()
