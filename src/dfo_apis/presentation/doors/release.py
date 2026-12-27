"""The release door serves the pinned catalogue's schemas, member types, constraint IDs,
retry modes, and chart limits. Clients resolve the envelope schema's component `$ref`s against
`component_schemas`.

The route is read-only and uses the in-memory release loaded at startup.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import cast

from fastapi import APIRouter, FastAPI
from fastapi.responses import JSONResponse

from dfo_apis.presentation.doors.models import ReleaseDocumentResponse
from dfo_apis.presentation.reads.release import release_document
from dfo_data_tools.assembler.catalogue import BakedReleaseRegistry
from dfo_data_tools.assembler.core.ports import ReleaseRegistry
from dfo_data_tools.platform.web.doors import DoorContribution
from dfo_data_tools.platform.wire.problem import ProblemSpec

__all__ = ["build_release_door", "classify_release_exception", "release_document"]


def classify_release_exception(_exc: BaseException) -> ProblemSpec | None:
    """Defer every exception to the next classifier."""
    return None


@dataclass
class ReleaseDeps:
    release_registry: ReleaseRegistry


def build_release_door(*, release_registry: ReleaseRegistry | None = None) -> DoorContribution:
    """Load and verify a baked release in this door's lifespan when no registry is injected.
    The surface passes its already-resolved registry.
    """
    deps = ReleaseDeps(release_registry=cast(ReleaseRegistry, release_registry))

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if release_registry is None:
            deps.release_registry = BakedReleaseRegistry()
        yield

    router = APIRouter()

    @router.get("/api/presentation/release", responses={200: {"model": ReleaseDocumentResponse}})
    async def get_release() -> JSONResponse:
        return JSONResponse(release_document(deps.release_registry.pinned()))

    return DoorContribution(router=router, classify=classify_release_exception, lifespan=lifespan)
