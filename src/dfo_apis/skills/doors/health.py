"""Health check door for `GET /api/skills/healthz`."""

from __future__ import annotations

from fastapi import APIRouter

from dfo_apis.skills.version import SKILLS_CAPABILITY_VERSION
from dfo_data_tools.platform.web.doors import DoorContribution
from dfo_data_tools.platform.wire.health import HealthResponse, health_response
from dfo_data_tools.platform.wire.problem import ProblemSpec


def classify_health_exception(_exc: BaseException) -> ProblemSpec | None:
    return None


async def get_health() -> HealthResponse:
    return health_response(capability_version=SKILLS_CAPABILITY_VERSION)


def build_health_door() -> DoorContribution:
    router = APIRouter()
    router.add_api_route(
        "/api/skills/healthz", get_health, methods=["GET"], response_model=HealthResponse
    )
    return DoorContribution(router=router, classify=classify_health_exception)
