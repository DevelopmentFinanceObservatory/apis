"""List door for `GET /api/skills`.

It serves skills and warnings from the shared index, ordered by skill id so unchanged
content keeps the same ETag. A warning naming no served skill, such as one for a skill left
out of the catalogue, joins the corpus warnings. `Cache-Control`
uses the seconds until the next refresh attempt, so a cached response expires by then.
A request waits for the index's first build (`built_index`), then answers
`service_unavailable` (503) if it has not finished, avoiding a cached empty catalogue.
"""

from __future__ import annotations

from fastapi import APIRouter, Request

from dfo_apis.skills.deps import (
    CACHE_CONTROL,
    SkillsDepsDep,
    SkillsIndexNotBuilt,
    built_index,
    index_not_built_problem,
)
from dfo_apis.skills.models import SkillListResponse, skill_summary, split_skill_warnings
from dfo_data_tools.indexes.skills_index.types import SkillsIndex
from dfo_data_tools.platform.web.doors import DoorContribution, route_registry_endpoints
from dfo_data_tools.platform.wire.problem import ProblemSpec


def classify_list_exception(exc: BaseException) -> ProblemSpec | None:
    return index_not_built_problem() if isinstance(exc, SkillsIndexNotBuilt) else None


def _build_response(index: SkillsIndex) -> SkillListResponse:
    corpus_warnings, skill_warnings = split_skill_warnings(index.issues, index.skills)

    skills = [
        skill_summary(skill_id, index.skills[skill_id], skill_warnings.get(skill_id, []))
        for skill_id in sorted(index.skills)
    ]

    return SkillListResponse(skills=skills, warnings=corpus_warnings)


async def list_skills(request: Request, deps: SkillsDepsDep) -> object:
    shared = deps.skills_index
    index = await built_index(shared)
    return deps.list_cache.respond(
        generation=index,
        key=None,
        request=request,
        cache_control=CACHE_CONTROL,
        build_payload=lambda: _build_response(index).model_dump(mode="json"),
    )


def build_list_door() -> DoorContribution:
    router = APIRouter()
    router.add_api_route(
        "/api/skills", list_skills, methods=["GET"], response_model=SkillListResponse
    )
    return DoorContribution(
        router=router,
        registry_endpoints=route_registry_endpoints(router, "skills.list"),
        classify=classify_list_exception,
        exception_types=(SkillsIndexNotBuilt,),
        endpoint_exemplars={"skills.list": (SkillsIndexNotBuilt(),)},
    )
