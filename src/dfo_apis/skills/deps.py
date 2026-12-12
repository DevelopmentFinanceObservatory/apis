"""Dependencies, exceptions, and refusals shared by skills API routes.

The lifespan builds one skills index and a fresh body cache for each door."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends

from dfo_apis.skills.response_cache import GenerationBodyCache
from dfo_apis.skills.routing import SKILL_ID_MAX_LENGTH
from dfo_data_tools.indexes.skills_index.config import SKILLS_INDEX_REQUEST_WAIT_SECONDS
from dfo_data_tools.indexes.skills_index.shared import SharedSkillsIndex
from dfo_data_tools.indexes.skills_index.types import SkillsIndex
from dfo_data_tools.platform.web.state import StateSlot
from dfo_data_tools.platform.wire.problem import ProblemSpec, refused


class SkillsIndexNotBuilt(Exception):
    """Raised when the shared index is unbuilt or the dependency bundle is unset.

    Doors map this exception to retryable `service_unavailable` (503)."""


class SkillIdTooLong(Exception):
    """Raised before lookup when `skill_id` exceeds its limit, including only its length.

    Wire error is `request_invalid` (400).
    """

    def __init__(self, length: int) -> None:
        self.length = length
        super().__init__(
            f"skill_id length {length} exceeds the {SKILL_ID_MAX_LENGTH}-character ceiling"
        )


class SkillNotFound(Exception):
    """Unknown skill id. Wire error is `skill_not_found` (404)."""

    def __init__(self, skill_id: str) -> None:
        self.skill_id = skill_id
        super().__init__(f"skill {skill_id!r} is not published on this deployment")


async def built_index(shared: SharedSkillsIndex) -> SkillsIndex:
    """The served index, after waiting up to `SKILLS_INDEX_REQUEST_WAIT_SECONDS` for the first
    build when none has finished.

    Raises:
        SkillsIndexNotBuilt: the first build has not finished in time, or failed.
    """
    index = await shared.ready(timeout_s=SKILLS_INDEX_REQUEST_WAIT_SECONDS)
    if index is None:
        raise SkillsIndexNotBuilt()
    return index


def index_not_built_problem() -> ProblemSpec:
    return refused(
        "service_unavailable",
        detail="the skills index has not finished its first build yet; retry",
        retryable=True,
    )


def classify_skill_lookup_exception(exc: BaseException) -> ProblemSpec | None:
    """Maps the refusals of a door that looks up one skill by id."""
    if isinstance(exc, SkillIdTooLong):
        return refused(
            "request_invalid",
            detail=(
                f"skill_id exceeds the {SKILL_ID_MAX_LENGTH}-character ceiling "
                f"(received {exc.length} characters)"
            ),
            pointer="/skill_id",
            retryable=False,
        )
    if isinstance(exc, SkillNotFound):
        return refused(
            "skill_not_found",
            detail=str(exc),
            pointer="/skill_id",
            retryable=False,
        )
    if isinstance(exc, SkillsIndexNotBuilt):
        return index_not_built_problem()
    return None


CACHE_CONTROL = "public, no-cache"
"""Every door's `Cache-Control`. A release swap rebuilds the index at any moment, so a cache
revalidates every response by the ETag each door sends."""


@dataclass(frozen=True, slots=True)
class SkillsDeps:
    skills_index: SharedSkillsIndex
    list_cache: GenerationBodyCache
    fetch_cache: GenerationBodyCache
    resource_cache: GenerationBodyCache


# Separate app-state key. An unset slot maps to the same 503 as an unbuilt index.
SKILLS_DEPS_SLOT: StateSlot[SkillsDeps] = StateSlot(
    "skills_deps", unset_exception=SkillsIndexNotBuilt
)

# `Annotated` keeps the dependency out of argument defaults, avoiding Ruff B008.
SkillsDepsDep = Annotated[SkillsDeps, Depends(SKILLS_DEPS_SLOT)]
