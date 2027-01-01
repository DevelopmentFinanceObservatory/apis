from __future__ import annotations

from search.engine.region.requirements import judge
from search.engine.region.state import ResolveState


def depart_requirements(state: ResolveState) -> None:
    for warning, fact in judge(state.requirements, ()).departures():
        state.depart(warning, fact)
