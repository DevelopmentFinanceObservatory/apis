"""Expand the continents and subregions of the membership policy into their member places.

Graph containment answers a different question (places with data) and misplaces sovereign states, so
it is not used. Graph reads are synchronous, so async callers use `asyncio.to_thread`.
"""

from __future__ import annotations

import logging
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from dfo_apis.search.runtime.degraded_reads import note_unsettled_scope
from dfo_apis.search.runtime.errors import GraphReadFailure
from dfo_data_tools.indexes.entity_resolution.pack.membership import MembershipPolicy
from dfo_data_tools.materialise.reads import default_presence, place_scope
from dfo_data_tools.materialise.reads.place_scope import (
    DefaultPlaceScope,
    DefaultPresence,
    DefaultScopeUnknownError,
    PlaceScopeReadError,
    is_worldwide,
    union_of_scopes,
)

if TYPE_CHECKING:
    from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
    from dfo_apis.search.retrieval.clients.sdmx import EngineSdmxClient

logger = logging.getLogger(__name__)

REGION_MEMBER_TYPE = "Country"


@dataclass
class PlaceExpansion:
    children: list[str]
    child_type: str


def expand_places(
    dcids: Iterable[str], *, membership: MembershipPolicy
) -> dict[str, PlaceExpansion | None]:
    """The places of each region in `dcids`. A region the policy omits (Antarctica) maps to `None`.

    Raises `UnknownMembership` for a dcid the policy neither lists nor excludes.
    """
    results: dict[str, PlaceExpansion | None] = {}
    for dcid in dcids:
        if dcid in membership.omitted_regions:
            results[dcid] = None
            continue
        places = membership.get(dcid).places()
        results[dcid] = PlaceExpansion(children=list(places), child_type=REGION_MEMBER_TYPE)
    return results


def is_worldwide_scope(place_dcids: Sequence[str] | None) -> bool:
    """Earth alone, which a single named country is not."""
    return place_dcids is not None and is_worldwide(place_dcids)


def default_place_scope_message(scope: DefaultPlaceScope) -> str:
    if is_worldwide(scope.places):
        return "no place was named; the answer was resolved as a worldwide total."
    if scope.every_place:
        return "no place was named; the answer covers every place with data, at every level."
    return (
        "no place was named; the answer covers the countries with data, because the full list "
        "of places was too large or unavailable."
    )


class ConsultedPresence:
    """A default-scope presence read as Search reads it.

    Decisions read a scope only through the `consulted_*` methods, which keep an answer shaped by a
    countries fallback that only this request took out of the response cache. A cache warm decides
    nothing and notes nothing.
    """

    __slots__ = ("_presence",)

    def __init__(self, presence: DefaultPresence) -> None:
        self._presence = presence

    def __eq__(self, other: object) -> bool:
        return isinstance(other, ConsultedPresence) and self._presence == other._presence

    def __hash__(self) -> int:
        return hash(self._presence)

    def __repr__(self) -> str:
        return f"ConsultedPresence({self._presence!r})"

    def read_more(
        self,
        *,
        graph: EngineGraphClient,
        sdmx: EngineSdmxClient,
        stat_vars: Iterable[str],
        consulted: Iterable[str],
        deadline: float | None,
    ) -> ConsultedPresence:
        presence = _read_presence(
            graph=graph,
            sdmx=sdmx,
            stat_vars=stat_vars,
            consulted=consulted,
            known=self._presence,
            deadline=deadline,
        )
        return self if presence is self._presence else ConsultedPresence(presence)

    def consulted_scope(self, stat_var: str) -> DefaultPlaceScope:
        scope = self._presence.current_scope(stat_var)
        if not scope.settled:
            if stat_var in self._presence.probed:
                logger.debug(
                    "The default scope of %r is consulted unsettled after its presence read "
                    "took it as a probe",
                    stat_var,
                )
            note_unsettled_scope(stat_var)
        return scope

    def consulted_union(self, stat_vars: Iterable[str]) -> DefaultPlaceScope:
        return union_of_scopes(self.consulted_scope(sv) for sv in dict.fromkeys(stat_vars))

    def consulted_any_places(self, stat_vars: Iterable[str]) -> bool:
        """The answer and the degraded note do not depend on the order of `stat_vars`."""
        scopes = {sv: self._presence.current_scope(sv) for sv in stat_vars}
        if any(scope.places for scope in scopes.values() if scope.settled):
            return True
        unsettled = [sv for sv, scope in scopes.items() if not scope.settled]
        consulted = [self.consulted_scope(sv) for sv in unsettled]
        return any(scope.places for scope in consulted)

    def covers(self, stat_var: str) -> bool:
        return stat_var in self._presence.scopes

    def lacks(self, stat_var: str) -> bool:
        """Whether `stat_var` has no scope or an unsettled one, which a consulted read reads again."""
        return not self.covers(stat_var) or not self._presence.current_scope(stat_var).settled

    def warming_places(
        self, members: Iterable[str], *, own: Collection[str]
    ) -> dict[str, tuple[str, ...]]:
        """`own` are the statistical variables the resolve reads at their scope."""
        return {sv: self._presence.scope(sv).places for sv in members if sv in own}

    def merged(self, other: ConsultedPresence) -> ConsultedPresence:
        return ConsultedPresence(self._presence.merged(other._presence))


def read_default_presence(
    *,
    graph: EngineGraphClient,
    sdmx: EngineSdmxClient,
    stat_vars: Iterable[str],
    consulted: Iterable[str],
    known: ConsultedPresence | None = None,
    deadline: float | None = None,
) -> ConsultedPresence:
    """The default place scopes of `consulted` (the answer takes them) and `stat_vars` (probes).

    The read waits for every consulted variable, and probes only up to the request's cap.

    Raises `GraphReadFailure` (retryable) on an uncovered availability error or an Earth listing
    with no country, and `PlaceScopeDeadlineError` (a timeout) at `deadline`.
    """
    if known is not None:
        return known.read_more(
            graph=graph, sdmx=sdmx, stat_vars=stat_vars, consulted=consulted, deadline=deadline
        )
    return ConsultedPresence(
        _read_presence(
            graph=graph,
            sdmx=sdmx,
            stat_vars=stat_vars,
            consulted=consulted,
            known=None,
            deadline=deadline,
        )
    )


def _read_presence(
    *,
    graph: EngineGraphClient,
    sdmx: EngineSdmxClient,
    stat_vars: Iterable[str],
    consulted: Iterable[str],
    known: DefaultPresence | None,
    deadline: float | None,
) -> DefaultPresence:
    try:
        return default_presence.read_default_presence(
            graph=graph,
            availability=sdmx,
            stat_vars=stat_vars,
            consulted=consulted,
            known=known,
            deadline=deadline,
        )
    except (DefaultScopeUnknownError, PlaceScopeReadError) as exc:
        raise GraphReadFailure(str(exc), upstream_status=exc.upstream_status) from exc


def earth_countries(
    *, graph: EngineGraphClient, deadline: float | None = None
) -> ConsultedPresence:
    """Raises `GraphReadFailure` when the listing names no country."""
    try:
        countries = place_scope.earth_countries(graph, deadline=deadline)
    except DefaultScopeUnknownError as exc:
        raise GraphReadFailure(str(exc)) from exc
    return ConsultedPresence(DefaultPresence(countries=countries, scopes={}))
