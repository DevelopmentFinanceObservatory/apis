"""Expand the continents and subregions in the membership policy into member countries.

A region's members are the present-day countries the membership policy applies for it
(`dfo_data_tools.indexes.entity_resolution.pack.membership`, `countries` projection), the answer the Graph API's resolve
and members doors give. Graph containment answers a different question (places with data) and
misplaces sovereign states in several regions, so it stays with `dfo_data_tools.materialise.reads.place_scope`. A
query that names no place takes the default place scope the datasets mint takes
(`dfo_data_tools.materialise.reads.place_scope`). Graph reads are synchronous. Async callers use
`asyncio.to_thread`.
"""

from __future__ import annotations

import logging
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import dfo_data_tools.materialise.reads.default_presence
from dfo_data_tools.indexes.entity_resolution.pack.membership import MembershipPolicy, NotRecorded
from dfo_data_tools.materialise.reads import place_scope
from dfo_data_tools.materialise.reads.place_scope import (
    DefaultPlaceScope,
    DefaultPresence,
    DefaultScopeUnknownError,
    PlaceScopeReadError,
    is_worldwide,
    union_of_scopes,
)
from search.engine.degraded_reads import note_unsettled_scope
from search.engine.errors import GraphReadFailure

if TYPE_CHECKING:
    from search.engine.clients.graph import EngineGraphClient
    from search.engine.clients.sdmx import EngineSdmxClient

logger = logging.getLogger(__name__)

# The graph type every member of a region's `countries` projection has.
REGION_MEMBER_TYPE = "Country"


@dataclass
class PlaceExpansion:
    """A region's member country dcids, sorted, and the graph type they share."""

    children: list[str]
    child_type: str


def expand_places(
    dcids: Iterable[str], *, membership: MembershipPolicy
) -> dict[str, PlaceExpansion | None]:
    """The members of each region in `dcids` under the policy's default `countries` projection.

    Every dcid is a region by the policy (`MembershipPolicy.holds_region`). One the policy omits
    (`omitted_regions`, such as Antarctica, which has no country) maps to `None`, so its set
    reads as its node alone. Graph containment is not read in its place.

    Raises:
        UnknownMembership: a dcid the policy neither lists nor excludes.
    """
    results: dict[str, PlaceExpansion | None] = {}
    for dcid in dcids:
        if dcid in membership.omitted_regions:
            results[dcid] = None
            continue
        members = membership.members(dcid).members
        # A region's rows are countries, so the policy always records its `countries`.
        assert not isinstance(members, NotRecorded), dcid
        results[dcid] = PlaceExpansion(children=list(members), child_type=REGION_MEMBER_TYPE)
    return results


def is_worldwide_scope(place_dcids: Sequence[str] | None) -> bool:
    """Check whether the place scope is Earth alone, a worldwide total. A single named country has
    a different dcid, so callers can distinguish worldwide coverage from a bound place.
    """
    return place_dcids is not None and is_worldwide(place_dcids)


def default_place_scope_message(scope: DefaultPlaceScope) -> str:
    """Return the shared `PLACE_SCOPE_DEFAULTED` message: a worldwide total for Earth alone,
    every place with data, or the countries with data when any `StatVar`'s full list was too
    large or unavailable."""
    if is_worldwide(scope.places):
        return "no place was named; the answer was resolved as a worldwide total."
    if scope.every_place:
        return "no place was named; the answer covers every place with data, at every level."
    return (
        "no place was named; the answer covers the countries with data, because the full list "
        "of places was too large or unavailable."
    )


class ConsultedPresence:
    """A default-scope presence read (`dfo_data_tools.materialise.reads.place_scope.DefaultPresence`) as Search
    reads it.

    A decision reads a `StatVar`'s scope only through `consulted_scope`, `consulted_union` and
    `consulted_any_places`, which note a scope that is a countries fallback this request alone took
    (`degraded_reads.note_unsettled_scope`), so the answer the decision shapes stays out of the
    response cache. They note nothing for a `StatVar` whose read has since settled at the scope the
    request took (`DefaultPresence.current_scope`), as a read that settles to its countries after
    the request's window does. A cache warm reads through `warming_places`, which notes nothing, and
    `covers` reads no scope. A presence no decision consults notes nothing. The read itself stays
    private, so Search cannot read a scope around them."""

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
        """This presence topped up with the scopes of `consulted` and `stat_vars` it lacks
        (`read_default_presence`), this one itself when the read adds nothing."""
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
        """The default scope of `stat_var` (`DefaultPresence.current_scope`), for a decision
        that reads it. An unsettled scope whose read took `stat_var` as a probe logs a debug
        line, since the read that covered it did not wait for it as a consulted `StatVar`."""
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
        """The union of the default scopes of `stat_vars` (`place_scope.union_of_scopes`),
        each read through `consulted_scope`."""
        return union_of_scopes(self.consulted_scope(sv) for sv in dict.fromkeys(stat_vars))

    def consulted_any_places(self, stat_vars: Iterable[str]) -> bool:
        """Whether the default scope of any of `stat_vars` has a place. A settled scope
        with a place is sufficient; otherwise the answer rests on every unsettled scope, each
        consulted. Neither the answer nor the note depends on the order of `stat_vars`."""
        scopes = {sv: self._presence.current_scope(sv) for sv in stat_vars}
        if any(scope.places for scope in scopes.values() if scope.settled):
            return True
        unsettled = [sv for sv, scope in scopes.items() if not scope.settled]
        consulted = [self.consulted_scope(sv) for sv in unsettled]
        return any(scope.places for scope in consulted)

    def covers(self, stat_var: str) -> bool:
        """Whether the read has a default scope for `stat_var`."""
        return stat_var in self._presence.scopes

    def lacks(self, stat_var: str, *, consulted: bool) -> bool:
        """Whether a presence read for a caller that consults `stat_var`, or only probes it,
        has `stat_var` to read: the read has no scope for it, or the caller consults it and
        the read contains it unsettled (`DefaultPresence.current_scope`), which a consulted read
        reads again (`place_scope.read_default_presence`)."""
        return not self.covers(stat_var) or (
            consulted and not self._presence.current_scope(stat_var).settled
        )

    def warming_places(
        self, members: Iterable[str], *, own: Collection[str]
    ) -> dict[str, tuple[str, ...]]:
        """The places a cache warm reads each of `members` at: each of them in `own`, the
        statistical variables the resolve reads at their scope (`standard._member_places`), at that
        scope. A warm decides nothing, so it notes nothing."""
        return {sv: self._presence.scope(sv).places for sv in members if sv in own}

    def merged(self, other: ConsultedPresence) -> ConsultedPresence:
        """This read with the statistical variables `other` covers and it does not
        (`DefaultPresence.merged`)."""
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
    """The default place scopes (`dfo_data_tools.materialise.reads.default_presence.read_default_presence`) of
    `consulted` and `stat_vars` over Search's graph client, under the request's `deadline`.
    `sdmx` reads our variables' availability. `graph` reads the UN deployment's.

    `consulted` names the statistical variables whose scopes the caller's answer takes, such as the members an
    elected shape serves, and `stat_vars` those it probes. The read waits for
    every consulted `StatVar`'s read and for probe reads up to the request's cap, so a top-up that
    brings a served member waits for it however many probes earlier reads spent.

    An availability error the countries fallback does not cover
    (`place_scope.PlaceScopeReadError`) on a consulted `StatVar`, and a listing of Earth that
    names no country, raise `GraphReadFailure` with the upstream status, so Search refuses
    either as a retryable infrastructure failure. A probe whose read fails is left unsettled.
    The read may be one the datasets door's reader started, so the error has no SDMX
    client's type. A read the deadline
    ends raises `place_scope.PlaceScopeDeadlineError`, a `TimeoutError`, which Search refuses
    as a timeout. A `known` read is topped up with what it lacks (`ConsultedPresence.read_more`)."""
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
    """`place_scope.read_default_presence` over Search's clients, its read failures raised as
    `GraphReadFailure` (`read_default_presence`)."""
    try:
        return dfo_data_tools.materialise.reads.default_presence.read_default_presence(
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
    """Earth's countries (`dfo_data_tools.materialise.reads.place_scope.earth_countries`) as a presence that covers
    no `StatVar` yet, which a later `read_default_presence` takes as `known`. A listing that
    names no country raises `GraphReadFailure`."""
    try:
        countries = place_scope.earth_countries(graph, deadline=deadline)
    except DefaultScopeUnknownError as exc:
        raise GraphReadFailure(str(exc)) from exc
    return ConsultedPresence(DefaultPresence(countries=countries, scopes={}))
