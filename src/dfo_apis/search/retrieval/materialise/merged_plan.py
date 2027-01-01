"""Rebuild a same-shape merged answer's read plan in memory from its members' plans.

A merged answer elects one facet group and one `latest` year, so members' counts do not add up to
its counts. It builds the plan a resolve of the merged identity would, and the plan is None wherever
that cannot be done from what the members read. A unit request's elected units are not a facet
filter, so callers rebuild nothing for members narrowed by them. The one graph read is a variable's
whole breadth, needed when dropping a source leaves a tie.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from contextlib import nullcontext
from dataclasses import replace
from typing import TYPE_CHECKING, NoReturn

from dfo_apis.search.retrieval.materialise.role_scope import member_probes, pair_series
from dfo_apis.search.retrieval.plans.facet_election import RoleBulkCandidate
from dfo_apis.search.retrieval.plans.plan_kinds import (
    BulkPlan,
    PairPlan,
    ReadPlan,
    plan_pairs,
)
from dfo_apis.search.retrieval.plans.plan_series import (
    Admits,
    PlanRoles,
    PlanSeries,
    opt_in,
    role_election,
    series_probes,
)
from dfo_apis.search.retrieval.plans.read_plan import (
    RoleYears,
)
from dfo_apis.search.runtime.observation_settings import observation_settings
from dfo_data_tools.materialise.facets.candidates import bound_variable_breadth

if TYPE_CHECKING:
    from dfo_apis.search.retrieval.clients.sdmx import RoleFacetCandidate
    from dfo_apis.search.retrieval.plans.facet_policy import DeclaredPolicies
    from dfo_data_tools.datacommons.graph.wire.facets import Facet
    from dfo_data_tools.indexes.series_coverage.coverage_types import BoundRoles
    from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
    from dfo_data_tools.materialise.facets.candidates import MemberProbe


def merged_read_plan(
    plans: Sequence[ReadPlan],
    *,
    coverage_index: CoverageIndex,
    admits_source: Callable[[str | None], bool] | None = None,
    deadline: float | None = None,
) -> ReadPlan | None:
    """The read plan of the merge, or None where it cannot be rebuilt. One plan is its merge.
    `admits_source` None admits every provenance.
    """
    dropped = False
    if admits_source is not None:

        def admits(_sv: str, candidate: Facet | RoleFacetCandidate) -> bool:
            return admits_source(candidate.provenance_id)

        dropped = not all(admits(sv, c) for plan in plans for sv, c in _candidates(plan))
        if dropped:
            if len(plans) == 1:
                return plans[0].narrowed(admits)
            plans = [_admitted(plan, admits) for plan in plans]
    first, *rest = plans
    if not rest:
        return first
    if any(type(plan) is not type(first) or plan.years != first.years for plan in rest):
        return None
    role_names = first.roles.role_names if first.roles is not None else None
    if any(
        (plan.roles.role_names if plan.roles is not None else None) != role_names for plan in rest
    ):
        return None
    if isinstance(first, BulkPlan):
        return _merged_bulk([plan for plan in plans if isinstance(plan, BulkPlan)])
    pairs = [plan for plan in plans if isinstance(plan, PairPlan)]
    merged = (
        _merged_standard(pairs, reads_breadth=dropped, deadline=deadline)
        if first.roles is None
        else _merged_role_pairs(pairs, coverage_index=coverage_index)
    )
    if merged is None:
        return None
    return merged.omitting(frozenset().union(*(plan.omitted for plan in pairs))).leaving_out(
        frozenset().union(*(plan.left_out for plan in pairs))
    )


def _candidates(plan: ReadPlan) -> Iterable[tuple[str, Facet | RoleFacetCandidate]]:
    if isinstance(plan, BulkPlan):
        for merged in plan.candidates.values():
            for sv, candidates in merged.by_sv.items():
                yield from ((sv, c) for c in candidates)
        return
    for s in plan.series:
        yield from ((s.stat_var, c) for c in s.candidates)
    for sv, probe in plan.probes.items():
        yield from ((sv, c) for c in probe.candidates)


def _admitted(plan: ReadPlan, admits: Admits) -> ReadPlan:
    """A per-observation-group plan keeps its elections, which the merge does not read."""
    if isinstance(plan, BulkPlan):
        return plan.narrowed(admits)
    return replace(
        plan,
        series=tuple(
            replace(s, candidates=tuple(c for c in s.candidates if admits(s.stat_var, c)))
            for s in plan.series
        ),
        probes={
            sv: replace(probe, candidates=tuple(c for c in probe.candidates if admits(sv, c)))
            for sv, probe in plan.probes.items()
        },
    )


def _members(plans: Sequence[ReadPlan]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(sv for plan in plans for sv in plan.members))


def _family(plans: Sequence[ReadPlan]) -> tuple[str, ...]:
    return tuple(
        dict.fromkeys(sv for plan in plans if plan.roles is not None for sv in plan.roles.family)
    )


def _declared(plans: Sequence[ReadPlan]) -> DeclaredPolicies:
    return {sv: axes for plan in plans for sv, axes in plan.declared.items()}


def _merged_role_pairs(
    plans: Sequence[PairPlan], *, coverage_index: CoverageIndex
) -> PairPlan | None:
    roles = [plan.roles for plan in plans if plan.roles is not None]
    role_names = roles[0].role_names
    if any(set(r.bound) != set(role_names) for r in roles):
        return None
    bound: BoundRoles = {
        role: frozenset().union(*(r.bound[role] for r in roles)) for role in role_names
    }
    members = _members(plans)
    cap = observation_settings().obs_preview_max_pairs
    if len(members) * math.prod(len(dcids) for dcids in bound.values()) > cap:
        return None
    series = pair_series(
        coverage_index,
        variables=members,
        bound=bound,
        role_names=role_names,
        years=RoleYears(years=plans[0].years, listed=None),
    )
    if len(series) > cap:
        return None
    probes = member_probes(coverage_index, variables=members, bound=bound)
    kept: dict[str, set[str]] = {}
    seen: dict[str, set[str]] = {}
    for plan, plan_roles in zip(plans, roles, strict=True):
        unfiltered = member_probes(coverage_index, variables=plan.members, bound=plan_roles.bound)
        for sv in plan.members:
            seen.setdefault(sv, set()).update(_facet_ids(unfiltered[sv]))
            kept.setdefault(sv, set()).update(
                _facet_ids(plan.probes[sv]) if sv in plan.probes else ()
            )
    if any(not _facet_ids(probe) <= seen.get(sv, set()) for sv, probe in probes.items()):
        return None
    merged = plan_pairs(
        series,
        share_latest_year=plans[0].share_latest_year,
        members=members,
        years=plans[0].years,
        roles=PlanRoles(bound=bound, role_names=role_names, family=_family(plans)),
        probes=probes,
        index_sourced=all(plan.index_sourced for plan in plans),
        declared=_declared(plans),
        elect=plans[0].elect,
    )
    return merged.narrowed(lambda sv, candidate: candidate.facet_id in kept.get(sv, ()))


def _facet_ids(probe: MemberProbe) -> set[str]:
    return {c.facet_id for c in probe.candidates if c.facet_id is not None}


class _BreadthNeeded(Exception):
    """An election of the merged plan tied on a variable's whole breadth."""


def _refuse_breadth(stat_vars: Sequence[str], *, deadline: float | None) -> NoReturn:
    raise _BreadthNeeded


def _merged_standard(
    plans: Sequence[PairPlan], *, reads_breadth: bool, deadline: float | None
) -> PairPlan | None:
    """Without `reads_breadth`, an election needing a variable's whole breadth leaves no plan. The
    merged plan is not elected again, so its probes have no breadth to read.
    """
    first = plans[0]
    if any(plan.scope != first.scope or plan.omitted for plan in plans):
        return None
    places = tuple(dict.fromkeys(place for plan in plans for place in plan.places))
    if any(set(plan.places) != set(places) for plan in plans) and any(
        set(plan.members) != set(first.members) for plan in plans
    ):
        return None
    series: dict[tuple[str, str], PlanSeries] = {}
    for plan in plans:
        for s in plan.series:
            series.setdefault(s.key, s)
    try:
        with (
            nullcontext()
            if reads_breadth
            else bound_variable_breadth(_refuse_breadth, refuse_unread=False)
        ):
            return plan_pairs(
                list(series.values()),
                share_latest_year=plans[0].share_latest_year,
                members=_members(plans),
                years=first.years,
                scope=first.scope,
                places=places,
                probes=series_probes(
                    list(series.values()), places=() if first.scope else places, deadline=deadline
                ),
                index_sourced=all(plan.index_sourced for plan in plans),
                declared=_declared(plans),
            )
    except _BreadthNeeded:
        return None


def _merged_bulk(plans: Sequence[BulkPlan]) -> BulkPlan | None:
    """The plans must read disjoint statistical variables at the same entities and years."""
    first = plans[0]
    if any(
        plan.roles != first.roles or plan.read_years != first.read_years or plan.omitted
        for plan in plans
    ):
        return None
    members = _members(plans)
    if len(members) != sum(len(plan.members) for plan in plans):
        return None
    candidates: dict[str, RoleBulkCandidate] = {}
    for plan in plans:
        for facet_id, candidate in plan.candidates.items():
            held = candidates.get(facet_id)
            candidates[facet_id] = (
                replace(candidate, by_sv=dict(candidate.by_sv), lifetime=dict(candidate.lifetime))
                if held is None
                else replace(
                    held,
                    by_sv={**held.by_sv, **candidate.by_sv},
                    pair_count=held.pair_count + candidate.pair_count,
                    latest_date=max(
                        (d for d in (held.latest_date, candidate.latest_date) if d), default=None
                    ),
                    lifetime={**held.lifetime, **candidate.lifetime},
                )
            )
    index_sourced = all(plan.index_sourced for plan in plans)
    declared = _declared(plans)
    election = role_election(
        candidates,
        members=members,
        read_years=first.read_years,
        index_sourced=index_sourced,
        declared=declared,
        include=opt_in(first.years),
    )
    return BulkPlan(
        members=members,
        years=first.years,
        read_years=first.read_years,
        **election._asdict(),
        candidates=candidates,
        roles=None if first.roles is None else replace(first.roles, family=_family(plans)),
        index_sourced=index_sourced,
        declared=declared,
        left_out=frozenset().union(*(plan.left_out for plan in plans)),
        elect=first.elect,
    )
