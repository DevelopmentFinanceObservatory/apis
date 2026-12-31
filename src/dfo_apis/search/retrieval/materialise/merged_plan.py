"""Rebuild a same-shape merged answer's read plan in memory from its members' plans.

A merged answer elects as one answer does: one facet group across every `StatVar` it reads
(`plan_kinds.PairPlan`, a bulk plan's lead facet), and under `latest` one year for every
`StatVar` across every entity it names (`PairPlan.elected_years`). Its members' counts
therefore do not add up to the merged answer's counts. `merged_read_plan` builds the plan a
resolve of the merged identity builds and runs those elections over it, using the members'
plans and the request's coverage index. The merged Spec's download, coverage and headline
come from the same functions used for a single answer. It does not make any graph read.

- A role-bearing per-observation-group plan reads its groups and probes from the coverage index under
  the union of the members' bound roles (`role_scope.pair_series`, `role_scope.member_probes`),
  as a resolve reads them. Each `StatVar` then keeps the facets its members' plans kept under
  their elected datasets and the request's facet filter (`read_plan.in_elected_datasets`,
  `ReadPlan.narrowed`), each of which keeps or drops a facet by the facet alone. A unit
  request's units, which an answer elects over its group, are not such a filter, and the
  caller rebuilds no plan for members narrowed by them (`same_shape._merged_counts`).
- A standard per-observation-group plan unions the members' groups, already filtered, over the union of
  their places, and elects over probes built from them (`plan_series.series_probes`), as
  `read_plan.plan_standard` does.
- A bulk plan unions the members' candidates, keeps each `StatVar`'s pairs separate, and elects again
  (`plan_series.role_election`).

The rows a conversion leaves out and the members a unit decision leaves out retain
(`ReadPlan.omitting`, `ReadPlan.leaving_out`).

A caller whose merged identity reads only some sources passes `admits_source`. Every member's
candidates of another source are dropped before the merge elects, as a resolve of that identity
never reads them. A standard merge that dropped one may tie on a variable's whole breadth where
the members' facets did not. It reads that breadth as the resolve does, so its plan is the one
the resolve builds, and that is the merge's one graph read.

The plan is None where it cannot be rebuilt without a read the members did not make, or
where the members' plans do not decide it:

- plans of different kinds, years, places-scope, or role names;
- a role-bearing per-observation-group plan with an unbound role and an open axis, when its preview
  counts members kept by the role-class election but absent from every plan.
- a role-bearing per-observation-group plan whose statistical variables times bound entities, or whose groups, exceed
  `obs_preview_max_pairs`, which a resolve reads in bulk;
- a role-bearing `StatVar` with a facet at the merged entities that no member's plan included. No plan records its filtering.
- a standard merge across places whose members read different statistical variables, when no plan
  records the groups at the other members' places.
- a standard plan leaving rows out for a conversion, whose group was elected over the
  groups it then left out (`PairPlan.omitting`), which the plan does not record;
- a standard merge at one place whose election ties on a variable's whole breadth
  (`dfo_data_tools.materialise.facets.candidates.PendingBreadth`), which only a graph read settles;
- bulk plans at different entities or year lists, sharing a `StatVar`, or leaving rows out for
  a conversion, which a bulk plan elects before it leaves them out (`BulkPlan.omitting`).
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
    """The read plan of the same-shape merge of the answers `plans` read, one plan each, or
    None where the module docstring says it cannot be rebuilt. One plan is its merge.
    `admits_source` says whether the merged identity reads a facet of a provenance, and None
    admits every one. An election without a facet it refuses reads the variable's whole
    breadth by `deadline` if a tie needs it."""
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
    """Every candidate `plan` holds, with its statistical variable."""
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
    """`plan` with the candidates `admits` accepts alone, for the merge to elect over. A
    per-observation-group plan keeps its elections, which the merge does not read, so none
    runs here."""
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
    """The variables the reads of `plans` confirmed their members from (`PlanRoles.family`)."""
    return tuple(
        dict.fromkeys(sv for plan in plans if plan.roles is not None for sv in plan.roles.family)
    )


def _declared(plans: Sequence[ReadPlan]) -> DeclaredPolicies:
    """The defaults each member of `plans` declares (`PairPlan.declared`), so the merged
    plan agrees on them over the union's populated members (`PairPlan.declared_defaults`)."""
    return {sv: axes for plan in plans for sv, axes in plan.declared.items()}


def _merged_role_pairs(
    plans: Sequence[PairPlan], *, coverage_index: CoverageIndex
) -> PairPlan | None:
    """The role-bearing per-observation-group plan of the merge, read from coverage under the union of
    the members' bound roles and kept to the facets the members' plans kept."""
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
    """The standard per-observation-group plan of the merge, built from the members' groups over the
    union of their places and elected over probes built from them. Each probe's whole breadth
    refuses to read (`_refuse_breadth`), so an election that would read it does not leave any plan,
    unless `reads_breadth`, when it is read by `deadline` through the request's reader. The plan
    states the merged answer's counts and is not elected again, so its probes have no
    breadth a later election could read."""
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
    """The bulk plan of the merge of `plans`, which read disjoint statistical variables at the same
    entities over the same year list. Their candidates are unioned by facet, each `StatVar`'s
    pairs stay separate, and the facet is elected again."""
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
