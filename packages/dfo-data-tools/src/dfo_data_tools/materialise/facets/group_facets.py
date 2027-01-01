"""Elect one group of facets for a definition's members, for the mint and for reads alike.

Index-sourced groups agree on `(provenance_id, unit)` and may vary in `measurementMethod`, unless
their members declare one default method. Other groups require the same `facet_id`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, Literal, Protocol

from dfo_data_tools.datacommons.graph.wire.facets import Facet, FacetDefaultPolicy
from dfo_data_tools.indexes.source_facts.member_folds import dataset_policy
from dfo_data_tools.materialise.facets.candidates import (
    DEPLOYMENT_FACET_POLICY,
    DEPLOYMENT_FACET_POLICY_VERSION,
    FACET_AXES,
    # Reuse the selection helpers so group and single-member rules cannot differ. Narrow bound axes
    # across members before applying currency preference once.
    MAX_ALTERNATIVES_PER_ISSUE,
    FacetBinding,
    MemberProbe,
    SeriesCounts,
    VariableBreadth,
    dataset_candidates,
    joined_breadth,
    merge_facets,
    read_as_datasets,
    summed_counts,
)
from dfo_data_tools.materialise.facets.facets import (
    RankedPool,
    binds_national_currency,
    cadences_by_member,
    decided_by_precedence,
    facet_axis_value,
    require_currency_native_unit,
)
from dfo_data_tools.materialise.facets.selection import (
    FacetElection,
    FacetSelection,
    capped_alternatives,
    continued_election,
    continuing_facet_ids,
    facet_election,
    facets_in_window,
    joint_dispatch_facet_ids,
    joint_matches,
    log_declared_miss,
    match_policy,
    narrow_by_bound_axes_only,
    narrow_by_currency_native_request,
    preferred_native_unit_selection,
    rank_pool,
    ranked_values,
    select_bound_facet,
    select_national_currency,
    selection,
)
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.materialise.vocabulary.errors import (
    DefaultFacetUndefinedError,
    FacetNotAvailableError,
    MaterialisationError,
    MaterialisationIssue,
    MaterialisationUsageError,
)
from dfo_data_tools.materialise.vocabulary.window import RequestedWindow

if TYPE_CHECKING:
    from dfo_data_tools.materialise.run.request import MaterialisationRequest


# CRS can split a shared population across facet ids that differ only in measurement method, and a
# declared dataset across its member provenances.
_GROUP_AGREEMENT_AXES: frozenset[str] = frozenset({"provenance", "unit"})


def _group_is_index_sourced(requests: Sequence[MaterialisationRequest]) -> bool:
    return all(request.index_sourced for request in requests)


def _group_requires_provenance(requests: Sequence[MaterialisationRequest]) -> bool:
    flags = {request.requires_provenance for request in requests}
    assert len(flags) == 1
    return flags.pop()


def _facet_id_key(candidate: Facet) -> object:
    return candidate.facet_id


def _agreement_key(candidate: Facet) -> object:
    """Merging still requires the same `facet_id`."""
    return (facet_axis_value(candidate, "provenance"), candidate.unit)


class _Identified(Protocol):
    @property
    def facet_id(self) -> str | None: ...


def is_populated(candidates: Iterable[_Identified]) -> bool:
    """Populated means a candidate has a `facet_id`. An unpopulated member dispatches no rows."""
    return any(c.facet_id is not None for c in candidates)


type UncountedKind = Literal["off_cadence", "out_of_window", "unserved"]


def classify_uncounted(
    candidates: Sequence[Facet],
    *,
    electable: Sequence[Facet],
    selections: Mapping[str, FacetSelection],
    window: RequestedWindow | None,
) -> UncountedKind | None:
    """How a member the election did not count is left out, or `None` if it is unpopulated.

    `off_cadence` and `out_of_window` split the jointly matching members by whether they have a
    point in `window`; `unserved` means none matches.
    """
    in_window = facets_in_window(candidates, selections=selections, window=window)
    if in_window is not None:
        return "off_cadence" if in_window else "out_of_window"
    return "unserved" if is_populated(electable) else None


def _populated_mask(candidates: Sequence[Sequence[Facet]]) -> list[bool]:
    """Uses the `is_populated` test, so the members whose policies count are those a warning can
    name.
    """
    return [is_populated(member_candidates) for member_candidates in candidates]


def _check_bound_axes(
    requests: Sequence[MaterialisationRequest],
    candidates: Sequence[Sequence[Facet]],
    *,
    graph: GraphReader,
) -> None:
    """Members with no candidate are exempt."""
    bound_issues: list[MaterialisationIssue] = []
    for request, member_candidates in zip(requests, candidates, strict=True):
        if not member_candidates:
            continue
        for axis in FACET_AXES:
            binding = request.facet_bindings.get(axis, FacetBinding(state="unbound"))
            if binding.state != "bound":
                continue
            try:
                select_bound_facet(axis, binding.ref, candidates=member_candidates, graph=graph)
            except MaterialisationError as exc:
                issue = as_issue(axis, exc)
                issue.member = request.stat_var
                bound_issues.append(issue)
    if bound_issues:
        raise FacetNotAvailableError(
            "one or more group members lack an observation on a bound facet axis",
            issues=tuple(bound_issues),
        )


def group_pool(
    candidates: Sequence[Sequence[Facet]],
    *,
    bindings: Mapping[str, FacetBinding],
    index_sourced: bool,
) -> tuple[list[Facet], dict[object, frozenset[int]]]:
    """The group's unranked candidate pool, and the members with each agreement key.

    Keeps the keys the most members have, merged by `facet_id`. Currency narrowing runs after
    merging, so one member's preference cannot discard a facet the members share.
    """
    agreement_key = _agreement_key if index_sourced else _facet_id_key
    viable = [
        narrow_by_bound_axes_only([c for c in member if c.facet_id is not None], bindings)
        for member in candidates
    ]
    holders: dict[object, set[int]] = {}
    for member, member_viable in enumerate(viable):
        for candidate in member_viable:
            holders.setdefault(agreement_key(candidate), set()).add(member)
    if not holders:
        return [], {}
    most = max(len(members) for members in holders.values())
    by_id: dict[str | None, list[Facet]] = {}
    for member_viable in viable:
        for candidate in member_viable:
            if len(holders[agreement_key(candidate)]) == most:
                by_id.setdefault(candidate.facet_id, []).append(candidate)
    pool = [merge_facets(facets) for facets in by_id.values()]
    return (
        narrow_by_currency_native_request(pool, bindings),
        {key: frozenset(members) for key, members in holders.items()},
    )


def _no_group_refusal(
    candidates: Sequence[Sequence[Facet]], *, graph: GraphReader
) -> FacetNotAvailableError:
    dispatchable = [c for member in candidates for c in member if c.facet_id is not None]
    issues = []
    for axis in FACET_AXES:
        alternatives, truncated = capped_alternatives(dispatchable, axis, graph)
        exc = FacetNotAvailableError(
            facet_pointer=f"/facets/{axis}",
            alternatives=alternatives,
            alternatives_truncated=truncated,
        )
        issues.append(as_issue(axis, exc))
    return FacetNotAvailableError(
        "no probed facet serves any member of the group", issues=tuple(issues)
    )


def _group_declared_policies(
    requests: Sequence[MaterialisationRequest],
    candidates: Sequence[Sequence[Facet]],
    *,
    graph: GraphReader,
) -> dict[str, FacetDefaultPolicy | None]:
    """Each unbound axis mapped to the policy every populated member declares, else `None`."""
    bindings = requests[0].facet_bindings
    populated_requests = [
        request
        for request, is_populated in zip(requests, _populated_mask(candidates), strict=True)
        if is_populated
    ]
    policies: dict[str, FacetDefaultPolicy | None] = {}
    for axis in FACET_AXES:
        if bindings.get(axis, FacetBinding(state="unbound")).state == "bound":
            continue
        declared = {
            None if policy is None else dataset_policy(axis, policy)
            for request in populated_requests
            for policy in (graph.default_facet_policy(stat_var=request.stat_var, axis=axis),)
        }
        policies[axis] = next(iter(declared)) if len(declared) == 1 else None
    return policies


def _resolve_group_axis_selections(
    ranked_pool: RankedPool,
    shared_pool: Sequence[Facet],
    policies: Mapping[str, FacetDefaultPolicy | None],
    *,
    stat_vars: Sequence[str],
    bindings: Mapping[str, FacetBinding],
    index_sourced: bool,
    requires_provenance: bool,
    window: RequestedWindow | None,
    breadth: Mapping[str, int] | None,
    variable_breadth: VariableBreadth,
) -> dict[str, FacetSelection]:
    """Resolve every axis from the top-ranked shared candidate.

    A declared default in `shared_pool` wins and ignores the window. A missing value stays `None`,
    so rows without the axis stay filtered. Index-sourced groups leave an undeclared, unbound
    `measurementMethod` out, so members may use different methods. Raises
    `DefaultFacetUndefinedError`, `NonCurrencyUnitError` or `MaterialisationUsageError`.
    """
    shared_candidates, precedence = ranked_pool.pool, ranked_pool.precedence
    top = ranked_pool.ranked[0]
    selections: dict[str, FacetSelection] = {}
    for axis in FACET_AXES:
        binding = bindings.get(axis, FacetBinding(state="unbound"))
        policy = policies.get(axis)
        if (
            index_sourced
            and axis not in _GROUP_AGREEMENT_AXES
            and binding.state != "bound"
            and policy is None
        ):
            continue
        value = facet_axis_value(top, axis)
        if binding.state == "bound":
            selections[axis] = selection(axis, value, basis="bound", dispatch_facet_id=top.facet_id)
            continue
        if binding.state == "national_currency":
            assert binding.national_currency is not None  # `FacetBinding.__post_init__`.
            selections[axis] = select_national_currency(
                axis,
                binding.national_currency,
                dispatchable=shared_candidates,
                all_bindings=bindings,
            )
            continue
        # Keep request metadata on `FacetSelection` for the wire and currency-native validation.
        if binding.state == "request" and axis != "unit":
            raise MaterialisationUsageError(
                f"a request-state facet binding only applies to the unit axis, not {axis!r}"
            )
        request = binding.request if binding.state == "request" else None
        if request is not None:
            preferred = preferred_native_unit_selection(
                axis,
                request,
                shared_candidates,
                window=window,
                precedence=precedence,
                breadth=breadth,
                variable_breadth=variable_breadth,
            )
            if preferred is not None:
                selections[axis] = preferred
                continue
        if policy is not None:
            match = match_policy(policy, shared_pool, axis)
            if match is not None:
                selections[axis] = selection(
                    axis,
                    policy.resolved_ref,
                    basis="declared_default",
                    dispatch_facet_id=match.facet_id,
                    default_policy=policy.policy_node,
                    default_policy_version=policy.policy_version,
                    selection_reason=policy.selection_reason,
                    request=request,
                )
                if request is not None:
                    require_currency_native_unit(selections[axis].ref)
                continue
            log_declared_miss(policy, axis=axis, stat_vars=stat_vars)
        if value is None:
            if axis == "provenance" and requires_provenance:
                raise DefaultFacetUndefinedError(
                    "facet axis 'provenance' is unbound, no default policy is declared, and "
                    "the winning candidate carries no provenance",
                    facet_pointer="/facets/provenance",
                )
            reason = "absent_on_selected_facet"
        elif len(shared_candidates) == 1:
            reason = "sole_candidate"
        elif all(facet_axis_value(c, axis) == value for c in shared_candidates):
            reason = "most_observations"
        elif decided_by_precedence(top, shared_candidates, precedence):
            reason = "dfo_precedence"
        else:
            reason = "most_observations_over_disagreement"
        selections[axis] = selection(
            axis,
            value,
            basis="deployment_fallback",
            dispatch_facet_id=top.facet_id,
            default_policy=DEPLOYMENT_FACET_POLICY,
            default_policy_version=DEPLOYMENT_FACET_POLICY_VERSION,
            request=request,
            selection_reason=reason,
            ranked_values=ranked_values(
                ranked_pool, axis, reason=reason, window=window, breadth=breadth
            ),
        )
        if request is not None:
            require_currency_native_unit(selections[axis].ref)

    return selections


def _coherence_refusal(
    requests: Sequence[MaterialisationRequest],
    candidates: Sequence[Sequence[Facet]],
    members: Sequence[int],
    *,
    graph: GraphReader,
) -> FacetNotAvailableError:
    """Declared defaults resolve axes independently, so their combined refs may lack a joint
    candidate.
    """
    issues: list[MaterialisationIssue] = []
    for member in members:
        dispatchable = [c for c in candidates[member] if c.facet_id is not None]
        for axis in FACET_AXES:
            alternatives, truncated = capped_alternatives(dispatchable, axis, graph)
            issue = as_issue(
                axis,
                FacetNotAvailableError(
                    facet_pointer=f"/facets/{axis}",
                    alternatives=alternatives,
                    alternatives_truncated=truncated,
                ),
            )
            issue.member = requests[member].stat_var
            issues.append(issue)
    return FacetNotAvailableError(
        "the group's own shared facet selection resolved, but one or more "
        "members' probed candidates carry no facet matching it jointly",
        issues=tuple(issues),
    )


def group_breadth(
    probes: Sequence[MemberProbe], *, window: RequestedWindow | None
) -> SeriesCounts | None:
    counted = [b for probe in probes if (b := probe.breadth_in(window)) is not None]
    return summed_counts(counted) if counted else None


def group_variable_breadth(probes: Sequence[MemberProbe]) -> VariableBreadth:
    """Each facet's places across the members' whole variables, joined without reading it."""
    return joined_breadth([probe.variable_breadth for probe in probes])


@dataclass(frozen=True)
class GroupElection:
    """One group's election; per-member fields are in request order.

    `incoherent` lists members with the group's agreement key but no facet matching its selections,
    which the mint refuses. An index-sourced member lacking only a declared method is unserved.
    """

    election: FacetElection
    dispatch_ids: tuple[tuple[str, ...], ...]
    continuing_ids: tuple[tuple[str, ...], ...]
    uncounted: tuple[UncountedKind | None, ...] = ()
    incoherent: tuple[int, ...] = ()
    ranked_ids: tuple[str, ...] = ()

    @cached_property
    def unserved(self) -> tuple[int, ...]:
        return tuple(index for index, kind in enumerate(self.uncounted) if kind == "unserved")

    def selected(self, member: int) -> frozenset[str]:
        """Dispatch ids less those continuing the selected observation group."""
        return frozenset(self.dispatch_ids[member]) - frozenset(self.continuing_ids[member])

    def served(self, member: int, candidates: Sequence[Facet]) -> tuple[Facet, ...]:
        """The election's lead comes first, then the continuing facets."""
        continuing = set(self.continuing_ids[member])
        selected = self.selected(member)
        rank = {facet_id: index for index, facet_id in enumerate(self.ranked_ids)}
        return tuple(
            sorted(
                (c for c in candidates if c.facet_id in selected),
                key=lambda c: rank.get(c.facet_id or "", len(rank)),
            )
        ) + tuple(c for c in candidates if c.facet_id in continuing)


def elect_group(
    members: Sequence[Sequence[Facet]],
    *,
    stat_vars: Sequence[str],
    window: RequestedWindow | None,
    index_sourced: bool,
    requires_provenance: bool,
    bindings: Mapping[str, FacetBinding] | None = None,
    policies: Mapping[str, FacetDefaultPolicy | None] | None = None,
    electable: Sequence[Sequence[Facet]] | None = None,
    breadth: Mapping[str, int] | None = None,
    variable_breadth: VariableBreadth = None,
) -> GroupElection | None:
    """Elect the one group a definition's members serve under, or `None` without a candidate.

    Reads nothing but a pending `variable_breadth` a tie needs. `members` has each member's
    candidates as its dispatch reads them, in `stat_vars` order, and `electable` those the election
    may rank. The key serving the most members wins, then the cadence the most members have. Every
    member dispatches only at that cadence, so one group serves one observation period, and a member
    with no facet there serves nothing.
    """
    bindings = bindings or {}
    policies = policies or {}
    electable = members if electable is None else electable
    pool, holders = group_pool(electable, bindings=bindings, index_sourced=index_sourced)
    if not pool:
        return None
    ranked_pool = rank_pool(
        pool,
        stat_vars=stat_vars,
        window=window,
        declared=declared_in_pool(policies, pool),
        breadth=breadth,
        variable_breadth=variable_breadth,
        national_currency=binds_national_currency(bindings),
    )
    selections = _resolve_group_axis_selections(
        ranked_pool,
        pool,
        policies,
        stat_vars=stat_vars,
        bindings=bindings,
        index_sourced=index_sourced,
        requires_provenance=requires_provenance,
        window=window,
        breadth=breadth,
        variable_breadth=variable_breadth,
    )
    agreement_key = _agreement_key if index_sourced else _facet_id_key
    coherence = (
        {
            axis: selection
            for axis, selection in selections.items()
            if axis in _GROUP_AGREEMENT_AXES
            or bindings.get(axis, FacetBinding(state="unbound")).state == "bound"
        }
        if index_sourced
        else selections
    )
    incoherent = tuple(
        member
        for member in sorted(holders[agreement_key(ranked_pool.ranked[0])])
        if not joint_matches(electable[member], coherence)
    )
    election = group_election(
        members,
        selections,
        stat_vars=stat_vars,
        window=window,
        breadth=breadth,
        variable_breadth=variable_breadth,
    )
    return GroupElection(
        election=election,
        dispatch_ids=tuple(
            joint_dispatch_facet_ids(member, election, member=index)
            for index, member in enumerate(members)
        ),
        continuing_ids=tuple(
            continuing_facet_ids(member, election, member=index)
            for index, member in enumerate(members)
        ),
        uncounted=tuple(
            None
            if index in election.members
            else classify_uncounted(
                member, electable=member_electable, selections=election.selections, window=window
            )
            for index, (member, member_electable) in enumerate(zip(members, electable, strict=True))
        ),
        incoherent=incoherent,
        ranked_ids=tuple(c.facet_id for c in ranked_pool.ranked if c.facet_id is not None),
    )


def rank_group(
    members: Sequence[Sequence[Facet]],
    *,
    stat_vars: Sequence[str],
    window: RequestedWindow | None,
    index_sourced: bool,
    policies: Mapping[str, FacetDefaultPolicy | None] | None = None,
    breadth: Mapping[str, int] | None = None,
    variable_breadth: VariableBreadth = None,
) -> RankedPool | None:
    """The ranking `elect_group` runs with no axis bound, without cadence or continuation."""
    pool, _holders = group_pool(members, bindings={}, index_sourced=index_sourced)
    if not pool:
        return None
    return rank_pool(
        pool,
        stat_vars=stat_vars,
        window=window,
        declared=declared_in_pool(policies or {}, pool),
        breadth=breadth,
        variable_breadth=variable_breadth,
    )


def declared_in_pool(
    policies: Mapping[str, FacetDefaultPolicy | None], pool: Sequence[Facet]
) -> dict[str, str | None]:
    """A policy no candidate includes is absent, so the deployment ranking chooses that axis."""
    return {
        axis: policy.resolved_ref
        for axis, policy in policies.items()
        if policy is not None and match_policy(policy, pool, axis) is not None
    }


def elect_probes(
    probes: Mapping[str, MemberProbe],
    *,
    window: RequestedWindow | None,
    index_sourced: bool = False,
    policies: Mapping[str, FacetDefaultPolicy | None] | None = None,
    bindings: Mapping[str, FacetBinding] | None = None,
) -> GroupElection | None:
    """A top with no provenance serves, as these reads need not cite a source."""
    return elect_group(
        [probe.candidates for probe in probes.values()],
        stat_vars=list(probes),
        window=window,
        index_sourced=index_sourced,
        requires_provenance=False,
        bindings=bindings,
        policies=policies,
        breadth=group_breadth(list(probes.values()), window=window),
        variable_breadth=group_variable_breadth(list(probes.values())),
    )


def group_served(
    probes: Mapping[str, MemberProbe],
    *,
    window: RequestedWindow | None,
    index_sourced: bool = False,
    policies: Mapping[str, FacetDefaultPolicy | None] | None = None,
) -> dict[str, tuple[Facet, ...]]:
    group = elect_probes(probes, window=window, index_sourced=index_sourced, policies=policies)
    if group is None:
        return dict.fromkeys(probes, ())
    return {
        stat_var: group.served(index, probe.candidates)
        for index, (stat_var, probe) in enumerate(probes.items())
    }


def select_group_facets(
    requests: Sequence[MaterialisationRequest],
    candidates: Sequence[Sequence[Facet]],
    *,
    graph: GraphReader,
    breadth: Mapping[str, int] | None = None,
    variable_breadth: VariableBreadth = None,
) -> GroupElection:
    """The mint's election of one group across its members, who share one identity.

    Raises `FacetNotAvailableError` when a populated member lacks a bound ref, no member has the
    bound refs jointly, or a member of the group has no jointly matching facet. Raises
    `DatasetDisagreementError` as `dataset_candidates` does.
    """
    electable = [
        dataset_candidates(request, member_candidates)
        for request, member_candidates in zip(requests, candidates, strict=True)
    ]
    members = [read_as_datasets(member_candidates) for member_candidates in candidates]
    _check_bound_axes(requests, electable, graph=graph)
    group = elect_group(
        members,
        stat_vars=[request.stat_var for request in requests],
        window=requests[0].window,
        index_sourced=_group_is_index_sourced(requests),
        requires_provenance=_group_requires_provenance(requests),
        bindings=requests[0].facet_bindings,
        policies=_group_declared_policies(requests, electable, graph=graph),
        electable=electable,
        breadth=breadth,
        variable_breadth=variable_breadth,
    )
    if group is None:
        raise _no_group_refusal(electable, graph=graph)
    if group.incoherent:
        raise _coherence_refusal(requests, electable, group.incoherent, graph=graph)
    return group


def group_election(
    members: Sequence[Sequence[Facet]],
    selections: Mapping[str, FacetSelection],
    *,
    stat_vars: Sequence[str],
    window: RequestedWindow | None,
    breadth: Mapping[str, int] | None = None,
    variable_breadth: VariableBreadth = None,
) -> FacetElection:
    election = facet_election(
        selections,
        matching=_merged_joint_matches(members, selections),
        member_matches=[joint_matches(member, selections) for member in members],
        cadence_of=cadences_by_member(members),
        stat_vars=stat_vars,
        window=window,
        breadth=breadth,
        variable_breadth=variable_breadth,
    )
    return continued_election(election, members, window=window, breadth=breadth)


def _merged_joint_matches(
    candidates: Sequence[Sequence[Facet]], selections: Mapping[str, FacetSelection]
) -> list[Facet]:
    """The shared pool can lack these when declared defaults resolve apart."""
    by_id: dict[str | None, list[Facet]] = {}
    for member_candidates in candidates:
        for facet in joint_matches(member_candidates, selections):
            by_id.setdefault(facet.facet_id, []).append(facet)
    return [merge_facets(facets) for facets in by_id.values()]


def as_issue(axis: str, exc: MaterialisationError) -> MaterialisationIssue:
    """`truncated` appears only with alternatives, as on the wire."""
    alternatives = exc.alternatives
    truncated = isinstance(exc, FacetNotAvailableError) and exc.alternatives_truncated
    if alternatives is not None and len(alternatives) > MAX_ALTERNATIVES_PER_ISSUE:
        alternatives = alternatives[:MAX_ALTERNATIVES_PER_ISSUE]
        truncated = True
    return MaterialisationIssue(
        axis=axis,
        pointer=exc.facet_pointer,
        alternatives=alternatives,
        truncated=(truncated if alternatives is not None else None),
        code=exc.code,
        detail=str(exc) or None,
    )
