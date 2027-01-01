from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from typing import Final, Literal

from dfo_data_tools.datacommons.graph.wire.facets import Facet, FacetDefaultPolicy
from dfo_data_tools.materialise.facets.candidates import (
    DEPLOYMENT_FACET_POLICY,
    DEPLOYMENT_FACET_POLICY_VERSION,
    FACET_AXES,
    MAX_ALTERNATIVES_PER_ISSUE,
    BreadthUnread,
    FacetBinding,
    NationalCurrency,
    PendingBreadth,
    RankedValue,
    UnitRequest,
    VariableBreadth,
    merge_facets,
)
from dfo_data_tools.materialise.facets.facets import (
    Cadence,
    RankedPool,
    act_on_unread,
    at_cadence,
    binds_national_currency,
    cadence_breadth_decides,
    continuation,
    currency_native_matches,
    decided_by_precedence,
    dfo_precedence,
    facet_axis_value,
    fallback_pool,
    is_iso_currency,
    joined_counts,
    leading_keys,
    logger,
    overlaps_window,
    rank_candidates,
    rank_groups,
    ranked_facets,
    ranking_groups,
    read_breadth,
    require_currency_native_unit,
    unit_request_ref,
    years_in_window,
)
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.materialise.vocabulary.continued_series import ContinuedSeries
from dfo_data_tools.materialise.vocabulary.errors import (
    DefaultFacetUndefinedError,
    FacetNotAvailableError,
    MaterialisationUsageError,
)
from dfo_data_tools.materialise.vocabulary.window import RequestedWindow
from dfo_data_tools.platform.runtime.lru_memo import LruMemo
from dfo_data_tools.platform.wire.named import cut
from dfo_data_tools.platform.wire.problem import Alternative


@dataclass(frozen=True)
class FacetSelection:
    axis: str
    # `None` means the facet lacks this axis value. Dispatch filters for nulls to keep rows aligned.
    ref: str | None
    basis: Literal["bound", "declared_default", "deployment_fallback"]
    default_policy: str | None
    default_policy_version: str | None
    selection_reason: str | None
    dispatch_facet_id: str
    request: UnitRequest | None = None
    # On `measurementMethod`, the estimated method serving the years past the selected group.
    continued_by: str | None = None
    # On `unit` under a national-currency binding: every unit is admitted and `ref` is `None`.
    national_currency: NationalCurrency | None = None
    ranked_values: tuple[RankedValue, ...] = ()

    def admits(self, value: str | None) -> bool:
        return (
            self.national_currency is not None
            or value == self.ref
            or (self.continued_by is not None and value == self.continued_by)
        )

    def as_grammar_facet(self) -> dict[str, object]:
        """`content_version.facet_preimage`'s shape. Skip entries whose `ref` is `None`.

        The grammar rejects null refs, and content-version identity uses one default basis for graph
        and deployment policies. A unit request's `ref` is the requested conversion, not the native
        unit.
        """
        if self.request is not None:
            return {"axis": self.axis, "ref": unit_request_ref(self.request), "basis": "bound"}
        if self.national_currency is not None:
            return {
                "axis": self.axis,
                "ref": {"national_currency": {"role": self.national_currency.role}},
                "basis": "bound",
            }
        grammar_basis = "declared_default" if self.basis == "deployment_fallback" else self.basis
        return {"axis": self.axis, "ref": self.ref, "basis": grammar_basis}

    def as_trace_entry(self) -> dict[str, object]:
        return {
            "axis": self.axis,
            "ref": self.ref,
            "basis": self.basis,
            "default_policy": self.default_policy,
            "default_policy_version": self.default_policy_version,
            "selection_reason": self.selection_reason,
            "dispatch_facet_id": self.dispatch_facet_id,
        }

    def choice_entry(self) -> dict[str, object] | None:
        if not self.ranked_values:
            return None
        return {
            "axis": self.axis,
            "candidates": [value.as_trace_entry() for value in self.ranked_values],
        }


def _declared_refs(
    policies: Mapping[str, FacetDefaultPolicy | None],
    dispatchable: Sequence[Facet],
    all_bindings: Mapping[str, FacetBinding],
    *,
    except_axis: str,
) -> dict[str, str | None]:
    refs: dict[str, str | None] = {}
    for axis, policy in policies.items():
        if axis == except_axis or policy is None:
            continue
        state = all_bindings.get(axis, FacetBinding(state="unbound")).state
        pool = (
            narrow_by_bound_axes_only(dispatchable, all_bindings)
            if state == "unbound"
            else _narrow_by_bound_axes(dispatchable, all_bindings)
        )
        if match_policy(policy, pool, axis) is not None:
            refs[axis] = policy.resolved_ref
    return refs


def rank_pool(
    candidates: Sequence[Facet],
    *,
    stat_vars: Iterable[str],
    window: RequestedWindow | None,
    breadth: Mapping[str, int] | None = None,
    declared: Mapping[str, str | None] | None = None,
    variable_breadth: VariableBreadth = None,
    national_currency: bool = False,
) -> RankedPool:
    """The one deployment-fallback election, for members, unit requests, groups and Search alike.

    It ranks on fields every probe has, so a search answer and a mint of its Spec under the same
    window serve the same facet.
    """
    pool = tuple(fallback_pool(candidates, declared or {}, window=window))
    groups = ranking_groups(
        pool, window=window, breadth=breadth, national_currency=national_currency
    )
    precedence = dfo_precedence(stat_vars, pool, groups=groups, breadth=breadth)
    ranked = rank_groups(
        groups,
        window=window,
        precedence=precedence,
        breadth=breadth,
        variable_breadth=variable_breadth,
        national_currency=national_currency,
    )
    return RankedPool(
        pool=pool, precedence=precedence, ranked=ranked_facets(ranked), groups=tuple(groups)
    )


def continues_selection(selection: FacetSelection) -> bool:
    return selection.basis != "bound"


def continued_election(
    election: FacetElection,
    members: Sequence[Sequence[Facet]],
    *,
    window: RequestedWindow | None,
    breadth: Mapping[str, int] | None = None,
) -> FacetElection:
    """Set `continued_by` to the method that continues the served observation group, if any.

    A group's copies of a facet id are merged, so it continues as a request naming all its places
    does.
    """
    selection = election.selections.get("measurementMethod")
    if selection is None or not continues_selection(selection):
        return election
    by_id: dict[str, list[Facet]] = {}
    for member, candidates in enumerate(members):
        for c in candidates:
            if c.facet_id is not None and election.serves(c.facet_id, member=member):
                by_id.setdefault(c.facet_id, []).append(c)
    held = [merge_facets(copies) for copies in by_id.values()]
    continuing = continuation(
        joint_matches(held, election.selections),
        held,
        window=window,
        serves=lambda _facet_id: True,
        breadth=breadth,
    )
    if not continuing:
        return election
    continued = replace(selection, continued_by=continuing[0].measurement_method)
    return replace(election, selections={**election.selections, "measurementMethod": continued})


def selected_continued_series(
    selections: Mapping[str, FacetSelection],
) -> tuple[ContinuedSeries, ...]:
    """Must match what `continued_series_of_trace` reads back from the trace these selections write."""
    method = selections.get("measurementMethod")
    if method is None or method.continued_by is None:
        return ()
    provenance = selections.get("provenance")
    return (
        ContinuedSeries(
            method=method.continued_by,
            continues=method.ref,
            provenance=None if provenance is None else provenance.ref,
        ),
    )


def select_facet(
    axis: str,
    binding: FacetBinding,
    *,
    candidates: Sequence[Facet],
    graph: GraphReader,
    stat_var: str,
    window: RequestedWindow | None,
    all_bindings: Mapping[str, FacetBinding] = {},
    policies: Mapping[str, FacetDefaultPolicy | None],
    breadth: Mapping[str, int] | None = None,
    variable_breadth: VariableBreadth = None,
    requires_provenance: bool = True,
) -> FacetSelection:
    """Resolve one axis, raising at most one refusal.

    A bound ref or declared default ignores `window`, and a declared default wins before window
    narrowing on every axis. A declared ref no candidate includes is logged and the axis ranks
    without it. Raises `MaterialisationUsageError` for a request binding off `unit`, and
    `DefaultFacetUndefinedError` for an empty pool or, under `requires_provenance`, no provenance. A
    missing method or unit is `ref=None`. The caller checks cross-axis fit.
    """
    dispatchable = [c for c in candidates if c.facet_id is not None]

    if binding.state == "bound":
        return select_bound_facet(axis, binding.ref, candidates=dispatchable, graph=graph)

    if binding.state == "request":
        if axis != "unit":
            raise MaterialisationUsageError(
                f"a request-state facet binding only applies to the unit axis, not {axis!r}"
            )
        return _select_unit_request(
            axis,
            binding,
            dispatchable=dispatchable,
            all_bindings=all_bindings,
            graph=graph,
            stat_var=stat_var,
            window=window,
            policies=policies,
            breadth=breadth,
            variable_breadth=variable_breadth,
        )

    if binding.state == "national_currency":
        assert binding.national_currency is not None  # `FacetBinding.__post_init__`.
        return select_national_currency(
            axis, binding.national_currency, dispatchable=dispatchable, all_bindings=all_bindings
        )

    policy = policies.get(axis)
    if policy is not None:
        match = match_policy(policy, narrow_by_bound_axes_only(dispatchable, all_bindings), axis)
        if match is not None:
            return selection(
                axis,
                policy.resolved_ref,
                basis="declared_default",
                dispatch_facet_id=match.facet_id,
                default_policy=policy.policy_node,
                default_policy_version=policy.policy_version,
                selection_reason=policy.selection_reason,
            )
        log_declared_miss(policy, axis=axis, stat_vars=[stat_var])

    viable = _narrow_by_bound_axes(dispatchable, all_bindings)
    if not viable:
        raise DefaultFacetUndefinedError(
            f"facet axis {axis!r} is unbound, no default policy is declared, and no "
            "probed candidate has any observations",
            facet_pointer=f"/facets/{axis}",
        )
    declared = _declared_refs(policies, dispatchable, all_bindings, except_axis=axis)
    national_currency = binds_national_currency(all_bindings)
    ranked_pool = rank_pool(
        viable,
        stat_vars=[stat_var],
        window=window,
        declared=declared,
        breadth=breadth,
        variable_breadth=variable_breadth,
        national_currency=national_currency,
    )
    viable, precedence, top = ranked_pool.pool, ranked_pool.precedence, ranked_pool.ranked[0]
    value = facet_axis_value(top, axis)
    if value is None:
        if axis == "provenance" and requires_provenance:
            raise DefaultFacetUndefinedError(
                "facet axis 'provenance' is unbound, no default policy is declared, and "
                "the winning candidate carries no provenance",
                facet_pointer="/facets/provenance",
            )
        return selection(
            axis,
            None,
            basis="deployment_fallback",
            dispatch_facet_id=top.facet_id,
            default_policy=DEPLOYMENT_FACET_POLICY,
            default_policy_version=DEPLOYMENT_FACET_POLICY_VERSION,
            selection_reason="absent_on_selected_facet",
        )
    if len(viable) == 1:
        reason = "sole_candidate"
    elif all(facet_axis_value(c, axis) == value for c in viable):
        reason = "most_observations"
    elif decided_by_precedence(top, viable, precedence):
        reason = "dfo_precedence"
    else:
        reason = "most_observations_over_disagreement"
    return selection(
        axis,
        value,
        basis="deployment_fallback",
        dispatch_facet_id=top.facet_id,
        default_policy=DEPLOYMENT_FACET_POLICY,
        default_policy_version=DEPLOYMENT_FACET_POLICY_VERSION,
        selection_reason=reason,
        ranked_values=ranked_values(
            ranked_pool, axis, reason=reason, window=window, breadth=breadth
        ),
    )


def select_national_currency(
    axis: str,
    national_currency: NationalCurrency,
    *,
    dispatchable: Sequence[Facet],
    all_bindings: Mapping[str, FacetBinding],
) -> FacetSelection:
    """The selection admits every unit of the candidates, already narrowed to each place's currency.

    Raises `MaterialisationUsageError` off the unit axis and `FacetNotAvailableError` when no
    candidate remains.
    """
    if axis != "unit":
        raise MaterialisationUsageError(
            f"a national_currency facet binding only applies to the unit axis, not {axis!r}"
        )
    viable = narrow_by_bound_axes_only(dispatchable, all_bindings)
    if not viable:
        raise FacetNotAvailableError(
            "facet axis 'unit' binds each place's national currency, and no candidate the "
            "bound axes admit holds observations in one",
            facet_pointer="/facets/unit",
        )
    return replace(
        selection(
            axis,
            None,
            basis="bound",
            dispatch_facet_id=viable[0].facet_id,
            selection_reason="national_currency",
        ),
        national_currency=national_currency,
    )


def select_bound_facet(
    axis: str, ref: str | None, *, candidates: Sequence[Facet], graph: GraphReader
) -> FacetSelection:
    """A bound ref ignores declared defaults and the window. Raises `FacetNotAvailableError` when
    unavailable.
    """
    dispatchable = [c for c in candidates if c.facet_id is not None]
    match = next((c for c in dispatchable if facet_axis_value(c, axis) == ref), None)
    if match is not None:
        return selection(axis, ref, basis="bound", dispatch_facet_id=match.facet_id)
    alternatives, alternatives_truncated = capped_alternatives(dispatchable, axis, graph)
    bound_to = repr(cut(ref)) if ref is not None else "no declared value"
    raise FacetNotAvailableError(
        f"facet axis {axis!r} bound to {bound_to}, which has no observations",
        facet_pointer=f"/facets/{axis}",
        alternatives=alternatives,
        alternatives_truncated=alternatives_truncated,
    )


def _select_unit_request(
    axis: str,
    binding: FacetBinding,
    *,
    dispatchable: Sequence[Facet],
    all_bindings: Mapping[str, FacetBinding],
    graph: GraphReader,
    stat_var: str,
    window: RequestedWindow | None,
    policies: Mapping[str, FacetDefaultPolicy | None],
    breadth: Mapping[str, int] | None,
    variable_breadth: VariableBreadth,
) -> FacetSelection:
    """Resolve a unit request over the pool the sibling axes choose from, so they stay consistent.

    Raises `FacetNotAvailableError` for an empty pool and `NonCurrencyUnitError` for a result that
    is not a currency. That the currency is a live `CurrencyUnit` is verified later.
    """
    request = binding.request
    assert request is not None  # `FacetBinding.__post_init__` guarantees this.
    viable = _narrow_by_bound_axes(dispatchable, all_bindings)
    if not viable:
        alternatives, alternatives_truncated = capped_alternatives(dispatchable, axis, graph)
        raise FacetNotAvailableError(
            f"facet axis {axis!r} requests a unit conversion, but narrowing by the "
            "request's other bound axes leaves no probed candidate",
            facet_pointer=f"/facets/{axis}",
            alternatives=alternatives,
            alternatives_truncated=alternatives_truncated,
        )
    declared = _declared_refs(policies, dispatchable, all_bindings, except_axis=axis)
    ranked_pool = rank_pool(
        viable,
        stat_vars=[stat_var],
        window=window,
        declared=declared,
        breadth=breadth,
        variable_breadth=variable_breadth,
    )
    in_window, precedence = ranked_pool.pool, ranked_pool.precedence
    selection = preferred_native_unit_selection(
        axis,
        request,
        in_window,
        window=window,
        precedence=precedence,
        breadth=breadth,
        variable_breadth=variable_breadth,
    )
    if selection is None:
        selection = _select_unit_request_default(
            axis,
            viable,
            ranked_pool,
            request,
            policy=policies.get(axis),
            window=window,
            breadth=breadth,
        )
    require_currency_native_unit(selection.ref)
    return selection


def preferred_native_unit_selection(
    axis: str,
    request: UnitRequest,
    candidates: Sequence[Facet],
    *,
    window: RequestedWindow | None,
    precedence: frozenset[str],
    breadth: Mapping[str, int] | None,
    variable_breadth: VariableBreadth,
) -> FacetSelection | None:
    """Prefers `Currency<T>` over a `CurrencyUnitOfMeasure` unit such as `USDollar`. `None` for role
    currencies, constant prices or no match.
    """
    if request.prices != "current" or not is_iso_currency(request.currency):
        return None
    matching = currency_native_matches(candidates, axis, request.currency)
    if not matching:
        return None
    top = rank_candidates(
        matching,
        window=window,
        precedence=precedence,
        breadth=breadth,
        variable_breadth=variable_breadth,
    )[0]
    return selection(
        axis,
        facet_axis_value(top, axis),
        basis="deployment_fallback",
        dispatch_facet_id=top.facet_id,
        default_policy=DEPLOYMENT_FACET_POLICY,
        default_policy_version=DEPLOYMENT_FACET_POLICY_VERSION,
        selection_reason="native_currency_preferred",
        request=request,
    )


def _select_unit_request_default(
    axis: str,
    viable: Sequence[Facet],
    ranked_pool: RankedPool,
    request: UnitRequest,
    *,
    policy: FacetDefaultPolicy | None,
    window: RequestedWindow | None,
    breadth: Mapping[str, int] | None,
) -> FacetSelection:
    if policy is not None:
        match = match_policy(policy, viable, axis)
        if match is not None:
            return selection(
                axis,
                policy.resolved_ref,
                basis="declared_default",
                dispatch_facet_id=match.facet_id,
                default_policy=policy.policy_node,
                default_policy_version=policy.policy_version,
                selection_reason=policy.selection_reason,
                request=request,
            )
    in_window, precedence = ranked_pool.pool, ranked_pool.precedence
    top = ranked_pool.ranked[0]
    value = facet_axis_value(top, axis)
    if value is None:
        reason = "absent_on_selected_facet"
    elif len(in_window) == 1:
        reason = "sole_candidate"
    elif all(facet_axis_value(c, axis) == value for c in in_window):
        reason = "most_observations"
    elif decided_by_precedence(top, in_window, precedence):
        reason = "dfo_precedence"
    else:
        reason = "most_observations_over_disagreement"
    return selection(
        axis,
        value,
        basis="deployment_fallback",
        dispatch_facet_id=top.facet_id,
        default_policy=DEPLOYMENT_FACET_POLICY,
        default_policy_version=DEPLOYMENT_FACET_POLICY_VERSION,
        selection_reason=reason,
        request=request,
        ranked_values=ranked_values(
            ranked_pool, axis, reason=reason, window=window, breadth=breadth
        ),
    )


def narrow_by_bound_axes_only(
    dispatchable: Sequence[Facet], all_bindings: Mapping[str, FacetBinding]
) -> list[Facet]:
    """Group selection intersects member candidates before currency preference, which applied per
    member could remove a facet the group shares.
    """
    viable = list(dispatchable)
    for bound_axis in FACET_AXES:
        binding = all_bindings.get(bound_axis, FacetBinding(state="unbound"))
        if binding.state == "bound":
            viable = [c for c in viable if facet_axis_value(c, bound_axis) == binding.ref]
    return viable


def narrow_by_currency_native_request(
    viable: Sequence[Facet], all_bindings: Mapping[str, FacetBinding]
) -> list[Facet]:
    """Groups apply this after member pools intersect."""
    unit_binding = all_bindings.get("unit", FacetBinding(state="unbound"))
    if unit_binding.state == "request":
        request = unit_binding.request
        assert request is not None  # `FacetBinding.__post_init__` guarantees this.
        if request.prices == "current" and is_iso_currency(request.currency):
            currency_matched = currency_native_matches(viable, "unit", request.currency)
            if currency_matched:
                return currency_matched
    return list(viable)


def _narrow_by_bound_axes(
    dispatchable: Sequence[Facet], all_bindings: Mapping[str, FacetBinding]
) -> list[Facet]:
    """Every deployment-fallback axis uses this pool, so they choose a facet compatible with the
    unit request.
    """
    viable = narrow_by_bound_axes_only(dispatchable, all_bindings)
    return narrow_by_currency_native_request(viable, all_bindings)


def joint_matches(
    candidates: Sequence[Facet], selections: Mapping[str, FacetSelection]
) -> list[Facet]:
    """Candidates matching every selected ref at once, as per-axis witnesses can miss any joint
    match.
    """
    return [
        c
        for c in candidates
        if c.facet_id is not None
        and all(
            selection.admits(facet_axis_value(c, axis)) for axis, selection in selections.items()
        )
    ]


def facets_in_window(
    candidates: Sequence[Facet],
    *,
    selections: Mapping[str, FacetSelection],
    window: RequestedWindow | None,
) -> bool | None:
    """`None` when no candidate matches jointly."""
    matches = joint_matches(candidates, selections)
    if not matches:
        return None
    return any(overlaps_window(facet, window=window) for facet in matches)


def joint_dispatch_facet_ids(
    candidates: Sequence[Facet], election: FacetElection, *, member: int
) -> tuple[str, ...]:
    """Empty when no candidate matches jointly at the election's cadence."""
    return tuple(
        sorted(
            {
                c.facet_id
                for c in joint_matches(candidates, election.selections)
                # Narrows the type.
                if c.facet_id is not None and election.serves(c.facet_id, member=member)
            }
        )
    )


def continuing_facet_ids(
    candidates: Sequence[Facet], election: FacetElection, *, member: int
) -> tuple[str, ...]:
    method = election.selections.get("measurementMethod")
    if method is None or method.continued_by is None:
        return ()
    by_id = {c.facet_id: c for c in candidates}
    return tuple(
        facet_id
        for facet_id in joint_dispatch_facet_ids(candidates, election, member=member)
        if by_id[facet_id].measurement_method == method.continued_by
    )


@dataclass(frozen=True)
class FacetElection:
    """An election's selections and cadence, so dispatch, preview and currency signals read one
    decision.

    `cadence` is `None` when no candidate matches jointly. `members` are the indexes counted for it,
    and a group member outside them serves nothing.
    """

    selections: dict[str, FacetSelection]
    cadence: Cadence | None
    cadence_of: tuple[Mapping[str, Cadence], ...]
    members: frozenset[int] = frozenset()

    def serves(self, facet_id: str, *, member: int) -> bool:
        return at_cadence(facet_id, cadence=self.cadence, cadence_of=self.cadence_of[member])


def dispatch_cadence(
    matching: Sequence[Facet],
    *,
    member_matches: Sequence[Sequence[Facet]],
    cadence_of: Sequence[Mapping[str, Cadence]],
    stat_vars: Iterable[str],
    window: RequestedWindow | None,
    breadth: Mapping[str, int] | None,
    variable_breadth: VariableBreadth = None,
    national_currency: bool = False,
) -> tuple[Facet, Cadence, frozenset[int]] | None:
    """The cadence the election dispatches, its top facet and the members counted, else `None`.

    The cadence available to the most members wins, then the better-ranked copy, then the earliest
    member. Dispatching two cadences would put `2019` and `2019-01` into one observation group.
    """
    if not matching:
        return None
    pool = rank_pool(
        matching,
        stat_vars=stat_vars,
        window=window,
        breadth=breadth,
        variable_breadth=variable_breadth,
        national_currency=national_currency,
    )
    ranked = pool.ranked
    kept = {facet.facet_id for facet in ranked}
    held = [[f for f in facets if f.facet_id in kept] for facets in member_matches]
    if any(overlaps_window(f, window=window) for facets in held for f in facets):
        held = [[f for f in facets if overlaps_window(f, window=window)] for facets in held]
    members_at: dict[Cadence, list[int]] = {}
    cadences_by_facet_id: dict[str, set[Cadence]] = {}
    for member, (facets, cadences) in enumerate(zip(held, cadence_of, strict=True)):
        seen_cadences: set[Cadence] = set()
        for facet in facets:
            if facet.facet_id is None:
                continue
            cadence = cadences.get(facet.facet_id)
            if cadence is None:
                continue
            cadences_by_facet_id.setdefault(facet.facet_id, set()).add(cadence)
            if cadence not in seen_cadences:
                members_at.setdefault(cadence, []).append(member)
                seen_cadences.add(cadence)
    if not members_at:
        return None
    if isinstance(variable_breadth, PendingBreadth | BreadthUnread) and (
        decided := cadence_breadth_decides(
            ranked,
            members_at=members_at,
            cadences_by_facet_id=cadences_by_facet_id,
            leading_keys=partial(
                leading_keys, window=window, precedence=pool.precedence, breadth=breadth
            ),
        )
    ):
        read = read_breadth(variable_breadth)
        if isinstance(read, Mapping):
            ranked = rank_candidates(
                pool.pool,
                window=window,
                precedence=pool.precedence,
                breadth=breadth,
                variable_breadth=read,
                national_currency=national_currency,
            )
        else:
            act_on_unread(read, decided)
    rank_of: dict[Cadence, int] = {}
    top_by_cadence: dict[Cadence, Facet] = {}
    for position, facet in enumerate(ranked):
        for cadence in cadences_by_facet_id.get(facet.facet_id, ()):
            rank_of.setdefault(cadence, position)
            top_by_cadence.setdefault(cadence, facet)
    cadence = min(
        members_at,
        key=lambda one: (-len(members_at[one]), rank_of.get(one, len(ranked)), members_at[one][0]),
    )
    return top_by_cadence[cadence], cadence, frozenset(members_at[cadence])


def facet_election(
    selections: Mapping[str, FacetSelection],
    *,
    matching: Sequence[Facet],
    member_matches: Sequence[Sequence[Facet]],
    cadence_of: Sequence[Mapping[str, Cadence]],
    stat_vars: Iterable[str],
    window: RequestedWindow | None,
    breadth: Mapping[str, int] | None,
    variable_breadth: VariableBreadth = None,
) -> FacetElection:
    """Re-points each selection's `dispatch_facet_id` to the ranking's top facet at the cadence, as
    a bound or declared witness can sit at another cadence.
    """
    cadence_of = tuple(cadence_of)
    unit = selections.get("unit")
    decided = dispatch_cadence(
        matching,
        member_matches=member_matches,
        cadence_of=cadence_of,
        stat_vars=stat_vars,
        window=window,
        breadth=breadth,
        variable_breadth=variable_breadth,
        national_currency=unit is not None and unit.national_currency is not None,
    )
    if decided is None:
        return FacetElection(selections=dict(selections), cadence=None, cadence_of=cadence_of)
    top, cadence, members = decided
    assert top.facet_id is not None  # `dispatch_cadence` returns a facet at a cadence.
    matching_ids = {c.facet_id for c in matching if c.facet_id is not None}
    served = {
        facet_id
        for member_cadences in cadence_of
        for facet_id, member_cadence in member_cadences.items()
        if member_cadence == cadence and facet_id in matching_ids
    }
    return FacetElection(
        selections={
            axis: selection
            if selection.dispatch_facet_id in served
            else replace(selection, dispatch_facet_id=top.facet_id)
            for axis, selection in selections.items()
        },
        cadence=cadence,
        cadence_of=cadence_of,
        members=members,
    )


def match_policy(
    policy: FacetDefaultPolicy, candidates: Sequence[Facet], axis: str
) -> Facet | None:
    return next((c for c in candidates if facet_axis_value(c, axis) == policy.resolved_ref), None)


DECLARED_MISSES_LOGGED: Final[LruMemo[tuple[str, str, str], bool]] = LruMemo(16_384)
"""So that a miss logs once per StatVar however often its plans re-elect."""


_DECLARED_MISS_NAMED: Final[int] = 3


def log_declared_miss(policy: FacetDefaultPolicy, *, axis: str, stat_vars: Sequence[str]) -> None:
    """Logs a declared default no candidate includes, once per `StatVar` per process."""
    unlogged = []
    for stat_var in stat_vars:
        key = (stat_var, axis, policy.resolved_ref)
        if DECLARED_MISSES_LOGGED.get(key) is None:
            DECLARED_MISSES_LOGGED.put(key, True)
            unlogged.append(stat_var)
    if not unlogged:
        return
    logger.info(
        "declared default %s=%s (%s) is on no candidate of %d StatVars (%s); the deployment "
        "ranking chooses",
        axis,
        policy.resolved_ref,
        policy.policy_node,
        len(unlogged),
        ", ".join(unlogged[:_DECLARED_MISS_NAMED]),
    )


def selection(
    axis: str,
    ref: str | None,
    *,
    basis: Literal["bound", "declared_default", "deployment_fallback"],
    dispatch_facet_id: str | None,
    default_policy: str | None = None,
    default_policy_version: str | None = None,
    selection_reason: str | None = None,
    request: UnitRequest | None = None,
    ranked_values: tuple[RankedValue, ...] = (),
) -> FacetSelection:
    # A null `ref` is valid.
    assert dispatch_facet_id is not None
    return FacetSelection(
        axis=axis,
        ref=ref,
        basis=basis,
        default_policy=default_policy,
        default_policy_version=default_policy_version,
        selection_reason=selection_reason,
        dispatch_facet_id=dispatch_facet_id,
        request=request,
        ranked_values=ranked_values,
    )


def ranked_values(
    ranked_pool: RankedPool,
    axis: str,
    *,
    reason: str,
    window: RequestedWindow | None,
    breadth: Mapping[str, int] | None,
) -> tuple[RankedValue, ...]:
    """Empty unless `reason` is `most_observations_over_disagreement`.

    A joined candidate reports the years, count and places of the whole join under its lead's value.
    """
    if reason != "most_observations_over_disagreement":
        return ()
    groups = {id(group.lead): group for group in ranked_pool.groups}
    places = joined_counts(ranked_pool.groups, breadth)
    by_value: dict[str | None, RankedValue] = {}
    for facet in ranked_pool.ranked:
        group = groups.get(id(facet))
        value = facet_axis_value(facet, axis)
        if group is None or value in by_value:
            continue
        by_value[value] = RankedValue(
            ref=value,
            places=None if places is None else places.get(facet.facet_id or "", 0),
            years=(
                years_in_window(group.joined, window=window)
                if window is not None and window.kind == "range"
                else None
            ),
            observations=group.joined.obs_count,
        )
    return tuple(by_value.values())


def capped_alternatives(
    candidates: Sequence[Facet], axis: str, graph: GraphReader
) -> tuple[list[Alternative], bool]:
    """Dedupes before capping, so truncation is known without extra label lookups."""
    values = list(
        dict.fromkeys(v for c in candidates if (v := facet_axis_value(c, axis)) is not None)
    )
    truncated = len(values) > MAX_ALTERNATIVES_PER_ISSUE
    # Capped after deduplication, or distinct values could be dropped, and before the label lookups.
    values = values[:MAX_ALTERNATIVES_PER_ISSUE]
    return [Alternative(ref=v, label=graph.node_label(v) or v) for v in values], truncated
