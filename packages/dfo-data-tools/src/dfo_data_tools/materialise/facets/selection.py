from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from typing import Final, Literal, cast

from dfo_data_tools.datacommons.graph.wire.facets import Facet, FacetDefaultPolicy
from dfo_data_tools.materialise.facets.candidates import (
    _MAX_ALTERNATIVES_PER_ISSUE,
    DEPLOYMENT_FACET_POLICY,
    DEPLOYMENT_FACET_POLICY_VERSION,
    FACET_AXES,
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
    _act_on_unread,
    _cadence_breadth_decides,
    _decided_by_precedence,
    _is_iso_currency,
    _joined_counts,
    _leading_keys,
    _rank_groups,
    _ranked_facets,
    _ranking_groups,
    _read_breadth,
    _require_currency_native_unit,
    _unit_request_ref,
    at_cadence,
    binds_national_currency,
    continuation,
    currency_native_matches,
    dfo_precedence,
    facet_axis_value,
    fallback_pool,
    logger,
    overlaps_window,
    rank_candidates,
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
    # `None` means the selected facet lacks this axis value. Dispatch filters for null values
    # to keep rows aligned with the selection.
    ref: str | None
    # Distinguishes this deployment's fallback policy from a graph-declared default.
    basis: Literal["bound", "declared_default", "deployment_fallback"]
    default_policy: str | None
    default_policy_version: str | None
    selection_reason: str | None
    dispatch_facet_id: str
    # Unit conversion request, or `None` for non-request and non-unit selections.
    request: UnitRequest | None = None
    # On the `measurementMethod` axis, the estimated method whose facets serve the window's
    # years past the selected observation group (`continuation`), or `None` when nothing continues it.
    continued_by: str | None = None
    # On the `unit` axis under a national-currency binding, the binding. The selection then
    # admits every unit (`admits`), `ref` is `None`, and the probe admits only
    # the currency of each place (`national_currency.narrow_to_national_currency`).
    national_currency: NationalCurrency | None = None
    # Under `most_observations_over_disagreement`, each distinct value on this axis in rank
    # order, the selected one first. Empty under every other reason.
    ranked_values: tuple[RankedValue, ...] = ()

    def admits(self, value: str | None) -> bool:
        """Whether a facet or row with `value` on this axis matches the selection: its
        ref, its `continued_by`, or any value under a national-currency binding."""
        return (
            self.national_currency is not None
            or value == self.ref
            or (self.continued_by is not None and value == self.continued_by)
        )

    def as_grammar_facet(self) -> dict[str, object]:
        """Projects to `content_version.facet_preimage`'s `{axis, ref,
        basis}` shape. The caller must skip an entry whose `ref is None`.
        The grammar rejects null refs and maps `deployment_fallback` to `declared_default`.
        Content-version identity uses one default basis for graph and deployment policies.

        A unit request uses its requested currency, prices, and base year as `ref`, with
        `basis="bound"`. The trace keeps the resolved native unit in `ref`. The preimage
        tracks the requested conversion.
        """
        if self.request is not None:
            return {"axis": self.axis, "ref": _unit_request_ref(self.request), "basis": "bound"}
        if self.national_currency is not None:
            return {
                "axis": self.axis,
                "ref": {"national_currency": {"role": self.national_currency.role}},
                "basis": "bound",
            }
        grammar_basis = "declared_default" if self.basis == "deployment_fallback" else self.basis
        return {"axis": self.axis, "ref": self.ref, "basis": grammar_basis}

    def as_trace_entry(self) -> dict[str, object]:
        """The full 7-key wire shape."""
        return {
            "axis": self.axis,
            "ref": self.ref,
            "basis": self.basis,
            "default_policy": self.default_policy,
            "default_policy_version": self.default_policy_version,
            "selection_reason": self.selection_reason,
            "dispatch_facet_id": self.dispatch_facet_id,
        }

    @classmethod
    def of_trace_entry(
        cls, entry: Mapping[str, object], *, continued_by: str | None = None
    ) -> FacetSelection:
        """The selection a stored `trace.facets` entry (`as_trace_entry`) records, with the
        method `trace.continuations` names on its axis as `continued_by`. The entry has no
        unit `request`, `national_currency` or `ranked_values`. Of those `admits` reads only
        `national_currency`, which no group binds (`pipeline._refuse_group_national_currency`),
        so a group's rebuilt selection admits what its stored one did."""
        return cls(
            axis=cast(str, entry["axis"]),
            ref=cast("str | None", entry["ref"]),
            basis=cast(
                'Literal["bound", "declared_default", "deployment_fallback"]', entry["basis"]
            ),
            default_policy=cast("str | None", entry["default_policy"]),
            default_policy_version=cast("str | None", entry["default_policy_version"]),
            selection_reason=cast("str | None", entry["selection_reason"]),
            dispatch_facet_id=cast(str, entry["dispatch_facet_id"]),
            continued_by=continued_by,
        )

    def choice_entry(self) -> dict[str, object] | None:
        """The trace's `choices` entry for a value chosen over disagreeing candidates: `axis`
        and its `candidates` in rank order, the chosen value first. `None` when the selection
        chose over no disagreement."""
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
    """The declared defaults that resolve on the axes other than `except_axis`: each policy
    some candidate includes, matched in the pool `select_facet` matches it in (the candidates
    including every bound ref for an unbound axis, those then narrowed to a currency-native unit
    for a unit request)."""
    refs: dict[str, str | None] = {}
    for axis, policy in policies.items():
        if axis == except_axis or policy is None:
            continue
        state = all_bindings.get(axis, FacetBinding(state="unbound")).state
        pool = (
            _narrow_by_bound_axes_only(dispatchable, all_bindings)
            if state == "unbound"
            else _narrow_by_bound_axes(dispatchable, all_bindings)
        )
        if _match_policy(policy, pool, axis) is not None:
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
    """Keeps the `candidates` including every declared default in `declared` and narrows them
    to `window` (`fallback_pool`), then ranks them with DFO's first for a variable in the
    origin catalogue's overlap set when DFO's facet is at least as broad as any other
    (`dfo_precedence`), by `breadth`, by the window years each span covers and by count
    (`rank_candidates`, `years_in_window`), with `variable_breadth` breaking a tie that
    remains before the unit. `national_currency` counts each candidate as `rank_candidates`
    does under a national-currency unit binding.

    This is the one deployment-fallback election. A single member (`select_facet`), a unit
    request (`_select_unit_request`, `decide_member_unit`), a group (`select_group_facets`)
    and Search's read plan, previews and bulk elections rank their pools here over each
    candidate's span and count, the fields every probe includes, after the pool drops the
    facets whose dates have no point in a range window (`overlaps_window`). A search answer
    and a mint or datasets read of its Spec under the same window therefore serve the same
    facet."""
    pool = tuple(fallback_pool(candidates, declared or {}, window=window))
    groups = _ranking_groups(
        pool, window=window, breadth=breadth, national_currency=national_currency
    )
    precedence = dfo_precedence(stat_vars, pool, groups=groups, breadth=breadth)
    ranked = _rank_groups(
        groups,
        window=window,
        precedence=precedence,
        breadth=breadth,
        variable_breadth=variable_breadth,
        national_currency=national_currency,
    )
    return RankedPool(
        pool=pool, precedence=precedence, ranked=_ranked_facets(ranked), groups=tuple(groups)
    )


def continues_selection(selection: FacetSelection) -> bool:
    """Whether a `measurementMethod` selection can be continued (`continued_election`): one
    the request does not bind."""
    return selection.basis != "bound"


def continued_election(
    election: FacetElection,
    members: Sequence[Sequence[Facet]],
    *,
    window: RequestedWindow | None,
    breadth: Mapping[str, int] | None = None,
) -> FacetElection:
    """`election` with its `measurementMethod` selection's `continued_by` naming the method
    that continues its served observation group (`continuation`). `members` has each member's
    candidates in election order: one for a member's election, one per member for a
    group's. A facet counts for a member only at the election's cadence
    (`FacetElection.serves`), and the members' copies of a facet id are merged
    (`merge_facets`), so a group continues as a request naming all its places does. An
    election whose method axis the request binds, or whose observation group nothing continues, is
    returned as it is. `joint_matches`, and so every member's dispatch, then admits the
    continuing facets beside the served ones."""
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
    """The continuation of the observation group `selections` serve: the method continuing them
    (`FacetSelection.continued_by`), scoped to the method and source they are stored under, or
    nothing when nothing continues them. It is the entry `continued_series_of_trace` reads
    back from the trace the same selections write."""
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
    """Resolves one axis and raises at most one refusal. The pipeline aggregates axis errors.
    Only candidates with `facet_id` dispatch.

    A bound ref resolves through `select_bound_facet`. A request binding
    resolves the native unit and applies only to `unit`. Other axes raise
    `MaterialisationUsageError`.

    An unbound axis first tries the graph's declared default among the candidates including
    every bound ref, so a bound axis governs. A matching ref returns
    `basis="declared_default"`. A declared ref no such candidate includes is logged
    (`log_declared_miss`) and the axis ranks as it would without one, so the member serves one
    value under `basis="deployment_fallback"`. Without a matching policy, candidates are
    narrowed by bound axes, then to those overlapping
    `window` (`narrow_to_window`), and ranked by deployment policy, led by `breadth`, each
    facet's observation groups count under `window` (`MemberProbe.breadth_in`), with `variable_breadth`
    breaking a tie before the unit (`rank_candidates`). An empty pool raises
    `DefaultFacetUndefinedError`. A bound ref or declared default ignores `window`.

    `policies` (`declared_default_policies`) has every unresolved axis's declared default,
    read once for all axes. This axis's policy comes from the map, and a fallback pool keeps
    only the facets with the other axes' declared defaults (`fallback_pool`), so a
    declared default wins before window narrowing on every axis.

    Fallback records `sole_candidate`, `most_observations`, `dfo_precedence` when
    `dfo_precedence` ranked DFO's facet over another origin's, or
    `most_observations_over_disagreement`, which triggers a warning. Each reason describes the
    window-narrowed pool. About two in five observed pairs lack `measurementMethod` or `unit`,
    so a missing value returns `ref=None` on those axes. Missing provenance returns
    `ref=None` too, unless `requires_provenance`
    (`pipeline.MaterialisationRequest.requires_provenance`), when it raises
    `DefaultFacetUndefinedError`. The caller checks cross-axis fit."""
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
        return _select_national_currency(
            axis, binding.national_currency, dispatchable=dispatchable, all_bindings=all_bindings
        )

    policy = policies.get(axis)
    if policy is not None:
        match = _match_policy(policy, _narrow_by_bound_axes_only(dispatchable, all_bindings), axis)
        if match is not None:
            return _selection(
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
        return _selection(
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
    elif _decided_by_precedence(top, viable, precedence):
        reason = "dfo_precedence"
    else:
        reason = "most_observations_over_disagreement"
    return _selection(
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


def _select_national_currency(
    axis: str,
    national_currency: NationalCurrency,
    *,
    dispatchable: Sequence[Facet],
    all_bindings: Mapping[str, FacetBinding],
) -> FacetSelection:
    """Resolves a unit axis bound to each place's national currency. The candidates include
    only facets denominated in each place's currency (`national_currency.narrow_to_national_currency`),
    so the selection admits every unit they include, with `ref` `None` and `basis="bound"`;
    the other axes elect over the same candidates. Its witness is the first candidate the
    bound axes admit, which `facet_election` re-points to the election's top. Raises
    `MaterialisationUsageError` off the unit axis, and `FacetNotAvailableError` when no
    candidate the bound axes admit remains."""
    if axis != "unit":
        raise MaterialisationUsageError(
            f"a national_currency facet binding only applies to the unit axis, not {axis!r}"
        )
    viable = _narrow_by_bound_axes_only(dispatchable, all_bindings)
    if not viable:
        raise FacetNotAvailableError(
            "facet axis 'unit' binds each place's national currency, and no candidate the "
            "bound axes admit holds observations in one",
            facet_pointer="/facets/unit",
        )
    return replace(
        _selection(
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
    """Resolves an axis bound to `ref` (`None` for the facets that declare no value) to a
    candidate including it, with `basis="bound"`. A bound ref reads no declared default and
    ignores the window. An unavailable ref raises `FacetNotAvailableError` with distinct
    alternatives capped at `_MAX_ALTERNATIVES_PER_ISSUE`. Only candidates with `facet_id`
    dispatch."""
    dispatchable = [c for c in candidates if c.facet_id is not None]
    match = next((c for c in dispatchable if facet_axis_value(c, axis) == ref), None)
    if match is not None:
        return _selection(axis, ref, basis="bound", dispatch_facet_id=match.facet_id)
    alternatives, alternatives_truncated = _alternatives(dispatchable, axis, graph)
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
    """Resolves a unit request from candidates narrowed by every bound axis, then by the other
    axes' declared defaults and `window` (`fallback_pool`). This shared pool keeps unit
    selection consistent with sibling fallback choices. A declared default is matched before
    the window narrows the pool, as `select_facet` ignores `window` for a declared default.

    An empty pool raises `FacetNotAvailableError` with alternatives from the original
    dispatchable candidates.

    For a current-price ISO request, prefer a candidate denominated in that currency. Otherwise
    the declared or ranked default applies. The result must be a currency ref
    (`nominal_currency`). Missing or other refs raise `NonCurrencyUnitError`
    (`code="facet_binding_unsupported"`).
    `member_conversion.decide_member_conversion` verifies that the ref's `Currency<ISO>`
    node is a live `CurrencyUnit`.
    """
    request = binding.request
    assert request is not None  # `FacetBinding.__post_init__` guarantees this.
    viable = _narrow_by_bound_axes(dispatchable, all_bindings)
    if not viable:
        alternatives, alternatives_truncated = _alternatives(dispatchable, axis, graph)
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
    selection = _preferred_native_unit_selection(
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
    _require_currency_native_unit(selection.ref)
    return selection


def _preferred_native_unit_selection(
    axis: str,
    request: UnitRequest,
    candidates: Sequence[Facet],
    *,
    window: RequestedWindow | None,
    precedence: frozenset[str],
    breadth: Mapping[str, int] | None,
    variable_breadth: VariableBreadth,
) -> FacetSelection | None:
    """For a current-price ISO request, selects the top-ranked candidate denominated in
    `T`, preferring `Currency<T>` over a `CurrencyUnitOfMeasure` unit such as `USDollar`.
    Returns `None` for role currencies, constant prices, or no match, so the caller uses the
    default. Shared by member and group selection."""
    if request.prices != "current" or not _is_iso_currency(request.currency):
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
    return _selection(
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
    """Selects the declared `policy` from `viable`, narrowed by bound axes, or else the
    top of `ranked_pool`, `viable`'s fallback pool ranked with its precedence. Every result
    includes the `UnitRequest`."""
    if policy is not None:
        match = _match_policy(policy, viable, axis)
        if match is not None:
            return _selection(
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
    elif _decided_by_precedence(top, in_window, precedence):
        reason = "dfo_precedence"
    else:
        reason = "most_observations_over_disagreement"
    return _selection(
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


def _narrow_by_bound_axes_only(
    dispatchable: Sequence[Facet], all_bindings: Mapping[str, FacetBinding]
) -> list[Facet]:
    """Filters by bound-axis refs only. Group selection intersects member candidates before
    currency preference. Applying preference per member could remove a facet the group shares."""
    viable = list(dispatchable)
    for bound_axis in FACET_AXES:
        binding = all_bindings.get(bound_axis, FacetBinding(state="unbound"))
        if binding.state == "bound":
            viable = [c for c in viable if facet_axis_value(c, bound_axis) == binding.ref]
    return viable


def _narrow_by_currency_native_request(
    viable: Sequence[Facet], all_bindings: Mapping[str, FacetBinding]
) -> list[Facet]:
    """For a current-price ISO unit request, keeps the candidates denominated in that
    currency when any exist (`currency_native_matches`). Otherwise returns `viable`
    unchanged. Groups apply this after member pools intersect."""
    unit_binding = all_bindings.get("unit", FacetBinding(state="unbound"))
    if unit_binding.state == "request":
        request = unit_binding.request
        assert request is not None  # `FacetBinding.__post_init__` guarantees this.
        if request.prices == "current" and _is_iso_currency(request.currency):
            currency_matched = currency_native_matches(viable, "unit", request.currency)
            if currency_matched:
                return currency_matched
    return list(viable)


def _narrow_by_bound_axes(
    dispatchable: Sequence[Facet], all_bindings: Mapping[str, FacetBinding]
) -> list[Facet]:
    """Filters by bound-axis refs, then applies any currency-native unit preference. All
    deployment-fallback axes use this pool, so they choose a facet compatible with the unit
    request. Group selection splits the steps and applies currency preference after member
    pools intersect."""
    viable = _narrow_by_bound_axes_only(dispatchable, all_bindings)
    return _narrow_by_currency_native_request(viable, all_bindings)


def joint_matches(
    candidates: Sequence[Facet], selections: Mapping[str, FacetSelection]
) -> list[Facet]:
    """The candidates with a `facet_id` including every selected ref at once, in candidate
    order. Independent per-axis witnesses can miss a candidate that matches all axes, so the
    joint-coherence checks (`generation._select_member_facets`,
    `group_facets._check_group_joint_coherence`) and dispatch read this set. Empty when no
    candidate jointly matches."""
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
    """Whether a candidate jointly matching `selections` (`joint_matches`) has a point in
    `window` (`overlaps_window`), `None` when none jointly matches. Its one caller,
    `group_facets.classify_uncounted`, calls a member the election did not count off cadence
    when this is true and out of the window when it is false."""
    matches = joint_matches(candidates, selections)
    if not matches:
        return None
    return any(overlaps_window(facet, window=window) for facet in matches)


def joint_dispatch_facet_ids(
    candidates: Sequence[Facet], election: FacetElection, *, member: int
) -> tuple[str, ...]:
    """Returns the sorted unique ids of the `joint_matches` of `election.selections` among
    member `member`'s `candidates` that serve the election's cadence
    (`FacetElection.serves`). An empty tuple signals no joint match at that cadence, and a
    `None` cadence, an election with no joint match, dispatches nothing."""
    return tuple(
        sorted(
            {
                c.facet_id
                for c in joint_matches(candidates, election.selections)
                # `joint_matches` keeps only facets with an id. This narrows the type.
                if c.facet_id is not None and election.serves(c.facet_id, member=member)
            }
        )
    )


def continuing_facet_ids(
    candidates: Sequence[Facet], election: FacetElection, *, member: int
) -> tuple[str, ...]:
    """The dispatch IDs (`joint_dispatch_facet_ids`) of the method that continues the
    selected observation group past its last year (`FacetSelection.continued_by`), none when nothing
    continues it. A range window alone continues an observation group, and its rows serve only the
    years after that observation group's last one (`columnar.continuation_mask`)."""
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
    """An election's selections, axis to `FacetSelection`, the cadence its dispatch serves
    (`dispatch_cadence`), `None` when no candidate includes every selected ref, and each
    member's cadence of each facet ID it has (`cadences_by_member`), in request order: one
    map for a member's election, one per member for a group's. Member selection
    (`generation._select_member_facets`) and group selection
    (`group_facets.select_group_facets`) return it, so every dispatch, preview and currency
    signal reads one decision. `members` has the indexes of the members the cadence was
    counted for (`dispatch_cadence`), each with a facet at it with a point in a range
    window when any member's facet has one: a group member outside it serves nothing."""

    selections: dict[str, FacetSelection]
    cadence: Cadence | None
    cadence_of: tuple[Mapping[str, Cadence], ...]
    members: frozenset[int] = frozenset()

    def serves(self, facet_id: str, *, member: int) -> bool:
        """Whether member `member`'s facet `facet_id` dispatches at the election's cadence."""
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
    """The cadence the election dispatches, the facet of `matching` ranked first among those
    a counted member has at it, and the members counted for it, or `None` when no member
    has a candidate including every selected ref.

    `member_matches` has each member's candidates including every selected ref
    (`joint_matches`), `cadence_of` each member's `cadences_by_member` map, and `matching`
    those candidates merged across members, which the election's ranking (`rank_pool` under
    `stat_vars`, `window`, `breadth` and `variable_breadth`) orders. A member counts towards a cadence through its
    copies of the facets the ranking keeps, and, when any member's copy has a point in
    a range window (`overlaps_window`), only through such copies, since a merged facet's
    dates are every member's together. The cadence available to the most members wins, so a
    group serves every member it can at one cadence. When those counts tie,
    the one whose counted copy ranks first wins, then the cadence of the earliest member. The
    facet axes leave out `observationPeriod`, so the UN graph's annual (`P1Y`) and quarterly
    (`P3M`) ILO facets match alike, and dispatching both puts `2019` and `2019-01` into one
    observation group.

    For one member every cadence it has counts once, so its cadence is its top facet's: an
    unbound election's elected facet's, and for a bound axis or a graph-declared default the
    facet the ranking, breadth first, puts first among those it admits, so a bound request
    over several places keeps the facet covering the most.

    `national_currency` ranks as `rank_candidates` does under a national-currency unit
    binding."""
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
        decided := _cadence_breadth_decides(
            ranked,
            members_at=members_at,
            cadences_by_facet_id=cadences_by_facet_id,
            leading_keys=partial(
                _leading_keys, window=window, precedence=pool.precedence, breadth=breadth
            ),
        )
    ):
        read = _read_breadth(variable_breadth)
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
            _act_on_unread(read, decided)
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
    """The election over `selections`: the cadence `dispatch_cadence` decides, and each
    selection's `dispatch_facet_id` re-pointed to the ranking's top facet at that cadence
    when it names no facet of `matching` at it. A bound axis's or a declared default's
    witness is only the first candidate with its value (`select_bound_facet`,
    `_match_policy`), which can sit at another cadence or include another axis's value apart;
    the top includes every selected ref at the cadence, so the trace cites a facet the
    dispatch serves whatever the candidate order."""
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


def _matches_refs(candidate: Facet, refs: Mapping[str, str | None]) -> bool:
    """Whether `candidate` includes every axis value in `refs`."""
    return all(facet_axis_value(candidate, axis) == ref for axis, ref in refs.items())


def _match_policy(
    policy: FacetDefaultPolicy, candidates: Sequence[Facet], axis: str
) -> Facet | None:
    """Returns the first candidate matching `policy.resolved_ref`, or `None`."""
    return next((c for c in candidates if facet_axis_value(c, axis) == policy.resolved_ref), None)


_DECLARED_MISSES_LOGGED: Final[LruMemo[tuple[str, str, str], bool]] = LruMemo(16_384)
"""The `(stat_var, axis, ref)` misses `log_declared_miss` has logged, the most recent kept, so a
miss logs once per StatVar however often its plans re-elect."""


_DECLARED_MISS_NAMED: Final[int] = 3
"""How many StatVars a miss's log line names; it counts the rest."""


def log_declared_miss(policy: FacetDefaultPolicy, *, axis: str, stat_vars: Sequence[str]) -> None:
    """Logs a declared default no candidate of `stat_vars` includes, the one record besides the
    selection's `deployment_fallback` basis that the declaration did not serve. Each `StatVar` is
    logged once per process (`_DECLARED_MISSES_LOGGED`), and the line names the first
    `_DECLARED_MISS_NAMED` of the statistical variables not logged before and counts them all. The pipeline
    that publishes the declaration checks the `StatVar` has observations under it, but a
    request narrower than the `StatVar` can still find none."""
    unlogged = []
    for stat_var in stat_vars:
        key = (stat_var, axis, policy.resolved_ref)
        if _DECLARED_MISSES_LOGGED.get(key) is None:
            _DECLARED_MISSES_LOGGED.put(key, True)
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


def _selection(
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
    # A null `ref` is valid. Each selection names its concrete dispatch facet.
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
    """Each distinct value on `axis` among the candidates `ranked_pool` compares, in rank
    order, with the numbers the ranking read for the first one including it, when `reason`
    is `most_observations_over_disagreement`. Empty for any other reason, where the policy
    chose over no disagreement.

    A joined candidate (`RankedPool.groups`, as the ranking formed it) reports its joined
    facet's years and count and its places across all its counted facets
    (`_joined_counts`), under its lead's value; the estimated facets continuing it rank
    only within it, so have no separate value."""
    if reason != "most_observations_over_disagreement":
        return ()
    groups = {id(group.lead): group for group in ranked_pool.groups}
    places = _joined_counts(ranked_pool.groups, breadth)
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


def _alternatives(
    candidates: Sequence[Facet], axis: str, graph: GraphReader
) -> tuple[list[Alternative], bool]:
    """Returns capped alternatives and whether the cap cut the distinct value list. Dedupes
    before capping, so truncation is known without extra label lookups."""
    values = list(
        dict.fromkeys(v for c in candidates if (v := facet_axis_value(c, axis)) is not None)
    )
    truncated = len(values) > _MAX_ALTERNATIVES_PER_ISSUE
    # Capped before the label lookups below: candidates are only
    # deduplicated by axis value in the line above, so capping any earlier
    # could drop distinct values a later duplicate would have reintroduced.
    values = values[:_MAX_ALTERNATIVES_PER_ISSUE]
    return [Alternative(ref=v, label=graph.node_label(v) or v) for v in values], truncated
