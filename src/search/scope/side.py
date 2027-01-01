"""The provider and recipient axes: a flow side as named, its total, or its members.

A summed provider side counts the multilateral agencies, so it conflicts with options counting money
through them. Only a whole request reads these rules.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from datetime import date

from dfo_apis.search.binding.whole_reading import identity_years, whole_reading
from dfo_apis.search.families.values.bound_values import served_members
from dfo_apis.search.families.values.measure_election import identity_dataset
from dfo_apis.search.models.spec.scope import (
    Option,
    OptionAvailability,
    SideBinding,
)
from dfo_apis.search.models.terms.grammar import (
    TimeWindow,
)
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
    IdentityWindow,
)
from dfo_apis.search.models.terms.vocab import (
    SCOPE_OPTION_ID_PATTERN,
    ScopeAxis,
)
from dfo_apis.search.scope.axes.provider import window_days
from dfo_apis.search.scope.axes.region import policy_members_between, policy_members_throughout
from dfo_apis.search.scope.state import AxisRecord
from dfo_apis.search.scope.tables import AxisTable, Conflict, ScopeFacts
from dfo_data_tools.indexes.code_index.model.composites import (
    DECLARED_COMPOSITES,
    CompositeNotServable,
    composite_ref,
    destination_population,
)
from dfo_data_tools.indexes.code_index.model.declarations import CONTAINING_TOTALS
from dfo_data_tools.indexes.code_index.model.multilaterals import COUNTRY_PREFIX
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.scope_conventions import BILATERAL_SOURCES
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.platform.vocabulary.roles import (
    RoleAxis,
    role_key_axis,
)
from search.engine.region.coverage_series import series_held, series_span

_SIDE_AXIS: dict[ScopeAxis, RoleAxis] = {"donor": "origin", "recipient": "destination"}
_REBOUND = {row.dataset: row.rebound for row in BILATERAL_SOURCES}
_SPANNING = {row.dataset: row.spanning for row in BILATERAL_SOURCES}
_OPTION_ID = re.compile(SCOPE_OPTION_ID_PATTERN)
_PER_DONOR_SCOPES = ("provider:inclusive", "provider:contributions")
"""A sum over every reporting donor counts these twice, as the multilateral agencies report as
donors too.
"""
AGENCIES_COUNTED_TWICE = "agencies_counted_twice"


def side_rule(axis: ScopeAxis):
    def rule(base: BaseIdentity, record: AxisRecord | None, facts: ScopeFacts) -> AxisTable | None:
        return _table(axis, base, facts)

    return rule


def _table(axis: ScopeAxis, base: BaseIdentity, facts: ScopeFacts) -> AxisTable | None:
    flow = _SIDE_AXIS[axis]
    keys = [key for key in base.entities if role_key_axis(key) == flow]
    if len(keys) > 1:
        return None
    table_identity, dataset, rebound = _table_of(base, flow)
    if dataset is None:
        return None
    if not keys or flow in (base.open_roles or ()):
        published = (flow, dataset) in get_index().side_classes
        spanning = _spanning(axis, flow, dataset, [], table_identity, facts)
        return _whole_already(axis, flow, [], spanning) if published else None
    (key,) = keys
    named = sorted(base.entities[key])
    spanning = _spanning(axis, key, dataset, named, table_identity, facts)
    containing = _containing(dataset, flow)
    marked = () if rebound or containing else _marked(dataset, flow, base.requested_window)
    total = rebound or containing or (marked[0] if len(marked) == 1 else None)
    held = f"{axis}:named"
    members = f"{axis}:members"
    if named == [total] or (len(marked) > 1 and len(named) == 1 and named[0] in marked):
        return _whole_already(axis, key, named, spanning)
    outside = (
        _outside(named, containing, base.requested_window, _years(table_identity, facts))
        if rebound is None and containing is not None
        else ()
    )
    totals = [*marked] if len(marked) > 1 else [total] if total is not None else []
    if outside:
        totals += [dcid for dcid in _marked(dataset, flow, base.requested_window) if dcid != total]
    options = [
        Option(
            option_id=held,
            label="as named",
            binding=SideBinding(role=key, refs=named),
            availability=OptionAvailability(status="available"),
        ),
        *(
            Option(
                option_id=f"{axis}:{dcid}",
                label=_label(dcid),
                binding=SideBinding(role=key, refs=[dcid]),
                availability=OptionAvailability(
                    status="unavailable",
                    code="part_outside_whole",
                    detail={"total": dcid, "outside": ",".join(outside)},
                )
                if outside and dcid == containing
                else _availability(table_identity, key, dcid, facts),
            )
            for dcid in totals
            if _OPTION_ID.fullmatch(f"{axis}:{dcid}")
        ),
        Option(
            option_id=members,
            label="every member",
            binding=SideBinding(role=key, refs=[]),
            availability=OptionAvailability(status="available"),
        ),
    ]
    if spanning is not None and spanning.option_id not in {o.option_id for o in options}:
        options.append(spanning)
    whole = None if len(marked) > 1 else members if total is None else f"{axis}:{total}"
    if whole is not None and not any(option.option_id == whole for option in options):
        whole = None
    return AxisTable(
        axis=axis,
        options=tuple(options),
        preference=(held,),
        held=held,
        rules={
            option.option_id: "side_as_named" if option.option_id == held else "side_whole"
            for option in options
        },
        whole=whole,
        whole_alternatives=tuple(
            option.option_id
            for option in options
            if option.option_id not in (held, whole) and option is not spanning
        ),
        whole_cause="whole_ambiguous",
        conflicts=tuple(
            Conflict(members, scope, AGENCIES_COUNTED_TWICE) for scope in _PER_DONOR_SCOPES
        )
        if axis == "donor"
        else (),
    )


def _whole_already(
    axis: ScopeAxis, key: str, named: list[str], spanning: Option | None
) -> AxisTable:
    """A whole request on a side already whole refuses `part_is_whole`."""
    whole = f"{axis}:{named[0]}" if named else f"{axis}:members"
    if not _OPTION_ID.fullmatch(whole):
        whole = f"{axis}:named"
    held = Option(
        option_id=whole,
        label=_label(named[0]) if named else "every member",
        binding=SideBinding(role=key, refs=named),
        availability=OptionAvailability(status="available"),
    )
    extra = (spanning,) if spanning is not None and spanning.option_id != whole else ()
    return AxisTable(
        axis=axis,
        options=(held, *extra),
        preference=(whole,),
        held=whole,
        rules={whole: "side_whole", **{o.option_id: "side_whole" for o in extra}},
        whole=whole,
    )


def _spanning(
    axis: ScopeAxis,
    key: str,
    dataset: str,
    named: list[str],
    table_identity: BaseIdentity,
    facts: ScopeFacts,
) -> Option | None:
    """The option binding the recipient side to its dataset's total of both sides, None on the
    provider side or where the part names that total alone.
    """
    dcid = _SPANNING.get(dataset) if axis == "recipient" else None
    if dcid is None or named == [dcid] or not _OPTION_ID.fullmatch(f"{axis}:{dcid}"):
        return None
    return Option(
        option_id=f"{axis}:{dcid}",
        label=_label(dcid),
        binding=SideBinding(role=key, refs=[dcid]),
        availability=_availability(table_identity, key, dcid, facts),
    )


def _label(dcid: str) -> str:
    party = get_index().parties.get(dcid)
    return party.label if party is not None and party.label else dcid


def _table_of(base: BaseIdentity, flow: RoleAxis) -> tuple[BaseIdentity, str | None, str | None]:
    document = base.model_dump(mode="json", exclude_none=True)
    try:
        ref = composite_ref(document)
    except CompositeNotServable:
        return base, None, None
    if ref is None:
        return base, identity_dataset(base), None
    composite = DECLARED_COMPOSITES[ref]
    bilateral = [r for r in composite.components if r.destinations == "bilateral"]
    dataset = bilateral[0].dataset if bilateral else composite.components[0].dataset
    rebound = _REBOUND.get(dataset) if bilateral and flow == "destination" else None
    facets = {k: v for k, v in (base.facets or {}).items() if k != "provenance"}
    table_identity = base.model_copy(update={"facets": facets or None})
    return table_identity, dataset, rebound


def summed_members(identity: BaseIdentity, role: str) -> list[str] | None:
    """Every party and residual published on the open side `role`, totals left out. None where the
    side is no flow side or no dataset is elected.
    """
    flow = role_key_axis(role)
    if flow is None:
        return None
    _, dataset, rebound = _table_of(identity, flow)
    if dataset is None:
        return None
    if rebound is not None:
        return list(destination_population(get_index(), dataset).members)
    return sorted(
        party.dcid
        for party in get_index().parties.values()
        if (dataset, flow) in party.published and party.kind_in(dataset) != "total"
    )


def _containing(dataset: str, flow: RoleAxis) -> str | None:
    held = CONTAINING_TOTALS.get((dataset, flow))
    return None if held is None else held.total


def _outside(
    named: Sequence[str], total: str, window: IdentityWindow, years: tuple[int, int] | None
) -> tuple[str, ...]:
    """The parties of `named` that a containing total does not cover throughout `window`, as Korea
    is not of the DAC's before 2010.
    """
    first, last = window_days(window)
    if years is not None and first == date.min:
        first = date(years[0], 1, 1)
    if years is not None and last == date.max:
        last = date(years[1], 12, 31)
    index = get_index()
    held = _group_members(total, index, lambda group: policy_members_throughout(group, first, last))
    return tuple(
        party
        for party in named
        if not (
            members := _group_members(
                party, index, lambda group: policy_members_between(group, first, last)
            )
        )
        or not members <= held
    )


def _years(identity: BaseIdentity, facts: ScopeFacts) -> tuple[int, int] | None:
    bound = {
        axis: dcids
        for role, dcids in identity.entities.items()
        if (axis := role_key_axis(role)) is not None
    }
    variables = served_members(identity)
    if not variables:
        return None
    return series_span(
        facts.coverage.index, variables=variables, bound=bound, window=_span(identity)
    )


def _span(identity: BaseIdentity) -> TimeWindow | None:
    """None for an `all` or `latest` window."""
    window = identity.requested_window
    if window.kind != "range":
        return None
    return TimeWindow(
        start_year=window.start_year, end_year=window.end_year, include=window.include
    )


def _group_members(
    party: str, index: CodeIndex, members_of: Callable[[str], frozenset[str]]
) -> frozenset[str]:
    if party.startswith(COUNTRY_PREFIX):
        return frozenset((party,))
    row = index.parties.get(party)
    if row is None or row.totals is None:
        return frozenset()
    return members_of(row.totals)


def _marked(dataset: str, flow: RoleAxis, window: IdentityWindow) -> tuple[str, ...]:
    from search.engine.region.whole_totals import population_totals

    return tuple(
        dcid
        for dcid in population_totals((flow,))
        if whole_reading((dcid,), datasets=(dataset,), years=identity_years(window)) is not None
    )


def _availability(
    identity: BaseIdentity, key: str, total: str | None, facts: ScopeFacts
) -> OptionAvailability:
    """Whether the side's `total` serves the part. `coverage_unknown` is unavailable, since a whole
    stated on an unread total would read as covered.
    """
    if total is None:
        return OptionAvailability(status="available")
    whole = identity.model_copy(update={"entities": {**identity.entities, key: [total]}})
    variables = served_members(whole)
    if not variables:
        return OptionAvailability(
            status="unavailable", code="option_not_covered", detail={"total": total}
        )
    bound = {
        axis: dcids
        for role, dcids in whole.entities.items()
        if (axis := role_key_axis(role)) is not None
    }
    held = series_held(facts.coverage.index, variables=variables, bound=bound, window=_span(whole))
    if held is None:
        return OptionAvailability(
            status="unavailable", code="coverage_unknown", detail={"total": total}
        )
    if not held:
        return OptionAvailability(
            status="unavailable", code="option_not_covered", detail={"total": total}
        )
    return OptionAvailability(status="available")
