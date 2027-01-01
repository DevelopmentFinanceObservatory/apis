from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

from dfo_apis.search.binding.bind import normalised_key
from dfo_apis.search.families.places.place import ConsultedPresence
from dfo_apis.search.families.series.member_facts import asserted_constraint_properties, member_name
from dfo_apis.search.families.series.member_order import bind_aware_order
from dfo_apis.search.families.shape import is_role_bearing
from dfo_apis.search.families.values.bound_values import (
    bound_value_conflicts,
    bound_value_filter_facts,
    fully_bound_members_facts,
    shape_member_facts,
)
from dfo_apis.search.families.values.measure_election import (
    RoleKeys,
    bound_values_from_bindings,
    collapse_bindings,
    shape_query,
)
from dfo_apis.search.families.values.measure_families import (
    query_bound_values,
)
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.families.values.walked_members import (
    held_family_exact,
)
from dfo_apis.search.models.spec.coverage import CoverageBare
from dfo_apis.search.models.terms.grammar import TimeWindow
from dfo_apis.search.retrieval.clients.materialise_bridge import FACET_PROBE_MAX_PAIRS_PER_POST
from dfo_apis.search.retrieval.materialise.results import (
    BoundValuesUnrealisable,
    FamilyTotalAbsent,
    Materialised,
    MemberConflict,
    MemberPopulation,
    NoDataDraft,
)
from dfo_apis.search.retrieval.materialise.role_resolve import role_members_served
from dfo_apis.search.retrieval.plans.plan_series import PlanYears
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.views.members import absent_readings
from dfo_data_tools.indexes.statvar_members.role_elections import (
    antichain_minimal_ids,
    dominates_constraint_keys,
)

if TYPE_CHECKING:
    from dfo_apis.search.families.series.member_facts import MemberFacts
    from dfo_apis.search.families.shape import ShapeDraft
    from dfo_apis.search.reading.words.dates import DateRequest
    from dfo_data_tools.datacommons.graph.wire.facets import Facet


# The set is None for single-entity probes.
type ConfirmedMember = tuple[str, list[Facet], set[str] | None]


@dataclass(frozen=True)
class _Family:
    """`members` are the eligible ones in recall order, `order` those the datasets mint keeps in
    election order.
    """

    members: tuple[str, ...]
    order: tuple[str, ...]
    totals: frozenset[str]

    def total_absent(
        self, shown: str, places: Sequence[str], *, years: PlanYears = None
    ) -> FamilyTotalAbsent | None:
        """`years` is the read plan's window."""

        if shown in self.totals:
            return None
        first = self.order[0]
        return FamilyTotalAbsent(
            total=first if first in self.totals else None,
            shown=shown,
            places=tuple(places),
            in_years_asked=isinstance(years, TimeWindow),
        )


class _Assertions(NamedTuple):
    """What one member asserts, read against the query's bindings."""

    # None when the member's constraints are unknown.
    properties: frozenset[str] | None
    open_items: tuple[tuple[str, str], ...]
    # Resolved or not.
    open_count: int
    can_be_total: bool


def _read_assertions(facts: MemberFacts, stated_values: Mapping[str, list[str]]) -> _Assertions:
    properties = asserted_constraint_properties(facts)
    if properties is None:
        return _Assertions(properties=None, open_items=(), open_count=0, can_be_total=False)
    constraints = facts.read_constraints()
    open_props = [prop for prop in properties if prop not in stated_values]
    open_items = tuple((prop, constraints[prop]) for prop in open_props if prop in constraints)
    return _Assertions(
        properties=properties,
        open_items=open_items,
        open_count=len(open_props),
        can_be_total=len(open_items) == len(open_props)
        and all(
            len(values) == 1 and constraints.get(prop) == values[0]
            for prop, values in stated_values.items()
        ),
    )


def family_totals(
    member_facts: Mapping[str, MemberFacts], stated_values: Mapping[str, list[str]]
) -> frozenset[str]:
    return _totals(
        {sv: _read_assertions(facts, stated_values) for sv, facts in member_facts.items()}
    )


def holds_broader_reading(
    member_facts: Mapping[str, MemberFacts],
    stated_values: Mapping[str, list[str]],
    prop: str,
    value: str,
) -> bool:
    """Whether some member states nothing on `prop` and shares every constraint with a member
    asserting `value`, so the mint keeps it instead while `prop` stays open.

    A family split on an open slot has no total, and each side's broadest member is that reading.
    """
    readings = absent_readings(get_index())
    part: list[Mapping[str, str]] = []
    for facts in member_facts.values():
        properties = asserted_constraint_properties(facts)
        constraints = facts.read_constraints()
        if properties is None or properties != constraints.keys():
            continue
        if all(constraints.get(bound) in values for bound, values in stated_values.items()):
            part.append(constraints)
    asserting = [member for member in part if member.get(prop) == value]
    return any(
        prop not in broader
        and broader.items() <= narrower.items()
        and dominates_constraint_keys(frozenset(broader), frozenset(narrower), readings=readings)
        for broader in part
        for narrower in asserting
    )


def _totals(read: Mapping[str, _Assertions]) -> frozenset[str]:
    if not read:
        return frozenset()
    shared = set.intersection(*(set(member.open_items) for member in read.values()))
    return frozenset(
        sv
        for sv, member in read.items()
        if member.can_be_total and shared.issuperset(member.open_items)
    )


def elect_family(
    svs: Sequence[str],
    member_facts: Mapping[str, MemberFacts],
    stated_values: Mapping[str, list[str]],
) -> _Family:
    """Reduce `svs` to the members the datasets mint keeps and order them for election.

    The mint keeps antichain-minimal members, and a dropped one cannot be downloaded. A total
    narrows the family on nothing. With no total, the least narrow sort first, so a recall score
    never puts a narrower slice ahead of a broader member.
    """
    read = {sv: _read_assertions(member_facts[sv], stated_values) for sv in svs}
    positions: dict[tuple[str, str], set[int]] = {}
    for i, sv in enumerate(svs):
        for item in read[sv].open_items:
            positions.setdefault(item, set()).add(i)

    totals = _totals(read)
    index_of = {sv: i for i, sv in enumerate(svs)}

    def rank(sv: str) -> tuple[bool, bool, int, int]:
        member = read[sv]
        if member.properties is None or len(member.open_items) < member.open_count:
            first = index_of[sv]
        elif member.open_items:
            first = min(set.intersection(*(positions[item] for item in member.open_items)))
        else:
            first = 0
        return sv not in totals, member.properties is None, member.open_count, first

    keys = {sv: member.properties for sv, member in read.items() if member.properties is not None}
    kept = antichain_minimal_ids(keys, svs, readings=absent_readings(get_index()))
    return _Family(members=tuple(svs), order=tuple(sorted(kept, key=rank)), totals=totals)


# `engine.bind_repair` imports this helper by name.
def _is_degenerate_binding(b: SlotBindingDraft) -> bool:
    """`property_dcid` can be absent on a valid constraint, so only kind and values decide."""
    return b.kind in ("value", "set") and not b.value_dcids


def standard_probe_key(
    members: Sequence[str],
    place_dcid: str | None,
    date_request: DateRequest | None,
    place_dcids: list[str] | None = None,
) -> tuple[tuple[str, ...], tuple[str, ...], bool] | None:
    """None with no members or no place."""
    if not members:
        return None
    if place_dcids:
        probe_entities: tuple[str, ...] = tuple(place_dcids)
    elif place_dcid is not None:
        probe_entities = (place_dcid,)
    else:
        return None
    return (tuple(members), probe_entities, date_request is not None)


class _Answering(NamedTuple):
    probe_members: list[str]
    multi_collect: bool
    family: _Family
    answering: list[str]


def answering_members(
    admitted: AdmittedStandardMembers, bindings: list[SlotBindingDraft]
) -> _Answering:
    """The members `standard_resolve` reads over `admitted` under `bindings`."""
    member_facts = admitted.member_facts
    probe_members, multi_collect = _select_probe_members(
        list(member_facts), bindings, member_facts, admitted.bound_values
    )
    family = (
        elect_family(probe_members, member_facts, collapse_bindings(bindings))
        if multi_collect
        else admitted.family
    )
    probed = set(probe_members)
    answering = [sv for sv in family.order if sv in probed] or probe_members
    return _Answering(probe_members, multi_collect, family, answering)


def serving(family: _Family, member_facts: Mapping[str, MemberFacts]) -> tuple[list[str], bool]:
    """The kept members an answer can serve, in election order, and whether it serves all with a
    point. A family with no total is served as its mint serves it.
    """
    known = [
        sv for sv in family.order if asserted_constraint_properties(member_facts[sv]) is not None
    ]
    if not family.totals and known:
        return known, True
    return list(family.order), False


def default_scope_members(
    shape: ShapeDraft, bindings: list[SlotBindingDraft], role_keys: Collection[str]
) -> list[str]:
    """The variables to read at their default place scope, which cover every scope the resolve
    reads.
    """
    admitted = admit_standard_members(shape, bindings, role_keys)
    if not isinstance(admitted, AdmittedStandardMembers):
        return []
    answer = answering_members(admitted, bindings)
    return list(
        dict.fromkeys(
            [
                *admitted.family.order,
                *answer.family.order,
                *answer.answering,
                admitted.representative_sv,
            ]
        )
    )


@dataclass(frozen=True)
class AdmittedStandardMembers:
    bound_values: dict[str, list[str]]
    member_facts: dict[str, MemberFacts]
    exact: bool
    family: _Family
    representative_sv: str


def admit_standard_members(
    shape: ShapeDraft, bindings: list[SlotBindingDraft], role_keys: Collection[str]
) -> NoDataDraft | AdmittedStandardMembers:
    """Source members and apply the bound-value filter.

    Members asserting an omitted slot are left out, as the mint leaves them out. Missing constraint
    values pass and mismatched ones are filtered, and `BoundValuesUnrealisable` results when
    together they exclude all.
    """

    if not shape.sv_arc_facts:
        return NoDataDraft(reason="variable_not_resolved")
    if any(_is_degenerate_binding(b) for b in bindings):
        return NoDataDraft(reason="variable_not_resolved")

    bound_values = bound_values_from_bindings(bindings)

    # Downstream readers share this filtered population, while `ShapeDraft.sv_arc_facts` stays the
    # recall pool.
    member_facts, index_sourced = shape_member_facts(shape, shape_query(shape, bindings, role_keys))
    # The mint confirms no member asserting an omitted slot.
    if shape.omitted_slots:
        member_facts = {
            sv: member
            for sv, member in member_facts.items()
            if shape.omitted_slots.isdisjoint(asserted_constraint_properties(member) or ())
        }
    if not member_facts:
        return NoDataDraft(reason="variable_not_resolved")

    # Recall order first, then index order.
    recalled = [sv for sv in shape.sv_arc_facts if sv in member_facts]
    member_facts = {sv: member_facts[sv] for sv in [*recalled, *member_facts]}
    filtered = bound_value_filter_facts(member_facts, bound_values)
    if not filtered:
        asserting = set(fully_bound_members_facts(list(member_facts), member_facts, bound_values))
        return BoundValuesUnrealisable(
            conflicts=tuple(
                dict.fromkeys(
                    MemberConflict(
                        properties=bound_value_conflicts(member, bound_values),
                        fully_bound=sv in asserting,
                    )
                    for sv, member in member_facts.items()
                )
            )
        )
    member_facts = filtered
    exact = index_sourced or shape.sv_arc_facts_complete or held_family_exact(shape)

    fully_bound = fully_bound_members_facts(list(member_facts), member_facts, bound_values)
    family = elect_family(fully_bound, member_facts, collapse_bindings(bindings))
    representative_sv = (
        family.order[0]
        if family.order
        else bind_aware_order(list(member_facts), member_facts, bound_values)[0]
    )

    return AdmittedStandardMembers(
        bound_values=bound_values,
        member_facts=member_facts,
        exact=exact,
        family=family,
        representative_sv=representative_sv,
    )


class StandardAdmissions:
    """`admit_standard_members` memoised per list of bindings for one settling. Callers must not
    write to what it returns.
    """

    def __init__(self, shape: ShapeDraft, role_keys: Collection[str]) -> None:
        self._shape = shape
        self._role_keys = role_keys
        self._read: list[tuple[list[SlotBindingDraft], NoDataDraft | AdmittedStandardMembers]] = []

    def under(self, bindings: Sequence[SlotBindingDraft]) -> NoDataDraft | AdmittedStandardMembers:
        asked = list(bindings)
        for read, admitted in self._read:
            if read == asked:
                return admitted
        admitted = admit_standard_members(self._shape, asked, self._role_keys)
        self._read.append((asked, admitted))
        return admitted


def _recalled_partition_values(
    shape: ShapeDraft, bindings: Sequence[SlotBindingDraft], admitted: AdmittedStandardMembers
) -> dict[str, str]:
    """Each open slot that partitions the admitted family, with the one value every scored member
    states. Slots without unanimous evidence are left out.
    """
    constraints = {
        sv: admitted.member_facts[sv].read_constraints() for sv in admitted.family.members
    }
    recalled = [constraints[sv] for sv in constraints if sv in shape.scored_members]
    values: dict[str, str] = {}
    for prop in _partition_properties(shape, bindings, list(constraints.values())):
        evidenced = {member[prop] for member in recalled}
        if len(evidenced) == 1:
            values[prop] = evidenced.pop()
    return values


def _partition_properties(
    shape: ShapeDraft,
    bindings: Sequence[SlotBindingDraft],
    constraints: Sequence[Mapping[str, str]],
    *,
    operation_slots: Collection[str] = (),
) -> list[str]:
    """Open slots on which every member states a value, two or more among them, so there is no total
    over them. Slots left `requested_all` and `operation_slots` are not open.
    """
    closed = (
        bound_values_from_bindings(bindings).keys()
        | {b.property_dcid for b in bindings if b.evidence == "requested_all"}
        | set(operation_slots)
    )
    return [
        prop
        for slot in shape.slot_keys
        if (prop := slot.property_dcid) is not None
        and slot.axis in ("what", "how")
        and prop not in closed
        and all(prop in member for member in constraints)
        and len({member[prop] for member in constraints}) >= 2
    ]


def served_under(
    shape: ShapeDraft,
    bindings: list[SlotBindingDraft],
    role_keys: RoleKeys,
    *,
    admissions: StandardAdmissions | None = None,
) -> dict[str, MemberFacts]:
    """The members a part would serve under `bindings` and `role_keys`. Empty for a role-bearing
    population the code index decides, whose rows have no name.
    """

    if not is_role_bearing(shape):
        admissions = admissions or StandardAdmissions(shape, role_keys.bound)
        admitted = admissions.under(bindings)
        if not isinstance(admitted, AdmittedStandardMembers):
            return {}
        return {sv: admitted.member_facts[sv] for sv in admitted.family.members}
    query = shape_query(shape, bindings, role_keys.bound, open_role_keys=role_keys.open)
    member_facts, index_sourced = shape_member_facts(shape, query)
    if index_sourced:
        return {}
    served = role_members_served(
        member_facts, query_bound_values(query), role_keys.bound, role_keys.open
    )
    return {sv: member_facts[sv] for sv in served}


def _without_spanning_sets(
    shape: ShapeDraft,
    bindings: list[SlotBindingDraft],
    role_keys: RoleKeys,
    *,
    operation_slots: Collection[str],
    admissions: StandardAdmissions,
) -> list[SlotBindingDraft]:
    """`bindings` without each set that every served member satisfies, so it narrows nothing. A set
    on an operation's slot stays, being the breakdown asked for.
    """
    kept = list(bindings)
    for binding in bindings:
        prop = binding.property_dcid
        if binding.kind != "set" or prop is None or prop in operation_slots:
            continue
        without = [b for b in kept if b is not binding]
        served = served_under(shape, without, role_keys, admissions=admissions)
        values = bound_values_from_bindings([binding]).get(prop, ())
        if served and all(
            member.read_constraints().get(prop) in values for member in served.values()
        ):
            kept = without
    return kept


def bind_named_member_values(
    shape: ShapeDraft,
    bindings: Sequence[SlotBindingDraft],
    role_keys: RoleKeys,
    *,
    variable: str,
    written: str | None = None,
    operation_slots: Collection[str] = (),
    admissions: StandardAdmissions | None = None,
) -> tuple[list[SlotBindingDraft], list[SlotBindingDraft]]:
    """Bind each open partitioning slot to the value of the one served member the variable phrase
    names.

    `written`, the request's stretch, is tried when the phrase, which extraction can reorder,
    matches none. Nothing binds on no match, two matches or an unnamed served member. Operation
    slots never bind. Returns the bindings and those added.
    """

    bound = list(bindings)
    added: list[SlotBindingDraft] = []
    asked = normalised_key(variable)
    written_key = normalised_key(written or "")
    axis_of = {slot.property_dcid: slot.axis for slot in shape.slot_keys}
    admissions = admissions or StandardAdmissions(shape, role_keys.bound)
    while asked:
        unnarrowed = _without_spanning_sets(
            shape, bound, role_keys, operation_slots=operation_slots, admissions=admissions
        )
        served = served_under(shape, unnarrowed, role_keys, admissions=admissions)
        constraints = {sv: member.read_constraints() for sv, member in served.items()}
        partitions = _partition_properties(
            shape, unnarrowed, list(constraints.values()), operation_slots=operation_slots
        )
        if not partitions:
            break
        names = {sv: member_name(sv, member) for sv, member in served.items()}
        if any(name is None for name in names.values()):
            break
        named = [sv for sv, name in names.items() if name and normalised_key(name) == asked]
        if not named and written_key:
            named = [
                sv for sv, name in names.items() if name and normalised_key(name) == written_key
            ]
        if len(named) != 1:
            break
        named_bindings = [
            SlotBindingDraft(
                axis=axis_of[prop],
                property_dcid=prop,
                kind="value",
                value_dcids=[constraints[named[0]][prop]],
                evidence="mentioned",
            )
            for prop in partitions
        ]
        bound = [b for b in bound if b.property_dcid not in partitions] + named_bindings
        added.extend(named_bindings)
    return bound, added


def bind_partition_values(
    shape: ShapeDraft,
    bindings: Sequence[SlotBindingDraft],
    role_keys: Collection[str],
    *,
    admissions: StandardAdmissions | None = None,
) -> tuple[list[SlotBindingDraft], list[SlotBindingDraft]]:
    """Bind each open partitioning slot to the value all recall-scored members state.

    A stand-in may narrow the measure but must not cross a partitioning slot, which would change it.
    Only whole catalogue families are bound: a recall sample may miss the total, and the index
    decides its families' defaults. Returns the bindings and those added.
    """

    bound = list(bindings)
    added: list[SlotBindingDraft] = []
    if shape.held_family is None or is_role_bearing(shape):
        return bound, added
    axis_of = {slot.property_dcid: slot.axis for slot in shape.slot_keys}
    admissions = admissions or StandardAdmissions(shape, role_keys)
    while True:
        admitted = admissions.under(bound)
        if not isinstance(admitted, AdmittedStandardMembers):
            return bound, added
        values = _recalled_partition_values(shape, bound, admitted)
        if not values:
            return bound, added
        prop, value = next(iter(values.items()))
        binding = SlotBindingDraft(
            axis=axis_of[prop],
            property_dcid=prop,
            kind="value",
            value_dcids=[value],
            evidence="sole_option",
        )
        bound = [b for b in bound if b.property_dcid != prop] + [binding]
        added.append(binding)


@dataclass(frozen=True)
class Keep:
    """The identity includes every slot. `unopened` lists other asserted properties when no
    signature has all requested slots.
    """

    unopened: frozenset[str] = frozenset()


@dataclass(frozen=True)
class Narrow:
    """The identity includes `properties` alone, so a mint serves only members asserting nothing
    else.
    """

    properties: frozenset[str]
    lone_signature: bool = False


@dataclass(frozen=True)
class Candidates:
    """The members break down by several signatures. Each has every opened slot."""

    members: Mapping[frozenset[str], tuple[str, ...]]
    bound: frozenset[str] = frozenset()

    @property
    def signatures(self) -> tuple[frozenset[str], ...]:
        return tuple(self.members)


type BreakdownDecision = Keep | Narrow | Candidates


def breakdown_decision(
    shape: ShapeDraft,
    bindings: Sequence[SlotBindingDraft],
    role_keys: Collection[str],
    *,
    admissions: StandardAdmissions | None = None,
) -> BreakdownDecision:
    """Which what and how slots the identity includes, decided on the family before any narrowing.

    A total, a role-bearing shape, a recall sample or no admitted family keeps every slot. A member
    with unknown constraints has no signature, since the mint drops it.
    """
    if is_role_bearing(shape):
        return Keep()
    admissions = admissions or StandardAdmissions(shape, role_keys)
    admitted = admissions.under(bindings)
    if not isinstance(admitted, AdmittedStandardMembers) or not (
        admitted.exact or shape.held_family is not None
    ):
        return Keep()
    if admitted.family.totals:
        return Keep()
    bound = frozenset(admitted.bound_values)
    by_signature: dict[frozenset[str], list[str]] = {}
    for sv in admitted.family.members:
        if (properties := asserted_constraint_properties(admitted.member_facts[sv])) is not None:
            by_signature.setdefault(properties - bound, []).append(sv)
    signatures = tuple(by_signature)
    if not signatures:
        return Keep()
    opened = frozenset(
        prop
        for b in bindings
        if b.evidence == "requested_all" and (prop := b.property_dcid) is not None
    )
    if opened:
        if any(signature <= opened for signature in signatures):
            return Narrow(bound | opened)
        named = _widest([s for s in signatures if opened <= s])
        if named:
            return Candidates(
                {signature: tuple(by_signature[signature]) for signature in named}, bound
            )
        return Keep(frozenset().union(*signatures) - opened)
    if frozenset() in signatures:
        return Narrow(bound)
    signatures = _widest(signatures)
    if len(signatures) == 1:
        return Narrow(bound | signatures[0], lone_signature=True)
    return Candidates(
        {signature: tuple(by_signature[signature]) for signature in signatures}, bound
    )


def _widest(signatures: Sequence[frozenset[str]]) -> tuple[frozenset[str], ...]:
    """A superset's answer already serves every member the smaller signature would."""
    return tuple(s for s in signatures if not any(s < other for other in signatures))


@dataclass(frozen=True)
class _DefaultScopeCheck:
    """`terminal` is the short-circuit result, or None to continue to the member probe."""

    active: bool
    terminal: Materialised | None


def default_scope_short_circuit(
    *,
    place_dcid: str | None,
    place_dcids: list[str] | None,
    member_facts: dict[str, MemberFacts],
    family: _Family,
    representative_sv: str,
    date_request: DateRequest | None,
    exact: bool,
) -> _DefaultScopeCheck:
    """Handle a supplied default place list with no `place_dcid`. An empty list means the presence
    read found no data.
    """

    active = place_dcid is None and place_dcids is not None
    if not active:
        return _DefaultScopeCheck(active=False, terminal=None)

    if not family.members:
        return _DefaultScopeCheck(
            active=True,
            terminal=Materialised(
                sv_dcids=[representative_sv],
                has_data=False,
                coverage=CoverageBare(
                    has_data=False, window=date_request.window if date_request else None
                ),
                scope_member_dcids=[],
                member_facts=member_facts,
                population=MemberPopulation(
                    admitted=0, admitted_dcids=(), confirmed=0, exact=exact
                ),
            ),
        )
    if not place_dcids:
        return _DefaultScopeCheck(
            active=True,
            terminal=Materialised(
                sv_dcids=[representative_sv],
                has_data=False,
                coverage=CoverageBare(
                    has_data=False, window=date_request.window if date_request else None
                ),
                available_at_place=False,
                family_total_absent=family.total_absent(representative_sv, ()),
                scope_member_dcids=[],
                member_facts=member_facts,
                population=MemberPopulation(
                    admitted=len(family.members),
                    admitted_dcids=family.members,
                    confirmed=0,
                    exact=exact,
                ),
            ),
        )
    return _DefaultScopeCheck(active=True, terminal=None)


def no_entity_disambiguation(
    *,
    member_facts: dict[str, MemberFacts],
    family: _Family,
    served: Sequence[str],
    representative_sv: str,
    date_request: DateRequest | None,
    exact: bool,
) -> Materialised:
    """Bare coverage with no probe. `available_at_place` is None, and a latest request leaves the
    window unset.
    """

    no_entity_window = date_request.window if date_request is not None else None
    if not family.members:
        return Materialised(
            sv_dcids=[representative_sv],
            has_data=False,
            coverage=CoverageBare(has_data=False, window=no_entity_window),
            member_facts=member_facts,
            population=MemberPopulation(admitted=0, admitted_dcids=(), confirmed=0, exact=exact),
        )
    return Materialised(
        sv_dcids=list(served),
        has_data=True,
        coverage=CoverageBare(has_data=True, window=no_entity_window),
        family_total_absent=(family.total_absent(served[0], ()) if len(served) == 1 else None),
        member_facts=member_facts,
        population=MemberPopulation(
            admitted=len(family.members),
            admitted_dcids=family.members,
            confirmed=len(family.members),
            exact=exact,
        ),
    )


def _select_probe_members(
    members: Sequence[str],
    bindings: list[SlotBindingDraft],
    member_facts: dict[str, MemberFacts],
    bound_values: dict[str, list[str]],
) -> tuple[list[str], bool]:
    """Probe members and whether a set binding collects several. Every returned member must assert
    every bound property, since separate siblings cannot jointly satisfy them.
    """
    set_bound_values: dict[str, list[str]] = {
        b.property_dcid: list(b.value_dcids)
        for b in bindings
        if b.property_dcid and b.kind == "set" and b.value_dcids
    }
    set_members: list[str] = []
    if set_bound_values:
        for sv in members:
            constraints = member_facts[sv].read_constraints()
            consistent = all(
                constraints.get(prop) in vals
                for prop, vals in set_bound_values.items()
                if prop in constraints
            )
            explicit_match = any(
                constraints.get(prop) in vals for prop, vals in set_bound_values.items()
            )
            if consistent and explicit_match:
                set_members.append(sv)
    multi_collect = bool(set_members)
    if multi_collect:
        probe_members = set_members
    elif bound_values:
        probe_members = bind_aware_order(list(members), member_facts, bound_values)
    else:
        probe_members = list(members)

    probe_members = fully_bound_members_facts(probe_members, member_facts, bound_values)
    return probe_members, multi_collect


def member_places(
    members: Sequence[str],
    probe_entities: Sequence[str],
    *,
    own_scope_members: Sequence[str],
    presence: ConsultedPresence | None,
) -> dict[str, tuple[str, ...]]:
    places = dict.fromkeys(members, tuple(probe_entities))
    if presence is not None:
        places.update((sv, presence.consulted_scope(sv).places) for sv in own_scope_members)
    return places


def facet_reads(svs: Sequence[str], places: Sequence[str]) -> list[list[str]]:
    """At most `FACET_PROBE_MAX_PAIRS_PER_POST` pairs per chunk, or one `StatVar` whose places
    exceed it.
    """
    step = max(1, FACET_PROBE_MAX_PAIRS_PER_POST // len(places))
    return [list(svs[i : i + step]) for i in range(0, len(svs), step)]
