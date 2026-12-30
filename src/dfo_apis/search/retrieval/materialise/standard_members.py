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


# SV, its facets, and positive probe entities (None for single-entity probes).
type ConfirmedMember = tuple[str, list[Facet], set[str] | None]


@dataclass(frozen=True)
class _Family:
    """One eligible family and the election among its members.

    ``members`` are the eligible members in recall order. ``order`` has the ones
    the datasets mint keeps, in election order. ``totals`` are the members that
    stand for the whole family.
    """

    members: tuple[str, ...]
    order: tuple[str, ...]
    totals: frozenset[str]

    def total_absent(
        self, shown: str, places: Sequence[str], *, years: PlanYears = None
    ) -> FamilyTotalAbsent | None:
        """Return the fact a result includes when ``shown`` is not the family's total.
        ``years`` is the read plan's window, in which the total has no point."""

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

    # Every asserted constraint property. None when the member's constraints are unknown.
    properties: frozenset[str] | None
    # The resolved (property, value) pairs on unbound properties.
    open_items: tuple[tuple[str, str], ...]
    # How many unbound properties the member asserts, resolved or not.
    open_count: int
    # The constraints are known, every unbound one is resolved, and each bound
    # property has the one value its binding states.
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
    """The members of `member_facts` that are the family's total under the bindings'
    `stated_values`, by the rule `elect_family` elects by."""
    return _totals(
        {sv: _read_assertions(facts, stated_values) for sv, facts in member_facts.items()}
    )


def holds_broader_reading(
    member_facts: Mapping[str, MemberFacts],
    stated_values: Mapping[str, list[str]],
    prop: str,
    value: str,
) -> bool:
    """Whether `member_facts` have a reading of the part without `value` on `prop`: a
    member that states nothing on `prop` and whose every constraint a member asserting
    `value` shares, so the mint keeps it in place of that member while `prop` stays open
    (`dominates_constraint_keys`).

    The part is the members stating one of the `stated_values` on each bound property. A
    member whose constraints are unknown or unresolved is no witness. A family that splits
    on a slot the part leaves open has no total (`family_totals`), and each side's
    broadest member is the reading an open `prop` serves there: "net transfers on external
    debt" beside the variable for long-term debt without IMF credit."""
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

    `stated_values` maps each bound property to the values its binding states, before
    any widening to descendants. The mint keeps a family's antichain-minimal members:
    one member dominates another when its constraint properties are a proper subset
    and each missing property reads `aggregate` in the code index. A member the mint
    drops cannot be downloaded, so Search elects only among the kept ones. A member
    with an unresolved constraint keeps its property keys and can dominate, as in the
    mint. A member whose constraints are unknown has no keys and dominates nothing.

    A member is the family's total when it narrows the family on nothing:

    - every member of `svs` asserts each (property, value) pair it asserts on an
      unbound property. `undata/unicef/CME_MR.AGE--Y0T4` is the total of a family
      whose other member is `undata/unicef/CME_MR.AGE--Y0T4__SEX--M`, and of no
      family that also has `undata/unicef/CME_MR.AGE--M0`.
    - on each bound property it asserts the value the binding states. A member
      asserting a descendant of a hierarchical value, or one value of a binding that
      states several, is narrower than the binding;
    - its constraints are known and its unbound ones are resolved.

    Two narrowed answers pass as totals. A family with a single member has that member
    as its total unless its constraints are not known, an unbound one is not resolved, or
    it narrows a bound property. A recall sample with one member narrow only on unbound
    properties raises nothing. An
    alternate or re-elected shape binds what the election's pipeline settles the bind reply
    to on its shape, as a fresh election of it does, and leaves every slot that reads
    nothing open (`phase_election.settle_shape`). Beside "education aid" it binds education
    and reads the family's total on every other slot.

    Kept members sort totals first. With no total, the members narrowing the family least
    sort first: members with known constraints before unknown ones, then fewer asserted
    unbound properties first, so a recall score never puts a narrower slice ahead of a
    broader member. Recall breaks the remaining ties, by the position of the first member
    whose unbound assertions include those of the member being ranked. A slot that partitions the family,
    one every member states with two or more values among them, is bound before the part
    resolves when every member recall scored states one value on it
    (`bind_partition_values`).
    """
    read = {sv: _read_assertions(member_facts[sv], stated_values) for sv in svs}
    # The positions of the members asserting each unbound (property, value) pair.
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


# engine.bind_repair imports this helper by name.
def _is_degenerate_binding(b: SlotBindingDraft) -> bool:
    """Return true for value/set bindings with no values.

    ``property_dcid`` can be absent on a valid constraint, so only kind and
    ``value_dcids`` determine degeneracy.
    """
    return b.kind in ("value", "set") and not b.value_dcids


def standard_probe_key(
    members: Sequence[str],
    place_dcid: str | None,
    date_request: DateRequest | None,
    place_dcids: list[str] | None = None,
) -> tuple[tuple[str, ...], tuple[str, ...], bool] | None:
    """Return the standard probe cache key, or ``None`` when no probe runs.

    The key contains every confirmed member, the place set (or single place),
    and whether dates are needed. No members or no place yields ``None``.
    Candidate pre-warming uses a separate speculative population because it
    runs before alternative shapes have bindings.
    """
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
    """The members a resolve over admitted members probes (`_select_probe_members`),
    whether a set binding collects several results, the family it elects among, and the
    kept members whose scopes its facet reads union."""

    probe_members: list[str]
    multi_collect: bool
    family: _Family
    answering: list[str]


def answering_members(
    admitted: AdmittedStandardMembers, bindings: list[SlotBindingDraft]
) -> _Answering:
    """The members `standard_resolve` reads over `admitted` under `bindings`. The family is
    the members the datasets mint keeps (`elect_family`): the admitted family, or for a set
    binding the kept members matching a set value. The answering members are the kept ones
    the probe can confirm, else every probe member."""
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
    """The kept members of `family` an answer can serve, in election order, and whether it
    serves every member with a point. A family with no total is served as a mint of
    its definition serves it: every kept member whose constraints are known, since the mint
    drops the rest. A family with a total, or one whose kept constraints are all unknown,
    answers by its first kept member with data."""
    known = [
        sv for sv in family.order if asserted_constraint_properties(member_facts[sv]) is not None
    ]
    if not family.totals and known:
        return known, True
    return list(family.order), False


def default_scope_members(
    shape: ShapeDraft, bindings: list[SlotBindingDraft], role_keys: Collection[str]
) -> list[str]:
    """The statistical variables `standard_resolve` reads at their default place scope for `shape`
    under `bindings` with its places bound under `role_keys`: the family a result can name,
    as admitted (`admit_standard_members`) and as elected for a set binding, then the
    members whose scopes its facet reads union (`answering_members`), then the representative a
    result names when no member confirms. A default-scope presence read over these covers
    every scope the resolve reads. Empty when the resolve refuses before it reads."""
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
    """The bound-value-filtered member population a standard-path resolve
    probes, ready for the default-scope short-circuit and the ordinary
    member-probe alike.
    """

    bound_values: dict[str, list[str]]
    member_facts: dict[str, MemberFacts]
    exact: bool
    # The members asserting every bound property, and the election among them.
    family: _Family
    representative_sv: str


def admit_standard_members(
    shape: ShapeDraft, bindings: list[SlotBindingDraft], role_keys: Collection[str]
) -> NoDataDraft | AdmittedStandardMembers:
    """Source members, elected under the bindings and `role_keys`, and apply the bound-value
    filter.

    A member asserting a slot a breakdown decision left out of `shape`
    (`ShapeDraft.omitted_slots`) is left out, as the mint of the identity minted from the
    shape leaves it out, so the shape admits the members its identity serves. An empty
    shape, absent source population, or degenerate value/set binding returns
    ``NoDataDraft(reason="variable_not_resolved")``. Missing constraint values pass, and mismatched asserted values are filtered. Bound values that
    together exclude every member return ``BoundValuesUnrealisable``, naming each
    member's conflicting bound properties, so the caller can unbind a minimal set
    and resolve again. ``exact`` marks a complete population: the index's family, an
    exact member set, or a complete catalogue family (`held_family_exact`). Capped recall
    and catalogue families the graph could extend give lower bounds. Members keep
    recall order, then index order for members recall did not return. The
    representative, which a result names when no member confirms, is the first
    member in election order among those asserting every bound property
    (``elect_family``), or the bind-aware first member when none does.
    """

    if not shape.sv_arc_facts:
        return NoDataDraft(reason="variable_not_resolved")
    if any(_is_degenerate_binding(b) for b in bindings):
        return NoDataDraft(reason="variable_not_resolved")

    bound_values = bound_values_from_bindings(bindings)

    # Use the full index population when available, otherwise the shape's arcs.
    # Downstream readers share this filtered population. ShapeDraft.sv_arc_facts
    # remains the recall-sourced pool when index members back the result.
    member_facts, index_sourced = shape_member_facts(shape, shape_query(shape, bindings, role_keys))
    # A member asserting a slot the breakdown decision left out is no member of a mint of
    # the identity (`dfo_data_tools.indexes.statvar_members.role_elections.confirm_member`).
    if shape.omitted_slots:
        member_facts = {
            sv: member
            for sv, member in member_facts.items()
            if shape.omitted_slots.isdisjoint(asserted_constraint_properties(member) or ())
        }
    if not member_facts:
        return NoDataDraft(reason="variable_not_resolved")

    # Recall order first, so the family order starts from recall's reading of the
    # question. Index members recall did not return follow in index order. A refusal's
    # conflicts keep the same order.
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
    """`admit_standard_members` of one shape under one set of role keys, read once for each
    distinct list of bindings. The rules that settle a part read the same family one after
    another, and most leave the bindings as they found them. It lives for one settling, and
    its readers write to nothing it returns."""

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
    """Each what or how slot property of `shape` that partitions the admitted family, in
    slot-key order, with the one value recall evidences on it. A slot partitions the family
    when `bindings` leave it open and every member states a value on it, with two or more
    values among them; a member that states no value, or whose constraints are unknown,
    leaves it no partition. Recall evidences a value when every member recall scored
    (`ShapeDraft.scored_members`) that the family admits states that value. A slot whose
    scored members state two or more values, or that no scored member reaches, is left
    out."""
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
    """Each what or how slot property of `shape` that partitions the members whose
    `constraints` these are, in slot-key order: one `bindings` leave open on which every
    member states a value, with two or more values among them. Such members have no total
    over the slot. A slot `bindings` bind to a value, or leave open as `requested_all` (a
    phrase asking for every value), is not open, and neither is one of `operation_slots`,
    the slots used by an operation, regardless of binding."""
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
    """The members a part over `shape` would serve under `bindings` and `role_keys`, read
    from the population available before a graph walk. A role-bearing shape serves
    the members a role-bearing answer lists (`role_resolve.role_members_served`) of the
    population `shape_member_facts` gives, the read `_admit_population` makes. Any other
    serves from the family `admit_standard_members` admits, read through `admissions`, those
    of `shape` under `role_keys`, when given. Empty for a role-bearing
    population the code index decides, whose rows have no name, and for bindings that
    admit no family."""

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
    """`bindings` without each `set` binding that narrows nothing: one whose values every
    member the part would serve without it (`served_under`) states on its property. Such
    a slot reads as an open one. A set that leaves out a served member's value, or whose
    property some served member does not state, narrows the part and stays. So does a set
    on one of `operation_slots`, a slot an operation reads: its values are the breakdown
    the reader asked for."""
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
    """Bind each open slot that partitions the members a part would serve to the value of
    the one served member the variable phrase names.

    Served members that all state a value on an open slot, with two or more values among
    them, have no total over it (`_partition_properties`), so the answer lists one observation group
    for each value. A phrase equal to the graph name of exactly one of those members asks
    for that member: "net transfers on external debt" is the name of the member netting
    servicing payments, beside one netting principal repayments. Every such slot then
    binds to the named member's value. Names compare as `bind.normalised_key` reads them,
    lowercased with only their alphanumeric characters. A slot bound to a set that every
    served member satisfies narrows nothing and reads as open (`_without_spanning_sets`),
    so the named member's value replaces the set. A slot of `operation_slots`, one an
    operation ranks or breaks down over (`phase_rank_bind.operation_slot_phrases`), is the
    reader's breakdown and never binds here, whether it arrives unbound or as a set.

    The variable phrase is extraction's reading of the request and can reorder its words:
    "net flows on external debt for Kenya" arrives as "external debt net flows". Where the
    phrase equals no served member's name, `written` names the member when it equals one
    name, compared the same way: the stretch of the request that writes the phrase
    (`written_phrase.written_phrase`), "net flows on external debt". A single-variable
    raw-text request includes one, and the layer-2 response cache keys it
    (`response_cache_flow.compute_layer2_signals`).

    A phrase and a written stretch equal to no served member's name, or to the names of
    two, bind nothing. A population with an unnamed served member also binds nothing,
    since the name could match that member. Recalled and catalogue members include names in their arcs
    (`ArcsMemberFacts`). A code index row includes none. The members are the ones
    `served_under` reads, and binding a slot can leave a further slot partitioning the
    members still served, so slots bind until none does.

    Returns the bindings with each such slot bound as a `mentioned` value, since the
    phrase named the member that states it, and the bindings added, in the order they
    bound."""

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
    """Bind each open slot that partitions a standard shape's family to the value recall
    evidences on it.

    A stand-in (`elect_family`) may narrow the measure asked, but may not cross a slot
    that partitions the family: one the bindings leave open on which every admitted
    member states a value, with two or more values among them. Such a family has no
    total, and any stand-in answers with one of the slot's values, changing the measure.
    The nominal GDP family's members all state `activitySource` (gross domestic
    production, gross or net value added, net domestic production), and the least narrow
    of them measures gross value added. So the part binds such a slot from recall when
    the evidence is unanimous: every member recall scored (`ShapeDraft.scored_members`)
    that the family admits states the same value on it. For "GDP" the one scored member is
    nominal GDP. The gross value added members are Topic expansions. When the scored
    members state two or more values (a female and a male member both recalled for
    under-five mortality), the evidence picks none, and the slot stays open. Partition
    slots bind one at a time, in slot-key order, until no open slot has unanimous
    evidence. A slot `bindings` bind, by the model's `mentioned` value among others, or
    leave open as `requested_all` is not open. The family is the one
    `admit_standard_members` admits under `bindings` and `role_keys`, for a shape whose
    family the graph walk decides and the catalogue lists (`ShapeDraft.held_family`), so
    its members are the family read whole. A recall sample is left alone, since the
    family's total may be a member recall did not return. So are a family the index
    decides, whose declarations read a row's missing property as its aggregate and bind
    its defaults, and a role-bearing shape, which `elect_family` never reads.

    Returns the bindings with each such slot bound as a `sole_option` value, and the
    bindings added, in the order they bound."""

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
    """The family has a total, or the decision has nothing to read: the identity includes
    every slot of the shape. If no signature includes all requested open slots, `unopened`
    lists the other unbound properties asserted by members. The resulting breakdown is narrower
    than requested."""

    unopened: frozenset[str] = frozenset()


@dataclass(frozen=True)
class Narrow:
    """The identity includes `properties` and leaves every other what or how slot out, so a
    mint of it serves only the members asserting nothing else. `lone_signature` marks a
    family no bound or opened slot narrowed, whose members break down by one signature
    and by its subsets. The resulting breakdown is narrower than requested."""

    properties: frozenset[str]
    lone_signature: bool = False


@dataclass(frozen=True)
class Candidates:
    """The members break down by several signatures, or the slots the request opened
    do not leave any member and every member that asserts them all also asserts a slot it did not
    open. `members` maps each signature, the set of unbound properties some member asserts,
    in member order, to the family's members asserting it, recalled or not. Each signature
    has every opened slot, so each candidate includes the breakdown the question named.
    Each candidate's identity includes the `bound` properties and one signature."""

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
    """Which what and how slots the identity of a part over `shape` includes under its settled
    `bindings`, with its places bound under `role_keys`.

    The decision reads the family `admit_standard_members` admits, before any narrowing. A
    member's signature is the set of its asserted constraint properties no binding binds to
    a value. A family with a total (`family_totals`) keeps every slot, and so do a
    role-bearing shape, which `elect_family` never reads, a recall sample with no catalogue
    family (`ShapeDraft.held_family`), whose total may be a member recall did not return,
    and bindings that admit no family. The population read is the one
    `bind_partition_values` reads, with the families the code index decides and exact
    member sets beside it. Otherwise, with slots opened as ``requested_all`` (an
    operation's slot, or a breakdown the phrase names), the identity includes the bound and
    opened properties when a member asserts no other (`Narrow`). When none does, the
    signatures that include every opened slot are `Candidates`, and with no such signature the
    family keeps every slot, naming the unopened properties its members assert
    (`Keep.unopened`). With nothing opened, members asserting only bound properties
    narrow to those, one signature narrows to it beside them, and several are `Candidates`.
    Drop a signature strictly contained in another, whether comparing all signatures or
    only those that include the opened slots (`_widest`). A member whose
    constraints are unknown has no signature, since the mint drops it."""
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
    """Keep signatures in input order unless another is a strict superset. The larger
    signature's answer already serves every member the smaller one would serve."""
    return tuple(s for s in signatures if not any(s < other for other in signatures))


@dataclass(frozen=True)
class _DefaultScopeCheck:
    """Whether this call is a default-scope probe: no place
    named at all, with place_dcids threaded in as the resolved scope and
    place_dcid still None. Only that hook produces this combination. A bound
    query's place_dcids always comes with a real place_dcid. When active,
    terminal includes either that probe's short-circuit result or None to
    continue to the ordinary member-probe below.
    """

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
    """Handle default-scope queries with no place dcid and a supplied place list.

    An empty fully-bound population returns unavailable coverage with
    ``available_at_place=None``. An empty ``place_dcids`` list means the
    presence read did not find any data, so it returns ``available_at_place=False``
    with the fully-bound population admitted and zero confirmed, and
    ``family_total_absent`` when the representative is not the family's total.
    ``["Earth"]`` proceeds to the probe.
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
    """Return bare coverage when no place entity is available.

    No observation probe runs. A member must explicitly assert every bound
    property; the `served` members of those the datasets mint keeps answer, in election
    order (``elect_family``), with ``family_total_absent`` when they are one member that
    is not the family's total. Otherwise the result has ``has_data=False`` and
    ``available_at_place=None``.
    Explicit windows are echoed, while latest requests leave the window unset.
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
    """Choose probe members and whether a set binding collects several results.

    For ``kind="set"``, collect every member that explicitly matches at least
    one set value and contradicts none of its asserted set axes. Silent axes
    pass, but a sibling with no explicit set value is excluded. Without a set
    binding, probe bind-aware order. Finally, require every returned member to
    explicitly assert every bound property. Separate siblings cannot jointly
    satisfy different bound axes.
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
    """The places each of `members` is read at: each of `own_scope_members` at its default
    place scope (`ConsultedPresence.consulted_scope`) when `presence` is given, and every other member at
    `probe_entities`."""
    places = dict.fromkeys(members, tuple(probe_entities))
    if presence is not None:
        places.update((sv, presence.consulted_scope(sv).places) for sv in own_scope_members)
    return places


def facet_reads(svs: Sequence[str], places: Sequence[str]) -> list[list[str]]:
    """The `StatVar` chunks one facet read of `svs` at `places` issues: at most
    `FACET_PROBE_MAX_PAIRS_PER_POST` pairs each, or one `StatVar` when its places alone exceed
    that. A chunk is one POST, or several for a dated read of many places."""
    step = max(1, FACET_PROBE_MAX_PAIRS_PER_POST // len(places))
    return [list(svs[i : i + step]) for i in range(0, len(svs), step)]
