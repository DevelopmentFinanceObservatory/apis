from __future__ import annotations

import unicodedata
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import combinations
from typing import cast

from dfo_data_tools.indexes.statvar_members.member_groups import (
    OBSERVATION_ABOUT,
    SINGLE_READ_CONCURRENCY,
    STATISTICAL_VARIABLE,
    Confirmation,
    DegenerateObservationProperties,
    Member,
    MultiValuedConstraint,
    NotAStatisticalVariable,
    SingleReads,
    is_stub,
    root_can_prove_complete,
    roots,
)
from dfo_data_tools.indexes.statvar_members.reverse import SlotBinding
from dfo_data_tools.indexes.statvar_members.types import AbsentReading, FiveTuple, MemberArcReader
from dfo_data_tools.platform.runtime.executor import map_in_threads
from dfo_data_tools.platform.vocabulary.arc_markers import UNRESOLVED_NODE
from dfo_data_tools.platform.vocabulary.roles import declared_role_for


@dataclass
class Conflict:
    error: MultiValuedConstraint
    keys: frozenset[str]
    observation_properties: tuple[str, ...] = ()
    trusted: bool = False
    """A read with the candidate's arcs whole has shown the conflict."""
    contradicted: bool = False
    """A read alone disagreed with the read that showed the conflict."""
    unread: bool = False
    """A budget left it unread, so the conflict rests on a batch read."""

    @property
    def left_undismissed(self) -> bool:
        return self.contradicted or self.unread

    def note_roles(self, arcs: Mapping[str, tuple[str, ...]], *, trusted: bool) -> None:
        self.observation_properties += tuple(
            name
            for name in arcs.get("observationProperties", ())
            if name not in self.observation_properties
        )
        self.trusted = self.trusted or trusted

    @property
    def roles_known(self) -> bool:
        """A read never adds a value, so a present arc is proof; an empty one needs a trusted read."""
        return self.trusted or bool(self.observation_properties)

    def declares_role_class(self, role_keys: Collection[str]) -> bool:
        """Degenerate `observationProperties` cover no roles."""
        if OBSERVATION_ABOUT in self.observation_properties:
            return False
        roles = self.observation_properties or (OBSERVATION_ABOUT,)
        return role_class_covers(roles, role_keys)

    def moves_election(
        self, dcid: str, election: Election, slots: Mapping[str, SlotBinding]
    ) -> bool:
        """True when its roles are unknown, or adding it with the bound values changes the election."""
        if not self.roles_known or OBSERVATION_ABOUT in self.observation_properties:
            return True
        constraints = {name: cast(tuple[str, str], slots[name])[1] for name in self.keys}
        roles = self.observation_properties or (OBSERVATION_ABOUT,)
        return election.moved_by(
            Member(stat_var=dcid, constraints=constraints, declared_roles=roles)
        )


@dataclass
class Election:
    confirmed: Sequence[Member]
    readings: Mapping[str, AbsentReading]
    role_keys: frozenset[str]
    open_role_keys: frozenset[str]
    _without: tuple[object, ...] | None = field(default=None, init=False, repr=False)

    def moved_by(self, member: Member) -> bool:
        if self._without is None:
            self._without = self._outcome(self.confirmed)
        others = [kept for kept in self.confirmed if kept.stat_var != member.stat_var]
        return self._outcome([*others, member]) != self._without

    def _outcome(self, members: Sequence[Member]) -> tuple[object, ...]:
        election = elect(
            members,
            readings=self.readings,
            role_keys=self.role_keys,
            open_role_keys=self.open_role_keys,
        )
        return (election.family, election.members, election.role_keys, election.tied)


def is_rereadable(
    dcid: str, *, single_reads: SingleReads, arcs_complete: Callable[[str], bool]
) -> bool:
    """Whether a later walk can settle an undismissed candidate otherwise.

    It cannot once a trusted read settled the candidate. It can where the candidate rests on a batch
    read, as one a budget left unread does, or where its trusted read found no definition arc and
    another read showed one.
    """
    if arcs_complete(dcid):
        return False
    if dcid in single_reads.arcs:
        arcs = single_reads.arcs[dcid]
        if is_stub(arcs):
            return dcid in single_reads.defined
        return dcid in single_reads.budget_left
    if dcid in single_reads.absent:
        return dcid in single_reads.defined
    return True


def five_tuple_arcs_match(
    arcs: Mapping[str, tuple[str, ...]],
    *,
    population_type: str | None,
    measured_property: str | None,
    stat_type: str | None,
    measurement_qualifier: str | None,
    measurement_denominator: str | None,
    denominator_unresolved: bool = False,
) -> bool:
    """A `None` field requires an empty arc. Pass `None` for fields the lead reverse arc proves."""
    if not _matches_optional_arc(arcs, "populationType", population_type):
        return False
    if not _matches_optional_arc(arcs, "measuredProperty", measured_property):
        return False
    if not _matches_optional_arc(arcs, "statType", stat_type):
        return False
    if not _matches_optional_arc(arcs, "measurementQualifier", measurement_qualifier):
        return False
    denominator_arc = arcs.get("measurementDenominator", ())
    if measurement_denominator is None and not denominator_unresolved:
        return not denominator_arc
    if not denominator_arc:
        return False
    if measurement_denominator is None:
        return all(value == UNRESOLVED_NODE for value in denominator_arc)
    return denominator_arc == (measurement_denominator,)


def antichain_proven_complete(
    members: Sequence[Member],
    *,
    slots: Mapping[str, SlotBinding],
    readings: Mapping[str, AbsentReading],
    role_keys: frozenset[str],
) -> bool:
    """Whether a confirmed root proves that unseen members with extra constraint keys are dominated.

    The root must have exactly the `value`-bound keys and cover `role_keys`, and extra properties
    must read `aggregate`. Same-keyset twins may stay unseen.
    """
    if not root_can_prove_complete(slots=slots, readings=readings):
        return False
    return any(
        role_class_covers(root.declared_roles, role_keys) for root in roots(members, slots=slots)
    )


def root_covers_bound_keys(
    confirmed: Sequence[Member], *, slots: Mapping[str, SlotBinding], role_keys: frozenset[str]
) -> bool:
    """Whether a root covers the bound `role_keys`, so no unread candidate changes which open keys
    join.
    """
    return any(
        role_class_covers(root.declared_roles, role_keys) for root in roots(confirmed, slots=slots)
    )


def confirm_member(
    dcid: str,
    arcs: Mapping[str, tuple[str, ...]],
    *,
    five_tuple: FiveTuple,
    slots: Mapping[str, SlotBinding],
    trust_type_of: bool = False,
) -> Confirmation:
    """Whether one candidate matches the five-tuple and slots.

    A slot value that `constraintProperties` does not name counts as an absent arc, so it is
    re-read. Multi-valued constraints pass if any value does and are reported as a conflict.
    `typeOf` is checked only with `trust_type_of`.
    """
    matches, absence_caused = _matches_five_tuple(arcs, five_tuple)
    if not matches:
        return Confirmation(None, absence_rejected=absence_caused)
    constraint_names = arcs.get("constraintProperties", ())
    if any(name not in slots for name in constraint_names):
        return Confirmation(None, absence_rejected=False)
    constraints: dict[str, str] = {}
    conflict: MultiValuedConstraint | None = None
    # The read lost that name.
    absent = any(arcs.get(name) for name in slots if name not in constraint_names)
    for name in constraint_names:
        values = arcs.get(name, ())
        if not values:
            absent = True
        elif not any(_binding_allows(slots[name], value) for value in values):
            return Confirmation(None, absence_rejected=False)
        elif len(values) > 1:
            found = MultiValuedConstraint(stat_var=dcid, property=name, values=values)
            if conflict is None or (
                conflict.rests_on_unresolved_value and not found.rests_on_unresolved_value
            ):
                conflict = found
        elif not constraints_resolve((name,), {name: values[0]}):
            return Confirmation(None, absence_rejected=False)
        else:
            constraints[name] = values[0]
    if absent or any(
        binding[0] != "unbound" and name not in constraint_names for name, binding in slots.items()
    ):
        return Confirmation(None, absence_rejected=True)
    if trust_type_of and STATISTICAL_VARIABLE not in arcs.get("typeOf", ()):
        raise NotAStatisticalVariable(stat_var=dcid, type_of=arcs.get("typeOf", ()))
    if conflict is not None:
        return Confirmation(None, absence_rejected=False, conflict=conflict)
    roles = declared_roles(dcid, arcs.get("observationProperties", ()))
    return Confirmation(
        Member(stat_var=dcid, constraints=constraints, declared_roles=roles), absence_rejected=False
    )


def read_alone(
    graph: MemberArcReader, dcids: Sequence[str], *, properties: Sequence[str]
) -> dict[str, dict[str, tuple[str, ...]] | None]:
    """Reads each dcid alone, concurrently. On failure the earliest dcid's error raises, as a loop
    would.
    """

    def read(dcid: str) -> dict[str, tuple[str, ...]] | None:
        return graph.node_arcs_many([dcid], properties=properties).get(dcid)

    if len(dcids) <= 1:
        return {dcid: read(dcid) for dcid in dcids}
    reads = map_in_threads(
        read, dcids, max_workers=SINGLE_READ_CONCURRENCY, thread_name_prefix="member-read-alone"
    )
    return dict(zip(dcids, reads, strict=True))


def election_suspects(
    members: Sequence[Member],
    election: RoleClassElection,
    *,
    readings: Mapping[str, AbsentReading],
) -> list[Member]:
    """Subject-only members whose place in the election would change if they had a role.

    A family that is all subject-only yields none, since re-reading every winner would cost a
    request each.
    """
    role_keys = election.role_keys
    by_dcid = {member.stat_var: member for member in members}
    winners = [by_dcid[dcid] for dcid in election.members]
    subject_only = [member for member in members if member.declared_roles == (OBSERVATION_ABOUT,)]
    if role_class_covers((OBSERVATION_ABOUT,), role_keys):
        if len(subject_only) == len(members):
            return []
        return [member for member in winners if member.declared_roles == (OBSERVATION_ABOUT,)]
    if any(role_class_covers(member.declared_roles, role_keys) for member in members):
        winner_keys = {frozenset(member.constraints) for member in winners}
        return [
            member
            for member in subject_only
            if not any(
                dominates_constraint_keys(keys, frozenset(member.constraints), readings=readings)
                for keys in winner_keys
            )
        ]
    return []


def _matches_optional_arc(
    arcs: Mapping[str, tuple[str, ...]], property: str, expected: str | None
) -> bool:
    """`None` means an empty arc."""
    return arcs.get(property, ()) == ((expected,) if expected else ())


def _matches_five_tuple(
    arcs: Mapping[str, tuple[str, ...]], five_tuple: FiveTuple
) -> tuple[bool, bool]:
    """Returns `(matches, absence_caused)`. `UNRESOLVED_NODE` is a value."""
    if not _matches_optional_arc(arcs, "populationType", five_tuple.population_type):
        return False, False
    if not _matches_optional_arc(arcs, "measuredProperty", five_tuple.measured_property):
        return False, False
    if not _matches_optional_arc(arcs, "statType", five_tuple.stat_type):
        return False, False
    if not _matches_optional_arc(arcs, "measurementQualifier", five_tuple.measurement_qualifier):
        return False, False
    if five_tuple_arcs_match(
        arcs,
        population_type=five_tuple.population_type,
        measured_property=five_tuple.measured_property,
        stat_type=five_tuple.stat_type,
        measurement_qualifier=five_tuple.measurement_qualifier,
        measurement_denominator=five_tuple.measurement_denominator,
        denominator_unresolved=five_tuple.denominator_unresolved,
    ):
        return True, False
    absence_caused = (
        five_tuple.measurement_denominator is None
        and five_tuple.denominator_unresolved
        and not arcs.get("measurementDenominator", ())
    )
    return False, absence_caused


def constraints_resolve(declared: Collection[str], constraints: Mapping[str, str]) -> bool:
    """Every declared constraint property has a value that resolves. Search applies this same test."""
    return all(constraints.get(name, UNRESOLVED_NODE) != UNRESOLVED_NODE for name in declared)


def _binding_allows(binding: SlotBinding, value: str) -> bool:
    match binding:
        case ("unbound",):
            return True
        case ("value", ref):
            return ref == value
        case ("set", refs):
            return value in refs


def declared_roles(stat_var: str, observation_properties: tuple[str, ...]) -> tuple[str, ...]:
    """Must match `platform.vocabulary.declared_roles.declared_roles`; copied to keep this package
    independent of `materialise`.
    """
    if not observation_properties:
        return (OBSERVATION_ABOUT,)
    if OBSERVATION_ABOUT in observation_properties:
        raise DegenerateObservationProperties(
            stat_var=stat_var, observation_properties=observation_properties
        )
    return observation_properties


@dataclass(frozen=True, eq=False)
class RoleClass:
    """Compared by identity: `role_class_facts` builds one per role tuple and constraint-key set."""

    roles: tuple[str, ...]
    role_set: frozenset[str]
    keys: frozenset[str]


@dataclass(frozen=True)
class RoleClassFacts:
    class_of: Mapping[str, RoleClass]
    twin_of: Mapping[str, tuple[frozenset[tuple[str, str]], frozenset[str]]]
    """Constraint map and role set, for ids whose map appears under another role set."""
    smaller: Mapping[tuple[frozenset[tuple[str, str]], frozenset[str]], tuple[frozenset[str], ...]]
    """The strict-subset role sets under each such map, which displace it."""


def role_class_facts(
    constraints_by_id: Mapping[str, Mapping[str, str]],
    roles_by_id: Mapping[str, tuple[str, ...]],
) -> RoleClassFacts:
    """Built once, so elections over any subset are cheap."""
    classes: dict[tuple[tuple[str, ...], frozenset[str]], RoleClass] = {}
    class_of: dict[str, RoleClass] = {}
    map_of: dict[str, frozenset[tuple[str, str]]] = {}
    role_sets_by_map: dict[frozenset[tuple[str, str]], set[frozenset[str]]] = {}
    for dcid, roles in roles_by_id.items():
        constraints = constraints_by_id[dcid]
        keys = frozenset(constraints)
        role_class = classes.get((roles, keys))
        if role_class is None:
            role_class = classes[roles, keys] = RoleClass(
                roles=roles, role_set=frozenset(roles), keys=keys
            )
        class_of[dcid] = role_class
        constraint_map = map_of[dcid] = frozenset(constraints.items())
        role_sets_by_map.setdefault(constraint_map, set()).add(role_class.role_set)
    smaller = {
        (constraint_map, role_set): nested
        for constraint_map, role_sets in role_sets_by_map.items()
        if len(role_sets) > 1
        for role_set in role_sets
        if (nested := tuple(other for other in role_sets if other < role_set))
    }
    twin_of = {
        dcid: (constraint_map, class_of[dcid].role_set)
        for dcid, constraint_map in map_of.items()
        if len(role_sets_by_map[constraint_map]) > 1
    }
    return RoleClassFacts(class_of=class_of, twin_of=twin_of, smaller=smaller)


def displaced_twins(facts: RoleClassFacts, order: Sequence[str]) -> set[str]:
    """Ids displaced by a twin with the same constraint map and a strict subset of roles: the total
    wins over its breakdown.
    """
    twins = [(dcid, facts.twin_of[dcid]) for dcid in order if dcid in facts.twin_of]
    present = {twin for _dcid, twin in twins}
    return {
        dcid
        for dcid, (constraint_map, role_set) in twins
        if any(
            (constraint_map, other) in present
            for other in facts.smaller.get((constraint_map, role_set), ())
        )
    }


def covers_role_keys(declared_roles: tuple[str, ...], role_keys: Collection[str]) -> bool:
    """A key is a role name or flow-axis alias, resolved as the mint and Search resolve it."""
    return all(declared_role_for(key, declared_roles) is not None for key in role_keys)


def electing_role_keys(
    facts: RoleClassFacts,
    order: Sequence[str],
    *,
    role_keys: Collection[str],
    open_role_keys: Collection[str],
    readings: Mapping[str, AbsentReading],
) -> frozenset[str]:
    """The bound keys plus the largest set of open keys that one published id, or its role twin,
    covers.

    A tie between different largest sets adds none.
    """
    bound = frozenset(role_keys)
    open_keys = frozenset(open_role_keys) - bound
    if not open_keys:
        return bound
    placing = admitting_roles(facts, order, role_keys=bound, readings=readings)
    for size in range(len(open_keys), 0, -1):
        candidates = [bound | frozenset(subset) for subset in combinations(open_keys, size)]
        covered = [
            keys for keys in candidates if any(role_class_covers(roles, keys) for roles in placing)
        ]
        if covered:
            return covered[0] if len(covered) == 1 else bound
    return bound


def admitting_roles(
    facts: RoleClassFacts,
    order: Sequence[str],
    *,
    role_keys: Collection[str],
    readings: Mapping[str, AbsentReading],
) -> set[tuple[str, ...]]:
    """Role tuples of the ids `role_keys` alone elect and of their role twins."""
    class_of = facts.class_of
    twin_of = facts.twin_of
    reading = _elect_under(facts, order, frozenset(role_keys), readings=readings).members
    roles = {class_of[dcid].roles for dcid in reading}
    maps = {twin_of[dcid][0] for dcid in reading if dcid in twin_of}
    if maps:
        roles.update(
            class_of[dcid].roles for dcid in order if dcid in twin_of and twin_of[dcid][0] in maps
        )
    return roles


@dataclass(frozen=True)
class RoleClassElection:
    family: tuple[str, ...]
    """Ids of the elected class before reduction; every covering id on a tie."""
    members: tuple[str, ...]
    tied: bool
    """No one role set is elected, which the caller refuses."""
    role_keys: frozenset[str]
    """Bound keys plus the open ones that joined."""


def elect_role_class(
    constraints_by_id: Mapping[str, Mapping[str, str]],
    roles_by_id: Mapping[str, tuple[str, ...]],
    order: Sequence[str],
    *,
    role_keys: Collection[str],
    open_role_keys: Collection[str] = (),
    readings: Mapping[str, AbsentReading],
) -> RoleClassElection:
    """Elect the role class that answers `role_keys` among `order`, ids that already match every
    binding.

    Ids not covering the keys drop, unless none covers. The constraint antichain then keeps the
    least constrained, and twins collapse to the total. The smallest role set is elected when all
    others contain it and its constraint keys are among theirs, or when twins prove it the totals;
    otherwise the election is `tied`.
    """
    return elect_role_class_of(
        role_class_facts(
            {dcid: constraints_by_id[dcid] for dcid in order},
            {dcid: roles_by_id[dcid] for dcid in order},
        ),
        order,
        role_keys=role_keys,
        open_role_keys=open_role_keys,
        readings=readings,
    )


def elect_role_class_of(
    facts: RoleClassFacts,
    order: Sequence[str],
    *,
    role_keys: Collection[str],
    open_role_keys: Collection[str] = (),
    readings: Mapping[str, AbsentReading],
) -> RoleClassElection:
    """`elect_role_class` over prebuilt facts, for many subsets of one set of ids."""
    return _elect_under(
        facts,
        order,
        electing_role_keys(
            facts, order, role_keys=role_keys, open_role_keys=open_role_keys, readings=readings
        ),
        readings=readings,
    )


def _elect_under(
    facts: RoleClassFacts,
    order: Sequence[str],
    role_keys: frozenset[str],
    *,
    readings: Mapping[str, AbsentReading],
) -> RoleClassElection:
    class_of = facts.class_of
    present = {class_of[dcid] for dcid in order}
    covering = {
        role_class for role_class in present if role_class_covers(role_class.roles, role_keys)
    }
    candidates = covering or present
    covered = (
        tuple(order)
        if len(candidates) == len(present)
        else tuple(dcid for dcid in order if class_of[dcid] in candidates)
    )
    key_sets = {role_class.keys for role_class in candidates}
    minimal = {
        role_class
        for role_class in candidates
        if not any(
            dominates_constraint_keys(other, role_class.keys, readings=readings)
            for other in key_sets
        )
    }
    least_constrained = (
        covered
        if len(minimal) == len(candidates)
        else tuple(dcid for dcid in covered if class_of[dcid] in minimal)
    )
    displaced = displaced_twins(facts, least_constrained)
    survivors = (
        tuple(dcid for dcid in least_constrained if dcid not in displaced)
        if displaced
        else least_constrained
    )
    survivor_classes = {class_of[dcid] for dcid in survivors} if displaced else minimal
    role_sets = {role_class.role_set for role_class in survivor_classes}
    smallest = min(role_sets, key=len, default=frozenset())
    if not all(smallest <= role_set for role_set in role_sets) or not (
        _keys_inside(survivor_classes, smallest)
        or _twin_proven_totals(facts, survivors, displaced, smallest)
    ):
        return RoleClassElection(family=covered, members=survivors, tied=True, role_keys=role_keys)
    family_classes = {role_class for role_class in candidates if role_class.role_set == smallest}
    family = (
        covered
        if len(family_classes) == len(candidates)
        else tuple(dcid for dcid in covered if class_of[dcid] in family_classes)
    )
    if len(role_sets) <= 1:
        return RoleClassElection(family=family, members=survivors, tied=False, role_keys=role_keys)
    family_key_sets = {role_class.keys for role_class in family_classes}
    family_minimal = {
        role_class
        for role_class in family_classes
        if not any(
            dominates_constraint_keys(other, role_class.keys, readings=readings)
            for other in family_key_sets
        )
    }
    members = tuple(dcid for dcid in family if class_of[dcid] in family_minimal)
    return RoleClassElection(family=family, members=members, tied=False, role_keys=role_keys)


def _twin_proven_totals(
    facts: RoleClassFacts,
    survivors: Sequence[str],
    displaced: Collection[str],
    role_set: frozenset[str],
) -> bool:
    """Whether the survivors of `role_set` are totals the dataset publishes both ways and no other
    survivor has a twin.

    World Bank IDS does this for its recipient totals. Without a twin nothing proves a total, so the
    election ties.
    """
    displaced_maps = {facts.twin_of[dcid][0] for dcid in displaced}
    totals = False
    for dcid in survivors:
        if facts.class_of[dcid].role_set == role_set:
            twin = facts.twin_of.get(dcid)
            if twin is None or twin[0] not in displaced_maps:
                return False
            totals = True
        elif dcid in facts.twin_of:
            return False
    return totals


def _keys_inside(classes: Collection[RoleClass], role_set: frozenset[str]) -> bool:
    own = {role_class.keys for role_class in classes if role_class.role_set == role_set}
    others = {role_class.keys for role_class in classes if role_class.role_set != role_set}
    return all(keys <= other for keys in own for other in others)


def role_class_covers(declared_roles: tuple[str, ...], role_keys: Collection[str]) -> bool:
    """With no role key, only a subject-only member covers."""
    if role_keys:
        return covers_role_keys(declared_roles, role_keys)
    return declared_roles == (OBSERVATION_ABOUT,)


def elect(
    members: Sequence[Member],
    *,
    readings: Mapping[str, AbsentReading],
    role_keys: frozenset[str],
    open_role_keys: frozenset[str] = frozenset(),
) -> RoleClassElection:
    by_dcid = {member.stat_var: member for member in members}
    return elect_role_class(
        {dcid: member.constraints for dcid, member in by_dcid.items()},
        {dcid: member.declared_roles for dcid, member in by_dcid.items()},
        tuple(by_dcid),
        role_keys=role_keys,
        open_role_keys=open_role_keys,
        readings=readings,
    )


def sorted_members(members: Sequence[Member], kept: Sequence[str]) -> tuple[Member, ...]:
    """Sorted by NFC-normalised `StatVar`."""
    by_dcid = {member.stat_var: member for member in members}
    return tuple(
        sorted(
            (by_dcid[dcid] for dcid in kept),
            key=lambda member: unicodedata.normalize("NFC", member.stat_var),
        )
    )


def minimal_antichain(
    members: Sequence[Member],
    *,
    readings: Mapping[str, AbsentReading],
    role_keys: frozenset[str] = frozenset(),
    open_role_keys: frozenset[str] = frozenset(),
) -> tuple[Member, ...]:
    return sorted_members(
        members,
        elect(
            members, readings=readings, role_keys=role_keys, open_role_keys=open_role_keys
        ).members,
    )


def antichain_minimal_ids(
    keys_by_id: Mapping[str, frozenset[str]],
    order: Sequence[str],
    *,
    readings: Mapping[str, AbsentReading],
) -> tuple[str, ...]:
    """Keeps unkeyed ids."""
    ids_with_keys = frozenset(keys_by_id)
    distinct_key_sets = frozenset(
        keys_by_id[item_id] for item_id in order if item_id in ids_with_keys
    )
    dominated_key_sets = {
        keys
        for keys in distinct_key_sets
        if any(
            dominates_constraint_keys(other_keys, keys, readings=readings)
            for other_keys in distinct_key_sets
        )
    }
    return tuple(
        item_id
        for item_id in order
        if item_id not in ids_with_keys or keys_by_id[item_id] not in dominated_key_sets
    )


def dominates_constraint_keys(
    dominator_keys: frozenset[str],
    dominated_keys: frozenset[str],
    *,
    readings: Mapping[str, AbsentReading],
) -> bool:
    """Any `not_declared` missing property blocks domination."""
    if not dominator_keys < dominated_keys:
        return False
    return all(
        readings.get(property, "aggregate") == "aggregate"
        for property in dominated_keys - dominator_keys
    )
