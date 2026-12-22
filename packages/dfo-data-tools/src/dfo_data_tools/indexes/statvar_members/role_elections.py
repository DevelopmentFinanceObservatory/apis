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
    """A conflicted candidate as `_Confirmer` records it."""

    error: MultiValuedConstraint
    keys: frozenset[str]
    observation_properties: tuple[str, ...] = ()
    trusted: bool = False
    """Set once a read that holds the candidate's arcs whole has shown the conflict: a read
    alone, or a read whose reader holds its arcs complete. Such a read holds the
    `observationProperties` arc whole too."""
    contradicted: bool = False
    """Set when a read alone of the candidate found no node, or found it a member
    (`_Confirmer.read_alone`), though an earlier read showed its conflicting arc."""
    unread: bool = False
    """Set when a pass needed a read alone of the candidate and its budget left it unread
    (`_Confirmer.read_alone`), so the conflict rests on a batch read."""

    @property
    def left_undismissed(self) -> bool:
        """Whether the walk leaves the conflict to a later read: its read alone contradicted
        the read that showed it, or no read alone reached it."""
        return self.contradicted or self.unread

    def note_roles(self, arcs: Mapping[str, tuple[str, ...]], *, trusted: bool) -> None:
        """Join the `observationProperties` `arcs` name, marking the conflict `trusted` when
        the read has the candidate's arcs whole."""
        self.observation_properties += tuple(
            name
            for name in arcs.get("observationProperties", ())
            if name not in self.observation_properties
        )
        self.trusted = self.trusted or trusted

    @property
    def roles_known(self) -> bool:
        """Whether a read showed the declared roles: a present arc, since a read never adds
        a value, or an empty one a trusted read returned."""
        return self.trusted or bool(self.observation_properties)

    def declares_role_class(self, role_keys: Collection[str]) -> bool:
        """Whether the roles the candidate declares are ones the elected role class covers
        (`role_class_covers`). Degenerate `observationProperties` cover none."""
        if OBSERVATION_ABOUT in self.observation_properties:
            return False
        roles = self.observation_properties or (OBSERVATION_ABOUT,)
        return role_class_covers(roles, role_keys)

    def moves_election(
        self, dcid: str, election: Election, slots: Mapping[str, SlotBinding]
    ) -> bool:
        """Whether this root-keyed conflict could change `election`: its roles are unknown or
        degenerate, or the election read with the candidate as a member with the bound
        value of each of its keys differs from the one read without it."""
        if not self.roles_known or OBSERVATION_ABOUT in self.observation_properties:
            return True
        constraints = {name: cast(tuple[str, str], slots[name])[1] for name in self.keys}
        roles = self.observation_properties or (OBSERVATION_ABOUT,)
        return election.moved_by(
            Member(stat_var=dcid, constraints=constraints, declared_roles=roles)
        )


@dataclass
class Election:
    """The walk's final election inputs, for `Conflict.moves_election` to read with one more
    member. The election without it is run once, on first use."""

    confirmed: Sequence[Member]
    readings: Mapping[str, AbsentReading]
    role_keys: frozenset[str]
    open_role_keys: frozenset[str]
    _without: tuple[object, ...] | None = field(default=None, init=False, repr=False)

    def moved_by(self, member: Member) -> bool:
        """Whether adding `member` changes the family, members, role keys or tie."""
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
    """Whether a later walk can settle `dcid`, a candidate this walk left undismissed,
    otherwise (`MemberGroup.undismissed_rereadable`).

    Not when the reader has its arcs complete. A trusted read is a read alone
    (`SingleReads.arcs`) or a read with no probe budget that did not find any node
    (`SingleReads.absent`). One that did not find any node, or has no definition arc
    (`is_stub`), settles the candidate unless another read showed a definition arc
    (`SingleReads.defined`), as `_read_root_twins` trusts such a read. A read alone that
    includes a definition arc settles it too: a pass that leaves a candidate so read
    undismissed does so because the read contradicts the reverse index, which named the
    candidate under arcs that read lacks. The exception is a candidate a pass needed to read
    alone again and left past its budget (`SingleReads.budget_left`). That candidate, and one
    no trusted read reached, rests on a batch read, which can drop an arc, so a later walk,
    whose budgets may reach it, can settle it."""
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
    """Check the five-tuple arcs exactly. A `None` field requires an empty candidate arc.
    unresolved denominators match `UNRESOLVED_NODE`. Pass `None` for fields already
    proven by the lead reverse arc. Scalar arguments support other tuple types."""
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
    """A confirmed root member proves that unseen members with extra constraint keys
    would be dominated, whether they sit past a truncated page or behind a read that
    could not be trusted. Same-keyset twins may remain unseen.

    Let `B` be the `value`-bound slot keys. Every member includes `B`. A confirmed
    member with exactly those keys dominates members with extra keys when each
    extra property reads `aggregate`. This covers unbound slots because their
    keys can only extend `B`.

    The root must cover `role_keys` (`role_class_covers`). The election reduces constraint
    keys among the covering members only, so a root outside them dominates nothing, and an
    unread member that covers would replace it.

    The argument compares constraint keys. An unseen member of equal keys that declares
    fewer roles than the root would be elected over it, so a truncated page also needs
    `_root_elects_role_class`.

    Returns `False` when `root_can_prove_complete` rules the argument out for these slots."""
    if not root_can_prove_complete(slots=slots, readings=readings):
        return False
    return any(
        role_class_covers(root.declared_roles, role_keys) for root in roots(members, slots=slots)
    )


def root_covers_bound_keys(
    confirmed: Sequence[Member], *, slots: Mapping[str, SlotBinding], role_keys: frozenset[str]
) -> bool:
    """Whether a root among `confirmed` covers the bound `role_keys` (`role_class_covers`),
    so that no unread candidate changes which open keys join them.

    The open keys join by what the election under the bound keys alone reads
    (`electing_role_keys`). A root that covers the bound keys is a candidate of that
    election and dominates every candidate with more constraint keys, under the bindings
    `antichain_proven_complete` accepts. The election then reads members of the root's
    constraint map whatever sits unread, and the members that place an open key for it
    have that map too. A root that covers the elected keys covers a bound key among
    them. With no bound key only a subject-only root does: beside a role-bearing root
    alone, an unread subject-only member of more constraint keys would be read in its
    place, and an open key would join only if a twin of that member placed it."""
    return any(
        role_class_covers(root.declared_roles, role_keys) for root in roots(confirmed, slots=slots)
    )


def is_unasked_identity_rate(constraints: Mapping[str, str], *, target_bound: bool) -> bool:
    """Whether `constraints` are those of an exchange rate converting a currency to itself,
    which is 1 everywhere, under slots that leave `toCurrency` open (`target_bound` False).
    Such a rate is a member only of a family bound to that currency on both sides."""
    source = constraints.get("fromCurrency")
    return not target_bound and source is not None and source == constraints.get("toCurrency")


def confirm_member(
    dcid: str,
    arcs: Mapping[str, tuple[str, ...]],
    *,
    five_tuple: FiveTuple,
    slots: Mapping[str, SlotBinding],
    trust_type_of: bool = False,
) -> Confirmation:
    """Exclude candidates whose five-tuple or slot bindings fail, required arcs are
    absent, or undeclared constraints appear. Identity slots require resolvable
    refs, so unbound unresolved markers fail. The rate of a currency to itself fails while
    `toCurrency` is open (`is_unasked_identity_rate`). A constraint with multiple values passes its
    binding when any of them does, whatever their order. Every other check applies as well, so
    a candidate any of them rejects is rejected. One that would otherwise confirm yields no
    member and includes its first multi-valued constraint (`Confirmation.conflict`), which
    the walk settles after its final election (`_Confirmer.settle`).

    Check `typeOf` only when `trust_type_of=True`, on trusted winner re-reads.
    Missing `typeOf` in a batch remains inconclusive."""
    matches, absence_caused = _matches_five_tuple(arcs, five_tuple)
    if not matches:
        return Confirmation(None, absence_rejected=absence_caused)
    constraint_names = arcs.get("constraintProperties", ())
    if any(name not in slots for name in constraint_names):
        return Confirmation(None, absence_rejected=False)
    constraints: dict[str, str] = {}
    conflict: MultiValuedConstraint | None = None
    absent = False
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
    target_bound = slots.get("toCurrency", ("unbound",))[0] != "unbound"
    if is_unasked_identity_rate(constraints, target_bound=target_bound):
        return Confirmation(None, absence_rejected=False)
    roles = declared_roles(dcid, arcs.get("observationProperties", ()))
    return Confirmation(
        Member(stat_var=dcid, constraints=constraints, declared_roles=roles), absence_rejected=False
    )


def read_alone(
    graph: MemberArcReader, dcids: Sequence[str], *, properties: Sequence[str]
) -> dict[str, dict[str, tuple[str, ...]] | None]:
    """Read each of `dcids` alone, `SINGLE_READ_CONCURRENCY` at a time, each read under a
    copy of the caller's context (`dfo_data_tools.platform.runtime.executor.map_in_threads`), and return the
    reads by dcid. On a failed read no further read starts, the started ones finish, and the
    failure of the earliest dcid raises, as a loop over `dcids` would raise it."""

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
    """The subject-only members whose place in `election`, run over `members`, would
    change if their `observationProperties` arc had a role.

    When a subject-only member does not cover the election's keys and another member does,
    coverage drops it. A member any winner's constraint keys dominate
    (`dominates_constraint_keys`) falls to that winner whatever it declares. Every other
    one is a suspect. When a subject-only member covers, which does not need any role key or
    `observationAbout` alone, a subject-only winner is a suspect once some member declares
    a role: declaring one would take it out of the class. A family in which every member
    reads subject-only offers the election no other class and yields no suspect, since
    reading each of its winners alone would cost one request per winner, up to
    `DEFAULT_MEMBER_CAP`."""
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
    """Match one value exactly. `None` represents an empty arc tuple."""
    return arcs.get(property, ()) == ((expected,) if expected else ())


def _matches_five_tuple(
    arcs: Mapping[str, tuple[str, ...]], five_tuple: FiveTuple
) -> tuple[bool, bool]:
    """Return `(matches, absence_caused)`. For unresolved-denominator asks, an empty
    denominator arc sets `absence_caused=True`. Reverse filters establish value
    presence, while candidate reads establish absence. `UNRESOLVED_NODE` is a value.
    Unresolved asks match only markers, and concrete dcids reject them;
    `_ProvisionalDenominatorReader` has already written the marker for a target typed
    exactly `ProvisionalNode`."""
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
    """Whether every constraint property in `declared`, the properties a member lists in
    `constraintProperties`, includes a value in `constraints` that resolves to a node.

    The walk admits no member that declares a constraint property with no value, or whose
    value reads as `UNRESOLVED_NODE`, bound or not (`confirm_member`). Search applies this
    same test to the members an answer lists."""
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
    """Mirrors `dfo_data_tools.platform.vocabulary.declared_roles.declared_roles`'s contract exactly
    (defined here to keep this package independent of `dfo_data_tools.materialise`)."""
    if not observation_properties:
        return (OBSERVATION_ABOUT,)
    if OBSERVATION_ABOUT in observation_properties:
        raise DegenerateObservationProperties(
            stat_var=stat_var, observation_properties=observation_properties
        )
    return observation_properties


@dataclass(frozen=True, eq=False)
class RoleClass:
    """What `elect_role_class` reads of the ids that declare one role tuple and one set of
    constraint keys. `role_class_facts` builds one instance per pair, so instances compare
    by identity."""

    roles: tuple[str, ...]
    role_set: frozenset[str]
    keys: frozenset[str]


@dataclass(frozen=True)
class RoleClassFacts:
    """The per-id facts `elect_role_class` reads, built once (`role_class_facts`) so that
    elections over any subset of the ids read them."""

    class_of: Mapping[str, RoleClass]
    """Each id's role class."""
    twin_of: Mapping[str, tuple[frozenset[tuple[str, str]], frozenset[str]]]
    """Each id that may have a role twin, mapped to its constraint map and role set: the
    ids whose constraint map other ids hold under another role set."""
    smaller: Mapping[tuple[frozenset[tuple[str, str]], frozenset[str]], tuple[frozenset[str], ...]]
    """For each such constraint map and role set, the role sets held under that map that
    are strict subsets of it: the twins that displace it."""


def role_class_facts(
    constraints_by_id: Mapping[str, Mapping[str, str]],
    roles_by_id: Mapping[str, tuple[str, ...]],
) -> RoleClassFacts:
    """Return the facts `elect_role_class_of` reads for the ids of `roles_by_id`.

    Twin candidates group by constraint map, and each group compares its distinct role
    sets, so the work grows with the number of distinct sets, not the number of ids."""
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
    """The ids of `order` a role twin among `order` displaces: one with the same constraint
    map and a role set that is a strict subset of theirs. The id declaring the strict
    superset is a breakdown over the extra roles and the other is its total, so the
    breakdown is displaced. The result does not depend on the order given."""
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
    """Return whether `declared_roles` places every key of `role_keys`.

    A key is a declared role name or a flow-axis alias, resolved by
    `dfo_data_tools.platform.vocabulary.roles.declared_role_for`, the resolver the mint's reproducibility check
    and Search's role path apply."""
    return all(declared_role_for(key, declared_roles) is not None for key in role_keys)


def electing_role_keys(
    facts: RoleClassFacts,
    order: Sequence[str],
    *,
    role_keys: Collection[str],
    open_role_keys: Collection[str],
    readings: Mapping[str, AbsentReading],
) -> frozenset[str]:
    """Return the role keys an election over the ids of `order` reads.

    `role_keys` are bound and `open_role_keys` open. An open key guides the election as a
    preference, and joins the bound keys only where the ids the bound keys alone elect
    publish an indicator by it: one of those ids, or an id of `order` with the constraint
    map of one, its role twin, places it. A by-creditor twin places an open creditor and
    displaces its total. A two-role id of other constraint values is a twin of no total,
    so it places nothing for a question the totals answer, and the key is set aside.

    The keys are `role_keys` and the largest subset of `open_role_keys` that one such id
    covers together with them (`role_class_covers`). When two or more different subsets
    of that largest size are covered, no open key outranks another and the keys are
    `role_keys` alone, as they are when no such id covers any open key, so the election
    runs as it would were the role unnamed."""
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
    """Return the role tuples of the indicator the ids of `order` publish for a question that
    binds `role_keys`: those of the ids `role_keys` alone elect, every id the election
    leaves when it ties, and those of the ids of `order` that have the constraint map of
    one of them under another role set, its role twins.

    A key one of these tuples places is one the ids have an indicator by, so it joins an
    election as an open key (`electing_role_keys`). Asked with no role key, they are the
    roles a dataset publishing the ids declares."""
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
    """The role class `elect_role_class` elects and its reduction."""

    family: tuple[str, ...]
    """Ids of the elected class before antichain reduction, in the order given: the
    covering ids that declare the elected role set. Every covering id when the election
    ties."""
    members: tuple[str, ...]
    """The antichain of `family` over constraint keys, in the order given. Every id the
    constraint antichain and the role-twin collapse leave when the election ties."""
    tied: bool
    """Whether the ids the antichain and the twin collapse leave declare more than one role
    set and no one of them is elected, which the caller refuses."""
    role_keys: frozenset[str]
    """The keys the election ran under: the bound ones and the open ones that joined
    (`electing_role_keys`). An election over the same ids that binds these keys and
    leaves none open elects the same family and members."""


def elect_role_class(
    constraints_by_id: Mapping[str, Mapping[str, str]],
    roles_by_id: Mapping[str, tuple[str, ...]],
    order: Sequence[str],
    *,
    role_keys: Collection[str],
    open_role_keys: Collection[str] = (),
    readings: Mapping[str, AbsentReading],
) -> RoleClassElection:
    """Elect the role class that answers `role_keys` among matched members.

    `order` lists the ids that already match the five-tuple and every binding, with
    their constraint maps in `constraints_by_id` and declared roles in `roles_by_id`.

    `open_role_keys` join `role_keys` where the ids `role_keys` alone elect, or a role twin
    of one, place them, and are set aside otherwise (`electing_role_keys`).
    `RoleClassElection.role_keys` has the keys the election ran under. Role coverage
    runs first: an id whose roles do not place every key (`covers_role_keys`) is dropped.
    When no id covers them, every id stays, and the caller's reproducibility check names
    the roles no member declares. An identity that binds no role key is about its
    subject, the role an entity named without one takes, so the subject-only ids cover
    it, and every id stays when none is subject-only.

    The antichain over constraint keys under `readings` then keeps the least-constrained
    ids, and role twins among them collapse to the total (`displaced_twins`): of two
    ids with equal constraint maps whose role sets nest, the one declaring fewer roles
    survives. A recipient-only total displaces its by-creditor twin when only the
    recipient is bound, and the twin alone covers a bound creditor.

    Of the role sets the ids left declare, the smallest is elected when every other one
    contains it and the constraint keys of each id left that declares it are among those
    of each id left that declares another: an id declaring a role the keys do not ask for
    leaves when ids with fewer roles and its constraint keys can answer. A
    by-creditor indicator with no total at its constraint values leaves for the totals
    with other values of the same keys, and answers once the creditor is bound. The
    family is every covering id of the elected role set and the members are the antichain
    of the family alone, since an id of a role set the election does not read dominates
    nothing. Role sets none of which sits inside all the others all survive, as do nested
    role sets whose ids use other constraint keys: an indicator with fewer roles is the
    total of none that breaks down by another property. `tied` reports both. Nested role
    sets on other keys elect the smallest when twins prove it the totals
    (`_twin_proven_totals`): each id left that declares it displaced its twin, and no
    other id left has one. Recipient-only IDS disbursements elect so, where the walk and
    the Datasets mint refused them with `MemberRoleDisagreement`."""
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
    """`elect_role_class` over ids whose facts `role_class_facts` built, for a caller that
    elects over many subsets of one set of ids. Coverage, the antichain and the family
    are decided once per role class, so an election reads each id a few times, and an
    election with open keys runs twice: under the bound keys, then under the keys that
    joined."""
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
    """`elect_role_class_of` under `role_keys` alone, with no open key."""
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
    """Whether the survivors declaring `role_set` are totals their dataset publishes over
    the roles the other survivors add, and those others are indicators it publishes only by
    those roles.

    Each survivor declaring `role_set` displaced a role twin among the ids elected over
    (`displaced_twins`), so the dataset publishes its constraint map both ways. No other survivor
    has a role twin among those ids, so none is a breakdown of a total the election reads.
    World Bank IDS publishes its recipient totals of disbursements by creditor type, debtor
    type, maturity, guarantee and netting, each beside its by-creditor twin, and two
    by-creditor indicator keyed on the financing resource that have one lender each, the
    International Monetary Fund and the International Development Association. A question
    binding the recipient alone elects the totals. One binding the creditor too elects the
    lender's indicator, which alone place it. A recipient-only indicator with no twin proves no
    total, so a guaranteed debt total beside debt by creditor still ties."""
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
    """Whether the constraint keys of each class of `classes` declaring `role_set` are
    among those of each class declaring another role set, the test under which
    `elect_role_class` reads the first as totals of the second."""
    own = {role_class.keys for role_class in classes if role_class.role_set == role_set}
    others = {role_class.keys for role_class in classes if role_class.role_set != role_set}
    return all(keys <= other for keys in own for other in others)


def role_class_covers(declared_roles: tuple[str, ...], role_keys: Collection[str]) -> bool:
    """`elect_role_class`'s coverage: `declared_roles` place every role key
    (`covers_role_keys`), or with no role key, they declare the subject alone."""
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
    """Run `elect_role_class` over confirmed members, keyed by `StatVar`."""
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
    """Return the members named in `kept`, sorted by NFC-normalised `StatVar`."""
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
    """Keep the members `elect_role_class` leaves minimal under `role_keys` and
    `open_role_keys`.
    A proper subset of constraint keys dominates when each added property reads
    `aggregate`, and among survivors with equal constraint maps a proper subset of
    roles displaces its superset.
    `not_declared` properties represent distinct populations.

    An `unbound` slot selects the least-constrained member that covers it, while
    `set` expands across values. Equal key sets remain together because domination
    requires a proper subset. The shared reducer preserves order and keys by `StatVar`."""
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
    """Retain ordered ids that survive domination. Keep unkeyed ids and ignore key sets
    outside `order`. Compare distinct key sets once, then apply results to matching ids."""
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
    """Return whether `dominator_keys` is a proper subset and every missing property
    reads `aggregate`. Unspecified properties default to `aggregate`. Any
    `not_declared` property blocks domination."""
    if not dominator_keys < dominated_keys:
        return False
    return all(
        readings.get(property, "aggregate") == "aggregate"
        for property in dominated_keys - dominator_keys
    )
