from __future__ import annotations

import threading
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import NamedTuple, cast

from dfo_data_tools.indexes.statvar_members.reverse import SlotBinding, reverse_request
from dfo_data_tools.indexes.statvar_members.reverse import safe_slot_filters as _safe_slot_filters
from dfo_data_tools.indexes.statvar_members.types import (
    AbsentReading,
    FiveTuple,
    MemberArcReader,
    SubjectPage,
)
from dfo_data_tools.platform.vocabulary.arc_markers import UNRESOLVED_NODE
from dfo_data_tools.platform.vocabulary.roles import declared_role_for


def slot_bindings_from_identity(
    slots: Sequence[Mapping[str, object]],
    *,
    widen: Callable[[str], Sequence[str]],
) -> dict[str, SlotBinding]:
    """Identity slots as `SlotBinding`s, widening `value` and `set` refs through `widen`.

    A widened `value` becomes `set`, losing the server-side filter and completeness proof. `exact`
    never widens, and a one-ref set becomes `value`, as the two spellings hash to one `spec_id`.
    """
    result: dict[str, SlotBinding] = {}
    for slot in slots:
        prop = cast(str, slot["property"])
        binding = cast("Mapping[str, object]", slot.get("binding", {}))
        state = binding.get("state")
        if state == "value":
            ref = cast(str, binding["ref"])
            widened = tuple(widen(ref))
            result[prop] = ("set", widened) if len(widened) > 1 else ("value", ref)
        elif state == "exact":
            result[prop] = ("value", cast(str, binding["ref"]))
        elif state == "set":
            refs = cast("Sequence[str]", binding["refs"])
            widened_refs = tuple(
                dict.fromkeys(descendant for ref in refs for descendant in widen(ref))
            )
            result[prop] = (
                ("set", widened_refs) if len(widened_refs) > 1 else ("value", widened_refs[0])
            )
        else:
            result[prop] = ("unbound",)
    return result


def five_tuple_from_identity(shape_member: Mapping[str, object]) -> FiveTuple:
    """An unresolved denominator sets `denominator_unresolved` with no ref."""
    denominator = cast("Mapping[str, object] | None", shape_member.get("measurement_denominator"))
    measurement_denominator: str | None = None
    denominator_unresolved = False
    if denominator is not None:
        if "ref" in denominator:
            measurement_denominator = cast(str, denominator["ref"])
        else:
            denominator_unresolved = True
    return FiveTuple(
        population_type=cast("str | None", shape_member.get("population_type")),
        measured_property=cast("str | None", shape_member.get("measured_property")),
        stat_type=cast("str | None", shape_member.get("stat_type")),
        measurement_qualifier=cast("str | None", shape_member.get("measurement_qualifier")),
        measurement_denominator=measurement_denominator,
        denominator_unresolved=denominator_unresolved,
    )


CANDIDATE_CAP = 4_000
"""Raw candidate ceiling, sized to fit Search's deadline. Measure a wider identity before raising
it.
"""


DEFAULT_MEMBER_CAP = 700
"""Shared by the Datasets doors and Search, so both enumerate under one cap."""


DEFAULT_SUBJECT_CEILING = 20_000
"""Subjects a full read takes. It is part of the cache key, so Search and the Datasets mint use one
value to share groups.
"""


SINGLE_READ_CONCURRENCY = 8
"""Each read takes one of the graph client's shared `node_arc_many_total_concurrency` slots."""


EXTRA_CANDIDATE_PROBE_BUDGET = 32
"""Only `extra_candidates`, which may not exist and cost one POST each, are budgeted."""


_FIVE_TUPLE_PROPERTIES = (
    "populationType",
    "measuredProperty",
    "statType",
    "measurementQualifier",
    "measurementDenominator",
    "constraintProperties",
    "observationProperties",
    "typeOf",
)
"""`typeOf` identifies candidates that are no StatVar."""


EMPTY_ARCS: Mapping[str, dict[str, tuple[str, ...]] | None] = MappingProxyType({})


STATISTICAL_VARIABLE = "StatisticalVariable"


OBSERVATION_ABOUT = "observationAbout"


_MEASUREMENT_DENOMINATOR = "measurementDenominator"


_PROVISIONAL_NODE_TYPES = ("ProvisionalNode",)
"""A denominator target typed so reads as unresolved though it has a dcid, as Search reads it."""


@dataclass(frozen=True)
class Member:
    stat_var: str
    constraints: Mapping[str, str]
    declared_roles: tuple[str, ...]
    unresolved_denominator: str | None = None
    """The denominator named under an unresolved-denominator ask, when exactly one target has a
    dcid.
    """


@dataclass(frozen=True)
class MemberGroup:
    five_tuple: FiveTuple
    members: tuple[Member, ...]
    family: tuple[str, ...]
    """Every confirmed candidate of the elected role class before antichain reduction. Dominated
    entries keep their batch-read confirmation, with no trusted re-read.
    """
    candidates_considered: int
    candidate_cap: int
    """The window `candidates_considered` was read inside, which a caller reports as the ceiling a
    truncated page crossed.
    """
    truncated: bool
    """The first read hit its window. Only `proven_complete` says whether `members` can miss a
    dominating member.
    """
    proven_complete: bool
    """No candidate past the window could dominate a member. A same-keyset duplicate may still be
    unseen, so the result can be narrower but is still correct.
    """
    root_confirmed: bool
    """A confirmed member with exactly the `value`-bound keys dominates every unread candidate,
    which settles membership but not a duplicate's role agreement.
    """
    inconsistent_candidates: tuple[str, ...] = ()
    """Candidates excluded because the graph's forward read could not be trusted; they may well
    match.
    """
    stub_candidates: tuple[str, ...] = ()
    """Root twins with no definition arc on a trusted read, settled as non-members. Only under
    `root_confirmed`, since without a root a stub could stand for it.
    """
    multi_valued_candidates: tuple[str, ...] = ()
    """Candidates left out because a constraint arc has two or more values, in candidate order.

    Listed only under a confirmed root that dominates them. Their `typeOf` is unchecked. On a
    truncated group they are a sample.
    """
    unresolved_multi_valued_candidates: tuple[str, ...] = ()
    """Conflicts resting on an unresolved value that could join `family` if resolved, so
    `stated_family` is `None`.
    """
    undismissed_candidates: tuple[str, ...] = ()
    """The `inconsistent_candidates` that could change `members` or their role agreement."""
    undismissed_rereadable: bool = False
    """A later walk can dismiss an undismissed candidate. The shared cache then skips the group and
    the doors refuse it as retryable.
    """
    full_read: bool = False
    """The whole filtered reverse set was read."""
    elected_open_role_keys: frozenset[str] = frozenset()
    """Open role keys the final election read. Asking exactly these elects the same members."""
    conflict_role_reads: int = 0

    @property
    def stated_family(self) -> frozenset[str] | None:
        """`family` when the walk read every candidate and none is unresolved, else `None`. The
        Datasets mint and Search both digest this, so the two agree.
        """
        if self.truncated or self.unresolved_multi_valued_candidates:
            return None
        return frozenset(self.family)


class MemberReadDeadline(TimeoutError):
    """A walk's read started or failed past `deadline`. It says nothing about the set's size, so
    treat it as transient.
    """

    def __init__(
        self, *, five_tuple: FiveTuple, candidates_considered: int, candidate_cap: int
    ) -> None:
        self.five_tuple = five_tuple
        self.candidates_considered = candidates_considered
        self.candidate_cap = candidate_cap
        super().__init__(
            f"the member walk of {five_tuple!r} ran past its deadline after "
            f"{candidates_considered} candidates of a {candidate_cap}-candidate window"
        )


class MemberEnumerationTooLarge(Exception):
    """The confirmed, antichain-reduced member count exceeds `member_cap`."""

    def __init__(self, *, five_tuple: FiveTuple, count: int, member_cap: int) -> None:
        self.five_tuple = five_tuple
        self.count = count
        self.member_cap = member_cap
        super().__init__(
            f"{count} members are consistent with the slot bindings for {five_tuple!r}, "
            f"exceeding member_cap={member_cap}"
        )


class DegenerateObservationProperties(Exception):
    """A candidate declares `observationAbout` among its `observationProperties`."""

    def __init__(self, *, stat_var: str, observation_properties: tuple[str, ...]) -> None:
        self.stat_var = stat_var
        self.observation_properties = observation_properties
        super().__init__(
            f"{stat_var!r}'s observationProperties non-emptily declares observationAbout: "
            f"{observation_properties!r}"
        )


class MultiValuedConstraint(Exception):
    """A matching constraint property has more than one value. Raised only when no later read under
    the generation can change it, so the refusal is final.
    """

    def __init__(self, *, stat_var: str, property: str, values: tuple[str, ...]) -> None:
        self.stat_var = stat_var
        self.property = property
        self.values = values
        self.conflict_role_reads = 0
        super().__init__(
            f"{stat_var!r}'s {property!r} constraint arc carries {len(values)} bound values, "
            f"not one: {values!r}"
        )

    @property
    def rests_on_unresolved_value(self) -> bool:
        """Whether the other value is an unresolved target, which no read under the same generation
        tells.
        """
        return UNRESOLVED_NODE in self.values and len(set(self.values) - {UNRESOLVED_NODE}) < 2


class NotAStatisticalVariable(Exception):
    """A trusted re-read finds a winner is no `StatVar`, or has no node."""

    def __init__(self, *, stat_var: str, type_of: tuple[str, ...]) -> None:
        self.stat_var = stat_var
        self.type_of = type_of
        super().__init__(
            f"{stat_var!r}'s typeOf arc {type_of!r} doesn't include StatisticalVariable"
        )


class MemberRoleDisagreement(Exception):
    """Surviving members declare role sets the election cannot order, and materialisation needs them
    to agree.
    """

    def __init__(
        self, *, five_tuple: FiveTuple, roles_by_stat_var: Mapping[str, tuple[str, ...]]
    ) -> None:
        self.five_tuple = five_tuple
        self.roles_by_stat_var = dict(roles_by_stat_var)
        super().__init__(
            f"members of {five_tuple!r} disagree on declared_roles: "
            f"{dict(sorted(self.roles_by_stat_var.items()))!r}"
        )


def arcs_unproven(dcid: str) -> bool:
    return False


class Settlement(NamedTuple):
    multi_valued: tuple[str, ...] = ()
    unresolved: tuple[str, ...] = ()
    undismissed: tuple[str, ...] = ()


def value_bound_keys(slots: Mapping[str, SlotBinding]) -> frozenset[str]:
    return frozenset(name for name, binding in slots.items() if binding[0] == "value")


def may_confirm_root(
    undismissed: Sequence[str],
    *,
    arcs_by_dcid: Mapping[str, Mapping[str, tuple[str, ...]] | None],
    consistent: Sequence[Member],
    slots: Mapping[str, SlotBinding],
    readings: Mapping[str, AbsentReading],
    rereadable: Callable[[str], bool],
) -> bool:
    """Whether a walk with no root left a candidate a later read may confirm as one."""
    if not root_can_prove_complete(slots=slots, readings=readings):
        return False
    return any(
        map(
            rereadable,
            possible_root_twins(
                undismissed, arcs_by_dcid=arcs_by_dcid, consistent=consistent, slots=slots
            ),
        )
    )


@dataclass
class Window:
    """The reverse-arc window a walk is reading: its cap and subjects returned, for the
    refusal a deadline crossing raises, and the deadline its reads run under."""

    cap: int
    deadline: float | None
    considered: int = 0


def page_may_hold_root(
    page_arcs: Mapping[str, Mapping[str, tuple[str, ...]] | None],
    *,
    slots: Mapping[str, SlotBinding],
    readings: Mapping[str, AbsentReading],
) -> bool:
    if not root_can_prove_complete(slots=slots, readings=readings):
        return False
    bound_keys = frozenset(name for name, binding in slots.items() if binding[0] == "value")
    return any(
        arcs is None or frozenset(arcs.get("constraintProperties", ())) <= bound_keys
        for arcs in page_arcs.values()
    )


class DeadlineCrossed(Exception):
    """A read under `DeadlineReader` started or failed past its deadline."""


class DeadlineReader:
    """Reads through `graph` until the window's deadline, read at each call so the full read can
    move it.

    Raises `DeadlineCrossed`.
    """

    def __init__(self, graph: MemberArcReader, window: Window) -> None:
        self._graph = graph
        self._window = window

    def _crossed(self) -> bool:
        return self._window.deadline is not None and time.monotonic() >= self._window.deadline

    def _bound(self, deadline: float | None) -> float | None:
        if self._window.deadline is None:
            return deadline
        return self._window.deadline if deadline is None else min(deadline, self._window.deadline)

    def node_subjects(
        self,
        dcid: str,
        *,
        property: str,
        filters: Mapping[str, str] | None = None,
        max_results: int,
        deadline: float | None = None,
    ) -> SubjectPage:
        if self._crossed():
            raise DeadlineCrossed
        try:
            return node_subjects(
                self._graph,
                dcid,
                property=property,
                filters=filters,
                max_results=max_results,
                deadline=self._bound(deadline),
            )
        except Exception as exc:
            if self._crossed():
                raise DeadlineCrossed from exc
            raise

    def node_arcs_many(
        self,
        dcids: Sequence[str],
        *,
        properties: Sequence[str],
        individual_probe_budget: int | None = None,
        deadline: float | None = None,
    ) -> dict[str, dict[str, tuple[str, ...]] | None]:
        if self._crossed():
            raise DeadlineCrossed
        try:
            return self._graph.node_arcs_many(
                dcids,
                properties=properties,
                individual_probe_budget=individual_probe_budget,
                deadline=self._bound(deadline),
            )
        except Exception as exc:
            if self._crossed():
                raise DeadlineCrossed from exc
            raise


def node_subjects(
    graph: MemberArcReader,
    dcid: str,
    *,
    property: str,
    filters: Mapping[str, str] | None,
    max_results: int,
    deadline: float | None,
) -> SubjectPage:
    """Passes `deadline` only when set, since some wrapped readers take none."""
    if deadline is None:
        return graph.node_subjects(
            dcid, property=property, filters=filters, max_results=max_results
        )
    return graph.node_subjects(
        dcid, property=property, filters=filters, max_results=max_results, deadline=deadline
    )


class ProvisionalDenominatorReader:
    """Reads arcs, writing `UNRESOLVED_NODE` for a `measurementDenominator` target typed
    `ProvisionalNode`.

    Each target's `typeOf` is read once, so re-probes see the same state. Safe across threads.
    """

    def __init__(self, graph: MemberArcReader) -> None:
        self._graph = graph
        self._provisional: dict[str, bool] = {}
        self._named: dict[str, str] = {}
        self._lock = threading.Lock()

    def node_subjects(
        self,
        dcid: str,
        *,
        property: str,
        filters: Mapping[str, str] | None = None,
        max_results: int,
        deadline: float | None = None,
    ) -> SubjectPage:
        return node_subjects(
            self._graph,
            dcid,
            property=property,
            filters=filters,
            max_results=max_results,
            deadline=deadline,
        )

    def node_arcs_many(
        self,
        dcids: Sequence[str],
        *,
        properties: Sequence[str],
        individual_probe_budget: int | None = None,
        deadline: float | None = None,
    ) -> dict[str, dict[str, tuple[str, ...]] | None]:
        read = self._graph.node_arcs_many(
            dcids,
            properties=properties,
            individual_probe_budget=individual_probe_budget,
            deadline=deadline,
        )
        if _MEASUREMENT_DENOMINATOR not in properties:
            return read
        targets = {
            target
            for arcs in read.values()
            if arcs is not None
            for target in arcs[_MEASUREMENT_DENOMINATOR]
            if target != UNRESOLVED_NODE
        }
        with self._lock:
            self._read_types(sorted(targets - self._provisional.keys()))
            self._named.update(
                (dcid, arcs[_MEASUREMENT_DENOMINATOR][0])
                for dcid, arcs in read.items()
                if arcs is not None
                and len(arcs[_MEASUREMENT_DENOMINATOR]) == 1
                and self._provisional.get(arcs[_MEASUREMENT_DENOMINATOR][0])
            )
        # Copies, so a reader that caches its results keeps the originals.
        return {
            dcid: None
            if arcs is None
            else {
                **arcs,
                _MEASUREMENT_DENOMINATOR: tuple(
                    dict.fromkeys(
                        UNRESOLVED_NODE if self._provisional.get(target) else target
                        for target in arcs[_MEASUREMENT_DENOMINATOR]
                    )
                ),
            }
            for dcid, arcs in read.items()
        }

    def naming_denominators(self, members: Sequence[Member]) -> tuple[Member, ...]:
        return tuple(
            replace(member, unresolved_denominator=self._named.get(member.stat_var))
            for member in members
        )

    def _read_types(self, targets: Sequence[str]) -> None:
        """A target whose `typeOf` reads empty in a batch is read again alone."""
        if not targets:
            return
        read = self._graph.node_arcs_many(targets, properties=("typeOf",))
        for target in targets:
            type_of = (read.get(target) or {}).get("typeOf", ())
            if not type_of and len(targets) > 1:
                alone = self._graph.node_arcs_many([target], properties=("typeOf",))
                type_of = (alone.get(target) or {}).get("typeOf", ())
            self._provisional[target] = type_of == _PROVISIONAL_NODE_TYPES


def reverse_query(
    graph: MemberArcReader,
    five_tuple: FiveTuple,
    *,
    slots: Mapping[str, SlotBinding],
    max_results: int,
) -> SubjectPage:
    """Raises `MemberQueryUnanchored` without `measured_property`."""
    request = reverse_request(five_tuple, slots)
    return graph.node_subjects(
        request.dcid,
        property=request.property,
        filters=request.filters,
        max_results=max_results,
    )


def candidate_properties(slots: Mapping[str, SlotBinding]) -> tuple[str, ...]:
    return _FIVE_TUPLE_PROPERTIES + tuple(sorted(slots))


def root_elects_role_class(
    members: Sequence[Member], *, slots: Mapping[str, SlotBinding], role_keys: frozenset[str]
) -> bool:
    """Whether a root covers `role_keys` and declares only roles placing them, so no unseen member
    of its keys can be elected over it.
    """
    return any(
        declares_only_placing_roles(root.declared_roles, role_keys)
        for root in roots(members, slots=slots)
    )


def declares_only_placing_roles(
    declared_roles: tuple[str, ...], role_keys: Collection[str]
) -> bool:
    if not role_keys:
        return declared_roles == (OBSERVATION_ABOUT,)
    return {declared_role_for(key, declared_roles) for key in role_keys} == set(declared_roles)


def roots(members: Sequence[Member], *, slots: Mapping[str, SlotBinding]) -> list[Member]:
    bound_keys = frozenset(name for name, binding in slots.items() if binding[0] == "value")
    return [member for member in members if frozenset(member.constraints) == bound_keys]


def root_can_prove_complete(
    *, slots: Mapping[str, SlotBinding], readings: Mapping[str, AbsentReading]
) -> bool:
    """`False` for `set` slots, whose refs tie, and `not_declared` properties, which are distinct
    populations.
    """
    if any(binding[0] == "set" for binding in slots.values()):
        return False
    unbound_properties = (name for name, binding in slots.items() if binding[0] == "unbound")
    return all(readings.get(name, "aggregate") == "aggregate" for name in unbound_properties)


def possible_root_twins(
    unresolved: Sequence[str],
    *,
    arcs_by_dcid: Mapping[str, Mapping[str, tuple[str, ...]] | None],
    consistent: Sequence[Member],
    slots: Mapping[str, SlotBinding],
) -> tuple[str, ...]:
    """Unresolved candidates naming no constraint outside the `value`-bound keys, which may be twins
    of the root. Call only when `root_can_prove_complete`.
    """
    bound_keys = frozenset(name for name, binding in slots.items() if binding[0] == "value")
    confirmed_keys = {member.stat_var: frozenset(member.constraints) for member in consistent}
    return tuple(
        dcid
        for dcid in unresolved
        if confirmed_keys.get(dcid, frozenset())
        | frozenset((arcs_by_dcid.get(dcid) or {}).get("constraintProperties", ()))
        <= bound_keys
    )


def is_stub(arcs: Mapping[str, tuple[str, ...]] | None) -> bool:
    """No definition arc at all; an absent node's `None` read counts."""
    return not any((arcs or {}).get(name) for name in _FIVE_TUPLE_PROPERTIES)


def root_shaped_first(
    suspects: Sequence[str],
    *,
    arcs_by_dcid: Mapping[str, Mapping[str, tuple[str, ...]] | None],
    slots: Mapping[str, SlotBinding],
) -> list[str]:
    """Possible roots and twins first, so the reconciliation budgets reach them."""
    bound_keys = frozenset(name for name, binding in slots.items() if binding[0] == "value")
    return sorted(
        suspects,
        key=lambda dcid: (
            not (
                frozenset((arcs_by_dcid.get(dcid) or {}).get("constraintProperties", ()))
                <= bound_keys
            )
        ),
    )


def check_role_agreement(five_tuple: FiveTuple, members: Sequence[Member]) -> None:
    """Raises `MemberRoleDisagreement`. Call only when no unresolved candidate can remove a
    survivor.
    """
    role_sets = {frozenset(member.declared_roles) for member in members}
    if len(role_sets) > 1:
        raise MemberRoleDisagreement(
            five_tuple=five_tuple,
            roles_by_stat_var={member.stat_var: member.declared_roles for member in members},
        )


def filter_covered_expectations(
    five_tuple: FiveTuple, slots: Mapping[str, SlotBinding]
) -> tuple[Mapping[str, str], Mapping[str, str]]:
    """Scalars must match as single-value arcs; `value` slots need only be present, since a
    constraint arc may be multi-valued.
    """
    assert five_tuple.measured_property is not None, "_reverse_query already required this"
    scalar_expectations: dict[str, str] = {"measuredProperty": five_tuple.measured_property}
    if five_tuple.population_type:
        scalar_expectations["populationType"] = five_tuple.population_type
    if five_tuple.stat_type:
        scalar_expectations["statType"] = five_tuple.stat_type
    if five_tuple.measurement_qualifier:
        scalar_expectations["measurementQualifier"] = five_tuple.measurement_qualifier
    if five_tuple.measurement_denominator:
        scalar_expectations["measurementDenominator"] = five_tuple.measurement_denominator
    return scalar_expectations, _safe_slot_filters(slots)


def matches_filter_covered(
    arcs: Mapping[str, tuple[str, ...]],
    scalar_expected: Mapping[str, str],
    slot_expected: Mapping[str, str],
) -> bool:
    if any(arcs.get(property, ()) != (value,) for property, value in scalar_expected.items()):
        return False
    return all(value in arcs.get(property, ()) for property, value in slot_expected.items())


@dataclass(frozen=True)
class Confirmation:
    member: Member | None
    absence_rejected: bool
    """`member` is `None` because a required arc came back empty. A batch read can drop an arc but
    not invent one, so only such rejections need a re-probe.
    """
    conflict: MultiValuedConstraint | None = None
    """Set when only a multi-valued constraint arc keeps `member` `None`."""


class SingleReads:
    """Reads through `graph`, keeping what trusted reads settle, since a single-dcid read does not
    drop arcs. Safe across threads.
    """

    def __init__(self, graph: MemberArcReader, *, properties: Sequence[str]) -> None:
        self._graph = graph
        self._lock = threading.Lock()
        self.properties = tuple(properties)
        self.arcs: dict[str, dict[str, tuple[str, ...]] | None] = {}
        self.absent: set[str] = set()
        self.defined: set[str] = set()
        self.budget_left: set[str] = set()

    def note(
        self, read: Mapping[str, Mapping[str, tuple[str, ...]] | None], *, probed: bool
    ) -> None:
        """`probed` when the read had no probe budget."""
        with self._lock:
            for dcid, arcs in read.items():
                if arcs is None:
                    if probed:
                        self.absent.add(dcid)
                elif not is_stub(arcs):
                    self.defined.add(dcid)

    def node_subjects(
        self,
        dcid: str,
        *,
        property: str,
        filters: Mapping[str, str] | None = None,
        max_results: int,
        deadline: float | None = None,
    ) -> SubjectPage:
        return node_subjects(
            self._graph,
            dcid,
            property=property,
            filters=filters,
            max_results=max_results,
            deadline=deadline,
        )

    def node_arcs_many(
        self,
        dcids: Sequence[str],
        *,
        properties: Sequence[str],
        individual_probe_budget: int | None = None,
        deadline: float | None = None,
    ) -> dict[str, dict[str, tuple[str, ...]] | None]:
        read = self._graph.node_arcs_many(
            dcids,
            properties=properties,
            individual_probe_budget=individual_probe_budget,
            deadline=deadline,
        )
        if tuple(properties) == self.properties:
            self.note(read, probed=individual_probe_budget is None)
            if len(dcids) == 1:
                with self._lock:
                    self.arcs[dcids[0]] = read.get(dcids[0])
        return read
