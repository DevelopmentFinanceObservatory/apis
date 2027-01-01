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
    """Convert identity slots into `SlotBinding`s, widening hierarchical refs through
    the caller-supplied `widen` function. `value` and `set` refs are widened.
    Multiple descendants promote a `value` binding to `set`, which forfeits the server-side
    filter and the completeness proof. `exact` denotes its ref alone, so it maps to `value`
    without widening. Unknown states map to `unbound`. Set refs are
    widened and deduplicated in first-seen order, and a set that widens to one ref maps to
    `value`, the binding the `value` spelling of the same ref maps to: the spec kit hashes
    the two spellings to one `spec_id`. The caller supplies the code
    index operation, keeping this package independent of `dfo_data_tools.indexes.code_index`."""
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
    """Translate a described identity shape to `FiveTuple`. Absent members become `None`.

    An unresolved denominator sets `denominator_unresolved` without a ref.
    """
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
"""Raw reverse-arc candidate ceiling, checked before forward reads. `node_subjects`
pages beyond the graph's 500-row page cap. This bound caps the candidate population.
Dev measurements (14 September 2026, three repeats): crs-grant-equivalent-kenya
had 3,013 candidates, 2 members, and 10.5 to 11.8 s runtime.
The `oda-grants-to-kenya` sample had 3,812 candidates, 466 members, and
23.2 to 28.5 s runtime. Their rates were
0.0035 to 0.0039 and 0.0062 to 0.0075 s/candidate. The latter projects 25 to 30 s at
4,000 candidates, within Search's 45 s and datasets' 120 s budgets. Measure a
wider identity before raising the cap."""


DEFAULT_MEMBER_CAP = 700
"""Default cap on the antichain-reduced result. `MemberEnumerator.member_cap` defaults to it,
so the Datasets doors and Search's walk enumerate under one cap."""


DEFAULT_SUBJECT_CEILING = 20_000
"""Subjects a full read takes when the first page truncates without proof. It covers the
measured deep-root sets (13,820 and 13,566 for Person/count by gender) and every dfo
five-tuple but the nominal amounts of `FinancialFlow` (20,069 on dev), whose full read
stops at it. Search's resubmit and the Datasets mint both default to it.
`subject_ceiling` is part of the `MemberEnumerator` cache key, so one value lets them
share cached groups."""


SINGLE_READ_CONCURRENCY = 8
"""Reads of one dcid alone a pass of the walk sends at once (`_read_alone`). Each read holds
one of the graph client's `node_arc_many_total_concurrency` slots (32 per client, shared by
every walk and request on the process), so concurrent walks queue on that bound. The budgets
of the passes that read alone (`_REPROBE_BUDGET`, `_TWIN_PROBE_BUDGET`, `_ROLE_PROBE_BUDGET`)
are 8 times the reads one at a time would send in the same wall time."""


EXTRA_CANDIDATE_PROBE_BUDGET = 32
"""`_confirm_group` applies this 32-probe budget only to caller-supplied
`extra_candidates`, which may be nonexistent and cost one `/v2/node` POST each.
Unprobed extras map to `None` and fail ordinary membership checks. Graph-proven
walked candidates remain unbudgeted. Unresolved reads mark the group inconsistent
and suppress `proven_complete`."""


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
"""Properties read to confirm candidates and reverify antichain winners. `typeOf`
identifies non-StatVar candidates before reduction."""


EMPTY_ARCS: Mapping[str, dict[str, tuple[str, ...]] | None] = MappingProxyType({})


STATISTICAL_VARIABLE = "StatisticalVariable"


OBSERVATION_ABOUT = "observationAbout"


_MEASUREMENT_DENOMINATOR = "measurementDenominator"


_PROVISIONAL_NODE_TYPES = ("ProvisionalNode",)
"""The `typeOf` of a denominator target that Search reads as unresolved even though it
carries a dcid (`dfo_apis.search.families.series.facts._is_provisional_target`). `PerCapita` is one."""


@dataclass(frozen=True)
class Member:
    stat_var: str
    constraints: Mapping[str, str]
    declared_roles: tuple[str, ...]
    unresolved_denominator: str | None = None
    """The `measurementDenominator` the variable names, under an ask whose denominator is
    unresolved (`PerCapita`). `None` under any other ask, for several targets, or for one without a dcid."""


@dataclass(frozen=True)
class MemberGroup:
    five_tuple: FiveTuple
    members: tuple[Member, ...]
    family: tuple[str, ...]
    """Dcids of every confirmed candidate of the elected role class before antichain
    reduction, walked or caller-supplied, in confirmation order (`RoleClassElection.family`).
    `members` is its antichain-minimal subset, so a member a broader one dominates appears
    here alone. Dominated entries keep their batch-read confirmation; only `members` gets
    `_reverify_antichain`'s trusted re-read. A dominated member of the elected class whose
    `observationProperties` arc two batch reads dropped reads subject-only and is missing
    here, since `_settle_role_absence` reads alone only the members whose roles can change
    `members`."""
    candidates_considered: int
    candidate_cap: int
    """The `max_results` `_reverse_query` passed to `node_subjects` -- the
    window `candidates_considered` was read inside, and the bound a
    `truncated=True` group's own page crossed. A caller reporting the
    refusal a truncated page causes states this as the ceiling it crossed,
    alongside `candidates_considered` as the count: the candidate window is
    the bound this read measured, unlike the member count past it, which no
    bounded read settles. The walk's first-page cap (`CANDIDATE_CAP` unless the caller
    passes another) for the first page, and the caller's
    `subject_ceiling` for a group the full read built (`full_read`). Meaningful
    only when `truncated` is `True`: a page that read every candidate was still
    read inside this window, which no candidate ever reached."""
    truncated: bool
    """`True` when `_reverse_query`'s page hit `candidate_cap` before
    exhausting the candidate population. A full read past `subject_ceiling`
    confirms nothing, so its group holds no members. `members` is confirmed over
    whatever page was read: confirmation and antichain domination depend
    only on that page, so a non-empty `members` here is as confirmed as a
    complete page's. Truncation withholds completeness, since a member
    that would dominate everything found so far could sit past the window.
    An empty `members` alongside `truncated=True` means no candidate
    inside the window dominated the rest; an empty `members` alongside
    `truncated=False` means a complete read found nothing.

    `truncated` records that the read hit its window. `proven_complete`
    records the separate fact of whether `_antichain_proven_complete`'s
    domination argument establishes that no candidate past the window
    dominates away anything `members` already holds. That argument still
    leaves a same-keyset twin, a literal duplicate declaration, unreported
    past the window, so `proven_complete=True` does not prove `members` is
    the identity's entire population. Read `proven_complete`, not
    `truncated` alone, to know whether `members` is free of a missed
    dominated member."""
    proven_complete: bool
    """`True` when no candidate past the page window could dominate away a member already held.

    Always `True` when `truncated` is `False`. With `truncated` true, it is `True` only when
    `_antichain_proven_complete`'s domination argument fires and the root declares only the
    roles that place the role keys (`_root_elects_role_class`), so no member past the window
    can declare fewer roles and replace it, and every open role key is among the keys the
    election read (`elected_open_role_keys`), since a twin past the window that places
    an open key no member on the page places would be elected over the root. It never proves the full
    population: a literal duplicate declaration with the same constraint-key set can sit past
    the window unreported, and the graph does carry duplicate StatVar declarations. The result
    is then narrower, never wrong. `_minimal_antichain` and `_minimal_constraint_svs` share this
    limit because both compare constraint-key sets alone."""
    root_confirmed: bool
    """`True` when `_antichain_proven_complete`'s domination argument holds: `members`
    includes a confirmed member whose constraint keys are exactly the `value`-bound slot
    keys and whose roles cover the elected role keys, a confirmed member of those
    constraint keys covers the bound role keys (`_root_covers_bound_keys`), no slot is
    `set`-bound, and every unbound property reads `aggregate`. Any
    candidate this group did not read, past a truncated window or in
    `inconsistent_candidates`, is then a non-member, a member that root dominates, or a
    same-keyset duplicate of it, so none of them can change `members` beyond omitting
    that duplicate. A duplicate is a survivor with unverified roles, so domination
    settles membership but not role agreement: `_read_root_twins` reads the unresolved
    candidates that may be duplicates, and `undismissed_candidates` names those it could
    not settle. A truncated group's `proven_complete` also needs the root's roles to be
    the fewest that place the role keys."""
    inconsistent_candidates: tuple[str, ...] = ()
    """Dcids excluded from `members` because the graph's forward read could
    not be trusted, rather than because they fail to match `slots`. Four
    sources feed this: a candidate the reverse-arc query proved exists and
    carries a filter-covered arc (`measurementDenominator` included, for a
    concrete-dcid ask), whose forward read -- empty outright, or merely
    contradicting that arc -- still would not settle after
    `_reconcile_filter_covered`'s re-probe; a candidate `_confirm_member`
    rejected for an absence-caused reason (`measurementDenominator` for a
    `denominator_unresolved` ask, a bound constraint's own value arc, or a
    bound constraint's name missing from `constraintProperties`) that
    `_reconcile_absence_rejected` never got the budget to re-probe at all;
    and an antichain winner `_reverify_antichain` could not re-verify,
    either because its dcid vanished on re-read or because its suspicious
    batch re-read exhausted `_REPROBE_BUDGET`'s single-dcid fallbacks; and a
    member whose role class rests on an empty `observationProperties` arc that
    `_settle_role_absence` could not read alone within `_ROLE_PROBE_BUDGET`.
    Excluded rather than raising: all four are a genuine inconsistency in
    the graph's own read path, distinct from a candidate that simply does
    not match `slots`. Under `root_confirmed`, a possible root twin that
    `_read_root_twins` settles leaves this list, and a root-keyed conflicted candidate whose
    read alone finds no node joins it (`multi_valued_candidates`)."""
    stub_candidates: tuple[str, ...] = ()
    """The possible root twins `_read_root_twins` settled as non-members because a trusted
    read carries none of `_FIVE_TUPLE_PROPERTIES` or finds no node, and no read showed one of
    those arcs, though the reverse query named them under the five-tuple. A read is trusted
    when the reader holds the twin's arcs complete (`CompleteArcReads.arcs_complete`), reads
    the twin alone, or reads it in a batch with no probe budget, which reads each empty entry
    alone (`MemberArcReader.node_arcs_many`). No read of such a node confirms it, since every
    read answers the same body. The dev
    graph's `Count_Person` marital-status splits from `dc/base/Mongolia_Demographics` are
    such nodes: their forward body is a single `memberOf` arc while their reverse arcs place
    them under Person/count/measuredValue. Settled only under `root_confirmed`: such a twin is a
    non-member, a member the root dominates, or a same-keyset duplicate of the root, so
    leaving it out narrows `members` and keeps them correct, the limit `proven_complete`
    states for a duplicate past the window. Without a confirmed root a stub could stand for
    the root itself, so it stays in `undismissed_candidates`. The mint trace names these
    (`trace.stub_candidates`)."""
    multi_valued_candidates: tuple[str, ...] = ()
    """The candidates left out because a constraint arc of theirs carries two or more
    values, so no single identity can be confirmed for them (`MultiValuedConstraint`), in
    candidate order. They are in neither `members` nor `family`. The list is empty without
    `root_confirmed`. Under a confirmed root it holds each conflicted candidate whose read
    names a constraint outside the `value`-bound slot keys, since the root dominates it and
    leaving it out cannot change `members`, and whose declared roles the elected role class
    covers (`role_class_covers`). A conflicted candidate whose constraint keys all sit in the
    `value`-bound slot keys may be the root or a same-keyset twin of it, as may every
    conflicted candidate when no root is confirmed. Under a confirmed root such a candidate
    drops out, listed nowhere, when a trusted read showed its roles and the election reads
    the same with it as a member holding the bound values as without it, as an origin-only
    candidate beside a destination root does. A batch read that left its roles empty is
    followed by a read alone (`_ROLE_PROBE_BUDGET`), and one that read shows is no
    StatisticalVariable, or no member, drops out. A `proven_complete` group raises
    `MultiValuedConstraint` for the first of the others, a settled refusal. Without a confirmed
    root, a `proven_complete` group raises for the first conflicted candidate unless a later
    read may confirm a root (`_root_rereadable`), when the group returns with the possible
    roots in `undismissed_candidates`. A refusal rests on a trusted read: a conflict no such
    read has shown is read alone first (`_CONFLICT_PROBE_BUDGET`), and one that read shows is
    no StatisticalVariable, or no member, drops out. A conflict whose read alone finds no node
    or a member, or which a budget left unread, joins `undismissed_candidates` in place of the
    refusal. A truncated unproven group returns as it would without them. On
    a truncated group the list is the page's, a sample of unknown cover, and `stated_family`
    callers name none. Entries keep batch-read standing, like dominated `family` entries, so
    their `typeOf` is unchecked."""
    unresolved_multi_valued_candidates: tuple[str, ...] = ()
    """The conflicted candidates a confirmed root dominates whose conflict rests on a value
    the graph could not resolve (`MultiValuedConstraint.rests_on_unresolved_value`), such as
    a `race` arc holding `RaceA` and an unresolved target, and whose declared roles the
    elected role class covers or no read showed. Were the target `RaceA`, the candidate
    would hold one value and could join `family`, so the family is unknown while any is
    left: `stated_family` is `None`. The marker is graph content a read under the same
    generation returns again, so the shared cache stores the group and its page like any
    settled group. `members` stand, since the root dominates each."""
    undismissed_candidates: tuple[str, ...] = ()
    """The `inconsistent_candidates` that could change `members` or their role agreement.
    Without `root_confirmed`, that is all of them, and role agreement is checked only when
    there are none. With it, `_possible_root_twins` keeps those whose reads name no
    constraint outside the `value`-bound slot keys, since each may be a same-keyset
    duplicate of the root whose roles disagree, and `_read_root_twins` drops each one its
    single-dcid read settles and each one `stub_candidates` names. Under either, a conflicted
    candidate that would refuse the walk joins them when its read alone finds no node or a
    member, or a budget (`_ROLE_PROBE_BUDGET`, `_CONFLICT_PROBE_BUDGET`) left it unread
    (`multi_valued_candidates`). Role agreement among
    `members` is then checked regardless, so a disagreement among confirmed members raises
    before any caller reads this. Without a confirmed root, a group whose conflicted
    candidates a later read may set aside (`_root_rereadable`) returns here in place of a
    `MultiValuedConstraint`, past the member cap too, since that root would dominate the
    members."""
    undismissed_rereadable: bool = False
    """`True` when a later walk can dismiss one of `undismissed_candidates` (`_rereadable`):
    one that rests on a batch read because a probe budget left it unread alone, or one whose
    trusted read found no node or no definition arc while another read showed a definition
    arc. The shared cache leaves such a group out, and the doors refuse it as retryable.
    `False` when a trusted read settles every one of them: a read in full, a read alone that
    contradicts the reverse index, or a read that found no node or no definition arc where no
    read showed one. A later walk then leaves them undismissed again, so the shared cache
    stores the group, and the doors refuse it without marking it retryable."""
    full_read: bool = False
    """`True` when the walk read the whole filtered reverse set under a `subject_ceiling`,
    because the first page truncated without proof."""
    elected_open_role_keys: frozenset[str] = frozenset()
    """The open role keys the final election read beside the bound ones
    (`RoleClassElection.role_keys` over every confirmed member): the asked open keys the
    members serve. A walk of the same candidates that asks exactly these keys, open or
    bound, elects under the same keys, so it elects the same members."""
    conflict_role_reads: int = 0
    """How many root-keyed conflicted candidates needed a read alone to show their roles
    (`_read_conflict_roles`), whether or not `_ROLE_PROBE_BUDGET` reached them. The walk's
    log line states it."""

    @property
    def stated_family(self) -> frozenset[str] | None:
        """The family a caller states for this walk, by count and `member_digest`: `family`
        when the walk read every candidate, else `None`. A truncated page proven complete
        leaves candidates past its window unread, and a member that duplicates another's
        keys can sit among them. The Datasets mint (`trace.family_member_digest`) and
        Search (`resolved.shape.member_digest`) both state this set, so the two digests
        agree for one walk. A family that a resolved target could still grow
        (`unresolved_multi_valued_candidates`) is unknown too.

        A dominated confirmed member stands on its batch reads: the walk reads alone only the
        members whose roles can change `members` (`family`), so one whose
        `observationProperties` arc two batch reads dropped is missing from a stated family. A
        conflicted candidate whose roles no read showed counts as one the elected role class
        may cover."""
        if self.truncated or self.unresolved_multi_valued_candidates:
            return None
        return frozenset(self.family)


class MemberReadDeadline(TimeoutError):
    """A walk's graph read started, or failed, past the caller's `deadline`.

    `candidate_cap` is the window being read when time ran out, the first page's cap or the
    caller's `subject_ceiling`, and `candidates_considered` the subjects that window had
    returned, 0 before its page arrived. Running out of time says nothing about the set's
    size, so a caller treats it as a transient timeout. A retry walks again."""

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
    """A matching constraint property includes more than one value.

    The walk raises it only when no later read under the same generation can change the
    block (`MemberGroup.multi_valued_candidates`), so the refusal is settled: the shared
    member cache stores it and the doors answer it as final. `conflict_role_reads` counts the
    root-keyed conflicts the walk needed to read alone for their roles
    (`MemberGroup.conflict_role_reads`), for the walk's log line."""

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
        """Whether the conflict needs a value the graph could not resolve (`UNRESOLVED_NODE`):
        the arc has one other value, so the conflict turns on what the unresolved target
        is, which no read under the same generation tells."""
        return UNRESOLVED_NODE in self.values and len(set(self.values) - {UNRESOLVED_NODE}) < 2


class NotAStatisticalVariable(Exception):
    """A trusted antichain re-read identifies a non-`StatVar` candidate.

    This includes a dcid with no graph node, whose `typeOf` read back absent on the first read."""

    def __init__(self, *, stat_var: str, type_of: tuple[str, ...]) -> None:
        self.stat_var = stat_var
        self.type_of = type_of
        super().__init__(
            f"{stat_var!r}'s typeOf arc {type_of!r} doesn't include StatisticalVariable"
        )


class MemberRoleDisagreement(Exception):
    """Antichain members declare different role sets: a tie `elect_role_class` cannot
    break, between members no one of whose role sets sits inside all the others, or whose
    fewest-role members have constraint keys the others lack.
    Checked only on final survivors, whose roles must agree for materialisation."""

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
    """`arcs_complete` for a reader that is not `CompleteArcReads`: no read is known whole."""
    return False


class Settlement(NamedTuple):
    """What `_Confirmer.settle` returns: `MemberGroup.multi_valued_candidates`,
    `MemberGroup.unresolved_multi_valued_candidates`, and the conflicted candidates that
    join `MemberGroup.undismissed_candidates`."""

    multi_valued: tuple[str, ...] = ()
    unresolved: tuple[str, ...] = ()
    undismissed: tuple[str, ...] = ()


def value_bound_keys(slots: Mapping[str, SlotBinding]) -> frozenset[str]:
    """The constraint keys a `value` binding names."""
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
    """Whether a walk that confirmed no root left a candidate that a later read may confirm
    as one: the binding lets a root prove the family (`root_can_prove_complete`), and an
    undismissed candidate whose reads name no constraint outside the `value`-bound slot keys
    (`possible_root_twins`) is `rereadable`."""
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
    """Whether a confirmed root could sit among `page_arcs`: the binding lets a root prove
    the family complete, and some candidate's read, or missing read, names no constraint
    outside the `value`-bound slot keys."""
    if not root_can_prove_complete(slots=slots, readings=readings):
        return False
    bound_keys = frozenset(name for name, binding in slots.items() if binding[0] == "value")
    return any(
        arcs is None or frozenset(arcs.get("constraintProperties", ())) <= bound_keys
        for arcs in page_arcs.values()
    )


class DeadlineCrossed(Exception):
    """A read under `DeadlineReader` started or failed past its deadline. The walk turns it
    into `MemberReadDeadline` with the window it was reading."""


class DeadlineReader:
    """Read through `graph` until the deadline of `window`, a `time.monotonic()` instant
    or `None` for no bound, read at each call so a walk entering the full read moves it.
    A read started past it raises `DeadlineCrossed`, and so does any read failure once
    it has passed. The deadline rides on each read, so every page and request ends by it."""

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
    """Forward a reverse read, passing `deadline` only when one is set, since a reader
    the walk wraps without a deadline may take none."""
    if deadline is None:
        return graph.node_subjects(
            dcid, property=property, filters=filters, max_results=max_results
        )
    return graph.node_subjects(
        dcid, property=property, filters=filters, max_results=max_results, deadline=deadline
    )


class ProvisionalDenominatorReader:
    """Read arcs through `graph`, writing `UNRESOLVED_NODE` for a `measurementDenominator`
    target typed exactly `ProvisionalNode`.

    Search reads a denominator as unresolved when its target has no dcid or is a node
    typed exactly `ProvisionalNode`, and `node_arcs_many` keeps such a target's dcid
    (`PerCapita` reads as `("PerCapita",)`). This reader reads each new target's `typeOf`
    once and keeps the verdict for the enumeration, so every read path, re-probes
    included, sees one denominator state. `_enumerate_resolved` uses it only for an
    unresolved-denominator ask, so concrete and absent denominators read unchanged. Reads
    alone run on several threads at once (`_read_alone`), so the `typeOf` reads take a lock,
    and a target two of them name is read once."""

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
        """`members`, each with the unresolved denominator its arcs name."""
        return tuple(
            replace(member, unresolved_denominator=self._named.get(member.stat_var))
            for member in members
        )

    def _read_types(self, targets: Sequence[str]) -> None:
        """Record whether each target is typed exactly `ProvisionalNode`. A target whose
        `typeOf` reads empty in a batch is re-read alone, since a batch read can drop it."""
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
    """Query up to `max_results` subjects by `reverse_request`. Raises
    `MemberQueryUnanchored` when `measured_property` is absent."""
    request = reverse_request(five_tuple, slots)
    return graph.node_subjects(
        request.dcid,
        property=request.property,
        filters=request.filters,
        max_results=max_results,
    )


def candidate_properties(slots: Mapping[str, SlotBinding]) -> tuple[str, ...]:
    """The out-arcs `_confirm_group` reads for each candidate."""
    return _FIVE_TUPLE_PROPERTIES + tuple(sorted(slots))


def root_elects_role_class(
    members: Sequence[Member], *, slots: Mapping[str, SlotBinding], role_keys: frozenset[str]
) -> bool:
    """Whether a root among `members` covers `role_keys` and declares only roles that place
    one of them.

    A member that covers `role_keys` places each key with one declared role, since an alias
    two of its roles share places neither (`declared_role_for`). A member whose roles are a
    proper subset of such a root's lacks the role that places some key, so it does not cover
    the keys, and no unseen member of the root's constraint keys can be elected over the
    root. With no role key, only a subject-only member covers, and a subject-only root has
    the fewest roles. An unseen member of equal keys whose roles neither contain nor fall
    inside the root's ties with it, the limit `MemberGroup.proven_complete` states for a
    same-keyset member."""
    return any(
        declares_only_placing_roles(root.declared_roles, role_keys)
        for root in roots(members, slots=slots)
    )


def declares_only_placing_roles(
    declared_roles: tuple[str, ...], role_keys: Collection[str]
) -> bool:
    """Whether a member declaring `declared_roles` covers `role_keys` and declares no role
    beyond the ones that place them, so a root declaring them elects the role class
    (`root_elects_role_class`). With no role key, only a subject-only member does."""
    if not role_keys:
        return declared_roles == (OBSERVATION_ABOUT,)
    return {declared_role_for(key, declared_roles) for key in role_keys} == set(declared_roles)


def roots(members: Sequence[Member], *, slots: Mapping[str, SlotBinding]) -> list[Member]:
    """Return the members constrained by exactly the `value`-bound slot keys."""
    bound_keys = frozenset(name for name, binding in slots.items() if binding[0] == "value")
    return [member for member in members if frozenset(member.constraints) == bound_keys]


def root_can_prove_complete(
    *, slots: Mapping[str, SlotBinding], readings: Mapping[str, AbsentReading]
) -> bool:
    """Whether a confirmed root, a member constrained by exactly the `value`-bound slot
    keys, would prove a family under `slots` complete.

    `not_declared` properties preserve distinct populations. `set` slots can yield
    several refs with identical keys, which subset domination treats as ties. Returns `False`
    when any slot is `set`-bound or an unbound property reads `not_declared`."""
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
    """Return the unresolved candidates that may share a confirmed root's constraint keys.

    A read can drop an arc but never add one, so a constraint name any read showed
    outside the `value`-bound slot keys makes the candidate a non-member or a member the
    root dominates. Any other candidate may be a same-keyset twin of the root: a survivor
    whose roles no trusted read has checked. Call only when `root_can_prove_complete` is true,
    as it does under `_antichain_proven_complete`, so every unbound property reads
    `aggregate` and no slot is `set`-bound."""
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
    """Whether a read includes none of `_FIVE_TUPLE_PROPERTIES`: no `typeOf`, no
    `populationType`, `measuredProperty` or `statType`, and no other definition arc. An
    absent node's `None` read includes none either."""
    return not any((arcs or {}).get(name) for name in _FIVE_TUPLE_PROPERTIES)


def root_shaped_first(
    suspects: Sequence[str],
    *,
    arcs_by_dcid: Mapping[str, Mapping[str, tuple[str, ...]] | None],
    slots: Mapping[str, SlotBinding],
) -> list[str]:
    """Order `suspects` so those whose read names no constraint outside the `value`-bound
    slot keys come first, keeping each part's order. Such a suspect may be a root or a
    root's twin, so a reconciliation budget that reaches it first settles it before
    `_read_root_twins` has to."""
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
    """Raise `MemberRoleDisagreement` if survivors declare different role sets, which is
    a tie `elect_role_class` left standing.

    Call when no unresolved candidate can remove a survivor: after every candidate is
    verified, or under a confirmed root, whose members have exactly the `value`-bound
    keys that no unresolved candidate can dominate. An unresolved candidate can still
    add a role set, so a disagreement among the survivors is certain either way, and
    `undismissed_candidates` includes the candidates whose roles stay unread."""
    role_sets = {frozenset(member.declared_roles) for member in members}
    if len(role_sets) > 1:
        raise MemberRoleDisagreement(
            five_tuple=five_tuple,
            roles_by_stat_var={member.stat_var: member.declared_roles for member in members},
        )


def filter_covered_expectations(
    five_tuple: FiveTuple, slots: Mapping[str, SlotBinding]
) -> tuple[Mapping[str, str], Mapping[str, str]]:
    """Return the values established by reverse-query filters, split by check type.
    Scalars must match as single-value arcs. `value` slot filters need only remain
    present because a constraint arc may be multi-valued. Absent fields,
    unresolved denominators, and `set` or `unbound` slots stay client-side."""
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
    """`True` when `member` is `None` because a required arc came back `()`
    rather than because a present value failed to match, an unnameable
    marker was read, or the candidate asserted something outside `slots`'s
    vocabulary. Covers `measurementDenominator` for a `denominator_unresolved`
    ask (a concrete-dcid ask's own denominator absence is filter-covered, so
    `_matches_five_tuple` never sets this flag for it), a bound constraint's
    own value arc, and a constraint's name missing from
    `constraintProperties` where the slot is bound or its value came back. Never `typeOf` missing `StatisticalVariable`:
    `_confirm_member` only enforces that with `trust_type_of=True`, which
    would raise rather than set this flag, and a `typeOf` arc absent from
    the read is not a verdict at all. This is exactly the distinction
    `_reconcile_absence_rejected` needs: a `node_arcs_many` batch can
    silently drop an arc, so a rejection resting on one being absent is
    untrusted until re-probed, while a rejection resting on a present value
    is not -- a drop can remove an arc, never fabricate one."""
    conflict: MultiValuedConstraint | None = None
    """Set when `member` is `None` only because a constraint arc carries two or more values,
    at least one of which the binding allows (`_confirm_member`)."""


class SingleReads:
    """Read arcs through `graph`, keeping what its reads of `properties` settle: each dcid's
    latest single-dcid read (`arcs`), the dcids a read with no probe budget did not find any node for
    (`absent`), and the dcids any read showed a definition arc (`defined`). `budget_left`
    contains the dcids a pass needed to read alone again and left past its budget
    (`_reverify_antichain`), which `_rereadable` reads.

    A batch read can drop an arc and a single-dcid read does not, so a kept read settles a
    decision that rests on an arc reading empty without another request. A batch read with no
    `individual_probe_budget` reads each entry it leaves empty alone (`MemberArcReader`), so
    its `None` is as trusted as a single-dcid read's. Reads alone run on several threads at
    once (`_read_alone`), so recording a read takes a lock."""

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
        """Record a read of `properties` made elsewhere. `probed` when it had no probe budget."""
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
