"""Enumerate StatVar members, confirm graph reads, and reduce to the minimal antichain.

Server-side filters cover concrete five-tuple values and `value` slots. Other
bindings need client checks. Re-probes reconcile dropped batch arcs before a
rejection or antichain winner is trusted. `typeOf` is checked on trusted winners.

`elect_role_class` is the reduction every member resolver shares: role coverage against
the bound role keys, then the antichain over constraint properties and over declared roles.
The graph walk here and `code_index.members` both call it.
"""

from __future__ import annotations

import threading
import time
import unicodedata
from collections.abc import Callable, Collection, Mapping, Sequence
from concurrent.futures import Future
from contextlib import suppress
from dataclasses import dataclass, field, replace
from itertools import combinations
from types import MappingProxyType
from typing import NamedTuple, cast

from dfo_platform.executor import map_in_threads
from dfo_platform.roles import declared_role_for

# Callers import `MemberQueryUnanchored` and `_safe_slot_filters` from this module.
from statvar_members.reverse import MemberQueryUnanchored as MemberQueryUnanchored
from statvar_members.reverse import SlotBinding, reverse_request
from statvar_members.reverse import safe_slot_filters as _safe_slot_filters
from statvar_members.types import (
    EMPTY_READINGS,
    UNRESOLVED_NODE,
    AbsentReading,
    CompleteArcReads,
    FiveTuple,
    MemberArcReader,
    SubjectPage,
)


def slot_bindings_from_identity(
    slots: Sequence[Mapping[str, object]],
    *,
    widen: Callable[[str], Sequence[str]],
) -> dict[str, SlotBinding]:
    """Convert identity slots into `SlotBinding`s, widening hierarchical refs through
    the caller-supplied `widen` function. `value` and `set` refs are widened.
    Multiple descendants promote a `value` binding to `set`, which forfeits the server-side
    filter and the completeness proof. `exact` denotes its ref alone, so it maps to `value`
    without widening; unknown states map to `unbound`. Set refs are
    widened and deduplicated in first-seen order, and a set that widens to one ref maps to
    `value`, the binding the `value` spelling of the same ref maps to: the spec kit hashes
    the two spellings to one `spec_id`. The caller supplies the code
    index operation, keeping this package independent of `code_index`."""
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
five-tuple (largest 13,614). Search's resubmit and the Datasets mint both default to it.
`subject_ceiling` is part of the `MemberEnumerator` cache key, so one value lets them
share cached groups."""

_SINGLE_READ_CONCURRENCY = 8
"""Reads of one dcid alone a pass of the walk sends at once (`_read_alone`). Each read holds
one of the graph client's `node_arc_many_total_concurrency` slots (32 per client, shared by
every walk and request on the process), so concurrent walks queue on that bound. The budgets
of the passes that read alone (`_REPROBE_BUDGET`, `_TWIN_PROBE_BUDGET`, `_ROLE_PROBE_BUDGET`)
are 8 times the reads one at a time would send in the same wall time."""

_REPROBE_BUDGET = 256
"""Each reconciliation pass probes at most 256 suspects in one batch, then reads alone, 8 at a
time (`_SINGLE_READ_CONCURRENCY`), each the batch left uncertain. Unprobed excess is reported
as inconsistent and rests on a batch read, so a walk that leaves it undismissed leaves it to a
later walk (`_rereadable`)."""

_EXTRA_CANDIDATE_PROBE_BUDGET = 32
"""`_confirm_group` applies this 32-probe budget only to caller-supplied
`extra_candidates`, which may be nonexistent and cost one `/v2/node` POST each.
Graph-proven walked candidates remain unbudgeted. With 32 extras or fewer every empty read
is probed, so each `None` is a trusted absence. Past 32 the read does not say which empty
reads went unprobed, so every extra that reads `None` joins `undismissed_candidates` and
`_SingleReads.budget_left`, for a later walk to read (`_rereadable`)."""

_TWIN_PROBE_BUDGET = 64
"""Under a confirmed root, `_read_root_twins` reads alone at most 64 possible root twins that
no trusted read has settled: 64 arc reads beyond the reconciliation passes. A twin that a
single-dcid read, a complete read, or a batch read with no probe budget already settled costs
none, so a family of stubs the graph never defined, which every such batch reads as no node,
settles with no read here. Under an unresolved-denominator ask, a twin naming a denominator
target `_ProvisionalDenominatorReader` has not seen adds one batched `typeOf` read, and each
target that reads empty in a batch of several adds one single-target re-read. The pass
therefore costs at most 64 arc reads, 64 `typeOf` reads, and one re-read per target that
reads empty in a batch: the arc reads run 8 at a time (`_SINGLE_READ_CONCURRENCY`), about
1.5 s at the dev graph's 0.19 s median single-dcid read (`_ROLE_PROBE_BUDGET`).
Live families share one target (`PerCapita`), which the root's read has seen, so they add
none. Twins past the budget stay in `undismissed_candidates` on their batch reads, for a
later walk to read (`_rereadable`).
Root-shaped suspects take the
reconciliation budgets first, so few reach this pass: dev walks of GDP per capita in Guatemala,
internet users in India, CO2 emissions in China, households in Kenya, and the
4,000-candidate `Count_Person` family left none beyond the stubs
`MemberGroup.stub_candidates` describes."""

_ROLE_PROBE_BUDGET = 128
"""`_settle_role_absence` charges this budget for each member it reads alone, 8 at a time
(`_SINGLE_READ_CONCURRENCY`): those whose place in the role-class election rests on an
`observationProperties` arc that two batch reads left empty. A read a re-election clears
before any suspect uses it goes uncharged, so the pass sends at most 136 reads, 8 past the
budget. A single-dcid read of the dev graph takes a median 0.19 s and a p90 0.22 s, so a
spent budget adds about 3 s. A member that read alone earlier in the walk costs nothing.
Members past the budget stay in `undismissed_candidates` on their batch reads, for a later
walk to read (`_rereadable`).
`_read_conflict_roles` reads alone, under a budget of its own of the same size, each
root-keyed conflicted candidate whose roles a batch read left empty, and a conflict past it
joins `undismissed_candidates` the same way. The two role passes together send at most 264
reads alone, about 6 s, beside the 25 to 30 s a 4,000-candidate walk takes
(`CANDIDATE_CAP`), inside Search's 45 s. The walk's log line counts the conflicts that
needed such a read (`MemberGroup.conflict_role_reads`)."""

_CONFLICT_PROBE_BUDGET = 128
"""Before a walk refuses on a conflicted candidate (`MultiValuedConstraint`),
`_Confirmer.settle` reads alone at most 128 blocking conflicts no trusted read has shown, 8
at a time (`_SINGLE_READ_CONCURRENCY`), about 3 s when spent. A conflict read alone earlier
in the walk, or one the reader holds complete, costs nothing. One past the budget stays in
`undismissed_candidates` on its batch reads, for a later walk to read (`_rereadable`), so a
refusal rests on a trusted read. With the two role budgets (`_ROLE_PROBE_BUDGET`), a walk's
passes over roles and conflicts send at most 392 reads alone, about 9 s."""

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

_EMPTY_ARCS: Mapping[str, dict[str, tuple[str, ...]] | None] = MappingProxyType({})

_STATISTICAL_VARIABLE = "StatisticalVariable"
_OBSERVATION_ABOUT = "observationAbout"
_MEASUREMENT_DENOMINATOR = "measurementDenominator"
_PROVISIONAL_NODE_TYPES = ("ProvisionalNode",)
"""The `typeOf` of a denominator target that Search reads as unresolved even though it
carries a dcid (`search.engine.retrieval.facts._is_provisional_target`). `PerCapita` is one."""


@dataclass(frozen=True)
class Member:
    stat_var: str
    constraints: Mapping[str, str]
    declared_roles: tuple[str, ...]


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
    """A matching constraint property carries more than one value.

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
        the arc holds one other value, so the conflict turns on what the unresolved target
        is, which no read under the same generation tells."""
        return UNRESOLVED_NODE in self.values and len(set(self.values) - {UNRESOLVED_NODE}) < 2


class NotAStatisticalVariable(Exception):
    """A trusted antichain re-read identifies a non-StatVar candidate.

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
    fewest-role members hold constraint keys the others lack.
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


def enumerate_members(
    *,
    five_tuple: FiveTuple,
    slots: Mapping[str, SlotBinding],
    graph: MemberArcReader,
    readings: Mapping[str, AbsentReading] = EMPTY_READINGS,
    member_cap: int = DEFAULT_MEMBER_CAP,
    extra_candidates: Sequence[str] = (),
    role_keys: Collection[str] = (),
    subject_ceiling: int | None = None,
    deadline: float | None = None,
    full_read_deadline: float | None = None,
    open_role_keys: Collection[str] = (),
    candidate_cap: int = CANDIDATE_CAP,
) -> MemberGroup:
    """Enumerate matching StatVars and reduce them to the minimal-constraint antichain.

    `role_keys` holds the role keys the ask binds entities under (`observationAbout`,
    `origin`, `destination`, or a declared role name), and `open_role_keys` the flow axes
    it asks every member of. `elect_role_class` keeps the members whose declared roles
    cover the bound keys and the open ones that join them (`electing_role_keys`) and
    reduces over constraint properties, then over declared roles, so a member lacking a
    role its sibling carries is the aggregate over that role.

    `extra_candidates` joins the reverse-query results before confirmation and
    follows the same membership, reduction, and trusted re-read checks. It skips
    filter reconciliation, which applies only to arcs established by the reverse query.
    A confirmed root extra can establish completeness on a truncated page.

    `readings` defines how absent constraints affect domination. Unspecified
    properties default to `aggregate`. Callers with `not_declared` properties
    must supply their registry-backed mapping. `member_cap` limits the reduced
    result and defaults to 700. `MemberEnumerator` passes its own `member_cap`.

    `candidate_cap` bounds the first page, `CANDIDATE_CAP` by default. `subject_ceiling`,
    when set, settles a first page that truncates without proof by
    reading the whole filtered reverse set, up to that many subjects, and confirming
    it (`MemberGroup.full_read`). A complete read settles by construction. A set past
    the ceiling returns a truncated, unproven group with `candidate_cap` the ceiling.

    `deadline`, an absolute `time.monotonic()` instant, bounds every graph read: a read
    started past it, or failing once it has passed, raises `MemberReadDeadline`.
    `full_read_deadline` replaces it once the walk enters the full read, and defaults
    to `deadline`.

    Raises `MemberQueryUnanchored` when `measured_property` is absent,
    `MemberEnumerationTooLarge` above the reduced member cap, unless no root is confirmed and
    a later read may confirm one (`MemberGroup.undismissed_candidates`),
    `MemberRoleDisagreement` for survivor roles the election cannot order,
    `MultiValuedConstraint` for a matching slot with multiple values on a candidate that may
    change `members`, once the group is proven complete and no later read can change the
    block (`MemberGroup.multi_valued_candidates`), or
    `NotAStatisticalVariable` when a trusted re-read rejects a winner's type.
    Returns an empty group when all candidates fail the bindings.
    """
    return _enumerate_resolved(
        five_tuple,
        slots=slots,
        graph=graph,
        readings=readings,
        member_cap=member_cap,
        extra_candidates=extra_candidates,
        role_keys=role_keys,
        subject_ceiling=subject_ceiling,
        deadline=deadline,
        full_read_deadline=full_read_deadline,
        open_role_keys=open_role_keys,
        candidate_cap=candidate_cap,
    )


def group_of_arcs(
    five_tuple: FiveTuple,
    arcs_by_dcid: Mapping[str, Mapping[str, tuple[str, ...]]],
    *,
    slots: Mapping[str, SlotBinding],
    readings: Mapping[str, AbsentReading] = EMPTY_READINGS,
    member_cap: int = DEFAULT_MEMBER_CAP,
    role_keys: Collection[str] = (),
    open_role_keys: Collection[str] = (),
) -> MemberGroup:
    """Return the group `enumerate_members` resolves when the graph holds exactly
    `arcs_by_dcid`, each StatVar's out-arcs as a forward read returns them, with no graph
    read.

    Each StatVar passes the walk's admission (`_confirm_member`), and the admitted ones go
    through the walk's election, member cap and role-agreement check, raising what the walk
    raises. The arcs are trusted as read, so the group is complete and untruncated. The
    caller vouches that `arcs_by_dcid` holds every StatVar of `five_tuple` the walk could
    admit, as the code index export proves for the five-tuples of its listed rows
    (`code_index.members.listed_group`)."""
    role_keys = frozenset(role_keys)
    open_role_keys = frozenset(open_role_keys)
    confirmer = _Confirmer(five_tuple=five_tuple, slots=slots, complete_reads=True)
    confirmed = [
        member
        for dcid, arcs in arcs_by_dcid.items()
        if (member := confirmer.confirm(dcid, arcs).member) is not None
    ]
    election = _elect(
        confirmed, readings=readings, role_keys=role_keys, open_role_keys=open_role_keys
    )
    members = _sorted_members(confirmed, election.members)
    root_confirmed = _antichain_proven_complete(
        members, slots=slots, readings=readings, role_keys=election.role_keys
    ) and _root_covers_bound_keys(confirmed, slots=slots, role_keys=role_keys)
    settlement = confirmer.settle(
        tuple(arcs_by_dcid),
        root_confirmed=root_confirmed,
        proven_complete=True,
        role_keys=election.role_keys,
        confirmed=confirmed,
        readings=readings,
        bound_role_keys=role_keys,
        open_role_keys=open_role_keys,
    )
    if len(members) > member_cap:
        raise MemberEnumerationTooLarge(
            five_tuple=five_tuple, count=len(members), member_cap=member_cap
        )
    _check_role_agreement(five_tuple, members)
    return MemberGroup(
        five_tuple=five_tuple,
        members=members,
        family=election.family,
        candidates_considered=len(arcs_by_dcid),
        candidate_cap=CANDIDATE_CAP,
        truncated=False,
        proven_complete=True,
        root_confirmed=root_confirmed,
        multi_valued_candidates=settlement.multi_valued,
        unresolved_multi_valued_candidates=settlement.unresolved,
        elected_open_role_keys=election.role_keys - role_keys,
    )


def _arcs_unproven(dcid: str) -> bool:
    """`arcs_complete` for a reader that is not `CompleteArcReads`: no read is known whole."""
    return False


@dataclass
class _Confirmer:
    """Confirm the candidates of one walk (`_confirm_member`), recording each candidate a
    read finds conflicted (`_Confirmation.conflict`) with the union, over its conflicted
    reads, of the constraint keys and observation properties they name. A batch read drops
    an arc whole and never adds a value, so the union holds what the fullest read names, and
    a read that dropped some keys cannot make a candidate look root-keyed. `complete_reads`
    says every read holds each candidate's arcs whole (`group_of_arcs`), so an empty
    `observationProperties` arc shows the candidate declares the subject alone.

    A conflict a batch read alone showed rests on arcs that read may have dropped, so before
    a conflict refuses the walk, `read_alone` settles it from a trusted read: the reader's
    complete read (`arcs_complete`), or a read of it alone through `reads`."""

    five_tuple: FiveTuple
    slots: Mapping[str, SlotBinding]
    complete_reads: bool = False
    reads: _SingleReads | None = None
    """The walk's reads alone. Without it the confirmer sends none, and a conflict no
    trusted read showed is left past the budget."""
    arcs_complete: Callable[[str], bool] = _arcs_unproven
    conflicts: dict[str, _Conflict] = field(default_factory=dict)
    role_reads: int = 0
    """The root-keyed conflicts `_read_conflict_roles` needed to read alone
    (`MemberGroup.conflict_role_reads`)."""
    refusal_budget: int = field(default_factory=lambda: _CONFLICT_PROBE_BUDGET)
    """The reads alone `settle` may still send to settle a conflict that would refuse the
    walk (`_CONFLICT_PROBE_BUDGET`)."""

    def confirm(
        self, dcid: str, arcs: Mapping[str, tuple[str, ...]], *, trust_type_of: bool = False
    ) -> _Confirmation:
        confirmation = _confirm_member(
            dcid, arcs, five_tuple=self.five_tuple, slots=self.slots, trust_type_of=trust_type_of
        )
        if confirmation.conflict is not None:
            keys = frozenset(arcs.get("constraintProperties", ()))
            recorded = self.conflicts.get(dcid)
            if recorded is None:
                recorded = self.conflicts[dcid] = _Conflict(confirmation.conflict, keys)
            else:
                recorded.keys |= keys
                # A read that shows a firm conflict settles one that rested on a value the
                # graph could not resolve.
                if (
                    recorded.error.rests_on_unresolved_value
                    and not confirmation.conflict.rests_on_unresolved_value
                ):
                    recorded.error = confirmation.conflict
            recorded.note_roles(arcs, trusted=self.complete_reads or self.arcs_complete(dcid))
        return confirmation

    def root_keyed(self) -> list[str]:
        """The recorded conflicts whose constraint keys all sit in the `value`-bound slot
        keys, so each may be the root or a same-keyset twin of it (`_possible_root_twins`)."""
        bound_keys = _value_bound_keys(self.slots)
        return [dcid for dcid, conflict in self.conflicts.items() if conflict.keys <= bound_keys]

    def trusted(self, dcid: str) -> bool:
        """Whether a trusted read showed the conflict of `dcid` (`_Conflict.trusted`)."""
        return self.complete_reads or self.conflicts[dcid].trusted or self.arcs_complete(dcid)

    def read_alone(self, dcids: Sequence[str], *, budget: int) -> int:
        """Settle each conflict of `dcids` from a trusted read, and return how many needed a
        read alone, those past `budget` included.

        A conflict the reader holds complete is settled from that read. One read alone
        earlier in the walk is settled from that read, and up to `budget` others are read
        alone now, 8 at a time (`_read_alone`). The read confirms the candidate again with
        its `typeOf` trusted, as `_read_root_twins` does: one whose read shows a `typeOf`
        without `StatisticalVariable`, an empty one included, is no StatVar, and one that
        shows no conflict and no member is none either, so each drops out. One whose read
        finds no node, or a member, contradicts the read that showed the conflict and is
        marked `contradicted`. One past the budget rests on its batch reads:
        it is marked `unread` and noted in `_SingleReads.budget_left`."""
        reads = self.reads
        pending: list[str] = []
        for dcid in dcids:
            if self.trusted(dcid):
                self.conflicts[dcid].trusted = True
            else:
                pending.append(dcid)
        unread = [dcid for dcid in pending if reads is None or dcid not in reads.arcs]
        if reads is not None:
            _read_alone(reads, unread[:budget], properties=reads.properties)
        for dcid in pending:
            conflict = self.conflicts[dcid]
            if reads is None or dcid not in reads.arcs:
                conflict.unread = True
                if reads is not None:
                    reads.budget_left.add(dcid)
                continue
            arcs = reads.arcs[dcid]
            if arcs is None:
                conflict.contradicted = True
                continue
            confirmation = (
                None
                if _STATISTICAL_VARIABLE not in arcs.get("typeOf", ())
                else self.confirm(dcid, arcs, trust_type_of=True)
            )
            if confirmation is None or (
                confirmation.conflict is None and confirmation.member is None
            ):
                del self.conflicts[dcid]
                continue
            if confirmation.conflict is None:
                conflict.contradicted = True
                continue
            conflict.note_roles(arcs, trusted=True)
        return len(unread)

    def settle(
        self,
        order: Sequence[str],
        *,
        root_confirmed: bool,
        proven_complete: bool,
        role_keys: Collection[str],
        confirmed: Sequence[Member] = (),
        readings: Mapping[str, AbsentReading] = EMPTY_READINGS,
        bound_role_keys: frozenset[str] = frozenset(),
        open_role_keys: frozenset[str] = frozenset(),
        root_rereadable: bool = False,
    ) -> _Settlement:
        """Classify the recorded conflicts once, after the final election, in `order` (the
        walk's candidate order).

        Every conflict blocks when no root is confirmed. Under a confirmed root, a root-keyed
        conflict (`root_keyed`) blocks unless a trusted read showed its roles and the
        election over `confirmed` under `bound_role_keys` and `open_role_keys` is the same
        with it as without it, read as a member holding the bound values
        (`_Conflict.moves_election`). One whose roles place no key the election reads so
        drops out.

        When the group is `proven_complete`, raise `MultiValuedConstraint` for the first
        blocking conflict, in `order`, that a trusted read showed and a later read cannot
        change, a settled refusal. A refusal rests on a trusted read, so while no such
        conflict stands, the next 8 blocking conflicts no trusted read showed are settled by
        one (`read_alone`, under `refusal_budget`), and the conflicts are classified again.
        The walk sends no read past the first settled refusal.
        Some cases leave a later read room, and none of them raises: without a confirmed
        root, `root_rereadable` says a later read may confirm one, and the group's
        undismissed candidates already hold it; and a blocking conflict whose read alone
        contradicted the read that showed it, or that a budget left unread
        (`_Conflict.left_undismissed`), joins the undismissed candidates. A truncated
        unproven group stands as it is, and the full read meets the conflict again.

        Under a confirmed root, return the other conflicts, which the root dominates: those
        whose declared roles the elected role class covers (`role_class_covers` against the
        final election's `role_keys`) as `multi_valued`, and those resting on an unresolved
        value whose roles the class covers or no read showed as `unresolved`. Under either,
        return the blocking conflicts `_Conflict.left_undismissed` names as `undismissed`."""
        position = {dcid: index for index, dcid in enumerate(order)}
        election = _Election(
            confirmed=confirmed,
            readings=readings,
            role_keys=bound_role_keys,
            open_role_keys=open_role_keys,
        )

        def recorded() -> list[str]:
            return sorted(self.conflicts, key=lambda dcid: position.get(dcid, len(position)))

        def blocking() -> list[str]:
            root_keyed = frozenset(self.root_keyed())
            return [
                dcid
                for dcid in recorded()
                if not root_confirmed
                or (
                    dcid in root_keyed
                    and self.conflicts[dcid].moves_election(dcid, election, self.slots)
                )
            ]

        def firm() -> list[str]:
            return [dcid for dcid in blocking() if not self.conflicts[dcid].left_undismissed]

        if proven_complete and (root_confirmed or not root_rereadable):
            # Each pass settles every conflict it reads or leaves it past the budget, so
            # the loop ends.
            while firm_now := firm():
                if refusing := [dcid for dcid in firm_now if self.trusted(dcid)]:
                    error = self.conflicts[refusing[0]].error
                    error.conflict_role_reads = self.role_reads
                    raise error
                untrusted = firm_now[:_SINGLE_READ_CONCURRENCY]
                needed = self.read_alone(untrusted, budget=self.refusal_budget)
                self.refusal_budget = max(0, self.refusal_budget - needed)
        undismissed = tuple(
            dcid for dcid in blocking() if proven_complete and self.conflicts[dcid].left_undismissed
        )
        if not root_confirmed:
            return _Settlement(undismissed=undismissed)
        root_keyed = frozenset(self.root_keyed())
        dominated = {dcid: self.conflicts[dcid] for dcid in recorded() if dcid not in root_keyed}
        return _Settlement(
            multi_valued=tuple(
                dcid
                for dcid, conflict in dominated.items()
                if conflict.declares_role_class(role_keys)
            ),
            unresolved=tuple(
                dcid
                for dcid, conflict in dominated.items()
                if conflict.error.rests_on_unresolved_value
                and (not conflict.roles_known or conflict.declares_role_class(role_keys))
            ),
            undismissed=undismissed,
        )


class _Settlement(NamedTuple):
    """What `_Confirmer.settle` returns: `MemberGroup.multi_valued_candidates`,
    `MemberGroup.unresolved_multi_valued_candidates`, and the conflicted candidates that
    join `MemberGroup.undismissed_candidates`."""

    multi_valued: tuple[str, ...] = ()
    unresolved: tuple[str, ...] = ()
    undismissed: tuple[str, ...] = ()


@dataclass
class _Conflict:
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
        the read holds the candidate's arcs whole."""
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
        if _OBSERVATION_ABOUT in self.observation_properties:
            return False
        roles = self.observation_properties or (_OBSERVATION_ABOUT,)
        return role_class_covers(roles, role_keys)

    def moves_election(
        self, dcid: str, election: _Election, slots: Mapping[str, SlotBinding]
    ) -> bool:
        """Whether this root-keyed conflict could change `election`: its roles are unknown or
        degenerate, or the election read with the candidate as a member holding the bound
        value of each of its keys differs from the one read without it."""
        if not self.roles_known or _OBSERVATION_ABOUT in self.observation_properties:
            return True
        constraints = {name: cast(tuple[str, str], slots[name])[1] for name in self.keys}
        roles = self.observation_properties or (_OBSERVATION_ABOUT,)
        return election.moved_by(
            Member(stat_var=dcid, constraints=constraints, declared_roles=roles)
        )


@dataclass
class _Election:
    """The walk's final election inputs, for `_Conflict.moves_election` to read with one more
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
        election = _elect(
            members,
            readings=self.readings,
            role_keys=self.role_keys,
            open_role_keys=self.open_role_keys,
        )
        return (election.family, election.members, election.role_keys, election.tied)


def _value_bound_keys(slots: Mapping[str, SlotBinding]) -> frozenset[str]:
    """The constraint keys a `value` binding names."""
    return frozenset(name for name, binding in slots.items() if binding[0] == "value")


def _read_conflict_roles(confirmer: _Confirmer) -> None:
    """Show the roles of each root-keyed conflict (`_Confirmer.root_keyed`) no trusted read
    has shown, so `_Confirmer.settle` can tell whether the election would read it. A batch
    read can drop the `observationProperties` arc, which leaves the roles unknown. Each is
    settled from a trusted read (`_Confirmer.read_alone`) under `_ROLE_PROBE_BUDGET`, and the
    walk goes on past one the budget leaves unread to settle later ones from a read it
    already holds. Records in `_Confirmer.role_reads` how many needed a read alone, those
    past the budget included."""
    unknown = [dcid for dcid in confirmer.root_keyed() if not confirmer.conflicts[dcid].roles_known]
    confirmer.role_reads += confirmer.read_alone(unknown, budget=_ROLE_PROBE_BUDGET)


def _rereadable(
    dcid: str, *, single_reads: _SingleReads, arcs_complete: Callable[[str], bool]
) -> bool:
    """Whether a later walk can settle `dcid`, a candidate this walk left undismissed,
    otherwise (`MemberGroup.undismissed_rereadable`).

    Not when the reader holds its arcs complete. A trusted read is a read alone
    (`_SingleReads.arcs`) or a read with no probe budget that found no node
    (`_SingleReads.absent`). One that found no node, or carries no definition arc
    (`_is_stub`), settles the candidate unless another read showed a definition arc
    (`_SingleReads.defined`), as `_read_root_twins` trusts such a read. A read alone that
    carries a definition arc settles it too: a pass that leaves a candidate so read
    undismissed does so because the read contradicts the reverse index, which named the
    candidate under arcs that read lacks. The exception is a candidate a pass left past its
    budget with no read alone since (`_SingleReads.budget_left`). That candidate, and one
    no trusted read reached, rests on a batch read, which can drop an arc, so a later walk,
    whose budgets may reach it, can settle it."""
    if arcs_complete(dcid):
        return False
    if dcid in single_reads.arcs:
        arcs = single_reads.arcs[dcid]
        if _is_stub(arcs):
            return dcid in single_reads.defined
        return dcid in single_reads.budget_left
    if dcid in single_reads.absent:
        return dcid in single_reads.defined
    return True


def _root_rereadable(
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
    (`_possible_root_twins`) is `rereadable`."""
    if not root_can_prove_complete(slots=slots, readings=readings):
        return False
    return any(
        map(
            rereadable,
            _possible_root_twins(
                undismissed, arcs_by_dcid=arcs_by_dcid, consistent=consistent, slots=slots
            ),
        )
    )


@dataclass
class _Window:
    """The reverse-arc window a walk is reading: its cap and subjects returned, for the
    refusal a deadline crossing raises, and the deadline its reads run under."""

    cap: int
    deadline: float | None
    considered: int = 0


def _enumerate_resolved(
    five_tuple: FiveTuple,
    *,
    slots: Mapping[str, SlotBinding],
    graph: MemberArcReader,
    readings: Mapping[str, AbsentReading],
    member_cap: int,
    extra_candidates: Sequence[str] = (),
    role_keys: Collection[str] = (),
    subject_ceiling: int | None = None,
    deadline: float | None = None,
    full_read_deadline: float | None = None,
    open_role_keys: Collection[str] = (),
    candidate_cap: int = CANDIDATE_CAP,
) -> MemberGroup:
    """Run `_confirm_group` on the reverse-query page plus caller-supplied candidates,
    then, under `subject_ceiling`, on the whole filtered set when that page truncates
    without proof (`_read_whole_set`). Truncation passes through to `MemberGroup`. An
    empty truncated result leaves matching members beyond the page unaccounted for. An
    unresolved-denominator ask reads through `_ProvisionalDenominatorReader`, above the
    `_DeadlineReader` that bounds every read by the window's deadline: `deadline` for
    the first page, then `full_read_deadline`, which defaults to `deadline`. A candidate
    `graph` reads in full (`CompleteArcReads`) and rejects for an absent arc is a non-member
    without a re-read."""
    if full_read_deadline is None:
        full_read_deadline = deadline
    arcs_complete = graph.arcs_complete if isinstance(graph, CompleteArcReads) else _arcs_unproven
    window = _Window(cap=candidate_cap, deadline=deadline)
    if deadline is not None or full_read_deadline is not None:
        graph = _DeadlineReader(graph, window)
    if five_tuple.denominator_unresolved:
        graph = _ProvisionalDenominatorReader(graph)
    try:
        page = _reverse_query(graph, five_tuple, slots=slots, max_results=candidate_cap)
        window.considered = len(page.dcids)
        if subject_ceiling is None or not page.truncated:
            return _confirm_group(
                five_tuple,
                page.dcids,
                slots=slots,
                graph=graph,
                readings=readings,
                member_cap=member_cap,
                candidate_cap=candidate_cap,
                truncated=page.truncated,
                extra_candidates=extra_candidates,
                role_keys=frozenset(role_keys),
                open_role_keys=frozenset(open_role_keys),
                arcs_complete=arcs_complete,
            )
        return _read_whole_set(
            five_tuple,
            page.dcids,
            window=window,
            subject_ceiling=subject_ceiling,
            full_read_deadline=full_read_deadline,
            slots=slots,
            graph=graph,
            readings=readings,
            member_cap=member_cap,
            extra_candidates=extra_candidates,
            role_keys=frozenset(role_keys),
            open_role_keys=frozenset(open_role_keys),
            candidate_cap=candidate_cap,
            arcs_complete=arcs_complete,
        )
    except _DeadlineCrossed as exc:
        raise MemberReadDeadline(
            five_tuple=five_tuple,
            candidates_considered=window.considered,
            candidate_cap=window.cap,
        ) from exc.__cause__


def _read_whole_set(
    five_tuple: FiveTuple,
    page: Sequence[str],
    *,
    window: _Window,
    subject_ceiling: int,
    full_read_deadline: float | None,
    slots: Mapping[str, SlotBinding],
    graph: MemberArcReader,
    readings: Mapping[str, AbsentReading],
    member_cap: int,
    extra_candidates: Sequence[str],
    role_keys: frozenset[str],
    open_role_keys: frozenset[str],
    candidate_cap: int,
    arcs_complete: Callable[[str], bool],
) -> MemberGroup:
    """Settle a truncated first page, read at `candidate_cap`. Confirm it when it may hold a root that proves it
    complete, and otherwise read the whole filtered set up to `subject_ceiling` and
    confirm that.

    The first page's batch read serves both confirmations, so the full read reads only
    the arcs of subjects past the page. A page settles only under a confirmed root, a
    member whose constraint keys are exactly the `value`-bound slot keys. A read can only
    drop an arc, so a candidate whose read names a constraint outside those
    keys is no root, and a page holding only such candidates goes straight to the full
    read, as does a binding no root can prove complete (`root_can_prove_complete`). The
    full read runs under `full_read_deadline`."""
    properties = _candidate_properties(slots)
    page_arcs = graph.node_arcs_many(page, properties=properties)
    if extra_candidates or _page_may_hold_root(page_arcs, slots=slots, readings=readings):
        # A root past the page can dominate the members the page holds, so a cap or role
        # refusal of the page alone defers to the full read.
        with suppress(MemberEnumerationTooLarge, MemberRoleDisagreement):
            group = _confirm_group(
                five_tuple,
                page,
                slots=slots,
                graph=graph,
                readings=readings,
                member_cap=member_cap,
                candidate_cap=candidate_cap,
                truncated=True,
                extra_candidates=extra_candidates,
                role_keys=role_keys,
                open_role_keys=open_role_keys,
                prior_arcs=page_arcs,
                arcs_complete=arcs_complete,
            )
            if group.proven_complete:
                return group
    window.cap, window.considered, window.deadline = subject_ceiling, 0, full_read_deadline
    whole = _reverse_query(graph, five_tuple, slots=slots, max_results=subject_ceiling)
    window.considered = len(whole.dcids)
    if whole.truncated:
        return MemberGroup(
            five_tuple=five_tuple,
            members=(),
            family=(),
            candidates_considered=len(whole.dcids),
            candidate_cap=subject_ceiling,
            truncated=True,
            proven_complete=False,
            root_confirmed=False,
            full_read=True,
        )
    group = _confirm_group(
        five_tuple,
        whole.dcids,
        slots=slots,
        graph=graph,
        readings=readings,
        member_cap=member_cap,
        candidate_cap=subject_ceiling,
        truncated=False,
        extra_candidates=extra_candidates,
        role_keys=role_keys,
        open_role_keys=open_role_keys,
        prior_arcs=page_arcs,
        arcs_complete=arcs_complete,
    )
    return replace(group, full_read=True)


def _page_may_hold_root(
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


class _DeadlineCrossed(Exception):
    """A read under `_DeadlineReader` started or failed past its deadline. The walk turns it
    into `MemberReadDeadline` with the window it was reading."""


class _DeadlineReader:
    """Read through `graph` until the deadline of `window`, a `time.monotonic()` instant
    or `None` for no bound, read at each call so a walk entering the full read moves it.
    A read started past it raises `_DeadlineCrossed`, and so does any read failure once
    it has passed. The deadline rides on each read, so every page and request ends by it."""

    def __init__(self, graph: MemberArcReader, window: _Window) -> None:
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
            raise _DeadlineCrossed
        try:
            return _node_subjects(
                self._graph,
                dcid,
                property=property,
                filters=filters,
                max_results=max_results,
                deadline=self._bound(deadline),
            )
        except Exception as exc:
            if self._crossed():
                raise _DeadlineCrossed from exc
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
            raise _DeadlineCrossed
        try:
            return self._graph.node_arcs_many(
                dcids,
                properties=properties,
                individual_probe_budget=individual_probe_budget,
                deadline=self._bound(deadline),
            )
        except Exception as exc:
            if self._crossed():
                raise _DeadlineCrossed from exc
            raise


def _node_subjects(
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


class _ProvisionalDenominatorReader:
    """Read arcs through `graph`, writing `UNRESOLVED_NODE` for a `measurementDenominator`
    target typed exactly `ProvisionalNode`.

    Search reads a denominator as unresolved when its target has no dcid or is a node
    typed exactly `ProvisionalNode`, and `node_arcs_many` keeps such a target's dcid
    (`PerCapita` reads as `("PerCapita",)`). This reader reads each new target's `typeOf`
    once and keeps the verdict for the enumeration, so every read path, re-probes
    included, sees one denominator state. `_enumerate_resolved` uses it only for an
    unresolved-denominator ask, so concrete and absent denominators read unchanged. Reads
    alone run on several threads at once (`_read_alone`). Each claims the targets no read
    has claimed under a lock, as a future of each verdict, and reads their `typeOf` outside
    it, so two threads read distinct targets at once and a target two of them name is read
    once: the second waits on the first's future. A claim whose read fails is released, so
    a later read claims it again."""

    def __init__(self, graph: MemberArcReader) -> None:
        self._graph = graph
        self._provisional: dict[str, Future[bool]] = {}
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
        return _node_subjects(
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
            claimed = {
                target: self._provisional.setdefault(target, Future())
                for target in sorted(targets - self._provisional.keys())
            }
            verdicts = {target: self._provisional[target] for target in targets}
        self._read_types(claimed)
        provisional = {target: verdict.result() for target, verdict in verdicts.items()}
        # Copies, so a reader that caches its results keeps the originals.
        return {
            dcid: None
            if arcs is None
            else {
                **arcs,
                _MEASUREMENT_DENOMINATOR: tuple(
                    dict.fromkeys(
                        UNRESOLVED_NODE if provisional.get(target) else target
                        for target in arcs[_MEASUREMENT_DENOMINATOR]
                    )
                ),
            }
            for dcid, arcs in read.items()
        }

    def _read_types(self, claimed: Mapping[str, Future[bool]]) -> None:
        """Resolve each claimed target's future to whether it is typed exactly
        `ProvisionalNode`. A target whose `typeOf` reads empty in a batch is re-read alone,
        since a batch read can drop it. On a failed read the claims are released and their
        futures carry the failure to any thread waiting on them."""
        if not claimed:
            return
        targets = list(claimed)
        try:
            read = self._graph.node_arcs_many(targets, properties=("typeOf",))
            verdicts: dict[str, bool] = {}
            for target in targets:
                type_of = (read.get(target) or {}).get("typeOf", ())
                if not type_of and len(targets) > 1:
                    alone = self._graph.node_arcs_many([target], properties=("typeOf",))
                    type_of = (alone.get(target) or {}).get("typeOf", ())
                verdicts[target] = type_of == _PROVISIONAL_NODE_TYPES
        except BaseException as exc:
            with self._lock:
                for target in targets:
                    del self._provisional[target]
            for verdict in claimed.values():
                verdict.set_exception(exc)
            raise
        for target, verdict in claimed.items():
            verdict.set_result(verdicts[target])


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
    """Check the five-tuple arcs exactly. A `None` field requires an empty candidate arc;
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


def _reverse_query(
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


def _candidate_properties(slots: Mapping[str, SlotBinding]) -> tuple[str, ...]:
    """The out-arcs `_confirm_group` reads for each candidate."""
    return _FIVE_TUPLE_PROPERTIES + tuple(sorted(slots))


def _confirm_group(
    five_tuple: FiveTuple,
    candidate_dcids: Sequence[str],
    *,
    slots: Mapping[str, SlotBinding],
    graph: MemberArcReader,
    readings: Mapping[str, AbsentReading],
    member_cap: int,
    candidate_cap: int,
    truncated: bool,
    extra_candidates: Sequence[str] = (),
    role_keys: frozenset[str] = frozenset(),
    prior_arcs: Mapping[str, dict[str, tuple[str, ...]] | None] = _EMPTY_ARCS,
    open_role_keys: frozenset[str] = frozenset(),
    arcs_complete: Callable[[str], bool],
) -> MemberGroup:
    """Confirm walked and caller-supplied candidates, reduce survivors, and enforce
    `member_cap` on the antichain result. The reverse-query page is capped at
    `candidate_cap`. Supplied candidates use a separate probe budget. A walked
    candidate in `prior_arcs` takes that batch read in place of its own.
    `truncated` and `candidate_cap` pass through unchanged. Completeness is computed
    from the final antichain. Drop candidates with a present, non-StatVar `typeOf`.
    Missing `typeOf` is inconclusive, so winners receive a trusted re-read.
    A candidate rejected for an absent arc is re-read (`_reconcile_absence_rejected`)
    unless `arcs_complete` says its read holds every arc, which makes it a non-member.
    Under a confirmed root, a possible root twin whose trusted read carries no definition
    arc, and which no read showed one, is settled out (`MemberGroup.stub_candidates`).
    Every read confirms through one `_Confirmer`, which records each candidate whose
    constraint arc carries two or more values. Such a candidate joins no member list,
    absence suspect or re-read, and `_Confirmer.settle` classifies the recorded ones after
    the final election (`MemberGroup.multi_valued_candidates`).

    Extras are deduplicated and receive the same membership and reduction checks,
    and skip filter reconciliation, which applies only to candidates the reverse
    query established. Their forward reads use a separate probe budget. Ordinary
    non-matches follow the membership checks.

    The reduction is `elect_role_class` under `role_keys` and `open_role_keys`. Each
    election, from the trusted re-read to the final one after the root twins join,
    resolves its keys with `electing_role_keys` over the members it elects from, so an
    open role's twin found late displaces the total and one settled out leaves it standing.
    A truncated page is proven complete only when the final election read every open key,
    so a page whose members serve no asked open role goes to the full read, where a twin
    past the page is found. The root that proves a page must also cover the bound keys
    (`_root_covers_bound_keys`), so that no member past the page changes which open keys
    join.
    A confirmed member that reads subject-only and fails a flow role key is re-read first
    (`_reconcile_role_rejected`),
    since a batch read can drop its `observationProperties` arc. After the trusted re-read
    of the winners, `_settle_role_absence` reads alone each member whose role class still
    rests on that arc reading empty.
    """
    deduped_extra = tuple(
        dcid for dcid in dict.fromkeys(extra_candidates) if dcid not in candidate_dcids
    )
    properties = _candidate_properties(slots)
    graph = single_reads = _SingleReads(graph, properties=properties)
    arcs_by_dcid = {dcid: prior_arcs[dcid] for dcid in candidate_dcids if dcid in prior_arcs}
    single_reads.note(arcs_by_dcid, probed=True)
    unread = [dcid for dcid in candidate_dcids if dcid not in arcs_by_dcid]
    if unread or not prior_arcs:
        arcs_by_dcid.update(graph.node_arcs_many(unread, properties=properties))
    unprobed_extras: tuple[str, ...] = ()
    if deduped_extra:
        extra_arcs = graph.node_arcs_many(
            deduped_extra,
            properties=properties,
            individual_probe_budget=_EXTRA_CANDIDATE_PROBE_BUDGET,
        )
        arcs_by_dcid.update(extra_arcs)
        if len(deduped_extra) > _EXTRA_CANDIDATE_PROBE_BUDGET:
            # The budget may have left any empty read unprobed.
            unprobed_extras = tuple(dcid for dcid in deduped_extra if extra_arcs.get(dcid) is None)
            graph.budget_left.update(unprobed_extras)
    all_dcids = tuple(candidate_dcids) + deduped_extra
    arcs_by_dcid, inconsistent_candidates = _reconcile_filter_covered(
        five_tuple, candidate_dcids, arcs_by_dcid, slots=slots, properties=properties, graph=graph
    )
    inconsistent_candidates += unprobed_extras
    confirmer = _Confirmer(
        five_tuple=five_tuple, slots=slots, reads=single_reads, arcs_complete=arcs_complete
    )
    consistent: list[Member] = []
    absence_suspects: list[str] = []
    for dcid in all_dcids:
        arcs = arcs_by_dcid.get(dcid)
        if arcs is None:
            # `_reconcile_filter_covered` re-probed empty reads of walked candidates, and an
            # extra past the probe budget is in `unprobed_extras`. A remaining `None` is
            # already recorded as inconsistent or is a trusted absence, so skip it.
            continue
        if _type_of_names_a_non_stat_var(arcs):
            continue
        confirmation = confirmer.confirm(dcid, arcs)
        if confirmation.member is not None:
            consistent.append(confirmation.member)
        elif confirmation.absence_rejected and not arcs_complete(dcid):
            absence_suspects.append(dcid)
    recovered, unresolved_suspects = _reconcile_absence_rejected(
        _root_shaped_first(absence_suspects, arcs_by_dcid=arcs_by_dcid, slots=slots),
        confirmer=confirmer,
        properties=properties,
        graph=graph,
    )
    consistent.extend(recovered)
    consistent = _reconcile_role_rejected(
        consistent,
        role_keys=_elect(
            consistent, readings=readings, role_keys=role_keys, open_role_keys=open_role_keys
        ).role_keys,
        confirmer=confirmer,
        properties=properties,
        graph=graph,
    )
    inconsistent_candidates = inconsistent_candidates + unresolved_suspects
    _, confirmed, unverified = _reverify_antichain(
        consistent,
        confirmer=confirmer,
        graph=single_reads,
        properties=properties,
        readings=readings,
        role_keys=role_keys,
        open_role_keys=open_role_keys,
    )
    confirmed, role_unsettled = _settle_role_absence(
        confirmed,
        single_reads=single_reads,
        confirmer=confirmer,
        readings=readings,
        role_keys=role_keys,
        open_role_keys=open_role_keys,
    )
    election = _elect(
        confirmed, readings=readings, role_keys=role_keys, open_role_keys=open_role_keys
    )
    members = _sorted_members(confirmed, election.members)
    unresolved = inconsistent_candidates + unverified + role_unsettled
    root_confirmed = _antichain_proven_complete(
        members, slots=slots, readings=readings, role_keys=election.role_keys
    ) and _root_covers_bound_keys(confirmed, slots=slots, role_keys=role_keys)
    undismissed = unresolved
    stubs: tuple[str, ...] = ()
    if root_confirmed:
        twins = _possible_root_twins(
            unresolved, arcs_by_dcid=arcs_by_dcid, consistent=consistent, slots=slots
        )
        read_twins, undismissed, stubs = _read_root_twins(
            twins,
            walked=frozenset(candidate_dcids),
            arcs_by_dcid=arcs_by_dcid,
            arcs_complete=arcs_complete,
            confirmer=confirmer,
            graph=single_reads,
        )
        confirmed += read_twins
        settled = frozenset(twins) - frozenset(undismissed)
        unresolved = tuple(dcid for dcid in unresolved if dcid not in settled)
    election = _elect(
        confirmed, readings=readings, role_keys=role_keys, open_role_keys=open_role_keys
    )
    members = _sorted_members(confirmed, election.members)
    family = election.family
    proven_complete = not truncated or (
        root_confirmed
        and open_role_keys <= election.role_keys
        and _root_elects_role_class(members, slots=slots, role_keys=election.role_keys)
    )

    def rereadable(dcid: str) -> bool:
        return _rereadable(dcid, single_reads=single_reads, arcs_complete=arcs_complete)

    root_rereadable = not root_confirmed and _root_rereadable(
        undismissed,
        arcs_by_dcid=arcs_by_dcid,
        consistent=consistent,
        slots=slots,
        readings=readings,
        rereadable=rereadable,
    )
    if root_confirmed and proven_complete:
        _read_conflict_roles(confirmer)
    settlement = confirmer.settle(
        all_dcids,
        root_confirmed=root_confirmed,
        proven_complete=proven_complete,
        role_keys=election.role_keys,
        confirmed=confirmed,
        readings=readings,
        bound_role_keys=role_keys,
        open_role_keys=open_role_keys,
        root_rereadable=root_rereadable,
    )
    unresolved += settlement.undismissed
    undismissed += settlement.undismissed
    # A root a later read confirms would dominate the members, so their count refuses
    # nothing yet.
    if len(members) > member_cap and not root_rereadable:
        raise MemberEnumerationTooLarge(
            five_tuple=five_tuple, count=len(members), member_cap=member_cap
        )
    if root_confirmed or not unresolved:
        _check_role_agreement(five_tuple, members)
    return MemberGroup(
        five_tuple=five_tuple,
        members=members,
        family=family,
        candidates_considered=len(candidate_dcids),
        candidate_cap=candidate_cap,
        truncated=truncated,
        proven_complete=proven_complete,
        root_confirmed=root_confirmed,
        inconsistent_candidates=unresolved,
        stub_candidates=stubs,
        multi_valued_candidates=settlement.multi_valued,
        unresolved_multi_valued_candidates=settlement.unresolved,
        undismissed_candidates=undismissed,
        undismissed_rereadable=any(map(rereadable, undismissed)),
        conflict_role_reads=confirmer.role_reads,
        elected_open_role_keys=election.role_keys - role_keys,
    )


def _antichain_proven_complete(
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
        role_class_covers(root.declared_roles, role_keys) for root in _roots(members, slots=slots)
    )


def _root_covers_bound_keys(
    confirmed: Sequence[Member], *, slots: Mapping[str, SlotBinding], role_keys: frozenset[str]
) -> bool:
    """Whether a root among `confirmed` covers the bound `role_keys` (`role_class_covers`),
    so that no unread candidate changes which open keys join them.

    The open keys join by what the election under the bound keys alone reads
    (`electing_role_keys`). A root that covers the bound keys is a candidate of that
    election and dominates every candidate with more constraint keys, under the bindings
    `_antichain_proven_complete` accepts. The election then reads members of the root's
    constraint map whatever sits unread, and the members that place an open key for it
    hold that map too. A root that covers the elected keys covers a bound key among
    them. With no bound key only a subject-only root does: beside a role-bearing root
    alone, an unread subject-only member of more constraint keys would be read in its
    place, and an open key would join only if a twin of that member placed it."""
    return any(
        role_class_covers(root.declared_roles, role_keys) for root in _roots(confirmed, slots=slots)
    )


def _root_elects_role_class(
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
        for root in _roots(members, slots=slots)
    )


def declares_only_placing_roles(
    declared_roles: tuple[str, ...], role_keys: Collection[str]
) -> bool:
    """Whether a member declaring `declared_roles` covers `role_keys` and declares no role
    beyond the ones that place them, so a root declaring them elects the role class
    (`_root_elects_role_class`). With no role key, only a subject-only member does."""
    if not role_keys:
        return declared_roles == (_OBSERVATION_ABOUT,)
    return {declared_role_for(key, declared_roles) for key in role_keys} == set(declared_roles)


def _roots(members: Sequence[Member], *, slots: Mapping[str, SlotBinding]) -> list[Member]:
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


def _possible_root_twins(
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
    whose roles no trusted read has checked. Call only when `root_can_prove_complete` holds,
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


def _read_root_twins(
    twins: Sequence[str],
    *,
    walked: frozenset[str],
    arcs_by_dcid: Mapping[str, Mapping[str, tuple[str, ...]] | None],
    arcs_complete: Callable[[str], bool],
    confirmer: _Confirmer,
    graph: _SingleReads,
) -> tuple[tuple[Member, ...], tuple[str, ...], tuple[str, ...]]:
    """Settle each twin from a trusted read, reading alone at most `_TWIN_PROBE_BUDGET` of
    those that have none, 8 at a time (`_read_alone`).

    A read is trusted when it is a single-dcid read (`_SingleReads.arcs`), a read with no
    probe budget that found no node (`_SingleReads.absent`), or a read `arcs_complete` holds
    whole. A twin whose trusted read carries none of `_FIVE_TUPLE_PROPERTIES`, or finds no
    node, is settled as a stub (`MemberGroup.stub_candidates`), unless some read showed it a
    definition arc (`_SingleReads.defined`), when it stays unsettled. A twin with no trusted
    read is read alone while the budget lasts, and stays unsettled on its batch read past it.

    From a single-dcid read that carries a definition arc, a twin whose `typeOf` lacks
    `StatisticalVariable`, an empty one included, is no StatVar and is dismissed, a confirmed
    member joins the group (a root twin survives beside the root, any other the root
    dominates), and a non-match is dismissed. A StatVar twin in `walked` is the exception
    when its read lacks a filter-covered arc: the reverse query proved that arc, so the read
    contradicts the index and settles nothing, as in `_reconcile_filter_covered`. Returns the confirmed members, the twins still
    unsettled, and the twins settled as stubs, each in `twins` order."""
    scalar_expected, slot_expected = _filter_covered_expectations(
        confirmer.five_tuple, confirmer.slots
    )
    confirmed: list[Member] = []
    unsettled: list[str] = []
    stubs: list[str] = []

    def trusted_bare(dcid: str) -> bool:
        return dcid in graph.absent or (_is_stub(arcs_by_dcid.get(dcid)) and arcs_complete(dcid))

    unread = [dcid for dcid in twins if dcid not in graph.arcs and not trusted_bare(dcid)]
    _read_alone(graph, unread[:_TWIN_PROBE_BUDGET], properties=graph.properties)
    for dcid in twins:
        arcs = graph.arcs.get(dcid)
        bare = _is_stub(arcs) if dcid in graph.arcs else trusted_bare(dcid)
        if bare:
            # A bare read beside one that showed a definition arc settles nothing.
            (unsettled if dcid in graph.defined else stubs).append(dcid)
            continue
        if arcs is None:
            unsettled.append(dcid)
            continue
        if _STATISTICAL_VARIABLE not in arcs.get("typeOf", ()):
            continue
        if dcid in walked and not _matches_filter_covered(arcs, scalar_expected, slot_expected):
            unsettled.append(dcid)
            continue
        member = confirmer.confirm(dcid, arcs, trust_type_of=True).member
        if member is not None:
            confirmed.append(member)
    return tuple(confirmed), tuple(unsettled), tuple(stubs)


def _is_stub(arcs: Mapping[str, tuple[str, ...]] | None) -> bool:
    """Whether a read carries none of `_FIVE_TUPLE_PROPERTIES`: no `typeOf`, no
    `populationType`, `measuredProperty` or `statType`, and no other definition arc. An
    absent node's `None` read carries none either."""
    return not any((arcs or {}).get(name) for name in _FIVE_TUPLE_PROPERTIES)


def _root_shaped_first(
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


def _check_role_agreement(five_tuple: FiveTuple, members: Sequence[Member]) -> None:
    """Raise `MemberRoleDisagreement` if survivors declare different role sets, which is
    a tie `elect_role_class` left standing.

    Call when no unresolved candidate can remove a survivor: after every candidate is
    verified, or under a confirmed root, whose members hold exactly the `value`-bound
    keys that no unresolved candidate can dominate. An unresolved candidate can still
    add a role set, so a disagreement among the survivors is certain either way, and
    `undismissed_candidates` carries the candidates whose roles stay unread."""
    role_sets = {frozenset(member.declared_roles) for member in members}
    if len(role_sets) > 1:
        raise MemberRoleDisagreement(
            five_tuple=five_tuple,
            roles_by_stat_var={member.stat_var: member.declared_roles for member in members},
        )


def _filter_covered_expectations(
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


def _matches_filter_covered(
    arcs: Mapping[str, tuple[str, ...]],
    scalar_expected: Mapping[str, str],
    slot_expected: Mapping[str, str],
) -> bool:
    if any(arcs.get(property, ()) != (value,) for property, value in scalar_expected.items()):
        return False
    return all(value in arcs.get(property, ()) for property, value in slot_expected.items())


def _reconcile_filter_covered(
    five_tuple: FiveTuple,
    candidate_dcids: Sequence[str],
    arcs_by_dcid: Mapping[str, Mapping[str, tuple[str, ...]] | None],
    *,
    slots: Mapping[str, SlotBinding],
    properties: Sequence[str],
    graph: _SingleReads,
) -> tuple[Mapping[str, Mapping[str, tuple[str, ...]] | None], tuple[str, ...]]:
    """Check that walked candidates' forward reads retain the facts established by
    `_reverse_query` filters. Batch reads can drop arcs, so probe up to `_REPROBE_BUDGET`
    contradictions in one batch and read each the batch leaves uncertain alone
    (`_read_alone`). Persistent mismatches are returned as inconsistent, distinct from
    ordinary non-matches.

    Reconcile only walked candidates. Caller-supplied extras lack reverse-filter
    evidence and use ordinary membership checks."""
    scalar_expected, slot_expected = _filter_covered_expectations(five_tuple, slots)
    suspects = _root_shaped_first(
        [
            dcid
            for dcid in candidate_dcids
            if (arcs := arcs_by_dcid.get(dcid)) is None
            or not _matches_filter_covered(arcs, scalar_expected, slot_expected)
        ],
        arcs_by_dcid=arcs_by_dcid,
        slots=slots,
    )
    if not suspects:
        return arcs_by_dcid, ()

    def settles(arcs: Mapping[str, tuple[str, ...]] | None) -> bool:
        return arcs is not None and _matches_filter_covered(arcs, scalar_expected, slot_expected)

    budgeted = suspects[:_REPROBE_BUDGET]
    reconciled = dict(arcs_by_dcid)
    inconsistent: list[str] = []
    reprobed_by_dcid = dict(graph.node_arcs_many(budgeted, properties=properties))
    if len(budgeted) > 1:
        uncertain = [dcid for dcid in budgeted if not settles(reprobed_by_dcid.get(dcid))]
        reprobed_by_dcid.update(_read_alone(graph, uncertain, properties=properties))
    for dcid in budgeted:
        reprobed = reprobed_by_dcid.get(dcid)
        if settles(reprobed):
            reconciled[dcid] = reprobed
        else:
            inconsistent.append(dcid)
    past_budget = suspects[_REPROBE_BUDGET:]
    graph.budget_left.update(past_budget)
    inconsistent.extend(past_budget)
    return reconciled, tuple(inconsistent)


@dataclass(frozen=True)
class _Confirmation:
    member: Member | None
    absence_rejected: bool
    """`True` when `member` is `None` because a required arc came back `()`
    rather than because a present value failed to match, an unnameable
    marker was read, or the candidate asserted something outside `slots`'s
    vocabulary. Covers `measurementDenominator` for a `denominator_unresolved`
    ask (a concrete-dcid ask's own denominator absence is filter-covered, so
    `_matches_five_tuple` never sets this flag for it), a bound constraint's
    own value arc, and a bound constraint's name missing from
    `constraintProperties`. Never `typeOf` missing `StatisticalVariable`:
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


def _confirm_member(
    dcid: str,
    arcs: Mapping[str, tuple[str, ...]],
    *,
    five_tuple: FiveTuple,
    slots: Mapping[str, SlotBinding],
    trust_type_of: bool = False,
) -> _Confirmation:
    """Exclude candidates whose five-tuple or slot bindings fail, required arcs are
    absent, or undeclared constraints appear. Identity slots require resolvable
    refs, so unbound unresolved markers fail. A constraint with multiple values passes its
    binding when any of them does, whatever their order. Every other check applies as well, so
    a candidate any of them rejects is rejected. One that would otherwise confirm yields no
    member and carries its first multi-valued constraint (`_Confirmation.conflict`), which
    the walk settles after its final election (`_Confirmer.settle`).

    Check `typeOf` only when `trust_type_of=True`, on trusted winner re-reads.
    Missing `typeOf` in a batch remains inconclusive."""
    matches, absence_caused = _matches_five_tuple(arcs, five_tuple)
    if not matches:
        return _Confirmation(None, absence_rejected=absence_caused)
    constraint_names = arcs.get("constraintProperties", ())
    if any(name not in slots for name in constraint_names):
        return _Confirmation(None, absence_rejected=False)
    constraints: dict[str, str] = {}
    conflict: MultiValuedConstraint | None = None
    absent = False
    for name in constraint_names:
        values = arcs.get(name, ())
        if not values:
            absent = True
        elif not any(_binding_allows(slots[name], value) for value in values):
            return _Confirmation(None, absence_rejected=False)
        elif len(values) > 1:
            found = MultiValuedConstraint(stat_var=dcid, property=name, values=values)
            if conflict is None or (
                conflict.rests_on_unresolved_value and not found.rests_on_unresolved_value
            ):
                conflict = found
        elif not constraints_resolve((name,), {name: values[0]}):
            return _Confirmation(None, absence_rejected=False)
        else:
            constraints[name] = values[0]
    if absent or any(
        binding[0] != "unbound" and name not in constraint_names for name, binding in slots.items()
    ):
        return _Confirmation(None, absence_rejected=True)
    if trust_type_of and _STATISTICAL_VARIABLE not in arcs.get("typeOf", ()):
        raise NotAStatisticalVariable(stat_var=dcid, type_of=arcs.get("typeOf", ()))
    if conflict is not None:
        return _Confirmation(None, absence_rejected=False, conflict=conflict)
    roles = _declared_roles(dcid, arcs.get("observationProperties", ()))
    return _Confirmation(
        Member(stat_var=dcid, constraints=constraints, declared_roles=roles), absence_rejected=False
    )


def _reconcile_absence_rejected(
    suspects: Sequence[str],
    *,
    confirmer: _Confirmer,
    properties: Sequence[str],
    graph: _SingleReads,
) -> tuple[tuple[Member, ...], tuple[str, ...]]:
    """Re-probe candidates rejected because a required arc was absent. Batch reads may
    drop arcs. Probe up to `_REPROBE_BUDGET` together, then read each still rejected for an
    absent arc alone (`_read_alone`). Trusted absence is an ordinary non-match. Unprobed
    excess is inconsistent and noted in `_SingleReads.budget_left`. Return recovered members
    and inconsistent ids."""
    budgeted = suspects[:_REPROBE_BUDGET]
    inconsistent = tuple(suspects[_REPROBE_BUDGET:])
    graph.budget_left.update(inconsistent)
    if not budgeted:
        return (), inconsistent

    reprobed_by_dcid = graph.node_arcs_many(budgeted, properties=properties)
    confirmations = {
        dcid: _confirm_absence_suspect(dcid, reprobed_by_dcid.get(dcid), confirmer=confirmer)
        for dcid in budgeted
    }
    if len(budgeted) > 1:
        uncertain = [
            dcid
            for dcid, confirmation in confirmations.items()
            if confirmation.member is None and confirmation.absence_rejected
        ]
        for dcid, arcs in _read_alone(graph, uncertain, properties=properties).items():
            confirmations[dcid] = _confirm_absence_suspect(dcid, arcs, confirmer=confirmer)
    recovered = tuple(
        confirmation.member
        for confirmation in confirmations.values()
        if confirmation.member is not None
    )
    return recovered, inconsistent


def _reconcile_role_rejected(
    consistent: Sequence[Member],
    *,
    role_keys: frozenset[str],
    confirmer: _Confirmer,
    properties: Sequence[str],
    graph: MemberArcReader,
) -> list[Member]:
    """Re-read confirmed members that role coverage would drop only because their
    `observationProperties` arc read empty.

    A batch read can drop the arc, and the member then reads subject-only and fails a
    flow role key. A present role cannot be fabricated, so a member that reads
    role-bearing is trusted. Suspects exist only when some member covers `role_keys`,
    since otherwise coverage drops nothing. One batch read covers every suspect, whatever
    their number: an empty arc is the ordinary state of a subject-only StatVar, so this read
    recovers an arc the first batch dropped. A suspect whose arc reads empty a second time
    stands as subject-only until `_settle_role_absence` reads it alone, and one that no
    longer confirms leaves the members. Return the members with each re-read one
    replaced."""
    members = list(consistent)
    if _OBSERVATION_ABOUT in role_keys or not any(
        covers_role_keys(member.declared_roles, role_keys) for member in members
    ):
        return members
    suspects = [
        member.stat_var
        for member in members
        if member.declared_roles == (_OBSERVATION_ABOUT,)
        and not covers_role_keys(member.declared_roles, role_keys)
    ]
    if not suspects:
        return members
    reprobed_by_dcid = graph.node_arcs_many(suspects, properties=properties)
    reread = {
        dcid: _confirm_absence_suspect(dcid, reprobed_by_dcid.get(dcid), confirmer=confirmer).member
        for dcid in suspects
    }
    kept = [reread.get(member.stat_var, member) for member in members]
    return [member for member in kept if member is not None]


class _SingleReads:
    """Read arcs through `graph`, keeping what its reads of `properties` settle: each dcid's
    latest single-dcid read (`arcs`), the dcids a read with no probe budget found no node for
    (`absent`), and the dcids any read showed a definition arc (`defined`). `budget_left`
    holds the dcids a pass left past its budget with no read alone since, which `_rereadable`
    reads: the reconciliation passes (`_reconcile_filter_covered`,
    `_reconcile_absence_rejected`), the winners' re-read (`_reverify_antichain`), the reads
    alone that settle conflicts (`_Confirmer.read_alone`), and caller-supplied extras past
    `_EXTRA_CANDIDATE_PROBE_BUDGET` (`_confirm_group`). A later read alone of a dcid takes it
    out of `budget_left`.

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
        """Record a read of `properties` made elsewhere; `probed` when it had no probe budget."""
        with self._lock:
            for dcid, arcs in read.items():
                if arcs is None:
                    if probed:
                        self.absent.add(dcid)
                elif not _is_stub(arcs):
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
        return _node_subjects(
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
                    self.budget_left.discard(dcids[0])
        return read


def _read_alone(
    graph: MemberArcReader, dcids: Sequence[str], *, properties: Sequence[str]
) -> dict[str, dict[str, tuple[str, ...]] | None]:
    """Read each of `dcids` alone, `_SINGLE_READ_CONCURRENCY` at a time, each read under a
    copy of the caller's context (`dfo_platform.executor.map_in_threads`), and return the
    reads by dcid. On a failed read no further read starts, the started ones finish, and the
    failure of the earliest dcid raises, as a loop over `dcids` would raise it."""

    def read(dcid: str) -> dict[str, tuple[str, ...]] | None:
        return graph.node_arcs_many([dcid], properties=properties).get(dcid)

    if len(dcids) <= 1:
        return {dcid: read(dcid) for dcid in dcids}
    reads = map_in_threads(
        read, dcids, max_workers=_SINGLE_READ_CONCURRENCY, thread_name_prefix="member-read-alone"
    )
    return dict(zip(dcids, reads, strict=True))


def _settle_role_absence(
    confirmed: Sequence[Member],
    *,
    single_reads: _SingleReads,
    confirmer: _Confirmer,
    readings: Mapping[str, AbsentReading],
    role_keys: frozenset[str],
    open_role_keys: frozenset[str],
) -> tuple[tuple[Member, ...], tuple[str, ...]]:
    """Read alone each member whose role class rests on an empty `observationProperties` arc
    (`_role_absence_suspects`), settling one at a time and electing again after each.

    A batch read can drop the arc on every read, so a member that declares a role reads
    subject-only, and the election places it in the wrong class. A member read alone
    earlier in the walk is settled from that read. Others are read now: when the next
    suspect has no read, the walk reads it alone together with the suspects after it that
    have none, 8 at a time (`_read_alone`), so a later election that still suspects one
    settles it from that read. `_ROLE_PROBE_BUDGET` is charged for each read a suspect then
    uses, and holds room for the reads still among the suspects. A read a re-election clears
    before any suspect uses it is not charged, and the pass sends at most 8 such reads past
    the budget. One that reads no node, like a winner `_reverify_antichain` sees vanish, is
    unsettled, and so is every suspect with no read once the budget is spent, which rests on
    its batch reads. An unsettled member leaves the members, so the caller reports it among
    the candidates it could not dismiss. Returns the members with each read one replaced, and
    the unsettled dcids."""
    by_dcid = {member.stat_var: member for member in confirmed}
    settled: set[str] = set()
    unsettled: list[str] = []
    budget = _ROLE_PROBE_BUDGET
    sendable = _ROLE_PROBE_BUDGET + _SINGLE_READ_CONCURRENCY
    # Read by this pass and not yet used by a suspect, so not yet charged.
    ahead: set[str] = set()
    while suspects := [
        dcid
        for dcid in _role_absence_suspects(
            tuple(by_dcid.values()),
            readings=readings,
            role_keys=role_keys,
            open_role_keys=open_role_keys,
        )
        if dcid not in settled
    ]:
        dcid = suspects[0]
        settled.add(dcid)
        if dcid not in single_reads.arcs:
            unread = [suspect for suspect in suspects if suspect not in single_reads.arcs]
            room = min(
                budget - len(ahead.intersection(suspects)), sendable, _SINGLE_READ_CONCURRENCY
            )
            if room <= 0:
                settled.update(unread)
                unsettled.extend(unread)
                for suspect in unread:
                    del by_dcid[suspect]
                continue
            batch = unread[:room]
            sendable -= len(batch)
            ahead.update(batch)
            _read_alone(single_reads, batch, properties=single_reads.properties)
        if dcid in ahead:
            ahead.discard(dcid)
            budget -= 1
        arcs = single_reads.arcs[dcid]
        if arcs is None:
            unsettled.append(dcid)
            del by_dcid[dcid]
            continue
        member = (
            None
            if _type_of_names_a_non_stat_var(arcs)
            else confirmer.confirm(dcid, arcs, trust_type_of=True).member
        )
        if member is None:
            del by_dcid[dcid]
        else:
            by_dcid[dcid] = member
    return tuple(by_dcid.values()), tuple(unsettled)


def _role_absence_suspects(
    members: Sequence[Member],
    *,
    readings: Mapping[str, AbsentReading],
    role_keys: frozenset[str],
    open_role_keys: frozenset[str],
) -> list[str]:
    """Return the subject-only members whose place in the election would change if their
    `observationProperties` arc held a role, fewest constraint keys first.

    They are the suspects of the election under `role_keys` and `open_role_keys`
    (`_election_suspects`). When an open key joined, the suspects of the election under
    `role_keys` alone are suspects too, since the members that election reads decide which
    open keys join (`electing_role_keys`)."""
    election = _elect(
        members, readings=readings, role_keys=role_keys, open_role_keys=open_role_keys
    )
    suspects = _election_suspects(members, election, readings=readings)
    if election.role_keys != role_keys:
        bound = _elect(members, readings=readings, role_keys=role_keys)
        suspects += _election_suspects(members, bound, readings=readings)
        suspects = list({member.stat_var: member for member in suspects}.values())
    return [
        member.stat_var for member in sorted(suspects, key=lambda member: len(member.constraints))
    ]


def _election_suspects(
    members: Sequence[Member],
    election: RoleClassElection,
    *,
    readings: Mapping[str, AbsentReading],
) -> list[Member]:
    """The subject-only members whose place in `election`, run over `members`, would
    change if their `observationProperties` arc held a role.

    When a subject-only member does not cover the election's keys and another member does,
    coverage drops it. A member any winner's constraint keys dominate
    (`dominates_constraint_keys`) falls to that winner whatever it declares; every other
    one is a suspect. When a subject-only member covers, which needs no role key or
    `observationAbout` alone, a subject-only winner is a suspect once some member declares
    a role: declaring one would take it out of the class. A family in which every member
    reads subject-only offers the election no other class and yields no suspect, since
    reading each of its winners alone would cost one request per winner, up to
    `DEFAULT_MEMBER_CAP`."""
    role_keys = election.role_keys
    by_dcid = {member.stat_var: member for member in members}
    winners = [by_dcid[dcid] for dcid in election.members]
    subject_only = [member for member in members if member.declared_roles == (_OBSERVATION_ABOUT,)]
    if role_class_covers((_OBSERVATION_ABOUT,), role_keys):
        if len(subject_only) == len(members):
            return []
        return [member for member in winners if member.declared_roles == (_OBSERVATION_ABOUT,)]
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


def _confirm_absence_suspect(
    dcid: str,
    arcs: Mapping[str, tuple[str, ...]] | None,
    *,
    confirmer: _Confirmer,
) -> _Confirmation:
    """Confirm a re-probed absence suspect. `_reverify_antichain` alone trusts `typeOf`.
    This read may still be batched and drop the arc."""
    if arcs is None:
        return _Confirmation(None, absence_rejected=True)
    return confirmer.confirm(dcid, arcs)


def _matches_optional_arc(
    arcs: Mapping[str, tuple[str, ...]], property: str, expected: str | None
) -> bool:
    """Match one value exactly. `None` represents an empty arc tuple."""
    return arcs.get(property, ()) == ((expected,) if expected else ())


def _matches_five_tuple(
    arcs: Mapping[str, tuple[str, ...]], five_tuple: FiveTuple
) -> tuple[bool, bool]:
    """Return `(matches, absence_caused)`. For unresolved-denominator asks, an empty
    denominator arc sets `absence_caused=True`; reverse filters establish value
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
    `constraintProperties`, carries a value in `constraints` that resolves to a node.

    The walk admits no member that declares a constraint property with no value, or whose
    value reads as `UNRESOLVED_NODE`, bound or not (`_confirm_member`). Search applies this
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


def _declared_roles(stat_var: str, observation_properties: tuple[str, ...]) -> tuple[str, ...]:
    """Mirrors `materialise.roles.declared_roles`'s contract exactly
    (defined here to keep this package independent of `materialise`)."""
    if not observation_properties:
        return (_OBSERVATION_ABOUT,)
    if _OBSERVATION_ABOUT in observation_properties:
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


def _displaced(facts: RoleClassFacts, order: Sequence[str]) -> set[str]:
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
    `dfo_platform.roles.declared_role_for`, the resolver the mint's reproducibility check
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
    publish a series by it: one of those ids, or an id of `order` holding the constraint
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
    """Return the role tuples of the series the ids of `order` publish for a question that
    binds `role_keys`: those of the ids `role_keys` alone elect, every id the election
    leaves when it ties, and those of the ids of `order` that hold the constraint map of
    one of them under another role set, its role twins.

    A key one of these tuples places is one the ids hold a series by, so it joins an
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
    `RoleClassElection.role_keys` holds the keys the election ran under. Role coverage
    runs first: an id whose roles do not place every key (`covers_role_keys`) is dropped.
    When no id covers them, every id stays, and the caller's reproducibility check names
    the roles no member declares. An identity that binds no role key is about its
    subject, the role an entity named without one takes, so the subject-only ids cover
    it, and every id stays when none is subject-only.

    The antichain over constraint keys under `readings` then keeps the least-constrained
    ids, and role twins among them collapse to the total (`_displaced`): of two
    ids with equal constraint maps whose role sets nest, the one declaring fewer roles
    survives. A recipient-only total displaces its by-creditor twin when only the
    recipient is bound, and the twin alone covers a bound creditor.

    Of the role sets the ids left declare, the smallest is elected when every other one
    contains it and the constraint keys of each id left that declares it are among those
    of each id left that declares another: an id declaring a role the keys do not ask for
    leaves when ids with fewer roles and its own constraint keys can answer. A
    by-creditor series with no total at its own constraint values leaves for the totals
    that hold other values of the same keys, and answers once the creditor is bound. The
    family is every covering id of the elected role set and the members are the antichain
    of the family alone, since an id of a role set the election does not read dominates
    nothing. Role sets none of which sits inside all the others all survive, as do nested
    role sets whose ids hold other constraint keys: a series with fewer roles is the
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
    displaced = _displaced(facts, least_constrained)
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
    the roles the other survivors add, and those others are series it publishes only by
    those roles.

    Each survivor declaring `role_set` displaced a role twin among the ids elected over
    (`_displaced`), so the dataset publishes its constraint map both ways. No other survivor
    has a role twin among those ids, so none is a breakdown of a total the election reads.
    World Bank IDS publishes its recipient totals of disbursements by creditor type, debtor
    type, maturity, guarantee and netting, each beside its by-creditor twin, and two
    by-creditor series keyed on the financing resource that hold one lender each, the
    International Monetary Fund and the International Development Association. A question
    binding the recipient alone elects the totals. One binding the creditor too elects the
    lender's series, which alone place it. A recipient-only series with no twin proves no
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
    return declared_roles == (_OBSERVATION_ABOUT,)


def _elect(
    members: Sequence[Member],
    *,
    readings: Mapping[str, AbsentReading],
    role_keys: frozenset[str],
    open_role_keys: frozenset[str] = frozenset(),
) -> RoleClassElection:
    """Run `elect_role_class` over confirmed members, keyed by StatVar."""
    by_dcid = {member.stat_var: member for member in members}
    return elect_role_class(
        {dcid: member.constraints for dcid, member in by_dcid.items()},
        {dcid: member.declared_roles for dcid, member in by_dcid.items()},
        tuple(by_dcid),
        role_keys=role_keys,
        open_role_keys=open_role_keys,
        readings=readings,
    )


def _sorted_members(members: Sequence[Member], kept: Sequence[str]) -> tuple[Member, ...]:
    """Return the members named in `kept`, sorted by NFC-normalised StatVar."""
    by_dcid = {member.stat_var: member for member in members}
    return tuple(
        sorted(
            (by_dcid[dcid] for dcid in kept),
            key=lambda member: unicodedata.normalize("NFC", member.stat_var),
        )
    )


def _minimal_antichain(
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
    requires a proper subset. The shared reducer preserves order and keys by StatVar."""
    return _sorted_members(
        members,
        _elect(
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


def _reverify_antichain(
    consistent: Sequence[Member],
    *,
    confirmer: _Confirmer,
    graph: _SingleReads,
    properties: Sequence[str],
    readings: Mapping[str, AbsentReading],
    role_keys: frozenset[str] = frozenset(),
    open_role_keys: frozenset[str] = frozenset(),
) -> tuple[tuple[Member, ...], tuple[Member, ...], tuple[str, ...]]:
    """Re-read antichain winners' constraints, roles, and `typeOf`, then recompute the
    reduction when their data changes. Batch reads may drop these unfiltered arcs,
    so suspicious winners get a single-dcid fallback, a round's fallbacks read together
    (`_read_alone`). `_REPROBE_BUDGET` caps fallbacks, and excess winners are reported as
    inconsistent and noted in `_SingleReads.budget_left`. A winner whose re-read
    carries a conflict (`_Confirmation.conflict`) leaves the antichain without a fallback.

    Re-reading only winners suffices: a dropped arc can create a wrongful winner,
    which a trusted read removes or replaces. Each round settles at least one
    dcid or leaves the antichain unchanged. A trusted missing `StatisticalVariable`
    raises `NotAStatisticalVariable`.

    Returns the antichain, every `consistent` member the re-reads kept, and the
    inconsistent dcids."""
    by_dcid = {member.stat_var: member for member in consistent}
    settled: set[str] = set()
    inconsistent: list[str] = []
    fallback_budget = _REPROBE_BUDGET
    antichain = _minimal_antichain(
        tuple(by_dcid.values()),
        readings=readings,
        role_keys=role_keys,
        open_role_keys=open_role_keys,
    )
    for _ in range(len(by_dcid) + 1):
        pending = [member for member in antichain if member.stat_var not in settled]
        if not pending:
            break
        reread_by_dcid = graph.node_arcs_many(
            [member.stat_var for member in pending], properties=properties
        )
        first_reads: dict[str, _Confirmation | None] = {}
        fallbacks: list[str] = []
        left: set[str] = set()
        for member in pending:
            arcs = reread_by_dcid.get(member.stat_var)
            confirmation: _Confirmation | None = None
            needs_fallback = (
                arcs is None
                or _constraint_set_shrank(arcs, member)
                or _role_signature_changed(arcs, member)
                or _type_of_dropped(arcs)
            )
            if not needs_fallback:
                confirmation = confirmer.confirm(member.stat_var, arcs)
                if confirmation.conflict is not None:
                    # `_Confirmer.settle` decides it, so it is no inconsistency.
                    del by_dcid[member.stat_var]
                    continue
                needs_fallback = confirmation.member is None
            if needs_fallback and len(pending) > 1:
                if fallback_budget == 0:
                    left.add(member.stat_var)
                    first_reads[member.stat_var] = None
                    continue
                fallback_budget -= 1
                fallbacks.append(member.stat_var)
                confirmation = None
            first_reads[member.stat_var] = confirmation
        alone = _read_alone(graph, fallbacks, properties=properties)
        for member in pending:
            if member.stat_var not in first_reads:
                continue
            if member.stat_var in left:
                graph.budget_left.add(member.stat_var)
                inconsistent.append(member.stat_var)
                del by_dcid[member.stat_var]
                continue
            confirmation = first_reads[member.stat_var]
            arcs = (
                alone[member.stat_var]
                if member.stat_var in alone
                else reread_by_dcid.get(member.stat_var)
            )
            if arcs is None:
                inconsistent.append(member.stat_var)
                del by_dcid[member.stat_var]
                continue
            if confirmation is None:
                confirmation = confirmer.confirm(member.stat_var, arcs, trust_type_of=True)
            reverified = confirmation.member
            if reverified is None:
                del by_dcid[member.stat_var]
            else:
                by_dcid[member.stat_var] = reverified
                settled.add(member.stat_var)
        antichain = _minimal_antichain(
            tuple(by_dcid.values()),
            readings=readings,
            role_keys=role_keys,
            open_role_keys=open_role_keys,
        )
    return antichain, tuple(by_dcid.values()), tuple(inconsistent)


def _constraint_set_shrank(arcs: Mapping[str, tuple[str, ...]], member: Member) -> bool:
    """Return whether the re-read omits a constraint already confirmed on `member`."""
    return not set(member.constraints) <= set(arcs.get("constraintProperties", ()))


def _role_signature_changed(arcs: Mapping[str, tuple[str, ...]], member: Member) -> bool:
    """Return whether re-derived roles disagree with `member`. A degenerate batch read
    also counts as suspicious. A trusted single-dcid read raises on that condition."""
    try:
        roles = _declared_roles(member.stat_var, arcs.get("observationProperties", ()))
    except DegenerateObservationProperties:
        return True
    return roles != member.declared_roles


def _type_of_dropped(arcs: Mapping[str, tuple[str, ...]]) -> bool:
    """Return whether `typeOf` omits `StatisticalVariable`. A batch result needs a
    trusted single-dcid read before it can exclude a winner."""
    return _STATISTICAL_VARIABLE not in arcs.get("typeOf", ())


def _type_of_names_a_non_stat_var(arcs: Mapping[str, tuple[str, ...]]) -> bool:
    """Return whether a present `typeOf` excludes `StatisticalVariable`. Missing
    `typeOf` is inconclusive because a batch read may drop the arc. A present
    value list is treated as complete by `node_arcs_many`."""
    type_of = arcs.get("typeOf", ())
    return bool(type_of) and _STATISTICAL_VARIABLE not in type_of
