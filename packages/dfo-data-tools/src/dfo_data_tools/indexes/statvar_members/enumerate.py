"""Enumerate `StatVar` members, confirm graph reads, and reduce to the minimal antichain.

Server-side filters cover concrete five-tuple values and `value` slots. Other
bindings need client checks. Re-probes reconcile dropped batch arcs before a
rejection or antichain winner is trusted. `typeOf` is checked on trusted winners.

`elect_role_class` is the reduction every member resolver shares: role coverage against
the bound role keys, then the antichain over constraint properties and over declared roles.
The graph walk here and `dfo_data_tools.indexes.code_index.views.members` both call it.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field, replace

from dfo_data_tools.indexes.statvar_members.member_groups import (
    CANDIDATE_CAP,
    DEFAULT_MEMBER_CAP,
    EMPTY_ARCS,
    EXTRA_CANDIDATE_PROBE_BUDGET,
    OBSERVATION_ABOUT,
    SINGLE_READ_CONCURRENCY,
    STATISTICAL_VARIABLE,
    Confirmation,
    DeadlineCrossed,
    DeadlineReader,
    DegenerateObservationProperties,
    Member,
    MemberEnumerationTooLarge,
    MemberGroup,
    MemberReadDeadline,
    MemberRoleDisagreement,
    ProvisionalDenominatorReader,
    Settlement,
    SingleReads,
    Window,
    arcs_unproven,
    candidate_properties,
    check_role_agreement,
    filter_covered_expectations,
    is_stub,
    matches_filter_covered,
    may_confirm_root,
    page_may_hold_root,
    possible_root_twins,
    reverse_query,
    root_elects_role_class,
    root_shaped_first,
    value_bound_keys,
)

# Callers import `MemberQueryUnanchored` from this module.
from dfo_data_tools.indexes.statvar_members.reverse import (
    MemberQueryUnanchored as MemberQueryUnanchored,
)
from dfo_data_tools.indexes.statvar_members.reverse import SlotBinding
from dfo_data_tools.indexes.statvar_members.role_elections import (
    Conflict,
    Election,
    antichain_proven_complete,
    confirm_member,
    covers_role_keys,
    declared_roles,
    elect,
    election_suspects,
    is_rereadable,
    minimal_antichain,
    read_alone,
    root_covers_bound_keys,
    sorted_members,
)
from dfo_data_tools.indexes.statvar_members.types import (
    EMPTY_READINGS,
    AbsentReading,
    CompleteArcReads,
    FiveTuple,
    MemberArcReader,
)

REPROBE_BUDGET = 256
"""Each reconciliation pass probes at most 256 suspects in one batch, then reads alone, 8 at a
time (`_SINGLE_READ_CONCURRENCY`), each the batch left uncertain. Unprobed excess is reported
as inconsistent and rests on a batch read, so a walk that leaves it undismissed leaves it to a
later walk (`_rereadable`)."""

TWIN_PROBE_BUDGET = 64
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

ROLE_PROBE_BUDGET = 128
"""`_settle_role_absence` reads alone at most 128 members, 8 at a time
(`_SINGLE_READ_CONCURRENCY`): those whose place in the role-class election rests on an
`observationProperties` arc that two batch reads left empty. A single-dcid read of the dev
graph takes a median 0.19 s and a p90 0.22 s, so a spent budget adds about 3 s. A member that
read alone earlier in the walk costs nothing. Members past the budget stay in
`undismissed_candidates` on their batch reads, for a later walk to read (`_rereadable`).
`_read_conflict_roles` reads alone, under a budget of its own of the same size, each
root-keyed conflicted candidate whose roles a batch read left empty, and a conflict past it
joins `undismissed_candidates` the same way. The two role budgets together send at most 256
reads alone, about 6 s, beside the 25 to 30 s a 4,000-candidate walk takes
(`CANDIDATE_CAP`), inside Search's 45 s. The walk's log line counts the conflicts that
needed such a read (`MemberGroup.conflict_role_reads`)."""

CONFLICT_PROBE_BUDGET = 128
"""Before a walk refuses on a conflicted candidate (`MultiValuedConstraint`),
`_Confirmer.settle` reads alone at most 128 blocking conflicts no trusted read has shown, 8
at a time (`_SINGLE_READ_CONCURRENCY`), about 3 s when spent. A conflict read alone earlier
in the walk, or one the reader holds complete, costs nothing. One past the budget stays in
`undismissed_candidates` on its batch reads, for a later walk to read (`_rereadable`), so a
refusal rests on a trusted read. With the two role budgets (`_ROLE_PROBE_BUDGET`), a walk's
passes over roles and conflicts send at most 384 reads alone, about 9 s."""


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
    """Enumerate matching statistical variables and reduce them to the minimal-constraint antichain.

    `role_keys` has the role keys the ask binds entities under (`observationAbout`,
    `origin`, `destination`, or a declared role name), and `open_role_keys` the flow axes
    it asks every member of. `elect_role_class` keeps the members whose declared roles
    cover the bound keys and the open ones that join them (`electing_role_keys`) and
    reduces over constraint properties, then over declared roles, so a member lacking a
    role its sibling includes is the aggregate over that role.

    `extra_candidates` joins the reverse-query results before confirmation and
    follows the same membership, reduction, and trusted re-read checks. It skips
    filter reconciliation, which applies only to arcs established by the reverse query.
    A confirmed root extra can establish completeness on a truncated page.

    `readings` defines how absent constraints affect domination. Unspecified
    properties default to `aggregate`. Callers with `not_declared` properties
    must supply their registry-backed mapping. `member_cap` limits the reduced
    result and defaults to 700. `MemberEnumerator` passes its `member_cap`.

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
    return enumerate_resolved(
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
    """Return the group `enumerate_members` resolves when the graph has exactly
    `arcs_by_dcid`, each `StatVar`'s out-arcs as a forward read returns them, with no graph
    read.

    Each `StatVar` passes the walk's admission (`confirm_member`), and the admitted ones go
    through the walk's election, member cap and role-agreement check, raising what the walk
    raises. The arcs are trusted as read, so the group is complete and untruncated. The
    caller vouches that `arcs_by_dcid` has every `StatVar` of `five_tuple` the walk could
    admit, as the code index export proves for the five-tuples of its listed rows
    (`dfo_data_tools.indexes.code_index.views.members.listed_group`)."""
    role_keys = frozenset(role_keys)
    open_role_keys = frozenset(open_role_keys)
    confirmer = Confirmer(five_tuple=five_tuple, slots=slots, complete_reads=True)
    confirmed = [
        member
        for dcid, arcs in arcs_by_dcid.items()
        if (member := confirmer.confirm(dcid, arcs).member) is not None
    ]
    election = elect(
        confirmed, readings=readings, role_keys=role_keys, open_role_keys=open_role_keys
    )
    members = sorted_members(confirmed, election.members)
    root_confirmed = antichain_proven_complete(
        members, slots=slots, readings=readings, role_keys=election.role_keys
    ) and root_covers_bound_keys(confirmed, slots=slots, role_keys=role_keys)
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
    check_role_agreement(five_tuple, members)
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


@dataclass
class Confirmer:
    """Confirm the candidates of one walk (`confirm_member`), recording each candidate a
    read finds conflicted (`Confirmation.conflict`) with the union, over its conflicted
    reads, of the constraint keys and observation properties they name. A batch read drops
    an arc whole and never adds a value, so the union has what the fullest read names, and
    a read that dropped some keys cannot make a candidate look root-keyed. `complete_reads`
    says every read has each candidate's arcs whole (`group_of_arcs`), so an empty
    `observationProperties` arc shows the candidate declares the subject alone.

    A conflict a batch read alone showed rests on arcs that read may have dropped, so before
    a conflict refuses the walk, `read_alone` settles it from a trusted read: the reader's
    complete read (`arcs_complete`), or a read of it alone through `reads`."""

    five_tuple: FiveTuple
    slots: Mapping[str, SlotBinding]
    complete_reads: bool = False
    reads: SingleReads | None = None
    """The walk's reads alone. Without it the confirmer sends none, and a conflict no
    trusted read showed is left past the budget."""
    arcs_complete: Callable[[str], bool] = arcs_unproven
    conflicts: dict[str, Conflict] = field(default_factory=dict)
    role_reads: int = 0
    """The root-keyed conflicts `_read_conflict_roles` needed to read alone
    (`MemberGroup.conflict_role_reads`)."""
    refusal_budget: int = field(default_factory=lambda: CONFLICT_PROBE_BUDGET)
    """The reads alone `settle` may still send to settle a conflict that would refuse the
    walk (`_CONFLICT_PROBE_BUDGET`)."""

    def confirm(
        self, dcid: str, arcs: Mapping[str, tuple[str, ...]], *, trust_type_of: bool = False
    ) -> Confirmation:
        confirmation = confirm_member(
            dcid, arcs, five_tuple=self.five_tuple, slots=self.slots, trust_type_of=trust_type_of
        )
        if confirmation.conflict is not None:
            keys = frozenset(arcs.get("constraintProperties", ()))
            recorded = self.conflicts.get(dcid)
            if recorded is None:
                recorded = self.conflicts[dcid] = Conflict(confirmation.conflict, keys)
            else:
                recorded.keys |= keys
                # A read that shows a firm conflict settles one that rested on a value the
                # graph could not resolve.
                if (
                    recorded.error.rests_on_unresolved_value
                    and not confirmation.conflict.rests_on_unresolved_value
                ):
                    recorded.error = confirmation.conflict
            recorded.note_roles(arcs, trusted=self.complete_reads)
        return confirmation

    def root_keyed(self) -> list[str]:
        """The recorded conflicts whose constraint keys all sit in the `value`-bound slot
        keys, so each may be the root or a same-keyset twin of it (`possible_root_twins`)."""
        bound_keys = value_bound_keys(self.slots)
        return [dcid for dcid, conflict in self.conflicts.items() if conflict.keys <= bound_keys]

    def trusted(self, dcid: str) -> bool:
        """Whether a trusted read showed the conflict of `dcid` (`Conflict.trusted`)."""
        return self.complete_reads or self.conflicts[dcid].trusted or self.arcs_complete(dcid)

    def read_alone(self, dcids: Sequence[str], *, budget: int) -> int:
        """Settle each conflict of `dcids` from a trusted read, and return how many needed a
        read alone, those past `budget` included.

        A conflict with a complete read is settled from that read. One read alone
        earlier in the walk is settled from that read, and up to `budget` others are read
        alone now, 8 at a time (`read_alone`). The read confirms the candidate again with
        its `typeOf` trusted, as `read_root_twins` does: one whose read shows a `typeOf`
        without `StatisticalVariable`, or no conflict and no member, is no conflict and drops
        out. One whose read does not find any node, or a member, contradicts the read that showed the
        conflict and is marked `contradicted`. One past the budget rests on its batch reads:
        it is marked `unread` and noted in `SingleReads.budget_left`."""
        reads = self.reads
        pending: list[str] = []
        for dcid in dcids:
            if self.trusted(dcid):
                self.conflicts[dcid].trusted = True
            else:
                pending.append(dcid)
        unread = [dcid for dcid in pending if reads is None or dcid not in reads.arcs]
        if reads is not None:
            read_alone(reads, unread[:budget], properties=reads.properties)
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
                if _type_of_names_a_non_stat_var(arcs)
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
    ) -> Settlement:
        """Classify the recorded conflicts once, after the final election, in `order` (the
        walk's candidate order).

        Every conflict blocks when no root is confirmed. Under a confirmed root, a root-keyed
        conflict (`root_keyed`) blocks unless a trusted read showed its roles and the
        election over `confirmed` under `bound_role_keys` and `open_role_keys` is the same
        with it as without it, read as a member with the bound values
        (`Conflict.moves_election`). One whose roles place no key the election reads so
        drops out.

        When the group is `proven_complete`, raise `MultiValuedConstraint` for the first
        blocking conflict a later read cannot change, a settled refusal. A refusal rests on
        a trusted read, so first each blocking conflict no trusted read showed is settled by
        one (`read_alone`, under `refusal_budget`), and the conflicts are classified again.
        Some cases leave a later read room, and none of them raises: without a confirmed
        root, `root_rereadable` says a later read may confirm one, and the group's
        undismissed candidates already have it, and a blocking conflict whose read alone
        contradicted the read that showed it, or that a budget left unread
        (`Conflict.left_undismissed`), joins the undismissed candidates. A truncated
        unproven group stands as it is, and the full read meets the conflict again.

        Under a confirmed root, return the other conflicts, which the root dominates: those
        whose declared roles the elected role class covers (`role_class_covers` against the
        final election's `role_keys`) as `multi_valued`, and those resting on an unresolved
        value whose roles the class covers or no read showed as `unresolved`. Under either,
        return the blocking conflicts `Conflict.left_undismissed` names as `undismissed`."""
        position = {dcid: index for index, dcid in enumerate(order)}
        election = Election(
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
            while untrusted := [dcid for dcid in firm() if not self.trusted(dcid)]:
                needed = self.read_alone(untrusted, budget=self.refusal_budget)
                self.refusal_budget = max(0, self.refusal_budget - needed)
            if refusing := firm():
                error = self.conflicts[refusing[0]].error
                error.conflict_role_reads = self.role_reads
                raise error
        undismissed = tuple(
            dcid for dcid in blocking() if proven_complete and self.conflicts[dcid].left_undismissed
        )
        if not root_confirmed:
            return Settlement(undismissed=undismissed)
        root_keyed = frozenset(self.root_keyed())
        dominated = {dcid: self.conflicts[dcid] for dcid in recorded() if dcid not in root_keyed}
        return Settlement(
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


def _read_conflict_roles(confirmer: Confirmer) -> None:
    """Show the roles of each root-keyed conflict (`Confirmer.root_keyed`) no trusted read
    has shown, so `Confirmer.settle` can tell whether the election would read it. A batch
    read can drop the `observationProperties` arc, which leaves the roles unknown. Each is
    settled from a trusted read (`Confirmer.read_alone`) under `ROLE_PROBE_BUDGET`, and the
    walk goes on past one the budget leaves unread to settle later ones from a read it
    already has. Records in `Confirmer.role_reads` how many needed a read alone, those
    past the budget included."""
    unknown = [dcid for dcid in confirmer.root_keyed() if not confirmer.conflicts[dcid].roles_known]
    confirmer.role_reads += confirmer.read_alone(unknown, budget=ROLE_PROBE_BUDGET)


def enumerate_resolved(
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
    unresolved-denominator ask reads through `ProvisionalDenominatorReader`, above the
    `DeadlineReader` that bounds every read by the window's deadline: `deadline` for
    the first page, then `full_read_deadline`, which defaults to `deadline`. A candidate
    `graph` reads in full (`CompleteArcReads`) and rejects for an absent arc is a non-member
    without a re-read."""
    if full_read_deadline is None:
        full_read_deadline = deadline
    arcs_complete = graph.arcs_complete if isinstance(graph, CompleteArcReads) else arcs_unproven
    window = Window(cap=candidate_cap, deadline=deadline)
    if deadline is not None or full_read_deadline is not None:
        graph = DeadlineReader(graph, window)
    provisional = ProvisionalDenominatorReader(graph) if five_tuple.denominator_unresolved else None
    if provisional is not None:
        graph = provisional
    try:
        page = reverse_query(graph, five_tuple, slots=slots, max_results=candidate_cap)
        window.considered = len(page.dcids)
        if subject_ceiling is None or not page.truncated:
            group = _confirm_group(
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
        else:
            group = _read_whole_set(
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
    except DeadlineCrossed as exc:
        raise MemberReadDeadline(
            five_tuple=five_tuple,
            candidates_considered=window.considered,
            candidate_cap=window.cap,
        ) from exc.__cause__
    if provisional is None:
        return group
    return replace(group, members=provisional.naming_denominators(group.members))


def _read_whole_set(
    five_tuple: FiveTuple,
    page: Sequence[str],
    *,
    window: Window,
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
    """Settle a truncated first page, read at `candidate_cap`. Confirm it when it may have a root that proves it
    complete, and otherwise read the whole filtered set up to `subject_ceiling` and
    confirm that.

    The first page's batch read serves both confirmations, so the full read reads only
    the arcs of subjects past the page. A page settles only under a confirmed root, a
    member whose constraint keys are exactly the `value`-bound slot keys. A read can only
    drop an arc, so a candidate whose read names a constraint outside those
    keys is no root, and a page with only such candidates goes straight to the full
    read, as does a binding no root can prove complete (`root_can_prove_complete`). The
    full read runs under `full_read_deadline`."""
    properties = candidate_properties(slots)
    page_arcs = graph.node_arcs_many(page, properties=properties)
    if extra_candidates or page_may_hold_root(page_arcs, slots=slots, readings=readings):
        # A root past the page can dominate the members listed on the page, so a cap or role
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
    whole = reverse_query(graph, five_tuple, slots=slots, max_results=subject_ceiling)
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
    prior_arcs: Mapping[str, dict[str, tuple[str, ...]] | None] = EMPTY_ARCS,
    open_role_keys: frozenset[str] = frozenset(),
    arcs_complete: Callable[[str], bool],
) -> MemberGroup:
    """Confirm walked and caller-supplied candidates, reduce survivors, and enforce
    `member_cap` on the antichain result. The reverse-query page is capped at
    `candidate_cap`. Supplied candidates use a separate probe budget. A walked
    candidate in `prior_arcs` uses that batch read.
    `truncated` and `candidate_cap` pass through unchanged. Completeness is computed
    from the final antichain. Drop candidates with a present, non-`StatVar` `typeOf`.
    Missing `typeOf` is inconclusive, so winners receive a trusted re-read.
    A candidate rejected for an absent arc is re-read (`_reconcile_absence_rejected`)
    unless `arcs_complete` says its read has every arc, which makes it a non-member.
    Under a confirmed root, a possible root twin whose trusted read has no definition
    arc, and which no read showed one, is settled out (`MemberGroup.stub_candidates`).
    Every read confirms through one `Confirmer`, which records each candidate whose
    constraint arc includes two or more values. Such a candidate joins no member list,
    absence suspect or re-read, and `Confirmer.settle` classifies the recorded ones after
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
    (`root_covers_bound_keys`), so that no member past the page changes which open keys
    join.
    A confirmed member that reads subject-only and fails a flow role key is re-read first
    (`_reconcile_role_rejected`),
    since a batch read can drop its `observationProperties` arc. After the trusted re-read
    of the winners, `settle_role_absence` reads alone each member whose role class still
    rests on that arc reading empty.
    """
    deduped_extra = tuple(
        dcid for dcid in dict.fromkeys(extra_candidates) if dcid not in candidate_dcids
    )
    properties = candidate_properties(slots)
    graph = single_reads = SingleReads(graph, properties=properties)
    arcs_by_dcid = {dcid: prior_arcs[dcid] for dcid in candidate_dcids if dcid in prior_arcs}
    single_reads.note(arcs_by_dcid, probed=True)
    unread = [dcid for dcid in candidate_dcids if dcid not in arcs_by_dcid]
    if unread or not prior_arcs:
        arcs_by_dcid.update(graph.node_arcs_many(unread, properties=properties))
    if deduped_extra:
        arcs_by_dcid.update(
            graph.node_arcs_many(
                deduped_extra,
                properties=properties,
                individual_probe_budget=EXTRA_CANDIDATE_PROBE_BUDGET,
            )
        )
    all_dcids = tuple(candidate_dcids) + deduped_extra
    arcs_by_dcid, inconsistent_candidates = _reconcile_filter_covered(
        five_tuple, candidate_dcids, arcs_by_dcid, slots=slots, properties=properties, graph=graph
    )
    confirmer = Confirmer(
        five_tuple=five_tuple, slots=slots, reads=single_reads, arcs_complete=arcs_complete
    )
    consistent: list[Member] = []
    absence_suspects: list[str] = []
    for dcid in all_dcids:
        arcs = arcs_by_dcid.get(dcid)
        if arcs is None:
            # `_reconcile_filter_covered` re-probed empty reads. A remaining `None`
            # is already recorded as inconsistent, so skip it as a member candidate.
            continue
        if _type_of_names_a_non_stat_var(arcs):
            continue
        confirmation = confirmer.confirm(dcid, arcs)
        if confirmation.member is not None:
            consistent.append(confirmation.member)
        elif confirmation.absence_rejected and not arcs_complete(dcid):
            absence_suspects.append(dcid)
    recovered, unresolved_suspects = _reconcile_absence_rejected(
        root_shaped_first(absence_suspects, arcs_by_dcid=arcs_by_dcid, slots=slots),
        confirmer=confirmer,
        properties=properties,
        graph=graph,
    )
    consistent.extend(recovered)
    consistent = _reconcile_role_rejected(
        consistent,
        role_keys=elect(
            consistent, readings=readings, role_keys=role_keys, open_role_keys=open_role_keys
        ).role_keys,
        confirmer=confirmer,
        properties=properties,
        graph=graph,
    )
    inconsistent_candidates = inconsistent_candidates + unresolved_suspects
    _, confirmed, unverified = reverify_antichain(
        consistent,
        confirmer=confirmer,
        graph=single_reads,
        properties=properties,
        readings=readings,
        role_keys=role_keys,
        open_role_keys=open_role_keys,
    )
    confirmed, role_unsettled = settle_role_absence(
        confirmed,
        single_reads=single_reads,
        confirmer=confirmer,
        readings=readings,
        role_keys=role_keys,
        open_role_keys=open_role_keys,
    )
    election = elect(
        confirmed, readings=readings, role_keys=role_keys, open_role_keys=open_role_keys
    )
    members = sorted_members(confirmed, election.members)
    unresolved = inconsistent_candidates + unverified + role_unsettled
    root_confirmed = antichain_proven_complete(
        members, slots=slots, readings=readings, role_keys=election.role_keys
    ) and root_covers_bound_keys(confirmed, slots=slots, role_keys=role_keys)
    undismissed = unresolved
    stubs: tuple[str, ...] = ()
    if root_confirmed:
        twins = possible_root_twins(
            unresolved, arcs_by_dcid=arcs_by_dcid, consistent=consistent, slots=slots
        )
        read_twins, undismissed, stubs = read_root_twins(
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
    election = elect(
        confirmed, readings=readings, role_keys=role_keys, open_role_keys=open_role_keys
    )
    members = sorted_members(confirmed, election.members)
    family = election.family
    proven_complete = not truncated or (
        root_confirmed
        and open_role_keys <= election.role_keys
        and root_elects_role_class(members, slots=slots, role_keys=election.role_keys)
    )

    def rereadable(dcid: str) -> bool:
        return is_rereadable(dcid, single_reads=single_reads, arcs_complete=arcs_complete)

    root_rereadable = not root_confirmed and may_confirm_root(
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
        check_role_agreement(five_tuple, members)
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


def read_root_twins(
    twins: Sequence[str],
    *,
    walked: frozenset[str],
    arcs_by_dcid: Mapping[str, Mapping[str, tuple[str, ...]] | None],
    arcs_complete: Callable[[str], bool],
    confirmer: Confirmer,
    graph: SingleReads,
) -> tuple[tuple[Member, ...], tuple[str, ...], tuple[str, ...]]:
    """Settle each twin from a trusted read, reading alone at most `TWIN_PROBE_BUDGET` of
    those that have none, 8 at a time (`read_alone`).

    A read is trusted when it is a single-dcid read (`SingleReads.arcs`), a read with no
    probe budget that did not find any node (`SingleReads.absent`), or a read that `arcs_complete` records
    whole. A twin whose trusted read includes none of `_FIVE_TUPLE_PROPERTIES`, or does not find a
    node, is settled as a stub (`MemberGroup.stub_candidates`), unless some read showed it a
    definition arc (`SingleReads.defined`), when it stays unsettled. A twin with no trusted
    read is read alone while the budget lasts, and stays unsettled on its batch read past it.

    From a single-dcid read that includes a definition arc, a confirmed member joins the group
    (a root twin survives beside the root, any other the root dominates), and a non-match is
    dismissed. A twin in `walked` is the exception when its read lacks a filter-covered arc:
    the reverse query proved that arc, so the read contradicts the index and settles nothing,
    as in `_reconcile_filter_covered`. Returns the confirmed members, the twins still
    unsettled, and the twins settled as stubs, each in `twins` order."""
    scalar_expected, slot_expected = filter_covered_expectations(
        confirmer.five_tuple, confirmer.slots
    )
    confirmed: list[Member] = []
    unsettled: list[str] = []
    stubs: list[str] = []

    def trusted_bare(dcid: str) -> bool:
        return dcid in graph.absent or (is_stub(arcs_by_dcid.get(dcid)) and arcs_complete(dcid))

    unread = [dcid for dcid in twins if dcid not in graph.arcs and not trusted_bare(dcid)]
    read_alone(graph, unread[:TWIN_PROBE_BUDGET], properties=graph.properties)
    for dcid in twins:
        arcs = graph.arcs.get(dcid)
        bare = is_stub(arcs) if dcid in graph.arcs else trusted_bare(dcid)
        if bare:
            # A bare read beside one that showed a definition arc settles nothing.
            (unsettled if dcid in graph.defined else stubs).append(dcid)
            continue
        if arcs is None:
            unsettled.append(dcid)
            continue
        if _type_of_names_a_non_stat_var(arcs):
            continue
        if dcid in walked and not matches_filter_covered(arcs, scalar_expected, slot_expected):
            unsettled.append(dcid)
            continue
        member = confirmer.confirm(dcid, arcs, trust_type_of=True).member
        if member is not None:
            confirmed.append(member)
    return tuple(confirmed), tuple(unsettled), tuple(stubs)


def _reconcile_filter_covered(
    five_tuple: FiveTuple,
    candidate_dcids: Sequence[str],
    arcs_by_dcid: Mapping[str, Mapping[str, tuple[str, ...]] | None],
    *,
    slots: Mapping[str, SlotBinding],
    properties: Sequence[str],
    graph: SingleReads,
) -> tuple[Mapping[str, Mapping[str, tuple[str, ...]] | None], tuple[str, ...]]:
    """Check that walked candidates' forward reads retain the facts established by
    `reverse_query` filters. Batch reads can drop arcs, so probe up to `REPROBE_BUDGET`
    contradictions in one batch and read each the batch leaves uncertain alone
    (`read_alone`). Persistent mismatches are returned as inconsistent, distinct from
    ordinary non-matches.

    Reconcile only walked candidates. Caller-supplied extras lack reverse-filter
    evidence and use ordinary membership checks."""
    scalar_expected, slot_expected = filter_covered_expectations(five_tuple, slots)
    suspects = root_shaped_first(
        [
            dcid
            for dcid in candidate_dcids
            if (arcs := arcs_by_dcid.get(dcid)) is None
            or not matches_filter_covered(arcs, scalar_expected, slot_expected)
        ],
        arcs_by_dcid=arcs_by_dcid,
        slots=slots,
    )
    if not suspects:
        return arcs_by_dcid, ()

    def settles(arcs: Mapping[str, tuple[str, ...]] | None) -> bool:
        return arcs is not None and matches_filter_covered(arcs, scalar_expected, slot_expected)

    budgeted = suspects[:REPROBE_BUDGET]
    reconciled = dict(arcs_by_dcid)
    inconsistent: list[str] = []
    reprobed_by_dcid = dict(graph.node_arcs_many(budgeted, properties=properties))
    if len(budgeted) > 1:
        uncertain = [dcid for dcid in budgeted if not settles(reprobed_by_dcid.get(dcid))]
        reprobed_by_dcid.update(read_alone(graph, uncertain, properties=properties))
    for dcid in budgeted:
        reprobed = reprobed_by_dcid.get(dcid)
        if settles(reprobed):
            reconciled[dcid] = reprobed
        else:
            inconsistent.append(dcid)
    past_budget = suspects[REPROBE_BUDGET:]
    graph.budget_left.update(past_budget)
    inconsistent.extend(past_budget)
    return reconciled, tuple(inconsistent)


def _reconcile_absence_rejected(
    suspects: Sequence[str],
    *,
    confirmer: Confirmer,
    properties: Sequence[str],
    graph: SingleReads,
) -> tuple[tuple[Member, ...], tuple[str, ...]]:
    """Re-probe candidates rejected because a required arc was absent. Batch reads may
    drop arcs. Probe up to `REPROBE_BUDGET` together, then read each still rejected for an
    absent arc alone (`read_alone`). Trusted absence is an ordinary non-match. Unprobed
    excess is inconsistent and noted in `SingleReads.budget_left`. Return recovered members
    and inconsistent ids."""
    budgeted = suspects[:REPROBE_BUDGET]
    inconsistent = tuple(suspects[REPROBE_BUDGET:])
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
        for dcid, arcs in read_alone(graph, uncertain, properties=properties).items():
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
    confirmer: Confirmer,
    properties: Sequence[str],
    graph: MemberArcReader,
) -> list[Member]:
    """Re-read confirmed members that role coverage would drop only because their
    `observationProperties` arc read empty.

    A batch read can drop the arc, and the member then reads subject-only and fails a
    flow role key. A present role cannot be fabricated, so a member that reads
    role-bearing is trusted. Suspects exist only when some member covers `role_keys`,
    since otherwise coverage drops nothing. One batch read covers every suspect, whatever
    their number: an empty arc is the ordinary state of a subject-only `StatVar`, so this read
    recovers an arc the first batch dropped. A suspect whose arc reads empty a second time
    stands as subject-only until `settle_role_absence` reads it alone, and one that
    fails confirmation leaves the members. Return the members with each re-read one
    replaced."""
    members = list(consistent)
    if OBSERVATION_ABOUT in role_keys or not any(
        covers_role_keys(member.declared_roles, role_keys) for member in members
    ):
        return members
    suspects = [
        member.stat_var
        for member in members
        if member.declared_roles == (OBSERVATION_ABOUT,)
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


def settle_role_absence(
    confirmed: Sequence[Member],
    *,
    single_reads: SingleReads,
    confirmer: Confirmer,
    readings: Mapping[str, AbsentReading],
    role_keys: frozenset[str],
    open_role_keys: frozenset[str],
) -> tuple[tuple[Member, ...], tuple[str, ...]]:
    """Read alone each member whose role class rests on an empty `observationProperties` arc
    (`role_absence_suspects`), settling one at a time and electing again after each.

    A batch read can drop the arc on every read, so a member that declares a role reads
    subject-only, and the election places it in the wrong class. A member read alone
    earlier in the walk is settled from that read. Others are read now: when the next
    suspect has no read, the walk reads it alone together with the suspects after it that
    have none, 8 at a time (`read_alone`), so a later election that still suspects one
    settles it from that read. `ROLE_PROBE_BUDGET` is charged for each read a suspect then
    uses, and reserves room for reads that are still suspects. A read a re-election clears
    before any suspect uses it is not charged, and the pass sends at most 8 such reads past
    the budget. One that reads no node, like a winner `reverify_antichain` sees vanish, is
    unsettled, and so is every suspect with no read once the budget is spent, which rests on
    its batch reads. An unsettled member leaves the members, so the caller reports it among
    the candidates it could not dismiss. Returns the members with each read one replaced, and
    the unsettled dcids."""
    by_dcid = {member.stat_var: member for member in confirmed}
    settled: set[str] = set()
    unsettled: list[str] = []
    budget = ROLE_PROBE_BUDGET
    sendable = ROLE_PROBE_BUDGET + SINGLE_READ_CONCURRENCY
    # Read by this pass and not yet used by a suspect, so not yet charged.
    ahead: set[str] = set()
    while suspects := [
        dcid
        for dcid in role_absence_suspects(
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
                budget - len(ahead.intersection(suspects)), sendable, SINGLE_READ_CONCURRENCY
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
            read_alone(single_reads, batch, properties=single_reads.properties)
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


def role_absence_suspects(
    members: Sequence[Member],
    *,
    readings: Mapping[str, AbsentReading],
    role_keys: frozenset[str],
    open_role_keys: frozenset[str],
) -> list[str]:
    """Return the subject-only members whose place in the election would change if their
    `observationProperties` arc had a role, fewest constraint keys first.

    They are the suspects of the election under `role_keys` and `open_role_keys`
    (`election_suspects`). When an open key joined, the suspects of the election under
    `role_keys` alone are suspects too, since the members that election reads decide which
    open keys join (`electing_role_keys`)."""
    election = elect(members, readings=readings, role_keys=role_keys, open_role_keys=open_role_keys)
    suspects = election_suspects(members, election, readings=readings)
    if election.role_keys != role_keys:
        bound = elect(members, readings=readings, role_keys=role_keys)
        suspects += election_suspects(members, bound, readings=readings)
        suspects = list({member.stat_var: member for member in suspects}.values())
    return [
        member.stat_var for member in sorted(suspects, key=lambda member: len(member.constraints))
    ]


def _confirm_absence_suspect(
    dcid: str,
    arcs: Mapping[str, tuple[str, ...]] | None,
    *,
    confirmer: Confirmer,
) -> Confirmation:
    """Confirm a re-probed absence suspect. `reverify_antichain` alone trusts `typeOf`.
    This read may still be batched and drop the arc."""
    if arcs is None:
        return Confirmation(None, absence_rejected=True)
    return confirmer.confirm(dcid, arcs)


def reverify_antichain(
    consistent: Sequence[Member],
    *,
    confirmer: Confirmer,
    graph: SingleReads,
    properties: Sequence[str],
    readings: Mapping[str, AbsentReading],
    role_keys: frozenset[str] = frozenset(),
    open_role_keys: frozenset[str] = frozenset(),
) -> tuple[tuple[Member, ...], tuple[Member, ...], tuple[str, ...]]:
    """Re-read antichain winners' constraints, roles, and `typeOf`, then recompute the
    reduction when their data changes. Batch reads may drop these unfiltered arcs,
    so suspicious winners get a single-dcid fallback, a round's fallbacks read together
    (`read_alone`). `REPROBE_BUDGET` caps fallbacks, and excess winners are reported as
    inconsistent and noted in `SingleReads.budget_left`. A winner whose re-read
    includes a conflict (`Confirmation.conflict`) leaves the antichain without a fallback.

    Re-reading only winners suffices: a dropped arc can create a wrongful winner,
    which a trusted read removes or replaces. Each round settles at least one
    dcid or leaves the antichain unchanged. A trusted missing `StatisticalVariable`
    raises `NotAStatisticalVariable`.

    Returns the antichain, every `consistent` member the re-reads kept, and the
    inconsistent dcids."""
    by_dcid = {member.stat_var: member for member in consistent}
    settled: set[str] = set()
    inconsistent: list[str] = []
    fallback_budget = REPROBE_BUDGET
    antichain = minimal_antichain(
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
        first_reads: dict[str, Confirmation | None] = {}
        fallbacks: list[str] = []
        left: set[str] = set()
        for member in pending:
            arcs = reread_by_dcid.get(member.stat_var)
            confirmation: Confirmation | None = None
            needs_fallback = (
                arcs is None
                or _constraint_set_shrank(arcs, member)
                or _role_signature_changed(arcs, member)
                or _type_of_dropped(arcs)
            )
            if not needs_fallback:
                confirmation = confirmer.confirm(member.stat_var, arcs)
                if confirmation.conflict is not None:
                    # `Confirmer.settle` decides it, so it is no inconsistency.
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
        alone = read_alone(graph, fallbacks, properties=properties)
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
        antichain = minimal_antichain(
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
        roles = declared_roles(member.stat_var, arcs.get("observationProperties", ()))
    except DegenerateObservationProperties:
        return True
    return roles != member.declared_roles


def _type_of_dropped(arcs: Mapping[str, tuple[str, ...]]) -> bool:
    """Return whether `typeOf` omits `StatisticalVariable`. A batch result needs a
    trusted single-dcid read before it can exclude a winner."""
    return STATISTICAL_VARIABLE not in arcs.get("typeOf", ())


def _type_of_names_a_non_stat_var(arcs: Mapping[str, tuple[str, ...]]) -> bool:
    """Return whether a present `typeOf` excludes `StatisticalVariable`. Missing
    `typeOf` is inconclusive because a batch read may drop the arc. A present
    value list is treated as complete by `node_arcs_many`."""
    type_of = arcs.get("typeOf", ())
    return bool(type_of) and STATISTICAL_VARIABLE not in type_of
