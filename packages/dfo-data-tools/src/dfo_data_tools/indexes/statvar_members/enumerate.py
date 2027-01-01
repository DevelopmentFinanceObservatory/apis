"""Enumerate `StatVar` members, confirm graph reads and reduce to the minimal antichain.

A batch read can drop an arc, so no rejection or antichain winner is trusted before a re-read.
`elect_role_class` is shared with `code_index.views.members`.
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
"""The most suspects one reconciliation pass probes. Unprobed excess is reported as inconsistent."""

TWIN_PROBE_BUDGET = 64
"""The most possible root twins read alone under a confirmed root. Twins past it stay undismissed.
"""

ROLE_PROBE_BUDGET = 128
"""The most members, and separately the most conflicts, read alone to settle roles. Bounded to fit
Search's deadline.
"""

CONFLICT_PROBE_BUDGET = 128
"""The most blocking conflicts read alone before a walk refuses, so a refusal rests on a trusted
read.
"""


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

    `role_keys` are those the ask binds entities under, `open_role_keys` the flow axes it asks every
    member of. Constraints absent from `readings` default to `aggregate`. With `subject_ceiling`, a
    first page truncated without proof is replaced by the whole filtered set. `deadline` is an
    absolute `time.monotonic()` value.

    Raises:
        MemberReadDeadline, MemberQueryUnanchored, MemberEnumerationTooLarge, MemberRoleDisagreement,
        MultiValuedConstraint, NotAStatisticalVariable.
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
    """The group `enumerate_members` would resolve from `arcs_by_dcid`, with no graph read.

    The arcs are trusted, so the caller vouches that they cover every `StatVar` the walk could
    admit.
    """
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
    """Confirms one walk's candidates and records conflicts, uniting the keys each conflicted read
    names, since a batch read drops an arc whole. `complete_reads` says every read has each
    candidate's arcs whole.
    """

    five_tuple: FiveTuple
    slots: Mapping[str, SlotBinding]
    complete_reads: bool = False
    reads: SingleReads | None = None
    """Without it no reads alone are sent."""
    arcs_complete: Callable[[str], bool] = arcs_unproven
    conflicts: dict[str, Conflict] = field(default_factory=dict)
    role_reads: int = 0
    refusal_budget: int = field(default_factory=lambda: CONFLICT_PROBE_BUDGET)
    """What `settle` may still spend on reads alone."""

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
                # A firm conflict settles one that rested on an unresolved value.
                if (
                    recorded.error.rests_on_unresolved_value
                    and not confirmation.conflict.rests_on_unresolved_value
                ):
                    recorded.error = confirmation.conflict
            recorded.note_roles(arcs, trusted=self.complete_reads)
        return confirmation

    def root_keyed(self) -> list[str]:
        bound_keys = value_bound_keys(self.slots)
        return [dcid for dcid, conflict in self.conflicts.items() if conflict.keys <= bound_keys]

    def trusted(self, dcid: str) -> bool:
        return self.complete_reads or self.conflicts[dcid].trusted or self.arcs_complete(dcid)

    def read_alone(self, dcids: Sequence[str], *, budget: int) -> int:
        """Settle conflicts from trusted reads, reading up to `budget` alone, and return how many
        needed one.

        A conflict the read does not reproduce drops out or is marked `contradicted`; one past the
        budget is `unread`.
        """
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
        """Classify the recorded conflicts once, after the final election.

        Raises `MultiValuedConstraint` only when the group is proven complete, on a blocking
        conflict a trusted read showed and no later read can change.
        """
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
            # Each pass settles or budgets out every conflict it takes, so the loop ends.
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
    """A batch read can drop `observationProperties`, so read conflicted roots' roles from a trusted
    read before `settle` needs them.
    """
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
    """`_confirm_group` over the first page, then, under `subject_ceiling`, over the whole set when
    that page truncates without proof.
    """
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
    """Settle a truncated first page, going to the full read unless a root may prove it complete.

    A read can only drop an arc, so a candidate naming a constraint outside the `value`-bound keys
    is no root.
    """
    properties = candidate_properties(slots)
    page_arcs = graph.node_arcs_many(page, properties=properties)
    if extra_candidates or page_may_hold_root(page_arcs, slots=slots, readings=readings):
        # A root past the page can dominate its members, so a refusal of the page alone defers.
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
    """Confirm candidates, reduce survivors and enforce `member_cap` on the antichain.

    A missing `typeOf` or absent arc is inconclusive until a trusted re-read, unless
    `arcs_complete`. Role keys are resolved per election, so a twin found late or settled out
    changes which open keys join. Extras skip filter reconciliation.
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
            # Already recorded as inconsistent by the re-probe.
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
    # A root a later read confirms would dominate the members, so their count refuses nothing yet.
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
    """Settle each possible root twin from a trusted read, up to `TWIN_PROBE_BUDGET` reads alone.

    A twin with no definition arc is a stub, unless an earlier read showed one. A walked twin whose
    read lacks a filter-covered arc contradicts the index and settles nothing. Returns members,
    unsettled and stubs.
    """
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
    """Re-probes walked candidates whose forward reads lack what the reverse filters proved.
    Persistent mismatches are inconsistent, not ordinary non-matches.
    """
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
    """Re-probe candidates rejected for an absent arc, which a batch read may have dropped. Returns
    recovered members and inconsistent ids.
    """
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
    """Re-read confirmed members that role coverage would drop only because `observationProperties`
    read empty.
    """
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
    """Read alone each member whose role class rests on an empty `observationProperties` arc,
    electing again after each.

    A batch read can drop that arc every time. Unsettled members are removed and returned so the
    caller reports them as undismissed.
    """
    by_dcid = {member.stat_var: member for member in confirmed}
    settled: set[str] = set()
    unsettled: list[str] = []
    budget = ROLE_PROBE_BUDGET
    sendable = ROLE_PROBE_BUDGET + SINGLE_READ_CONCURRENCY
    # Not yet used by a suspect, so not yet charged.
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
    """Subject-only members whose election place would change if they had a role, fewest constraint
    keys first.
    """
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
    """Re-read the winners' constraints, roles and `typeOf`, reducing again when they change.

    Only winners need it: a dropped arc can make a wrongful winner, which the re-read removes or
    replaces.
    Raises `NotAStatisticalVariable`.
    """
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
    return not set(member.constraints) <= set(arcs.get("constraintProperties", ()))


def _role_signature_changed(arcs: Mapping[str, tuple[str, ...]], member: Member) -> bool:
    """A degenerate batch read also counts as suspicious."""
    try:
        roles = declared_roles(member.stat_var, arcs.get("observationProperties", ()))
    except DegenerateObservationProperties:
        return True
    return roles != member.declared_roles


def _type_of_dropped(arcs: Mapping[str, tuple[str, ...]]) -> bool:
    return STATISTICAL_VARIABLE not in arcs.get("typeOf", ())


def _type_of_names_a_non_stat_var(arcs: Mapping[str, tuple[str, ...]]) -> bool:
    """A missing `typeOf` is inconclusive; a present list is complete."""
    type_of = arcs.get("typeOf", ())
    return bool(type_of) and STATISTICAL_VARIABLE not in type_of
