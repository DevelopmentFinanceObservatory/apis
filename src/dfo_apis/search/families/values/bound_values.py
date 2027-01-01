"""Bound-value and measure-family logic for the Search resolvers.

Elections read a `FamilyQuery` through the code index as the Datasets mint does, so both serve the
same rows. Recall arcs are read only for a population the index does not decide. A binding with no
property, no values or another kind than `value` or `set` names nothing.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import (
    Callable,
    Collection,
    Hashable,
    Iterable,
    Mapping,
    Sequence,
)
from collections.abc import Set as AbstractSet
from concurrent.futures import Future
from dataclasses import dataclass, replace
from functools import cached_property
from types import MappingProxyType
from typing import TYPE_CHECKING

from dfo_apis.search.families.series.code_reads import carried_values, reads_code
from dfo_apis.search.families.series.facts import (
    read_five_tuple,
    read_name,
    read_slot_taxonomy,
)
from dfo_apis.search.families.series.member_facts import (
    ArcsMemberFacts,
    IndexMemberFacts,
    MemberFacts,
)
from dfo_apis.search.families.shape import (
    ShapeDraft,
    is_role_bearing,
)
from dfo_apis.search.families.values.group_ids import group_shape_id
from dfo_apis.search.families.values.measure_election import (
    family_served,
    identity_query,
    part_datasets,
    walk_key,
)
from dfo_apis.search.families.values.measure_families import (
    MEASURE_AXIS_DRAFT_FIELDS,
    as_member_five_tuple,
    index_carries_shape,
    log_refused_election,
    resolved_family,
    shape_datasets,
    shape_five_tuple,
)
from dfo_apis.search.families.values.walked_members import (
    ROLE_CLASS_WALK_BUDGET_S,
    WALK_FAILED,
    WALK_FOUND_NONE,
    FailedWalkRead,
    HeldMembers,
    HeldRefusal,
    MembershipAuthority,
    MembershipResolution,
    ResubmitWalk,
    WalkedFamily,
    WalkedMembers,
    elected_ratio_class,
    exact_member_facts,
    held_family_memo_var,
    held_keys,
    held_lock,
    index_lists,
    index_member_rows,
    joined,
    log_failed_walk,
    matches_query_slots,
    part_member_rows,
    phrases_within,
    reads_fewer,
    recall_election,
    recall_role_class,
    recall_role_election,
    shared_held_members,
    spans_ratio_twins,
    tables_hold_five_tuple,
    walked_family_label,
    walked_label,
)
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
    IdentityShapeSchema,
)
from dfo_apis.search.runtime.degraded_reads import note_lost_read
from dfo_apis.search.runtime.errors import (
    FamilyNotResolvableError,
    GraphInfraError,
    MembershipTooBroadError,
    RoleSignatureError,
)
from dfo_data_tools.datacommons.graph.errors import GraphDeadlineExceededError, GraphReadError
from dfo_data_tools.datacommons.graph.wire.arcs import parse_arcs
from dfo_data_tools.indexes.binding.catalogue import current_catalogue
from dfo_data_tools.indexes.binding.release import served_content_key
from dfo_data_tools.indexes.code_index.model.shared import get_index, per_index
from dfo_data_tools.indexes.code_index.views.members import (
    FamilyQuery,
    ProvenanceScope,
    SourceNotInFamily,
    absent_readings,
    index_decides,
    is_opt_in,
    listed_group,
)
from dfo_data_tools.indexes.code_index.views.ratio_twins import RatioClass
from dfo_data_tools.indexes.origin_catalogue.tables.families import FamilyKey
from dfo_data_tools.indexes.statvar_members.cache import (
    shared_enumerator,
)
from dfo_data_tools.indexes.statvar_members.enumerate import (
    group_of_arcs,
)
from dfo_data_tools.indexes.statvar_members.member_groups import (
    DegenerateObservationProperties as MemberDegenerateObservationProperties,
)
from dfo_data_tools.indexes.statvar_members.member_groups import (
    MemberEnumerationTooLarge,
    MemberRoleDisagreement,
    MultiValuedConstraint,
    NotAStatisticalVariable,
)
from dfo_data_tools.indexes.statvar_members.reverse import (
    MemberQueryUnanchored,
)
from dfo_data_tools.platform.runtime.lru_memo import LruMemo
from dfo_data_tools.platform.vocabulary.roles import (
    declared_role_for,
)

if TYPE_CHECKING:
    from dfo_apis.search.reading.matches.qualifier_match import QualifierMatch
    from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
    from dfo_data_tools.indexes.code_index.model.query import CodeIndex
    from dfo_data_tools.indexes.code_index.model.types import StatVarRow
    from dfo_data_tools.indexes.statvar_members.cache import MemberEnumerator
    from dfo_data_tools.indexes.statvar_members.member_groups import MemberGroup
    from dfo_data_tools.materialise.reads.graph import GraphReader


def served_members(identity: BaseIdentity) -> frozenset[str] | None:
    """The statistical variables a Datasets mint of `identity` serves, when the index decides them
    in memory as the mint does.

    `None` for a pinned identity, one the graph walk decides, and wherever the mint refuses. Raises
    the listed election's refusals.
    """
    if not isinstance(identity.shape, IdentityShapeSchema):
        return None
    index = get_index()
    query = identity_query(identity)
    try:
        family = resolved_family(index, query)
    except SourceNotInFamily:
        return None
    if family is not None:
        rows, about = family_served(family)
        if rows is None or about:
            return None
        return frozenset(row.dcid for row in rows)
    group = listed_group(index, query, member_cap=shared_enumerator().member_cap)
    if (
        group is None
        or not group.members
        or group.undismissed_candidates
        or (group.truncated and not group.proven_complete)
    ):
        return None
    return frozenset(member.stat_var for member in group.members)


def elects_within(identity: BaseIdentity, dcids: Collection[str]) -> bool:
    """False also for members the walk decides, which may include a `StatVar` outside `dcids`."""
    try:
        served = served_members(identity)
    except (
        MemberEnumerationTooLarge,
        MemberRoleDisagreement,
        MemberDegenerateObservationProperties,
    ):
        return False
    return served is not None and served <= set(dcids)


def shape_for_part(
    shape: ShapeDraft, scope: ProvenanceScope | None, index: CodeIndex | None = None
) -> ShapeDraft:
    """`shape` as a part under `scope` answers from it.

    It is stamped with the part's datasets and any named one, and its index taxonomy narrows to
    them. Slot keys stay the whole family's. A single named or opt-in dataset is named, so its
    identity is the one a part naming it mints.
    """
    index = index or get_index()
    datasets = part_datasets(shape, scope, index)
    named = None
    if len(datasets) == 1 and (
        (scope is not None and scope.named) or is_opt_in(index, datasets[0])
    ):
        (named,) = datasets
    stamped = replace(shape, datasets=datasets, named_dataset=named)
    if not shape.slot_taxonomy_index_sourced or datasets == shape_datasets(shape, index):
        return stamped
    member_facts, _index_sourced = five_tuple_member_facts(stamped)
    return replace(
        stamped,
        slot_taxonomy=read_slot_taxonomy(slot_keys=shape.slot_keys, member_facts=member_facts),
    )


PUBLISHED_FACTS_ENTRIES = 64
"""Selections kept per index. It bounds memory, some tens of MB at worst."""


@dataclass(frozen=True)
class _RowFacts:
    by_member: Mapping[str, IndexMemberFacts]

    @cached_property
    def values(self) -> Mapping[str, frozenset[str]]:
        return MappingProxyType(
            carried_values(facts.row.constraint_properties for facts in self.by_member.values())
        )


class _FamilyFacts:
    """Read-only mappings shared between threads. A duplicate build is harmless."""

    def __init__(self) -> None:
        # Keyed by the rows' id. The entry keeps the rows, so no other tuple takes the id.
        self._families: dict[int, tuple[tuple[StatVarRow, ...], _RowFacts]] = {}
        self._published: LruMemo[tuple[int, tuple[str, ...]], _RowFacts] = LruMemo(
            PUBLISHED_FACTS_ENTRIES
        )

    def of_family(self, rows: tuple[StatVarRow, ...]) -> _RowFacts:
        held = self._families.get(id(rows))
        if held is None:
            facts = MappingProxyType({row.dcid: IndexMemberFacts(row=row) for row in rows})
            held = self._families.setdefault(id(rows), (rows, _RowFacts(facts)))
        return held[1]

    def of_published(
        self,
        rows: tuple[StatVarRow, ...],
        datasets: tuple[str, ...],
        select: Callable[[], tuple[StatVarRow, ...]],
    ) -> _RowFacts:
        family = self.of_family(rows)
        key = (id(rows), datasets)
        found = self._published.get(key)
        if found is None:
            published = select()
            found = (
                family
                if len(published) == len(rows)
                else _RowFacts(
                    MappingProxyType({row.dcid: family.by_member[row.dcid] for row in published})
                )
            )
            self._published.put(key, found)
        return found


@per_index
def _family_facts(_index: CodeIndex) -> _FamilyFacts:
    return _FamilyFacts()


def _index_member_facts(
    shape: ShapeDraft, index: CodeIndex, datasets: tuple[str, ...] | None
) -> _RowFacts | None:
    rows = index_member_rows(shape, index)
    if not rows:
        return None
    facts = _family_facts(index)
    found = (
        facts.of_family(rows)
        if datasets is None
        else facts.of_published(rows, datasets, lambda: part_member_rows(shape, index))
    )
    return found if found.by_member else None


def five_tuple_member_facts(shape: ShapeDraft) -> tuple[Mapping[str, MemberFacts], bool]:
    """The rows of the shape's family its part may answer from, else its recall arcs, and whether
    index-sourced.

    The pre-bind readers use it. Before candidacy no datasets are stamped, so slot keys describe the
    whole family. Post-bind readers use `shape_member_facts`, which keeps one dataset.
    """
    if facts := _index_member_facts(shape, get_index(), shape.datasets):
        return facts.by_member, True
    return {sv: ArcsMemberFacts(arcs=a) for sv, a in shape_population_arcs(shape).items()}, False


def _five_tuple_values(shape: ShapeDraft) -> Mapping[str, AbstractSet[str]]:
    if facts := _index_member_facts(shape, get_index(), shape.datasets):
        return facts.values
    return carried_values(
        ArcsMemberFacts(arcs=arcs).read_constraints()
        for arcs in shape_population_arcs(shape).values()
    )


def identity_index_rows(shape: ShapeDraft) -> tuple[StatVarRow, ...]:
    index = get_index()
    if shape.named_dataset is not None:
        return part_member_rows(shape, index)
    return index_member_rows(shape, index)


def identity_member_facts(shape: ShapeDraft) -> tuple[Mapping[str, MemberFacts], bool]:
    """The members of the family the shape's identity denotes.

    A part naming no dataset has every row, since a source exclusion acts on election, not identity.
    Claims that a slot forces one value are about this family, not the narrowed menu.
    """
    datasets = shape.datasets if shape.named_dataset is not None else None
    if facts := _index_member_facts(shape, get_index(), datasets):
        return facts.by_member, True
    return {sv: ArcsMemberFacts(arcs=a) for sv, a in shape_population_arcs(shape).items()}, False


def shape_member_facts(
    shape: ShapeDraft, query: FamilyQuery
) -> tuple[dict[str, MemberFacts], bool]:
    """The member population of `shape` that `query` asks for, and whether index-sourced.

    It resolves through the Datasets mint's `index_family`. An exact elected set is returned as is.
    Where the index decides, an empty result stands, since the mint refuses the same identity, so no
    recall member may stand in. Otherwise the shape's population is narrowed to the role class the
    query elects.
    """
    if shape.sv_arc_facts_complete:
        return exact_member_facts(shape, query), False
    index = get_index()
    try:
        family = resolved_family(index, query)
    except SourceNotInFamily as exc:
        log_refused_election(exc)
        return {}, True
    if family is not None:
        return {
            row.dcid: IndexMemberFacts(row=row, dataset=family.provenance) for row in family.rows
        }, True
    recall: dict[str, MemberFacts] = {
        sv: ArcsMemberFacts(arcs=a) for sv, a in shape_population_arcs(shape).items()
    }
    return recall_role_class(recall, query), False


def shape_population_arcs(shape: ShapeDraft) -> dict[str, dict]:
    """The arcs of the members `shape` stands for. Read members here, so they agree with the slot
    taxonomy derive read from the same family.
    """
    population = dict(shape.sv_arc_facts or {})
    for key in held_keys(shape):
        held = held_members(key)
        for sv, arcs in held.arcs.items():
            if sv not in population and (
                shape.held_roles is None or held.roles[sv] == shape.held_roles
            ):
                population[sv] = arcs
    return population


def held_family_arcs(shape: ShapeDraft) -> dict[str, dict]:
    """Like `shape_population_arcs` but with every role class. Reads no graph."""
    population = dict(shape.sv_arc_facts or {})
    for key in held_keys(shape):
        for sv, arcs in held_members(key).arcs.items():
            population.setdefault(sv, arcs)
    return population


def holds_family_members(shape: ShapeDraft) -> bool:
    return shape.held_family is not None and bool(held_members(shape.held_family).arcs)


async def read_held_families(shapes: Iterable[ShapeDraft]) -> None:
    """Read each shape's families into the request's memo off the event loop.

    Call it before the first on-loop reader of a family. Without a bound memo it reads nothing.
    """
    memo = held_family_memo_var.get()
    if memo is None:
        return
    build_id = current_catalogue().build_id
    origin = served_content_key()
    keys = list(
        dict.fromkeys(
            key
            for shape in shapes
            for key in held_keys(shape)
            if (build_id, origin, key) not in memo
        )
    )
    if keys:
        await asyncio.to_thread(lambda: [held_members(key) for key in keys])


def held_members(key: FamilyKey) -> HeldMembers:
    """Every member of family `key` in the catalogue's tables, decoded once at a time. Reads no
    graph.
    """
    catalogue = current_catalogue()
    memo = held_family_memo_var.get()
    memo_key = (catalogue.build_id, served_content_key(), key)
    if memo is not None and (cached := memo.get(memo_key)) is not None:
        return cached
    held = shared_held_members(memo_key, catalogue)
    if memo is not None:
        held = memo.setdefault(memo_key, held)
    return held


def query_members(shape: ShapeDraft, query: FamilyQuery) -> tuple[dict[str, MemberFacts], bool]:
    """The members an answer to `query` reads before antichain reduction, and whether the index
    decided.

    An exact set is read past, as a resubmit reads the index's family.
    """
    members, index_sourced = shape_member_facts(replace(shape, sv_arc_facts_complete=False), query)
    if index_sourced:
        return members, True
    return {sv: m for sv, m in members.items() if matches_query_slots(m, query.slots)}, False


def role_classes_tie(shape: ShapeDraft, query: FamilyQuery) -> bool:
    """Whether the role-class election ties, so the walk refuses.

    World Bank IDS disbursements to a recipient tie: neither role set's keys have the other's.
    """
    if (
        not shape.sv_arc_facts
        or spans_ratio_twins(shape)
        or shape.sv_arc_facts_complete
        or index_decides(get_index(), query)
    ):
        return False
    recall = {sv: ArcsMemberFacts(arcs=arcs) for sv, arcs in shape_population_arcs(shape).items()}
    election = recall_election(recall, query)
    return election is not None and election.tied


class RoleClassWalks:
    """One request's walks of the mint's member enumeration, shared by query and seeds.

    A first answer seeds with recalled members under `ROLE_CLASS_WALK_BUDGET_S`, and a failure
    settles nothing and marks the answer degraded, so it is not cached. A resubmit takes no seed and
    raises, since no recalled member can answer for it.
    """

    def __init__(
        self,
        graph: GraphReader,
        *,
        enumerator: MemberEnumerator | None = None,
        resubmit: ResubmitWalk | None = None,
    ) -> None:
        self._graph = graph
        self._enumerator = enumerator if enumerator is not None else shared_enumerator()
        self._resubmit = resubmit
        self._walked: dict[
            Hashable,
            MembershipResolution[WalkedFamily | None]
            | RoleSignatureError
            | FamilyNotResolvableError
            | MembershipTooBroadError
            | FailedWalkRead,
        ] = {}

    def family(
        self, query: FamilyQuery, candidates: Sequence[str], *, deadline: float | None
    ) -> MembershipResolution[WalkedFamily | None]:
        """The group the mint's walk resolves for `query`.

        On a first answer a deadline, read failure, unproven truncation, unread candidate or no
        member gives `FAILED`. On a resubmit `candidates` is ignored, and only a complete walk with
        no match is `FAILED`.

        Raises, on a resubmit, `GraphInfraError` (also for members a later walk can settle, which
        the mint retries), `TimeoutError`, `MembershipTooBroadError` or `FamilyNotResolvableError`.
        Raises `RoleSignatureError` or `FamilyNotResolvableError` on either. A `GraphInfraError` is
        kept, so a second call raises a fresh copy without walking.
        """
        if self._resubmit is not None:
            candidates = ()
        key = self._key(query, candidates)
        if key not in self._walked:
            try:
                walked = self._walk(query, candidates, deadline=deadline)
            except GraphInfraError as exc:
                walked = FailedWalkRead(exc)
            self._walked[key] = walked
            # A settled family's members are confirmed candidates, so a walk seeded with them
            # resolves it again: cache it under that key too.
            if isinstance(walked, MembershipResolution) and isinstance(
                settled := walked.value, WalkedFamily
            ):
                self._walked.setdefault(self._key(query, settled.group.family), walked)
        walked = self._walked[key]
        if isinstance(walked, FailedWalkRead):
            raise walked.fresh()
        if isinstance(walked, Exception):
            raise walked
        return walked

    @staticmethod
    def _key(query: FamilyQuery, candidates: Sequence[str]) -> Hashable:
        return walk_key(query), tuple(candidates)

    def _walk(
        self, query: FamilyQuery, candidates: Sequence[str], *, deadline: float | None
    ) -> (
        MembershipResolution[WalkedFamily | None]
        | RoleSignatureError
        | FamilyNotResolvableError
        | MembershipTooBroadError
    ):
        resubmit = self._resubmit
        started = time.monotonic()

        def failed(
            reason: str, exc: Exception | None = None
        ) -> MembershipResolution[WalkedFamily | None]:
            log_failed_walk(query, reason, started=started, exc=exc)
            return WALK_FAILED

        if resubmit is None:
            bound = started + ROLE_CLASS_WALK_BUDGET_S
            if deadline is not None:
                bound = min(bound, deadline)
        else:
            bound = deadline
        try:
            group = listed_group(get_index(), query, member_cap=self._enumerator.member_cap)
            if group is None:
                group = self._enumerator.enumerate(
                    graph=self._graph,
                    stamp_key=self._graph.generation_stamp().key,
                    five_tuple=query.five_tuple,
                    slots=query.slots,
                    readings=absent_readings(get_index()),
                    extra_candidates=tuple(candidates),
                    role_keys=query.role_keys,
                    open_role_keys=query.open_role_keys,
                    subject_ceiling=None if resubmit is None else resubmit.subject_ceiling,
                    deadline=bound,
                    full_read_deadline=None if resubmit is None else resubmit.full_read_deadline,
                    spec_id=None if resubmit is None else resubmit.spec_id,
                )
        except MemberRoleDisagreement as exc:
            return RoleSignatureError(str(exc))
        except (
            MemberDegenerateObservationProperties,
            MultiValuedConstraint,
            NotAStatisticalVariable,
        ) as exc:
            return FamilyNotResolvableError(str(exc))
        except MemberEnumerationTooLarge as exc:
            if resubmit is not None:
                return MembershipTooBroadError(
                    f"{exc.count} StatVars are consistent with this identity, exceeding the "
                    f"{exc.member_cap}-member cap"
                )
            return failed("too_large", exc)
        except MemberQueryUnanchored as exc:
            if resubmit is not None:
                return FamilyNotResolvableError(str(exc))
            return failed("unanchored", exc)
        except (GraphReadError, GraphInfraError, TimeoutError) as exc:
            if resubmit is None:
                note_lost_read("member walk", exc)
                timed_out = isinstance(exc, (GraphDeadlineExceededError, TimeoutError))
                return failed("budget" if timed_out else "read_failure", exc)
            if isinstance(exc, GraphDeadlineExceededError):
                raise TimeoutError(f"the member walk's graph read timed out: {exc}") from exc
            if isinstance(exc, GraphReadError):
                raise GraphInfraError(f"the member walk's graph read failed: {exc}") from exc
            raise
        if group.truncated and not group.proven_complete:
            if resubmit is not None:
                return MembershipTooBroadError(
                    f"more than {group.candidate_cap} StatVars match this identity's "
                    "five-tuple and bound values"
                )
            return failed("truncated")
        if not group.members and not group.candidates_considered and not group.truncated:
            # The mint walks the reverse read alone, with no seed, so it serves no member whatever a
            # seed reads.
            return WALK_FOUND_NONE
        if group.undismissed_candidates and resubmit is not None:
            if group.undismissed_rereadable:
                # A later walk can settle them, and the mint answers retryable.
                raise GraphInfraError(
                    f"the member walk of {query.five_tuple!r} left candidates a later read "
                    f"can settle: {list(group.undismissed_candidates)}"
                )
            return FamilyNotResolvableError(
                f"the member walk of {query.five_tuple!r} left candidates undismissed: "
                f"{list(group.undismissed_candidates)}"
            )
        if group.undismissed_candidates:
            return failed("undismissed")
        if not group.members:
            return WALK_FOUND_NONE
        authority = (
            MembershipAuthority.PROVEN if group.truncated else MembershipAuthority.AUTHORITATIVE
        )
        if resubmit is not None and group.full_read and resubmit.full_read_deadline is not None:
            bound = resubmit.full_read_deadline
        return MembershipResolution(
            WalkedFamily(group=group, bound=bound),
            authority,
        )


def _held_family_group(key: FamilyKey, query: FamilyQuery) -> MemberGroup | HeldRefusal:
    """The group over a family the tables hold whole, elected once per family and walk key.

    It can take a noticeable fraction of a second, so call it off the event loop. A refusal is
    cached as the result, and any other failure clears the entry.
    """
    groups = held_members(key).groups
    walk = walk_key(query)
    with held_lock:
        flight = groups.get(walk)
        electing = flight is None
        if flight is None:
            flight = groups[walk] = Future()
    if not electing:
        return joined(flight)
    try:
        group = _elect_held_family(key, query)
    except BaseException as exc:
        with held_lock:
            del groups[walk]
        flight.set_exception(exc)
        raise
    flight.set_result(group)
    return group


def _elect_held_family(key: FamilyKey, query: FamilyQuery) -> MemberGroup | HeldRefusal:
    """Returns, not raises, the refusal the walk would make."""
    arcs = {
        sv: parse_arcs(found, tuple(found), mark_unresolved=True)
        for role_bearing in (False, True)
        for sv, found in held_members(key._replace(role_bearing=role_bearing)).arcs.items()
    }
    try:
        return group_of_arcs(
            query.five_tuple,
            arcs,
            slots=query.slots,
            readings=absent_readings(get_index()),
            member_cap=shared_enumerator().member_cap,
            role_keys=query.role_keys,
            open_role_keys=query.open_role_keys,
        )
    except MemberEnumerationTooLarge as exc:
        return HeldRefusal(None, str(exc))
    except MemberRoleDisagreement as exc:
        return HeldRefusal(RoleSignatureError, str(exc))
    except (
        MemberDegenerateObservationProperties,
        MultiValuedConstraint,
        NotAStatisticalVariable,
    ) as exc:
        return HeldRefusal(FamilyNotResolvableError, str(exc))


def elected_role_class_shape(
    shape: ShapeDraft,
    query: FamilyQuery,
    *,
    walks: RoleClassWalks | None = None,
    arcs_graph: EngineGraphClient | None = None,
    deadline: float | None = None,
) -> MembershipResolution[ShapeDraft]:
    """Return the family the mint resolves for `shape` for `query`, and how it was decided.

    Recalled members can miss what the mint resolves, so for a shape the index does not decide the
    mint's walk (or the catalogue tables) settles them, and unconfirmed members are dropped. A ratio
    shape leaves on one class, so rebuild `query` from the returned shape.

    Authority: `FAILED` when the walk or the arc read settles nothing or the tables elect a member
    the shape does not stand for, `SAMPLED` when no walk runs. Raises `RoleSignatureError` or
    `FamilyNotResolvableError` where the mint refuses the identity.
    """
    narrowed = _recalled_role_class_shape(shape, query)
    assert not spans_ratio_twins(narrowed), "the role-class election resolves ratio twins"
    if narrowed.meas_denom_dcid != shape.meas_denom_dcid:
        query = replace(query, five_tuple=as_member_five_tuple(shape_five_tuple(narrowed)))
    if index_decides(get_index(), query):
        return MembershipResolution(narrowed, MembershipAuthority.AUTHORITATIVE)
    if narrowed.held_family is not None and tables_hold_five_tuple(narrowed.held_family):
        held_group = _held_family_group(narrowed.held_family, query)
        if isinstance(held_group, HeldRefusal):
            if held_group.error is None:
                return MembershipResolution(narrowed, MembershipAuthority.FAILED)
            raise held_group.error(held_group.message)
        if not held_group.members:
            return MembershipResolution(narrowed, MembershipAuthority.FAILED, no_member=True)
        if not set(held_group.family) <= shape_population_arcs(narrowed).keys():
            return MembershipResolution(narrowed, MembershipAuthority.FAILED)
        return MembershipResolution(
            narrowed, MembershipAuthority.AUTHORITATIVE, WalkedMembers.of(query, held_group)
        )
    if walks is None or arcs_graph is None or not (narrowed.sv_arc_facts or index_lists(query)):
        return MembershipResolution(narrowed, MembershipAuthority.SAMPLED)
    seeds = tuple(
        sv
        for sv in narrowed.sv_arc_facts or ()
        if narrowed.walk_seeds is None or sv in narrowed.walk_seeds
    )
    walked = walks.family(query, seeds, deadline=deadline)
    if walked.value is None:
        return MembershipResolution(narrowed, walked.authority, no_member=walked.no_member)
    group = walked.value.group
    recalled = narrowed.sv_arc_facts or {}
    settled = WalkedMembers.of(query, group)
    if set(recalled) == set(group.family):
        label = walked_label(narrowed, group, recalled)
        if (
            narrowed.held_family is not None
            or narrowed.walk_seeds is not None
            or label != narrowed.label
        ):
            narrowed = replace(narrowed, held_family=None, walk_seeds=None, label=label)
        return MembershipResolution(narrowed, walked.authority, settled)
    unread = [sv for sv in group.family if sv not in recalled]
    arcs_by_dcid: Mapping[str, dict | None] = {}
    if unread:
        try:
            arcs_by_dcid = arcs_graph.node_arcs_batch(unread, deadline=walked.value.bound)
        except GraphInfraError as exc:
            note_lost_read("walked family arcs", exc)
            return MembershipResolution(narrowed, MembershipAuthority.FAILED)
    # Keep the shape's member order, which later readers rank by.
    family = set(group.family)
    members = {
        sv: arcs
        for sv in (*(sv for sv in recalled if sv in family), *unread)
        if (arcs := recalled.get(sv) or arcs_by_dcid.get(sv)) is not None
    }
    if len(members) != len(group.family):
        return MembershipResolution(narrowed, MembershipAuthority.FAILED)
    label = walked_label(narrowed, group, members)
    return MembershipResolution(
        replace(
            narrowed,
            declared_roles=group.members[0].declared_roles,
            optional_roles=frozenset(),
            sv_arc_facts=members,
            held_family=None,
            walk_seeds=None,
            label=label,
        ),
        walked.authority,
        settled,
    )


def _recalled_role_class_shape(shape: ShapeDraft, query: FamilyQuery) -> ShapeDraft:
    """`shape` narrowed to the role class `query` elects among its members.

    The shape takes the least-constrained member's name, the member the mint serves. A ratio shape
    always leaves on one class, elected over index rows, so recall plays no part.
    """
    if spans_ratio_twins(shape):
        return on_elected_ratio_class(shape, query)
    members = shape.sv_arc_facts or {}
    if shape.sv_arc_facts_complete or index_decides(get_index(), query) or not members:
        return shape
    population = shape_population_arcs(shape)
    recall: dict[str, MemberFacts] = {
        sv: ArcsMemberFacts(arcs=arcs) for sv, arcs in population.items()
    }
    elected = recall_role_election(recall, query)
    if elected is None:
        return shape
    role_set, least_constrained = elected
    kept = {
        sv: arcs
        for sv, arcs in members.items()
        if frozenset(recall[sv].read_declared_roles()) == role_set
    } or {least_constrained[0]: population[least_constrained[0]]}
    label = (
        shape.label
        if shape.held_family is not None
        else next(
            (
                name
                for sv in least_constrained
                if (name := read_name(population[sv], sv)) is not None
            ),
            shape.label,
        )
    )
    return replace(
        shape,
        declared_roles=recall[least_constrained[0]].read_declared_roles(),
        optional_roles=frozenset(),
        sv_arc_facts=kept,
        label=label,
        held_roles=role_set if shape.held_family is not None else None,
    )


def on_elected_ratio_class(shape: ShapeDraft, query: FamilyQuery) -> ShapeDraft:
    """Raises `RoleSignatureError` when the asked roles cannot choose between the ratio and its
    twin.
    """
    if not spans_ratio_twins(shape):
        return shape
    return on_ratio_class(shape, elected_ratio_class(shape, query))


def on_ratio_class(shape: ShapeDraft, ratio_class: RatioClass) -> ShapeDraft:
    """`shape`, spanning a ratio family's classes, standing for `ratio_class` alone.

    It records the id it leaves as `menu_shape_id`. With no member it is left empty, and the walk
    elects them from the index.
    """

    denominator = ratio_class.denominator
    five_tuple = replace(shape_five_tuple(shape), measurement_denominator=denominator)
    assert as_member_five_tuple(five_tuple) == ratio_class.five_tuple, (
        "a ratio family's classes differ in their denominator alone"
    )
    key = FamilyKey.from_shape(five_tuple, True)
    held = current_catalogue().held_family(key)
    members = {
        sv: arcs
        for sv, arcs in (shape.sv_arc_facts or {}).items()
        if read_five_tuple(arcs).measurement_denominator == denominator
    }
    label = shape.label
    if denominator != shape.meas_denom_dcid:
        named = members or (held_members(key).arcs if held is not None else {})
        label = (
            walked_family_label(
                named, held=held, population_type_label=None, prop_labels={}, value_labels={}
            )
            or shape.label
        )
    return replace(
        shape,
        shape_id=group_shape_id(five_tuple, role_bearing=True, family=None),
        meas_denom_dcid=denominator,
        declared_roles=ratio_class.roles,
        optional_roles=frozenset(),
        sv_arc_facts=members,
        label=label,
        held_family=key if held is not None else None,
        twin_families=(),
        menu_shape_id=shape.shape_id,
        held_roles=None,
        walk_seeds=None,
    )


def held_codes(shape: ShapeDraft) -> Callable[[QualifierMatch], bool]:
    """Whether the shape's family has a match's value, read once per code."""
    index = get_index()
    axes = carried_values(
        (),
        {
            axis: getattr(shape, field_name)
            for axis, field_name in MEASURE_AXIS_DRAFT_FIELDS.items()
        },
    )
    constraints: Mapping[str, AbstractSet[str]] | None = None
    held: dict[tuple[str, str], bool] = {}

    def holds(match: QualifierMatch) -> bool:
        nonlocal constraints
        key = (match.code_system, match.code_dcid)
        if key in held:
            return held[key]
        carried = axes
        if match.code_system not in MEASURE_AXIS_DRAFT_FIELDS:
            if constraints is None:
                constraints = _five_tuple_values(shape)
            carried = constraints
        held[key] = reads_code(carried, match.code_system, match.code_dcid, index=index)
        return held[key]

    return holds


def elect_five_tuple_family(
    shapes: Sequence[ShapeDraft],
    phrases_read: Callable[[ShapeDraft], AbstractSet[str]],
    *,
    series_at_places: Callable[[ShapeDraft], bool | None] | None = None,
    stated_words: Callable[[ShapeDraft], AbstractSet[str]] | None = None,
    noted_words: Callable[[ShapeDraft], AbstractSet[str]] | None = None,
    ties: Callable[[ShapeDraft], bool] | None = None,
) -> list[ShapeDraft]:
    """Keep, per five-tuple and role class, the families that read the most of the query.

    1. A family reading fewer phrases leaves. A stated word counts only beside an indexed rival that
      reads it nowhere, and a noted word only beside a phrase the rival lacks.
    2. Among equals, a family confirmed without data at the named places leaves when another has
      some, then one whose role election ties.
    3. Between an indexed and an unindexed family, the one with the weaker recall score leaves.

    Each rule runs on the previous survivors. The rest stay for bind to choose among.
    """
    index = get_index()

    def rivals(shape: ShapeDraft, other: ShapeDraft) -> bool:
        return (
            other is not shape
            and shape_five_tuple(shape) == shape_five_tuple(other)
            and is_role_bearing(shape) == is_role_bearing(other)
        )

    def score(shape: ShapeDraft) -> float:
        return -1.0 if shape.representative_score is None else shape.representative_score

    def noted(shape: ShapeDraft, rival: ShapeDraft) -> AbstractSet[str]:
        phrases = phrases_read(shape)
        if noted_words is None or phrases_within(phrases, phrases_read(rival)):
            return phrases
        return phrases | noted_words(shape)

    def read(shape: ShapeDraft, rival: ShapeDraft) -> AbstractSet[str]:
        phrases = noted(shape, rival)
        stated = stated_words(shape) if stated_words is not None else ()
        if not stated or not index_carries_shape(rival, index):
            return phrases
        theirs = noted(rival, shape)
        return phrases | {word for word in stated if not phrases_within({word}, theirs)}

    read_most = [
        shape
        for shape in shapes
        if not any(
            rivals(shape, other) and reads_fewer(read(shape, other), read(other, shape))
            for other in shapes
        )
    ]
    served: dict[int, bool | None] = {}

    def holds_series(shape: ShapeDraft) -> bool | None:
        if series_at_places is None:
            return None
        if id(shape) not in served:
            served[id(shape)] = series_at_places(shape)
        return served[id(shape)]

    def unserved(shape: ShapeDraft) -> bool:
        alike = [
            other
            for other in read_most
            if rivals(shape, other)
            and phrases_within(read(shape, other), read(other, shape))
            and phrases_within(read(other, shape), read(shape, other))
        ]
        if not alike:
            return False
        if holds_series(shape) is False and any(holds_series(other) is True for other in alike):
            return True
        return ties is not None and ties(shape) and any(not ties(other) for other in alike)

    with_series = [shape for shape in read_most if not unserved(shape)]
    return [
        shape
        for shape in with_series
        if not any(
            rivals(shape, other)
            and index_carries_shape(shape, index) != index_carries_shape(other, index)
            and score(shape) < score(other)
            for other in with_series
        )
    ]


def declared_role_signature(member_facts: Mapping[str, MemberFacts]) -> tuple[str, ...]:
    """Raises `RoleSignatureError` when members declare different roles. Empty gives
    `("observationAbout",)`.
    """
    if not member_facts:
        return ("observationAbout",)
    roles_by_sv = {sv: mf.read_declared_roles() for sv, mf in member_facts.items()}
    if len({frozenset(roles) for roles in roles_by_sv.values()}) > 1:
        raise RoleSignatureError(
            "index-sourced population members disagree on declared entity-role "
            f"signatures: {dict(sorted(roles_by_sv.items()))!r}"
        )
    return next(iter(roles_by_sv.values()))


def undeclared_bound_roles(
    role_keys: Sequence[str], member_facts: Mapping[str, MemberFacts]
) -> dict[str, tuple[str, ...]]:
    """Members that fail to declare some bound role, with their declared roles.

    It applies the Datasets mint door's rule (`declared_role_for`). Run it before a role-keyed
    probe, so Search does not serve a candidate that door would refuse.
    """
    undeclared: dict[str, tuple[str, ...]] = {}
    for sv_dcid, member in member_facts.items():
        declared = member.read_declared_roles()
        if any(declared_role_for(role_key, declared) is None for role_key in role_keys):
            undeclared[sv_dcid] = declared
    return undeclared


def bound_value_filter_facts(
    member_facts: Mapping[str, MemberFacts],
    bound_values: Mapping[str, list[str]],
) -> dict[str, MemberFacts]:
    """Members no bound value contradicts. Silence passes, and the result may be empty."""
    if not bound_values:
        return dict(member_facts)
    return {
        sv: member
        for sv, member in member_facts.items()
        if not bound_value_conflicts(member, bound_values)
    }


def bound_value_conflicts(
    member: MemberFacts, bound_values: Mapping[str, list[str]]
) -> frozenset[str]:
    """Bound properties `member` asserts another value on. Unbinding exactly these lets it pass."""
    constraints = member.read_constraints()
    return frozenset(
        prop
        for prop, vals in bound_values.items()
        if prop in constraints and constraints[prop] not in vals
    )


def fully_bound_members_facts(
    svs: Sequence[str],
    member_facts: Mapping[str, MemberFacts],
    bound_values: Mapping[str, list[str]],
) -> list[str]:
    if not bound_values:
        return list(svs)
    bound_props = set(bound_values)
    return [
        sv for sv in svs if all(prop in member_facts[sv].read_constraints() for prop in bound_props)
    ]


def bound_value_filter(
    sv_arc_facts: dict[str, dict],
    bound_values: dict[str, list[str]],
) -> tuple[dict[str, dict], bool]:
    """Narrow to members whose asserted bound properties all match, failing open when none do
    (reported in the second value).

    The role-bearing filter in `graph_confirm_resolve` differs on purpose: no fail-open, and it
    drops members silent or unresolved on a bound property. Do not unify them. Bind repair calls
    this with raw arcs and needs identical behaviour.
    """
    member_facts = {sv: ArcsMemberFacts(arcs=arcs) for sv, arcs in sv_arc_facts.items()}
    filtered = bound_value_filter_facts(member_facts, bound_values)
    if bound_values and not filtered:
        return sv_arc_facts, True
    return {sv: sv_arc_facts[sv] for sv in filtered}, False


def fully_bound_members(
    svs: Sequence[str],
    sv_arc_facts: dict[str, dict],
    bound_values: dict[str, list[str]],
) -> list[str]:
    """Members that explicitly assert every bound property, since serving one claims it satisfies
    them. Values are not checked here.
    """
    member_facts = {sv: ArcsMemberFacts(arcs=sv_arc_facts[sv]) for sv in svs}
    return fully_bound_members_facts(svs, member_facts, bound_values)


def bound_realizable_members(
    members: Sequence[str],
    sv_arc_facts: dict[str, dict],
    bound_values: dict[str, list[str]],
    *,
    strict: bool = False,
) -> list[str]:
    """The value filter, then `fully_bound_members`, over `members`.

    By default it fails open, so a repair keeps the binding and the region chooses what to drop.
    `strict=True` returns `[]` whenever only fail-open would realise it.
    """
    scoped = {sv: sv_arc_facts[sv] for sv in members if sv in sv_arc_facts}
    filtered, fell_back = bound_value_filter(scoped, bound_values)
    if strict and fell_back:
        return []
    return fully_bound_members(list(filtered), filtered, bound_values)
