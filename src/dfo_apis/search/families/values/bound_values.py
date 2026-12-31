"""Shared bound-value and measure-family logic for Search resolvers.

Every election reads a `dfo_data_tools.indexes.code_index.views.members.FamilyQuery`: `identity_query` builds
it from an identity, as the Datasets mint does, and `shape_query` from a shape and
its bound values. `shape_member_facts` resolves a query through
`dfo_data_tools.indexes.code_index.views.members.index_family`, the function the mint resolves through, and
reads recall arcs only for a population the index does not decide.
`five_tuple_member_facts` reads the index rows of a shape's five-tuple that the datasets
its part may answer from publish (`shape_for_part`), for slot keys and taxonomy values.
`bound_values_from_bindings` expands hierarchical values for both resolvers
and bind repair. The standard resolver refuses a combination of values absent from every member.
The region unbinds those values, and bind repair's filter fails open. The
role-bearing resolver uses a distinct filter. Measure helpers elect and observe partitions, while
slot helpers stamp expansions, summability, and declaration versions onto
specs. Summability and the declaration version read the dataset
`identity_dataset` elects for a spec's identity. A binding with no `property_dcid`, no `value_dcids`, or a kind other
than `value` or `set` names nothing.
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
    """The statistical variables a Datasets mint of `identity` serves, when the code index resolves them
    in memory as the mint does (`dfo_apis.datasets.identities.adapter.resolve_definition_members`).

    An identity the index decides serves the antichain-minimal rows of the family the index
    resolves (`_index_served_rows`). Any other serves the members the index's listed rows
    elect (`dfo_data_tools.indexes.code_index.views.members.listed_group`), the antichain-minimal members the graph walk
    would elect. `None` for a pinned identity, for one the graph walk decides, and wherever the mint refuses:
    a provenance outside the five-tuple's publishers (`SourceNotInFamily`), a tied or empty
    family, an `observationAbout` member, an empty or truncated group, or candidates the
    group leaves undismissed. Raises the listed election's refusal
    (`MemberEnumerationTooLarge`, `MemberRoleDisagreement`,
    `MemberDegenerateObservationProperties`) when it refuses."""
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
    """Whether the statistical variables a Datasets mint of `identity` serves (`served_members`) are
    known and all among `dcids`. False for members the graph walk decides and for a mint
    that refuses, so a mint of `identity` may serve a `StatVar` outside `dcids`."""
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
    """`shape` as a part under the source scope `scope` answers from it: stamped with the
    datasets the part may answer from (`part_datasets`) and the dataset the shape names
    (`ShapeDraft.named_dataset`), its index-sourced taxonomy narrowed to those datasets'
    rows (`five_tuple_member_facts`). The slot keys stay the whole family's. The taxonomy
    is kept as it is when the part may answer from every dataset publishing the family.

    The shape names the one dataset the part may answer it from when the scope names a
    source (`ProvenanceScope.named`) or that dataset is opt-in. An unnamed part answers
    from an opt-in dataset only on a family no other dataset publishes
    (`eligible_datasets`), so electing the shape names the dataset, and its identity is
    the one a part naming it mints."""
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
"""How many dataset selections `_FamilyFacts` keeps per index, the most recently read. The
fixture index needs 18, one per family. One dataset publishes each family, so every selection
is its family's mapping and adds no row. A selection of part of a family adds one dict naming
its rows, about 0.4 MB for 12,771 rows, the most any family there has. At worst 64 of those
take about 27 MB per index, and twice that while two releases are served."""


@dataclass(frozen=True)
class _RowFacts:
    """The facts of some rows of one family, by member, and the values those rows include."""

    by_member: Mapping[str, IndexMemberFacts]

    @cached_property
    def values(self) -> Mapping[str, frozenset[str]]:
        """The rows' constraint values by property (`code_reads.carried_values`)."""
        return MappingProxyType(
            carried_values(facts.row.constraint_properties for facts in self.by_member.values())
        )


class _FamilyFacts:
    """The facts of one index's rows by family, each built on its first read and shared by
    every later one, so the mappings are read-only. Two threads may both build a mapping,
    and either serves, since the two are equal."""

    def __init__(self) -> None:
        # Each family's rows and their facts, by the id of the rows. The entry holds the
        # rows, so no other tuple takes the id.
        self._families: dict[int, tuple[tuple[StatVarRow, ...], _RowFacts]] = {}
        # The facts of the rows some datasets of a family publish. A selection of every
        # row is the family's own mapping, and any other shares its facts.
        self._published: LruMemo[tuple[int, tuple[str, ...]], _RowFacts] = LruMemo(
            PUBLISHED_FACTS_ENTRIES
        )

    def of_family(self, rows: tuple[StatVarRow, ...]) -> _RowFacts:
        """The facts of `rows`, one family's (`IndexFamily.rows`), in their order."""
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
        """The facts of the rows of family `rows` that `datasets` publish, which `select`
        reads."""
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
    """The member facts read so far from one index."""
    return _FamilyFacts()


def _index_member_facts(
    shape: ShapeDraft, index: CodeIndex, datasets: tuple[str, ...] | None
) -> _RowFacts | None:
    """The facts of the rows of `shape`'s family (`index_member_rows`) that `datasets`, the
    shape's stamped ones, publish (`part_member_rows`), or of all of them for `None`. `None`
    where there is no such row."""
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
    """The rows of `shape`'s family its part may answer from, across those datasets, else
    the shape's recall-sourced ``sv_arc_facts``. Returns (member_facts_by_sv,
    index_sourced). Index-sourced facts are a read-only mapping every request shares.

    The pre-bind readers use this. A shape that shape candidacy keeps includes the datasets its
    part may answer from (`ShapeDraft.datasets`): the dataset the part names, else every
    eligible publisher of its family (`part_datasets`), so the bind model sees the codes
    of every dataset the election may serve. `derive_shapes` reads the shape before
    candidacy, with no datasets stamped, so the slot keys describe the whole family
    (`shape_family`): a property only one of its datasets' rows include stays a slot of the
    identity whichever of them serves it, and a property only another family of the
    five-tuple includes is no slot. `shape_member_facts` is the post-bind reader and keeps one
    dataset's members. A shape the index does not include reads the members it stands for
    (`shape_population_arcs`): the family the catalogue contains for it beside its recalled
    members, else those alone.
    """
    if facts := _index_member_facts(shape, get_index(), shape.datasets):
        return facts.by_member, True
    return {sv: ArcsMemberFacts(arcs=a) for sv, a in shape_population_arcs(shape).items()}, False


def _five_tuple_values(shape: ShapeDraft) -> Mapping[str, AbstractSet[str]]:
    """The constraint values by property of the members `five_tuple_member_facts` returns. An
    index family's are read once per index."""
    if facts := _index_member_facts(shape, get_index(), shape.datasets):
        return facts.values
    return carried_values(
        ArcsMemberFacts(arcs=arcs).read_constraints()
        for arcs in shape_population_arcs(shape).values()
    )


def identity_index_rows(shape: ShapeDraft) -> tuple[StatVarRow, ...]:
    """The code index rows of the family `shape`'s identity denotes, whose facts
    `identity_member_facts` returns. Empty for a shape the index does not include."""
    index = get_index()
    if shape.named_dataset is not None:
        return part_member_rows(shape, index)
    return index_member_rows(shape, index)


def identity_member_facts(shape: ShapeDraft) -> tuple[Mapping[str, MemberFacts], bool]:
    """The members of the family `shape`'s identity denotes, in the form
    `five_tuple_member_facts` returns. A part naming a dataset (`ShapeDraft.named_dataset`)
    denotes that dataset's rows (`part_member_rows`). A part naming none has no source
    in its identity, so it denotes every row of its family whatever dataset publishes it
    (`index_member_rows`): a source exclusion acts on election, not on the identity. A
    shape the index does not include reads the members it stands for
    (`shape_population_arcs`).

    A claim that a slot forces one value is a claim about this family, so the readers that
    judge one read it. The menu the binder sees stays narrowed to the part's datasets
    (`shape_for_part`), so a slot the menu offers one code for stays open when a row of an
    excluded dataset contains another."""
    datasets = shape.datasets if shape.named_dataset is not None else None
    if facts := _index_member_facts(shape, get_index(), datasets):
        return facts.by_member, True
    return {sv: ArcsMemberFacts(arcs=a) for sv, a in shape_population_arcs(shape).items()}, False


def shape_member_facts(
    shape: ShapeDraft, query: FamilyQuery
) -> tuple[dict[str, MemberFacts], bool]:
    """The member population of `shape` that `query` asks for: the family the code index
    resolves, else the family listed for the shape in the catalogue
    (`ShapeDraft.held_family`) beside the shape's recall-sourced ``sv_arc_facts``, else
    those alone. Returns (member_facts_by_sv, index_sourced).

    `query` is the shape's `shape_query` or an identity's `identity_query`. The family is
    `dfo_data_tools.indexes.code_index.views.members.index_family`'s, the function the Datasets mint resolves an
    identity through, so both read the same rows for the same query: one dataset's rows,
    the dataset the query's five-tuple belongs to.

    An exact elected set (`shape.sv_arc_facts_complete`, stamped by the resubmit's shape
    constructor) is returned as it stands, with `index_sourced=False`. A member that is a
    row of the family the index elects for `query` includes that family's dataset
    (`exact_member_facts`), as the same member includes it on a first answer.

    For a recall sample the index answers whenever it decides the query's membership
    (`dfo_data_tools.indexes.code_index.views.members.index_decides`). A query whose values match no row, and
    one whose election refuses (the named dataset publishes no matching row), return an
    empty population with `index_sourced=True`: the mint refuses the same identity, so no
    recall member stands in for the family.

    A population the index does not decide is returned narrowed to the role class the
    query's role keys elect (`recall_role_class`), with `index_sourced=False`. This
    covers a five-tuple the index does not include and an unresolved denominator, which no
    exported row has. The population is the members the shape stands for
    (`shape_population_arcs`): for a shape assigned a catalogue family, the recalled members
    and then every other member of that family, so its members are the population its slot
    taxonomy describes, exact when the tables have the family whole (`held_family_exact`)
    and a floor otherwise. Any other is the recall sample.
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
    """The arcs of the members `shape` stands for: its members (`sv_arc_facts`), then,
    for a shape assigned a family by the catalogue (`ShapeDraft.held_family`), every
    other member of that family, then those of each family of a ratio twin it spans
    (`ShapeDraft.twin_families`), each of the role set the role-class election narrowed it
    to when one did (`ShapeDraft.held_roles`). Every reader of a shape's members reads them
    here, so the members agree with the slot taxonomy derive read from the same family."""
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
    """The arcs of every member of the family the catalogue contains for `shape`
    (`ShapeDraft.held_family`) beside the shape's members, of every role class: unlike
    `shape_population_arcs`, no role-class election narrows them (`ShapeDraft.held_roles`).
    The families of the ratio twins it spans (`ShapeDraft.twin_families`) follow. The
    shape's members alone for a shape with no family. Reads no graph."""
    population = dict(shape.sv_arc_facts or {})
    for key in held_keys(shape):
        for sv, arcs in held_members(key).arcs.items():
            population.setdefault(sv, arcs)
    return population


def holds_family_members(shape: ShapeDraft) -> bool:
    """Whether the bound catalogue's tables have at least one member of the family `shape`
    is stamped with (`ShapeDraft.held_family`, `held_members`). False for a shape assigned no family, or one whose family the catalogue does not list. Reads no graph."""
    return shape.held_family is not None and bool(held_members(shape.held_family).arcs)


async def read_held_families(shapes: Iterable[ShapeDraft]) -> None:
    """Read the families each of `shapes` stands for (`ShapeDraft.held_family`,
    `ShapeDraft.twin_families`) into the request's memo (`held_family_memo`) off the event
    loop, so a reader that runs on it finds the family read. The phases call it before their
    first on-loop reader: the bind reads the menu's, the elected shape's among them, before
    the words it nominates read their members' names, and settling the election reads any
    the bind did not, which candidate admission, the alternates' walks and refusals read
    after it. Reads nothing with no memo bound or every family already read."""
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
    """Every member of family `key` included in the bound catalogue's tables, in table order, with
    the arcs the tables provide for it (`dfo_data_tools.indexes.origin_catalogue.serving.graph_reads.mirrored_arcs`), read once a
    request (`held_family_memo`) and shared by every request that references it (`_held_decodes`),
    with one decode at a time per family. Reads no graph. Empty when the tables have no
    member."""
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
    """The members an answer over `shape` to `query` reads from, before antichain reduction,
    and whether the code index decided them.

    The index's family when it decides `query` (an exact member set is read past, as a
    resubmit of `query` reads the index's family). Otherwise the members of the population
    `shape_member_facts` reads that the mint's graph walk confirms for `query`'s slots
    (`matches_query_slots`): the family a walk settled for the answer, the catalogue-assigned
    family beside the shape's recall when no walk settled one, or its recall alone.
    """
    members, index_sourced = shape_member_facts(replace(shape, sv_arc_facts_complete=False), query)
    if index_sourced:
        return members, True
    return {sv: m for sv, m in members.items() if matches_query_slots(m, query.slots)}, False


def role_classes_tie(shape: ShapeDraft, query: FamilyQuery) -> bool:
    """Whether the role-class election `query` runs among the members `shape` stands for
    (`shape_population_arcs`) ties, so no family of them answers the roles `query` binds
    and the walk refuses (`dfo_data_tools.indexes.statvar_members.member_groups.MemberRoleDisagreement`).

    The election is `recall_election`'s. A shape the index decides, an exact shape and a
    shape spanning ratio twins never tie. World Bank IDS disbursements to a recipient tie:
    its variables by creditor and recipient key on the financing resource, and its
    recipient totals on the creditor type, so neither role set's keys have the other's."""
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
    """One request's walks of the mint's member enumeration, kept by query and seeds.

    Search runs the walk the mint runs, through the enumerator the Datasets doors share
    (`dfo_data_tools.indexes.statvar_members.cache.shared_enumerator` unless `enumerator` is given), to learn the
    members an identity the code index does not decide resolves to, which recalled
    members cannot settle. A family including a row the index lists outside its code systems
    (`dfo_data_tools.indexes.code_index.views.members.listed_group`) is elected from the index, as the mint elects it,
    and reads no graph. Reuse the walk for the same query across a request's elected
    shape, passes and alternates.

    A first answer's walk is seeded with its recalled members and bound by
    `ROLE_CLASS_WALK_BUDGET_S`. A read failure or a crossed bound settles nothing and
    notes the lost read (`degraded_reads.note_lost_read`), as does a failed read of the
    arcs of members it adds (`elected_role_class_shape`): the answer then stands on less
    than the walk would have read, so no cache stores it. A walk cut by the budget of an
    enclosing fail-open scope (`degraded_reads.scope_budget_ran_out`) is noted as cut. A
    resubmit's walk (`resubmit`) does not take any seed and raises those errors, since no recalled
    member can answer for it.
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
        """Return the group the mint's walk resolves for `query`, seeded with `candidates`
        on a first answer, as `AUTHORITATIVE` when the walk read every candidate and
        `PROVEN` when it truncated with proof (`MemberGroup.proven_complete`).

        A first answer's walk is bound by `deadline` and by `ROLE_CLASS_WALK_BUDGET_S`,
        whichever comes first, and every graph read it makes includes that bound. It settles
        nothing, a `FAILED` resolution with no group, when it runs past that bound, when a
        graph read fails, when it truncates without proof or leaves a candidate unread, and
        when it does not find any member. The first two also note a degraded read
        (`degraded_reads.note_lost_read`), and the last, a complete family that includes
        no member under the query, says so (`MembershipResolution.no_member`). A reverse read
        with zero candidates is such a read whatever the seeds left unsettled, since the
        mint reads no seed.

        A resubmit's walk ignores `candidates`, reads its first page under `deadline` and
        its full read under `ResubmitWalk.full_read_deadline`. It raises a failed read as
        `GraphInfraError`, a read past a deadline as `TimeoutError`, and
        `MembershipTooBroadError` for a family the mint refuses as too broad: a set past
        the subject ceiling, or more members than the member cap. A query with no measured
        property and a walk whose reads leave a candidate undismissed raise
        `FamilyNotResolvableError`, as the mint refuses them, except that a walk leaving one
        a later walk can settle (`MemberGroup.undismissed_rereadable`) raises
        `GraphInfraError`, as a failed read does, since the mint answers it retryable. A
        completed walk with zero matches is the only `FAILED` resolution a resubmit returns.

        Raises `RoleSignatureError` when the walk's members declare role sets the election
        cannot order, which the mint refuses `RoleSignatureIncompatible`, and
        `FamilyNotResolvableError` when a member is at fault, which the mint refuses
        `MemberNotResolvable`. A `GraphInfraError` is kept like those refusals, so a second
        call for the query in the same request raises a fresh copy of it without walking."""
        if self._resubmit is not None:
            candidates = ()
        key = self._key(query, candidates)
        if key not in self._walked:
            try:
                walked = self._walk(query, candidates, deadline=deadline)
            except GraphInfraError as exc:
                walked = FailedWalkRead(exc)
            self._walked[key] = walked
            # Every member of a settled family is a candidate the walk confirmed, so the
            # walk seeded with that family resolves it again, so a first answer that elects
            # a family and then contains it as its shape walks once.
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
            # The reverse read under the query has no candidate, and the mint walks that
            # read alone, with no seed, so it serves no member for the identity whatever a
            # seed the walk could not settle reads.
            return WALK_FOUND_NONE
        if group.undismissed_candidates and resubmit is not None:
            if group.undismissed_rereadable:
                # A later walk can settle them, as after a failed read; the mint answers
                # the same group retryable.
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
        # A resubmit's later reads run to the bound its walk ran to, which its full read
        # extends.
        if resubmit is not None and group.full_read and resubmit.full_read_deadline is not None:
            bound = resubmit.full_read_deadline
        return MembershipResolution(
            WalkedFamily(group=group, bound=bound),
            authority,
        )


def _held_family_group(key: FamilyKey, query: FamilyQuery) -> MemberGroup | HeldRefusal:
    """The group the mint's walk resolves for `query` over family `key`. The catalogue tables
    publish the complete five-tuple (`tables_hold_five_tuple`), elected from the tables'
    arcs with no graph read (`_elect_held_family`). Elected once per catalogue-assigned family (`_HeldKey`)
    and walk key, and shared across requests using that family decode
    (`HeldMembers.groups`): the first reader elects and every reader arriving meanwhile
    waits for it. On the recorded eval build the largest family, UNHCR's 8,182 members,
    elects in about 0.23 s, so the phases call it off the event loop.

    A refusal the walk would make (`HeldRefusal`) is the entry's result, so every later
    reader reads it; any other failure clears the entry, so the next reader elects again."""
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
    """One election of `_held_family_group` through the walk's admission and election
    (`dfo_data_tools.indexes.statvar_members.enumerate.group_of_arcs`). The walk reads every variable of the five-tuple, so
    the family of the other role class joins when the tables have one. Returns the refusal
    the walk would make, as `RoleClassWalks._walk` maps it: past the member cap, role sets
    the election cannot order (`RoleSignatureError`), and a member at fault
    (`FamilyNotResolvableError`)."""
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
    """Return the family the mint resolves for `shape` for `query`, and how its members
    were decided.

    The role-class election first runs among the shape's recalled members
    (`_recalled_role_class_shape`). Recalled members can miss the members the
    mint resolves, whichever roles the query binds: a by-creditor sample with only the
    recipient bound, where the mint elects the recipient-only total; a recipient-only
    sample whose role is bound, where the mint elects a by-creditor variable that asserts
    fewer constraints. A guaranteed part of a recipient-only total with the guarantee left
    open, where the mint elects the total; and, with no flow role, a female population
    with gender left open, where the mint serves the total population. So for any shape
    the index does not decide, the mint's walk, seeded on a first answer with the
    shape's members, settles the members when `walks` and
    `arcs_graph` are given (`RoleClassWalks.family`). A settled shape has the walked
    family exactly: when the family differs from the shape's members, it replaces them,
    the arcs of a member the shape lacks are read through `arcs_graph` under the walk's
    bound, and a settled shape is named by `walked_label`. A member the walk does not
    confirm is dropped, so no later reader of the shape's members answers it, and a settled
    shape has no catalogue family (`ShapeDraft.held_family`). An exact shape
    (`ShapeDraft.sv_arc_facts_complete`) stays exact, representing the family in place of its
    members. A failed read of the members' arcs notes a degraded read
    (`degraded_reads.note_lost_read`).

    The authority is `AUTHORITATIVE` when the index decides the shape, and when the
    catalogue's tables have its five-tuple whole (`tables_hold_five_tuple`), which no walk
    could extend: no walk runs, and the tables elect the family as the walk would
    (`_held_family_group`). That election settles nothing (`FAILED`) where the walk's would
    not: past the member cap or with no member. It also settles nothing when it elects a
    member the shape does not stand for (`shape_population_arcs`), since the answer could
    then not serve what it states. Otherwise it is the walk's authority when the walk
    settles the members, and the shape's members answer: `SAMPLED` when no walk runs and
    `FAILED` when the walk, or the read of its members' arcs, settles nothing. A resolution
    the walk or the tables settled states what the mint states of the members
    (`MembershipResolution.walked`). The walk is seeded with the shape's recalled members
    (`ShapeDraft.walk_seeds`). A shape with no member runs no walk, unless the index lists
    its five-tuple (`index_lists`), whose walk elects from the index and reads no seed.

    A shape spanning the classes of a ratio family (`ShapeDraft.twin_families`) leaves the
    first election on one class (`elected_ratio_class`), and `query` is read on that
    class's five-tuple from then on, so the tables, the walk and the mint read one
    five-tuple. A caller that reads its query after this call rebuilds it from the
    returned shape.

    Raises `RoleSignatureError` when the walk meets role sets the election cannot order,
    or the asked roles cannot choose between a ratio and its twin, and
    `FamilyNotResolvableError` when it meets a member at fault: the mint refuses that
    identity, so no sample answers it."""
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
    # The shape's members keep their order, which later readers rank by, and the
    # members the walk adds follow.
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
    """Return `shape` narrowed to the role class `query` elects among the members it stands
    for (`shape_population_arcs`): its recalled members, plus the catalogue family assigned to it, if any.

    A role-bearing shape can represent members of several role sets and declares their union
    (`retrieval.facts.group_roles`). Once the bound roles are known, the members that answer are
    one role set (`shape_member_facts`). The narrowed shape has its members of that set,
    declares their roles, and takes the name of the least-constrained one, the member the
    mint serves, so every later reader sees one role signature. A shape standing for a catalogue
    family keeps the family's label (`walked_family_label`) and its stamp, and records the
    elected role set (`ShapeDraft.held_roles`), so its population is the family's members of
    that set. When none of its members is of that set it
    has the set's least-constrained member. `shape` is returned unchanged when the index
    decides the query's membership and when the election decides nothing
    (`recall_role_election`).

    A shape spanning the classes of a ratio family (`ShapeDraft.twin_families`) always
    leaves on one class (`on_ratio_class`), the one `elected_ratio_class` elects over the
    family's index rows, so recall plays no part in it."""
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
    """`shape` on the class of its ratio family `query` elects (`elected_ratio_class`,
    `on_ratio_class`) when it spans the family's classes (`spans_ratio_twins`), else
    `shape` itself. Raises `RoleSignatureError` when the asked roles cannot choose between
    the ratio and its twin (`_unelected_ratio_class`)."""
    if not spans_ratio_twins(shape):
        return shape
    return on_ratio_class(shape, elected_ratio_class(shape, query))


def on_ratio_class(shape: ShapeDraft, ratio_class: RatioClass) -> ShapeDraft:
    """`shape`, which spans the classes of a ratio family (`spans_ratio_twins`), standing
    for `ratio_class` alone: its five-tuple, denominator and roles are the class's, with no
    optional role, and its shape id is the one derive and a resubmit give that five-tuple
    (`group_ids.group_shape_id`). It keeps its members of that five-tuple and spans no
    twin. Its catalogue family (`ShapeDraft.held_family`) is the class's when the
    catalogue contains it, else none. A class other than the base takes the label its family
    reads as (`walked_family_label`) over the shape's members of the class, else over
    the members the catalogue contains for it, so it includes the base class's name only when
    neither names it. It records the id it leaves
    (`ShapeDraft.menu_shape_id`), the menu reading's.

    A class with no member in recall or the catalogue leaves the shape with no member: the
    family's rows are listed, so the mint's walk elects them from the index
    (`elected_role_class_shape`)."""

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
    """Whether `shape`'s family has a match's value, read once and kept per code.

    The members are the rows of its family that its part may answer from for a shape the
    index includes, its recalled members for any other (`five_tuple_member_facts`), read on
    the first call for a code of a constraint axis, and they have a value as
    `code_reads.reads_code` reads rows: at the code or one of its descendants on its
    property, and a measure value on a five-tuple axis where the shape's five-tuple includes
    it.
    """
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
    """Keep the family of a five-tuple and role class that reads the most of the query, and
    return the shapes that remain, in order.

    CRS flows and debt variables share a five-tuple, and so do DAC2a, DAC2b, ONE's imputed
    sectors and CRS. Each family is its shape (`derive_shapes`), and they are rival
    readings of one structural question:

    1. A family reading fewer of the query's phrases than another (`reads_fewer`) leaves.
       `phrases_read` gives the phrases each family's codes read
       (`query_phrases_read`). "Imputed multilateral ODA to basic
       education" reads the sector only on the sectors table, so DAC2a's imputed multilateral
       total leaves, and
       "net disbursements" reads a netting basis found only in CRS rows, so the debt
       family leaves. The rule applies for every pair, indexed or not. `stated_words` gives
       the query words a family's datasets state of every row it would read. The family
       reads such a word as a phrase beside a rival the index includes whose phrases match
       the word nowhere. "Bilateral ODA from Germany by recipient" reads "ODA" on DAC2a
       and on the CRS, and the CRS, whose every row is bilateral, reads "bilateral" too,
       so DAC2a, which includes core contributions to multilateral organisations, leaves. A
       stated word adds nothing beside a rival that codes it, as DAC1 reads "bilateral
       ODA" as one aid type, and nothing beside a rival the index does not include, whose
       variables can name in words what no phrase explicitly records: a debt variable by bilateral
       creditors compares with the CRS as it does without the word. `noted_words` gives
       the query words a family's datasets note (`phase_rank_bind.dataset_noted_words`).
       The family reads them beside a rival only where it reads a phrase of its codes
       that the rival does not read. "Climate ODA from Germany to Kenya" reads "climate"
       on the climate table and not on the CRS, so the table's noted "ODA" reads there
       too and the CRS, reading "ODA" alone, leaves. `"Aid attributed to donors"` reads only
       the measure on the climate table and DAC2a's imputed line alike, so the noted "aid"
       reads nothing and both stay.
    2. Between families reading the same phrases under rule 1, drop a family confirmed
       to lack data at the named places when another has data there. `series_at_places`
       checks the bound roles, returning `None` when availability is unknown:
       the part names no place, or the coverage index contains none of the family's members.
       "Other official flows from Germany to Brazil" reads alike on the CRS and DAC2b, and
       DAC2b, whose bilateral providers report only against aggregate recipients, leaves for
       the CRS. Without `series_at_places` no family leaves on this rule. Among the same
       families, one whose members' role-class election ties for the roles the part binds
       leaves when another's does not. `ties` says whether it does
       (`role_classes_tie`): no family of those members answers, and the walk refuses.
       "Disbursements to Kenya" reads alike on World Bank IDS and DAC2a, and IDS, whose
       variables by creditor and recipient and whose recipient totals differ in their
       constraint keys, leaves for DAC2a. Without `ties` no family leaves on it.
    3. Between a family the index includes and one it does not, neither reading fewer, the
       family with the stronger recall score stays. An unscored family loses to a scored
       one.

    Each rule runs among the families the rules before it keep. Reading fewer is a strict
    partial order, with a stated word too, since it counts only beside a rival that reads
    it in no phrase. Rule 2 compares all rivals that made it through rule 1, so a rival
    with data can still drop out if its role-class election ties. Recall score is a total
    order. Families that no rule separates stay for bind to choose among.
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
        """The phrases `shape`'s codes read, and its noted words where those phrases match
        one `rival`'s codes do not read."""
        phrases = phrases_read(shape)
        if noted_words is None or phrases_within(phrases, phrases_read(rival)):
            return phrases
        return phrases | noted_words(shape)

    def read(shape: ShapeDraft, rival: ShapeDraft) -> AbstractSet[str]:
        """The phrases `shape` reads beside `rival`: those its codes read, its noted words
        where it reads a phrase `rival` does not (`noted`), and, beside a rival the index
        includes, each word its datasets state that lies in no phrase `rival` reads."""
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
    """The declared-role signature every member of `member_facts` agrees on.

    Each member's `read_declared_roles()` is compared as a set, so index-sourced and
    recall-sourced populations share one agreement rule. The result follows the first
    member's order, and an empty mapping gives `("observationAbout",)`.

    Raises:
        RoleSignatureError: `member_facts` disagree on declared roles.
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
    """Every member of `member_facts` that does not declare some role in
    `role_keys`, mapped to its declared roles.

    The comparison is `dfo_data_tools.platform.vocabulary.roles.declared_role_for` alone, the same
    rule `dfo_apis.datasets.identities.adapter.check_reproducible` applies at the mint door:
    a member absent from the result declares every one of `role_keys` -- a
    key spelled as a declared property, or as a flow-axis alias placing a
    single declared role -- and a member present in it fails at least one,
    either because the key names nothing this member declares or because the
    key identifies an axis two of its declared roles share.

    Search resolves role-bearing shapes against the roles a member declares
    at read time, while the mint door resolves the identity's arm
    against the same rule. Running this before a role-keyed probe is what
    keeps the two surfaces agreeing over the roles they both answer under,
    so a candidate this door would refuse for an undeclared role is absent
    from the answer rather than served and refused later.

    An empty `role_keys` returns an empty mapping: no role is bound, so no
    member can fail one.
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
    """The members of `member_facts` no bound value contradicts, read through
    ``MemberFacts.read_constraints`` so a recall-sourced and an index-sourced member take
    the same match. Silence on a bound property passes, and only an explicit mismatch
    excludes. The result is empty when every member contradicts some bound value.
    ``standard.standard_resolve`` then refuses (`retrieve.BoundValuesUnrealisable`), and
    ``bound_value_filter`` falls back to the unfiltered group.
    """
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
    """The bound properties whose value `member` asserts outside the bound values, the
    filter's predicate (``bound_value_filter_facts``). Silence on a bound property
    is no conflict. Empty when the member passes the filter, and unbinding exactly these
    properties lets it pass."""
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
    """The protocol-generic implementation ``fully_bound_members`` (arcs) and
    ``standard.standard_resolve`` (either source) both reduce to. See
    ``fully_bound_members``'s docstring for the filter's semantics.
    """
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
    """Narrow sv_arc_facts to members whose asserted bound properties all match.

    standard_resolve's filter, over a raw arcs dict. Silence on a bound
    property counts as a partial record (see derive_shapes). Only an EXPLICIT
    contradiction excludes a member here. Fails OPEN to the original, unfiltered
    sv_arc_facts when the filter would empty the set, and reports that fallback in the
    second return value. Returns (sv_arc_facts unchanged, False) when
    bound_values is empty. engine.bind_repair's realizability check reads it, so
    a repair keeps a binding the filter empties on. standard_resolve refuses such
    a binding (`retrieve.BoundValuesUnrealisable`) and the region unbinds it and
    resolves again (`region.unrealisable`).

    The role-bearing path (retrieval.role_resolve.graph_confirm_resolve) does
    NOT call this. Its inline filter differs on purpose in three ways: it
    has no fail-open (an excluded set stays excluded, surfacing
    NoDataDraft(reason="binding_mismatch"), which the region does not unbind),
    it drops a member silent on a bound property at admission (standard_resolve
    drops those later, through ``fully_bound_members``, before it probes), and
    it drops a member whose bound property is present but unresolved
    (read_unresolved_constraints), a case this filter does not consider at
    all. All three differences are load-bearing. Do not unify the two filters
    on the strength of the seam they share here.

    A thin arcs-dict wrapper over ``bound_value_filter_facts``, the same
    protocol-generic filter ``standard_resolve`` itself reads member
    facts through (see ``shape_member_facts``) -- kept as its function,
    with this exact signature, because ``engine.bind_repair`` calls it
    directly with a raw ``sv_arc_facts`` dict and must see byte-identical
    behaviour, never a MemberFacts object.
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
    """Restrict svs to members that explicitly assert every bound property.

    A member's presence in an answer is itself a claim that it satisfies every
    bound axis. A member merely silent on one cannot stand in for one that
    asserts it, whatever its data availability. Presence-only. An
    explicit value mismatch is a separate, earlier concern (the caller's
    value filter). This only asks whether the property is asserted at all.
    Returns svs unchanged, in order, when bound_values is empty (no axis to
    satisfy). Shared by standard_resolve's entity-probe member filter and its
    no-entity representative selection, so the two agree on what "backs a
    bound claim" means -- and by engine.bind_repair's realizability check.

    A thin arcs-dict wrapper over ``fully_bound_members_facts``; see
    ``bound_value_filter``'s docstring for why this stays a separate,
    signature-stable function rather than folding into the generic one.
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
    """standard_resolve's realizability composite, in the order standard_resolve
    applies it. The fail-open value filter (bound_value_filter) runs first, then
    fully_bound_members. Non-empty means some member of
    `members` explicitly backs every bound property. Restricted to `members`
    first (a repair caller may pass a subset of a larger sv_arc_facts dict).
    standard_resolve itself always passes its full member set, so this is a
    strict generalisation, not a behaviour change. Shared with
    region.phase_rank_bind._named_value_bindings so a stand-in's bindings and the standard
    resolve path resolve these cases the same way. The role-bearing path
    (retrieval.role_resolve.graph_confirm_resolve) does not call this. See
    bound_value_filter's docstring for how its filter differs.

    strict=False (the default) keeps the fail-open branch. Bound values that
    together match zero members fall back to the unfiltered set, and a member
    merely PRESENT on the property (whether or not it matches) can satisfy the
    composite. standard_resolve() refuses that case
    (`retrieve.BoundValuesUnrealisable`), and the region then unbinds values
    and resolves again (`region.unrealisable`), so a repair keeps such a
    binding and leaves the choice of which values to drop to the region.

    strict=True additionally requires an EXPLICIT match. The value filter must
    not have fallen back (some member satisfied every bound value it
    includes, beyond not being contradicted), and that same non-fallback
    filtered set must pass fully_bound_members. Returns [] whenever the
    composite would only realise via fail-open.
    """
    scoped = {sv: sv_arc_facts[sv] for sv in members if sv in sv_arc_facts}
    filtered, fell_back = bound_value_filter(scoped, bound_values)
    if strict and fell_back:
        return []
    return fully_bound_members(list(filtered), filtered, bound_values)
