from __future__ import annotations

import copy
import re
import threading
import time
import weakref
from collections.abc import Callable, Collection, Generator, Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from concurrent.futures import Future
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import TYPE_CHECKING, NamedTuple

from dfo_apis.search.families.series.facts import (
    FiveTuple,
    read_constraints,
    read_declared_roles,
    read_name,
)
from dfo_apis.search.families.series.member_facts import (
    ArcsMemberFacts,
    IndexMemberFacts,
    MemberFacts,
    asserted_constraint_properties,
)
from dfo_apis.search.families.shape import ShapeDraft, family_label, is_role_bearing
from dfo_apis.search.families.values.measure_election import (
    RoleKeys,
    StatedMembers,
    WalkKey,
    collapse_bindings,
    identity_dataset,
    identity_document,
    identity_family,
    identity_query,
    index_decides_membership,
    index_served_rows,
    shape_part_datasets,
    shape_query,
    walk_key,
    walked_binding,
)
from dfo_apis.search.families.values.measure_families import (
    as_member_five_tuple,
    covering_family,
    index_carries_shape,
    index_five_tuples,
    logger,
    resolved_family,
    row_family,
    shape_family,
    shape_five_tuple,
)
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.models.spec.spec_id import mint_identity
from dfo_apis.search.models.terms.grammar import Expansion
from dfo_apis.search.models.terms.identity import BaseIdentity, IdentityShapeSchema
from dfo_apis.search.runtime.errors import (
    FamilyNotResolvableError,
    GraphInfraError,
    RoleSignatureError,
)
from dfo_data_tools.indexes.binding.catalogue import current_catalogue, current_source_scope
from dfo_data_tools.indexes.code_index.model.five_tuples import IndexFamily
from dfo_data_tools.indexes.code_index.model.shared import get_index, get_measure_index
from dfo_data_tools.indexes.code_index.model.types import summable_axes
from dfo_data_tools.indexes.code_index.views.members import (
    FamilyQuery,
    SourceNotInFamily,
    absence_reads_zero_over,
    absent_readings,
    canonical_identity,
    carried_properties,
    elected_invariants,
    index_decides,
    index_family,
    invariant_bindings,
    prepare_member_views,
    reports_overlapping_accounts,
    shared_pins,
)
from dfo_data_tools.indexes.code_index.views.ratio_twins import RatioClass, RatioTwins, ratio_twins
from dfo_data_tools.indexes.origin_catalogue.serving.graph_reads import mirrored_arcs
from dfo_data_tools.indexes.origin_catalogue.tables.families import FamilyKey
from dfo_data_tools.indexes.origin_catalogue.tables.origins import UN_ID_PREFIX
from dfo_data_tools.indexes.statvar_members.digest import member_family_of
from dfo_data_tools.indexes.statvar_members.reverse import SlotBinding
from dfo_data_tools.indexes.statvar_members.role_elections import (
    RoleClassElection,
    elect_role_class,
    is_unasked_identity_rate,
)
from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline
from dfo_data_tools.platform.vocabulary.declared_roles import DegenerateObservationProperties

if TYPE_CHECKING:
    from dfo_apis.search.models.spec.spec import Spec
    from dfo_apis.search.models.terms.grammar import Slot
    from dfo_apis.search.reading.matches.qualifier_match import QualifierMatch, QualifierTie
    from dfo_data_tools.indexes.code_index.model.query import CodeIndex
    from dfo_data_tools.indexes.code_index.model.types import StatVarRow
    from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import Catalogue
    from dfo_data_tools.indexes.origin_catalogue.tables.families import FamilySummary
    from dfo_data_tools.indexes.series_coverage.coverage_types import BoundRoles
    from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
    from dfo_data_tools.indexes.statvar_members.member_groups import MemberGroup


@dataclass(frozen=True)
class WalkedMembers:
    """The members Search's walk settled for the query `key` names (`walk_key`), as the
    mint states them for an identity it resolves by the same walk: `MemberGroup.members`
    are the members it serves and `MemberGroup.stated_family` the family it digests."""

    key: WalkKey
    stated: StatedMembers
    asked: WalkKey | None = None
    """The key of the query the walk ran for, when its open role keys are not the ones
    the walk elected under."""

    @classmethod
    def of(cls, query: FamilyQuery, group: MemberGroup) -> WalkedMembers:
        """`group` as the walk of `query` settled it, keyed by `query` with the open role
        keys the walk elected under (`MemberGroup.elected_open_role_keys`). A part can ask
        an open role its members do not serve, and the identity minted from the answer
        names only the served ones, so its query includes the elected keys. The mint's
        walk of that identity asks exactly those keys and elects the same members.

        For a walked family the identity names every asked axis the elected members
        declare (`role_resolve.graph_confirm_resolve`), and a member elected under one
        open key can declare a role on another the election set aside. Where those axes
        are every axis asked, the identity's query is `query` itself (`asked`), which the
        mint walks as Search did. Where they sit strictly between the elected keys and
        the asked ones, the identity's query is neither, and the walk settles nothing for
        it (`settles`)."""
        family = group.stated_family
        asked = walk_key(query)
        key = walk_key(replace(query, open_role_keys=group.elected_open_role_keys))
        return cls(
            key=key,
            stated=StatedMembers(
                served_count=len(group.members),
                family=member_family_of(family) if family is not None else None,
            ),
            asked=asked if asked != key else None,
        )

    def settles(self, query: FamilyQuery) -> bool:
        """Whether the walk settled the members `query` asks for: `query` reads as the
        walked query does under its elected open role keys (`key`) or under the ones it
        asked (`asked`)."""
        return walk_key(query) in (self.key, self.asked)

    def binding(self, prop: str, slot: SlotBinding) -> WalkedMembers:
        """These members keyed with `prop` bound by `slot`, for a walk that read `prop`
        open and whose every member asserts the value `slot` binds. The walk of the query
        binding it admits exactly those members, so it settles the same members and
        family."""

        def bound(key: WalkKey) -> WalkKey:
            five_tuple, slots, role_keys, open_role_keys = key
            rebound = {**dict(slots), prop: walked_binding(slot)}
            return five_tuple, tuple(sorted(rebound.items())), role_keys, open_role_keys

        return replace(
            self, key=bound(self.key), asked=None if self.asked is None else bound(self.asked)
        )


def stated_members(identity: BaseIdentity, walked: WalkedMembers | None) -> StatedMembers | None:
    """What a Datasets mint of `identity`, a described identity, states of its members, when
    Search knows it.

    An identity the code index decides serves the antichain-minimal rows of the family the
    index resolves (`identity_family`), and the mint digests every row of that family. Any
    other identity serves what the mint's walk settles, which Search knows when `walked` is
    the walk of the identity's query. `None` otherwise: the walk ran for another query,
    settled nothing, or did not run, or the index resolves no family or one whose role
    election ties (`DatasetFamily.tied`), so the mint walks or refuses. Search answers no
    pinned identity (`check_described_arm`)."""
    if index_decides_membership(identity):
        family = identity_family(identity)
        if family is None or (served := index_served_rows(family)) is None:
            return None
        return StatedMembers(
            served_count=len(served), family=member_family_of(row.dcid for row in family.rows)
        )
    if (
        walked is None
        or not isinstance(identity.shape, IdentityShapeSchema)
        or not walked.settles(identity_query(identity))
    ):
        return None
    return walked.stated


def declaration_version(bindings: Sequence[SlotBindingDraft], identity: BaseIdentity) -> str | None:
    """The release's code index's ``content_hash``, for a caller stating
    ``ResolvedSpec.declaration_version`` (``apply_declaration_version``).

    The hash covers the code-system and dataset declarations, so the version
    moves when either changes. It is stamped when the index decides
    `identity`'s membership (``index_decides_membership``), which the dataset
    declarations govern even for an identity that binds no code-system
    property, and when a bound property in `bindings` names a code system
    this index declares. None otherwise, matching that field's "None
    when nothing of this kind happened" contract. Non-None does not imply
    expansion added anything (see ``slot_expansions``): a flat system's
    declaration still governed the (no-op) expansion decision, and is still
    the fact this version identifies.
    """
    index = get_index()
    bound_props = collapse_bindings(bindings)
    if not index_decides_membership(identity) and not any(
        prop in index.declarations for prop in bound_props
    ):
        return None
    return index.stamp.content_hash


def apply_slot_expansions(slots: list[Slot], expansions: dict[str, Expansion]) -> list[Slot]:
    """Patch each slot whose property_dcid is a key in `expansions` (see
    slot_expansions) with its Expansion. Order-preserving and a no-op,
    slot by slot, wherever expansions has no entry for that property --
    mirrors spec_build.bind_when_slot's model_copy-per-match shape for a
    slots list.

    The one shared home for this patch: every region/*.py module that calls
    build_spec applies it through this one function, so a fix lands in one
    place instead of drifting across separate copies. Call this before
    build_spec, on the slots list that build_spec will consume.
    """
    if not expansions:
        return slots
    result = []
    for slot in slots:
        prop = slot.key.property
        if prop is not None and (expansion := expansions.get(prop.ref)) is not None:
            slot = slot.model_copy(update={"expansion": expansion})
        result.append(slot)
    return result


def apply_slot_summability(
    slots: list[Slot],
    identity: BaseIdentity,
    *,
    years: Iterable[int] | None = None,
    coverage: CoverageIndex | None = None,
    stat_vars: Collection[str] | None = None,
    bound: BoundRoles | None = None,
) -> list[Slot]:
    """Set each slot's ``summable``: whether a Datasets ``groupby`` sum over the slot
    yields a complete aggregate for the family `identity` denotes.

    True for a slot whose property is a declared-summable code system
    (``dfo_data_tools.indexes.code_index.model.types.summable_axes``, the axes the datasets door's ``groupby``
    collapses), when the dataset elected for the family (``identity_dataset``) reads an
    absent observation as zero over the answer's `years`
    (``dfo_data_tools.indexes.code_index.views.members.absence_reads_zero_over``, the reading the mint's sum applies to a
    member with no rows). A dataset declaring ``members_report_overlapping_accounts`` reads
    zero there only when each admitted member provenance has an observation in every one
    of `years` (``CoverageIndex.provenance_years``). The members judged are those
    the bound source scope admits among the filers of the read plan's member statistical variables
    `stat_vars` under its bound roles `bound` in `coverage` (`_plan_filers`), every filer
    the Datasets collapse of the same frame can judge (``dfo_apis.datasets.frames.reporter_checks.ReporterCheck``).
    Such a dataset reads not summable with no `years`, `coverage` or `stat_vars`, and where
    the collapse refuses whatever the years: an observation group a facet naming no provenance files,
    and a `StatVar` with coverage but no role names. A plan with no admitted filer
    reads not summable too, since the sum needs at least one filer and each filer must report
    every year.
    False for every other slot: one with no property, one on a code system not declared
    summable, and every slot of a family with no elected dataset or with a dataset that
    declares no absence reading, where a member with no rows refuses the sum.
    The binding does not enter. Order-preserving. ``build_spec`` calls this on every
    slots list it assembles, so every served slot includes the flag.
    """
    index = get_index()
    dataset = identity_dataset(identity)
    members: tuple[str, ...] | None = ()
    if reports_overlapping_accounts(index, dataset):
        members = _plan_filers(
            index, dataset, coverage=coverage, stat_vars=stat_vars, bound=bound or {}
        )
    summable: frozenset[str] = (
        summable_axes(index.declarations)
        if members is not None
        and absence_reads_zero_over(
            index,
            dataset,
            members=members,
            years=years,
            held_years=coverage.provenance_years if coverage is not None else None,
        )
        else frozenset()
    )
    return [
        slot.model_copy(
            update={"summable": slot.key.property is not None and slot.key.property.ref in summable}
        )
        for slot in slots
    ]


def _plan_filers(
    index: CodeIndex,
    dataset: str | None,
    *,
    coverage: CoverageIndex | None,
    stat_vars: Collection[str] | None,
    bound: BoundRoles,
) -> tuple[str, ...] | None:
    """The members of `dataset` the bound source scope admits (`_admitted_members`) that
    file an observation group of `stat_vars` under `bound` in `coverage` (``CoverageIndex.filers``).
    None, which reads not summable, with no `coverage` or `stat_vars`, when a facet naming
    no provenance files one of those observation groups, and when `coverage` has one of `stat_vars`
    with no role names, the two absences the collapse refuses whatever the years."""
    if coverage is None or stat_vars is None:
        return None
    if any(coverage.covers(sv) and sv not in coverage.role_names for sv in stat_vars):
        return None
    filers = coverage.filers(variables=stat_vars, bound=bound)
    if None in filers:
        return None
    return tuple(member for member in _admitted_members(index, dataset) if member in filers)


def _admitted_members(index: CodeIndex, dataset: str | None) -> tuple[str, ...]:
    """The member provenances of `dataset` the bound source scope admits, every member under
    no scope and under a scope admitting none, as a mint reads them
    (``dfo_data_tools.indexes.source_facts.member_folds.admitted_members``)."""
    if dataset is None:
        return ()
    members = tuple(index.provenances_of(dataset))
    scope = current_source_scope()
    if scope is None:
        return members
    return tuple(member for member in members if member in scope) or members


def apply_declaration_version(spec: Spec, bindings: Sequence[SlotBindingDraft]) -> Spec:
    """State spec.resolved.declaration_version from `bindings` and `spec`'s
    identity (see declaration_version) once build_spec has assembled `spec`, as
    engine.unit.bind.with_unit_lexicon_version states the unit lexicon version.
    A no-op, leaving spec unchanged, when
    declaration_version returns None: stamping a version is a claim that the
    index decided something, and None means it never got the chance to.

    The one shared home for this patch. See apply_slot_expansions's docstring
    for why a per-call-site copy is the bug this consolidates away. Call this
    after build_spec, on the Spec it returned.
    """
    version = declaration_version(bindings, spec.definition.identity)
    if version is None:
        return spec
    return spec.model_copy(update={"resolved": spec.resolved.stating_declaration_version(version)})


def index_member_rows(shape: ShapeDraft, index: CodeIndex) -> tuple[StatVarRow, ...]:
    """Return every row of `shape`'s family (`shape_family`), whatever dataset of it
    publishes the row. An exact elected set (`shape.sv_arc_facts_complete`) and a shape the
    index does not include (`index_carries_shape`) both read no row."""
    if shape.sv_arc_facts_complete:
        return ()
    family = shape_family(shape, index)
    return family.rows if family is not None else ()


def part_member_rows(shape: ShapeDraft, index: CodeIndex) -> tuple[StatVarRow, ...]:
    """The rows of `index_member_rows` that `shape`'s stamped datasets publish
    (`ShapeDraft.datasets`), or all of them for an unstamped shape: the members of the
    datasets its part may answer from, which `five_tuple_member_facts` reads."""
    return _published_by(index_member_rows(shape, index), shape.datasets)


def serving_member_rows(
    shape: ShapeDraft, index: CodeIndex, query: FamilyQuery
) -> tuple[tuple[str, ...] | None, tuple[StatVarRow, ...]]:
    """The datasets that serve `shape` under `query` and their rows of its five-tuple:
    the dataset of the family the index elects for `query` (`dfo_data_tools.indexes.code_index.views.members
    .index_family`, as `shape_member_facts` reads the answer's members), when it is one
    stamped on the shape. A shape stamped with one dataset is served by it, and an
    unstamped shape, or one whose query elects no stamped dataset, by every dataset its
    rows belong to (`None` for an unstamped shape). The alternate guard judges a shape by
    these rows."""
    rows = part_member_rows(shape, index)
    datasets = shape.datasets
    if datasets is None or len(datasets) <= 1:
        return datasets, rows
    try:
        family = index_family(index, query)
    except SourceNotInFamily:
        family = None
    if family is None or family.provenance not in datasets:
        return datasets, rows
    return (family.provenance,), _published_by(rows, (family.provenance,))


def _published_by(
    rows: tuple[StatVarRow, ...], datasets: tuple[str, ...] | None
) -> tuple[StatVarRow, ...]:
    """The rows of `rows` one of `datasets` publishes, or all of them for `None`."""
    if datasets is None:
        return rows
    return tuple(row for row in rows if any(dataset in row.datasets for dataset in datasets))


def exact_member_facts(shape: ShapeDraft, query: FamilyQuery) -> dict[str, MemberFacts]:
    """An exact member set as it stands, each member that is a row of the family the index
    elects for `query` including the elected dataset (`dfo_data_tools.materialise.facets.candidates.ElectedDataset`, as
    `IndexMemberFacts.read_dataset` builds it). A query the index does not decide, or whose
    election refuses, leaves every member without one."""
    exact: dict[str, MemberFacts] = {
        sv: ArcsMemberFacts(arcs=a) for sv, a in (shape.sv_arc_facts or {}).items()
    }
    try:
        family = resolved_family(get_index(), query)
    except SourceNotInFamily:
        return exact
    if family is None or family.provenance is None:
        return exact
    for row in family.rows:
        if row.dcid in exact:
            exact[row.dcid] = ArcsMemberFacts(
                arcs=(shape.sv_arc_facts or {})[row.dcid],
                dataset=IndexMemberFacts(row=row, dataset=family.provenance).read_dataset(),
            )
    return exact


@dataclass(frozen=True, slots=True, weakref_slot=True)
class HeldMembers:
    """The members of a family the catalogue contains, as `_held_members` reads them. Weakly
    referable, so `held_decodes` shares one decode while a request has it."""

    arcs: dict[str, dict]
    """Each member's arcs, in table order."""
    roles: dict[str, frozenset[str] | None]
    """Each member's declared roles (`facts.read_declared_roles`), None for a degenerate
    declaration. Empty for a subject-only family, which no role-class election narrows."""
    groups: dict[WalkKey, Future[MemberGroup | HeldRefusal]] = field(default_factory=dict)
    """The group each query elects over this family when the tables hold it whole, or the
    refusal it meets (`_held_family_group`), by walk key, held as long as the decode is.
    Guarded by `held_lock`."""


type _HeldKey = tuple[str, str, FamilyKey]
"""A held family's key: the catalogue build, the content key of the release whose DFO members
the catalogue joins (`served_content_key`), and the family."""


# One request's catalogue-family members (`_held_members`), keyed by `_HeldKey`, bounded by
# `held_family_memo` for the request's life. A plain answer reads its population three times,
# and option coverage and repair read each family-assigned shape of the menu again. On the recorded dev
# build the largest catalogue families are three BLS families of 8,248 members, whose arcs take 196
# to 236 ms and 45 to 46 MB to read (5.5 KB a member), and the UNHCR family of 8,182. A process
# memo with four such families would pin about 185 MB in a container whose loaded build
# leaves about 1.7 GiB for everything else, and a smaller one evicts a family a menu reads
# beside another. A request has each family it reads until it ends, and requests share one
# decode through `held_decodes`, so six concurrent BLS questions have one copy of each family
# where they would otherwise keep six, about 830 MB. A family is freed once no request references it. A
# decode's arcs are the catalogue's shared answers (`Catalogue.arc_answer`), so it keeps each
# member's answer alive after the catalogue's memo drops it (`frozen_arcs.ARC_ANSWERS_HELD`).
held_family_memo_var: ContextVar[dict[_HeldKey, HeldMembers] | None] = ContextVar(
    "search_held_family_memo", default=None
)


held_lock = threading.Lock()


held_decodes: weakref.WeakValueDictionary[_HeldKey, HeldMembers] = weakref.WeakValueDictionary()
"""Each held family some request still holds, by `_HeldKey`. Guarded by `held_lock`."""


held_flights: dict[_HeldKey, Future[HeldMembers]] = {}
"""Each held family being decoded, so a second reader waits for the first decode. Guarded by
`held_lock`."""


@contextmanager
def held_family_memo() -> Generator[None]:
    """Bind a fresh catalogue-family member memo (`_held_members`) for one request, or keep the
    one bound: `core.resolve_events` binds one for the request and `resolve_variable` for a
    part, which shares the request's."""
    if held_family_memo_var.get() is not None:
        yield
        return
    token = held_family_memo_var.set({})
    try:
        yield
    finally:
        held_family_memo_var.reset(token)


def held_keys(shape: ShapeDraft) -> tuple[FamilyKey, ...]:
    """The catalogue families whose members `shape` represents: its assigned family, then its
    ratio twins' (`ShapeDraft.twin_families`)."""
    held = () if shape.held_family is None else (shape.held_family,)
    return (*held, *shape.twin_families)


def narrowed_to(shape: ShapeDraft, members: dict[str, dict]) -> ShapeDraft:
    """`shape` standing for `members` alone, some of the members it stands for
    (`shape_population_arcs`). It has no catalogue family (`ShapeDraft.held_family`).
    A shape narrowed from a catalogue family's members is seeded, when walked, with the members
    among them it included before (`ShapeDraft.walk_seeds`), so the family widens what it
    stands for and never what a walk reads. A shape without an assigned family stood for its recalled
    members alone, and keeps its seeds.

    `shape` spans no ratio family's classes (`spans_ratio_twins`): such a shape keeps its
    base class's five-tuple over members of every class, so its class is elected first
    (`on_elected_ratio_class`) and its members are narrowed within that class."""
    assert not spans_ratio_twins(shape), "a ratio family's class is elected before narrowing"
    if not held_keys(shape):
        return replace(shape, sv_arc_facts=members)
    own = shape.sv_arc_facts or {}
    return replace(
        shape,
        sv_arc_facts=members,
        held_family=None,
        walk_seeds=frozenset(
            sv
            for sv in members
            if sv in own and (shape.walk_seeds is None or sv in shape.walk_seeds)
        ),
    )


def shape_constraint_values(shape: ShapeDraft) -> list[tuple[str, str]]:
    """Return each (property, value) pair asserted by a member of `shape` (a `StatVar`):
    first from
    `shape.sv_arc_facts` in member order (the recalled-member portion of
    `shape_population_arcs`), then, when a family is assigned, from its
    catalogue summary (`FamilySummary.values`). The catalogue job read those values with
    the same reader. Keep `shape`'s member order and skip arcs of other members."""
    pairs = dict.fromkeys(
        (prop, value)
        for arcs in (shape.sv_arc_facts or {}).values()
        for prop, value in read_constraints(arcs).items()
    )
    if shape.held_family is not None:
        family = current_catalogue().held_family(shape.held_family)
        if family is not None:
            pairs.update(
                dict.fromkeys(
                    (prop, value) for prop, found in family.values.items() for value in found
                )
            )
    return list(pairs)


def held_family_exact(shape: ShapeDraft) -> bool:
    """Whether the family the catalogue contains for `shape` (`ShapeDraft.held_family`) is every
    member a walk of it can elect, so its population is exact rather than a floor.

    True for a family of UN variables alone (`FamilySummary.un_only`): the UN tables include
    every admitted variable for each UN indicator. A variable from an excluded indicator
    reads as absent in the origin graph client, so a walk finds none
    outside the catalogue family. False for a family with
    a DFO or base member. The arc tables have every DFO variable but only the base variables
    a resolver index or a topic names, and the mint's walk enumerates the five-tuple over the
    whole graph, where base Data Commons can list further members: on the recorded dev
    build 5 of the 31 families that include only DFO members share a population type with a base
    family, and one family has both. Such a family is a floor a walk may extend."""
    if shape.held_family is None:
        return False
    family = current_catalogue().held_family(shape.held_family)
    return family is not None and family.un_only


def shared_held_members(memo_key: _HeldKey, catalogue: Catalogue) -> HeldMembers:
    """The decode for the family in `memo_key`, else one decode: the first
    reader decodes and every reader arriving meanwhile waits for it."""
    with held_lock:
        if (held := held_decodes.get(memo_key)) is not None:
            return held
        flight = held_flights.get(memo_key)
        if flight is None:
            flight = held_flights[memo_key] = Future()
            decoding = True
        else:
            decoding = False
    if not decoding:
        return joined(flight)
    try:
        held = _decode_held_members(memo_key[2], catalogue)
    except BaseException as exc:
        with held_lock:
            del held_flights[memo_key]
        flight.set_exception(exc)
        raise
    with held_lock:
        held_decodes[memo_key] = held
        del held_flights[memo_key]
    flight.set_result(held)
    return held


def joined[T](flight: Future[T]) -> T:
    """`flight`'s result, waited on until the bound request deadline (`bounded_deadline`) at
    most, which raises `TimeoutError` while the flight runs on, so a fail-open budget bounds
    the wait as it bounds a read."""
    deadline = bounded_deadline(None)
    return flight.result(
        timeout=None if deadline is None else max(0.0, deadline - time.monotonic())
    )


def _decode_held_members(key: FamilyKey, catalogue: Catalogue) -> HeldMembers:
    family = catalogue.held_family(key)
    arcs = (
        {}
        if family is None
        else {
            sv: found
            for sv in family.members
            if (found := mirrored_arcs(sv, catalogue=catalogue)) is not None
        }
    )
    return HeldMembers(
        arcs=arcs,
        roles={sv: _declared_or_none(found) for sv, found in arcs.items()}
        if key.role_bearing
        else {},
    )


def _declared_or_none(arcs: dict) -> frozenset[str] | None:
    try:
        return frozenset(read_declared_roles(arcs))
    except DegenerateObservationProperties:
        return None


def index_open_role_keys(query: FamilyQuery) -> frozenset[str] | None:
    """The open role keys that joined the election of the family the code index resolves
    for `query` (`DatasetFamily.role_keys` less the bound keys), or `None` when it
    resolves none.

    Asked again with these open keys alone, the index elects the same dataset, rows, keys
    and tie (`dfo_data_tools.indexes.code_index.views.members.elect_dataset`). A different subset of the requested open
    keys can elect another dataset, for example when three datasets compete."""
    family = resolved_family(get_index(), query)
    if family is None:
        return None
    return family.role_keys - query.role_keys


def matches_query_slots(member: MemberFacts, slots: Mapping[str, SlotBinding]) -> bool:
    """Whether `member` is one the graph walk confirms for `slots`: every constraint it
    asserts has a slot key specifying an allowed value, and it asserts every bound slot
    (`dfo_data_tools.indexes.statvar_members.role_elections.confirm_member`)."""
    asserted = asserted_constraint_properties(member)
    if asserted is None or not asserted <= slots.keys():
        return False
    constraints = member.read_constraints()
    for prop, binding in slots.items():
        match binding:
            case ("value", ref):
                if constraints.get(prop) != ref:
                    return False
            case ("set", refs):
                if constraints.get(prop) not in refs:
                    return False
            case _:
                if prop in asserted and prop not in constraints:
                    return False
    target_bound = slots.get("toCurrency", ("unbound",))[0] != "unbound"
    return not is_unasked_identity_rate(constraints, target_bound=target_bound)


def recall_role_election(
    recall: Mapping[str, MemberFacts], query: FamilyQuery
) -> tuple[frozenset[str], tuple[str, ...]] | None:
    """Return the role set `query` elects among `recall` and its least-constrained
    members, or `None` when the election decides nothing (`recall_election`), and when it
    ties."""
    election = recall_election(recall, query)
    if election is None or election.tied:
        return None
    roles = recall[election.members[0]].read_declared_roles()
    return frozenset(roles), election.members


def recall_election(
    recall: Mapping[str, MemberFacts], query: FamilyQuery
) -> RoleClassElection | None:
    """The role-class election `query` runs among `recall`, or `None` when it decides
    nothing.

    The election is `dfo_data_tools.indexes.statvar_members.role_elections.elect_role_class`, the one the mint's graph walk
    runs, over the recalled members that match the query's slots. It decides nothing when
    the members declare one role set, when none matches the slots, and when a member's
    role arc is degenerate."""
    try:
        roles = {sv: member.read_declared_roles() for sv, member in recall.items()}
    except DegenerateObservationProperties:
        return None
    if len({frozenset(declared) for declared in roles.values()}) <= 1:
        return None
    matching = [sv for sv, member in recall.items() if matches_query_slots(member, query.slots)]
    if not matching:
        return None
    return elect_role_class(
        {sv: recall[sv].read_constraints() for sv in matching},
        roles,
        matching,
        role_keys=query.role_keys,
        open_role_keys=query.open_role_keys,
        readings=absent_readings(get_index()),
    )


def recall_role_class(recall: dict[str, MemberFacts], query: FamilyQuery) -> dict[str, MemberFacts]:
    """Return the members of `recall` that declare the role set `query` elects
    (`recall_role_election`).

    Every recalled member of the elected role set is returned, matching the query's slots
    or not, so each caller's bound-value filter still reads the whole class. `recall`
    is returned whole when the election decides nothing."""
    elected = recall_role_election(recall, query)
    if elected is None:
        return recall
    role_set, _members = elected
    return {
        sv: member
        for sv, member in recall.items()
        if frozenset(member.read_declared_roles()) == role_set
    }


# The longest a member walk may run before Search answers from the members it serves.
ROLE_CLASS_WALK_BUDGET_S = 8.0


class MembershipAuthority(StrEnum):
    """How Search decided the members an answer reads.

    A settled authority (`AUTHORITATIVE`, `PROVEN`) means the members are the ones the
    Datasets mint resolves for the same identity, seeded on a first answer with the members
    Search recalled. An unsettled one (`SAMPLED`, `FAILED`) means Search answers from the
    available members, which the mint may omit.
    """

    AUTHORITATIVE = "authoritative"
    """The code index decides the members, the catalogue's tables hold the five-tuple whole
    (`tables_hold_five_tuple`), or the mint's walk read every candidate."""
    PROVEN = "proven"
    """The mint's walk hit its candidate window and proved that no unread candidate
    changes its members (`MemberGroup.proven_complete`)."""
    SAMPLED = "sampled"
    """No walk ran, so the members Search holds answer."""
    FAILED = "failed"
    """The walk or the read of its members' arcs settled nothing: it ran past its bound,
    a graph read failed, it truncated without proof, it left a candidate unread, or it
    found no member. The members Search holds answer."""

    @property
    def settled(self) -> bool:
        return self in (MembershipAuthority.AUTHORITATIVE, MembershipAuthority.PROVEN)


@dataclass(frozen=True)
class MembershipResolution[T]:
    """A membership answer, how Search decided it, and, when Search's walk settled it, what
    the mint states of the walked members (`WalkedMembers`)."""

    value: T
    authority: MembershipAuthority
    walked: WalkedMembers | None = None
    no_member: bool = False
    """Whether the walk, or the catalogue's tables in its place, read the family whole and
    found no member under the query: the mint serves none for the same identity. Such a
    resolution is `FAILED`, and false on every other one, including a walk that could not
    read the family."""


@dataclass(frozen=True)
class WalkedFamily:
    """The group the mint's walk resolves, and the `time.monotonic()` instant by which every
    read of that walk, and of its members' arcs after it, finishes, or `None` for no bound."""

    group: MemberGroup
    bound: float | None


WALK_FAILED: MembershipResolution[WalkedFamily | None] = MembershipResolution(
    None, MembershipAuthority.FAILED
)


WALK_FOUND_NONE: MembershipResolution[WalkedFamily | None] = MembershipResolution(
    None, MembershipAuthority.FAILED, no_member=True
)


@dataclass(frozen=True)
class ResubmitWalk:
    """How a resubmit walks. It does not take any seed and reads under the request deadline. When the
    first page truncates without proof, it reads the whole filtered set up to
    `subject_ceiling` subjects under `full_read_deadline`, as the Datasets mint does. A
    resubmit has no recalled members to answer from, so membership is a function of the
    identity alone.
    `spec_id`, the posted identity's, names the walk in its log line."""

    subject_ceiling: int
    full_read_deadline: float | None
    spec_id: str | None = None


class FailedWalkRead(NamedTuple):
    """A resubmit walk's failed graph read, kept by `RoleClassWalks` so each later call for
    the query raises a fresh copy (`fresh`). One instance raised on each call would gather
    every raise's frames in its traceback."""

    error: GraphInfraError

    def fresh(self) -> GraphInfraError:
        """A copy of `error` of the same type and arguments, chained to its cause, with no
        traceback yet."""
        copied = copy.copy(self.error)
        copied.__cause__ = self.error.__cause__
        return copied


def log_failed_walk(
    query: FamilyQuery, reason: str, *, started: float, exc: Exception | None
) -> None:
    """Log the WARNING line of a first answer's walk that settled nothing, which leaves the
    answer `membership_unverified`. `reason` is ``budget`` (a read past the walk's bound),
    ``read_failure``, ``undismissed`` (a candidate the reads left unsettled),
    ``truncated`` (a cut without proof), ``too_large`` or ``unanchored``."""
    logger.warning(
        "role_class_walk_failed reason=%s elapsed_ms=%d error=%s five_tuple=%r",
        reason,
        round((time.monotonic() - started) * 1000),
        "-" if exc is None else type(exc).__name__,
        query.five_tuple,
    )


class HeldRefusal(NamedTuple):
    """A refusal `_elect_held_family` returns, which follows from the tables and the query
    alone. Kept as a record and raised afresh by each reader (`elected_role_class_shape`),
    since an exception shared across requests would pin each reader's frames in its
    traceback."""

    error: type[RoleSignatureError | FamilyNotResolvableError] | None
    """The error each reader raises, or None past the mint's member cap, which settles
    nothing."""
    message: str


def tables_hold_five_tuple(key: FamilyKey) -> bool:
    """Whether the catalogue's tables have every variable of family `key`'s five-tuple a
    walk can elect: `key`'s family is UN variables alone (`held_family_exact`), and so is
    the family of the other role class when the tables have one. A walk reads both
    classes, and a class with a DFO or base member is a floor it may extend."""
    catalogue = current_catalogue()
    own = catalogue.held_family(key)
    other = catalogue.held_family(key._replace(role_bearing=not key.role_bearing))
    return own is not None and own.un_only and (other is None or other.un_only)


def walked_family_label(
    members: Mapping[str, dict],
    *,
    held: FamilySummary | None,
    population_type_label: str | None,
    prop_labels: Mapping[str, str],
    value_labels: Mapping[str, str],
) -> str | None:
    """The label of a shape whose membership the graph walk decides, the one rule derive,
    the mint's walk (`elected_role_class_shape`) and a resubmit
    (`promote_shape._phase_build_shape`) name such a shape by.

    `held` is the shape's family as the catalogue's tables contain it (`Catalogue.held_family`),
    and `members` maps the shape's members to their arcs in the caller's order. A member's
    name spells out its constraint values, which an unbound slot spans, so a family reads
    as its total's name (`FamilySummary.total_name`), the member asserting no constraint, and
    a multi-member UN family with no total as its population type and the values every member
    shares (`shape.family_label`), given `population_type_label`. Without an assigned catalogue family,
    several UN members read that way over their values. Otherwise the shape reads as the
    first of `members` with a name, so a catalogue family with no total and no UN membership takes
    a label that follows the caller's order, and one shape id can include the name of any of
    its members. None when no member has a name."""
    if held is not None and held.total_name is not None:
        return held.total_name
    un_family = (
        len(held.members) > 1 and held.un_only
        if held is not None
        else len(members) > 1 and all(sv.startswith(UN_ID_PREFIX) for sv in members)
    )
    if un_family and population_type_label is not None:
        return family_label(
            population_type_label=population_type_label,
            member_constraints=(
                [held.shared]
                if held is not None
                else [read_constraints(arcs) for arcs in members.values()]
            ),
            prop_labels=prop_labels,
            value_labels=value_labels,
        )
    return next(
        (name for dcid, arcs in members.items() if (name := read_name(arcs, dcid)) is not None),
        None,
    )


def _shape_held_family(shape: ShapeDraft) -> FamilySummary | None:
    """The family of `shape`'s five-tuple and role class as the bound catalogue's tables
    contain it (`Catalogue.held_family`), or None when they contain none of its members."""
    return current_catalogue().held_family(
        FamilyKey.from_shape(shape_five_tuple(shape), is_role_bearing(shape))
    )


def walked_label(shape: ShapeDraft, group: MemberGroup, members: Mapping[str, dict]) -> str:
    """The label of `shape` once the walk settles `group`, whose arcs are in `members`.

    A family listed in the catalogue keeps the label from derivation or resubmission through
    `walked_family_label` where that label names the family: its total's name or a UN
    family's shared values. Any shape keeps a label naming a member the walk elected, the
    name derive read the query's words against. A label naming no elected member names
    what the walk elected: several members read as their population type and the values
    they all share (`shape.family_label`), in the shape's property and value labels,
    and one member reads as its name. "External debt disbursements to Kenya" recalls IDS's
    IMF credit beside its recipient totals by creditor type, and the walk elects fifteen
    totals, so the answer reads as a financial flow of disbursements in place of the IMF
    credit's name. "Concessional loans to Sri Lanka" keeps the name of IDS's concessional
    debt disbursements, which the walk elects beside the other concessional debt flows."""
    held = _shape_held_family(shape)
    if held is not None and (
        shape.label == held.total_name or (len(held.members) > 1 and held.un_only)
    ):
        return shape.label
    elected = {m.stat_var: members[m.stat_var] for m in group.members if m.stat_var in members}
    if any(read_name(arcs, sv) == shape.label for sv, arcs in elected.items()):
        return shape.label
    if len(elected) > 1:
        return family_label(
            population_type_label=shape.pop_type_name or shape.pop_type_dcid,
            member_constraints=[read_constraints(arcs) for arcs in elected.values()],
            prop_labels={
                key.property_dcid: key.label for key in shape.slot_keys if key.property_dcid
            },
            value_labels=shape.value_labels or {},
        )
    return (
        walked_family_label(
            elected, held=None, population_type_label=None, prop_labels={}, value_labels={}
        )
        or shape.label
    )


def index_lists(query: FamilyQuery) -> bool:
    """Whether the index lists `query`'s five-tuple (`CodeIndex.listed_by_five_tuple`), so
    the walk elects its members from the index with no seed (`RoleClassWalks.family`)."""
    return bool(get_index().listed_by_five_tuple.get(query.five_tuple))


def spans_ratio_twins(shape: ShapeDraft) -> bool:
    """Whether `shape` stands for every role class of a ratio family
    (`ratio_twins_of`), which derive merges into one shape over the base class: it includes
    the other classes' families (`ShapeDraft.twin_families`)."""
    return bool(shape.twin_families)


def shape_ratio_twins(shape: ShapeDraft) -> RatioTwins:
    """The ratio family `shape`, which spans its classes (`spans_ratio_twins`), stands for."""
    ratio = ratio_twins_of(shape_five_tuple(shape))
    assert ratio is not None, "derive merges the classes of a ratio family alone"
    return ratio


def elected_ratio_class(shape: ShapeDraft, query: FamilyQuery) -> RatioClass:
    """The class of `shape`'s ratio family (`shape_ratio_twins`) that `query` elects.

    The role-class election (`recall_role_election`) runs over every index row of the
    family's classes (`RatioClass.rows`), the rows the listed election
    (`dfo_data_tools.indexes.code_index.views.members.listed_group`) elects from once the shape is resolved, so the
    class follows from the query and the release alone. The elected role set names its
    class (`RatioTwins.class_of`). When the election decides nothing, the class is
    `_unelected_ratio_class`'s. An exact shape (`ShapeDraft.sv_arc_facts_complete`) and a
    query the index decides leave on the base class."""
    ratio = shape_ratio_twins(shape)
    if shape.sv_arc_facts_complete or index_decides(get_index(), query):
        return ratio.base
    rows: dict[str, MemberFacts] = {
        row.dcid: IndexMemberFacts(row=row)
        for ratio_class in ratio.classes
        for row in ratio_class.rows
    }
    elected = recall_role_election(rows, query)
    if elected is None:
        return _unelected_ratio_class(shape, ratio, query)
    role_set, _members = elected
    ratio_class = ratio.class_of(tuple(role_set))
    assert ratio_class is not None, "each role set of a ratio family's rows is one class"
    return ratio_class


def _unelected_ratio_class(shape: ShapeDraft, ratio: RatioTwins, query: FamilyQuery) -> RatioClass:
    """The class a shape spanning `ratio`'s classes leaves on when the role-class election
    over their rows yields no choice: the one class with the rows that match `query`'s
    slots, the base when no row matches, so the bound values a member lacks refuse on the
    aggregate as they would on a stock.

    Raises `RoleSignatureError` when rows of two classes match: the roles cannot tell the
    ratio from its twin, as a role tie cannot tell two role sets."""
    matching = [
        ratio_class
        for ratio_class in ratio.classes
        if any(
            matches_query_slots(IndexMemberFacts(row=row), query.slots) for row in ratio_class.rows
        )
    ]
    if len(matching) > 1:
        raise RoleSignatureError(
            f"members of shape {shape.shape_id!r} matching the bound values divide by "
            f"{len(matching)} denominators the asked roles do not choose between: "
            + ", ".join(ratio_class.denominator for ratio_class in matching)
        )
    return matching[0] if matching else ratio.base


def shape_pins(shape: ShapeDraft, index: CodeIndex | None = None) -> Mapping[str, str]:
    """The code-system values every dataset `shape`'s part may answer from pins alike
    (`shape_part_datasets`): each property every such dataset's index rows of the
    five-tuple include with the same one value (`CodeIndex.dataset_pins`), mapped to it. A
    part that names a dataset reads that dataset's pins."""
    index = index or get_index()
    return shared_pins(
        index, shape_part_datasets(shape, index), as_member_five_tuple(shape_five_tuple(shape))
    )


def shape_invariants(shape: ShapeDraft, index: CodeIndex | None = None) -> Mapping[str, str]:
    """The invariants the dataset `shape`'s part names declares (`ShapeDraft.named_dataset`),
    mapped to their values, as `dfo_data_tools.indexes.code_index.views.members.elected_invariants` reads them. A part
    that names no dataset implies none. The query declares the shape's what and how slot
    keys unbound, as `shape_query` does."""
    query = replace(shape_query(shape, (), ()), source=shape.named_dataset)
    return elected_invariants(index or get_index(), query)


def canonicalise_identity(identity: BaseIdentity) -> BaseIdentity:
    """`identity` in its canonical form (`dfo_data_tools.indexes.code_index.views.members.canonical_identity`): each slot
    an invariant of the dataset the identity names fixes binds the invariant's value, and an
    identity that names no dataset keeps its bindings. Every Search door that reads a posted
    identity reads it through this function, so an identity naming a dataset posted with an
    invariant bound and one posted without mint one spec_id and elect one family. Returns
    `identity` itself when nothing changes."""
    document = identity_document(identity)
    canonical = (
        document
        if document.get("identity_version") == 2
        else canonical_identity(get_index(), document)
    )
    if canonical is document:
        return identity
    return mint_identity(canonical)[1]


def _unexported_shared_values(
    shape: ShapeDraft, bindings: Sequence[SlotBindingDraft]
) -> dict[str, str]:
    """Map each eligible open slot to the value every member's constraints assert on that
    property (`sole_shared_value`), for `bind_shared_values`."""
    members = shape.sv_arc_facts
    index = get_index()
    five_tuple = shape_five_tuple(shape)
    if (
        not members
        or shape.sv_arc_facts_complete
        or five_tuple not in index_five_tuples(index)
        or index_carries_shape(shape)
    ):
        return {}
    constraints = [ArcsMemberFacts(arcs=arcs).read_constraints() for arcs in members.values()]
    exported = carried_properties(
        index, shape_part_datasets(shape, index), as_member_five_tuple(five_tuple)
    )
    closed = {
        binding.property_dcid
        for binding in bindings
        if binding.kind in ("value", "set") or binding.evidence == "requested_all"
    }
    shared: dict[str, str] = {}
    for slot in shape.slot_keys:
        prop = slot.property_dcid
        if prop is None or prop in closed or prop not in exported:
            continue
        if (value := sole_shared_value(constraints, prop)) is not None:
            shared[prop] = value
    return shared


def sole_shared_value(constraints: Sequence[Mapping[str, str]], prop: str) -> str | None:
    """The one value every member's constraints (`read_constraints`) assert on `prop`, else
    None. A member asserting nothing on `prop`, as a family's total does, or two members
    asserting different values leave the property without a forced value."""
    values = {member.get(prop) for member in constraints}
    return next(iter(values)) if len(values) == 1 else None


def bind_shared_values(
    shape: ShapeDraft, bindings: Sequence[SlotBindingDraft]
) -> tuple[list[SlotBindingDraft], list[SlotBindingDraft]]:
    """Bind each eligible open slot to the value every member's constraints assert on that
    property (`sole_shared_value`).

    The rule applies to a shape whose five-tuple the index includes and which the index does
    not (`index_carries_shape`): debt service beside CRS flows. The mint walks the graph for
    its identity, and with every slot open the walk reads the exported family's rows too and
    runs past its candidate window. Only a property the index's rows of the five-tuple also
    include (`financialFlowType`) is bound: on it the two families include different values, so
    the shared value distinguishes this family and filters the walk. A property of this
    family alone (a guarantee status) stays open, since the recalled members can share a
    value there absent from the family's total. A slot requested in full
    (`requested_all`) stays open.

    Returns the bindings with each such slot bound as a `sole_option` value, and the
    bindings added. Both follow slot-key order."""
    return _bind_sole_options(shape, bindings, _unexported_shared_values(shape, bindings))


def bind_member_values(
    shape: ShapeDraft, bindings: Sequence[SlotBindingDraft], members: Collection[str]
) -> tuple[list[SlotBindingDraft], list[SlotBindingDraft]]:
    """`bindings` with each what or how slot of `shape` on which every `StatVar` of `members`
    has one value, by its index row, bound to that value as a `sole_option` draft, in
    place of what `bindings` drafted there, and the drafts of `bindings` that ask to see
    such a slot in full (`requested_all`).

    A part's publisher code identifies its statistical variables (`ResolveState.source_code`), so the identity
    minted from the result elects those statistical variables and no broader family: DT.TDS.DEGG.CD binds
    `idsDebtorType` to `IDSDebtorTypeGG`, where an open slot would elect total debt service
    over every debtor. The code's value replaces a value drafted from the part's words, since
    the code is exact. A member the index has no row for binds nothing.

    A slot asked in full that the members have one value on is a request they cannot
    answer: "across all debtor types" beside DT.TDS.DEGG.CD. `bindings` then return as
    drafted beside those drafts, for the caller to refuse the part."""
    shared = shared_member_values(members)
    if shared is None:
        return list(bindings), []
    bound, added = _bind_sole_options(shape, bindings, shared)
    fixed = {binding.property_dcid for binding in added}
    asked_in_full = [
        binding
        for binding in bindings
        if binding.evidence == "requested_all" and binding.property_dcid in fixed
    ]
    if asked_in_full:
        return list(bindings), asked_in_full
    return bound, []


def member_constraint_values(members: Collection[str]) -> list[Mapping[str, str]] | None:
    """The constraint values of each `StatVar` of `members`, by its index row, or None when
    `members` is empty or the index has no row for one of them."""
    index = get_index()
    rows = [index.statvar_by_dcid(dcid) for dcid in members]
    if not rows or any(row is None for row in rows):
        return None
    return [row.constraint_properties for row in rows if row is not None]


def shared_member_values(members: Collection[str]) -> dict[str, str] | None:
    """The constraint values shared by `members`, by property, or None when
    `members` is empty or the index has no row for one of them
    (`member_constraint_values`). `bind_member_values` binds a code's shape to them."""
    rows = member_constraint_values(members)
    if rows is None:
        return None
    first, *rest = rows
    return {prop: value for prop, value in first.items() if all(c.get(prop) == value for c in rest)}


def canonical_pin_bindings(
    shape: ShapeDraft, bindings: Sequence[SlotBindingDraft], role_keys: RoleKeys
) -> list[SlotBindingDraft]:
    """`bindings` in the canonical form of the identity minted from them
    (`dfo_data_tools.indexes.code_index.views.members.invariant_bindings`): each invariant slot of the dataset the part
    names that `bindings` leave unbound, or draw no draft for, bound to its value as a
    `sole_option` draft. The query is the `shape_query` of `shape`, `bindings` and
    `role_keys`, which names the dataset the source binding names, as the identity minted
    from them names it in its provenance facet. The identity minted from the result is
    canonical, and every reader of the bindings after it (option coverage, qualifier
    dispositions, a refusal's flagged identity) reads the values it binds."""
    query = shape_query(shape, bindings, role_keys.bound, open_role_keys=role_keys.open)
    return _bind_sole_options(shape, bindings, invariant_bindings(get_index(), query))[0]


def _bind_sole_options(
    shape: ShapeDraft, bindings: Sequence[SlotBindingDraft], values: Mapping[str, str]
) -> tuple[list[SlotBindingDraft], list[SlotBindingDraft]]:
    """`bindings` with each what or how slot of `shape` that `values` names bound to its
    value as a `sole_option` draft, and the drafts added, in slot-key order."""

    added = [
        SlotBindingDraft(
            axis=slot.axis,
            property_dcid=slot.property_dcid,
            kind="value",
            value_dcids=[values[slot.property_dcid]],
            evidence="sole_option",
        )
        for slot in shape.slot_keys
        if slot.property_dcid is not None
        and slot.property_dcid in values
        and slot.axis in ("what", "how")
    ]
    if not added:
        return list(bindings), []
    bound = {binding.property_dcid for binding in added}
    return [b for b in bindings if b.property_dcid not in bound] + added, added


def member_family(
    dcid: str,
    five_tuple: FiveTuple,
    constraint_properties: Collection[str],
    index: CodeIndex | None = None,
) -> IndexFamily | None:
    """The index family `StatVar` `dcid` belongs to, or None when the index does not decide
    its membership. Derive groups members by it, so a CRS member and a DAC1 member of one
    five-tuple land in different shapes, and a shape reads its family from its members
    through it (`shape_family`).

    An index row of `five_tuple` belongs to the family its provenances assign it
    (`CodeIndex.family_by_dcid`), so a dataset's rows stay together when another dataset's
    family declares fewer properties or properties that overlap it, so that the
    row's keys select neither. Another `StatVar` belongs to the family its
    `constraint_properties` select (`CodeIndex.family_of`) when they have every constraint
    property of one of its rows (`IndexFamily.covers`). That is the condition under which
    the Datasets mint resolves an identity with those slot keys through the index
    (`dfo_data_tools.indexes.code_index.views.members.index_covers_slot_keys`). A debt variable beside CRS flows lists
    none of the `crs*` properties every CRS row includes, so the graph walk decides its
    family."""
    index = index or get_index()
    member_five_tuple = as_member_five_tuple(five_tuple)
    return row_family(dcid, member_five_tuple, index) or covering_family(
        member_five_tuple, constraint_properties, index
    )


def five_tuple_families(
    five_tuple: FiveTuple, index: CodeIndex | None = None
) -> tuple[IndexFamily, ...]:
    """The index families of `five_tuple` (`CodeIndex.families_by_five_tuple`), in serving
    order. Empty for a five-tuple the index does not include."""
    return (index or get_index()).families_by_five_tuple.get(as_member_five_tuple(five_tuple), ())


def ratio_twins_of(five_tuple: FiveTuple, index: CodeIndex | None = None) -> RatioTwins | None:
    """The ratio family (`dfo_data_tools.indexes.code_index.views.ratio_twins.RatioTwins`) one of whose role classes is
    `five_tuple`, or None. The ratio's aggregate and its by-creditor twin, which divides by
    the by-creditor stock, are two classes of one family."""
    return ratio_twins(index or get_index()).get(as_member_five_tuple(five_tuple))


def prepare_index_views() -> None:
    """Loads the release's code index and measure index and builds the views of the index
    that search reads on every resolve: its five-tuples (`index_carries_five_tuple`), its
    ratio families (`ratio_twins_of`) and the member views (`dfo_data_tools.indexes.code_index.views.members.prepare_member_views`). Each is otherwise built
    by the first request that reads it, about 135 ms on the dev release's code index."""
    index = get_index()
    get_measure_index()
    index_five_tuples(index)
    ratio_twins(index)
    prepare_member_views(index)


def index_carries_five_tuple(five_tuple: FiveTuple, index: CodeIndex | None = None) -> bool:
    """Whether the release's code index has a row of `five_tuple`."""
    return five_tuple in index_five_tuples(index or get_index())


def query_phrases_read(
    holds: Callable[[QualifierMatch], bool],
    matches: Iterable[QualifierMatch],
    ties: Iterable[QualifierTie],
) -> frozenset[str]:
    """The query phrases a shape's family has a value for (`holds`, the shape's
    `held_codes`), each as its normalised text (`QualifierMatch.phrase`).

    `matches` and `ties` are the query as the shape's vocabulary reads it
    (`qualifier_match.read_by_vocabulary`), measure values included. A tie's phrase is
    read when the shape has any of its codes: "tertiary education" ties two CRS purposes,
    and a table with one of them reads the words. A phrase reads the same in every
    vocabulary that reads it, so two tables of different code systems compare by the words
    their codes cover. "ODA for basic education" reads {"oda", "basic education"} on CRS
    and {"oda"} on DAC2a. A measure word reads only on the five-tuple it names. "Grant
    equivalent ODA" reads {"grant equivalent", "oda"} on CRS grant equivalents and {"oda"}
    on DAC1 disbursements.
    """
    readings: list[tuple[str, tuple[QualifierMatch, ...]]] = [
        (match.phrase, (match,)) for match in matches
    ]
    readings += [(tie.phrase, tie.rows) for tie in ties]
    return frozenset(phrase for phrase, rows in readings if any(holds(row) for row in rows))


def phrases_within(phrases: AbstractSet[str], reader: AbstractSet[str]) -> bool:
    """Whether every phrase of `phrases` lies, as whole words, within some phrase of
    `reader`. Two vocabularies can match spans of different lengths over one text. DAC1
    reads "multilateral ODA" as one code where CRS reads "ODA", so {"oda"} lies within
    {"multilateral oda"}."""
    return all(
        any(re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", read) for read in reader)
        for phrase in phrases
    )


def reads_fewer(mine: AbstractSet[str], theirs: AbstractSet[str]) -> bool:
    """Whether `mine` lies within `theirs` (`phrases_within`) and `theirs` does not lie
    within `mine`, so the query words `theirs` reads strictly cover those `mine` reads."""
    return phrases_within(mine, theirs) and not phrases_within(theirs, mine)
