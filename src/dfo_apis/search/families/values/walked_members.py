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
    """The members Search's walk settled for the query `key` names, as the mint states them."""

    key: WalkKey
    stated: StatedMembers
    asked: WalkKey | None = None
    """The query's key when its open role keys differ from the ones the walk elected under."""

    @classmethod
    def of(cls, query: FamilyQuery, group: MemberGroup) -> WalkedMembers:
        """`group` as the walk of `query` settled it, keyed with the open role keys the walk elected
        under.

        A part can ask a role its members do not serve, while the minted identity names only served
        ones.
        """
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
        return walk_key(query) in (self.key, self.asked)

    def binding(self, prop: str, slot: SlotBinding) -> WalkedMembers:
        """These members keyed with `prop` bound by `slot`, for a walk where every member asserts
        it.
        """

        def bound(key: WalkKey) -> WalkKey:
            five_tuple, slots, role_keys, open_role_keys = key
            rebound = {**dict(slots), prop: walked_binding(slot)}
            return five_tuple, tuple(sorted(rebound.items())), role_keys, open_role_keys

        return replace(
            self, key=bound(self.key), asked=None if self.asked is None else bound(self.asked)
        )


def stated_members(identity: BaseIdentity, walked: WalkedMembers | None) -> StatedMembers | None:
    """What a Datasets mint of `identity` states of its members, when Search knows it.

    `None` when the walk ran for another query, settled nothing or did not run, or the index
    resolves no family or a role-tied one, so the mint walks or refuses.
    """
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
    """The code index's `content_hash` when a declaration governed this answer, else None.

    A declaration governs when the index decides `identity`'s membership or a bound property names a
    declared code system, even if expansion added nothing.
    """
    index = get_index()
    bound_props = collapse_bindings(bindings)
    if not index_decides_membership(identity) and not any(
        prop in index.declarations for prop in bound_props
    ):
        return None
    return index.stamp.content_hash


def apply_slot_expansions(slots: list[Slot], expansions: dict[str, Expansion]) -> list[Slot]:
    """Patch each slot that `expansions` names. Call before `build_spec`."""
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
    """Set each slot's `summable`: whether a `groupby` sum over it gives a complete aggregate.

    True only for a declared-summable code system whose elected dataset reads an absent observation
    as zero over `years`. A dataset with overlapping accounts also needs every admitted provenance
    to observe every year. It must agree with the Datasets collapse, which also refuses a facet with
    no provenance, a `StatVar` with coverage but no role names, and a plan with no admitted filer.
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
    """None, which reads as not summable, in the cases the collapse refuses whatever the years."""
    if coverage is None or stat_vars is None:
        return None
    if any(coverage.covers(sv) and sv not in coverage.role_names for sv in stat_vars):
        return None
    filers = coverage.filers(variables=stat_vars, bound=bound)
    if None in filers:
        return None
    return tuple(member for member in _admitted_members(index, dataset) if member in filers)


def _admitted_members(index: CodeIndex, dataset: str | None) -> tuple[str, ...]:
    """No scope, or a scope admitting none, admits every member, as a mint reads it."""
    if dataset is None:
        return ()
    members = tuple(index.provenances_of(dataset))
    scope = current_source_scope()
    if scope is None:
        return members
    return tuple(member for member in members if member in scope) or members


def apply_declaration_version(spec: Spec, bindings: Sequence[SlotBindingDraft]) -> Spec:
    """State `declaration_version` on `spec`. Call after `build_spec`.

    A no-op when there is none, since stamping one claims the index decided something.
    """
    version = declaration_version(bindings, spec.definition.identity)
    if version is None:
        return spec
    return spec.model_copy(update={"resolved": spec.resolved.stating_declaration_version(version)})


def index_member_rows(shape: ShapeDraft, index: CodeIndex) -> tuple[StatVarRow, ...]:
    """An exact elected set and a shape the index does not include read no row."""
    if shape.sv_arc_facts_complete:
        return ()
    family = shape_family(shape, index)
    return family.rows if family is not None else ()


def part_member_rows(shape: ShapeDraft, index: CodeIndex) -> tuple[StatVarRow, ...]:
    return _published_by(index_member_rows(shape, index), shape.datasets)


def serving_member_rows(
    shape: ShapeDraft, index: CodeIndex, query: FamilyQuery
) -> tuple[tuple[str, ...] | None, tuple[StatVarRow, ...]]:
    """The datasets that serve `shape` under `query` and their rows of its five-tuple.

    The elected dataset when the shape is stamped with it, else every dataset of its rows. `None`
    for an unstamped shape.
    """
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
    if datasets is None:
        return rows
    return tuple(row for row in rows if any(dataset in row.datasets for dataset in datasets))


def exact_member_facts(shape: ShapeDraft, query: FamilyQuery) -> dict[str, MemberFacts]:
    """An exact member set, each member of the elected family including the elected dataset.

    A query the index does not decide, or a refused election, leaves every member without one.
    """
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
    """A catalogue family's members. Weakly referable, so one decode is shared while requests use
    it.
    """

    arcs: dict[str, dict]
    roles: dict[str, frozenset[str] | None]
    """Declared roles, None if degenerate. Empty for a subject-only family."""
    groups: dict[WalkKey, Future[MemberGroup | HeldRefusal]] = field(default_factory=dict)
    """Election result or refusal per walk key, kept as long as the decode. Guarded by `held_lock`.
    """


type _HeldKey = tuple[str, str, FamilyKey]
"""Catalogue build, release content key and family."""


# One request's catalogue-family members. Large families take tens of megabytes each, so there is no
# process-wide memo: each is kept for the request, and concurrent requests share one decode through
# `held_decodes`. The arcs are the catalogue's shared answers and stay alive with them.
held_family_memo_var: ContextVar[dict[_HeldKey, HeldMembers] | None] = ContextVar(
    "search_held_family_memo", default=None
)


held_lock = threading.Lock()


held_decodes: weakref.WeakValueDictionary[_HeldKey, HeldMembers] = weakref.WeakValueDictionary()
"""Guarded by `held_lock`."""


held_flights: dict[_HeldKey, Future[HeldMembers]] = {}
"""In-progress decodes, so a second reader waits for the first. Guarded by `held_lock`."""


@contextmanager
def held_family_memo() -> Generator[None]:
    """Bind a catalogue-family memo for one request, or keep the one already bound."""
    if held_family_memo_var.get() is not None:
        yield
        return
    token = held_family_memo_var.set({})
    try:
        yield
    finally:
        held_family_memo_var.reset(token)


def held_keys(shape: ShapeDraft) -> tuple[FamilyKey, ...]:
    held = () if shape.held_family is None else (shape.held_family,)
    return (*held, *shape.twin_families)


def narrowed_to(shape: ShapeDraft, members: dict[str, dict]) -> ShapeDraft:
    """`shape` standing for `members` alone, with no catalogue family.

    A narrowed catalogue shape is seeded only with members it included before, so the family never
    widens what a walk reads. `shape` must not span ratio classes, which are elected first.
    """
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
    """The (property, value) pairs asserted by members: recalled members first, then the catalogue
    family's summary.
    """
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
    """Whether the catalogue's family is every member a walk can elect, and not only a floor.

    True only for UN-only families. The arc tables lack some base variables that a walk over the
    whole graph can find for families with DFO or base members.
    """
    if shape.held_family is None:
        return False
    family = current_catalogue().held_family(shape.held_family)
    return family is not None and family.un_only


def shared_held_members(memo_key: _HeldKey, catalogue: Catalogue) -> HeldMembers:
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
    """Wait no longer than the request deadline, so a fail-open budget bounds the wait too. Raises
    `TimeoutError` while the flight runs on.
    """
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
    """The open role keys that joined the index's election for `query`, or `None` if it resolves
    none.

    Reuse exactly these: a different subset of the requested keys can elect another dataset.
    """
    family = resolved_family(get_index(), query)
    if family is None:
        return None
    return family.role_keys - query.role_keys


def matches_query_slots(member: MemberFacts, slots: Mapping[str, SlotBinding]) -> bool:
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
    return True


def recall_role_election(
    recall: Mapping[str, MemberFacts], query: FamilyQuery
) -> tuple[frozenset[str], tuple[str, ...]] | None:
    election = recall_election(recall, query)
    if election is None or election.tied:
        return None
    roles = recall[election.members[0]].read_declared_roles()
    return frozenset(roles), election.members


def recall_election(
    recall: Mapping[str, MemberFacts], query: FamilyQuery
) -> RoleClassElection | None:
    """The mint's role-class election over the recalled members that match the query's slots.

    None when it decides nothing: one role set, no match, or a degenerate role arc.
    """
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
    """The members of `recall` in the elected role set, whether or not they match the query's slots.

    Returns `recall` whole when the election decides nothing.
    """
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
    PROVEN = "proven"
    """The walk hit its candidate window and proved that no unread candidate changes its members."""
    SAMPLED = "sampled"
    FAILED = "failed"
    """The walk settled nothing, so the members Search has answer."""

    @property
    def settled(self) -> bool:
        return self in (MembershipAuthority.AUTHORITATIVE, MembershipAuthority.PROVEN)


@dataclass(frozen=True)
class MembershipResolution[T]:
    value: T
    authority: MembershipAuthority
    walked: WalkedMembers | None = None
    no_member: bool = False
    """The family was read whole and has no member under the query, so the mint serves none."""


@dataclass(frozen=True)
class WalkedFamily:
    """`deadline` is a `time.monotonic()` instant for the walk and its arc reads, or None."""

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
    """A resubmit takes no seed, so membership depends on the identity alone. It reads under the
    request deadline, and reads the whole set, as the mint does, when the first page truncates
    without proof.
    """

    subject_ceiling: int
    full_read_deadline: float | None
    spec_id: str | None = None


class FailedWalkRead(NamedTuple):
    """A walk's failed read. Each caller raises a fresh copy, because one shared instance would
    collect every raise's frames in its traceback.
    """

    error: GraphInfraError

    def fresh(self) -> GraphInfraError:
        copied = copy.copy(self.error)
        copied.__cause__ = self.error.__cause__
        return copied


def log_failed_walk(
    query: FamilyQuery, reason: str, *, started: float, exc: Exception | None
) -> None:
    logger.warning(
        "role_class_walk_failed reason=%s elapsed_ms=%d error=%s five_tuple=%r",
        reason,
        round((time.monotonic() - started) * 1000),
        "-" if exc is None else type(exc).__name__,
        query.five_tuple,
    )


class HeldRefusal(NamedTuple):
    """A refusal kept as data and raised afresh, since a shared exception would pin readers' frames."""

    error: type[RoleSignatureError | FamilyNotResolvableError] | None
    """None past the mint's member cap, which settles nothing."""
    message: str


def tables_hold_five_tuple(key: FamilyKey) -> bool:
    """Whether the tables have every variable of the five-tuple that a walk can elect.

    Both role classes must be UN-only, since a walk reads both.
    """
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
    """The one label rule for a walked shape, shared by derive, the mint's walk and resubmit.

    A catalogue family reads as its total's name, or a UN family with no total as its population
    type and shared values. Otherwise it is the first member with a name, so it can follow the
    caller's order. None when no member has a name.
    """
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
    return current_catalogue().held_family(
        FamilyKey.from_shape(shape_five_tuple(shape), is_role_bearing(shape))
    )


def walked_label(shape: ShapeDraft, group: MemberGroup, members: Mapping[str, dict]) -> str:
    """The label of `shape` once the walk settles `group`.

    It keeps a family's catalogue label, or a label that names an elected member. Otherwise it names
    what the walk elected, so one recalled member's name does not stand for several.
    """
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
    """Whether the walk elects this query's members from the index with no seed."""
    return bool(get_index().listed_by_five_tuple.get(query.five_tuple))


def spans_ratio_twins(shape: ShapeDraft) -> bool:
    """Whether `shape` stands for every role class of a ratio family, merged over the base class."""
    return bool(shape.twin_families)


def shape_ratio_twins(shape: ShapeDraft) -> RatioTwins:
    ratio = ratio_twins_of(shape_five_tuple(shape))
    assert ratio is not None, "derive merges the classes of a ratio family alone"
    return ratio


def elected_ratio_class(shape: ShapeDraft, query: FamilyQuery) -> RatioClass:
    """The ratio class `query` elects.

    The election runs over every index row of the classes, so it follows from the query and release
    alone. An exact shape, or a query the index decides, stays on the base class.
    """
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
    """The class when the role election decides nothing: the one class whose rows match, else the
    base.

    Raises `RoleSignatureError` when two classes match, because roles cannot tell them apart.
    """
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


def shape_invariants(shape: ShapeDraft, index: CodeIndex | None = None) -> Mapping[str, str]:
    """The invariants declared by the dataset the shape's part names; none if it names none."""
    query = replace(shape_query(shape, (), ()), source=shape.named_dataset)
    return elected_invariants(index or get_index(), query)


def canonicalise_identity(identity: BaseIdentity) -> BaseIdentity:
    """`identity` with the named dataset's invariants bound.

    Every door that reads a posted identity must use this, so that posting an invariant bound or not
    mints one spec_id and elects one family.
    """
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
    """A member asserting nothing on `prop`, such as a family total, leaves no forced value."""
    values = {member.get(prop) for member in constraints}
    return next(iter(values)) if len(values) == 1 else None


def bind_shared_values(
    shape: ShapeDraft, bindings: Sequence[SlotBindingDraft]
) -> tuple[list[SlotBindingDraft], list[SlotBindingDraft]]:
    """Bind each open slot that every member's constraints give one value.

    Only for a shape the index does not include though it includes its five-tuple (debt service
    beside CRS flows), and only for properties the index's rows also have. This filters the walk,
    which would otherwise read the exported family too and overrun its candidate window. Other
    properties stay open, since a total may lack them. `requested_all` slots stay open.
    """
    return _bind_sole_options(shape, bindings, _unexported_shared_values(shape, bindings))


def bind_member_values(
    shape: ShapeDraft, bindings: Sequence[SlotBindingDraft], members: Collection[str]
) -> tuple[list[SlotBindingDraft], list[SlotBindingDraft]]:
    """Bind each what or how slot to the one value every `StatVar` of `members` has.

    A publisher code is exact, so it beats a value drafted from words and stops an open slot
    electing a broader family. A slot asked in full that has one value keeps its draft, so the
    caller can refuse the part.
    """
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
    index = get_index()
    rows = [index.statvar_by_dcid(dcid) for dcid in members]
    if not rows or any(row is None for row in rows):
        return None
    return [row.constraint_properties for row in rows if row is not None]


def shared_member_values(members: Collection[str]) -> dict[str, str] | None:
    rows = member_constraint_values(members)
    if rows is None:
        return None
    first, *rest = rows
    return {prop: value for prop, value in first.items() if all(c.get(prop) == value for c in rest)}


def canonical_pin_bindings(
    shape: ShapeDraft, bindings: Sequence[SlotBindingDraft], role_keys: RoleKeys
) -> list[SlotBindingDraft]:
    """Bind each unbound invariant slot of the named dataset, so later readers see canonical values."""
    query = shape_query(shape, bindings, role_keys.bound, open_role_keys=role_keys.open)
    return _bind_sole_options(shape, bindings, invariant_bindings(get_index(), query))[0]


def _bind_sole_options(
    shape: ShapeDraft, bindings: Sequence[SlotBindingDraft], values: Mapping[str, str]
) -> tuple[list[SlotBindingDraft], list[SlotBindingDraft]]:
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
    """The index family `StatVar` `dcid` belongs to, or None when the index does not decide it.

    An index row takes the family of its provenances, so one dataset's rows stay together. Another
    `StatVar` needs every constraint property of one row, the condition under which the Datasets
    mint resolves through the index.
    """
    index = index or get_index()
    member_five_tuple = as_member_five_tuple(five_tuple)
    return row_family(dcid, member_five_tuple, index) or covering_family(
        member_five_tuple, constraint_properties, index
    )


def five_tuple_families(
    five_tuple: FiveTuple, index: CodeIndex | None = None
) -> tuple[IndexFamily, ...]:
    return (index or get_index()).families_by_five_tuple.get(as_member_five_tuple(five_tuple), ())


def ratio_twins_of(five_tuple: FiveTuple, index: CodeIndex | None = None) -> RatioTwins | None:
    return ratio_twins(index or get_index()).get(as_member_five_tuple(five_tuple))


def prepare_index_views() -> None:
    """Load the index views at startup so the first request does not pay for building them."""
    index = get_index()
    get_measure_index()
    index_five_tuples(index)
    ratio_twins(index)
    prepare_member_views(index)


def query_phrases_read(
    holds: Callable[[QualifierMatch], bool],
    matches: Iterable[QualifierMatch],
    ties: Iterable[QualifierTie],
) -> frozenset[str]:
    """The query phrases that a shape's family has a value for, as normalised text.

    Phrases compare across vocabularies by the words they cover. A tie counts if the shape has any
    of its codes, and a measure word counts only on the five-tuple it names.
    """
    readings: list[tuple[str, tuple[QualifierMatch, ...]]] = [
        (match.phrase, (match,)) for match in matches
    ]
    readings += [(tie.phrase, tie.rows) for tie in ties]
    return frozenset(phrase for phrase, rows in readings if any(holds(row) for row in rows))


def phrases_within(phrases: AbstractSet[str], reader: AbstractSet[str]) -> bool:
    """Whole-word containment, since vocabularies match spans of different lengths over one text."""
    return all(
        any(re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", read) for read in reader)
        for phrase in phrases
    )


def reads_fewer(mine: AbstractSet[str], theirs: AbstractSet[str]) -> bool:
    return phrases_within(mine, theirs) and not phrases_within(theirs, mine)
