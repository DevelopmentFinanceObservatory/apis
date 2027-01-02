from __future__ import annotations

import logging
import threading
import weakref
from collections import Counter, defaultdict
from collections.abc import (
    Callable,
    Collection,
    Hashable,
    Iterable,
    Mapping,
    MutableMapping,
    Sequence,
)
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field, fields, replace
from operator import attrgetter
from typing import TYPE_CHECKING, Literal, cast

from dfo_apis.search.families.series.facts import FiveTuple, dcids_for, read_slot_taxonomy
from dfo_apis.search.families.series.member_facts import (
    ArcsMemberFacts,
    IndexMemberFacts,
    MemberFacts,
)
from dfo_apis.search.families.series.reading_coverage import covers
from dfo_apis.search.families.shape import ShapeDraft, declares_shape_roles, role_class
from dfo_apis.search.models.terms.identity import (
    IdentityShapeDenominatorRef,
    IdentityShapeDenominatorUnresolved,
    IdentityShapeSchema,
)
from dfo_data_tools.indexes.code_index.model.five_tuples import IndexFamily, row_five_tuple
from dfo_data_tools.indexes.code_index.model.scope_conventions import (
    BASIS_MEASURES,
    NETTING_BASIS_SLOT,
    BasisMeasure,
)
from dfo_data_tools.indexes.code_index.model.shared import get_index, per_index
from dfo_data_tools.indexes.code_index.model.types import (
    Bound,
    BoundSet,
    MeasureAxis,
    MeasurePartitionLabel,
    PartitionLabelMatch,
    PropertyBinding,
    label_for_pairs,
)
from dfo_data_tools.indexes.code_index.views.labels import (
    PRICE_BASIS_AXIS,
    is_price_basis,
    rows_held_codes,
)
from dfo_data_tools.indexes.code_index.views.members import (
    DatasetFamily,
    DatasetScope,
    FamilyQuery,
    SourceNotInFamily,
    deciding_query,
    elect_dataset,
    family_query_digest,
    index_family,
    query_family,
)
from dfo_data_tools.indexes.statvar_members.logged import UNINDEXED
from dfo_data_tools.indexes.statvar_members.types import FIVE_TUPLE_MEMBERS
from dfo_data_tools.platform.runtime.lru_memo import LruMemo

if TYPE_CHECKING:
    from dfo_apis.search.models.terms.grammar import TimeWindow
    from dfo_apis.search.reading.matches.qualifier_match import QualifierMatch
    from dfo_data_tools.indexes.code_index.model.query import CodeIndex
    from dfo_data_tools.indexes.code_index.model.types import MeasureIndex, StatVarRow


logger = logging.getLogger(__name__)


# Keyed by object id, so a weakref finaliser must remove each entry before Python reuses the id.
index_five_tuples_cache: dict[int, frozenset[FiveTuple]] = {}


def index_five_tuples(index: CodeIndex) -> frozenset[FiveTuple]:
    key = id(index)
    cached = index_five_tuples_cache.get(key)
    if cached is None:
        cached = frozenset(IndexMemberFacts(row=row).read_five_tuple() for row in index.statvars)
        index_five_tuples_cache[key] = cached
        weakref.finalize(index, index_five_tuples_cache.pop, key, None)
    return cached


# Resolved families per index object id (with the same finaliser), keyed on the slots that decide
# them (`deciding_query`). A refused election is not kept and raises each time. Oldest entries go
# first once the memo passes `_FAMILY_CACHE_SIZE` entries or `FAMILY_CACHE_ROWS` row references,
# which caps memory where an entry bound alone would not, since large families have thousands of
# rows.
_FAMILY_CACHE_SIZE = 4096


FAMILY_CACHE_ROWS = 1 << 20


@dataclass(slots=True)
class _FamilyMemo:
    families: dict[bytes, DatasetFamily | None] = field(default_factory=dict)
    rows: int = 0


index_family_cache: dict[int, _FamilyMemo] = {}


family_memo_lock = threading.Lock()


def _family_rows(family: DatasetFamily | None) -> int:
    return len(family.rows) if family is not None else 0


def resolved_family(index: CodeIndex, query: FamilyQuery) -> DatasetFamily | None:
    key = id(index)
    deciding = deciding_query(index, query)
    query_key = family_query_digest(deciding)
    with family_memo_lock:
        memo = index_family_cache.get(key)
        if memo is None:
            memo = index_family_cache[key] = _FamilyMemo()
            weakref.finalize(index, index_family_cache.pop, key, None)
        if query_key in memo.families:
            return memo.families[query_key]
    # Resolve outside the lock. Two threads may both resolve one family, and the later one wins.
    family = index_family(index, deciding)
    rows = _family_rows(family)
    if rows > FAMILY_CACHE_ROWS:
        return family
    with family_memo_lock:
        memo.rows -= _family_rows(memo.families.pop(query_key, None))
        while len(memo.families) >= _FAMILY_CACHE_SIZE or memo.rows + rows > FAMILY_CACHE_ROWS:
            memo.rows -= _family_rows(memo.families.pop(next(iter(memo.families))))
        memo.families[query_key] = family
        memo.rows += rows
    return family


def clear_family_memo() -> None:
    global held_codes_memo
    index_family_cache.clear()
    served_cache.clear()
    held_codes_memo = _new_held_codes_memo()


# The `StatVarRow` and `IdentityShapeSchema` field each `kind="shape"` measure axis reads. A
# `kind="constraint"` axis is already its key into `StatVarRow.constraint_properties`.
MEASURE_AXIS_SHAPE_FIELDS = {
    "populationType": "population_type",
    "measuredProperty": "measured_property",
    "measurementQualifier": "measurement_qualifier",
}


@dataclass(frozen=True, slots=True)
class MeasurePartition:
    """Values follow axis order, and `None` means members declare no value on that axis."""

    values: tuple[tuple[str, str | None], ...]
    members: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class MeasureElection:
    elected: MeasurePartition
    siblings: tuple[MeasurePartition, ...]


def label_for_partition(
    partition: MeasurePartition, labels: Sequence[MeasurePartitionLabel]
) -> PartitionLabelMatch | None:
    """Match authored labels to `partition.values` by subset containment.

    The largest match wins and a tie raises `ValueError`.
    """
    return label_for_pairs(
        partition.values, labels, held_codes=_members_held_codes(get_index(), partition.members)
    )


# Cached code sets per member group. A family's members run to thousands, so the cache is small.
HELD_CODES_SIZE = 64


def _new_held_codes_memo() -> Callable[
    [CodeIndex], LruMemo[tuple[str, ...], frozenset[tuple[str, str]]]
]:
    return per_index(
        lambda _index: LruMemo[tuple[str, ...], frozenset[tuple[str, str]]](HELD_CODES_SIZE)
    )


held_codes_memo = _new_held_codes_memo()


def _members_held_codes(index: CodeIndex, members: tuple[str, ...]) -> frozenset[tuple[str, str]]:
    """Empty if `index` lacks any member."""
    memo = held_codes_memo(index)
    if (found := memo.get(members)) is not None:
        return found
    rows = [index.statvar_by_dcid(dcid) for dcid in members]
    held = (
        rows_held_codes(index, [row.constraint_properties for row in rows if row is not None])
        if rows and None not in rows
        else frozenset()
    )
    memo.put(members, held)
    return held


def measure_axis_value(row: StatVarRow, axis: MeasureAxis) -> str | None:
    if axis.kind == "shape":
        return getattr(row, MEASURE_AXIS_SHAPE_FIELDS[axis.axis])
    return row.constraint_properties.get(axis.axis)


def sibling_partitions(
    elected: MeasurePartition,
    partitions: Sequence[MeasurePartition],
    axes: Sequence[MeasureAxis],
) -> tuple[MeasurePartition, ...]:
    elected_values = dict(elected.values)
    basis_axes = tuple(axis.axis for axis in axes if axis.role == "basis")
    return tuple(
        partition
        for partition in partitions
        if partition is not elected
        and all(dict(partition.values).get(axis) == elected_values.get(axis) for axis in basis_axes)
    )


def elect_default_partition(
    partitions: Sequence[MeasurePartition], axes: Sequence[MeasureAxis]
) -> MeasureElection | None:
    """Elect by each axis's `prefer` order, in declaration order.

    Unlisted values, including `None`, sort after preferred ones.
    """
    if not partitions:
        return None

    def sort_key(partition: MeasurePartition) -> tuple[int, ...]:
        values = dict(partition.values)
        ranks = []
        for axis in axes:
            value = values.get(axis.axis)
            ranks.append(axis.prefer.index(value) if value in axis.prefer else len(axis.prefer))
        return tuple(ranks)

    elected = min(partitions, key=sort_key)
    siblings = sibling_partitions(elected, partitions, axes)
    return MeasureElection(elected=elected, siblings=siblings)


# The `ShapeDraft` fields for the same three axes.
MEASURE_AXIS_DRAFT_FIELDS = {
    "populationType": "pop_type_dcid",
    "measuredProperty": "meas_prop_dcid",
    "measurementQualifier": "meas_qual_dcid",
}


# The `IdentityShapeSchema` five-tuple fields for the same three axes.
MEASURE_AXIS_ELECTED_SHAPE_FIELDS = {
    "populationType": "population_type",
    "measuredProperty": "measured_property",
    "measurementQualifier": "measurement_qualifier",
}


def _family_key(
    shape: ShapeDraft, basis_shape_axes: Sequence[MeasureAxis], index: CodeIndex
) -> tuple[object, ...]:
    """Includes the publishing datasets, so a CRS family and a DAC1 family of one five-tuple never
    merge.
    """
    return (
        shape_datasets(shape, index),
        shape.stat_type_dcid,
        shape.meas_denom_dcid,
        shape.meas_denom_unresolved,
        role_class(shape),
        shape.optional_roles,
        tuple(getattr(shape, MEASURE_AXIS_DRAFT_FIELDS[axis.axis]) for axis in basis_shape_axes),
    )


def as_member_five_tuple(five_tuple: FiveTuple) -> FiveTuple:
    return FiveTuple(
        population_type=five_tuple.population_type or None,
        measured_property=five_tuple.measured_property or None,
        stat_type=five_tuple.stat_type or None,
        measurement_qualifier=five_tuple.measurement_qualifier,
        measurement_denominator=(
            None if five_tuple.denominator_unresolved else five_tuple.measurement_denominator
        ),
        denominator_unresolved=five_tuple.denominator_unresolved,
    )


def shape_five_tuple(shape: ShapeDraft) -> FiveTuple:
    return FiveTuple(
        population_type=shape.pop_type_dcid,
        measured_property=shape.meas_prop_dcid,
        stat_type=shape.stat_type_dcid,
        measurement_qualifier=shape.meas_qual_dcid,
        measurement_denominator=shape.meas_denom_dcid,
        denominator_unresolved=shape.meas_denom_unresolved,
    )


def named_free_values(
    named: Sequence[QualifierMatch], axes: Sequence[MeasureAxis]
) -> tuple[tuple[MeasureAxis, str], ...]:
    """Basis axes, unknown code systems and axes with conflicting values are ignored."""
    free_axes = {axis.axis: axis for axis in axes if axis.role == "free"}
    values_by_axis: dict[str, set[str]] = defaultdict(set)
    for match in named:
        if match.code_system in free_axes:
            values_by_axis[match.code_system].add(match.code_dcid)
    return tuple(
        (free_axes[axis_name], next(iter(values)))
        for axis_name, values in values_by_axis.items()
        if len(values) == 1
    )


def _most_named(
    partitions: Sequence[MeasurePartition],
    rows: Sequence[Sequence[StatVarRow]],
    checks: Sequence[tuple[MeasureAxis, str]],
) -> Sequence[MeasurePartition]:
    """The partitions that include the most of the named values `checks`.

    Values the unit layer cannot convert to count first, because a price basis the elected partition
    lacks can still be served by conversion (`is_price_basis`).
    """
    carried = [
        [check for check in checks if _rows_satisfy_all(family, (check,))] for family in rows
    ]
    scores = [
        (
            sum(not is_price_basis(axis.axis, value) for axis, value in held),
            sum(is_price_basis(axis.axis, value) for axis, value in held),
        )
        for held in carried
    ]
    best = max(scores, default=(0, 0))
    if best == (0, 0):
        return partitions
    return [partition for partition, score in zip(partitions, scores, strict=True) if score == best]


_BASIS_AXES = frozenset(
    {
        "populationType",
        "measuredProperty",
        NETTING_BASIS_SLOT,
        *(row.flow_type[0] for row in BASIS_MEASURES),
    }
)


def _basis_values(
    basis: BasisMeasure, axes: Sequence[MeasureAxis]
) -> tuple[tuple[MeasureAxis, str], ...]:
    bound: dict[str, str | None] = {
        axis: getattr(basis, field, None) for axis, field in MEASURE_AXIS_SHAPE_FIELDS.items()
    }
    bound[basis.flow_type[0]] = basis.flow_type[1]
    bound[NETTING_BASIS_SLOT] = basis.netting_basis
    return tuple(
        (axis, value)
        for axis in axes
        if axis.role == "free" and (value := bound.get(axis.axis)) is not None
    )


def _rows_satisfy_all(
    rows: Iterable[StatVarRow], checks: Sequence[tuple[MeasureAxis, str]]
) -> bool:
    """Rows are read because constraint-axis values are absent from the five-tuple."""
    return any(
        all(measure_axis_value(row, axis) == value for axis, value in checks) for row in rows
    )


@dataclass(frozen=True, slots=True)
class DefaultReading:
    """`order` ranks price bases, best first. `window` is the requested years, `"latest"`, or
    `None`.
    """

    order: tuple[str, ...]
    window: TimeWindow | Literal["latest"] | None = None


def price_basis_order(measure_index: MeasureIndex, named: Collection[str]) -> tuple[str, ...]:
    """Named readings first, each with every spelling of its reading, both parts in declared order."""
    order = measure_index.reading_order(PRICE_BASIS_AXIS)
    readings = frozenset().union(*(measure_index.reading_set(value) for value in named))
    return (
        *(value for value in order if value in readings),
        *(value for value in order if value not in readings),
    )


def _reading_group_key(shape: ShapeDraft) -> tuple[object, ...]:
    return (
        shape.stat_type_dcid,
        shape.meas_denom_dcid,
        shape.meas_denom_unresolved,
        role_class(shape),
        shape.optional_roles,
        shape.pop_type_dcid,
        shape.meas_prop_dcid,
    )


def _member_reading(arcs: dict) -> tuple[object, ...]:
    facts = ArcsMemberFacts(arcs=arcs)
    return tuple(sorted(facts.read_constraints().items())), facts.read_unresolved_constraints()


def _narrowed(shape: ShapeDraft, removed: Collection[str]) -> ShapeDraft:
    """`shape` without the `removed` members. It stands for the rest alone, so it has no family."""
    arcs = {sv: a for sv, a in (shape.sv_arc_facts or {}).items() if sv not in removed}
    coverage = shape.member_coverage
    if coverage is not None:
        coverage = {sv: places for sv, places in coverage.items() if sv not in removed}
    available = {sv for sv in arcs if coverage is not None and coverage.get(sv)}
    taxonomy = shape.slot_taxonomy
    if taxonomy is not None:
        taxonomy = read_slot_taxonomy(
            slot_keys=shape.slot_keys,
            member_facts={
                sv: ArcsMemberFacts(arcs=a)
                for sv, a in arcs.items()
                if sv in available or not available
            },
        )
    return replace(
        shape,
        sv_arc_facts=arcs,
        member_coverage=coverage,
        slot_taxonomy=taxonomy,
        place_available=bool(available) if coverage is not None else shape.place_available,
        held_family=None,
        twin_families=(),
    )


def _covered_members(
    shape: ShapeDraft, better: ShapeDraft, window: TimeWindow | Literal["latest"] | None
) -> set[str]:
    coverage, better_coverage = shape.member_coverage, better.member_coverage
    if coverage is None:
        return set()
    counterparts = [
        (_member_reading(arcs), None if better_coverage is None else better_coverage.get(sv))
        for sv, arcs in (better.sv_arc_facts or {}).items()
    ]
    covered: set[str] = set()
    for sv, arcs in (shape.sv_arc_facts or {}).items():
        own = _member_reading(arcs)
        if any(
            reading == own and covers(a, coverage.get(sv), window) for reading, a in counterparts
        ):
            covered.add(sv)
    return covered


def _collapse_default_readings(
    shapes: Sequence[ShapeDraft], reading: DefaultReading
) -> tuple[ShapeDraft, ...]:
    """Remove, from shapes the index does not include, members a better-ranked price basis answers.

    A member leaves only when a higher-ranked member with the same constraint map covers it at every
    probed place and requested year. An emptied shape passes the higher score and earlier position
    to its covering shape. Unranked qualifiers take no part.
    """
    rank = {value: position for position, value in enumerate(reading.order)}
    groups: dict[tuple[object, ...], list[int]] = defaultdict(list)
    for i, shape in enumerate(shapes):
        if shape.sv_arc_facts and shape.meas_qual_dcid in rank and not index_carries_shape(shape):
            groups[_reading_group_key(shape)].append(i)

    removed: dict[int, set[str]] = defaultdict(set)
    covered_by: dict[int, int] = {}
    for indices in groups.values():
        for b_i in indices:
            b_rank = rank[cast("str", shapes[b_i].meas_qual_dcid)]
            better = sorted(
                (i for i in indices if rank[cast("str", shapes[i].meas_qual_dcid)] < b_rank),
                key=lambda i: rank[cast("str", shapes[i].meas_qual_dcid)],
            )
            for a_i in better:
                covered = _covered_members(shapes[b_i], shapes[a_i], reading.window)
                if covered:
                    removed[b_i] |= covered
                    covered_by.setdefault(b_i, a_i)

    # Follow `covered_by` to a surviving shape, since the covering shape may be emptied too.
    emptied = {
        i for i, members in removed.items() if members >= (shapes[i].sv_arc_facts or {}).keys()
    }
    merged: dict[int, list[int]] = defaultdict(list)
    for b_i in emptied:
        a_i = covered_by[b_i]
        while a_i in emptied:
            a_i = covered_by[a_i]
        merged[a_i].append(b_i)

    survivors: list[ShapeDraft | None] = [None] * len(shapes)
    for i, shape in enumerate(shapes):
        if i in emptied:
            continue
        if removed.get(i):
            shape = _narrowed(shape, removed[i])
        family = [i, *merged.get(i, ())]
        scores = [
            s.representative_score
            for s in (shapes[j] for j in family)
            if s.representative_score is not None
        ]
        recalled = any(shapes[j].recalled for j in family)
        if scores and max(scores) != shape.representative_score:
            shape = replace(shape, representative_score=max(scores))
        if recalled != shape.recalled:
            shape = replace(shape, recalled=recalled)
        survivors[min(family)] = shape
    return tuple(shape for shape in survivors if shape is not None)


def collapse_measure_families(
    shapes: Sequence[ShapeDraft],
    index: CodeIndex,
    axes: Sequence[MeasureAxis],
    named: Sequence[QualifierMatch] = (),
    *,
    reading: DefaultReading | None = None,
    basis: BasisMeasure | None = None,
) -> tuple[ShapeDraft, ...]:
    """Collapse indexed shape families to the partition that best matches the query.

    `reading=None` skips the default price-basis reading, for a leg that left a price-basis phrase
    unread. Only shapes the index includes compete in the election, and named values steer it before
    the declared default. `basis` counts as the query's words when they name no basis. There is no
    election without a shape axis or with a constraint basis axis, because grouping could then merge
    different measures. The survivor takes the family's strongest score and that member's position.
    """
    if reading is not None:
        shapes = _collapse_default_readings(shapes, reading)
    shape_axes = [axis for axis in axes if axis.kind == "shape"]
    if not shape_axes:
        return tuple(shapes)
    if any(axis.kind == "constraint" and axis.role == "basis" for axis in axes):
        return tuple(shapes)

    basis_shape_axes = [axis for axis in shape_axes if axis.role == "basis"]
    groups: dict[tuple[object, ...], list[int]] = defaultdict(list)
    targets: dict[int, tuple[StatVarRow, ...]] = {}
    survivors: list[ShapeDraft | None] = [None] * len(shapes)

    for i, shape in enumerate(shapes):
        if not index_carries_shape(shape, index):
            survivors[i] = shape
            continue
        family = shape_family(shape, index)
        targets[i] = family.rows if family is not None else ()
        groups[_family_key(shape, basis_shape_axes, index)].append(i)

    checks = named_free_values(named, axes)
    if basis is not None and all(axis.axis not in _BASIS_AXES for axis, _value in checks):
        checks = (*checks, *_basis_values(basis, axes))

    for indices in groups.values():
        partitions = tuple(
            MeasurePartition(
                values=tuple(
                    (axis.axis, getattr(shapes[i], MEASURE_AXIS_DRAFT_FIELDS[axis.axis]))
                    for axis in shape_axes
                ),
                members=(str(i),),
            )
            for i in indices
        )
        steered = _most_named(partitions, [targets[int(p.members[0])] for p in partitions], checks)
        election = elect_default_partition(steered, shape_axes)
        assert election is not None  # indices, and so partitions, is never empty here
        survivor_index = int(election.elected.members[0])
        # The family's strongest retrieval evidence and its list position, whichever member the axis
        # election keeps. Ties keep the earliest index. An unscored family keeps None.
        scored_indices = [i for i in indices if shapes[i].representative_score is not None]
        best_index = (
            max(
                scored_indices,
                key=lambda i: cast("float", shapes[i].representative_score),
            )
            if scored_indices
            else survivor_index
        )
        best_score = shapes[best_index].representative_score
        survivor = shapes[survivor_index]
        # The survivor counts as recalled if any sibling was, even one that lost.
        group_recalled = any(shapes[i].recalled for i in indices)
        score_changed = survivor.representative_score != best_score
        recalled_changed = survivor.recalled != group_recalled
        if score_changed and recalled_changed:
            survivor = replace(survivor, representative_score=best_score, recalled=group_recalled)
        elif score_changed:
            survivor = replace(survivor, representative_score=best_score)
        elif recalled_changed:
            survivor = replace(survivor, recalled=group_recalled)
        survivors[best_index] = survivor

    return tuple(shape for shape in survivors if shape is not None)


def shape_carries_measure_value(
    shape: ShapeDraft, index: CodeIndex, axis: MeasureAxis, value: str
) -> bool:
    family = shape_family(shape, index)
    if family is None or not family.rows:
        return False
    if axis.kind == "shape":
        return measure_axis_value(family.rows[0], axis) == value
    return _rows_satisfy_all(family.rows, ((axis, value),))


@dataclass(frozen=True, slots=True)
class MeasureFamilyElection:
    """`forced` and `dropped` partition the same open constraint axes."""

    elected: MeasurePartition
    siblings: tuple[MeasurePartition, ...]
    forced: tuple[tuple[str, str], ...]
    dropped: tuple[str, ...]


def _measure_family_free_fields(axes: Sequence[MeasureAxis]) -> frozenset[str]:
    """Only declared shape axes may vary across a family."""
    named = {MEASURE_AXIS_SHAPE_FIELDS[axis.axis] for axis in axes if axis.kind == "shape"}
    return frozenset(f.name for f in fields(FiveTuple)) - named


def _holds_fields(facts: IndexMemberFacts, held: Sequence[tuple[str, str | None]]) -> bool:
    five_tuple = facts.read_five_tuple()
    return all(getattr(five_tuple, name) == value for name, value in held)


_five_tuple_and_roles = attrgetter(*FIVE_TUPLE_MEMBERS, "observation_properties")


def _measure_family_rows(
    shape: ShapeDraft,
    index: CodeIndex,
    axes: Sequence[MeasureAxis],
    query: FamilyQuery,
) -> tuple[StatVarRow, ...]:
    """Index rows matching this shape's non-measure identity and `query`'s bounds.

    Bound values on measure axes are ignored, so a named value cannot hide siblings. Rows of sibling
    five-tuples that differ on a free measure axis count, and may declare the measure axes, which
    `mint_sibling_identity` adds. The dataset is elected per five-tuple, as the mint does, so one
    five-tuple's role class does not narrow another's. A shape the index does not include has none.
    """
    target = shape_five_tuple(shape)
    if not index_carries_shape(shape, index):
        return ()
    family = query_family(index, query)
    if family is None:
        return ()
    held = [(name, getattr(target, name)) for name in _measure_family_free_fields(axes)]
    axis_names = {axis.axis for axis in axes}
    constraints: dict[str, PropertyBinding] = {
        prop: (Bound(values[0]) if len(values) == 1 else BoundSet(frozenset(values)))
        for prop, values in query_bound_values(query).items()
        if prop not in axis_names
    }
    datasets = frozenset(family.datasets)
    if query.source in datasets:
        datasets = frozenset({query.source})
    own_keys = query.slots.keys()
    sibling_keys = own_keys | axis_names

    def permitted_keys(row: StatVarRow) -> AbstractSet[str] | None:
        facts = IndexMemberFacts(row=row)
        if not _holds_fields(facts, held) or not declares_shape_roles(
            shape, facts.read_declared_roles()
        ):
            return None
        return own_keys if row_five_tuple(row) == query.five_tuple else sibling_keys

    permitted: dict[tuple[object, ...], AbstractSet[str] | None] = {}
    matched: list[StatVarRow] = []
    by_five_tuple: dict[tuple[object, ...], list[StatVarRow]] = defaultdict(list)
    for row in index.filter(constraints):
        if datasets.isdisjoint(row.datasets):
            continue
        kind = _five_tuple_and_roles(row)
        if kind not in permitted:
            permitted[kind] = permitted_keys(row)
        keys = permitted[kind]
        if keys is not None and row.constraint_properties.keys() <= keys:
            matched.append(row)
            by_five_tuple[kind[:-1]].append(row)
    try:
        elected = {
            row.dcid
            for rows in by_five_tuple.values()
            for row in elect_dataset(
                index, rows, replace(query, five_tuple=row_five_tuple(rows[0]))
            ).rows
        }
    except SourceNotInFamily as exc:
        log_refused_election(exc)
        return ()
    return tuple(row for row in matched if row.dcid in elected)


def log_refused_election(exc: SourceNotInFamily) -> None:
    """Name the source only where the code index declares it: any other may be caller text."""
    index = get_index()
    source = exc.source if index.dataset_of(exc.source) in index.datasets else UNINDEXED
    logger.warning(
        "dataset election refused: no matching row is published by %r (candidates %r)",
        source,
        exc.candidates,
    )


def query_bound_values(query: FamilyQuery) -> dict[str, list[str]]:
    values: dict[str, list[str]] = {}
    for prop, binding in query.slots.items():
        match binding:
            case ("value", ref):
                values[prop] = [ref]
            case ("set", refs):
                values[prop] = list(refs)
    return values


MeasureFamilyCacheKey = tuple[
    FiveTuple,
    tuple[str, ...] | None,
    frozenset[str],
    tuple[tuple[str, tuple[str, ...]], ...],
    str | None,
    frozenset[str],
    frozenset[str],
    DatasetScope | None,
]


def measure_family_cache_key(
    shape: ShapeDraft, axes: Sequence[MeasureAxis], query: FamilyQuery
) -> MeasureFamilyCacheKey:
    """Must key every input `_measure_family_rows` reads. Order is irrelevant, so keys are sorted."""
    axis_names = {axis.axis for axis in axes}
    filtered = tuple(
        sorted(
            (prop, tuple(sorted(values)))
            for prop, values in query_bound_values(query).items()
            if prop not in axis_names
        )
    )
    return (
        shape_five_tuple(shape),
        shape.declared_roles,
        shape.optional_roles,
        filtered,
        query.source,
        query.role_keys,
        query.open_role_keys,
        query.scope,
    )


def measure_family_partitions(
    shape: ShapeDraft,
    index: CodeIndex,
    axes: Sequence[MeasureAxis],
    query: FamilyQuery,
    *,
    cache: MutableMapping[MeasureFamilyCacheKey, tuple[MeasurePartition, ...]] | None = None,
) -> tuple[MeasurePartition, ...]:
    """Group matching rows into partitions across declared measure axes.

    Partitions reflect the served rows, never the query's preferred election.
    """
    if cache is not None:
        key = measure_family_cache_key(shape, axes, query)
        if key not in cache:
            cache[key] = measure_family_partitions(shape, index, axes, query)
        return cache[key]
    memo = _index_measure_families(index)
    exact = _measure_family_memo_key(shape, index, axes, query)
    found = memo.get(exact)
    if found is None:
        found = measure_family_partitions_uncached(shape, index, axes, query)
        memo.put(exact, found)
    return found


MEASURE_FAMILY_MEMO_ENTRIES = 256


@per_index
def _index_measure_families(
    _index: CodeIndex,
) -> LruMemo[Hashable, tuple[MeasurePartition, ...]]:
    return LruMemo(MEASURE_FAMILY_MEMO_ENTRIES)


def _measure_family_memo_key(
    shape: ShapeDraft, index: CodeIndex, axes: Sequence[MeasureAxis], query: FamilyQuery
) -> Hashable:
    """Must key every input of the rows and the partition grouping apart from the index."""
    return (
        tuple(axes),
        index_carries_shape(shape, index),
        shape_five_tuple(shape),
        shape.declared_roles,
        shape.optional_roles,
        query.five_tuple,
        tuple(sorted(query.slots.items())),
        query.source,
        query.role_keys,
        query.open_role_keys,
        query.scope,
    )


def measure_family_partitions_uncached(
    shape: ShapeDraft,
    index: CodeIndex,
    axes: Sequence[MeasureAxis],
    query: FamilyQuery,
) -> tuple[MeasurePartition, ...]:
    rows = _measure_family_rows(shape, index, axes, query)
    if not rows:
        return ()

    axis_names = tuple(axis.axis for axis in axes)
    grouped: dict[tuple[str | None, ...], list[str]] = defaultdict(list)
    for row in rows:
        grouped[tuple(measure_axis_value(row, axis) for axis in axes)].append(row.dcid)
    return tuple(
        MeasurePartition(values=tuple(zip(axis_names, key, strict=True)), members=tuple(dcids))
        for key, dcids in grouped.items()
    )


def partition_for_values(
    partitions: Sequence[MeasurePartition], values: Mapping[str, str | None]
) -> MeasurePartition | None:
    """Exact match, where `None` matches only `None`. Pass observed values, not query bounds, which
    cannot tell an observed `None` from an open axis.
    """
    for partition in partitions:
        if dict(partition.values) == dict(values):
            return partition
    return None


def observed_measure_values(
    axes: Sequence[MeasureAxis], members: Sequence[MemberFacts]
) -> MeasurePartition | None:
    """The values all members share, or `None` if there are none or they disagree. A `None` on an
    axis is itself a value.
    """
    if not members:
        return None

    def _values(member: MemberFacts) -> dict[str, str | None]:
        five_tuple = member.read_five_tuple()
        constraints = member.read_constraints()
        return {
            axis.axis: (
                getattr(five_tuple, MEASURE_AXIS_SHAPE_FIELDS[axis.axis])
                if axis.kind == "shape"
                else constraints.get(axis.axis)
            )
            for axis in axes
        }

    first, *rest = (_values(member) for member in members)
    if any(candidate != first for candidate in rest):
        return None
    return MeasurePartition(
        values=tuple((axis.axis, first[axis.axis]) for axis in axes), members=()
    )


def observed_measure_family(
    shape: ShapeDraft,
    index: CodeIndex,
    axes: Sequence[MeasureAxis],
    query: FamilyQuery,
    members: Sequence[MemberFacts],
    *,
    cache: MutableMapping[MeasureFamilyCacheKey, tuple[MeasurePartition, ...]] | None = None,
) -> tuple[MeasurePartition | None, tuple[MeasurePartition, ...]]:
    """The observed partition and its basis-compatible siblings, or `(None, ())`."""
    observed = observed_measure_values(axes, members)
    if observed is None:
        return None, ()
    partitions = measure_family_partitions(shape, index, axes, query, cache=cache)
    partition = partition_for_values(partitions, dict(observed.values))
    if partition is None:
        return None, ()
    return partition, sibling_partitions(partition, partitions, axes)


def synthetic_shape_for_identity(shape: IdentityShapeSchema) -> ShapeDraft:
    """A shape for measure-family election only: missing strings are `""` and slots are empty."""
    denominator = shape.measurement_denominator
    return ShapeDraft(
        shape_id="",
        label="",
        pop_type_dcid=shape.population_type or "",
        meas_prop_dcid=shape.measured_property or "",
        stat_type_dcid=shape.stat_type or "",
        meas_qual_dcid=shape.measurement_qualifier,
        meas_denom_dcid=(
            denominator.ref if isinstance(denominator, IdentityShapeDenominatorRef) else None
        ),
        meas_denom_unresolved=isinstance(denominator, IdentityShapeDenominatorUnresolved),
        slot_keys=(),
        # A posted identity was never recalled or scored.
        recalled=False,
        retrieved=False,
    )


@dataclass(frozen=True, slots=True)
class OpenAxisFact:
    """Each served member's value on one open constraint axis.

    Keyed by member, so a union over overlapping sets counts each once. `bound` marks an axis the
    definition binds to several codes or to one with codes inside it.
    """

    property: str
    member_values: Mapping[str, str | None]
    value_names: dict[str, str] = field(default_factory=dict, compare=False)
    bound: bool = False

    @property
    def values(self) -> frozenset[str | None]:
        return frozenset(self.member_values.values())

    @property
    def undeclared_count(self) -> int:
        return sum(1 for value in self.member_values.values() if value is None)

    def value_counts(self) -> Counter[str]:
        return Counter(value for value in self.member_values.values() if value is not None)


def open_constraint_axes(
    bound_values: Mapping[str, list[str]],
    members: Mapping[str, MemberFacts],
    *,
    value_labels: Mapping[str, str],
) -> tuple[OpenAxisFact, ...]:
    """The members' constraint axes in first-observed order.

    A member with no resolved value counts as `None`.
    """
    member_constraints = {dcid: m.read_constraints() for dcid, m in members.items()}
    order: list[str] = []
    seen: set[str] = set()
    for dcid, m in members.items():
        for prop in (*member_constraints[dcid], *m.read_unresolved_constraints()):
            if prop not in seen:
                seen.add(prop)
                order.append(prop)
    facts = []
    for prop in order:
        member_values = {
            dcid: constraints.get(prop) for dcid, constraints in member_constraints.items()
        }
        facts.append(
            OpenAxisFact(
                property=prop,
                member_values=member_values,
                value_names={
                    v: label
                    for v in member_values.values()
                    if v is not None and (label := value_labels.get(v)) is not None
                },
                bound=prop in bound_values,
            )
        )
    return tuple(facts)


# Each family's served rows, by family object id and dropped with the family. It keeps row
# references rather than a dcid set, which would cost far more memory per row.
served_cache: dict[int, tuple[tuple[StatVarRow, ...] | None, bool]] = {}


def shape_slot_properties(shape: ShapeDraft) -> frozenset[str]:
    return frozenset(
        slot.property_dcid
        for slot in shape.slot_keys
        if slot.property_dcid is not None and slot.axis in ("what", "how")
    )


def shape_family(shape: ShapeDraft, index: CodeIndex | None = None) -> IndexFamily | None:
    """The index family `shape` is built from, or None for a shape the index does not include.

    A shape with recalled members reads the family those members belong to, not the one its slot
    keys select, so one dataset's rows stay together. Members of two families give None, as neither
    family's rows stand in for the other's.
    """
    index = index or get_index()
    member_five_tuple = as_member_five_tuple(shape_five_tuple(shape))
    if not shape.sv_arc_facts:
        return index.family_of(member_five_tuple, shape_slot_properties(shape))
    families = {
        id(family): family
        for dcid, arcs in shape.sv_arc_facts.items()
        if (
            family := row_family(dcid, member_five_tuple, index)
            or covering_family(member_five_tuple, dcids_for(arcs, "constraintProperties"), index)
        )
        is not None
    }
    return next(iter(families.values())) if len(families) == 1 else None


def shape_datasets(shape: ShapeDraft, index: CodeIndex | None = None) -> tuple[str, ...]:
    family = shape_family(shape, index)
    return family.datasets if family is not None else ()


def row_family(dcid: str, member_five_tuple: FiveTuple, index: CodeIndex) -> IndexFamily | None:
    family = index.family_by_dcid.get(dcid)
    return family if family is not None and family.five_tuple == member_five_tuple else None


def covering_family(
    member_five_tuple: FiveTuple, constraint_properties: Collection[str], index: CodeIndex
) -> IndexFamily | None:
    keys = frozenset(constraint_properties)
    family = index.family_of(member_five_tuple, keys)
    return family if family is not None and family.covers(keys) else None


def index_carries_shape(shape: ShapeDraft, index: CodeIndex | None = None) -> bool:
    """Whether the release's code index includes `shape` and so describes its slot values.

    False for recalled members whose constraint keys cover no index row, such as debt measures
    beside CRS flows.
    """
    index = index or get_index()
    if shape_five_tuple(shape) not in index_five_tuples(index):
        return False
    return not shape.sv_arc_facts or shape_family(shape, index) is not None
