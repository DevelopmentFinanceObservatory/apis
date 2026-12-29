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


# Cache index five-tuples by object id. A weakref finaliser removes each entry
# before Python can reuse its id. This O(1) check avoids a full index scan for
# shapes the index does not include.
index_five_tuples_cache: dict[int, frozenset[FiveTuple]] = {}


def index_five_tuples(index: CodeIndex) -> frozenset[FiveTuple]:
    key = id(index)
    cached = index_five_tuples_cache.get(key)
    if cached is None:
        cached = frozenset(IndexMemberFacts(row=row).read_five_tuple() for row in index.statvars)
        index_five_tuples_cache[key] = cached
        weakref.finalize(index, index_five_tuples_cache.pop, key, None)
    return cached


# Cache each family the index resolves, by index object id, with the same finaliser, and
# by the slots that decide it (`dfo_data_tools.indexes.code_index.views.members.deciding_query`), so unbound slots no
# row declares share one entry. One answer resolves its family as it is materialised,
# counted, and finalised, and each resolution scans every index row. An election that
# refuses raises each time, as its outcome is not kept. Oldest entries go first once the
# memo has `_FAMILY_CACHE_SIZE` entries or `FAMILY_CACHE_ROWS` row references in all.
# A key is a 32-byte digest of the deciding query (`family_query_digest`), so an entry costs its
# rows plus a constant, whatever the query binds.
# Each entry contains a tuple of references to rows the index owns, 8 bytes a row, so the row
# bound caps the memo near 8 MiB: about 80 copies of the dev release's code index's largest family
# (12,771 of its 22,208 rows), where the entry bound alone allowed 4,096 copies (400 MiB). Each
# family's served rows (`_family_served`) are kept beside it, as the family's tuple where
# the antichain keeps every row. Filled to the row bound with the dev release's families (796
# families, 1,046,919 rows), the two memos use 8.9 MiB under tracemalloc.
_FAMILY_CACHE_SIZE = 4096


FAMILY_CACHE_ROWS = 1 << 20


@dataclass(slots=True)
class _FamilyMemo:
    """One index's resolved families, in insertion order, with their member rows."""

    families: dict[bytes, DatasetFamily | None] = field(default_factory=dict)
    rows: int = 0


index_family_cache: dict[int, _FamilyMemo] = {}


family_memo_lock = threading.Lock()


def _family_rows(family: DatasetFamily | None) -> int:
    return len(family.rows) if family is not None else 0


def resolved_family(index: CodeIndex, query: FamilyQuery) -> DatasetFamily | None:
    """`dfo_data_tools.indexes.code_index.views.members.index_family` for `query`, read once per index."""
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
    # Resolve outside the lock: two threads may both resolve one family, and the later
    # one replaces the earlier's entry.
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
    """Forget every family `resolved_family` keeps, with each family's served rows and the
    codes inferred from each member set's constraints."""
    global held_codes_memo
    index_family_cache.clear()
    served_cache.clear()
    held_codes_memo = _new_held_codes_memo()


# Which StatVarRow field, and the IdentityShapeSchema field of the same name, a
# `kind="shape"` measure axis reads. It is the only translation `measure_axis_value` needs
# between a `MeasureAxis.axis` string and the row itself, since a `kind="constraint"` axis
# is already its key into `StatVarRow.constraint_properties`.
MEASURE_AXIS_SHAPE_FIELDS = {
    "populationType": "population_type",
    "measuredProperty": "measured_property",
    "measurementQualifier": "measurement_qualifier",
}


@dataclass(frozen=True, slots=True)
class MeasurePartition:
    """One populated partition, with axis values and its member dcids.

    `None` means members declare no value on that axis. `values` follows axis order.
    """

    values: tuple[tuple[str, str | None], ...]
    members: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class MeasureElection:
    """The preferred partition and populated siblings matching its basis axes."""

    elected: MeasurePartition
    siblings: tuple[MeasurePartition, ...]


def label_for_partition(
    partition: MeasurePartition, labels: Sequence[MeasurePartitionLabel]
) -> PartitionLabelMatch | None:
    """Match authored labels to `partition.values` by subset containment, with the codes its
    members declare (`dfo_data_tools.indexes.code_index.views.labels.rows_held_codes`) where the index includes every member.

    The largest match wins. A tie raises `ValueError`.
    """
    return label_for_pairs(
        partition.values, labels, held_codes=_members_held_codes(get_index(), partition.members)
    )


# Each index's cached code sets for member groups (`_members_held_codes`), the most
# recently read `HELD_CODES_SIZE` of them. A partition's members repeat across requests, and
# a family's run to thousands of statistical variables, about 30 KiB of references a key.
HELD_CODES_SIZE = 64


def _new_held_codes_memo() -> Callable[
    [CodeIndex], LruMemo[tuple[str, ...], frozenset[tuple[str, str]]]
]:
    return per_index(
        lambda _index: LruMemo[tuple[str, ...], frozenset[tuple[str, str]]](HELD_CODES_SIZE)
    )


held_codes_memo = _new_held_codes_memo()


def _members_held_codes(index: CodeIndex, members: tuple[str, ...]) -> frozenset[tuple[str, str]]:
    """The codes inferred from constraints shared across `members`
    (`dfo_data_tools.indexes.code_index.views.labels.rows_held_codes`). If `index` lacks any member, return an empty set.
    Cache by member set and index."""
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
    """`row`'s value on measure axis `axis`: its shape field for a shape axis
    (`MEASURE_AXIS_SHAPE_FIELDS`), the code it binds for a constraint axis, None where it
    binds none."""
    if axis.kind == "shape":
        return getattr(row, MEASURE_AXIS_SHAPE_FIELDS[axis.axis])
    return row.constraint_properties.get(axis.axis)


def sibling_partitions(
    elected: MeasurePartition,
    partitions: Sequence[MeasurePartition],
    axes: Sequence[MeasureAxis],
) -> tuple[MeasurePartition, ...]:
    """Return other partitions that match `elected` on every basis axis."""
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
    """Elect by each axis's `prefer` order, in declaration order, and return siblings.

    Unlisted values, including `None`, sort after preferred values. Return
    `None` when `partitions` is empty.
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


# ShapeDraft's counterpart to MEASURE_AXIS_SHAPE_FIELDS above: the same
# three axis names, read off ShapeDraft's five-tuple fields instead of
# StatVarRow's.
MEASURE_AXIS_DRAFT_FIELDS = {
    "populationType": "pop_type_dcid",
    "measuredProperty": "meas_prop_dcid",
    "measurementQualifier": "meas_qual_dcid",
}


# IdentityShapeSchema's counterpart to MEASURE_AXIS_SHAPE_FIELDS and
# MEASURE_AXIS_DRAFT_FIELDS above: the same three axis names, read off
# `mint_sibling_identity`'s `elected.shape` five-tuple fields instead of
# StatVarRow's or ShapeDraft's.
MEASURE_AXIS_ELECTED_SHAPE_FIELDS = {
    "populationType": "population_type",
    "measuredProperty": "measured_property",
    "measurementQualifier": "measurement_qualifier",
}


def _family_key(
    shape: ShapeDraft, basis_shape_axes: Sequence[MeasureAxis], index: CodeIndex
) -> tuple[object, ...]:
    """Return shape identity excluding free shape axes, but including basis axes and the
    datasets publishing the shape's family (`shape_datasets`), so a CRS family and a DAC1
    family of one five-tuple never collapse into each other."""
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
    """Normalize absent arcs and discard provisional denominator ids before an index lookup."""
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
    """The five-tuple `shape` reads onto."""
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
    """Return one named value per free axis.

    Ignore basis axes, unknown code systems, and axes with conflicting values.
    """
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
    """The partitions of a group, each read from its family `rows`, that include the most of
    the named values `checks`: first those the unit layer cannot convert an answer to,
    then those it can (`is_price_basis`), since a price basis the elected partition lacks
    is still served by conversion after election and any other value is not. All of
    `partitions` when none includes a named value."""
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


# The axes that identify a measure's basis: its shape's, its netting
# slot and each basis's flow type property.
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
    """The values `basis` binds on the free axes among `axes`: its population type, its flow
    type and its netting basis where it binds one."""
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
    """Return whether one of `rows`, a shape's family rows, satisfies all checks.

    The rows supply constraint-axis values absent from the five-tuple. An empty check set
    passes when there is a row.
    """
    return any(
        all(measure_axis_value(row, axis) == value for axis, value in checks) for row in rows
    )


@dataclass(frozen=True, slots=True)
class DefaultReading:
    """The declared price-basis preference the collapse applies to shapes the index does
    not include.

    `order` ranks measurement-qualifier values, best first (`price_basis_order`); a value
    outside it is unranked. `window` is the years the query requests, `"latest"`, or `None`
    for an undated query.
    """

    order: tuple[str, ...]
    window: TimeWindow | Literal["latest"] | None = None


def price_basis_order(measure_index: MeasureIndex, named: Collection[str]) -> tuple[str, ...]:
    """The measurement-qualifier axis's reading order with the query's named readings first.

    Each named value counts with every spelling of its reading (`MeasureIndex.reading_set`),
    and both parts keep the declared order, so "real" ranks RealValue, InflationAdjusted,
    Nominal, PurchasingPowerParity.
    """
    order = measure_index.reading_order(PRICE_BASIS_AXIS)
    readings = frozenset().union(*(measure_index.reading_set(value) for value in named))
    return (
        *(value for value in order if value in readings),
        *(value for value in order if value not in readings),
    )


def _reading_group_key(shape: ShapeDraft) -> tuple[object, ...]:
    """Every five-tuple and role field but the qualifier: shapes sharing it differ only in
    price basis."""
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
    """A member's constraint map, with the properties whose values are unresolved."""
    facts = ArcsMemberFacts(arcs=arcs)
    return tuple(sorted(facts.read_constraints().items())), facts.read_unresolved_constraints()


def _narrowed(shape: ShapeDraft, removed: Collection[str]) -> ShapeDraft:
    """`shape` without the `removed` members, its taxonomy read over the rest as
    `derive_shapes` reads it: over the members with data at a probed place, else all. It
    stands for those members alone, so it has no family (`ShapeDraft.held_family`,
    `ShapeDraft.twin_families`)."""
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
    """The members of `shape` that a member of `better` with the same constraint map
    covers (`reading_coverage.covers`). Coverage unknown for a whole shape reads as unknown
    per member."""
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
    """Remove, from shapes the index does not include, the members a better-ranked price basis
    answers.

    Shapes sharing `_reading_group_key` differ only in their qualifier. For each pair with
    ranks strictly ordered, a member `b` of the lower-ranked shape leaves when the
    higher-ranked shape has a member `a` with the same constraint map that covers it
    (`reading_coverage.covers`): at every probed place where `b` has data, `a` has observations for each year requested
    of `b`. A shape left with no member leaves the menu,
    and the shape that covered it takes the higher of the two scores and the earlier
    position. A shape left with some members keeps them and its score. Unranked
    qualifiers, including none, do not take any part.
    """
    rank = {value: position for position, value in enumerate(reading.order)}
    groups: dict[tuple[object, ...], list[int]] = defaultdict(list)
    for i, shape in enumerate(shapes):
        if shape.sv_arc_facts and shape.meas_qual_dcid in rank and not index_carries_shape(shape):
            groups[_reading_group_key(shape)].append(i)

    # Members each shape loses, and the best-ranked shape that answers one of them.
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

    # Follow each covering shape through `covered_by` until reaching a survivor, then
    # merge the emptied shape there.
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
    """Collapse indexed shape families to the partition best matching the query, and apply
    the default reading to shapes the index does not include.

    With `reading`, members of a shape the index does not include leave first where a
    better-ranked price basis answers them (`_collapse_default_readings`). `None` skips
    that step, as for a leg that left a price-basis phrase unread.

    Only shapes the index includes compete in the partition election
    (`index_carries_shape`); other shapes pass through, a debt family on a five-tuple CRS
    flows share among them. `_family_key` keeps distinct non-measure and basis identities
    separate. Named free-axis values, constraint axes included, steer each group's election
    to its partitions that include the most of them (`_most_named`), read from index rows,
    and the declared default elects among those. A group none of whose partitions
    includes a named value, and a query naming none, elects by the declared default.
    `basis`, the basis the part's stated or included scope entry names
    (`scope.basis.entry_measure`), names its values on the free axes as the query's words
    would (`_basis_values`) when the words name no value on an axis that says a basis
    (`_BASIS_AXES`), so a included "commitments" elects the FinancialObligation partition as
    the stated word does, and "disbursements" asked under it keeps the disbursed one.

    Skip the partition election when there is no shape axis or a constraint
    basis axis; a constraint value never splits a shape, so grouping could merge two
    different measures. The elected partition keeps its preferred measure, but takes
    the family's strongest measured score and that member's input position
    (earliest on a tie). Topic-only families remain unscored. Survivors retain input order.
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
        # The family's best evidence, not the axis election's: every
        # candidate in this group is retrieval evidence for the same
        # underlying concept, so the group's highest representative_score is
        # the family's true retrieval strength, and that member's list
        # position is where the survivor belongs -- ties keep the earliest
        # index, `shapes` tie-break (breadth, then shape_id) already
        # having settled which one that is. A member without a separate score
        # is never the best evidence. When no member of the family includes a
        # score, the survivor keeps its None and there is nothing to
        # raise it to.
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
        # A collapsed sibling includes its recall provenance: the
        # survivor is recalled if any sibling in its group was, even one
        # that lost the election.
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
    """Return whether an indexed member of this shape's family (`shape_family`) asserts
    `value` on `axis`."""
    family = shape_family(shape, index)
    if family is None or not family.rows:
        return False
    # Every row in the family has the same five-tuple. Only constraints vary.
    if axis.kind == "shape":
        return measure_axis_value(family.rows[0], axis) == value
    return _rows_satisfy_all(family.rows, ((axis, value),))


@dataclass(frozen=True, slots=True)
class MeasureFamilyElection:
    """Election, siblings, forced open-constraint values, and dropped axes.

    `forced` and `dropped` partition the same open constraint axes.
    """

    elected: MeasurePartition
    siblings: tuple[MeasurePartition, ...]
    forced: tuple[tuple[str, str], ...]
    dropped: tuple[str, ...]


def _measure_family_free_fields(axes: Sequence[MeasureAxis]) -> frozenset[str]:
    """Return fixed five-tuple fields. Only declared shape axes may vary.

    Current declarations leave stat type and denominator fields fixed.
    """
    named = {MEASURE_AXIS_SHAPE_FIELDS[axis.axis] for axis in axes if axis.kind == "shape"}
    return frozenset(f.name for f in fields(FiveTuple)) - named


def _holds_fields(facts: IndexMemberFacts, held: Sequence[tuple[str, str | None]]) -> bool:
    """Whether the five-tuple of the row `facts` reads has every value of `held`."""
    five_tuple = facts.read_five_tuple()
    return all(getattr(five_tuple, name) == value for name, value in held)


_five_tuple_and_roles = attrgetter(*FIVE_TUPLE_MEMBERS, "observation_properties")
"""A row's five-tuple values, then the roles it declares."""


def _measure_family_rows(
    shape: ShapeDraft,
    index: CodeIndex,
    axes: Sequence[MeasureAxis],
    query: FamilyQuery,
) -> tuple[StatVarRow, ...]:
    """Return index rows matching this shape's non-measure identity and `query`'s bounds.

    The family `query`'s slot keys select datasets on its five-tuple (`query_family`). Their
    rows are published on every five-tuple that differs from it only on a free measure axis,
    so a CRS query reads CRS flows and commitments and no DAC1 row. A
    query naming one of those datasets (`FamilyQuery.source`) reads its rows alone, so a
    sibling five-tuple the named dataset does not publish does not add any partition.
    Ignore bound values on declared measure axes so named values cannot hide siblings.

    A row declares only keys permitted by its five-tuple identity, so every partition is
    the family an identity minted from it resolves. A row of `query`'s five-tuple
    declares only keys in `query.slots`, the row filter `index_family` applies. A row of a
    sibling five-tuple may also declare the measure axes in `axes`, since
    `mint_sibling_identity` adds the sibling's measure-axis slots.

    Keep rows whose role set a member of `shape` could declare
    (`shape.declares_shape_roles`). An empty row declaration means
    `observationAbout`. Shapes without declared roles skip this check. Rows that share a
    five-tuple and a role declaration share one test of both, since an index has thousands
    of rows and few of either.

    The rows are one dataset's: `dfo_data_tools.indexes.code_index.views.members.elect_dataset` applies the election
    the mint applies, over every property `query` binds, measure axes included, and the
    dataset it names, on each five-tuple apart, as the mint elects the family of an
    identity on that five-tuple: the role class one five-tuple's rows elect does not narrow
    another's.

    A shape the index does not include (`index_carries_shape`) has no measure family.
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
        """The constraint keys a row of `row`'s five-tuple and roles may declare, or None
        where the shape admits no such row."""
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
    """Log the source a refused election was bound to, named only where the code index declares
    its dataset. Any other can be a posted pin, the caller's text."""
    index = get_index()
    source = exc.source if index.dataset_of(exc.source) in index.datasets else UNINDEXED
    logger.warning(
        "dataset election refused: no matching row is published by %r (candidates %r)",
        source,
        exc.candidates,
    )


def query_bound_values(query: FamilyQuery) -> dict[str, list[str]]:
    """Return the {property_dcid: [value_dcids]} map of the properties `query` binds."""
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
    """Key the exact inputs `_measure_family_rows` reads.

    A measure-axis bound stays out of the row filter, and keys and values are sorted, since
    their input order is irrelevant. The election reads the dataset the query names, its
    bound and open role keys and its scope, so all four enter the key.
    """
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

    Return empty when no rows match. Served rows determine their observed
    partition. Do not substitute a query's preferred election. Optional
    `cache` reuses results with the same key, and reads a key it lacks as a call without
    one does. The partitions are kept on `index` (`_index_measure_families`), keyed on
    every input `_measure_family_rows` reads, among them the query's dataset scope, so the
    phases of one resolve and later requests against the same index read them once.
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
"""How many measure families `_index_measure_families` keeps per index, the most recently
read. The fixture index's CRS family holds 12,771 rows, whose partitions name each once."""


@per_index
def _index_measure_families(
    _index: CodeIndex,
) -> LruMemo[Hashable, tuple[MeasurePartition, ...]]:
    """The measure families `measure_family_partitions` read from one index."""
    return LruMemo(MEASURE_FAMILY_MEMO_ENTRIES)


def _measure_family_memo_key(
    shape: ShapeDraft, index: CodeIndex, axes: Sequence[MeasureAxis], query: FamilyQuery
) -> Hashable:
    """Every input `_measure_family_rows` and the partition grouping read, apart from
    the index: the axes, whether the index includes `shape` (`index_carries_shape`, which
    reads its members), the shape's five-tuple and roles, and the whole query."""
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
    """Find an exact axis-value match. `None` matches only `None`.

    Pure: `values` must contain observed axis values, not query bounds, which
    cannot distinguish an observed `None` from an open axis. Return `None` if
    no partition matches.
    """
    for partition in partitions:
        if dict(partition.values) == dict(values):
            return partition
    return None


def observed_measure_values(
    axes: Sequence[MeasureAxis], members: Sequence[MemberFacts]
) -> MeasurePartition | None:
    """Return the measure values shared by all served members.

    Return `None` for an empty set or any disagreement. `None` on an axis is
    itself a value. The result has no member ids, only the shared values.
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
    """Return the observed partition and its basis-compatible siblings.

    Look up the observed values in the family because sibling exclusion uses
    object identity. Return `(None, ())` if members disagree or no partition
    matches. `cache` is forwarded to `measure_family_partitions`.
    """
    observed = observed_measure_values(axes, members)
    if observed is None:
        return None, ()
    partitions = measure_family_partitions(shape, index, axes, query, cache=cache)
    partition = partition_for_values(partitions, dict(observed.values))
    if partition is None:
        return None, ()
    return partition, sibling_partitions(partition, partitions, axes)


def synthetic_shape_for_identity(shape: IdentityShapeSchema) -> ShapeDraft:
    """Build an election-only ShapeDraft from a posted identity.

    Missing string fields become `""`. Qualifiers and denominator stay `None`.
    Slots are empty because measure-family election does not read them.
    """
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
        # Rebuilt from a posted identity, not from a live recall pool. This
        # shape's only use is a measure-family election, which ignores the
        # recalled field. See ShapeDraft.retrieved: the identity came from a
        # caller, so nothing about its match to a query was measured.
        recalled=False,
        retrieved=False,
    )


@dataclass(frozen=True, slots=True)
class OpenAxisFact:
    """Each served member's value on one open constraint axis.

    `member_values` maps a member dcid to the value dcid it declares, or `None` when it
    declares none. Keying by member makes a union over overlapping member sets count
    each member once. `value_names` maps a value dcid to its label from the shape's value
    labels (`ShapeDraft.value_labels`), for values the code index does not label. `bound`
    says that the definition binds the axis, to several codes or to one whose members state
    codes inside it, where every other fact is of an axis left open.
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
        """Members per declared value. The counts and `undeclared_count` sum to the
        number of members."""
        return Counter(value for value in self.member_values.values() if value is not None)


def open_constraint_axes(
    bound_values: Mapping[str, list[str]],
    members: Mapping[str, MemberFacts],
    *,
    value_labels: Mapping[str, str],
) -> tuple[OpenAxisFact, ...]:
    """Return the members' constraint axes in first-observed member order, each one
    `bound_values` binds marked `OpenAxisFact.bound`.

    `members` maps each served member's dcid to its facts. Include unresolved
    properties. A member with no resolved value contributes `None`. Each fact includes
    the labels `value_labels` provides for its values: the shape's value labels
    (`ShapeDraft.value_labels`), which one batched label read gave every constraint value
    of the shape's members and family. Return `()` when the members state no axis.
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


# Each family's served rows and whether one of them is an `observationAbout` member
# (`_family_served`), by the family object's id, dropped with the family. `resolved_family`
# keeps one object per family it remembers, and the antichain reduction reads every row of
# the family. An entry contains references to rows owned by the index, 8 bytes a row, so the memo
# stays within the family memo's size. A set of their dcids would cost about 60 bytes a
# row more, so `served_members` builds it per read.
served_cache: dict[int, tuple[tuple[StatVarRow, ...] | None, bool]] = {}


def shape_slot_properties(shape: ShapeDraft) -> frozenset[str]:
    """The constraint properties of `shape`'s what and how slots, the keys that select its
    family (`shape_family`), as `shape_query` declares them."""
    return frozenset(
        slot.property_dcid
        for slot in shape.slot_keys
        if slot.property_dcid is not None and slot.axis in ("what", "how")
    )


def shape_family(shape: ShapeDraft, index: CodeIndex | None = None) -> IndexFamily | None:
    """The index family `shape` is built from, or None for a shape the index does not
    include (`index_carries_shape`), such as a debt measure beside CRS flows.

    A shape with recalled members reads the one family they belong to (`member_family`):
    the family the index records for a member that is an index row of the shape's
    five-tuple (`CodeIndex.family_by_dcid`), whatever the member's or the shape's keys
    select, and the family selected by the constraint
    properties of a member not present in the index. A shape built from one dataset's rows so reads that dataset's family when
    another's has fewer properties or overlapping properties. A CRS shape
    and a DAC1 shape of one five-tuple each read their family. Members the index
    decides nothing for are passed over. A shape whose members belong to two families
    reads none: `derive_shapes` builds one shape per family, and the rows of neither family
    stand in for the members of the other.

    A shape with no recalled member reads the family selected by its slot properties
    (`CodeIndex.family_of`)."""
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
    """The provenances of the datasets publishing `shape`'s family (`shape_family`), in
    serving order. Empty for a shape the index does not include (`index_carries_shape`), a
    debt measure beside CRS flows, whose family no declared dataset publishes."""
    family = shape_family(shape, index)
    return family.datasets if family is not None else ()


def row_family(dcid: str, member_five_tuple: FiveTuple, index: CodeIndex) -> IndexFamily | None:
    """The family `member_family` reads for an index row of `member_five_tuple`."""
    family = index.family_by_dcid.get(dcid)
    return family if family is not None and family.five_tuple == member_five_tuple else None


def covering_family(
    member_five_tuple: FiveTuple, constraint_properties: Collection[str], index: CodeIndex
) -> IndexFamily | None:
    """The family `member_family` reads for a `StatVar` that is no index row of
    `member_five_tuple`, from its `constraint_properties`."""
    keys = frozenset(constraint_properties)
    family = index.family_of(member_five_tuple, keys)
    return family if family is not None and family.covers(keys) else None


def index_carries_shape(shape: ShapeDraft, index: CodeIndex | None = None) -> bool:
    """Whether the release's code index includes `shape`: rows of its five-tuple, and, for
    a shape with recalled members, the one family those members belong to
    (`shape_family`). `five_tuple_member_facts` gates on it. It says the index describes the
    shape's slot values.

    `derive_shapes` builds separate shapes for the members of each index family and for
    those the index does not decide, so a shape's members agree on this. A member the index
    decides is an index row of the five-tuple, or one whose constraint keys cover an index
    row of it (`member_family`), the condition under which the Datasets mint resolves an
    identity through the index. A shape of members the index does not decide has an
    identity whose slot keys cover no index row.
    """
    index = index or get_index()
    if shape_five_tuple(shape) not in index_five_tuples(index):
        return False
    return not shape.sv_arc_facts or shape_family(shape, index) is not None
