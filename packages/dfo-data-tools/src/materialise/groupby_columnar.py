"""A groupby collapse over a canonical frame held as Arrow: the decode (`reshape.decode_columns`),
the fold of its first axis and the sum of each later axis (`reshape.groupby_sum`), each with the
row engine's result and refusals.

`reshape` reads Python rows and keeps no Arrow or grammar import. A materialised frame arrives as
Arrow, and summing it row by row costs one Python call per row and cell. This module groups,
checks and sums with Arrow kernels and leaves its results as Arrow, so a collapse builds Python
objects only for each distinct key, method and population member, for the cells a refusal
names, and for the groups its last axis keeps (`rows_table`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, cast

import pyarrow as pa
import pyarrow.compute as pc
from dfo_frame_grammar import (
    STAT_VAR_COLUMN,
    UNIT_COLUMN,
    UnitCodes,
    array_kernel,
    scalar_kernel,
    unit_cells,
    unit_codes,
)

from materialise.codes import MaterialisationWarning
from materialise.errors import MaterialisationError, MaterialisationUsageError
from materialise.formats import canonical_frame_rows
from materialise.reshape import (
    _MEASUREMENT_METHOD_COLUMN,
    _VALUE_COLUMN,
    ColumnClassification,
    ExpectedPopulation,
    RollupNotSummableError,
    Table,
    _cell_sort_key,
    _GroupbySumFoldPlan,
    _plan_groupby_sum_fold,
    _refuse_duplicate_requests,
    _refuse_unknown_entity_columns,
    absent_members_violation,
    classify_columns,
    enrichment_unavailable_warning,
    facet_homogeneity_violation,
    groupby_sum,
    is_estimated_method,
    lookup_cell,
    non_finite_violation,
    null_member_violation,
    undescribed_group_error,
    unique_grain_violation,
)


def decode_table(
    table: pa.Table,
    *,
    requests: Sequence[tuple[str, str]],
    lookup: Mapping[str, Mapping[str, str]],
) -> tuple[pa.Table, tuple[MaterialisationWarning, ...]]:
    """`reshape.decode_columns` over an Arrow table: one `{entity_column}_{code_system}` string
    column per request, in request order, read with `reshape.lookup_cell` once per distinct
    entity value. A missing reading is an empty cell, and each request with any gets one
    `enrichment_unavailable` warning with its row count. Refuses as `decode_columns` does."""
    _refuse_unknown_entity_columns(
        Table(columns=tuple(table.column_names), rows=()),
        requests=requests,
        caller_name="decode_columns",
    )
    _refuse_duplicate_requests(requests, caller_name="decode_columns", field_noun="code_system")
    warnings: list[MaterialisationWarning] = []
    decoded = table
    for entity_column, code_system in requests:
        codes = unit_codes(table.column(entity_column))
        refs = table.column(entity_column).take(codes.first_rows).to_pylist()
        readings = [lookup_cell(lookup, ref, code_system) for ref in refs]
        cells = pa.array(["" if reading is None else reading for reading in readings], pa.string())
        name = f"{entity_column}_{code_system}"
        decoded = decoded.append_column(name, cells.take(codes.codes))
        missing = pa.array([reading is None for reading in readings]).take(codes.codes)
        if count := cast(int, scalar_kernel("sum", missing).as_py()):
            warnings.append(enrichment_unavailable_warning(column=name, count=count))
    return decoded, tuple(warnings)


type GroupedTable = pa.Table | Table
"""A groupby result: an Arrow table from this module's sums, or a `reshape.Table` where
`reshape.groupby_sum` gave it."""


@dataclass(frozen=True)
class ColumnarFoldOutcome:
    """A fold's result: its Arrow `table` of summed groups, or the `violation` that refuses it.
    Exactly one is set."""

    table: pa.Table | None
    violation: RollupNotSummableError | ValueError | None


def fold_groupby_sum_table(
    table: pa.Table,
    *,
    axis: str,
    classification: ColumnClassification,
    summable_axes: frozenset[str],
    missing_declared_as_zero: bool = False,
    expected_population: ExpectedPopulation | None = None,
    value_column: str = _VALUE_COLUMN,
) -> ColumnarFoldOutcome:
    """`reshape.groupby_sum` over the rows of a frame `table` in its grain order, summing each
    group's values left to right from `0.0` in row order (`_summed_groups`).

    The rows must be in grain order, as a frame holds them: each row's `reshape._cell_sort_key`
    of every column but `value_column` at least the previous row's (`_adjacent_order`). A row
    whose key falls below the one before it raises `MaterialisationUsageError`, and a row whose
    key equals it refuses `unique_input_grain`, before any row is grouped.
    """
    _refuse_facet_axis(axis, classification)
    plan = _plan_groupby_sum_fold(
        tuple(table.column_names),
        axis=axis,
        classification=classification,
        summable_axes=summable_axes,
        hierarchy=None,
        missing_declared_as_zero=missing_declared_as_zero,
        value_column=value_column,
        expected_population=expected_population,
    )
    _assert_no_null_cells(table, plan)
    descending, repeated = _adjacent_order(_full_grain_keys(table, plan))
    if descending:
        raise MaterialisationUsageError(_DESCENDING_ROWS)
    if repeated:
        return ColumnarFoldOutcome(
            table=None, violation=unique_grain_violation(axis=axis, value_column=value_column)
        )
    summed = _summed_groups(table, plan, sequential=True)
    if isinstance(summed, pa.Table):
        return ColumnarFoldOutcome(table=summed, violation=None)
    return ColumnarFoldOutcome(table=None, violation=summed)


_DESCENDING_ROWS = (
    "groupby_sum_chunks() requires chunks in non-decreasing row_sort_key "
    "order (every column but value_column); this precondition is what a "
    "genuine materialised frame chunk stream always satisfies -- a caller "
    "supplying an out-of-order chunk stream has a caller-shape bug, not a "
    "malformed request"
)


def groupby_sum_table(
    table: pa.Table,
    *,
    axis: str,
    summable_axes: frozenset[str],
    missing_declared_as_zero: bool = False,
    expected_population: ExpectedPopulation | None = None,
) -> pa.Table:
    """`reshape.apply_reshapes` with a lone `GroupbyPlan` (no hierarchy) over `table`: the
    columns classified from `table`, then `reshape.groupby_sum`, whose refusals it raises.

    Each group's total is Python's `sum` over its values in row order, as `groupby_sum` sums
    them (`_summed_groups`). A full grain held by two rows refuses `unique_input_grain`."""
    classification = classify_columns(tuple(table.column_names))
    try:
        _refuse_facet_axis(axis, classification)
        plan = _plan_groupby_sum_fold(
            tuple(table.column_names),
            axis=axis,
            classification=classification,
            summable_axes=summable_axes,
            hierarchy=None,
            missing_declared_as_zero=missing_declared_as_zero,
            value_column=_VALUE_COLUMN,
            expected_population=expected_population,
        )
    except (MaterialisationError, ValueError):
        # `groupby_sum` refuses the same arguments in its own order, which checks the expected
        # population's columns after the grain.
        groupby_sum(
            rows_table(table),
            axis=axis,
            classification=classification,
            summable_axes=summable_axes,
            missing_declared_as_zero=missing_declared_as_zero,
            expected_population=expected_population,
        )
        raise
    _assert_no_null_cells(table, plan)
    if _codes(table, [plan.columns[i] for i in plan.full_grain_positions]).count < table.num_rows:
        raise unique_grain_violation(axis=axis, value_column=_VALUE_COLUMN)
    summed = _summed_groups(table, plan, sequential=False)
    if not isinstance(summed, pa.Table):
        raise summed
    return summed


def rows_table(table: GroupedTable) -> Table:
    """`table` as a `reshape.Table`, its cells as `Frame.rows` gives them
    (`formats.canonical_frame_rows`)."""
    if isinstance(table, Table):
        return table
    return Table(columns=tuple(table.column_names), rows=tuple(canonical_frame_rows(table)))


def _refuse_facet_axis(axis: str, classification: ColumnClassification) -> None:
    if axis in classification.facet_axis_columns:
        raise RollupNotSummableError(
            f"groupby axis {axis!r} is a facet axis and cannot be collapsed by summing",
            axis=axis,
            precondition="facet_axis",
        )


def _assert_no_null_cells(table: pa.Table, plan: _GroupbySumFoldPlan) -> None:
    """A summed frame holds no null `value` or `stat_var` cell. `read_stored_frame` refuses a
    stored frame holding one (`formats._checked_canonical_table`), the grammar builds no frame
    with one, and a fold's totals are never null."""
    for name in (plan.value_column, STAT_VAR_COLUMN):
        if name in plan.columns:
            assert not table.column(name).null_count, f"a null {name} cell reached a groupby sum"


def _adjacent_order(keys: Sequence[pa.Array]) -> tuple[bool, bool]:
    """Whether any row's key, the tuple of `keys`' cells at that row, falls below the previous
    row's, and whether any equals it. Arrow orders text by UTF-8 bytes, the code-point order
    Python compares strings in."""
    if not keys or len(keys[0]) < 2:
        return False, False
    count = len(keys[0])
    greater: pa.Array | None = None
    equal: pa.Array | None = None
    for array in reversed(keys):
        after, before = array.slice(1), array.slice(0, count - 1)
        column_greater = array_kernel("greater", after, before)
        column_equal = array_kernel("equal", after, before)
        if greater is None or equal is None:
            greater, equal = column_greater, column_equal
        else:
            greater = array_kernel("or", column_greater, array_kernel("and", column_equal, greater))
            equal = array_kernel("and", column_equal, equal)
    assert greater is not None and equal is not None
    descending = array_kernel("invert", array_kernel("or", greater, equal))
    return _any(descending), _any(equal)


def _summed_groups(
    table: pa.Table, plan: _GroupbySumFoldPlan, *, sequential: bool
) -> pa.Table | RollupNotSummableError | ValueError:
    """One row per group of `plan`'s grouping columns: the group's first row with its value the
    group total, rows sorted stably by `reshape._cell_sort_key` of every cell. Or the refusal
    `reshape.groupby_sum` raises for rows whose full grains are unique, checked in its order
    with groups in order of first appearance: a facet or status column holding more than one
    value in a group, short of an estimated total (`_mixed_facets`); a group the expected
    population does not describe; a null member, then an absent one, unless missing members
    read as zero; a total that is not finite.

    With `sequential`, a total is the left-to-right sum of the group's values from `0.0`.
    Without it, a total is Python's `sum` of them, which compensates rounding."""
    if not table.num_rows:
        return table.select(list(plan.output_columns))
    groups = _codes(table, [plan.columns[i] for i in plan.grouping_positions])
    method_rows, violation = _mixed_facets(table, plan, groups)
    if violation is not None:
        return violation
    population = _PopulationKeys.of(table, plan) if plan.has_expected_population else None
    if population is not None and plan.other_population_columns:
        undescribed = population.first_undescribed(plan, groups)
        if undescribed is not None:
            return undescribed_group_error(
                columns=plan.other_population_columns, values=undescribed
            )
    if not plan.missing_declared_as_zero:
        if table.column(plan.axis).null_count:
            return null_member_violation(axis=plan.axis)
        if population is not None and (absent := population.first_absent(table, plan, groups)):
            return absent
    totals = _totals(table, plan, groups, sequential=sequential)
    not_finite = cast(int, scalar_kernel("index", array_kernel("is_finite", totals), False).as_py())
    if not_finite >= 0:
        total = cast(float, totals[not_finite].as_py())
        return non_finite_violation(axis=plan.axis, total=total)
    output = (
        table.select(list(plan.output_columns))
        .take(groups.first_rows)
        .set_column(plan.value_pos_in_remaining, pa.field(plan.value_column, pa.float64()), totals)
    )
    if method_rows is not None:
        position = plan.output_columns.index(_MEASUREMENT_METHOD_COLUMN)
        output = output.set_column(
            position,
            output.schema.field(position),
            table.column(_MEASUREMENT_METHOD_COLUMN).take(method_rows),
        )
    sort_keys = [
        array
        for column in plan.output_columns
        for array in _sort_key_arrays(output.column(column), unit=column == UNIT_COLUMN)
    ]
    order = array_kernel(
        "sort_indices",
        pa.table({str(i): array for i, array in enumerate(sort_keys)}),
        sort_keys=[(str(i), "ascending") for i in range(len(sort_keys))],
    )
    return output.take(order)


def _totals(
    table: pa.Table, plan: _GroupbySumFoldPlan, groups: UnitCodes, *, sequential: bool
) -> pa.Array:
    """Each group's total, by group code (`_summed_groups`)."""
    values = table.column(plan.value_column)
    if sequential:
        return (
            pa.table({"group": groups.codes, "value": values})
            .group_by("group", use_threads=False)
            .aggregate((("value", "sum"),))
            .sort_by("group")
            .column("value_sum")
            .combine_chunks()
        )
    # A stable sort keeps each group's values in row order.
    ordered = cast(
        "list[float]", values.take(array_kernel("sort_indices", groups.codes)).to_pylist()
    )
    counts = (
        pa.table({"group": groups.codes})
        .group_by("group", use_threads=False)
        .aggregate((("group", "count"),))
        .sort_by("group")
        .column("group_count")
        .to_pylist()
    )
    sums: list[float] = []
    start = 0
    for count in cast("list[int]", counts):
        sums.append(sum(ordered[start : start + count]))
        start += count
    return pa.array(sums, pa.float64())


def _mixed_facets(
    table: pa.Table, plan: _GroupbySumFoldPlan, groups: UnitCodes
) -> tuple[pa.Array | None, RollupNotSummableError | None]:
    """The facet and status checks of `reshape.groupby_sum`, from the distinct cells of each
    column in each group (`_distinct_per_group`).

    A group whose `measurementMethod` cells are a method and an estimated method continuing
    it (`reshape._estimated_total`) sums to a total carrying the estimated method. The first
    result then gives, by group code, the row whose `measurementMethod` each total carries;
    it is `None` when no total carries an estimate. The second is `facet_homogeneity` for the
    first group, in order of first appearance, holding more than one cell in another column or
    in another mix, naming that column's distinct cells in the group; it names the group's
    first such column in `plan`'s passthrough order. Cells compare as `_distinct_per_group`
    counts them."""
    positions = plan.passthrough_positions
    counts = _distinct_per_group(table, positions, groups)
    mixed = [array_kernel("greater", count, 1) for count in counts]
    if not any(_any(column) for column in mixed):
        return None, None
    method_rows: pa.Array | None = None
    method = (
        plan.columns.index(_MEASUREMENT_METHOD_COLUMN)
        if _MEASUREMENT_METHOD_COLUMN in plan.columns
        else None
    )
    if method in positions:
        index = positions.index(method)
        two = array_kernel("equal", counts[index], 2)
        estimated = _estimated_rows(table, groups, two=two)
        if estimated is not None:
            mixed[index] = array_kernel(
                "and_not", mixed[index], array_kernel("is_valid", estimated)
            )
            method_rows = array_kernel("coalesce", estimated, groups.first_rows)
    refused = mixed[0]
    for column in mixed[1:]:
        refused = array_kernel("or", refused, column)
    group = cast(int, scalar_kernel("index", refused, True).as_py())
    if group < 0:
        return method_rows, None
    index = next(index for index, column in enumerate(mixed) if column[group].as_py())
    name = plan.columns[positions[index]]
    return None, facet_homogeneity_violation(
        axis=plan.axis, column=name, values=_group_cells(table, groups, group=group, name=name)
    )


def _distinct_per_group(
    table: pa.Table, positions: Sequence[int], groups: UnitCodes
) -> list[pa.Array]:
    """For each column at `positions`, the number of distinct cells in each group, by group
    code, a null counting as one, with one grouped count over every column. Cells compare as
    `unit_codes` codes them; a string column is counted as it is, which tells the same values
    apart."""
    if not positions:
        return []
    counted = {"group": groups.codes}
    for index, position in enumerate(positions):
        cells = table.column(position)
        counted[str(index)] = (
            cells.combine_chunks() if pa.types.is_string(cells.type) else unit_codes(cells).codes
        )
    every_value = pc.CountOptions(mode="all")
    aggregations: list[tuple[str, Literal["count_distinct"], pc.CountOptions]] = [
        (str(index), "count_distinct", every_value) for index in range(len(positions))
    ]
    distinct = (
        pa.table(counted)
        .group_by("group", use_threads=False)
        .aggregate(aggregations)
        .sort_by("group")
    )
    return [
        distinct.column(f"{index}_count_distinct").combine_chunks()
        for index in range(len(positions))
    ]


def _estimated_rows(table: pa.Table, groups: UnitCodes, *, two: pa.Array) -> pa.Array | None:
    """By group code, the first row holding the estimated `measurementMethod` of a group whose
    total carries it (`reshape._estimated_total`), null for every other group: a group with
    `two` methods (`two`, by group code), one of them estimated (`reshape.is_estimated_method`).
    `None` when no group has one. Reads the classes of each distinct method once."""
    cells = table.column(_MEASUREMENT_METHOD_COLUMN)
    methods = unit_codes(cells)
    flags = pa.array(
        [is_estimated_method(method) for method in cells.take(methods.first_rows).to_pylist()],
        pa.bool_(),
    )
    rows = array_kernel(
        "cast", array_kernel("indices_nonzero", flags.take(methods.codes)), pa.int64()
    )
    if not len(rows):
        return None
    per_group = (
        pa.table(
            {
                "group": groups.codes.take(rows),
                "method": methods.codes.take(rows),
                "row": rows,
            }
        )
        .group_by("group", use_threads=False)
        .aggregate((("method", "count_distinct"), ("row", "min")))
    )
    carried = array_kernel(
        "and",
        array_kernel("equal", per_group.column("method_count_distinct").combine_chunks(), 1),
        two.take(per_group.column("group").combine_chunks()),
    )
    if not _any(carried):
        return None
    carrying = per_group.filter(carried)
    group_ids = groups.codes.take(groups.first_rows)
    return (
        carrying.column("row_min")
        .combine_chunks()
        .take(
            array_kernel("index_in", group_ids, value_set=carrying.column("group").combine_chunks())
        )
    )


def _group_cells(table: pa.Table, groups: UnitCodes, *, group: int, name: str) -> set[object]:
    """The distinct cells of column `name` among the rows of group code `group`, as `Frame.rows`
    gives them (`rows_table`)."""
    cells = table.select([name]).take(
        array_kernel("indices_nonzero", array_kernel("equal", groups.codes, group))
    )
    distinct = cells.take(unit_codes(cells.column(name)).first_rows)
    return {row[0] for row in rows_table(distinct).rows}


@dataclass(frozen=True)
class _PopulationKeys:
    """Each row's key in the expected population's kept columns as a dense code (`codes`), and
    each code's values (`values`): `()` for every row when it keeps the axis alone."""

    codes: UnitCodes
    values: list[tuple[object, ...]]

    @classmethod
    def of(cls, table: pa.Table, plan: _GroupbySumFoldPlan) -> _PopulationKeys:
        names = list(plan.other_population_columns)
        codes = _codes(table, names)
        if not names:
            return cls(codes=codes, values=[()])
        rows = table.select(names).take(codes.first_rows).to_pylist()
        return cls(codes=codes, values=[tuple(row[name] for name in names) for row in rows])

    def of_groups(self, groups: UnitCodes) -> pa.Array:
        """Each group's key code, by group code."""
        return self.codes.codes.take(groups.first_rows)

    def first_undescribed(
        self, plan: _GroupbySumFoldPlan, groups: UnitCodes
    ) -> tuple[object, ...] | None:
        """The key of the first group, in order of first appearance, that no member of the
        population holds, or `None`."""
        described = pa.array([key in plan.population_index for key in self.values], pa.bool_())
        keys = self.of_groups(groups)
        group = cast(int, scalar_kernel("index", described.take(keys), False).as_py())
        return None if group < 0 else self.values[cast(int, keys[group].as_py())]

    def first_absent(
        self, table: pa.Table, plan: _GroupbySumFoldPlan, groups: UnitCodes
    ) -> RollupNotSummableError | None:
        """`missing_members` for the first group, in order of first appearance, whose rows lack
        an axis member the population expects for its key, or `None`. A group lacks none when
        its distinct expected members among its rows number as many as expected."""
        expected = {key: frozenset(members) for key, members in plan.population_index.items()}
        names = [*plan.other_population_columns, plan.axis]
        members = _codes(table, names)
        is_expected = [
            row[plan.axis] in expected.get(tuple(row[name] for name in names[:-1]), frozenset())
            for row in table.select(names).take(members.first_rows).to_pylist()
        ]
        expected_member = array_kernel(
            "if_else",
            pa.array(is_expected, pa.bool_()).take(members.codes),
            members.codes,
            pa.scalar(None, pa.int64()),
        )
        observed = (
            pa.table({"group": groups.codes, "member": expected_member})
            .group_by("group", use_threads=False)
            .aggregate((("member", "count_distinct"),))
            .sort_by("group")
            .column("member_count_distinct")
            .combine_chunks()
        )
        keys = self.of_groups(groups)
        expected_counts = pa.array(
            [len(expected.get(key, frozenset())) for key in self.values], pa.int64()
        ).take(keys)
        group = cast(
            int,
            scalar_kernel("index", array_kernel("equal", observed, expected_counts), False).as_py(),
        )
        if group < 0:
            return None
        key = self.values[cast(int, keys[group].as_py())]
        present = _group_cells(table, groups, group=group, name=plan.axis)
        return absent_members_violation(
            axis=plan.axis,
            absent=expected.get(key, frozenset()) - present,
            columns=plan.other_population_columns,
            values=key,
        )


def _any(flags: pa.Array) -> bool:
    return bool(scalar_kernel("any", flags).as_py())


def _full_grain_keys(table: pa.Table, plan: _GroupbySumFoldPlan) -> list[pa.Array]:
    """The rank and text arrays of `reshape._cell_sort_key` over every column but the value."""
    return [
        array
        for position in plan.full_grain_positions
        for array in _sort_key_arrays(
            table.column(plan.columns[position]), unit=plan.columns[position] == UNIT_COLUMN
        )
    ]


def _codes(table: pa.Table, names: Sequence[str]) -> UnitCodes:
    """Dense codes over the rows' values in `names`, in order of first appearance. When `names`
    is empty, every row has the one code."""
    if not names:
        zeros = pa.array([0] * table.num_rows, pa.int64())
        return UnitCodes(codes=zeros, first_rows=pa.array([0][: table.num_rows], pa.int64()))
    columns = [table.column(name).combine_chunks() for name in names]
    return unit_codes(pa.StructArray.from_arrays(columns, names=list(names)))


def _sort_key_arrays(values: pa.ChunkedArray, *, unit: bool) -> tuple[pa.Array, pa.Array]:
    """The `reshape._cell_sort_key` of each cell as a rank array and a text array, computed once
    per distinct cell. Arrow orders text by UTF-8 bytes, the code-point order Python gives the
    key's string. A text cell is its own key string."""
    if pa.types.is_string(values.type):
        text = values.combine_chunks()
        ranks = array_kernel("cast", array_kernel("is_valid", text), pa.int8())
        return ranks, array_kernel("fill_null", text, "")
    codes = unit_codes(values)
    if unit:
        cells: list[object] = list(unit_cells(values, codes))
    else:
        cells = values.take(codes.first_rows).to_pylist()
    keys = [_cell_sort_key(cell) for cell in cells]
    ranks = pa.array([rank for rank, _text in keys], pa.int8()).take(codes.codes)
    texts = pa.array([text for _rank, text in keys], pa.string()).take(codes.codes)
    return ranks, texts
