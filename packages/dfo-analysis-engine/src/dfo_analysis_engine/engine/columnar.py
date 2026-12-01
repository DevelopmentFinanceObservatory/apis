"""Arrow kernels the verb engines share: grouping a frame's table by key
columns, reading each group's members, masking and reading columns, and
building an output `Frame` from columns.

Group order is deterministic: groups appear in order of their first row, and
each group's rows keep their order in the input table.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import cast

import pyarrow as pa
import pyarrow.compute as pc
from dfo_frame_grammar import (
    Frame,
    UnitCodes,
    array_kernel,
    build_frame_from_arrow,
    scalar_kernel,
    unit_codes,
)
from dfo_frame_grammar.grammar import (
    REPORTING_ORGANISATION_COLUMN,
    TIME_PERIOD_COLUMN,
    UNIT_COLUMN,
    VALUE_COLUMN,
)


@dataclass(frozen=True, slots=True)
class Groups:
    """A table's rows partitioned by the values of some key columns.

    Attributes:
        keys: one row per group, holding the key columns' values, in order
            of each group's first row in the input table. With no key
            columns it has no columns, and Arrow reports it as zero rows;
            `count` still counts the one group.
        indices: `int64` row indices into the input table, grouped: group
            `g`'s rows are `indices[offsets[g]:offsets[g + 1]]`, ascending.
        offsets: `count + 1` boundaries into `indices`, starting at 0.
    """

    keys: pa.Table
    indices: pa.Array
    offsets: tuple[int, ...]

    @property
    def count(self) -> int:
        """The number of groups."""
        return len(self.offsets) - 1


def group_rows(table: pa.Table, keys: Sequence[str]) -> Groups:
    """`table`'s rows grouped by equal values across `keys`, a null its own
    value. No keys puts every row in one group, and an empty table has no
    groups."""
    if keys:
        codes = unit_codes(
            pa.StructArray.from_arrays(
                [table.column(key).combine_chunks() for key in keys], names=list(keys)
            )
        )
    else:
        codes = UnitCodes(
            codes=pa.array([0] * table.num_rows, type=pa.int64()),
            first_rows=pa.array([0] if table.num_rows else [], type=pa.int64()),
        )
    # `unit_codes` numbers values by first occurrence, and `sort_indices` is
    # stable, so sorting by code yields groups in first-row order with each
    # group's rows ascending.
    indices = array_kernel("sort_indices", codes.codes)
    run_ends = array_kernel("run_end_encode", array_kernel("take", codes.codes, indices))
    assert isinstance(run_ends, pa.RunEndEncodedArray)
    return Groups(
        keys=table.select(list(keys)).take(codes.first_rows),
        indices=indices,
        offsets=(0, *run_ends.run_ends.to_pylist()),  # ty: ignore[invalid-argument-type]  # pyarrow-stubs
    )


@dataclass(frozen=True, slots=True)
class GroupMembers:
    """The `value` and `time_period` of every row a `Groups` partitions,
    read once, in group order.

    Attributes:
        periods: the table's distinct periods, sorted.
        values: each member row's value.
        period_codes: each member row's period as its position in
            `periods`, so comparing two codes compares their periods.
        offsets: the `Groups` boundaries into `values` and `period_codes`.
    """

    periods: list[str]
    values: list[float]
    period_codes: list[int]
    offsets: tuple[int, ...]

    def of(self, group: int) -> tuple[list[float], list[int]]:
        """Group `group`'s member values and period codes, in row order."""
        start, end = self.offsets[group], self.offsets[group + 1]
        return self.values[start:end], self.period_codes[start:end]


def entity_counts(
    table: pa.Table, *, keys: Sequence[str], entity_columns: Iterable[str]
) -> dict[tuple[str, ...], int]:
    """How many entities each group of `table` under `keys` holds: the
    distinct value combinations across `entity_columns` among its rows, one
    when `entity_columns` names no column outside `keys`. A group with no row
    is absent."""
    combined = group_rows(table, tuple(dict.fromkeys((*keys, *entity_columns))))
    if not combined.count:
        return {}
    if not keys:
        return {(): combined.count}
    groups = zip(
        *(cast("list[str]", combined.keys.column(key).to_pylist()) for key in keys), strict=True
    )
    return dict(Counter(groups))


def keys_unique(table: pa.Table, keys: Sequence[str]) -> bool:
    """Whether no two rows of `table` share their values across `keys`."""
    return group_rows(table, keys).count == table.num_rows


def group_members(table: pa.Table, groups: Groups) -> GroupMembers:
    """The `GroupMembers` of `groups`, a partition of `table`."""
    periods = distinct(table, TIME_PERIOD_COLUMN)
    codes = array_kernel(
        "index_in",
        table.column(TIME_PERIOD_COLUMN).combine_chunks(),
        value_set=pa.array(periods, type=pa.string()),
    )
    return GroupMembers(
        periods=periods,
        values=table.column(VALUE_COLUMN).take(groups.indices).to_pylist(),  # ty: ignore[invalid-argument-type]  # pyarrow-stubs
        period_codes=codes.take(groups.indices).to_pylist(),  # ty: ignore[invalid-argument-type]  # pyarrow-stubs
        offsets=groups.offsets,
    )


def distinct(table: pa.Table, column: str) -> list[str]:
    """`column`'s distinct values in `table`, sorted. `column` is a non-null
    string column: `stat_var`, `time_period` or a role."""
    return sorted(cast("list[str]", array_kernel("unique", table.column(column)).to_pylist()))


def count_distinct(table: pa.Table, column: str) -> int:
    """How many distinct values `column` holds in `table`."""
    return cast("int", scalar_kernel("count_distinct", table.column(column)).as_py())


def in_periods(table: pa.Table, periods: Iterable[str]) -> pa.Array:
    """Whether each row of `table` has its `time_period` in `periods`."""
    return array_kernel(
        "is_in",
        table.column(TIME_PERIOD_COLUMN).combine_chunks(),
        value_set=pa.array(list(periods), type=pa.string()),
    )


def repeated(value: str | None, count: int) -> pa.Array:
    """`value` as a string column of `count` rows."""
    return pa.repeat(pa.scalar(value, type=pa.string()), count)


def unit_column(table: pa.Table, *, count: int) -> pa.ChunkedArray:
    """`count` copies of the unit of `table`, a narrowed table whose rows all
    carry its resolved unit, as `table` holds it: a ref, a converted unit, or
    null."""
    return table.column(UNIT_COLUMN).take(pa.array([0] * count, type=pa.int64()))


@dataclass(frozen=True, slots=True)
class GroupCells:
    """Each group's `reporting_organisation` cell (`shared_cells`), and how many
    reporters it folds.

    Attributes:
        cells: each group's shared cell, null where its rows hold several.
        reporters: per group, how many distinct non-null cells of the
            overlapping reporters (`group_cells`) its rows hold, as `int64`.
        names: per group, those cells, as a list of strings, or None when no
            reporters overlap.
    """

    cells: pa.Array
    reporters: pa.Array
    names: pa.Array | None = None

    def take(self, rows: pa.Array) -> GroupCells:
        """The groups at `rows`, in that order."""
        return GroupCells(
            cells=self.cells.take(rows),
            reporters=self.reporters.take(rows),
            names=None if self.names is None else self.names.take(rows),
        )


def group_cells(
    table: pa.Table, groups: Groups, *, overlapping: frozenset[str] = frozenset()
) -> GroupCells | None:
    """Each group's shared `reporting_organisation` cell (`shared_cells`) and, read in the same
    Arrow group-by, how many distinct cells of `overlapping` its rows hold, which are the
    reporters whose accounts a sum over the group adds together. The count is 0 on every
    group when `overlapping` is empty. None when `table` carries no such column."""
    if REPORTING_ORGANISATION_COLUMN not in table.column_names:
        return None
    if not groups.count:
        return GroupCells(
            cells=pa.array([], type=pa.string()), reporters=pa.array([], type=pa.int64())
        )
    cells = table.column(REPORTING_ORGANISATION_COLUMN).combine_chunks().take(groups.indices)
    # Every group holds a row, so its offsets rise strictly and number each sorted row's group.
    group_of_row = array_kernel(
        "run_end_decode",
        pa.RunEndEncodedArray.from_arrays(
            pa.array(groups.offsets[1:], type=pa.int64()),
            pa.array(range(groups.count), type=pa.int64()),
        ),
    )
    columns = {"group": group_of_row, "cell": cells}
    aggregations = [("cell", "count_distinct", pc.CountOptions(mode="all"))]
    if overlapping:
        columns["overlapping"] = array_kernel(
            "if_else", _in_set(cells, overlapping), cells, pa.scalar(None, pa.string())
        )
        aggregations.append(("overlapping", "count_distinct", pc.CountOptions(mode="only_valid")))
        aggregations.append(("overlapping", "distinct", pc.CountOptions(mode="only_valid")))
    counted = (
        pa.table(columns)
        .group_by("group", use_threads=False)
        .aggregate(aggregations)  # ty: ignore[invalid-argument-type]  # pyarrow-stubs
        .sort_by("group")
    )
    distinct_count = counted.column("cell_count_distinct").combine_chunks()
    first = cells.take(pa.array(groups.offsets[:-1], type=pa.int64()))
    return GroupCells(
        cells=array_kernel(
            "if_else",
            array_kernel("equal", distinct_count, pa.scalar(1, pa.int64())),
            first,
            pa.scalar(None, pa.string()),
        ),
        reporters=counted.column("overlapping_count_distinct").combine_chunks()
        if overlapping
        else pa.repeat(pa.scalar(0, pa.int64()), groups.count),
        names=counted.column("overlapping_distinct").combine_chunks() if overlapping else None,
    )


def shared_cells(table: pa.Table, groups: Groups) -> pa.Array | None:
    """Each group's `reporting_organisation` cell, the member that reported its rows: the one
    cell every row of the group holds, and null where they hold several, a null counting as
    one. None when `table` carries no such column, so an output built from these cells carries
    none either."""
    found = group_cells(table, groups)
    return None if found is None else found.cells


def reporters_summed(counts: pa.Array | None) -> int:
    """The most reporters `counts`, a per-value count of the overlapping reporters a sum
    folds (`GroupCells.reporters`, `paired_reporters`), names on one value when it is two or
    more, else 0, since a value one reporter supplies adds no accounts together."""
    if counts is None or not len(counts):
        return 0
    most = cast("int | None", scalar_kernel("max", counts).as_py()) or 0
    return most if most >= 2 else 0


def cells_of(found: GroupCells | None) -> pa.Array | None:
    """`found`'s cells, or None when its table carries no `reporting_organisation` column."""
    return None if found is None else found.cells


def reporters_of(*found: GroupCells | None) -> int:
    """The most reporters one value of any of `found` adds together (`reporters_summed`)."""
    return max((reporters_summed(each.reporters) for each in found if each is not None), default=0)


def summed_pair_of(*found: GroupCells | None) -> frozenset[str]:
    """Two overlapping reporters one value of `found` adds together, the first two by name of
    the first value of the first of `found` that adds two or more, else none. A policy naming
    both still warns of that value (`reporters_summed`), whichever other reporters it drops."""
    for each in found:
        if each is None or each.names is None:
            continue
        if (first := _first_summing(each.reporters)) is not None:
            return _pair(cast("list[str | None]", each.names[first].as_py()))
    return frozenset()


def paired_summed_pair(*sides: pa.Array | None, overlapping: frozenset[str]) -> frozenset[str]:
    """`summed_pair_of` for a verb adding `sides` row by row (`paired_reporters`): two
    overlapping reporters the first row adding two or more holds."""
    first = _first_summing(paired_reporters(*sides, overlapping=overlapping))
    if first is None:
        return frozenset()
    cells = [cast("str | None", side[first].as_py()) for side in sides if side is not None]
    return _pair([cell for cell in cells if cell in overlapping])


def _first_summing(counts: pa.Array | None) -> int | None:
    """The first index of `counts` holding 2 or more, or None."""
    if counts is None or not len(counts):
        return None
    found = cast(
        "int",
        scalar_kernel(
            "index", array_kernel("greater_equal", counts, pa.scalar(2, pa.int64())), value=True
        ).as_py(),
    )
    return None if found < 0 else found


def _pair(names: Sequence[str | None]) -> frozenset[str]:
    return frozenset(sorted({name for name in names if name is not None})[:2])


def paired_reporters(*sides: pa.Array | None, overlapping: frozenset[str]) -> pa.Array | None:
    """Per output row of a verb adding `sides`, each one `reporting_organisation` cell per row
    (`row_cells`), how many distinct cells of `overlapping` the row adds together, as
    `int64`. A side that is None, one whose rows carry no such column, adds none. None when
    `overlapping` is empty or every side is None."""
    present = [side for side in sides if side is not None]
    if not overlapping or not present:
        return None
    count = pa.repeat(pa.scalar(0, pa.int64()), len(present[0]))
    for index, side in enumerate(present):
        new = _in_set(side, overlapping)
        for earlier in present[:index]:
            same = array_kernel("fill_null", array_kernel("equal", side, earlier), False)
            new = array_kernel("and_", new, array_kernel("invert", same))
        count = array_kernel("add", count, array_kernel("cast", new, target_type=pa.int64()))
    return count


def _in_set(cells: pa.Array, members: frozenset[str]) -> pa.Array:
    """Whether each of `cells` is one of `members`, false on a null cell."""
    return array_kernel(
        "fill_null",
        array_kernel("is_in", cells, value_set=pa.array(sorted(members), type=pa.string())),
        False,
    )


def row_cells(table: pa.Table, rows: pa.Array | None = None) -> pa.Array | None:
    """The `reporting_organisation` cell of each of `rows`, positions in `table`, or of every
    row of `table` when `rows` is None. None when `table` carries no such column."""
    if REPORTING_ORGANISATION_COLUMN not in table.column_names:
        return None
    cells = table.column(REPORTING_ORGANISATION_COLUMN)
    return (cells if rows is None else cells.take(rows)).combine_chunks()


def agreed_cells(*sides: pa.Array | None, count: int) -> pa.Array | None:
    """Each of `count` output rows' `reporting_organisation` cell where each of `sides`
    holds one cell per row, read off the rows it combines: the cell every side holds, and
    null where they differ or one is null. A side that is None, one whose rows carry no
    such column, holds null on every row. None when every side is None."""
    present = [side for side in sides if side is not None]
    if not present:
        return None
    if len(present) < len(sides):
        return repeated(None, count)
    agreed = present[0]
    for side in present[1:]:
        agreed = array_kernel(
            "if_else",
            array_kernel("fill_null", array_kernel("equal", agreed, side), False),
            agreed,
            pa.scalar(None, pa.string()),
        )
    return agreed


def attribute_column(cells: pa.Array | None) -> dict[str, pa.Array]:
    """`cells` as the output's `reporting_organisation` column, or no column when `cells` is
    None."""
    return {} if cells is None else {REPORTING_ORGANISATION_COLUMN: cells}


def frame_from_columns(
    columns: Mapping[str, pa.Array | pa.ChunkedArray], *, role_keys: Iterable[str]
) -> Frame:
    """An output `Frame` from named columns, validated, canonically sorted and
    checked for duplicate grain by `build_frame_from_arrow`, as `Frame.build`
    does for rows."""
    return build_frame_from_arrow(pa.table(dict(columns)), role_keys=role_keys)
