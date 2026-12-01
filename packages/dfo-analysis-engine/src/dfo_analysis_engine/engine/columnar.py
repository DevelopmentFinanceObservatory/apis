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


# Within the engine a `reporting_organisation` cell names a set of reporters: the reporters whose
# rows a value reads, sorted and joined by this separator, with an empty name standing for rows
# that name no reporter. A root's cell names its row's one reporter, or is null, the set of the
# empty name alone. `reported` turns the cells of a verb's output into the visible column.
REPORTER_SEPARATOR = "\x1f"


@dataclass(frozen=True, slots=True)
class GroupCells:
    """Each value's reporter cell, the set of reporters whose rows it reads, and how many of
    the overlapping reporters it adds together.

    Attributes:
        cells: per value, its reporter cell (`REPORTER_SEPARATOR`).
        reporters: per value, how many members of `overlapping` its cell names, as `int64`.
        overlapping: the overlapping reporters (`group_cells`) the counts read.
    """

    cells: pa.Array
    reporters: pa.Array
    overlapping: frozenset[str] = frozenset()

    def take(self, rows: pa.Array) -> GroupCells:
        """The values at `rows`, in that order."""
        return GroupCells(
            cells=self.cells.take(rows),
            reporters=self.reporters.take(rows),
            overlapping=self.overlapping,
        )


def group_cells(
    table: pa.Table, groups: Groups, *, overlapping: frozenset[str] = frozenset()
) -> GroupCells | None:
    """Each group's reporter cell, the union of its rows' cells, and how many members of
    `overlapping` it names, the reporters whose accounts a sum over the group adds together.
    The count is 0 on every group when `overlapping` is empty. None when `table` carries no
    `reporting_organisation` column."""
    if REPORTING_ORGANISATION_COLUMN not in table.column_names:
        return None
    cells = table.column(REPORTING_ORGANISATION_COLUMN).combine_chunks().take(groups.indices)
    # Every group holds a row, so its offsets rise strictly and number each sorted row's group.
    group_of_row = (
        array_kernel(
            "run_end_decode",
            pa.RunEndEncodedArray.from_arrays(
                pa.array(groups.offsets[1:], type=pa.int64()),
                pa.array(range(groups.count), type=pa.int64()),
            ),
        )
        if groups.count
        else pa.array([], type=pa.int64())
    )
    return _counted(_union(group_of_row, cells, count=groups.count), overlapping)


def row_members(*sides: pa.Array | None, overlapping: frozenset[str]) -> GroupCells | None:
    """Per output row of a verb combining `sides` row by row, each one reporter cell per row
    (`row_cells`), the union of its sides' cells and how many members of `overlapping` it
    names. A side that is None, one whose rows carry no `reporting_organisation` column,
    adds the empty name on every row. None when every side is None."""
    present = [side for side in sides if side is not None]
    if not present:
        return None
    count = len(present[0])
    filled = [repeated(None, count) if side is None else side for side in sides]
    owners = pa.concat_arrays([pa.array(range(count), type=pa.int64())] * len(filled))
    return _counted(_union(owners, pa.concat_arrays(filled), count=count), overlapping)


def agreed_cells(*sides: pa.Array | None) -> pa.Array | None:
    """Per output row of a verb combining `sides` row by row, the union of its sides' reporter
    cells (`row_members`). None when every side is None."""
    return cells_of(row_members(*sides, overlapping=frozenset()))


def _union(owners: pa.Array, cells: pa.Array, *, count: int) -> pa.Array:
    """The reporter cell of each of `count` values, the union of the `cells` it owns: `owners`
    gives each cell's value, and every value owns at least one cell."""
    if not count:
        return pa.array([], type=pa.string())
    names = array_kernel(
        "split_pattern",
        array_kernel("fill_null", cells, pa.scalar("", pa.string())),
        pattern=REPORTER_SEPARATOR,
    )
    pairs = (
        pa.table(
            {
                "owner": owners.take(array_kernel("list_parent_indices", names)),
                "name": array_kernel("list_flatten", names),
            }
        )
        .group_by(["owner", "name"], use_threads=False)
        .aggregate([])
        .sort_by([("owner", "ascending"), ("name", "ascending")])
    )
    run_ends = array_kernel("run_end_encode", pairs.column("owner").combine_chunks())
    assert isinstance(run_ends, pa.RunEndEncodedArray)
    sets = pa.ListArray.from_arrays(
        pa.array([0, *run_ends.run_ends.to_pylist()], type=pa.int32()),  # ty: ignore[invalid-argument-type]  # pyarrow-stubs
        pairs.column("name").combine_chunks(),
    )
    joined = array_kernel("binary_join", sets, REPORTER_SEPARATOR)
    return array_kernel(
        "if_else",
        array_kernel("equal", joined, pa.scalar("", pa.string())),
        pa.scalar(None, pa.string()),
        joined,
    )


def _counted(cells: pa.Array, overlapping: frozenset[str]) -> GroupCells:
    """`cells` with how many members of `overlapping` each names."""
    if not overlapping or not len(cells):
        return GroupCells(
            cells=cells,
            reporters=pa.repeat(pa.scalar(0, pa.int64()), len(cells)),
            overlapping=overlapping,
        )
    names = array_kernel(
        "split_pattern",
        array_kernel("fill_null", cells, pa.scalar("", pa.string())),
        pattern=REPORTER_SEPARATOR,
    )
    counted = (
        pa.table(
            {
                "value": array_kernel("list_parent_indices", names),
                "named": array_kernel(
                    "cast",
                    _in_set(array_kernel("list_flatten", names), overlapping),
                    target_type=pa.int64(),
                ),
            }
        )
        .group_by("value", use_threads=False)
        .aggregate([("named", "sum")])  # ty: ignore[invalid-argument-type]  # pyarrow-stubs
        .sort_by("value")
    )
    return GroupCells(
        cells=cells,
        reporters=counted.column("named_sum").combine_chunks(),
        overlapping=overlapping,
    )


def reporters_summed(counts: pa.Array | None) -> int:
    """The most reporters `counts`, a per-value count of the overlapping reporters a sum
    folds (`GroupCells.reporters`), names on one value when it is two or more, else 0, since a
    value one reporter supplies adds no accounts together."""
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


def summed_sets_of(*found: GroupCells | None) -> frozenset[frozenset[str]]:
    """The overlapping reporters each value of `found` adding two or more of them adds
    together, as distinct sets, keeping only the largest (`maximal_sets`). A policy naming two
    members of one of them still warns of that value (`reporters_summed`), whichever other
    reporters it drops. Empty when no value adds two."""
    sets: set[frozenset[str]] = set()
    for each in found:
        if each is None or not each.overlapping or not len(each.reporters):
            continue
        summing = each.cells.filter(
            array_kernel("greater_equal", each.reporters, pa.scalar(2, pa.int64()))
        )
        for cell in cast("list[str]", array_kernel("unique", summing).to_pylist()):
            sets.add(frozenset(cell.split(REPORTER_SEPARATOR)) & each.overlapping)
    return maximal_sets(sets)


def maximal_sets(sets: Iterable[frozenset[str]]) -> frozenset[frozenset[str]]:
    """`sets` without any set another of them holds, since a policy warning of a set warns
    of every set holding it."""
    distinct = set(sets)
    return frozenset(each for each in distinct if not any(each < other for other in distinct))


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


def attribute_column(cells: pa.Array | None) -> dict[str, pa.Array]:
    """`cells` as the output's `reporting_organisation` column, or no column when `cells` is
    None."""
    return {} if cells is None else {REPORTING_ORGANISATION_COLUMN: cells}


def visible_cells(cells: pa.Array) -> pa.Array:
    """The `reporting_organisation` column a frame shows for reporter `cells`: the one
    reporter a cell names, null where it names several or rows naming none."""
    return array_kernel(
        "if_else",
        array_kernel(
            "fill_null",
            array_kernel("match_substring", cells, pattern=REPORTER_SEPARATOR),
            True,
        ),
        pa.scalar(None, pa.string()),
        cells,
    )


def reported(frame: Frame) -> tuple[Frame, pa.Array | None]:
    """A verb's output `frame`, built with reporter cells, as the frame it shows
    (`visible_cells`), with those cells in its row order. No cells when `frame` carries no
    `reporting_organisation` column."""
    if REPORTING_ORGANISATION_COLUMN not in frame.columns:
        return frame, None
    cells = frame.table.column(REPORTING_ORGANISATION_COLUMN).combine_chunks()
    return with_reporter_cells(frame, visible_cells(cells)), cells


def with_reporter_cells(frame: Frame, cells: pa.Array | None) -> Frame:
    """`frame` with `cells` in its `reporting_organisation` column, row for row, or `frame`
    itself when `cells` is None. A verb reading the result reads each row's reporter set."""
    if cells is None:
        return frame
    position = frame.columns.index(REPORTING_ORGANISATION_COLUMN)
    return Frame.from_table(
        columns=frame.columns,
        table=frame.table.set_column(position, frame.table.schema.field(position), cells),
    )


def frame_from_columns(
    columns: Mapping[str, pa.Array | pa.ChunkedArray], *, role_keys: Iterable[str]
) -> Frame:
    """An output `Frame` from named columns, validated, canonically sorted and
    checked for duplicate grain by `build_frame_from_arrow`, as `Frame.build`
    does for rows."""
    return build_frame_from_arrow(pa.table(dict(columns)), role_keys=role_keys)
