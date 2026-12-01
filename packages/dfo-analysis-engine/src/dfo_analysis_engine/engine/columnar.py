"""Arrow kernels the verb engines share: grouping a frame's table by key
columns, reading each group's members, masking and reading columns, and
building an output `Frame` from columns.

Group order is deterministic: groups appear in order of their first row, and
each group's rows keep their order in the input table.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import cast

import pyarrow as pa
from dfo_frame_grammar import (
    Frame,
    UnitCodes,
    array_kernel,
    build_frame_from_arrow,
    call_kernel,
    scalar_kernel,
    unit_codes,
)
from dfo_frame_grammar.grammar import TIME_PERIOD_COLUMN, UNIT_COLUMN, VALUE_COLUMN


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


@dataclass(frozen=True, slots=True)
class GroupCodes:
    """A table's rows partitioned by the values of some key columns, held as
    Arrow arrays: what `Groups` holds, with each row's group and each
    group's end left as arrays, so a partition into a million groups holds
    no Python object per group.

    Attributes:
        keys: as `Groups.keys`.
        codes: `int64`, each row's group number, in input row order.
        firsts: `int64`, each group's first row.
        indices: as `Groups.indices`.
        ends: `int64`, each group's end offset into `indices`, so group `g`'s
            rows are `indices[ends[g - 1]:ends[g]]`, from 0 for the first.
    """

    keys: pa.Table
    codes: pa.Array
    firsts: pa.Array
    indices: pa.Array
    ends: pa.Array

    @property
    def count(self) -> int:
        """The number of groups."""
        return len(self.ends)

    def sizes(self) -> pa.Array:
        """`int64`, how many rows each group holds."""
        return _run_lengths(self.ends)


def group_codes(table: pa.Table, keys: Sequence[str]) -> GroupCodes:
    """`table`'s rows grouped by equal values across `keys`, a null its own
    value, as `group_rows` groups them. No keys puts every row in one group,
    and an empty table has no groups."""
    codes, indices, ends = _grouped(table, keys)
    return GroupCodes(
        keys=table.select(list(keys)).take(codes.first_rows),
        codes=array_kernel("cast", codes.codes, pa.int64()),
        firsts=array_kernel("cast", codes.first_rows, pa.int64()),
        indices=indices,
        ends=ends,
    )


def _grouped(table: pa.Table, keys: Sequence[str]) -> tuple[UnitCodes, pa.Array, pa.Array]:
    """The grouping `group_codes` and `group_rows` share: each row's group
    code and each group's first row, the `int64` row indices in group order,
    and each group's `int64` end offset into them."""
    if keys:
        codes = unit_codes(
            pa.StructArray.from_arrays(
                [table.column(key).combine_chunks() for key in keys], names=list(keys)
            )
        )
    else:
        codes = UnitCodes(
            codes=pa.repeat(pa.scalar(0, type=pa.int64()), table.num_rows),
            first_rows=pa.array([0] if table.num_rows else [], type=pa.int64()),
        )
    # `unit_codes` numbers values by first occurrence, and `sort_indices` is
    # stable, so sorting by code yields groups in first-row order with each
    # group's rows ascending.
    order = array_kernel("sort_indices", codes.codes)
    indices = array_kernel("cast", order, pa.int64())
    run_ends = array_kernel("run_end_encode", array_kernel("take", codes.codes, order))
    assert isinstance(run_ends, pa.RunEndEncodedArray)
    return codes, indices, array_kernel("cast", run_ends.run_ends, pa.int64())


def _run_lengths(ends: pa.Array) -> pa.Array:
    """`int64`, the length of each run of `ends`, the `int64` end offsets of
    consecutive runs from 0."""
    if not len(ends):
        return ends
    starts = pa.concat_arrays([pa.array([0], type=pa.int64()), ends.slice(0, len(ends) - 1)])
    return array_kernel("subtract", ends, starts)


def code_counts(codes: pa.Array) -> pa.Array:
    """`int64`, how many times `codes` holds each code from 0 to its
    largest, for `codes` holding every code in that range at least once."""
    ordered = array_kernel("take", codes, array_kernel("sort_indices", codes))
    run_ends = array_kernel("run_end_encode", ordered)
    assert isinstance(run_ends, pa.RunEndEncodedArray)
    return _run_lengths(array_kernel("cast", run_ends.run_ends, pa.int64()))


def code_sums(codes: pa.Array, values: pa.Array) -> tuple[list[int], list[int]]:
    """Each distinct code of `codes`, ascending, and the sum of the `int64`
    `values` at its places, aligned with `codes`."""
    if not len(codes):
        return [], []
    order = array_kernel("sort_indices", codes)
    run_ends = array_kernel("run_end_encode", array_kernel("take", codes, order))
    assert isinstance(run_ends, pa.RunEndEncodedArray)
    last = array_kernel(
        "subtract", array_kernel("cast", run_ends.run_ends, pa.int64()), pa.scalar(1, pa.int64())
    )
    running = array_kernel(
        "take",
        array_kernel("cumulative_sum", array_kernel("take", values, order)),
        last,
    )
    before = pa.concat_arrays([pa.array([0], type=pa.int64()), running.slice(0, len(running) - 1)])
    return (
        cast("list[int]", array_kernel("cast", run_ends.values, pa.int64()).to_pylist()),
        cast("list[int]", array_kernel("subtract", running, before).to_pylist()),
    )


def group_rows(table: pa.Table, keys: Sequence[str]) -> Groups:
    """`table`'s rows grouped by equal values across `keys`, a null its own
    value. No keys puts every row in one group, and an empty table has no
    groups."""
    codes, indices, ends = _grouped(table, keys)
    return Groups(
        keys=table.select(list(keys)).take(codes.first_rows),
        indices=indices,
        offsets=(0, *ends.to_pylist()),  # ty: ignore[invalid-argument-type]  # pyarrow-stubs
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
    is absent. Groups appear in order of their first row in `table`."""
    combined = group_rows(table, tuple(dict.fromkeys((*keys, *entity_columns))))
    if not combined.count:
        return {}
    if not keys:
        return {(): combined.count}
    # `combined.keys` lists the combinations in first-row order, so grouping
    # it again by `keys` orders each group by its first row in `table` and
    # holds one row per entity of the group.
    groups = group_rows(combined.keys, keys)
    counts = [end - start for start, end in pairwise(groups.offsets)]
    names = zip(
        *(cast("list[str]", groups.keys.column(key).to_pylist()) for key in keys), strict=True
    )
    return dict(zip(names, counts, strict=True))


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


def equal_rows(left: pa.Table, right: pa.Table, column: str) -> int:
    """How many rows of `left` and `right`, two tables of one length aligned row by row,
    hold the same value in `column`, a non-null column."""
    equal = call_kernel("equal", left.column(column), right.column(column))
    return cast("int", scalar_kernel("sum", equal, min_count=0).as_py())


def equal_row_values(left: pa.Table, right: pa.Table, column: str) -> list[str]:
    """The distinct values, sorted, of `column` in the rows `equal_rows` counts: the
    rows of `left` and `right`, aligned row by row, that hold the same value in it."""
    equal = call_kernel("equal", left.column(column), right.column(column))
    held = left.column(column).filter(cast("pa.ChunkedArray", equal))
    return sorted(cast("list[str]", array_kernel("unique", held).to_pylist()))


def in_periods(table: pa.Table, periods: Iterable[str]) -> pa.Array:
    """Whether each row of `table` has its `time_period` in `periods`."""
    return array_kernel(
        "is_in",
        table.column(TIME_PERIOD_COLUMN).combine_chunks(),
        value_set=pa.array(list(periods), type=pa.string()),
    )


def positions(count: int) -> pa.Array:
    """`0` to `count - 1`, as an `int64` array."""
    ones = pa.repeat(pa.scalar(1, type=pa.int64()), count)
    return array_kernel(
        "subtract", array_kernel("cumulative_sum", ones), pa.scalar(1, type=pa.int64())
    )


def repeated(value: str | None, count: int) -> pa.Array:
    """`value` as a string column of `count` rows."""
    return pa.repeat(pa.scalar(value, type=pa.string()), count)


def constant(value: str, count: int) -> pa.Array:
    """`value` on `count` rows of an output frame's text column, held as one
    dictionary entry and an index per row. `frame_from_columns` decodes it,
    so the frame holds the same strings `repeated` gives, and the input it
    reads holds one copy of `value`."""
    return coded([value], pa.repeat(pa.scalar(0, type=pa.int32()), count))


def coded(values: Sequence[str], codes: pa.Array) -> pa.Array:
    """Each of `codes`, positions in `values`, as an output frame's text
    column, held as `values` and the codes: `frame_from_columns` decodes it
    to the strings themselves."""
    return pa.DictionaryArray.from_arrays(
        array_kernel("cast", codes, pa.int32()), pa.array(values, type=pa.string())
    )


# The output rows from which `release_freed_memory` returns the pool's free
# pages. A keyed `share_of` on linux/amd64, worst of two runs, peak growth
# with the release and without: 100,000 rows 97 and 132 MiB, 300,000 rows
# 216 and 324 MiB, 1,000,000 rows 725 and 983 MiB. At 10,000 and 30,000 rows
# the difference, 13 MiB, lies within the spread between runs of one arm.
# `release_unused` can be expensive, so its cost to a concurrent thread was
# measured on macOS: a 300,000-row keyed `share_of` in one thread beside a
# 1,000,000-row `run_aggregate` looping in another, three runs each, gave that
# thread a median latency of 905 ms with the release and 903 ms without (runs
# 853 to 929 ms against 888 to 946 ms), so the release stays on.
RELEASE_MIN_ROWS = 100_000


def release_freed_memory(*, rows: int) -> None:
    """Return the pages Arrow's memory pool holds free to the system, for an
    output frame of `rows` rows at least `RELEASE_MIN_ROWS`.

    A verb that builds Python objects per output row after its output frame
    calls this first: the frame's build sorts every column and frees its
    scratch, and a pool that keeps those pages resident leaves the objects
    to take new ones, so the process holds both at once. The release purges
    the free pages every thread's allocations left, which those threads then
    fault back in, so a smaller frame, whose scratch moves no peak, keeps
    them."""
    if rows >= RELEASE_MIN_ROWS:
        pa.default_memory_pool().release_unused()


def unit_column(table: pa.Table, *, count: int) -> pa.ChunkedArray:
    """`count` copies of the unit of `table`, a narrowed table whose rows all
    carry its resolved unit, as `table` holds it: a ref, a converted unit, or
    null."""
    return table.column(UNIT_COLUMN).take(pa.array([0] * count, type=pa.int64()))


def frame_from_columns(
    columns: Mapping[str, pa.Array | pa.ChunkedArray], *, role_keys: Iterable[str]
) -> Frame:
    """An output `Frame` from named columns, validated, canonically sorted and
    checked for duplicate grain by `build_frame_from_arrow`, as `Frame.build`
    does for rows."""
    return build_frame_from_arrow(pa.table(dict(columns)), role_keys=role_keys)
