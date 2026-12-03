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
import pyarrow.compute as pc
from dfo_frame_grammar import (
    Frame,
    UnitCodes,
    array_kernel,
    build_frame_from_arrow,
    call_kernel,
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


# Within the engine a `reporting_organisation` cell carries three things about its value: the
# member it shows, the one reporter every row it reads shares (null where they differ, a null
# counting as one); when a run names overlapping reporters, the overlapping reporters whose
# figures it adds: those every row of a sum, mean, maximum or minimum read, and those the
# numerator of a ratio, the left side of a difference or the current period of a growth rate
# read; and the other overlapping reporters whose figures it is read beside, those the
# denominator, the right side or the prior period read, which it adds none of but sets side by
# side with its own. A cell whose read reporters are at most the one it shows is that reporter
# alone, as a root's cell is. Any other cell is the shown member (empty for null), then
# `READ_SEPARATOR` and the reporters it adds where it adds any beyond the one it shows, then
# `FRAMED_SEPARATOR` and the reporters it is read beside where there are any beyond those, each
# list sorted and joined by `REPORTER_SEPARATOR`. The added reporters are the `reporters_summed`
# evidence; every reporter a cell names is what `named_reporters` counts for
# `reporters_combined`, so a later step keeping the row, and a filter, still count both sides
# behind it. `reported` turns the cells of a verb's output into the visible column.
REPORTER_SEPARATOR = "\x1f"
READ_SEPARATOR = "\x1e"
FRAMED_SEPARATOR = "\x1d"


def no_sets() -> pa.Array:
    """No reporter sets: the `summed_reporters` of a result whose values add none."""
    return pa.array([], type=pa.string())


@dataclass(frozen=True, slots=True)
class GroupCells:
    """Each value's reporter cell and how many overlapping reporters it adds together.

    Attributes:
        cells: per value, its reporter cell (`READ_SEPARATOR`).
        reporters: per value, how many overlapping reporters it adds together, as `int64`: the
            overlapping reporters its rows read, where it adds two or more rows, else 0.
        sets: per value, the overlapping reporters it reads, sorted and joined by
            `REPORTER_SEPARATOR`, or None when the run names no overlapping reporters.
    """

    cells: pa.Array
    reporters: pa.Array
    sets: pa.Array | None = None

    def take(self, rows: pa.Array) -> GroupCells:
        """The values at `rows`, in that order."""
        return GroupCells(
            cells=self.cells.take(rows),
            reporters=self.reporters.take(rows),
            sets=None if self.sets is None else self.sets.take(rows),
        )


def group_cells(
    table: pa.Table,
    groups: Groups,
    *,
    overlapping: frozenset[str] = frozenset(),
    adds: bool = False,
) -> GroupCells | None:
    """Each group's reporter cell, read off its rows' cells, and, when `adds`, how many members
    of `overlapping` a group of two or more rows adds together: every one its rows read. None
    when `table` carries no `reporting_organisation` column."""
    if REPORTING_ORGANISATION_COLUMN not in table.column_names:
        return None
    cells = table.column(REPORTING_ORGANISATION_COLUMN).combine_chunks().take(groups.indices)
    offsets = pa.array(groups.offsets, type=pa.int64())
    starts, ends = offsets.slice(0, groups.count), offsets.slice(1)
    # Every group holds a row, so its offsets rise strictly and number each sorted row's group.
    owners = (
        array_kernel(
            "run_end_decode", pa.RunEndEncodedArray.from_arrays(ends, _arange(groups.count))
        )
        if groups.count
        else pa.array([], type=pa.int64())
    )
    sizes = array_kernel("subtract", ends, starts)
    adding = (
        array_kernel("greater_equal", sizes, pa.scalar(2, pa.int64()))
        if adds and overlapping
        else None
    )
    return _combined(owners, cells, first=starts, overlapping=overlapping, adding=adding)


def row_members(
    *sides: pa.Array | None,
    overlapping: frozenset[str],
    adds: bool = False,
    carried: Sequence[int] | None = None,
) -> GroupCells | None:
    """Per output row of a verb combining `sides` row by row, each one reporter cell per row
    (`row_cells`), its reporter cell and, when `adds`, how many members of `overlapping` it
    adds together, every one its sides read. The cell shows the member every side shows, and
    carries the overlapping reporters the sides at the positions `carried` read, every side's
    when `carried` is None: those whose figures the value adds. A side that is None, one whose
    rows carry no `reporting_organisation` column, shows null on every row and reads none.
    None when every side is None."""
    present = [side for side in sides if side is not None]
    if not present:
        return None
    count = len(present[0])
    filled = [repeated(None, count) if side is None else side for side in sides]
    rows = _arange(count)
    adding = pa.repeat(pa.scalar(True), count) if adds and overlapping and len(sides) >= 2 else None
    reading = (
        None
        if carried is None
        else pa.concat_arrays(
            [pa.repeat(pa.scalar(index in carried), count) for index in range(len(filled))]
        )
    )
    return _combined(
        pa.concat_arrays([rows] * len(filled)),
        pa.concat_arrays(filled),
        first=rows,
        overlapping=overlapping,
        adding=adding,
        reading=reading,
    )


def agreed_cells(
    *sides: pa.Array | None, overlapping: frozenset[str], carried: Sequence[int] | None = None
) -> pa.Array | None:
    """Per output row of a verb combining `sides` row by row without adding them, its reporter
    cell (`row_members`), carrying the read reporters of the sides at `carried`. None when
    every side is None."""
    return cells_of(row_members(*sides, overlapping=overlapping, carried=carried))


def _arange(count: int) -> pa.Array:
    """`0, 1, ..., count - 1` as `int64`."""
    if not count:
        return pa.array([], type=pa.int64())
    ones = pa.repeat(pa.scalar(1, pa.int64()), count)
    return array_kernel("subtract", array_kernel("cumulative_sum", ones), pa.scalar(1, pa.int64()))


def _shown(cells: pa.Array) -> pa.Array:
    """The member each of `cells` shows: its text before `READ_SEPARATOR` or `FRAMED_SEPARATOR`,
    null when empty."""
    shown = array_kernel(
        "replace_substring_regex",
        cells,
        pattern=f"[{READ_SEPARATOR}{FRAMED_SEPARATOR}].*",
        replacement="",
    )
    return array_kernel(
        "if_else",
        array_kernel("equal", shown, pa.scalar("", pa.string())),
        pa.scalar(None, pa.string()),
        shown,
    )


def _carries_reads(cells: pa.Array) -> bool:
    """Whether some cell of `cells` names reporters beside the member it shows, read or
    read beside."""
    found = array_kernel(
        "match_substring_regex", cells, pattern=f"[{READ_SEPARATOR}{FRAMED_SEPARATOR}]"
    )
    return bool(scalar_kernel("any", found).as_py())


def _section(cells: pa.Array, separator: str) -> pa.Array:
    """The reporters each of `cells` names in its `separator` section, as a list per cell,
    empty where it has none (`READ_SEPARATOR`, `FRAMED_SEPARATOR`)."""
    after = array_kernel(
        "replace_substring_regex",
        cells,
        pattern=f"^[^{separator}]*({separator}|$)",
        replacement="",
    )
    text = array_kernel(
        "replace_substring_regex",
        after,
        pattern=f"[{READ_SEPARATOR}{FRAMED_SEPARATOR}].*",
        replacement="",
    )
    return array_kernel(
        "split_pattern",
        array_kernel("fill_null", text, pa.scalar("", pa.string())),
        pattern=REPORTER_SEPARATOR,
    )


@dataclass(frozen=True, slots=True)
class _DistinctCells:
    """Reporter cells read once per distinct value: `values`, each distinct cell, and
    `indices`, per cell the position of its value in `values`, null for a null cell. A frame of
    millions of rows holds a few thousand distinct cells, so each cell's text is parsed on
    `values` and taken back to the cells (`per_cell`). `reads` says whether some cell names
    reporters beside the member it shows (`_carries_reads`)."""

    values: pa.Array
    indices: pa.Array
    reads: bool

    @classmethod
    def of(cls, cells: pa.Array) -> _DistinctCells:
        encoded = cast(
            "pa.DictionaryArray",
            cells if pa.types.is_dictionary(cells.type) else cells.dictionary_encode(),
        )
        values = encoded.dictionary
        if not pa.types.is_string(values.type):
            values = array_kernel("cast", values, pa.string())
        return cls(values=values, indices=encoded.indices, reads=_carries_reads(values))

    def per_cell(self, parsed: pa.Array, *, where: pa.Array | None = None) -> pa.Array:
        """`parsed`, one entry per distinct value, as one entry per cell, of the cells `where`
        marks when given."""
        return parsed.take(self.indices if where is None else self.indices.filter(where))


def _owned_names(owners: pa.Array, names: pa.Array) -> tuple[pa.Array, pa.Array]:
    """`names`, a list per cell, flattened, beside the owner of the cell each came from, empty
    names dropped."""
    flat = array_kernel("list_flatten", names)
    owned = owners.take(array_kernel("list_parent_indices", names))
    keep = array_kernel("not_equal", flat, pa.scalar("", pa.string()))
    return owned.filter(keep), flat.filter(keep)


def _joined_per_owner(owners: pa.Array, names: pa.Array, count: int) -> tuple[pa.Array, pa.Array]:
    """The distinct `names` of each of `count` owners, sorted and joined by
    `REPORTER_SEPARATOR`, and how many each holds."""
    pairs = (
        pa.table({"owner": owners, "name": names})
        .group_by(["owner", "name"], use_threads=False)
        .aggregate([])
    )
    return _joined_pairs(pairs, count)


def _joined_pairs(pairs: pa.Table, count: int) -> tuple[pa.Array, pa.Array]:
    """The names of each of `count` owners in `pairs`, distinct `owner` and `name` rows,
    sorted and joined by `REPORTER_SEPARATOR`, and how many each holds."""
    pairs = pairs.sort_by([("owner", "ascending"), ("name", "ascending")])
    per_owner = pairs.group_by("owner", use_threads=False).aggregate([("name", "count")])  # ty: ignore[invalid-argument-type]  # pyarrow-stubs
    counts = array_kernel(
        "fill_null",
        per_owner.column("name_count")
        .combine_chunks()
        .take(
            array_kernel(
                "index_in", _arange(count), value_set=per_owner.column("owner").combine_chunks()
            )
        ),
        pa.scalar(0, pa.int64()),
    )
    offsets = pa.concat_arrays(
        [pa.array([0], type=pa.int64()), array_kernel("cumulative_sum", counts)]
    ).cast(pa.int32())
    joined = array_kernel(
        "binary_join",
        pa.ListArray.from_arrays(offsets, pairs.column("name").combine_chunks()),  # ty: ignore[no-matching-overload]  # pyarrow-stubs
        REPORTER_SEPARATOR,
    )
    return joined, counts


def _combined(
    owners: pa.Array,
    cells: pa.Array,
    *,
    first: pa.Array,
    overlapping: frozenset[str],
    adding: pa.Array | None,
    reading: pa.Array | None = None,
) -> GroupCells:
    """The reporter cell of each value whose cells `cells` are, `owners` giving each cell's
    value and `first` each value's first cell, and how many overlapping reporters each value
    `adding` marks adds together. A value carries the read reporters of the cells `reading`
    marks, of every cell when it is None. Every value owns at least one cell."""
    count = len(first)
    zeros = pa.repeat(pa.scalar(0, pa.int64()), count)
    if not count:
        return GroupCells(cells=pa.array([], type=pa.string()), reporters=zeros)
    distinct_cells = _DistinctCells.of(cells)
    reads = distinct_cells.reads
    shown = distinct_cells.per_cell(_shown(distinct_cells.values)) if reads else cells
    distinct = (
        pa.table({"owner": owners, "shown": shown})
        .group_by("owner", use_threads=False)
        .aggregate([("shown", "count_distinct", pc.CountOptions(mode="all"))])  # ty: ignore[invalid-argument-type]  # pyarrow-stubs
        .sort_by("owner")
        .column("shown_count_distinct")
        .combine_chunks()
    )
    out_shown = array_kernel(
        "if_else",
        array_kernel("equal", distinct, pa.scalar(1, pa.int64())),
        shown.take(first),
        pa.scalar(None, pa.string()),
    )
    if not overlapping:
        return GroupCells(cells=out_shown, reporters=zeros)

    # Each value's read reporters: those a cell names after `READ_SEPARATOR`, and the member a
    # cell naming none shows, where it overlaps.
    plain = (
        distinct_cells.per_cell(
            array_kernel(
                "invert",
                array_kernel("match_substring", distinct_cells.values, pattern=READ_SEPARATOR),
            )
        )
        if reads
        else pa.repeat(pa.scalar(True), len(cells))
    )
    overlapping_shown = _in_set(shown, overlapping)
    implicit = array_kernel("and", array_kernel("fill_null", plain, True), overlapping_shown)
    if reading is not None:
        implicit = array_kernel("and", implicit, reading)
    owner_parts = [owners.filter(implicit)]
    member_parts = [shown.filter(implicit)]
    if reads:
        carried = array_kernel("invert", array_kernel("fill_null", plain, True))
        if reading is not None:
            carried = array_kernel("and", carried, reading)
        read_owners, read_names = _owned_names(
            owners.filter(carried),
            distinct_cells.per_cell(_section(distinct_cells.values, READ_SEPARATOR), where=carried),
        )
        owner_parts.append(read_owners)
        member_parts.append(read_names)
    read_owner_column = pa.concat_arrays(owner_parts)
    read_name_column = pa.concat_arrays(member_parts)
    sets, read_counts = _joined_per_owner(read_owner_column, read_name_column, count)
    beyond_shown = array_kernel(
        "greater",
        read_counts,
        array_kernel("cast", _in_set(out_shown, overlapping), target_type=pa.int64()),
    )
    added = array_kernel(
        "if_else",
        beyond_shown,
        array_kernel(
            "binary_join_element_wise",
            array_kernel("fill_null", out_shown, pa.scalar("", pa.string())),
            sets,
            READ_SEPARATOR,
        ),
        out_shown,
    )
    if not reads and reading is None:
        # Every member a plain cell names is the one it shows, which `known` holds when every
        # cell is read, so no value is read beside another reporter.
        return GroupCells(
            cells=added,
            reporters=zeros
            if adding is None
            else array_kernel("if_else", adding, read_counts, pa.scalar(0, pa.int64())),
            sets=sets,
        )
    framed, framed_counts = _framed(
        owners,
        distinct_cells,
        shown=shown,
        overlapping_shown=overlapping_shown,
        known=pa.table(
            {
                "owner": pa.concat_arrays(
                    [read_owner_column, _arange(count).filter(_in_set(out_shown, overlapping))]
                ),
                "name": pa.concat_arrays(
                    [read_name_column, out_shown.filter(_in_set(out_shown, overlapping))]
                ),
            }
        ),
        count=count,
    )
    return GroupCells(
        cells=array_kernel(
            "if_else",
            array_kernel("greater", framed_counts, pa.scalar(0, pa.int64())),
            array_kernel(
                "binary_join_element_wise",
                array_kernel("fill_null", added, pa.scalar("", pa.string())),
                framed,
                FRAMED_SEPARATOR,
            ),
            added,
        ),
        reporters=zeros
        if adding is None
        else array_kernel("if_else", adding, read_counts, pa.scalar(0, pa.int64())),
        sets=sets,
    )


def _framed(
    owners: pa.Array,
    cells: _DistinctCells,
    *,
    shown: pa.Array,
    overlapping_shown: pa.Array,
    known: pa.Table,
    count: int,
) -> tuple[pa.Array, pa.Array]:
    """The overlapping reporters each of `count` values is read beside beyond those `known`
    already names for it (its added reporters and the member it shows), sorted and joined by
    `REPORTER_SEPARATOR`, and how many: every overlapping reporter any of its cells names,
    whether the value adds it or not (`FRAMED_SEPARATOR`)."""
    owner_parts = [owners.filter(overlapping_shown)]
    name_parts = [shown.filter(overlapping_shown)]
    if cells.reads:
        for separator in (READ_SEPARATOR, FRAMED_SEPARATOR):
            named_owners, named = _owned_names(
                owners, cells.per_cell(_section(cells.values, separator))
            )
            owner_parts.append(named_owners)
            name_parts.append(named)
    named = sum(len(part) for part in owner_parts)
    # One pass over the names each value is known by and those it names: a pair any known row
    # holds is left out.
    pairs = (
        pa.table(
            {
                "owner": pa.concat_arrays([*owner_parts, known.column("owner").combine_chunks()]),
                "name": pa.concat_arrays([*name_parts, known.column("name").combine_chunks()]),
                "known": pa.concat_arrays(
                    [
                        pa.repeat(pa.scalar(False), named),
                        pa.repeat(pa.scalar(True), known.num_rows),
                    ]
                ),
            }
        )
        .group_by(["owner", "name"], use_threads=False)
        .aggregate([("known", "any")])  # ty: ignore[invalid-argument-type]  # pyarrow-stubs
    )
    beyond = pairs.filter(array_kernel("invert", pairs.column("known_any").combine_chunks()))
    return _joined_pairs(beyond.select(["owner", "name"]), count)


def reporters_summed(counts: pa.Array | None) -> int:
    """The most reporters `counts`, a per-value count of the overlapping reporters a value adds
    together (`GroupCells.reporters`), names on one value when it is two or more, else 0, since
    a value one reporter supplies adds no accounts together."""
    if counts is None or not len(counts):
        return 0
    most = cast("int | None", scalar_kernel("max", counts).as_py()) or 0
    return most if most >= 2 else 0


def named_reporters(
    cells: pa.Array | pa.ChunkedArray | None, overlapping: frozenset[str]
) -> frozenset[str]:
    """The members of `overlapping` that `cells`, `reporting_organisation` cells, name: each
    cell's member, the reporters it adds and those it is read beside (`READ_SEPARATOR`,
    `FRAMED_SEPARATOR`, `REPORTER_SEPARATOR`). Rows
    whose cells name two or more set the figures of that many reporting organisations side by
    side, the count the `reporters_combined` warning states. Empty when `cells` is None."""
    if cells is None or not overlapping or not len(cells):
        return frozenset()
    column = pa.concat_arrays(cells.chunks) if isinstance(cells, pa.ChunkedArray) else cells
    if pa.types.is_dictionary(column.type):
        column = array_kernel("cast", column, pa.string())
    # Distinct cells first: a frame of millions of rows names a few thousand reporters.
    parts = array_kernel(
        "split_pattern_regex",
        array_kernel("unique", column),
        pattern=f"[{READ_SEPARATOR}{FRAMED_SEPARATOR}{REPORTER_SEPARATOR}]",
    )
    named = array_kernel("unique", array_kernel("list_flatten", parts)).drop_null()
    held = array_kernel("is_in", named, value_set=pa.array(sorted(overlapping), type=pa.string()))
    return frozenset(cast("list[str]", named.filter(held).to_pylist()))


def cells_of(found: GroupCells | None) -> pa.Array | None:
    """`found`'s cells, or None when its table carries no `reporting_organisation` column."""
    return None if found is None else found.cells


def reporters_of(*found: GroupCells | None) -> int:
    """The most reporters one value of any of `found` adds together (`reporters_summed`)."""
    return max((reporters_summed(each.reporters) for each in found if each is not None), default=0)


def summed_sets_of(*found: GroupCells | None) -> pa.Array:
    """The distinct sets of overlapping reporters the values of `found` adding two or more of
    them add together, each sorted and joined by `REPORTER_SEPARATOR`. A policy naming two
    members of one of them still warns of that value (`reporters_summed`), whichever other
    reporters it drops. Empty when no value adds two."""
    parts = [
        each.sets.filter(array_kernel("greater_equal", each.reporters, pa.scalar(2, pa.int64())))
        for each in found
        if each is not None and each.sets is not None
    ]
    return distinct_sets(*parts)


def distinct_sets(*sets: pa.Array) -> pa.Array:
    """The distinct sets of `sets`, each array of sets joined by `REPORTER_SEPARATOR`."""
    present = [each for each in sets if len(each)]
    if not present:
        return no_sets()
    return array_kernel("unique", pa.concat_arrays(present))


def reporter_sets(sets: pa.Array) -> frozenset[frozenset[str]]:
    """`sets`, each joined by `REPORTER_SEPARATOR`, as Python sets."""
    return frozenset(
        frozenset(each.split(REPORTER_SEPARATOR)) for each in cast("list[str]", sets.to_pylist())
    )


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


def reported(frame: Frame) -> tuple[Frame, pa.Array | None]:
    """A verb's output `frame`, built with reporter cells, as the frame it shows, each cell
    the member it shows (`READ_SEPARATOR`), with the reporter cells in its row order. No cells
    when `frame` carries no `reporting_organisation` column or no cell names read reporters,
    since its column then is what it shows."""
    if REPORTING_ORGANISATION_COLUMN not in frame.columns:
        return frame, None
    cells = frame.table.column(REPORTING_ORGANISATION_COLUMN).combine_chunks()
    if not _carries_reads(cells):
        return frame, None
    return with_reporter_cells(frame, _shown(cells)), cells


def with_reporter_cells(frame: Frame, cells: pa.Array | None) -> Frame:
    """`frame` with `cells` in its `reporting_organisation` column, row for row, or `frame`
    itself when `cells` is None. A verb reading the result reads each row's reporter cell."""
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
