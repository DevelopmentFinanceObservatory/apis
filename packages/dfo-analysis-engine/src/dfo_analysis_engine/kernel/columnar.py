"""Arrow kernels the verbs share.

Groups appear in order of their first row, and each group's rows keep their input order.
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
    """A table's rows partitioned by key columns.

    Group `g`'s rows are `indices[offsets[g]:offsets[g + 1]]`, ascending. With no key columns,
    `keys` has no columns and Arrow reports zero rows, but `count` still counts one group.
    """

    keys: pa.Table
    indices: pa.Array
    offsets: tuple[int, ...]

    @property
    def count(self) -> int:
        return len(self.offsets) - 1


@dataclass(frozen=True, slots=True)
class GroupCodes:
    """`Groups` as Arrow arrays, so a million groups do not allocate a Python object each.

    Group `g`'s rows are `indices[ends[g - 1]:ends[g]]`, from 0 for the first.
    """

    keys: pa.Table
    codes: pa.Array
    firsts: pa.Array
    indices: pa.Array
    ends: pa.Array

    @property
    def count(self) -> int:
        return len(self.ends)

    def sizes(self) -> pa.Array:
        return _run_lengths(self.ends)


def group_codes(table: pa.Table, keys: Sequence[str]) -> GroupCodes:
    """A null is a value. No keys puts every row in one group, and an empty table has no groups."""
    codes, indices, ends = _grouped(table, keys)
    return GroupCodes(
        keys=table.select(list(keys)).take(codes.first_rows),
        codes=array_kernel("cast", codes.codes, pa.int64()),
        firsts=array_kernel("cast", codes.first_rows, pa.int64()),
        indices=indices,
        ends=ends,
    )


def _grouped(table: pa.Table, keys: Sequence[str]) -> tuple[UnitCodes, pa.Array, pa.Array]:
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
    # `unit_codes` numbers by first occurrence and the sort is stable, so groups come out in
    # first-row order with rows ascending.
    order = array_kernel("sort_indices", codes.codes)
    indices = array_kernel("cast", order, pa.int64())
    run_ends = array_kernel("run_end_encode", array_kernel("take", codes.codes, order))
    assert isinstance(run_ends, pa.RunEndEncodedArray)
    return codes, indices, array_kernel("cast", run_ends.run_ends, pa.int64())


def _run_lengths(ends: pa.Array) -> pa.Array:
    if not len(ends):
        return ends
    starts = pa.concat_arrays([pa.array([0], type=pa.int64()), ends.slice(0, len(ends) - 1)])
    return array_kernel("subtract", ends, starts)


def code_counts(codes: pa.Array) -> pa.Array:
    """`codes` must contain every code from 0 to the largest."""
    ordered = array_kernel("take", codes, array_kernel("sort_indices", codes))
    run_ends = array_kernel("run_end_encode", ordered)
    assert isinstance(run_ends, pa.RunEndEncodedArray)
    return _run_lengths(array_kernel("cast", run_ends.run_ends, pa.int64()))


def code_sums(codes: pa.Array, values: pa.Array) -> tuple[list[int], list[int]]:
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
    """A null is a value. No keys puts every row in one group, and an empty table has no groups."""
    codes, indices, ends = _grouped(table, keys)
    return Groups(
        keys=table.select(list(keys)).take(codes.first_rows),
        indices=indices,
        offsets=(0, *ends.to_pylist()),  # ty: ignore[invalid-argument-type]  # pyarrow-stubs
    )


@dataclass(frozen=True, slots=True)
class GroupMembers:
    """`value` and `time_period` of every grouped row. `period_codes` index the sorted `periods`, so
    comparing codes compares periods.
    """

    periods: list[str]
    values: list[float]
    period_codes: list[int]
    offsets: tuple[int, ...]

    def of(self, group: int) -> tuple[list[float], list[int]]:
        start, end = self.offsets[group], self.offsets[group + 1]
        return self.values[start:end], self.period_codes[start:end]


def entity_counts(
    table: pa.Table, *, keys: Sequence[str], entity_columns: Iterable[str]
) -> dict[tuple[str, ...], int]:
    """Per group, the number of distinct `entity_columns` combinations, 1 when none lies outside
    `keys`. A group with no row is absent.
    """
    combined = group_rows(table, tuple(dict.fromkeys((*keys, *entity_columns))))
    if not combined.count:
        return {}
    if not keys:
        return {(): combined.count}
    # `combined.keys` is in first-row order, so regrouping keeps that order.
    groups = group_rows(combined.keys, keys)
    counts = [end - start for start, end in pairwise(groups.offsets)]
    names = zip(
        *(cast("list[str]", groups.keys.column(key).to_pylist()) for key in keys), strict=True
    )
    return dict(zip(names, counts, strict=True))


def keys_unique(table: pa.Table, keys: Sequence[str]) -> bool:
    return group_rows(table, keys).count == table.num_rows


def group_members(table: pa.Table, groups: Groups) -> GroupMembers:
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
    """`column` must be a non-null string column."""
    return sorted(cast("list[str]", array_kernel("unique", table.column(column)).to_pylist()))


def count_distinct(table: pa.Table, column: str) -> int:
    return cast("int", scalar_kernel("count_distinct", table.column(column)).as_py())


def equal_rows(left: pa.Table, right: pa.Table, column: str) -> int:
    """Both tables are aligned row by row, and `column` is non-null."""
    equal = call_kernel("equal", left.column(column), right.column(column))
    return cast("int", scalar_kernel("sum", equal, min_count=0).as_py())


def equal_row_values(left: pa.Table, right: pa.Table, column: str) -> list[str]:
    equal = call_kernel("equal", left.column(column), right.column(column))
    held = left.column(column).filter(cast("pa.ChunkedArray", equal))
    return sorted(cast("list[str]", array_kernel("unique", held).to_pylist()))


def in_periods(table: pa.Table, periods: Iterable[str]) -> pa.Array:
    return array_kernel(
        "is_in",
        table.column(TIME_PERIOD_COLUMN).combine_chunks(),
        value_set=pa.array(list(periods), type=pa.string()),
    )


def positions(count: int) -> pa.Array:
    ones = pa.repeat(pa.scalar(1, type=pa.int64()), count)
    return array_kernel(
        "subtract", array_kernel("cumulative_sum", ones), pa.scalar(1, type=pa.int64())
    )


def repeated(value: str | None, count: int) -> pa.Array:
    return pa.repeat(pa.scalar(value, type=pa.string()), count)


def constant(value: str, count: int) -> pa.Array:
    """Dictionary-encoded, so the input of `frame_from_columns`, which decodes it, has one copy."""
    return coded([value], pa.repeat(pa.scalar(0, type=pa.int32()), count))


def coded(values: Sequence[str], codes: pa.Array) -> pa.Array:
    return pa.DictionaryArray.from_arrays(
        array_kernel("cast", codes, pa.int32()), pa.array(values, type=pa.string())
    )


# Output rows from which the pool's free pages are returned: smaller frames move no memory peak.
RELEASE_MIN_ROWS = 100_000


def release_freed_memory(*, rows: int) -> None:
    """Return free pages from Arrow's pool for an output frame of at least `RELEASE_MIN_ROWS` rows.

    Call this before building Python objects per output row, or the process has in memory both the
    frame build's scratch and the objects.
    """
    if rows >= RELEASE_MIN_ROWS:
        pa.default_memory_pool().release_unused()


def unit_column(table: pa.Table, *, count: int) -> pa.ChunkedArray:
    """`count` copies of the unit of `table`, whose rows all have one unit, possibly null."""
    return table.column(UNIT_COLUMN).take(pa.array([0] * count, type=pa.int64()))


# A `reporting_organisation` cell includes the shown member (the one reporter all its rows share,
# else empty), the overlapping reporters whose numbers it adds (sum, mean, max, min, numerator, left
# side, current period) after `READ_SEPARATOR`, and those it is only read beside (denominator, right
# side, prior period) after `FRAMED_SEPARATOR`. Lists are sorted, joined by `REPORTER_SEPARATOR`,
# and omitted when they add nothing beyond what is already named. Added reporters are the
# `reporters_summed` evidence, every named one counts for `reporters_combined`, and `reported` turns
# cells into the visible column.
REPORTER_SEPARATOR = "\x1f"
READ_SEPARATOR = "\x1e"
FRAMED_SEPARATOR = "\x1d"


def no_sets() -> pa.Array:
    return pa.array([], type=pa.string())


@dataclass(frozen=True, slots=True)
class GroupCells:
    """Per value, its cell, how many overlapping reporters it adds (0 for fewer than two rows) and
    the set it reads (None when the run names no overlapping reporters).
    """

    cells: pa.Array
    reporters: pa.Array
    sets: pa.Array | None = None

    def take(self, rows: pa.Array) -> GroupCells:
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
    """Each group's reporter cell, and with `adds` how many of `overlapping` a group of two or more
    rows adds. None when `table` has no `reporting_organisation` column.
    """
    if REPORTING_ORGANISATION_COLUMN not in table.column_names:
        return None
    cells = table.column(REPORTING_ORGANISATION_COLUMN).combine_chunks().take(groups.indices)
    offsets = pa.array(groups.offsets, type=pa.int64())
    starts, ends = offsets.slice(0, groups.count), offsets.slice(1)
    # Every group has a row, so offsets rise strictly and number each sorted row's group.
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
    """`group_cells` for a verb combining `sides` row by row, each one cell per row.

    `carried` are the positions of the sides whose numbers the value adds, None meaning all. A side
    that is None shows null and reads none. None when every side is None.
    """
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
    return cells_of(row_members(*sides, overlapping=overlapping, carried=carried))


def _arange(count: int) -> pa.Array:
    if not count:
        return pa.array([], type=pa.int64())
    ones = pa.repeat(pa.scalar(1, pa.int64()), count)
    return array_kernel("subtract", array_kernel("cumulative_sum", ones), pa.scalar(1, pa.int64()))


def _shown(cells: pa.Array) -> pa.Array:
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
    found = array_kernel(
        "match_substring_regex", cells, pattern=f"[{READ_SEPARATOR}{FRAMED_SEPARATOR}]"
    )
    return bool(scalar_kernel("any", found).as_py())


def _section(cells: pa.Array, separator: str) -> pa.Array:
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
    """Cells parsed once per distinct value, since millions of rows have a few thousand distinct
    cells.
    """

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
        return parsed.take(self.indices if where is None else self.indices.filter(where))


def _owned_names(owners: pa.Array, names: pa.Array) -> tuple[pa.Array, pa.Array]:
    flat = array_kernel("list_flatten", names)
    owned = owners.take(array_kernel("list_parent_indices", names))
    keep = array_kernel("not_equal", flat, pa.scalar("", pa.string()))
    return owned.filter(keep), flat.filter(keep)


def _joined_per_owner(owners: pa.Array, names: pa.Array, count: int) -> tuple[pa.Array, pa.Array]:
    pairs = (
        pa.table({"owner": owners, "name": names})
        .group_by(["owner", "name"], use_threads=False)
        .aggregate([])
    )
    return _joined_pairs(pairs, count)


def _joined_pairs(pairs: pa.Table, count: int) -> tuple[pa.Array, pa.Array]:
    pairs = pairs.sort_by([("owner", "ascending"), ("name", "ascending")])
    per_owner = pairs.group_by("owner", use_threads=False).aggregate([("name", "count")])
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
    """The cell of each value, from the cells that `owners` assigns to it. Every value owns at least
    one cell. `reading` marks the cells whose read reporters count, None meaning all.
    """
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
        .aggregate([("shown", "count_distinct", pc.CountOptions(mode="all"))])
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

    # Read reporters: those after `READ_SEPARATOR`, and the shown member of a cell naming none, if
    # it overlaps.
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
        # Every member a plain cell names is its shown one, which `known` has when every cell is
        # read.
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
    """The overlapping reporters each value is read beside beyond those `known` names for it."""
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
    # Any pair present in a known row is left out.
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
        .aggregate([("known", "any")])
    )
    beyond = pairs.filter(array_kernel("invert", pairs.column("known_any").combine_chunks()))
    return _joined_pairs(beyond.select(["owner", "name"]), count)


def reporters_summed(counts: pa.Array | None) -> int:
    """The most reporters one value adds, or 0 below two, since one reporter adds no accounts
    together.
    """
    if counts is None or not len(counts):
        return 0
    most = cast("int | None", scalar_kernel("max", counts).as_py()) or 0
    return most if most >= 2 else 0


def named_reporters(
    cells: pa.Array | pa.ChunkedArray | None, overlapping: frozenset[str]
) -> frozenset[str]:
    """The members of `overlapping` that `cells` name, shown, added or read beside. Two or more set
    the numbers of that many organisations side by side (`reporters_combined`).
    """
    if cells is None or not overlapping or not len(cells):
        return frozenset()
    column = pa.concat_arrays(cells.chunks) if isinstance(cells, pa.ChunkedArray) else cells
    if pa.types.is_dictionary(column.type):
        column = array_kernel("cast", column, pa.string())
    # Distinct cells first, since few reporters repeat over millions of rows.
    parts = array_kernel(
        "split_pattern_regex",
        array_kernel("unique", column),
        pattern=f"[{READ_SEPARATOR}{FRAMED_SEPARATOR}{REPORTER_SEPARATOR}]",
    )
    named = array_kernel("unique", array_kernel("list_flatten", parts)).drop_null()
    held = array_kernel("is_in", named, value_set=pa.array(sorted(overlapping), type=pa.string()))
    return frozenset(cast("list[str]", named.filter(held).to_pylist()))


def cells_of(found: GroupCells | None) -> pa.Array | None:
    return None if found is None else found.cells


def reporters_of(*found: GroupCells | None) -> int:
    return max((reporters_summed(each.reporters) for each in found if each is not None), default=0)


def summed_sets_of(*found: GroupCells | None) -> pa.Array:
    """The distinct sets added by values adding two or more. A policy naming two members of a set
    still warns of that value, whichever others it drops.
    """
    parts = [
        each.sets.filter(array_kernel("greater_equal", each.reporters, pa.scalar(2, pa.int64())))
        for each in found
        if each is not None and each.sets is not None
    ]
    return distinct_sets(*parts)


def distinct_sets(*sets: pa.Array) -> pa.Array:
    present = [each for each in sets if len(each)]
    if not present:
        return no_sets()
    return array_kernel("unique", pa.concat_arrays(present))


def reporter_sets(sets: pa.Array) -> frozenset[frozenset[str]]:
    return frozenset(
        frozenset(each.split(REPORTER_SEPARATOR)) for each in cast("list[str]", sets.to_pylist())
    )


def _in_set(cells: pa.Array, members: frozenset[str]) -> pa.Array:
    return array_kernel(
        "fill_null",
        array_kernel("is_in", cells, value_set=pa.array(sorted(members), type=pa.string())),
        False,
    )


def row_cells(table: pa.Table, rows: pa.Array | None = None) -> pa.Array | None:
    if REPORTING_ORGANISATION_COLUMN not in table.column_names:
        return None
    cells = table.column(REPORTING_ORGANISATION_COLUMN)
    return (cells if rows is None else cells.take(rows)).combine_chunks()


def attribute_column(cells: pa.Array | None) -> dict[str, pa.Array]:
    return {} if cells is None else {REPORTING_ORGANISATION_COLUMN: cells}


def reported(frame: Frame) -> tuple[Frame, pa.Array | None]:
    """The frame as shown, each cell its shown member, with the reporter cells in row order. No
    cells when the column already is what it shows.
    """
    if REPORTING_ORGANISATION_COLUMN not in frame.columns:
        return frame, None
    cells = frame.table.column(REPORTING_ORGANISATION_COLUMN).combine_chunks()
    if not _carries_reads(cells):
        return frame, None
    return with_reporter_cells(frame, _shown(cells)), cells


def with_reporter_cells(frame: Frame, cells: pa.Array | None) -> Frame:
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
    return build_frame_from_arrow(pa.table(dict(columns)), role_keys=role_keys)
