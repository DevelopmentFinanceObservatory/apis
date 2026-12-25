"""The keys a verb leaves out of its result, and the years each key it keeps has.

A key is the members one line of a frame names, a `(column, member)` pair for each column
(`common.KeyPairs`)."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import cast

import pyarrow as pa
from dfo_frame_grammar import Frame
from dfo_frame_grammar.grammar import STAT_VAR_COLUMN, TIME_PERIOD_COLUMN, VALUE_COLUMN

from dfo_analysis_engine.kernel.columnar import array_kernel, distinct, group_rows
from dfo_analysis_engine.kernel.common import KeyPairs, available_entity_columns
from dfo_analysis_engine.vocabulary.place_type import TYPED_ROLES, enrichment_role

__all__ = [
    "YearsHeld",
    "YearsOfLines",
    "ZeroYears",
    "keys_of",
    "with_members_at_zero",
    "years_held",
    "years_summed",
    "zero_years",
]


def keys_of(table: pa.Table, columns: Sequence[str]) -> tuple[KeyPairs, ...]:
    """The distinct keys of `columns` in `table`, sorted. None without columns."""
    if not columns:
        return ()
    groups = group_rows(table, columns)
    cells = (cast("list[str]", groups.keys.column(column).to_pylist()) for column in columns)
    return tuple(tuple(zip(columns, key, strict=True)) for key in sorted(zip(*cells, strict=True)))


@dataclass(frozen=True, slots=True)
class YearsHeld:
    """How much of the years behind a step's values its rows have: the years `asked`, how many of
    them any row is in (`present`), and the sorted keys with a row in only some of those
    (`short`). A year no row is in counts against no key. Where a year without a row counts as zero
    (`ZeroYears`), `zeros` are the sorted keys that have such a year, and it is one of the years
    they have."""

    asked: int
    present: int
    short: tuple[KeyPairs, ...]
    zeros: tuple[KeyPairs, ...] = ()


@dataclass(frozen=True, kw_only=True)
class ZeroYears:
    """The years in which a line with no row counts as zero in a mean or a lowest value over years,
    or in the change from one year to another.
    `of_line` gives them for the cells of a line by column, and `first` and `last` bound the years
    that were read, `None` where the year a row is first or last in does. With `in_sums`, a sum over
    years covers them too (`years_summed`)."""

    of_line: Callable[[Mapping[str, str]], Collection[int]]
    first: int | None = None
    last: int | None = None
    in_sums: bool = True


type YearsOfLines = Mapping[KeyPairs, frozenset[int]]
"""The years without a row that count as zero for each line that has any."""


def zero_years(
    table: pa.Table,
    columns: Collection[str],
    zeros: ZeroYears | None,
    *,
    window: tuple[int, int] | None,
) -> tuple[YearsOfLines, tuple[int, int] | None]:
    """The years that count as zero for each line of `table`, its cells of `columns`, and the years
    asked for, which are those of `window` where a step states one. A year of `window` outside those
    that were read counts for no line, since nobody knows what it holds. A line with no row at all
    is no line. Without `zeros`, no year counts and the window is the one given."""
    if zeros is None or not table.num_rows:
        return {}, window
    names = tuple(columns)
    cells = group_rows(table, (*names, TIME_PERIOD_COLUMN)).keys
    periods = cast("list[str]", cells[TIME_PERIOD_COLUMN].to_pylist())
    if any(len(period) != 4 for period in periods):
        return {}, window
    years = list(map(int, periods))
    keys = zip(*(cast("list[str]", cells.column(name).to_pylist()) for name in names), strict=True)
    held: dict[tuple[str, ...], set[int]] = {}
    for key, year in zip(keys if names else (() for _ in years), years, strict=True):
        held.setdefault(key, set()).add(year)
    first, last = window or (
        min(years) if zeros.first is None else zeros.first,
        max(years) if zeros.last is None else zeros.last,
    )
    asked = frozenset(
        year
        for year in range(first, last + 1)
        if (zeros.first is None or year >= zeros.first)
        and (zeros.last is None or year <= zeros.last)
    )
    found: dict[KeyPairs, frozenset[int]] = {}
    for key, of_key in held.items():
        line = tuple(zip(names, key, strict=True))
        if lacking := (asked - of_key) and (asked - of_key).intersection(zeros.of_line(dict(line))):
            found[line] = lacking
    return found, (first, last)


def years_summed(
    table: pa.Table,
    columns: Collection[str],
    zeros: ZeroYears | None,
    *,
    window: tuple[int, int] | None,
) -> tuple[YearsOfLines, list[str]]:
    """The years a sum over the years of `table` covers beside those with a row: outwards from
    these, each year next to them that counts as zero for every line, its cells of `columns`, of
    those `window` asks for or without one `zeros`, and such years between them. Before them are the
    years that count as zero for each line, of all the sum covers. A sum is over no year that some
    line may have an unknown figure in."""
    if zeros is None or not zeros.in_sums:
        return {}, []
    of_lines, _ = zero_years(table, columns, zeros, window=window)
    if not of_lines:
        return {}, []
    every = frozenset.intersection(
        *(of_lines.get(line, frozenset()) for line in keys_of(table, tuple(columns)))
    )
    years = [int(period) for period in distinct(table, TIME_PERIOD_COLUMN)]
    first, last = min(years), max(years)
    while first - 1 in every:
        first -= 1
    while last + 1 in every:
        last += 1
    covered = frozenset(range(first, last + 1))
    kept = {line: lacking & covered for line, lacking in of_lines.items() if lacking & covered}
    return kept, [str(year) for year in sorted(every & covered)]


def with_members_at_zero(
    frame: Frame, zeros: ZeroYears, *, members_by: Sequence[str], year: str
) -> tuple[Frame, tuple[KeyPairs, ...]]:
    """`frame` with a row of zero in `year` for each line of a member, its cells of `members_by`,
    that has no row there though another has, where `zeros` counts the year for the line, and those
    members, sorted. Each row is the line's newest with the year and the value changed, and follows
    the rows of `frame`, which keep their numbers."""
    table = frame.table
    if not table.num_rows or not year.isdigit():
        return frame, ()
    periods = table.column(TIME_PERIOD_COLUMN).cast(pa.string()).combine_chunks()
    held = table.filter(array_kernel("equal", periods, pa.scalar(year)))
    lines_by = (
        STAT_VAR_COLUMN,
        *(
            column
            for column in available_entity_columns(frame)
            if enrichment_role(column, roles=TYPED_ROLES) is None
        ),
    )
    there = set(keys_of(held, members_by))
    of_lines, _ = zero_years(table, lines_by, zeros, window=(int(year), int(year)))
    newest = table.sort_by([(TIME_PERIOD_COLUMN, "descending")])
    groups = group_rows(newest, lines_by)
    keys = groups.keys.select(list(lines_by)).to_pylist()
    rows: list[int] = []
    members: set[KeyPairs] = set()
    for index, cells in enumerate(keys):
        member = tuple((column, cells[column]) for column in members_by)
        if member not in there and tuple(cells.items()) in of_lines:
            rows.append(groups.indices[groups.offsets[index]].as_py())
            members.add(member)
    if not held.num_rows or not rows:
        return frame, ()
    added = newest.take(pa.array(rows, pa.int64()))
    for column, value in ((TIME_PERIOD_COLUMN, year), (VALUE_COLUMN, 0.0)):
        cells = pa.array([value] * len(rows), added.schema.field(column).type)
        added = added.set_column(added.schema.get_field_index(column), column, cells)
    joined = pa.concat_tables([table, added])
    return Frame.from_table(columns=frame.columns, table=joined), tuple(sorted(members))


def keys_without_row(table: pa.Table, columns: Sequence[str], *, year: str) -> list[KeyPairs]:
    """The keys of `columns` in `table` with no row in `year`, sorted."""
    periods = table.column(TIME_PERIOD_COLUMN).cast(pa.string()).combine_chunks()
    held = table.filter(array_kernel("equal", periods, pa.scalar(year)))
    there = set(keys_of(held, columns))
    return [key for key in keys_of(table, columns) if key not in there]


def years_held(
    table: pa.Table,
    columns: Collection[str],
    *,
    window: tuple[int, int] | None,
    zeros: YearsOfLines | None = None,
) -> YearsHeld:
    """The years the rows of `table` have, for each key of `columns`. The years asked for are those
    of `window`, both ends included, or without one every year from the first a row is in to the
    last. `zeros` are the years without a row that count as zero, by line."""
    names = tuple(columns)
    cells = group_rows(table, (*names, TIME_PERIOD_COLUMN)).keys
    years = [period[:4] for period in cast("list[str]", cells[TIME_PERIOD_COLUMN].to_pylist())]
    keys = (
        zip(*(cast("list[str]", cells.column(name).to_pylist()) for name in names), strict=True)
        if names
        else (() for _ in years)
    )
    held: dict[tuple[str, ...], set[str]] = {}
    for key, year in zip(keys, years, strict=True):
        held.setdefault(key, set()).add(year)
    zeroed: set[tuple[str, ...]] = set()
    for line, of_line in (zeros or {}).items():
        cells_of = dict(line)
        key = tuple(cells_of[name] for name in names)
        if added := set(map(str, of_line)) - held[key]:
            held[key] |= added
            zeroed.add(key)
    present = len(set(years).union(*held.values()))
    first, last = window or (int(min(years, default="0")), int(max(years, default="0")))
    asked = last - first + 1
    short = sorted(key for key, found in held.items() if key and len(found) < present)
    return YearsHeld(
        asked=asked,
        present=present,
        short=tuple(tuple(zip(names, key, strict=True)) for key in short),
        zeros=tuple(tuple(zip(names, key, strict=True)) for key in sorted(zeroed)),
    )
