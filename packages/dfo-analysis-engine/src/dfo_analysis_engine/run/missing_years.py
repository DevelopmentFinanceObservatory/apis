"""How a step reads the years that have no row.

A caller may know that a year without a row is a year in which nothing was given (`ZeroYears`,
`policy.Rules.zero_years`). `reading` says what a step then does with the years its rows lack: a
change reads a row of zero at either end of its window, a mean or a lowest value counts the year,
and a sum covers it. A year whose row a check leaves out for its unit has an amount that nobody can
read, so it is no zero. `at_period` adds rows of zero for a step that reads the latest period alone,
before the step checks its input. The latest period itself is found by the same years
(`ZeroYears.among`, `anchor`). `lacking_years` has the years one side of a ratio lacks.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

import pyarrow as pa
from dfo_frame_grammar import Frame
from dfo_frame_grammar.grammar import STAT_VAR_COLUMN, TIME_PERIOD_COLUMN, VALUE_COLUMN

from dfo_analysis_engine.identity.identity import OpSpecVariant
from dfo_analysis_engine.kernel.columnar import array_kernel, distinct, group_rows
from dfo_analysis_engine.kernel.common import KeyPairs, Units, entity_roles
from dfo_analysis_engine.kernel.keys import MissingYears, YearsOfLines, keys_of, on_columns
from dfo_analysis_engine.run.calls import Input
from dfo_analysis_engine.spec.op_spec import AggregateOpSpec, GrowthOpSpec, RankOpSpec, Verb


@dataclass(frozen=True, kw_only=True)
class ZeroYears:
    """The years in which a line with no row counts as zero. `of_line` gives them for the cells of
    a line by column. `first` and `last` bound the years that were read. Either is `None` where the
    first or last year with a row bounds them."""

    of_line: Callable[[Mapping[str, str]], Collection[int]]
    first: int | None = None
    last: int | None = None

    def among(self, line: Mapping[str, str], years: Collection[int]) -> frozenset[int]:
        """Those of `years` that count as zero for `line`. One outside those that were read counts
        for no line, since nobody knows what it holds."""
        return self.read(years).intersection(self.of_line(line))

    def read(self, years: Iterable[int]) -> frozenset[int]:
        """Those of `years` that were read."""
        return frozenset(
            year
            for year in years
            if (self.first is None or year >= self.first)
            and (self.last is None or year <= self.last)
        )


def counts_zero_years(op_spec: OpSpecVariant) -> bool:
    """Whether a year without a row that counts as zero changes the result of `op_spec`. The highest
    of several amounts given is the same with or without it."""
    match op_spec:
        case GrowthOpSpec():
            return True
        case AggregateOpSpec():
            over_years = TIME_PERIOD_COLUMN not in op_spec.group_by
        case RankOpSpec():
            over_years = not op_spec.per_period
        case _:
            return False
    return over_years and op_spec.aggregation in ("sum", "mean", "min")


def reading(
    op_spec: OpSpecVariant,
    rows: pa.Table,
    zeros: ZeroYears | None,
    *,
    frame: Frame,
    by: Sequence[str],
) -> MissingYears | None:
    """How `op_spec` reads the years without a row in `rows`. `rows` are the rows of its input
    `frame` that its checks keep, and `by` are the key columns of its result. `None` where `zeros`,
    the years of the input that count as zero, is `None`, or the step counts none. A row in a unit
    the step does not read keeps its year from counting. A total left out beside its members does
    not, since the members have its amount."""
    if zeros is None or not counts_zero_years(op_spec):
        return None
    lines_by = _lines_by(frame, by)
    unread = _unread(frame.table, rows)
    if isinstance(op_spec, GrowthOpSpec):
        ends = op_spec.window_start, op_spec.window_end
        return _at_ends(rows, zeros, unread, lines_by=lines_by, by=by, ends=ends)
    assert isinstance(op_spec, AggregateOpSpec | RankOpSpec)
    window = None
    if isinstance(op_spec, RankOpSpec) and op_spec.window_start and op_spec.window_end:
        window = int(op_spec.window_start), int(op_spec.window_end)
    lines, asked = _lines_at_zero(rows, lines_by, zeros, unread, window=window)
    if op_spec.aggregation == "sum":
        return _summed(rows, lines_by, lines, unread, window=window)
    # The period of a mean is one for all its rows, so it has the years that each of them counts.
    every = _for_every_line(rows, lines_by, lines, unread) if op_spec.aggregation == "mean" else ()
    return MissingYears(lines=lines, window=asked, added=tuple(map(str, sorted(every))))


def at_period(frame: Frame, zeros: ZeroYears, *, by: Sequence[str], period: str) -> MissingYears:
    """A row of zero in `period` for each line of `frame` where `zeros` counts that year for the
    line, and whose key of the columns `by` has no row in `period` while another key has one. Each
    row is the line's newest with the year and the value changed."""
    table = frame.table
    if not table.num_rows or not period.isdigit():
        return MissingYears()
    there = frozenset(keys_of(_in_period(table, period), by))
    lines_by = _lines_by(frame, by)
    lines, _ = _lines_at_zero(table, lines_by, zeros, None, window=(int(period), int(period)))
    if not lines or not there:
        return MissingYears()
    newest = table.sort_by([(TIME_PERIOD_COLUMN, "descending")])
    first = {
        line: row
        for line, row in _first_rows(newest, lines_by).items()
        if line in lines and on_columns(line, by) not in there
    }
    if not first:
        return MissingYears()
    keys = tuple(sorted({on_columns(line, by) for line in first}))
    return MissingYears(rows=_zero_rows(newest, first.values(), period), at_zero={period: keys})


def keys_without_row(table: pa.Table, columns: Sequence[str], *, period: str) -> list[KeyPairs]:
    """The keys of `columns` in `table` with no row in `period`, sorted."""
    there = frozenset(keys_of(_in_period(table, period), columns))
    return [key for key in keys_of(table, columns) if key not in there]


def _lines_by(frame: Frame, by: Sequence[str]) -> tuple[str, ...]:
    """The columns that tell the lines of `frame` apart, those of `by` among them."""
    return tuple(dict.fromkeys((STAT_VAR_COLUMN, *entity_roles(frame), *by)))


def _unread(table: pa.Table, rows: pa.Table) -> pa.Table | None:
    """The rows of `table` in none of the units of `rows`, the rows of `table` that a step reads.
    `None` where there are none. The step cannot read the amounts of these rows."""
    if rows.num_rows == table.num_rows or not (units := Units.of(rows).declared()):
        return None
    unread = table.filter(array_kernel("invert", Units.of(table).mask(*units)))
    return unread if unread.num_rows else None


def _years_of(table: pa.Table, columns: Sequence[str]) -> dict[KeyPairs, set[int]]:
    """The years in which each key of `columns` has a row of `table`. Every period of `table` is a
    year."""
    held: dict[KeyPairs, set[int]] = {}
    for key in keys_of(table, (*columns, TIME_PERIOD_COLUMN)):
        held.setdefault(key[:-1], set()).add(int(key[-1][1]))
    return held


def _lines_at_zero(
    table: pa.Table,
    lines_by: Sequence[str],
    zeros: ZeroYears,
    unread: pa.Table | None,
    *,
    window: tuple[int, int] | None,
) -> tuple[YearsOfLines, tuple[int, int] | None]:
    """The years that count as zero for each line of `table` that has any, and the years asked for:
    those of `window`, or without one those `zeros` were read in. A line is its cells of `lines_by`.
    A year in which the line has a row of `unread` does not count. A line with no row at all is no
    line."""
    periods = distinct(table, TIME_PERIOD_COLUMN)
    if not periods or any(len(period) != 4 for period in periods):
        return {}, window
    years = list(map(int, periods))
    held = _years_of(table, lines_by)
    known = {} if unread is None else _years_of(unread, lines_by)
    first, last = window or (
        min(years) if zeros.first is None else zeros.first,
        max(years) if zeros.last is None else zeros.last,
    )
    asked = zeros.read(range(first, last + 1))
    found: dict[KeyPairs, frozenset[int]] = {}
    for line, of_line in held.items():
        lacking = asked - of_line - known.get(line, set())
        if lacking and (counted := zeros.among(dict(line), lacking)):
            found[line] = counted
    return found, (first, last)


def _for_every_line(
    table: pa.Table, lines_by: Sequence[str], lines: YearsOfLines, unread: pa.Table | None
) -> frozenset[int]:
    """The years of `lines` that count as zero for every line of `table` and have no row of
    `unread`."""
    if not lines:
        return frozenset()
    every = frozenset.intersection(
        *(lines.get(line, frozenset()) for line in keys_of(table, lines_by))
    )
    return every if unread is None else every - _years_of(unread, ())[()]


def _summed(
    table: pa.Table,
    lines_by: Sequence[str],
    lines: YearsOfLines,
    unread: pa.Table | None,
    *,
    window: tuple[int, int] | None,
) -> MissingYears:
    """The years a sum over the years of `table` covers in addition to those with a row. They are
    the years that count as zero for every line, both between those with a row and next to them
    outwards. `lines` has the years that count as zero for each line. A sum covers no year in which
    some line may have an unknown figure, or in which a row is `unread`."""
    if not lines:
        return MissingYears(window=window)
    every = _for_every_line(table, lines_by, lines, unread)
    years = [int(period) for period in distinct(table, TIME_PERIOD_COLUMN)]
    first, last = min(years), max(years)
    while first - 1 in every:
        first -= 1
    while last + 1 in every:
        last += 1
    covered = frozenset(range(first, last + 1))
    added = tuple(str(year) for year in sorted(every & covered))
    return MissingYears(
        lines={line: held for line, of_line in lines.items() if (held := of_line & covered)},
        window=window or ((first, last) if added else None),
        added=added,
    )


def _at_ends(
    rows: pa.Table,
    zeros: ZeroYears,
    unread: pa.Table | None,
    *,
    lines_by: Sequence[str],
    by: Sequence[str],
    ends: tuple[str, str],
) -> MissingYears:
    """Rows of zero, one for each key of `by` in `rows` and each year of `ends` that counts as zero
    for every line of the key and in which none of them has a row of `unread`. Each is the key's
    first row with the year and the value changed."""
    lines, _ = _lines_at_zero(rows, lines_by, zeros, unread, window=(int(ends[0]), int(ends[1])))
    counted: dict[KeyPairs, frozenset[int]] = {}
    for line in keys_of(rows, lines_by) if lines else ():
        key, years = on_columns(line, by), lines.get(line, frozenset())
        counted[key] = counted.get(key, years) & years
    for key, years in ({} if unread is None else _years_of(unread, by)).items():
        counted[key] = counted.get(key, frozenset()) - years
    first = _first_rows(rows, by) if lines else {}
    at_zero = {
        end: keys
        for end in dict.fromkeys(ends)
        if (keys := tuple(sorted(key for key in first if int(end) in counted[key])))
    }
    added = [_zero_rows(rows, map(first.__getitem__, keys), end) for end, keys in at_zero.items()]
    return MissingYears(rows=pa.concat_tables(added) if added else None, at_zero=at_zero)


def _in_period(table: pa.Table, period: str) -> pa.Table:
    periods = table.column(TIME_PERIOD_COLUMN).cast(pa.string()).combine_chunks()
    return table.filter(array_kernel("equal", periods, pa.scalar(period)))


def _first_rows(table: pa.Table, columns: Sequence[str]) -> dict[KeyPairs, int]:
    """The number of the first row of each key of `columns` in `table`."""
    if not columns:
        return {(): 0} if table.num_rows else {}
    groups = group_rows(table, columns)
    cells = (cast("list[str]", groups.keys.column(column).to_pylist()) for column in columns)
    rows = cast("list[int]", groups.indices.take(pa.array(groups.offsets[:-1])).to_pylist())
    return {
        tuple(zip(columns, key, strict=True)): row
        for key, row in zip(zip(*cells, strict=True), rows, strict=True)
    }


def _zero_rows(table: pa.Table, rows: Iterable[int], period: str) -> pa.Table:
    """The `rows` of `table` by number, each with `period` for its period and zero for its value."""
    added = table.take(pa.array(rows, pa.int64()))
    for column, value in ((TIME_PERIOD_COLUMN, period), (VALUE_COLUMN, 0.0)):
        cells = pa.array([value] * added.num_rows, added.schema.field(column).type)
        added = added.set_column(added.schema.get_field_index(column), column, cells)
    return added


def _span_of(frame: Frame) -> tuple[int, int] | None:
    """The first and last year of the one period of `frame`, `None` for any other frame."""
    periods = distinct(frame.table, TIME_PERIOD_COLUMN)
    years = periods[0].split("/") if len(periods) == 1 else []
    if not years or any(len(year) != 4 for year in years):
        return None
    return int(years[0]), int(years[-1])


def lacking_years(
    inputs: Mapping[str, Input], trees: Mapping[str, Mapping[str, Any]]
) -> dict[str, list[int]]:
    """The years each of the two sides `inputs` of a share or quotient lacks of those they cover
    together, by side. Empty unless each side is an input, a sum or a mean of one period."""
    spans = {
        slot: span
        for slot, each in inputs.items()
        if ("root" in trees[slot] or _reduces_years(trees[slot]["op_spec"]))
        and (span := _span_of(each.frame))
    }
    if len({*spans.values()}) != 2:
        return {}
    first, last = min(span[0] for span in spans.values()), max(span[1] for span in spans.values())
    return {
        "numerator" if slot == "frame_ref" else "denominator": years
        for slot, (start, end) in spans.items()
        if (years := [*range(first, start), *range(end + 1, last + 1)])
    }


def _reduces_years(op_spec: Mapping[str, Any]) -> bool:
    parameters = op_spec["parameters"]
    return (
        op_spec["verb"] == Verb.AGGREGATE
        and parameters["aggregation"] in ("sum", "mean")
        and TIME_PERIOD_COLUMN not in parameters["group_by"]
    )


__all__ = [
    "ZeroYears",
    "at_period",
    "counts_zero_years",
    "keys_without_row",
    "lacking_years",
    "reading",
]
