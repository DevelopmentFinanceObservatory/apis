"""The keys a verb leaves out of its result, and the years each key it keeps has.

A key is the members one line of a frame names, a `(column, member)` pair for each column
(`common.KeyPairs`)."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import cast

import pyarrow as pa
from dfo_frame_grammar.grammar import TIME_PERIOD_COLUMN

from dfo_analysis_engine.kernel.columnar import group_rows
from dfo_analysis_engine.kernel.common import KeyPairs

__all__ = [
    "MissingYears",
    "YearsHeld",
    "YearsOfLines",
    "keys_of",
    "on_columns",
    "years_held",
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
    (`MissingYears.lines`), `zeros` are the sorted keys that have such a year, and it is one of the years
    they have."""

    asked: int
    present: int
    short: tuple[KeyPairs, ...]
    zeros: tuple[KeyPairs, ...] = ()


type YearsOfLines = Mapping[KeyPairs, frozenset[int]]
"""The years without a row that count as zero for each line that has any, by the line's cells."""


@dataclass(frozen=True, kw_only=True)
class MissingYears:
    """How a step reads the years that have no row (`run.missing_years.reading`).

    `rows` are the rows of zero to read beside those of its input, `None` for none, and `at_zero`
    the sorted keys they are for by year. `lines` has the years to count beside those with a row,
    and `window` the first and last year asked for, `None` where the rows say them. `added` are the
    years, sorted, that a sum covers, or a mean counts for every line, though no row is in them."""

    rows: pa.Table | None = None
    at_zero: Mapping[str, tuple[KeyPairs, ...]] = field(default_factory=dict)
    lines: YearsOfLines = field(default_factory=dict)
    window: tuple[int, int] | None = None
    added: tuple[str, ...] = ()

    def by_key(self, columns: Sequence[str]) -> dict[KeyPairs, list[str]]:
        """The years of `lines` by their key of `columns`, a year once for each line."""
        found: dict[KeyPairs, list[str]] = {}
        for line, years in self.lines.items():
            found.setdefault(on_columns(line, columns), []).extend(map(str, sorted(years)))
        return found


def on_columns(line: KeyPairs, columns: Sequence[str]) -> KeyPairs:
    """The key of `columns` that `line` is under."""
    cells = dict(line)
    return tuple((column, cells[column]) for column in columns)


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
