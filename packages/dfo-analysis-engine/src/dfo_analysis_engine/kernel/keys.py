"""The keys a verb leaves out of its result, and the years each key it keeps has.

A key is the members one line of a frame names, a `(column, member)` pair for each column
(`common.KeyPairs`)."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import cast

import pyarrow as pa
from dfo_frame_grammar.grammar import TIME_PERIOD_COLUMN

from dfo_analysis_engine.kernel.columnar import group_rows
from dfo_analysis_engine.kernel.common import KeyPairs

__all__ = ["YearsHeld", "keys_of", "years_held"]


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
    (`short`). A year no row is in counts against no key."""

    asked: int
    present: int
    short: tuple[KeyPairs, ...]


def years_held(
    table: pa.Table, columns: Collection[str], *, window: tuple[int, int] | None
) -> YearsHeld:
    """The years the rows of `table` have, for each key of `columns`. The years asked for are those
    of `window`, both ends included, or without one every year from the first a row is in to the
    last."""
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
    present = len(set(years))
    first, last = window or (int(min(years, default="0")), int(max(years, default="0")))
    asked = last - first + 1
    short = sorted(key for key, found in held.items() if key and len(found) < present)
    return YearsHeld(
        asked=asked,
        present=present,
        short=tuple(tuple(zip(names, key, strict=True)) for key in short),
    )
