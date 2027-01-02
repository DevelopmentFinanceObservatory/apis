"""Years in which a step combines amounts of places in a currency they did not all use yet.

A publisher can serve earlier years in the later currency at one fixed rate: one unit, but not
comparable.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from typing import NamedTuple

from dfo_frame_grammar import Frame, unit_cells, unit_codes
from dfo_frame_grammar.grammar import TIME_PERIOD_COLUMN, UNIT_COLUMN, UnitCell

from dfo_analysis_engine.identity.identity import OpSpecVariant
from dfo_analysis_engine.kernel.columnar import distinct
from dfo_analysis_engine.kernel.compared_units import ComparedUnit
from dfo_analysis_engine.run.calls import Input
from dfo_analysis_engine.run.step_places import PlaceYear, place_rows, places_together, years_of
from dfo_analysis_engine.vocabulary.place_type import PLACE_ROLE


class EarlyYears(NamedTuple):
    """`until` is the last year before that currency."""

    until: int
    years: frozenset[int]


def place_years(
    frame: Frame, under: Collection[PlaceYear], *, read: Callable[[UnitCell | None], ComparedUnit]
) -> tuple[PlaceYear, ...]:
    """Takes the places of `under` where `frame` no longer has a column of them."""
    table = frame.table
    column = table.column(UNIT_COLUMN)
    units = map(read, dict.fromkeys(unit_cells(column, unit_codes(column))))
    dated = (unit.currencies for unit in units if not unit.by_place and unit.currencies)
    if (currencies := next(dated, None)) is None or not table.num_rows:
        return ()
    if PLACE_ROLE in table.column_names:
        return place_rows(table, currencies)
    spans = [years_of(period) for period in distinct(table, TIME_PERIOD_COLUMN)]
    first, last = min(start for start, _ in spans), max(end for _, end in spans)
    return tuple(row for row in under if first <= row.start <= last)


def years_before(
    op_spec: OpSpecVariant, inputs: Mapping[str, Input], rows: Collection[PlaceYear]
) -> dict[str, EarlyYears]:
    early: dict[str, EarlyYears] = {}
    for group in places_together(op_spec, inputs, rows).values():
        if len({row.place for row in group}) < 2:
            continue
        for row in group:
            if row.until is not None:
                years = early[row.place].years if row.place in early else frozenset[int]()
                early[row.place] = EarlyYears(row.until, years | {row.start})
    return dict(sorted(early.items()))


__all__ = ["EarlyYears", "place_years", "years_before"]
