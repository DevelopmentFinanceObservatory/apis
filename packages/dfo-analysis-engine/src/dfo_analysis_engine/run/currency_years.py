"""The years in which a step takes together amounts of places in a currency they did not all use yet.

A publisher can serve a place's amounts of every year in the currency it took later, those of the
years before at one fixed rate. They are then in one unit with another place's, but do not compare
with them.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Collection, Mapping
from typing import NamedTuple

from dfo_frame_grammar import Frame, unit_cells, unit_codes
from dfo_frame_grammar.grammar import (
    TIME_PERIOD_COLUMN,
    UNIT_COLUMN,
    UnitCell,
    parse_time_period,
)

from dfo_analysis_engine.identity.identity import OpSpecVariant
from dfo_analysis_engine.kernel.compared_units import ComparedUnit
from dfo_analysis_engine.run.calls import Input
from dfo_analysis_engine.run.checked_calls import places_of_sides
from dfo_analysis_engine.spec.op_spec import AggregateOpSpec, FilterOpSpec, GrowthOpSpec, RankOpSpec
from dfo_analysis_engine.vocabulary.place_type import PLACE_ROLE

type PlaceYear = tuple[str, int, int | None]
"""A place and a year of its amounts, with the last year before its currency where that is no
earlier."""


class EarlyYears(NamedTuple):
    """The `years` before a place's currency whose amounts a step takes together with another place's,
    and the last year before that currency, `until`."""

    until: int
    years: frozenset[int]


def place_years(
    frame: Frame, under: Collection[PlaceYear], *, read: Callable[[UnitCell | None], ComparedUnit]
) -> frozenset[PlaceYear]:
    """What the rows of `frame` are of: its own places, or those of `under` in its years where it no
    longer has a column of them. Empty where `read` gives none of its units a currency by place."""
    table = frame.table
    column = table.column(UNIT_COLUMN)
    units = map(read, set(unit_cells(column, unit_codes(column))))
    since = next((unit.currencies for unit in units if not unit.by_place and unit.currencies), None)
    if since is None or not table.num_rows:
        return frozenset()
    spans = [parse_time_period(str(each)) for each in table.column(TIME_PERIOD_COLUMN).to_pylist()]
    years = [int(span.start[:4]) for span in spans]
    if PLACE_ROLE not in table.column_names:
        last = max(int(span.end[:4]) for span in spans)
        return frozenset(row for row in under if min(years) <= row[1] <= last)
    places = [str(each).removeprefix("dcid:") for each in table.column(PLACE_ROLE).to_pylist()]
    return frozenset(
        (place, year, since[place].since - 1)
        if place in since and year < since[place].since
        else (place, year, None)
        for place, year in zip(places, years, strict=True)
    )


def years_before(
    op_spec: OpSpecVariant, inputs: Mapping[str, Input], rows: Collection[PlaceYear]
) -> dict[str, EarlyYears]:
    """The years before its currency of each place whose amounts of such a year `op_spec` takes together
    with another place's. `rows` are those its `inputs` are of."""
    keys: Collection[str] = ()
    if isinstance(op_spec, AggregateOpSpec):
        keys = op_spec.group_by
    elif isinstance(op_spec, RankOpSpec):
        keys = (*op_spec.partition_by, *([TIME_PERIOD_COLUMN] if op_spec.per_period else []))
        if op_spec.window_start is not None and op_spec.window_end is not None:
            start, end = int(op_spec.window_start), int(op_spec.window_end)
            rows = [row for row in rows if start <= row[1] <= end]
    elif isinstance(op_spec, FilterOpSpec | GrowthOpSpec):
        return {}
    elif (sides := places_of_sides(op_spec, *inputs.values(), None, None)) is None:
        # A join matches the places that both sides name.
        keys = set.intersection(*({*side.frame.columns} for side in inputs.values()))
    elif sides[0]:
        return {}
    if PLACE_ROLE in keys:
        return {}
    together = defaultdict[int | None, set[str]](set)
    for place, year, _ in rows:
        together[year if TIME_PERIOD_COLUMN in keys else None].add(place)
    early: dict[str, EarlyYears] = {}
    for place, year, until in rows:
        if until is not None and len(together[year if TIME_PERIOD_COLUMN in keys else None]) > 1:
            years = early[place].years if place in early else frozenset[int]()
            early[place] = EarlyYears(until, years | {year})
    return early


__all__ = ["EarlyYears", "PlaceYear", "place_years", "years_before"]
