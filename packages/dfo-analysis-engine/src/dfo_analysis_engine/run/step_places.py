"""The places a step takes together: those of its two sides, and those of one figure or ranking."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection, Mapping
from typing import NamedTuple, cast

import pyarrow as pa
from dfo_frame_grammar import Frame
from dfo_frame_grammar.grammar import TIME_PERIOD_COLUMN, parse_time_period

from dfo_analysis_engine.identity.identity import OpSpecVariant
from dfo_analysis_engine.kernel.compared_units import PlaceCurrency
from dfo_analysis_engine.run.calls import Input, binding
from dfo_analysis_engine.spec.op_spec import (
    AggregateOpSpec,
    CompareOpSpec,
    FilterOpSpec,
    GrowthOpSpec,
    JoinOpSpec,
    QuotientOfOpSpec,
    RankOpSpec,
    ShareOfOpSpec,
    SumOfOpSpec,
)
from dfo_analysis_engine.vocabulary.place_type import PLACE_ROLE


class PlaceYear(NamedTuple):
    """A place and the first and last year of a period of its amounts. `until` is the last year
    before its currency, where the period starts no later than that."""

    place: str
    start: int
    end: int
    until: int | None = None


def years_of(period: str) -> tuple[int, int]:
    """The first and last year of a `time_period` cell."""
    span = parse_time_period(period)
    return int(span.start[: len("YYYY")]), int(span.end[: len("YYYY")])


def place_rows(table: pa.Table, currencies: Mapping[str, PlaceCurrency]) -> tuple[PlaceYear, ...]:
    """The distinct places and periods of `table`, dated by the currency each place has."""
    columns = [PLACE_ROLE, TIME_PERIOD_COLUMN]
    pairs = table.select(columns).group_by(columns, use_threads=False).aggregate([])
    rows = []
    for each in cast("list[dict[str, str]]", pairs.to_pylist()):
        place = str(each[PLACE_ROLE]).removeprefix("dcid:")
        start, end = years_of(each[TIME_PERIOD_COLUMN])
        currency = currencies.get(place)
        early = currency is not None and start < currency.since
        rows.append(PlaceYear(place, start, end, currency.since - 1 if early else None))
    return tuple(rows)


def places_together(
    op_spec: OpSpecVariant, inputs: Mapping[str, Input], rows: Collection[PlaceYear]
) -> dict[int | None, set[PlaceYear]]:
    """The `rows` that `op_spec` puts into one figure, or ranks or sets against each other, by the
    year they start in where it keeps the years apart, else under `None`. `rows` are what its
    `inputs` are of. Empty for a step that keeps each place apart. A ranking reads the periods
    inside its window, and every one where none is inside."""
    match op_spec:
        case FilterOpSpec() | GrowthOpSpec():
            return {}
        case AggregateOpSpec():
            keys: Collection[str] = op_spec.group_by
        case RankOpSpec():
            keys = (*op_spec.partition_by, *([TIME_PERIOD_COLUMN] if op_spec.per_period else []))
            if op_spec.window_start is not None and op_spec.window_end is not None:
                first, last = int(op_spec.window_start), int(op_spec.window_end)
                rows = [row for row in rows if first <= row.start and row.end <= last] or rows
        case JoinOpSpec():
            # A join matches the places that both sides name.
            keys = set.intersection(*({*side.frame.columns} for side in inputs.values()))
        case _:
            keys = (PLACE_ROLE,) if _paired_by_place(op_spec) else ()
    if PLACE_ROLE in keys:
        return {}
    together = defaultdict[int | None, set[PlaceYear]](set)
    for row in rows:
        together[row.start if TIME_PERIOD_COLUMN in keys else None].add(row)
    return together


type _TwoSided = CompareOpSpec | SumOfOpSpec | ShareOfOpSpec | QuotientOfOpSpec


def _paired_by_place(op_spec: _TwoSided) -> bool:
    pairs = (
        op_spec.on if isinstance(op_spec, CompareOpSpec | SumOfOpSpec) else op_spec.denominator_by
    )
    return binding(pairs).get(PLACE_ROLE) == PLACE_ROLE


def at_one_place(
    op_spec: OpSpecVariant,
    first: Input,
    second: Input,
    first_place: str | None,
    second_place: str | None,
) -> bool:
    """Whether `op_spec` takes its two sides together at one place: it pairs them by place, or the
    rows of both are of one and the same. `first_place` and `second_place` are the place of a side
    whose rows no longer name it."""
    sides = _places_of_sides(op_spec, first, second, first_place, second_place)
    if sides is None:
        return False
    paired, one, other = sides
    return paired or (len(one) == 1 and None not in one and one == other)


def shared_places(
    op_spec: OpSpecVariant,
    first: Input,
    second: Input,
    first_place: str | None,
    second_place: str | None,
) -> frozenset[str]:
    """The places at which `op_spec` takes its two sides together (`at_one_place`): those that the
    rows of both have where it pairs them by place, else the one place of both."""
    sides = _places_of_sides(op_spec, first, second, first_place, second_place)
    if sides is None:
        return frozenset()
    paired, one, other = sides
    if not paired and (len(one) != 1 or one != other):
        return frozenset()
    return frozenset(place for place in one & other if place is not None)


def _places_of_sides(
    op_spec: OpSpecVariant,
    first: Input,
    second: Input,
    first_place: str | None,
    second_place: str | None,
) -> tuple[bool, frozenset[str | None], frozenset[str | None]] | None:
    """Whether `op_spec` pairs its two sides by place, and the places of each. `None` for a call that
    compares no two sides."""
    match op_spec:
        case CompareOpSpec() | SumOfOpSpec():
            entities = (op_spec.left_entity, op_spec.right_entity)
        case ShareOfOpSpec() | QuotientOfOpSpec():
            entities = (op_spec.numerator_entity, op_spec.denominator_entity)
        case _:
            return None
    one, other = (
        _places(side.frame, binding(entity), stated=stated)
        for side, entity, stated in zip(
            (first, second), entities, (first_place, second_place), strict=True
        )
    )
    return _paired_by_place(op_spec), one, other


def _places(
    frame: Frame, entity: Mapping[str, str], *, stated: str | None
) -> frozenset[str | None]:
    """The places of the rows of `frame` that `entity` names, and `stated` where they name none."""
    if PLACE_ROLE in entity:
        found = {entity[PLACE_ROLE]}
    elif PLACE_ROLE in frame.columns:
        found = set(frame.table.column(PLACE_ROLE).unique().to_pylist())
    else:
        found = {stated}
    return frozenset(None if place is None else place.removeprefix("dcid:") for place in found)


__all__ = [
    "PlaceYear",
    "at_one_place",
    "place_rows",
    "places_together",
    "shared_places",
    "years_of",
]
