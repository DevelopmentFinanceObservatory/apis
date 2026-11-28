"""The lead sentence of a card's description, and a value in words.

`lead_sentence` states the drawn frame's latest reported figure in one sentence, by the
rules the kit's descriptions README states for `lead`:

- P is the latest period at which a drawn series holds a reported value (`ReportedValue`,
  which is never a projection). A partial P reads "(partial year)" at year grain and
  "(partial)" at any other.
- The series reporting P hold one unit, so their values compare; otherwise there is no lead.
- One drawn series reads "<Measure> for <series> was <value> in <P>." Several read "In <P>,
  <measure> was highest for <A> at <value> and lowest for <Z> at <value>; <k> of <n> series
  report <P>.", the count clause dropped when every drawn series reports P. When only one of
  several reports P, the sentence states that one: "<Measure> for <A> was <value> in <P>; 1
  of <n> series reports <P>."
- A series is named by the labels of its entity-role coordinates in frame order, joined by
  " / " as the card's legend joins them. Among several series, only the coordinates whose
  values differ between them name each, with the variable first when it differs; a series
  with no entity coordinate to name it is named by its variable. A coordinate no label
  names reads as its dcid, with a gap at `lead`.

`value_words` writes a value with its unit. From a million it is scaled to million, billion
or trillion by its size, to three significant digits ("US$127 million (constant 2023
prices)", "€2.35 billion"); below, it is written in full with thousands separators, and
rounded to three significant digits only when it has decimals ("1,523 Kenyan shillings",
"4.2%", "32.1 per 1,000 people", "US$2,100 per person"). Both are pure.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

from dfo_frame_grammar import STAT_VAR_COLUMN
from dfo_spec_kit.units import Rate, parse_unit
from pydantic.experimental.missing_sentinel import MISSING

from description.blocks import Words
from description.facts import DrawnSeries, ReportedValue, SelectionFacts
from description.steps import ComposedUnit, SimpleUnit, Unit, VariableSide
from description.steps_text import mid_sentence, price_basis_words, unit_label
from description.vocabulary import Vocabulary
from unit_words.currency_nouns import CURRENCY_NOUNS
from unit_words.unit_class import classify_unit, rate_phrase

LEAD_MAX_LENGTH: Final = 300
"""The most characters a lead holds, the description schema's bound."""

SIGNIFICANT_DIGITS: Final = 3
"""The significant digits a value in words keeps."""

_SCALES: Final = ((1e12, "trillion"), (1e9, "billion"), (1e6, "million"))
"""Each magnitude word and the size from which a value takes it, largest first. A value
below a million is written in full."""

CURRENCY_SYMBOLS: Final = {"USD": "US$", "EUR": "€", "GBP": "£"}
"""The symbol a currency's amount is written with ahead of the number. Any other currency
follows the number by its noun ("Kenyan shillings")."""

_NAME_JOINER: Final = " / "
"""What joins a series' name parts, as `assembler.bind.series_label` joins a legend's."""


def lead_sentence(*, measure: str | None, selection: SelectionFacts, words: Words) -> str | None:
    """The lead of a card drawing `selection`; `None` when the card has no measure, no drawn
    series holds a reported value, the series reporting P hold different units, or the
    sentence would pass `LEAD_MAX_LENGTH`.

    Args:
        measure: the label of the card's measure (`about.measure.label`), `None` for a card
            with none.
        selection: what the card draws.
        words: the description's words, which label each series' coordinates.

    Returns:
        One sentence, or `None`.
    """
    reported = [series for series in selection.series if series.latest is not None]
    if measure is None or not reported:
        return None
    period = max(_latest(series).period for series in reported)
    at_period = [series for series in reported if _latest(series).period == period]
    if any(series.unit != at_period[0].unit for series in at_period):
        return None
    partial = any(_latest(series).partial for series in at_period)
    vocabulary = words.vocabulary
    when = _period_words(period) + (_partial_label(period) if partial else "")
    names = _series_names(selection, words)
    total = len(selection.series)
    if len(at_period) == 1:
        (only,) = at_period
        sentence = (
            f"{_capitalised(measure)} for {names[only.id]} was "
            f"{_value_of(only, vocabulary)} in {when}"
        )
        if total > 1:
            sentence += f"; 1 of {total} series reports {_period_words(period)}"
    else:
        highest = max(at_period, key=lambda series: _latest(series).value)
        lowest = min(at_period, key=lambda series: _latest(series).value)
        sentence = (
            f"In {when}, {mid_sentence(measure)} was highest for {names[highest.id]} at "
            f"{_value_of(highest, vocabulary)} and lowest for {names[lowest.id]} at "
            f"{_value_of(lowest, vocabulary)}"
        )
        if len(at_period) < total:
            sentence += f"; {len(at_period)} of {total} series report {_period_words(period)}"
    sentence += "."
    return sentence if len(sentence) <= LEAD_MAX_LENGTH else None


def value_words(value: float, unit: Unit, vocabulary: Vocabulary) -> str:
    """`value` in words with `unit` (`_number`), with a currency's symbol (`CURRENCY_SYMBOLS`)
    ahead of it or its noun after it, a percentage as "4.2%", a rate's base after it, any other
    unit's label after it, and a price basis the unit states in brackets. A composed unit
    reads "<numerator value> per <denominator>", the denominator "person" when the code index
    lists its variable as a count of people (`_counts_people`) and its label otherwise. A
    unit no word names leaves the number alone."""
    if isinstance(unit, ComposedUnit):
        denominator = _denominator_words(unit.denominator, vocabulary)
        if not isinstance(unit.numerator, SimpleUnit) or denominator is None:
            return _number(value)
        return f"{_simple_value(value, unit.numerator, vocabulary)} per {denominator}"
    if unit is None:
        return _number(value)
    return _simple_value(value, unit, vocabulary)


def _simple_value(value: float, unit: SimpleUnit, vocabulary: Vocabulary) -> str:
    words = _unit_value(value, unit, vocabulary)
    basis = price_basis_words(unit) or _registry_basis(unit)
    return f"{words} ({basis})" if basis is not None else words


def _unit_value(value: float, unit: SimpleUnit, vocabulary: Vocabulary) -> str:
    """The number with its unit's symbol, noun or label, without the price basis."""
    ref = _held(unit.ref)
    classed = (
        classify_unit(unit=ref, denominator=None, currency_units={}) if ref is not None else None
    )
    currency = _held(unit.currency) or (classed.currency if classed is not None else None)
    if currency is not None:
        if (symbol := CURRENCY_SYMBOLS.get(currency)) is not None:
            number = _number(abs(value))
            sign = "-" if value < 0 and number != "0" else ""
            return f"{sign}{symbol}{number}"
        return f"{_number(value)} {CURRENCY_NOUNS.get(currency, currency)}"
    if classed is not None and classed.kind == "percent":
        return f"{_in_full(value)}%"
    if ref is not None and isinstance(rate := parse_unit(ref), Rate):
        return f"{_number(value)} {rate_phrase(rate)}"
    label = unit_label(unit, vocabulary)
    return f"{_number(value)} {mid_sentence(label)}" if label is not None else _number(value)


def _registry_basis(unit: SimpleUnit) -> str | None:
    """The price basis the unit registry gives a priced ref (`SDG_CU_USD` current prices)."""
    ref = _held(unit.ref)
    if ref is None:
        return None
    classed = classify_unit(unit=ref, denominator=None, currency_units={})
    if classed.prices is None:
        return None
    year = f" {classed.base_year}" if classed.base_year is not None else ""
    return f"{classed.prices}{year} prices"


def _number(value: float) -> str:
    """`value` in words. From a million, rounded to `SIGNIFICANT_DIGITS` and scaled by the
    largest magnitude word it reaches after rounding: 126,800,000 reads "127 million",
    999,999.7 "1 million". Below, in full with thousands separators (`_in_full`): 999,960
    reads "999,960"."""
    if abs(round(value)) < _SCALES[-1][0]:
        return _in_full(value)
    rounded = _rounded(value)
    size, word = next((size, word) for size, word in _SCALES if abs(rounded) >= size)
    return f"{_digits(rounded / size)} {word}"


def _in_full(value: float) -> str:
    """`value` with thousands separators: a whole number as it is ("1,523"), one with decimals
    rounded to `SIGNIFICANT_DIGITS` and never past the units ("4.24", "0.000123", "1,524" for
    1,523.7)."""
    if value == int(value):
        return f"{int(value):,}"
    return _digits(value)


def _rounded(value: float) -> float:
    if value == 0:
        return 0.0
    return round(value, SIGNIFICANT_DIGITS - 1 - math.floor(math.log10(abs(value))))


def _digits(value: float) -> str:
    """A rounded value with no trailing zeros and no exponent: 127, 4.2, 0.00123, 1,230."""
    if value == 0:
        return "0"
    places = max(0, SIGNIFICANT_DIGITS - 1 - math.floor(math.log10(abs(value))))
    text = f"{value:,.{places}f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def _denominator_words(side: SimpleUnit | VariableSide, vocabulary: Vocabulary) -> str | None:
    """A composed unit's denominator after "per": "person" for a variable the code index
    lists as a count of people, else the side's label mid-sentence, else `None`."""
    if isinstance(side, VariableSide) and _counts_people(side.stat_var, vocabulary):
        return "person"
    label = unit_label(side, vocabulary)
    return mid_sentence(label) if label is not None else None


def _counts_people(stat_var: str, vocabulary: Vocabulary) -> bool:
    """Whether the code index lists `stat_var` as a plain count of people: population type
    `Person`, measured property `count`, a measured value with no denominator and no
    constraint, as `Count_Person` is."""
    row = vocabulary.index.statvar_by_dcid(stat_var)
    return (
        row is not None
        and row.population_type == "Person"
        and row.measured_property == "count"
        and row.stat_type in (None, "measuredValue")
        and row.measurement_denominator is None
        and not row.constraint_properties
    )


def _value_of(series: DrawnSeries, vocabulary: Vocabulary) -> str:
    return value_words(_latest(series).value, series.unit, vocabulary)


def _latest(series: DrawnSeries) -> ReportedValue:
    assert series.latest is not None, "only a series with a reported value is worded"
    return series.latest


def _period_words(period: str) -> str:
    """A period as a sentence names it: an interval "2020/2022" reads "2020 to 2022"."""
    start, slash, end = period.partition("/")
    return f"{start} to {end}" if slash else period


def _partial_label(period: str) -> str:
    """ " (partial year)" for a year, " (partial)" for any other period."""
    start = period.partition("/")[0]
    return " (partial year)" if len(start) == 4 and start.isdigit() else " (partial)"


@dataclass(frozen=True, slots=True)
class _Part:
    column: str
    value: str


def _series_names(selection: SelectionFacts, words: Words) -> dict[str, str]:
    """Each drawn series' name by its id, as the module docstring states."""
    parts = {
        series.id: _name_parts(series, selection.entity_columns) for series in selection.series
    }
    if len(selection.series) > 1:
        varying = _varying_columns(selection.series)
        for series in selection.series:
            apart = [part for part in parts[series.id] if part.column in varying]
            if STAT_VAR_COLUMN in varying:
                apart = [*_variable_part(series), *apart]
            parts[series.id] = apart or parts[series.id]
    return {
        id: _NAME_JOINER.join(_part_label(part, words) for part in named)
        for id, named in parts.items()
    }


def _part_label(part: _Part, words: Words) -> str:
    """A name part's label, else its dcid with a gap at `lead`."""
    if (label := words.name(part.value)) is not None:
        return label
    words.gap("lead")
    return part.value


def _name_parts(series: DrawnSeries, entity_columns: Sequence[str]) -> list[_Part]:
    """A series' entity-role coordinates in frame order, else its variable."""
    values = {coordinate.column: coordinate.value for coordinate in series.coordinates}
    named = [
        _Part(column, value)
        for column in entity_columns
        if (value := values.get(column)) is not None
    ]
    return named or _variable_part(series)


def _variable_part(series: DrawnSeries) -> list[_Part]:
    return [
        _Part(STAT_VAR_COLUMN, coordinate.value)
        for coordinate in series.coordinates
        if coordinate.column == STAT_VAR_COLUMN and coordinate.value is not None
    ]


def _varying_columns(series: Sequence[DrawnSeries]) -> frozenset[str]:
    """The columns whose values differ between the drawn series."""
    seen: dict[str, set[str | None]] = {}
    for one in series:
        for coordinate in one.coordinates:
            seen.setdefault(coordinate.column, set()).add(coordinate.value)
    return frozenset(column for column, values in seen.items() if len(values) > 1)


def _capitalised(text: str) -> str:
    return text[:1].upper() + text[1:]


def _held[T](value: T | MISSING) -> T | None:
    return None if value is MISSING else value
