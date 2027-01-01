"""The lead sentence of a card's description, and a value in words, by spec-kit's rules.

The lead states the latest reported values (no projections) among the drawn groups. A computed
version's card has one only when its values are stored values of its one input. When a step dropped
rows (`ComputedLead.cut` or `filtered_on` beyond whole series), a missing group can still have data,
so no count of reporting groups is stated. No figure gives `None` without a gap; a figure the rules
cannot word gives `None` with a `lead` gap.
"""

from __future__ import annotations

import calendar
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Final

from dfo_frame_grammar import FACET_IDENTITY_COLUMNS, STAT_VAR_COLUMN, FrameError, parse_time_period
from dfo_spec_kit.units import Rate, parse_unit
from pydantic import MISSING

from dfo_data_tools.description.records.facts import DrawnSeries, ReportedValue, SelectionFacts
from dfo_data_tools.description.records.steps import ComposedUnit, SimpleUnit, Unit, VariableSide
from dfo_data_tools.description.text.blocks import Words
from dfo_data_tools.description.text.steps_text import (
    mid_sentence,
    plural_label,
    price_basis_words,
    singular_label,
    unit_label,
)
from dfo_data_tools.description.words.number_words import in_full, number_words
from dfo_data_tools.description.words.vocabulary import Vocabulary
from dfo_data_tools.indexes.unit_words.currency_nouns import CURRENCY_NOUNS, CURRENCY_SINGULAR_NOUNS
from dfo_data_tools.indexes.unit_words.unit_class import classify_unit, rate_phrase
from dfo_data_tools.platform.vocabulary.columns import PROVENANCE_COLUMN

LEAD_MAX_LENGTH: Final = 300
"""The description schema's bound."""

LEAD_GAP: Final = "lead"
CURRENCY_SYMBOLS: Final = {"USD": "US$", "EUR": "€", "GBP": "£"}
"""Symbols written ahead of the number; other currencies follow it."""

_NAME_JOINER: Final = " / "
"""Must match the joiner of `series_label`'s legend."""

_FACET_COLUMNS: Final = tuple(
    column for column in FACET_IDENTITY_COLUMNS if column != PROVENANCE_COLUMN
)
type _Names = Callable[[DrawnSeries], str | None]
"""A series' name: `""` when none sets it apart, `None` when an unlabelled coordinate would."""


@dataclass(frozen=True, slots=True)
class ComputedLead:
    """What the lead of a computed version's card reads from its steps.

    `subject` is the input's measure label when the values are its stored ones, else `None`.
    """

    subject: str | None
    cut: bool
    filtered_on: frozenset[str] = frozenset()


def lead_sentence(
    *,
    measure: str | None,
    selection: SelectionFacts,
    words: Words,
    computed: ComputedLead | None = None,
) -> str | None:
    """One sentence stating the latest figures `selection` draws, or `None`."""
    reported = [series for series in selection.series if series.latest is not None]
    if not reported:
        return None
    if computed is None:
        if measure is None:
            return None
        subject: str | None = _subject(selection, words) or measure
    else:
        several = len({_coordinate(series, STAT_VAR_COLUMN) for series in selection.series}) > 1
        subject = (
            None
            if several or computed.subject is None
            else _subject(selection, words) or computed.subject
        )
    if subject is None:
        words.gap(LEAD_GAP)
        return None
    period = max((_latest(series).period for series in reported), key=_period_rank)
    sentence = _worded(
        subject=subject,
        period=period,
        at_period=[series for series in reported if _latest(series).period == period],
        selection=selection,
        words=words,
        computed=computed,
    )
    if sentence is None or len(sentence) > LEAD_MAX_LENGTH:
        words.gap(LEAD_GAP)
        return None
    return sentence


def _worded(
    *,
    subject: str,
    period: str,
    at_period: Sequence[DrawnSeries],
    selection: SelectionFacts,
    words: Words,
    computed: ComputedLead | None,
) -> str | None:
    if any(series.unit != at_period[0].unit for series in at_period):
        return None
    vocabulary = words.vocabulary
    partial = any(_latest(series).partial for series in at_period)
    when = _period_words(period) + (_partial_label(period) if partial else "")
    total, k = len(selection.series), len(at_period)
    cut = computed is not None and (
        computed.cut or not computed.filtered_on <= _whole_series_columns(selection)
    )
    if cut and k > 1:
        return None
    count = (
        f"; {k} of {total} series {'reports' if k == 1 else 'report'} {_period_words(period)}"
        if k < total and not cut
        else ""
    )
    if k > 1 and len({_latest(series).value for series in at_period}) == 1:
        value = _value_of(at_period[0], vocabulary)
        if value is None:
            return None
        out_of = f", out of {total}" if k < total else ""
        return (
            f"In {when}, {mid_sentence(subject)} stood at {value} "
            f"for each of the {k} series reporting it{out_of}."
        )
    names = _names(at_period, selection, words)
    if k == 1:
        name = names(at_period[0])
        value = _value_of(at_period[0], vocabulary)
        if name is None or value is None:
            return None
        named = f" for {name}" if name else ""
        return f"{_capitalised(subject)}{named} stood at {value} in {when}{count}."
    ranked = sorted(at_period, key=lambda series: names(series) or "")
    highest = max(ranked, key=lambda series: _latest(series).value)
    lowest = min(ranked, key=lambda series: _latest(series).value)
    high, low = names(highest), names(lowest)
    high_value, low_value = _value_of(highest, vocabulary), _value_of(lowest, vocabulary)
    if not high or not low or high == low or high_value is None or low_value is None:
        return None
    return (
        f"In {when}, {high} had the highest {mid_sentence(subject)}, at "
        f"{high_value}, and {low} the lowest, at {low_value}{count}."
    )


def _whole_series_columns(selection: SelectionFacts) -> frozenset[str]:
    """The columns a filter can name and remove only whole series."""
    roles = selection.entity_columns
    return frozenset({STAT_VAR_COLUMN, *roles, *(f"{role}_type" for role in roles)})


def _subject(selection: SelectionFacts, words: Words) -> str | None:
    variables = {_coordinate(series, STAT_VAR_COLUMN) for series in selection.series}
    if len(variables) != 1:
        return None
    (variable,) = variables
    return words.name(variable) if variable is not None else None


def _coordinate(series: DrawnSeries, column: str) -> str | None:
    return next(
        (coordinate.value for coordinate in series.coordinates if coordinate.column == column),
        None,
    )


def _names(at_period: Sequence[DrawnSeries], selection: SelectionFacts, words: Words) -> _Names:
    several = len(selection.series) > 1
    varying = _varying_columns(selection.series) if several else frozenset()

    def labels(series: DrawnSeries) -> list[str | None]:
        refs = [
            (column, value)
            for column in selection.entity_columns
            if (value := _coordinate(series, column)) is not None
        ]
        apart = [value for column, value in refs if column in varying]
        variable = _coordinate(series, STAT_VAR_COLUMN)
        if STAT_VAR_COLUMN in varying and variable is not None:
            return [_mid_label(variable, words), *(words.name(value) for value in apart)]
        return [words.name(value) for value in apart or [value for _, value in refs]]

    def base(series: DrawnSeries) -> str | None:
        named = labels(series)
        if any(label is None for label in named):
            return None
        return _NAME_JOINER.join(label for label in named if label is not None)

    def facets(series: DrawnSeries) -> list[tuple[str, ...]]:
        cells = [_coordinate(series, column) for column in _FACET_COLUMNS]
        return [tuple(series.sources), *(() if cell is None else (cell,) for cell in cells)]

    def name(series: DrawnSeries) -> str | None:
        named = base(series)
        if named is None:
            return None
        shared = [other for other in at_period if base(other) == named]
        if len(shared) < 2:
            return named
        # The first facet is the source (`facets`).
        labels = [
            words.name(ref) if n else words.source_name(ref)
            for n, refs_held in enumerate(facets(series))
            if len({facets(other)[n] for other in shared}) > 1
            for ref in refs_held
        ]
        if any(label is None for label in labels):
            return None
        told = ", ".join(label for label in labels if label is not None)
        return f"{named} ({told})" if told else named

    return name


def _mid_label(ref: str, words: Words) -> str | None:
    label = words.name(ref)
    return mid_sentence(label) if label is not None else None


def _varying_columns(series: Sequence[DrawnSeries]) -> frozenset[str]:
    seen: dict[str, set[str | None]] = {}
    for one in series:
        for coordinate in one.coordinates:
            seen.setdefault(coordinate.column, set()).add(coordinate.value)
    return frozenset(column for column, values in seen.items() if len(values) > 1)


def _period_rank(period: str) -> tuple[str, str]:
    """A period's last then first day, so a later end ranks higher and then the shorter."""
    try:
        parsed = parse_time_period(period)
    except FrameError:
        return period, period
    return _last_day(parsed.end), _first_day(parsed.start)


def _first_day(start: str) -> str:
    return start + "-01-01"[len(start) - 4 :] if len(start) < 10 else start


def _last_day(end: str) -> str:
    if len(end) == 4:
        return f"{end}-12-31"
    if len(end) == 7:
        days = calendar.monthrange(int(end[:4]), int(end[5:]))[1]
        return f"{end}-{days:02d}"
    return end


def _period_words(period: str) -> str:
    start, slash, end = period.partition("/")
    return f"{start} to {end}" if slash else period


def _partial_label(period: str) -> str:
    return " (partial year)" if len(period) == 4 and period.isdigit() else " (partial)"


def value_words(value: float, unit: Unit, vocabulary: Vocabulary) -> str | None:
    """`value` in words with `unit`, `None` for a value that has no words."""
    if number_words(value) is None:
        return None
    if isinstance(unit, ComposedUnit):
        denominator = _denominator_words(unit.denominator, vocabulary)
        if not isinstance(unit.numerator, SimpleUnit) or denominator is None:
            return _words(value)
        per = f"{_unit_value(value, unit.numerator, vocabulary)} per {denominator}"
        return _with_basis(per, unit.numerator)
    if unit is None:
        return _words(value)
    return _with_basis(_unit_value(value, unit, vocabulary), unit)


def _with_basis(words: str, unit: SimpleUnit) -> str:
    basis = price_basis_words(unit) or _registry_basis(unit)
    return f"{words} ({basis})" if basis is not None else words


def _currency(unit: SimpleUnit) -> str | None:
    ref = _held(unit.ref)
    classed = (
        classify_unit(unit=ref, denominator=None, currency_units={}) if ref is not None else None
    )
    return _held(unit.currency) or (classed.currency if classed is not None else None)


def _unit_value(value: float, unit: SimpleUnit, vocabulary: Vocabulary) -> str:
    ref = _held(unit.ref)
    classed = (
        classify_unit(unit=ref, denominator=None, currency_units={}) if ref is not None else None
    )
    currency = _currency(unit)
    if currency is not None:
        if (symbol := CURRENCY_SYMBOLS.get(currency)) is not None:
            number = _words(abs(value))
            sign = "-" if value < 0 and number != "0" else ""
            return f"{sign}{symbol}{number}"
        number = _words(value)
        nouns = CURRENCY_SINGULAR_NOUNS if number == _ONE else CURRENCY_NOUNS
        noun = nouns.get(currency) or unit_label(unit, vocabulary) or currency
        return f"{number} {noun}"
    if classed is not None and classed.kind == "percent":
        return f"{in_full(value)}%"
    if classed is not None and classed.kind == "relative_change":
        # A growth rate is stored as a fraction of its start value.
        return f"{'+' if value > 0 else ''}{in_full(value * 100)}%"
    if ref is not None and isinstance(rate := parse_unit(ref), Rate):
        return f"{_words(value)} {rate_phrase(rate)}"
    label = unit_label(unit, vocabulary)
    number = _words(value)
    if label is None:
        return number
    word = mid_sentence(label)
    return f"{number} {singular_label(word) if number == _ONE else plural_label(word)}"


_ONE: Final = "1"


def _registry_basis(unit: SimpleUnit) -> str | None:
    ref = _held(unit.ref)
    if ref is None:
        return None
    classed = classify_unit(unit=ref, denominator=None, currency_units={})
    if classed.prices is None:
        return None
    year = f" {classed.base_year}" if classed.base_year is not None else ""
    return f"{classed.prices}{year} prices"


def _words(value: float) -> str:
    number = number_words(value)
    assert number is not None, "value_words writes only a value with words"
    return number


def _denominator_words(side: SimpleUnit | VariableSide, vocabulary: Vocabulary) -> str | None:
    if isinstance(side, VariableSide):
        if _counts_people(side.stat_var, vocabulary):
            return "person"
    elif (currency := _currency(side)) is not None and (
        noun := CURRENCY_SINGULAR_NOUNS.get(currency)
    ) is not None:
        return noun
    label = unit_label(side, vocabulary)
    return singular_label(mid_sentence(label)) if label is not None else None


def _counts_people(stat_var: str, vocabulary: Vocabulary) -> bool:
    """Whether the code index lists `stat_var` as a plain count of people, as `Count_Person` is."""
    row = vocabulary.index.statvar_by_dcid(stat_var)
    return (
        row is not None
        and row.measured_property == "count"
        and row.stat_type in (None, "measuredValue")
        and row.measurement_denominator is None
        and row.population_type == "Person"
        and not row.constraint_properties
    )


def _value_of(series: DrawnSeries, vocabulary: Vocabulary) -> str | None:
    return value_words(_latest(series).value, series.unit, vocabulary)


def _latest(series: DrawnSeries) -> ReportedValue:
    assert series.latest is not None, "only a series with a reported value is worded"
    return series.latest


def _capitalised(text: str) -> str:
    return text[:1].upper() + text[1:]


def _held[T](value: T | MISSING) -> T | None:
    return None if value is MISSING else value
