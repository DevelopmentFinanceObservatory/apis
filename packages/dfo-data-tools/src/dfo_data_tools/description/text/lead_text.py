"""The lead sentence of a card's description, and a value in words.

`lead_sentence` describes the latest reported values in the drawn frame, following
spec-kit's rules for `lead`.

- P is the latest period at which any observation group has a reported value
  (`ReportedValue` excludes projections). Compare end dates, then start dates:
  "2018/2021" ranks after "2019", and "2019-12" after "2019". A group reports P
  if P is its most recent reported period. Append "(partial year)" for a partial
  year and "(partial)" for any other partial period.
- If every group has the same labelled variable, use that variable's label as
  the subject, for example "Official development assistance (gross disbursements)".
  Otherwise, use the measure's label.
- For one group, use `<Subject> for <series> stood at <value> in <P>.` or
  `<Subject> stood at <value> in <P>.` if its coordinates give it no separate name.
  For several groups, use
  `In <P>, <A> had the highest <subject>, at <value>, and <Z> the lowest, at <value>.`
  When fewer than all `<n>` groups report P, end either form with
  `; <k> of <n> series report <P>` (`reports` when `<k>` is one). If all values
  are equal, use `In <P>, <subject> stood at <value> for each of the <k> series reporting it`,
  add `, out of <n>` if `<k>` is less than `<n>`, and end with a full stop. Resolve
  ties for highest or lowest by the first name in sort order.
- Join the group names' entity-role labels in frame order with " / ". If the
  groups use different variables, put the variable's mid-sentence label first.
  If coordinates differ, include only the differing ones. If they all agree,
  include all coordinates. For groups that report P and share a name, add the
  distinguishing facet labels in brackets, starting with the source.

A card drawn from a computed version has no measure. Describe it as a dataset version's
card when its values are stored values of its one input
(`dfo_data_tools.description.text.steps_text.stored_chain`), with the label of the measure of the version its
`retrieve` step retrieves (`about.measure.label` of the stored input) as its subject and
no measure to fall back on. When a step dropped rows by rank or by value, or filtered on a
column other than the variable and the frame's entity-role columns (`ComputedLead`), a group
missing at P can still have data there, so leave out the count clause and do not return a sentence
for a form naming several groups. A filter on the variable, an entity role, or that role's type
column (`observationAbout_type`) removes whole groups and keeps the count.

Return `None` without a gap if no group has a reported value, or if a card drawn from a
dataset version has no measure. Return `None` with a `lead` gap if a card drawn from a
computed version has values other than stored ones, retrieves a version with no measure
label, or draws groups of several variables. Also return `None` with a `lead` gap if the
groups reporting P use different units, a named group lacks a coordinate or facet label, the
two names still match, `value_words` cannot format a value, or the sentence exceeds
`LEAD_MAX_LENGTH`.

`value_words` writes a value with its unit. From a million it is scaled to million, billion
or trillion by its size, to three significant digits ("US$127 million (constant 2023
prices)", "€2.35 billion"); below, it is written in full with thousands separators, and one
with decimals is rounded to three significant digits and at most to whole units ("1,523
Kenyan shillings", "4.2%", "32.1 per 1,000 people", "US$2,100 per person"). Halves round up.
A value that rounds to a thousand trillion or more has no words, since its figure in
trillions would pass three significant digits. Both are pure.
"""

from __future__ import annotations

import calendar
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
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
from dfo_data_tools.description.words.vocabulary import Vocabulary
from dfo_data_tools.indexes.unit_words.currency_nouns import CURRENCY_NOUNS, CURRENCY_SINGULAR_NOUNS
from dfo_data_tools.indexes.unit_words.unit_class import classify_unit, rate_phrase
from dfo_data_tools.platform.vocabulary.columns import PROVENANCE_COLUMN

LEAD_MAX_LENGTH: Final = 300
"""The most characters a lead holds, the description schema's bound."""

LEAD_GAP: Final = "lead"
"""The gap path of a lead whose frame holds a figure the rules cannot word."""

SIGNIFICANT_DIGITS: Final = 3
"""The significant digits a value in words keeps."""

_SCALES: Final = ((1e12, "trillion"), (1e9, "billion"), (1e6, "million"))
"""Each magnitude word and the size from which a value takes it, largest first. A value
below a million is written in full."""

CURRENCY_SYMBOLS: Final = {"USD": "US$", "EUR": "€", "GBP": "£"}
"""The symbol a currency's amount is written with ahead of the number. Any other currency
follows the number by its noun ("Kenyan shillings"), else its unit's label, else its ISO
4217 code ("1.2 million XDR")."""

_NAME_JOINER: Final = " / "
"""What joins a series' name parts, as `dfo_data_tools.assembler.intents.bind.series_label` joins a legend's."""

_FACET_COLUMNS: Final = tuple(
    column for column in FACET_IDENTITY_COLUMNS if column != PROVENANCE_COLUMN
)
"""The coordinate columns that split a series without naming an entity, other than its
source, which `DrawnSeries.sources` holds."""

type _Names = Callable[[DrawnSeries], str | None]
"""A series' name: `""` when no coordinate names it apart from the subject, `None` when a
coordinate or facet no label names would name it."""


@dataclass(frozen=True, slots=True)
class ComputedLead:
    """What the lead of a card drawn from a computed version reads from its steps.

    `subject` is the measure label of the version its `retrieve` step retrieves when its values
    are stored values of its one input (`dfo_data_tools.description.text.steps_text.stored_chain`), else `None`.
    The lead names the one variable the drawn rows cover in preference to it. `cut` is true
    when a step dropped rows by rank or by value. `filtered_on` lists the columns its other
    filter predicates name (`StoredChain.filtered_on`)."""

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
    """The lead of a card drawing `selection`, by the rules the module docstring states.

    Args:
        measure: the label of the card's measure (`about.measure.label`), `None` for a card
            with none.
        selection: what the card draws.
        words: the description's words, which label each observation group and collect the gap a lead
            the rules cannot word leaves.
        computed: for a card drawn from a computed version, what its steps say
            (`ComputedLead`). Its lead is a gap unless its values are stored ones.

    Returns:
        One sentence, or `None`.
    """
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
    """The sentence, or `None` when the rules cannot word it."""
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
    """The columns a filter can name and remove only every row of a time series: the variable, each entity
    role, and that role's type column (`observationAbout_type`)."""
    roles = selection.entity_columns
    return frozenset({STAT_VAR_COLUMN, *roles, *(f"{role}_type" for role in roles)})


def _subject(selection: SelectionFacts, words: Words) -> str | None:
    """The label of the variable shared by every drawn group, else `None`."""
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


# Observation group names


def _names(at_period: Sequence[DrawnSeries], selection: SelectionFacts, words: Words) -> _Names:
    """Each observation group's name, as the module docstring states, labelled only when asked for."""
    several = len(selection.series) > 1
    varying = _varying_columns(selection.series) if several else frozenset()

    def labels(series: DrawnSeries) -> list[str | None]:
        """The labels of the observation group's name parts: its variable's mid-sentence, then its
        entities' as they stand."""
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
    """`ref`'s label as it reads mid-sentence, else `None`."""
    label = words.name(ref)
    return mid_sentence(label) if label is not None else None


def _varying_columns(series: Sequence[DrawnSeries]) -> frozenset[str]:
    """The columns whose values differ across the drawn observation groups."""
    seen: dict[str, set[str | None]] = {}
    for one in series:
        for coordinate in one.coordinates:
            seen.setdefault(coordinate.column, set()).add(coordinate.value)
    return frozenset(column for column, values in seen.items() if len(values) > 1)


# Periods


def _period_rank(period: str) -> tuple[str, str]:
    """A period's last day, then its first day, so a later end ranks higher and, of two
    ending on one day, the shorter. A period the frame grammar cannot read ranks by its
    text."""
    try:
        parsed = parse_time_period(period)
    except FrameError:
        return period, period
    return _last_day(parsed.end), _first_day(parsed.start)


def _first_day(start: str) -> str:
    """The first day of a `YYYY`, `YYYY-MM` or `YYYY-MM-DD` period."""
    return start + "-01-01"[len(start) - 4 :] if len(start) < 10 else start


def _last_day(end: str) -> str:
    """The last day of a `YYYY`, `YYYY-MM` or `YYYY-MM-DD` period."""
    if len(end) == 4:
        return f"{end}-12-31"
    if len(end) == 7:
        days = calendar.monthrange(int(end[:4]), int(end[5:]))[1]
        return f"{end}-{days:02d}"
    return end


def _period_words(period: str) -> str:
    """A period as a sentence names it: an interval "2020/2022" reads "2020 to 2022"."""
    start, slash, end = period.partition("/")
    return f"{start} to {end}" if slash else period


def _partial_label(period: str) -> str:
    """ " (partial year)" for one year, " (partial)" for any other period."""
    return " (partial year)" if len(period) == 4 and period.isdigit() else " (partial)"


# Values


def value_words(value: float, unit: Unit, vocabulary: Vocabulary) -> str | None:
    """`value` in words with `unit` (`_number`), with a currency's symbol (`CURRENCY_SYMBOLS`)
    ahead of it or its noun after it, a percentage as "4.2%", a growth rate stored as a fraction
    as "+4.2%", a rate's base after it, any other
    unit's label after it, and a price basis the unit states in brackets at the end. A
    composed unit reads "<numerator value> per <denominator> (<basis>)", the denominator
    "person" when the code index lists its variable as a count of people (`_counts_people`),
    a currency's singular noun ("per US dollar"), and its label otherwise. A unit no word
    names leaves the number alone. `None` for a value that has no words (`_number`)."""
    if _number(value) is None:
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
    """The currency code a unit names, or its ref's unit class names (`classify_unit`)."""
    ref = _held(unit.ref)
    classed = (
        classify_unit(unit=ref, denominator=None, currency_units={}) if ref is not None else None
    )
    return _held(unit.currency) or (classed.currency if classed is not None else None)


def _unit_value(value: float, unit: SimpleUnit, vocabulary: Vocabulary) -> str:
    """The number with its unit's symbol, noun or label, without the price basis."""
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
        return f"{_in_full(value)}%"
    if classed is not None and classed.kind == "relative_change":
        # A growth rate is stored as a fraction of its start value: 0.3158 reads "+31.6%".
        return f"{'+' if value > 0 else ''}{_in_full(value * 100)}%"
    if ref is not None and isinstance(rate := parse_unit(ref), Rate):
        return f"{_words(value)} {rate_phrase(rate)}"
    label = unit_label(unit, vocabulary)
    number = _words(value)
    if label is None:
        return number
    word = mid_sentence(label)
    return f"{number} {singular_label(word) if number == _ONE else plural_label(word)}"


_ONE: Final = "1"
"""The number in words whose unit reads singular ("1 Kenyan shilling", "1 year")."""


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


def _number(value: float) -> str | None:
    """`value` in words. From a million, rounded to `SIGNIFICANT_DIGITS` and scaled by the
    largest magnitude word it reaches after rounding: 126,500,000 reads "127 million",
    999,999.7 "1 million". Below, in full with thousands separators (`_in_full`): 999,960
    reads "999,960". `None` from a thousand trillion after rounding, whose figure in trillions
    would pass `SIGNIFICANT_DIGITS` digits.

    Only the scaled figure is quantised to its places, and the value itself only below a
    million, so no finite value passes the precision of the decimal context."""
    million = _SCALES[-1][0]
    if abs(value) < million and abs(_quantized(value, 0)) < million:
        return _in_full(value)
    rounded = _rounded(value)
    size, word = next((size, word) for size, word in _SCALES if abs(rounded) >= size)
    scaled = rounded / size
    if abs(scaled) >= 10**SIGNIFICANT_DIGITS:
        return None
    return f"{_digits(scaled)} {word}"


def _words(value: float) -> str:
    """`_number` of a value `value_words` has checked has words."""
    number = _number(value)
    assert number is not None, "value_words writes only a value with words"
    return number


def _in_full(value: float) -> str:
    """`value` with thousands separators: a whole number as it is ("1,523"), one with decimals
    rounded to `SIGNIFICANT_DIGITS` and never past the units ("4.24", "0.000123", "1,235" for
    1,234.5)."""
    if value == int(value):
        return f"{int(value):,}"
    return _digits(value)


def _places(value: float) -> int:
    """The decimal places that keep `SIGNIFICANT_DIGITS` of `value`, negative past the units."""
    return SIGNIFICANT_DIGITS - 1 - math.floor(math.log10(abs(value)))


def _quantized(value: float, places: int) -> Decimal:
    """`value`, read from its shortest repr, rounded half up to `places` decimal places."""
    return Decimal(repr(value)).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)


def _rounded(value: float) -> float:
    if value == 0:
        return 0.0
    return float(_quantized(value, _places(value)))


def _digits(value: float) -> str:
    """A value rounded half up to `SIGNIFICANT_DIGITS`, and never past the units, with no
    trailing zeros and no exponent: 127, 4.2, 0.00123, 1,235."""
    if value == 0:
        return "0"
    places = max(0, _places(value))
    text = f"{_quantized(value, places):,.{places}f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def _denominator_words(side: SimpleUnit | VariableSide, vocabulary: Vocabulary) -> str | None:
    """A composed unit's denominator after "per": "person" for a variable the code index
    lists as a count of people, a currency's singular noun (`CURRENCY_SINGULAR_NOUNS`), else
    the side's label mid-sentence in the singular (`singular_label`), else `None`."""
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
    """Whether the code index lists `stat_var` as a plain count of people: population type
    `Person`, measured property `count`, a measured value with no denominator and no
    constraint, as `Count_Person` is."""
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
