"""The lead sentence of a card's description, and a value in words.

`lead_sentence` states the drawn frame's latest reported figure in one sentence, by the
rules the kit's descriptions README states for `lead`:

- P is the latest period at which a drawn series holds a reported value (`ReportedValue`,
  which is never a projection). Periods rank by the day they end, then by the day they
  start, so "2018/2021" ranks after "2019" and, of two periods ending on one day, the
  shorter ranks higher: "2019-12" after "2019". A series reports P when its latest reported
  period is P. A partial P reads "(partial year)" for one year and "(partial)" for any other
  period.
- The subject is the label of the variable every drawn series holds ("Official development
  assistance (gross disbursements)"), which is the version's measure or narrower. Series of
  several variables, or of a variable no label names, take the measure's label.
- The forms need no agreement with the subject's number. One series reporting P reads
  "<Subject> for <series> stood at <value> in <P>.", or "<Subject> stood at <value> in <P>."
  when no coordinate names the series apart from the subject. On a card drawn from a
  computed version, a series named only by entities in a providing role reads by that
  role's preposition: "<Subject> from <series> stood at ...". Several read "In <P>, <A> had
  the highest <subject>, at <value>, and <Z> the lowest, at <value>." Both end "; <k> of <n>
  series report <P>" ("reports" for one) when fewer than all <n> drawn series report P.
  When every value is equal, "In <P>, <subject> stood at <value> for each of the <k> series
  reporting it", with ", out of <n>" when k < n, and a full stop. Ties at the highest or
  lowest value go to the series whose name sorts first.
- A series is named by the labels of its entity-role coordinates in frame order, and its
  variable's label first, as it reads mid-sentence, when the drawn series' variables differ,
  joined by " / " as the card's legend joins them. Among several series, only the coordinates whose values differ name
  each, and all of them when none differ. Series reporting P that share a name add, in brackets, the labels of the facets
  that tell them apart: their source, then any other facet such as the measurement method.

A card drawn from a computed version has no measure. Its subject is the name of what its
values are, worded from the steps its title is named from
(`description.steps_text.name_computed_values`): the input's name through steps that keep
the kind of its values, such as a ranking of stored values in any unit or a sum across
donors in money or a count, and the derived name of a quotient, share or absolute change in
money or a count ("gross ODA disbursements per gross national income"). Steps whose values
no name states give it none: a mean, maximum or minimum, a sum or absolute change in a unit
that does not add (a percentage, a rate, years) or of derived values, rank positions, a
relative change, a comparison and a join.

The lead is `None` without a gap when no drawn series reports a value, or when a card drawn
from a dataset version has no measure. It is `None` with a gap at `lead` when a card drawn
from a computed version has no subject, or the frame holds a figure the rules cannot word:
the series reporting P hold different units, a series the sentence names has a coordinate
or facet no label names, the two named series still share a name, a value it
states has no words (`value_words`), or the sentence passes `LEAD_MAX_LENGTH`.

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
from decimal import ROUND_HALF_UP, Decimal
from typing import Final

from dfo_frame_grammar import FACET_IDENTITY_COLUMNS, STAT_VAR_COLUMN, FrameError, parse_time_period
from dfo_spec_kit.units import Rate, parse_unit
from pydantic.experimental.missing_sentinel import MISSING

from description.blocks import Words
from description.facts import DrawnSeries, ReportedValue, SelectionFacts
from description.steps import ComposedUnit, SimpleUnit, Unit, VariableSide
from description.steps_text import (
    counts,
    mid_sentence,
    plural_label,
    price_basis_words,
    unit_label,
)
from description.vocabulary import Vocabulary
from dfo_platform.columns import PROVENANCE_COLUMN
from dfo_platform.roles import role_key_axis
from unit_words.currency_nouns import CURRENCY_NOUNS, CURRENCY_SINGULAR_NOUNS
from unit_words.unit_class import classify_unit, rate_phrase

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
"""What joins a series' name parts, as `assembler.bind.series_label` joins a legend's."""

_FACET_COLUMNS: Final = tuple(
    column for column in FACET_IDENTITY_COLUMNS if column != PROVENANCE_COLUMN
)
"""The coordinate columns that split a series without naming an entity, other than its
source, which `DrawnSeries.source` holds."""

type _Names = Callable[[DrawnSeries], str | None]
"""A series' name: `""` when no coordinate names it apart from the subject, `None` when a
coordinate or facet no label names would name it."""


def lead_sentence(
    *, measure: str | None, selection: SelectionFacts, words: Words, computed: bool = False
) -> str | None:
    """The lead of a card drawing `selection`, by the rules the module docstring states.

    Args:
        measure: the label of the card's measure (`about.measure.label`), `None` for a card
            with none. For a card drawn from a computed version, the name of what its values
            are (`description.steps_text.name_computed_values`), `None` when no name says.
        selection: what the card draws.
        words: the description's words, which label each series and collect the gap a lead
            the rules cannot word leaves.
        computed: whether the card draws from a computed version. Its subject is then
            `measure` whatever variable its series hold, since a computed step can write
            values of another kind under its input's variable, and a `None` measure leaves
            the lead a gap.

    Returns:
        One sentence, or `None`.
    """
    reported = [series for series in selection.series if series.latest is not None]
    if not reported:
        return None
    if measure is None:
        if computed:
            words.gap(LEAD_GAP)
        return None
    period = max((_latest(series).period for series in reported), key=_period_rank)
    sentence = _worded(
        subject=measure if computed else _subject(selection, words) or measure,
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
    computed: bool,
) -> str | None:
    """The sentence, or `None` when the rules cannot word it."""
    if any(series.unit != at_period[0].unit for series in at_period):
        return None
    vocabulary = words.vocabulary
    partial = any(_latest(series).partial for series in at_period)
    when = _period_words(period) + (_partial_label(period) if partial else "")
    total, k = len(selection.series), len(at_period)
    count = (
        f"; {k} of {total} series {'reports' if k == 1 else 'report'} {_period_words(period)}"
        if k < total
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
        before = _before_name(at_period[0], selection, words, computed=computed)
        named = f" {before} {name}" if name else ""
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


def _subject(selection: SelectionFacts, words: Words) -> str | None:
    """The label of the one variable every drawn series holds, else `None`."""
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


# Series names


def _names(at_period: Sequence[DrawnSeries], selection: SelectionFacts, words: Words) -> _Names:
    """Each series' name, as the module docstring states, labelled only when asked for."""
    several = len(selection.series) > 1
    varying = _varying_columns(selection.series) if several else frozenset()

    def labels(series: DrawnSeries) -> list[str | None]:
        """The labels of the series' name parts: its variable's mid-sentence, then its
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

    def facets(series: DrawnSeries) -> list[str | None]:
        return [series.source, *(_coordinate(series, column) for column in _FACET_COLUMNS)]

    def name(series: DrawnSeries) -> str | None:
        named = base(series)
        if named is None:
            return None
        shared = [other for other in at_period if base(other) == named]
        if len(shared) < 2:
            return named
        refs = [
            ref
            for n, ref in enumerate(facets(series))
            if ref is not None and len({facets(other)[n] for other in shared}) > 1
        ]
        labels = [words.name(ref) for ref in refs]
        if any(label is None for label in labels):
            return None
        told = ", ".join(label for label in labels if label is not None)
        return f"{named} ({told})" if told else named

    return name


def _naming_columns(
    series: DrawnSeries, selection: SelectionFacts, varying: frozenset[str]
) -> list[str]:
    """The entity columns whose values name `series` when its variable does not, as `_names`
    picks them: those whose values differ between the drawn series, else every entity column
    it holds a value in."""
    held = [
        column for column in selection.entity_columns if _coordinate(series, column) is not None
    ]
    return [column for column in held if column in varying] or held


def _before_name(
    series: DrawnSeries, selection: SelectionFacts, words: Words, *, computed: bool
) -> str:
    """The word before the one named series in a lead. A computed card's subject is worded
    from its inputs and can already name the recipient ("malaria grant disbursements to
    Kenya"), so an entity in a providing role (`role_key_axis`, by its column) reads by its
    role's preposition ("from International Development Association"), which "for" would
    state as a beneficiary. Every other name reads "for"."""
    if not computed:
        return "for"
    varying = _varying_columns(selection.series) if len(selection.series) > 1 else frozenset()
    if STAT_VAR_COLUMN in varying:
        return "for"
    columns = _naming_columns(series, selection, varying)
    if not columns or any(role_key_axis(column) != "origin" for column in columns):
        return "for"
    return words.vocabulary.roles(words.family).noun("origin").preposition


def _mid_label(ref: str, words: Words) -> str | None:
    """`ref`'s label as it reads mid-sentence, else `None`."""
    label = words.name(ref)
    return mid_sentence(label) if label is not None else None


def _varying_columns(series: Sequence[DrawnSeries]) -> frozenset[str]:
    """The columns whose values differ between the drawn series."""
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
    ahead of it or its noun after it, a percentage as "4.2%", a rate's base after it, any other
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
        noun = CURRENCY_NOUNS.get(currency) or unit_label(unit, vocabulary) or currency
        return f"{_words(value)} {noun}"
    if classed is not None and classed.kind == "percent":
        return f"{_in_full(value)}%"
    if ref is not None and isinstance(rate := parse_unit(ref), Rate):
        return f"{_words(value)} {rate_phrase(rate)}"
    label = unit_label(unit, vocabulary)
    number = _words(value)
    if label is None:
        return number
    word = mid_sentence(label)
    return f"{number} {word if number in ('1', '-1') else plural_label(word)}"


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
    the side's label mid-sentence, else `None`."""
    if isinstance(side, VariableSide):
        if _counts_people(side.stat_var, vocabulary):
            return "person"
    elif (currency := _currency(side)) is not None and (
        noun := CURRENCY_SINGULAR_NOUNS.get(currency)
    ) is not None:
        return noun
    label = unit_label(side, vocabulary)
    return mid_sentence(label) if label is not None else None


def _counts_people(stat_var: str, vocabulary: Vocabulary) -> bool:
    """Whether the code index lists `stat_var` as a plain count of people: population type
    `Person`, measured property `count`, a measured value with no denominator and no
    constraint, as `Count_Person` is."""
    row = vocabulary.index.statvar_by_dcid(stat_var)
    return (
        counts(stat_var, vocabulary)
        and row is not None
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
