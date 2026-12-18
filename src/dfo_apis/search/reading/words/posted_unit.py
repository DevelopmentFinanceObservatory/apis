"""A unit posted in members (`ParsedUnit`) as words: `unit_text` states it in the unit
grammar, and `measure_text` joins the members that read with the measure."""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence

from dfo_apis.search.models.doors.request import ParsedUnit
from dfo_apis.search.reading.words.unit_lexicon import AMBIGUOUS_ISO_CODES, CURRENCY_ALIASES
from dfo_apis.search.reading.words.unit_text import split_unit_phrases
from dfo_data_tools.indexes.unit_words.currency_codes import ISO_4217_CODES

LOCAL_CURRENCY_PHRASE = "local currency"


def _currency_words(code: str) -> str:
    """The unit grammar's words for currency `code` alone: an ISO code that collides with no
    English word, else its first registered name, else the code as posted ("PPP"), which the
    grammar then cannot bind."""
    if code not in ISO_4217_CODES or code not in AMBIGUOUS_ISO_CODES:
        return code
    return next((alias for alias, named in CURRENCY_ALIASES.items() if named == code), code)


# Unit members the unit grammar cannot state that name a measure family rather than a
# currency: the raw-text door's variable keeps "PPP" ("GDP per capita PPP").
_MEASURE_UNIT_WORDS = frozenset({"ppp"})


@dataclasses.dataclass(frozen=True, slots=True)
class UnitReading:
    """A posted unit as the raw-text door reads a unit phrase (`unit_text`): `text` in the
    unit grammar, None when it claims no member, `measure_words` the members that join the
    measure's words, and `dropped` the members the answer cannot apply."""

    text: str | None
    measure_words: tuple[str, ...] = ()
    dropped: tuple[str, ...] = ()


def unit_text(unit: ParsedUnit) -> UnitReading:
    """`unit` as the raw-text door reads a unit phrase: the text its members bind as in the
    unit grammar (`unit_text.bind_unit_text`), and the members the grammar cannot state.

    Each member is written as a phrase (a currency, then "constant 2015 prices" or "current
    prices") and split as `unit_text.split_unit_phrases` splits unit phrases. The text names each member it claims and nothing else,
    so completion fills the rest from the deployment's defaults as it fills an unnamed
    member of typed unit text, and None when it claims none. A local currency is claimed
    without the split, since the grammar binds it only once the answer's roles are bound.
    A member left over that names a measure family ("PPP", `_MEASURE_UNIT_WORDS`) stays with
    the measure's words:
    "GDP per capita" in PPP reads as the measure "GDP per capita PPP". Any other member left
    over, such as a currency the registry lacks, is dropped, and its part warns
    `query_qualifier_dropped`."""
    phrases: list[str] = []
    if unit.currency is not None and unit.currency != "local":
        phrases.append(_currency_words(unit.currency))
    if unit.base_year is not None:
        phrases.append(f"constant {unit.base_year} prices")
    elif unit.prices is not None:
        phrases.append(f"{unit.prices} prices")
    claimed, rest = split_unit_phrases(phrases)
    local = [LOCAL_CURRENCY_PHRASE] if unit.currency == "local" else []
    return UnitReading(
        text=" ".join([*local, *([claimed] if claimed else [])]) or None,
        measure_words=tuple(word for word in rest if word.casefold() in _MEASURE_UNIT_WORDS),
        dropped=tuple(word for word in rest if word.casefold() not in _MEASURE_UNIT_WORDS),
    )


def measure_text(variable_text: str, unit_words: Sequence[str]) -> str:
    """`variable_text` followed by the `unit_words` its unit reads as measure words
    (`UnitReading.measure_words`)."""
    return " ".join([variable_text, *unit_words])
