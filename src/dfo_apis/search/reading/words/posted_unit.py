"""A posted `ParsedUnit` rendered as words for the unit grammar and for the measure text."""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence

from dfo_apis.search.models.request import ParsedUnit
from dfo_apis.search.reading.words.unit_lexicon import AMBIGUOUS_ISO_CODES, CURRENCY_ALIASES
from dfo_apis.search.reading.words.unit_text import split_unit_phrases
from dfo_data_tools.indexes.unit_words.currency_codes import ISO_4217_CODES

LOCAL_CURRENCY_PHRASE = "local currency"


def _currency_words(code: str) -> str:
    if code not in ISO_4217_CODES or code not in AMBIGUOUS_ISO_CODES:
        return code
    return next((alias for alias, named in CURRENCY_ALIASES.items() if named == code), code)


# Members the grammar cannot state that name a measure family, so they stay with the measure.
_MEASURE_UNIT_WORDS = frozenset({"ppp"})


@dataclasses.dataclass(frozen=True, slots=True)
class UnitReading:
    text: str | None
    measure_words: tuple[str, ...] = ()
    dropped: tuple[str, ...] = ()


def unit_text(unit: ParsedUnit) -> UnitReading:
    """`unit` rendered as a unit phrase, with the members the grammar cannot state.

    A local currency is claimed without the split, since it binds only once roles are bound. Any
    other leftover member is dropped, and the part warns `query_qualifier_dropped`.
    """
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
    return " ".join([variable_text, *unit_words])
