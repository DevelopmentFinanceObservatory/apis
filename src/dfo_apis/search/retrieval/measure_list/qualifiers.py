"""The words of a phrase that narrow a measure and that the measure's name does not say."""

from __future__ import annotations

import math
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Final

from dfo_apis.search.retrieval.measure_list.catalogue import Kind
from dfo_apis.search.retrieval.measure_list.words import WORD_LISTS, words_of

_NUMBER: Final = rf"(?:\d+(?:,\d{{3}})*(?:\.\d+)?|{'|'.join(WORD_LISTS.number_words)})"

_TIME_UNIT: Final = r"(?:year|month|week|day)s?\b(?:[\s-]+olds?\b)?"

# A number or a range with what is said about it: "under 5", "15 to 24", "65 and over",
# "18-year-olds". Letters fused or hyphenated in front ("CO2", "COVID-19") make it part of a
# name, and a letter or a further decimal behind ("3rd", "3.2.1") makes it no quantity.
_AMOUNT: Final = re.compile(
    rf"""
    (?<!\w)(?<!\d\.)
    (?: (?: (?P<below>under|below|before|(?:younger|less|fewer)\s+than|up\s*to|at\s+most)
          | (?P<above>over|above|after|(?:older|more)\s+than|at\s+least)
          | ages?|aged|between
        ) [\s-]+
      | (?<![^\W\d_]-)
    )
    (?P<first>{_NUMBER})s? (?: \s*(?:-|\u2013|to|and)\s* (?P<last>{_NUMBER})s? )?
    (?! (?!{_TIME_UNIT}) \w | \.\d )
    (?: [\s-]*(?P<unit>{_TIME_UNIT}) )?
    (?: (?P<up>\s*\+|\s+(?:and|or)\s+(?:over|above|older|more|up)\b|\s+onwards?\b)
      | (?P<down>\s+(?:and|or)\s+(?:under|below|younger|less)\b)
    )?
    (?: [\s-]*(?P<unit_after>{_TIME_UNIT}) )?
    """,
    re.IGNORECASE | re.VERBOSE,
)
# "per person", "per 1,000 live births", "for every hundred people". A figure is a year's unless
# it says otherwise, so "per year" narrows nothing, and "per cent" is a unit.
_PER: Final = re.compile(
    rf"\b(?:per|for\s+(?:every|each))\s+(?!cent\b|year\b|annum\b)"
    rf"(?:(?P<number>{_NUMBER}|{'|'.join(WORD_LISTS.number_scales)})\b\s*)?"
    r"(?P<of>(?:(?:live|square|cubic)\s+)?[^\W\d_]+)?",
    re.IGNORECASE,
)
_SHARE_WORD: Final = "|".join(sorted(WORD_LISTS.share_words))
# "as a share of GDP", "% of exports". Where more than one word follows, only a reader can tell
# which of them the share is of, so `whole` needs a single word or a name with known initials.
_SHARE: Final = re.compile(
    rf"""
    (?: \bas \s+ (?:an?\s+)? (?P<named>{_SHARE_WORD})
      | (?:\bas \s+ an? \s+)? (?P<sign>%|\bper\s?cent)
    ) \s+ of \b
    (?P<whole>
      \s+ (?:(?:the|total|all)\s+)*
      (?:{"|".join(name.replace(" ", r"\s+") for name in WORD_LISTS.short_forms)}|[^\W\d_]+)
      (?=\s*(?:$|[,;:.?!)]))
    )?
    """,
    re.IGNORECASE | re.VERBOSE,
)
# The ways a name says it is a share: "Percentage of women who ...", "(% of GDP)", "to GDP (%)".
_NAMED_SHARE: Final = re.compile(
    rf"(?:\b(?:{_SHARE_WORD}|per\s?cent)|%)\s+of\b(?P<of>[^(),;:]+)"
    r"|\bto\s+(?P<to>[^\W\d_]+)\s+\(%\)",
    re.IGNORECASE,
)
_IN_A_YEAR: Final = {"y": 1, "m": 12, "w": 52, "d": 365}
"""How many of a unit of time make a year, by its first letter."""
_YEAR: Final = re.compile(r"(?:19|20)\d\d")
# "old" is a group of people only beside one: "old people", but "old francs" and "how old".
_WORD: Final = re.compile(
    r"\b(?!old\b(?!\s+(?:people|persons?|women|men|age)\b))[^\W\d_]+", re.IGNORECASE
)


@dataclass(frozen=True, slots=True)
class _Narrowing:
    """Some words of a text, and what they hold a measure to."""

    start: int
    end: int
    meaning: _Meaning


@dataclass(frozen=True, slots=True)
class _Amount:
    """A number, or a range between two. Below or above a number the range has no other end,
    and one from zero has no lower end.
    An age in months, weeks or days is in years."""

    least: float
    most: float


@dataclass(frozen=True, slots=True)
class _Rate:
    number: float | None
    of: str | None
    """What the figure is for each of, or `None` when only a number is said."""


@dataclass(frozen=True, slots=True)
class _Share:
    of: tuple[str, ...]
    """The words that say what it is a share of. A phrase's run on to its end."""


type _Meaning = str | _Amount | _Rate | _Share


def qualifiers_of(phrase: str, *, name: str, kind: Kind) -> tuple[str, ...]:
    """The words of `phrase` that narrow a measure, as written and in order, without those the
    measure's `name` says too.

    They are groups of people, stages of life, ages and other numbers that are not years, "net"
    and "gross", "per" with what follows it, and a share with what it is of. For a `flow` they
    are also the words for a form of money, such as "loans".

    A share of more than one word is returned as "share", "%" or the like alone, because where
    those words end cannot be told."""
    concepts = dict(WORD_LISTS.groups) | dict(WORD_LISTS.life_stages) | dict(WORD_LISTS.balances)
    if kind == "flow":
        concepts |= WORD_LISTS.money_forms
    said: list[_Meaning] = [found.meaning for found in _narrowings(name, concepts)]
    said += [_Share(_whole(match["of"] or match["to"])) for match in _NAMED_SHARE.finditer(name)]
    found: list[_Narrowing] = []
    for narrowing in (*_shares(phrase), *_narrowings(phrase, concepts)):
        # A word belongs to one of them: "per 100 people" says no number of its own.
        if all(narrowing.end <= other.start or other.end <= narrowing.start for other in found):
            found.append(narrowing)
    asked = [
        phrase[narrowing.start : narrowing.end].strip()
        for narrowing in sorted(found, key=lambda narrowing: narrowing.start)
        if not any(_says(meaning, narrowing.meaning) for meaning in said)
    ]
    return tuple(dict.fromkeys(asked))


def is_of_other_ages(phrase: str, *, name: str) -> bool:
    """Whether `phrase` asks for a range of ages or other numbers that no range in `name`
    reaches into: "over 64" and "Population Aged 60 to 64"."""
    named = _ranges(name)
    return bool(named) and any(
        all(max(asked.least, said.least) >= min(asked.most, said.most) for said in named)
        for asked in _ranges(phrase)
    )


def _ranges(text: str) -> list[_Amount]:
    amounts = (found.meaning for found in _amounts(text))
    return [each for each in amounts if isinstance(each, _Amount) and each.least < each.most]


def _says(said: _Meaning, asked: _Meaning) -> bool:
    """Whether a name that says `said` says `asked` too."""
    match said, asked:
        case _Rate(), _Rate(of=None):
            return said.number == asked.number
        case _Share(), _Share():
            return bool(said.of) and asked.of[: len(said.of)] == said.of
        case _:
            return said == asked


def _narrowings(text: str, concepts: Mapping[str, frozenset[str]]) -> list[_Narrowing]:
    """Everything in `text` that narrows a measure. Two of them can share a word."""
    return [*_rates(text), *_amounts(text), *_concepts(text, concepts)]


def _shares(phrase: str) -> Iterator[_Narrowing]:
    for match in _SHARE.finditer(phrase):
        meaning = _Share(_whole(phrase[match.start("whole") if match["whole"] else match.end() :]))
        if match["whole"]:
            yield _Narrowing(match.start(), match.end(), meaning)
        else:
            word = "named" if match["named"] else "sign"
            yield _Narrowing(match.start(word), match.end(word), meaning)


def _whole(text: str) -> tuple[str, ...]:
    """The words of `text`, what a share is of, in one form for a name and a phrase."""
    text = text.lower()
    for name, initials in WORD_LISTS.short_forms.items():
        text = text.replace(name, initials)
    words = words_of(text)
    while words and words[0] in ("the", "total", "all"):
        del words[0]
    return tuple(
        "person" if w in WORD_LISTS.each_person_words else w.removesuffix("s") for w in words
    )


def _rates(text: str) -> Iterator[_Narrowing]:
    for match in _PER.finditer(text):
        number = _value(match["number"]) if match["number"] else None
        of = " ".join(match["of"].lower().split()) if match["of"] else None
        if of is not None:
            of = "person" if of in WORD_LISTS.each_person_words else of.removesuffix("s")
        yield _Narrowing(match.start(), match.end(), _Rate(number, of))


def _amounts(text: str) -> Iterator[_Narrowing]:
    for match in _AMOUNT.finditer(text):
        numbers = [number for number in (match["first"], match["last"]) if number]
        if all(_YEAR.fullmatch(number) for number in numbers):
            continue
        unit = match["unit"] or match["unit_after"] or "years"
        ends = [_value(number) / _IN_A_YEAR[unit[0].lower()] for number in numbers]
        amount = _Amount(
            -math.inf if match["below"] or match["down"] or min(ends) == 0 else min(ends),
            math.inf if match["above"] or match["up"] else max(ends),
        )
        yield _Narrowing(match.start(), match.end(), amount)


def _concepts(text: str, concepts: Mapping[str, frozenset[str]]) -> Iterator[_Narrowing]:
    concept_of = {word: concept for concept, words in concepts.items() for word in words}
    for match in _WORD.finditer(text):
        concept = concept_of.get(match[0].lower())
        if concept is not None:
            yield _Narrowing(match.start(), match.end(), concept)


def _value(number: str) -> float:
    word = number.lower().replace(",", "")
    return float((WORD_LISTS.number_words | WORD_LISTS.number_scales).get(word, word))
