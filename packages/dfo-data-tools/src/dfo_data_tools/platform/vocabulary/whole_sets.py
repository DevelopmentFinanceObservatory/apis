"""Texts that name a whole set of places, such as "all countries", which Search reads as an open
scope.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from dfo_data_tools.platform.vocabulary.roles import (
    ROLE_PREPOSITIONS,
    RoleAxis,
    role_axis_for_text,
)

QUANTIFIERS: frozenset[str] = frozenset({"all", "every", "each", "any"})
_FILLERS: frozenset[str] = frozenset({"the", "of"})
_NARROWING_PREPOSITIONS: frozenset[str] = ROLE_PREPOSITIONS | {"in", "within", "outside", "at"}
PLACE_NOUNS: frozenset[str] = frozenset(
    {"country", "countries", "nation", "nations", "economy", "economies", "place", "places"}
)

_OTHER_SENSES: frozenset[str] = frozenset({"source", "target"})


@dataclass(frozen=True, slots=True)
class WholeSet:
    """`role` is the singular role word, as in `ParsedPart.open_roles`. `bare` means no quantifier
    opens it.
    """

    role: str | None = None
    narrowed: bool = False
    bare: bool = False


def whole_set(text: str) -> WholeSet | None:
    """A text narrowed by a preposition, such as "all countries in Africa", names none."""
    words = [stripped for word in text.casefold().split() if (stripped := word.strip(".,;:!?\"'"))]
    if words and words[0] == "the":
        words = words[1:]
    if not words:
        return None
    if words[0] not in QUANTIFIERS:
        roles = [_role_word(word) for word in words if word not in PLACE_NOUNS]
        if None in roles or not _NARROWING_PREPOSITIONS.isdisjoint(words):
            return None
        return WholeSet(role=next(iter(roles), None), bare=True)
    nouns = [word for word in words[1:] if word not in _FILLERS]
    if len(words) < 2 or not _NARROWING_PREPOSITIONS.isdisjoint(nouns):
        return None
    roles = [_role_word(word) for word in nouns if word not in PLACE_NOUNS]
    return WholeSet(role=next(filter(None, roles), None), narrowed=None in roles)


def class_noun_axis(word: str) -> RoleAxis | Literal["place"] | None:
    """`None` for other words, including direction prepositions and `_OTHER_SENSES`."""
    if word.casefold() in PLACE_NOUNS:
        return "place"
    role = _role_word(word.casefold())
    return None if role in ROLE_PREPOSITIONS | _OTHER_SENSES else role_axis_for_text(role)


def _role_word(word: str) -> str | None:
    return next((w for w in (word, word.removesuffix("s")) if role_axis_for_text(w)), None)
