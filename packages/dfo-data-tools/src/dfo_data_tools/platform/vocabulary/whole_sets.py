"""The texts that name a whole set of places in place of one: "all countries", "every donor".

Search reads such a text as an open scope where the parser posts it as an entity, and words
the refusal of one a caller posts, so both read it here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from dfo_data_tools.platform.vocabulary.roles import (
    ROLE_PREPOSITIONS,
    RoleAxis,
    role_axis_for_text,
)

# Words that ask for each member of a set.
QUANTIFIERS: frozenset[str] = frozenset({"all", "every", "each", "any"})
# Words between a quantifier and its noun: "all of the providers".
_FILLERS: frozenset[str] = frozenset({"the", "of"})
# Words that narrow a set to some of its members: "all countries in Africa".
_NARROWING_PREPOSITIONS: frozenset[str] = ROLE_PREPOSITIONS | {"in", "within", "outside", "at"}
# The nouns that name places as a class.
PLACE_NOUNS: frozenset[str] = frozenset(
    {"country", "countries", "nation", "nations", "economy", "economies", "place", "places"}
)

# Role words that also name other things: "SDG target 3", "data source".
_OTHER_SENSES: frozenset[str] = frozenset({"source", "target"})


@dataclass(frozen=True, slots=True)
class WholeSet:
    """A set of places a text names. ``role`` is the role word among its words, singular
    ("provider" for "all providers"), the `ParsedPart.open_roles` value that asks for every
    member of the role. ``narrowed`` is whether another word keeps some of the members only
    ("all low income countries"). ``bare`` is whether no quantifier opens it ("countries")."""

    role: str | None = None
    narrowed: bool = False
    bare: bool = False


def whole_set(text: str) -> WholeSet | None:
    """The set of places entity text ``text`` names, or None where it names none.

    A quantifier opens one ("all countries", "every provider", "all of the recipients"),
    and nouns for places as a class or for a role are one alone ("countries", "donor
    countries"). A text that narrows the set with a preposition ("all countries in Africa")
    names none.
    """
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
    """The axis whose places the noun `word` names as a class: "recipients" the destination,
    "countries" the place. None for any other word, among them the prepositions that state a
    direction and the words with another sense (`_OTHER_SENSES`)."""
    if word.casefold() in PLACE_NOUNS:
        return "place"
    role = _role_word(word.casefold())
    return None if role in ROLE_PREPOSITIONS | _OTHER_SENSES else role_axis_for_text(role)


def _role_word(word: str) -> str | None:
    """`word` or its singular where it names a flow axis (`role_axis_for_text`)."""
    return next((w for w in (word, word.removesuffix("s")) if role_axis_for_text(w)), None)
