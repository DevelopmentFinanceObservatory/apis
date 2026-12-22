"""The role word a question asks for the places on the giving side by: "each donor's GDP",
"debt by creditor".

The word names those places in four closed forms, where <role> is "donor", "creditor" or one of
their forms in the other languages the parser serves (`_FORMS`):

- `each|every <role>` and `all <role>s`: "GDP of each donor", "every donor's GDP";
- `<role>s' M`: "donors' GDP";
- `of|for|in <role> countries`: "GDP of donor countries";
- `by <role>`, alone or in a list, and `per <role> country`: "GDP by year and donor".

Every form takes a noun for places after the word ("each donor country"). A role word in any
other place ("bilateral donors' GDP", "GDP by donor type", "Donors Forum") asks for none.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal

from dfo_apis.search.reading.words.function_words import FUNCTION_WORDS
from dfo_apis.search.reading.words.role_text import fold_word
from dfo_data_tools.indexes.code_index.tokens import tokenize
from dfo_data_tools.platform.vocabulary.whole_sets import PLACE_NOUNS

type GivingRole = Literal["donor", "creditor"]
"""A role word whose places give or lend, which a series can hold with no mark of them. Every
place of a series of inflows or debt receives, so a word for that side asks for no mark."""

GIVING_ROLES: tuple[GivingRole, ...] = ("donor", "creditor")

# Each role's words, singular and plural.
_FORMS: dict[GivingRole, tuple[tuple[str, str], ...]] = {
    "donor": (
        ("donor", "donors"),
        ("donante", "donantes"), ("donador", "donadores"),
        ("donateur", "donateurs"), ("donneur", "donneurs"), ("bailleur", "bailleurs"),
        ("doador", "doadores"),
        ("Geber", "Geber"), ("Geberland", "Geberländer"), ("Spender", "Spender"),
        ("mfadhili", "wafadhili"),
    ),
    "creditor": (
        ("creditor", "creditors"),
        ("acreedor", "acreedores"), ("créancier", "créanciers"), ("credor", "credores"),
        ("Gläubiger", "Gläubiger"),
        ("mdai", "wadai"),
    ),
}  # fmt: skip
_SINGULAR = {fold_word(one): role for role, forms in _FORMS.items() for one, _ in forms}
_PLURAL = {fold_word(many): role for role, forms in _FORMS.items() for _, many in forms}

_EACH = frozenset({"each", "every", "cada", "chaque", "jeder", "jedes", "jedem", "jeden"})
_BY = frozenset({"by", "nach"})
# These also state a rate over people ("blood donations per donor"), so the word after them
# needs a noun for places.
_PER = frozenset({"per", "pro", "por", "par"})
_OF = frozenset({"of", "for", "in", "de", "des", "dos", "pour", "para", "en", "dans", "em", "von"})
_THE = frozenset({"the", "los", "les", "os"})
_SIDE = frozenset({"to", "from", "by"})
_ALL = frozenset({"all", "any", "todos", "todas", "tous", "toutes", "alle"})
_AND = frozenset({"and", "or", "&", "/", ",", "y", "e", "et", "und"})
_LEADING_PLACE_NOUNS = frozenset({"país", "países", "pays"})
_APOSTROPHES = frozenset({"'", "\u2019"})
# The words that can stand before a possessive. Another narrows the set ("bilateral donors'
# GDP") or leaves it out ("excluding donors' GDP").
_LEADERS = (FUNCTION_WORDS | _AND | {"show", "list", "compare", "give", "plot", "rank"}) - {"than"}
# The words that can follow a whole noun phrase. Another makes a compound of it ("by donor
# type"), and "of" narrows it ("all creditors of Ghana").
_FOLLOWERS = (
    FUNCTION_WORDS
    | _AND
    | _BY
    | _PER
    | {"during", "until", "please", "sorted", "ranked", "en", "em", "dans"}
) - {"of"}


@dataclass(frozen=True, slots=True)
class _Phrase:
    """A role word and the noun for places beside it. `placed` is whether it has one, `whole`
    whether no word after it makes a compound of it."""

    role: GivingRole
    singular: bool
    plural: bool
    placed: bool
    possessive: bool
    whole: bool


def giving_role(query: str) -> GivingRole | None:
    """The first role word `query` asks for places by in a closed form."""
    words = _words(query)
    return next((phrase.role for i, phrase in _phrases(words) if _asks(words, i, phrase)), None)


def asks_for_all(phrase: str) -> bool:
    """Whether `phrase` names donors or creditors as `all <role>s` ("from all donors", "of all
    creditors"), which the total over them answers as a list of them does. "Of every donor"
    asks for the list alone."""
    words = _words(phrase)
    return any(_is_all(words, i, found) for i, found in _phrases(words))


def names_givers_as_one(query: str) -> bool:
    """Whether every closed form in `query` is `all <role>s` after the word for their side
    ("from all donors", "owed to all creditors"), which the total over them answers. "GDP of
    all donors" asks for a figure of each."""
    words = _words(query)
    asked = [(i, phrase) for i, phrase in _phrases(words) if _asks(words, i, phrase)]
    return bool(asked) and all(
        _is_all(words, i, phrase) and not phrase.possessive and i > 1 and words[i - 2] in _SIDE
        for i, phrase in asked
    )


def names_every_place(query: str) -> bool:
    """Whether `query` names every place beside the role word: "of all countries", "in every
    country", "by country". "Every donor country" names the donors alone."""
    words = _words(query)
    return any(
        word in PLACE_NOUNS | _LEADING_PLACE_NOUNS
        and _phrase(words, i) is None
        and _quantifier(words, i) in _EACH | _ALL | _BY | _PER
        for i, word in enumerate(words)
    )


def _quantifier(words: list[str], i: int) -> str | None:
    """The word before token `i` of `words`, less an article: "all" in "all the countries"."""
    at = i - 1
    if at > 0 and words[at] in _THE:
        at -= 1
    return words[at] if at >= 0 else None


def _words(text: str) -> list[str]:
    return [token.text.casefold() for token in tokenize(text)]


def _phrases(words: list[str]) -> Iterator[tuple[int, _Phrase]]:
    return ((i, found) for i in range(len(words)) if (found := _phrase(words, i)) is not None)


def _is_all(words: list[str], i: int, phrase: _Phrase) -> bool:
    before = words[i - 1] if i else None
    return before == "all" and phrase.plural and (phrase.possessive or phrase.whole)


def _asks(words: list[str], i: int, phrase: _Phrase) -> bool:
    """Whether `phrase`, at token `i` of `words`, stands in one of the closed forms."""
    before = words[i - 1] if i else None
    if before in _EACH:
        return phrase.singular and (phrase.possessive or phrase.whole)
    if before == "all":
        return _is_all(words, i, phrase)
    if phrase.possessive:
        return phrase.plural and (before is None or before in _LEADERS or not before.isalnum())
    if not phrase.whole:
        return False
    if phrase.plural and phrase.placed:
        return (words[i - 2] if i > 1 and before in _THE else before) in _OF
    # Back over the list the word can stand in, each item before it one word: "by year and".
    at = i - 1
    while at > 1 and words[at] in _AND:
        at -= 2
    by = words[at] if at >= 0 else None
    return phrase.singular and (by in _BY or (by in _PER and phrase.placed))


def _phrase(words: list[str], i: int) -> _Phrase | None:
    """The role word at token `i` of `words`, with the noun for places before or after it."""
    placed = words[i] in _LEADING_PLACE_NOUNS
    end = i + placed
    if end == len(words):
        return None
    word = words[end].removesuffix("'s")
    folded = fold_word(word)
    role = _SINGULAR.get(folded) or _PLURAL.get(folded)
    if role is None:
        return None
    singular, plural, possessive = folded in _SINGULAR, folded in _PLURAL, word != words[end]
    end += 1
    if end < len(words) and (place := words[end].removesuffix("'s")) in PLACE_NOUNS:
        plural = place.endswith("s")
        singular, placed, possessive = not plural, True, place != words[end]
        end += 1
    after = words[end] if end < len(words) else None
    return _Phrase(
        role=role,
        singular=singular,
        plural=plural,
        placed=placed,
        possessive=possessive or (plural and after in _APOSTROPHES),
        whole=after is None or after in _FOLLOWERS or not (after[0].isalpha() or after == "-"),
    )
