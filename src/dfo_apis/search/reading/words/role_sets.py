"""The words that ask for the places on the giving side: "each donor's GDP", "GDP of the donors".

Any word for givers asks for them, and an answer whose data does not mark them says so. Closed forms
such as "each donor" or "by creditor" ask for a figure per giver, where an answer over every place
would mislead (`asks_for_each`).
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Literal, NamedTuple

from dfo_apis.search.reading.words.function_words import FUNCTION_WORDS
from dfo_apis.search.reading.words.role_text import fold_word
from dfo_data_tools.indexes.code_index.tokens import tokenize
from dfo_data_tools.platform.vocabulary.whole_sets import PLACE_NOUNS, class_noun_axis

type GivingRole = Literal["donor", "provider", "creditor", "lender", "origin"]
"""Role words for places that give or lend, which a series may not mark."""

type Receiver = Literal["recipient", "country"]
"""`country` names recipients only where the part opens that side or the data's places receive."""

REFUSING_ROLES: frozenset[GivingRole] = frozenset({"donor", "creditor"})
_FORMS: dict[GivingRole, tuple[tuple[str, str], ...]] = {
    "donor": (
        ("donor", "donors"),
        ("donante", "donantes"), ("donador", "donadores"),
        ("donateur", "donateurs"), ("donneur", "donneurs"), ("bailleur", "bailleurs"),
        ("doador", "doadores"),
        ("Geber", "Geber"), ("Geberland", "Geberländer"), ("Spender", "Spender"),
        ("mfadhili", "wafadhili"),
    ),
    "provider": (("provider", "providers"),),
    "creditor": (
        ("creditor", "creditors"),
        ("acreedor", "acreedores"), ("créancier", "créanciers"), ("credor", "credores"),
        ("Gläubiger", "Gläubiger"),
        ("mdai", "wadai"),
    ),
    "lender": (("lender", "lenders"),),
}  # fmt: skip
_SINGULAR = {fold_word(one): role for role, forms in _FORMS.items() for one, _ in forms}
_PLURAL = {fold_word(many): role for role, forms in _FORMS.items() for _, many in forms}

_EACH = frozenset({"each", "every", "cada", "chaque", "jeder", "jedes", "jedem", "jeden"})
_BY = frozenset({"by", "nach"})
_NOT = "not"
# Also rate words ("donations per donor"), so the next word needs a noun for places.
_PER = frozenset({"per", "pro", "por", "par"})
_OF = frozenset({"of", "for", "in", "de", "des", "dos", "pour", "para", "en", "dans", "em", "von"})
_THE = frozenset({"the", "los", "les", "os"})
_SIDE = frozenset({"to", "from", "by"})
# After one of these, "by donors" says who gave; after a verb missing here, the donors are listed.
_GAVE = frozenset(
    {
        "given", "provided", "disbursed", "committed", "funded", "financed", "granted", "lent",
        "loaned", "owed", "held", "paid", "spent", "sent", "donated", "contributed", "pledged",
        "delivered", "extended", "supplied", "offered", "allocated",
    }
)  # fmt: skip
# After one of these, "by countries" names who received.
_TOOK = frozenset({"received", "obtained", "borrowed", "raised", "used", "absorbed"})
_LISTING = _BY | _PER | {"across"}
_BEFORE_GIVERS = _LISTING | _OF | _THE | _SIDE | _EACH | {"all"}
_AND = frozenset({"and", "or", "&", "/", ",", "y", "e", "et", "und"})
_LEADING_PLACE_NOUNS = frozenset({"país", "países", "pays"})
_WORLDWIDE = "worldwide"
_APOSTROPHES = frozenset({"'", "\u2019"})
# Words that may precede a possessive; any other narrows or excludes the set.
_LEADERS = (FUNCTION_WORDS | _AND | {"show", "list", "compare", "give", "plot", "rank"}) - {"than"}
# Words that may follow a whole noun phrase; any other makes a compound or narrows it.
_FOLLOWERS = (
    FUNCTION_WORDS
    | _AND
    | _BY
    | _PER
    | {"during", "until", "please", "sorted", "ranked", "en", "em", "dans"}
) - {"of"}
# Singular nouns that can also mean no place ("size of the economy").
_DOUBTFUL_NOUNS = frozenset({"economy", "place"})
_PICKS = _EACH | _BY | _PER | {"any", "which"}


@dataclass(frozen=True, slots=True)
class _Phrase:
    role: GivingRole
    singular: bool
    plural: bool
    placed: bool
    possessive: bool
    whole: bool
    end: int


class MeasurePlace(NamedTuple):
    """`own` is the first word after the previous measure."""

    start: int
    end: int
    own: int = 0


def givers_noun(role: GivingRole) -> str:
    return "places of origin" if role == "origin" else f"{role}s"


def measure_places(query: str, measures: Sequence[str]) -> list[MeasurePlace | None]:
    """Longer measures claim first, and no word serves two."""
    words = _words(query)
    places: list[MeasurePlace | None] = [None] * len(measures)
    taken: set[int] = set()
    parts = [_words(measure) for measure in measures]
    for i in sorted(range(len(parts)), key=lambda i: -len(parts[i])):
        for at in range(len(words)):
            span = range(at, at + len(parts[i]))
            if span and _stands(words, parts[i], at) and taken.isdisjoint(span):
                places[i] = MeasurePlace(at, span.stop)
                taken.update(span)
                break
    ends = [place.end for place in places if place is not None]
    return [
        place and place._replace(own=max((end for end in ends if end <= place.start), default=0))
        for place in places
    ]


def giver_word(query: str, *, after: MeasurePlace | None = None) -> GivingRole | None:
    """The first after the measure, else the last before it."""
    words = _words(query)
    found = {i: role for i, word in enumerate(words) if (role := _role_of(word)) is not None}
    if not found:
        return None
    at = after.start if after is not None else 0
    return found[min((i for i in found if i >= at), default=max(found))]


def asks_for_givers(phrase: str) -> bool:
    """So "of every donor" is a phrase of givers, while "bilateral donors" stays in the measure."""
    words = _words(phrase)
    if words and words[0] in _PER and names_givers(" ".join(words[1:])):
        return True
    return any(_asks(words, i, found) for i, found in _phrases(words))


def names_givers(phrase: str) -> bool:
    words = [word for word in _words(phrase) if word not in _THE]
    return any(i == 0 and found.end == len(words) for i, found in _phrases(words))


def asks_for_all(phrase: str) -> bool:
    """ "all donors" is answered by the total as well as a list; "every donor" asks for the list
    alone.
    """
    words = _words(phrase)
    return any(_is_all(words, i, found) for i, found in _phrases(words))


def asks_for_each(query: str, *, phrase: str | None = None) -> bool:
    """Whether a figure per giver is asked. Forms that differ between occurrences ask for none."""
    words = _words(query)
    each = {
        i: found.role in REFUSING_ROLES and not _on_a_side(words, i, found)
        for i, found in _phrases(words)
        if _asks(words, i, found)
    }
    if phrase is not None:
        part = _words(phrase)
        starts = [at for at in range(len(words)) if _stands(words, part, at)]
        each = {i: ask for i, ask in each.items() if any(i - len(part) < at <= i for at in starts)}
        if not each:
            return asks_for_each(phrase)
    return bool(each) and all(each.values())


def lists_givers(query: str, *, place: MeasurePlace | None, lone: bool) -> bool:
    """Whether the part should list the givers: a closed form, or a giver word after "by", "per" or
    "across". Where one amount is asked, such words only say who gave it.
    """
    words = _words(query)
    for i, found in _phrases(words):
        if _asks(words, i, found):
            lists = not _on_a_side(words, i, found)
        else:
            article = found.plural and i > 0 and words[i - 1] in _THE
            at = _opener_at(words, i - article)
            lists = at >= 0 and words[at] in _LISTING
            if lists and found.plural and _one_amount(words, i, place):
                lists = words[at] != "across" and not _did(words, at, _GAVE)
        if lists and (lone or _is_beside(words, i, place)):
            return True
    return False


def listed_receiver(
    query: str, *, place: MeasurePlace | None, lone: bool, by_only: bool = False
) -> Receiver | None:
    """What the part asks receiver by receiver in. "To all recipients" asks for the total, and a
    plural after a verb of giving or receiving says who did it.
    """
    words = _words(query)
    listed: Receiver | None = None
    for i, word in enumerate(words):
        axis = class_noun_axis(word.removesuffix("'s"))
        if axis not in ("destination", "place"):
            continue
        # The place noun says whether the phrase is plural.
        last = i + (axis == "destination" and not PLACE_NOUNS.isdisjoint(words[i + 1 : i + 2]))
        plural = words[last].endswith("s")
        at = _opener_at(words, i)
        if at < 0 or words[at] not in (_BY | _PER if by_only else _BY | _PER | _EACH):
            continue
        if plural and (_did(words, at, _GAVE) or _did(words, at, _TOOK)):
            continue
        if words[last + 1 : last + 2] == ["of"] or not (lone or _is_beside(words, i, place)):
            continue
        if axis == "destination":
            return "recipient"
        listed = "country"
    return listed


def _one_amount(words: list[str], i: int, place: MeasurePlace | None) -> bool:
    """ "Total" counts only in the part's words: "share of total GNI" says nothing of the amount."""
    own = words[place.own : place.end] if place is not None else words[:i]
    return "total" in own or any(_stands(own, ["how", "much"], at) for at in range(len(own)))


def _did(words: list[str], by: int, verbs: frozenset[str]) -> bool:
    at = by - 2 if by > 1 and words[by - 1].endswith("ly") else by - 1
    return at >= 0 and words[at] in verbs


def _is_beside(words: list[str], i: int, place: MeasurePlace | None) -> bool:
    return (
        place is not None
        and place.start < i
        and all(word in _BEFORE_GIVERS for word in words[place.end : i])
    )


def names_every_place(query: str) -> bool:
    """Whether places are named as a class beside the role word; a noun in the givers' phrase does
    not.
    """
    words = _words(query)
    givers = {at for i, phrase in _phrases(words) for at in range(i, phrase.end)}
    return any(i not in givers and _names_places(words, i) for i in range(len(words)))


def _names_places(words: list[str], i: int) -> bool:
    word = words[i]
    if word in _DOUBTFUL_NOUNS or class_noun_axis(word) == "destination":
        picked = i > 0 and words[i - 1] in _PICKS
        return picked or _all_before(words, i) is not None or _list_opener(words, i) in _BY
    return word == _WORLDWIDE or word in PLACE_NOUNS | _LEADING_PLACE_NOUNS


def _stands(words: list[str], part: list[str], at: int) -> bool:
    return words[at : at + len(part)] == part


def _role_of(word: str) -> GivingRole | None:
    folded = fold_word(word.removesuffix("'s"))
    return _SINGULAR.get(folded) or _PLURAL.get(folded)


def _list_opener(words: list[str], i: int) -> str | None:
    at = _opener_at(words, i)
    return words[at] if at >= 0 else None


def _opener_at(words: list[str], i: int) -> int:
    """-1 where the list opens `words`, and for "not by donor"."""
    at = i - 1
    while at > 1 and words[at] in _AND:
        at -= 2
    negated = at > 0 and words[at] in _BY | _PER and words[at - 1] == _NOT
    return -1 if negated else at


def _words(text: str) -> list[str]:
    return [token.text.casefold() for token in tokenize(text)]


def _phrases(words: list[str]) -> Iterator[tuple[int, _Phrase]]:
    return ((i, found) for i in range(len(words)) if (found := _phrase(words, i)) is not None)


def _all_before(words: list[str], i: int) -> int | None:
    at = i - 2 if i > 1 and words[i - 1] in _THE else i - 1
    return at if at >= 0 and words[at] == "all" else None


def _is_all(words: list[str], i: int, phrase: _Phrase) -> bool:
    asked = _all_before(words, i) is not None
    return asked and phrase.plural and (phrase.possessive or phrase.whole)


def _on_a_side(words: list[str], i: int, phrase: _Phrase) -> bool:
    at = _all_before(words, i)
    if at is None or at == 0 or words[at - 1] not in _SIDE:
        return False
    return _is_all(words, i, phrase) and not phrase.possessive


def _asks(words: list[str], i: int, phrase: _Phrase) -> bool:
    before = words[i - 1] if i else None
    if before in _EACH:
        return phrase.singular and (phrase.possessive or phrase.whole)
    if _all_before(words, i) is not None:
        return _is_all(words, i, phrase)
    if phrase.possessive:
        return phrase.plural and (before is None or before in _LEADERS or not before.isalnum())
    if not phrase.whole:
        return False
    if phrase.plural and phrase.placed:
        return (words[i - 2] if i > 1 and before in _THE else before) in _OF
    by = _list_opener(words, i)
    return phrase.singular and (by in _BY or (by in _PER and phrase.placed))


def _phrase(words: list[str], i: int) -> _Phrase | None:
    placed = words[i] in _LEADING_PLACE_NOUNS
    end = i + placed
    if end == len(words):
        return None
    word = words[end].removesuffix("'s")
    folded = fold_word(word)
    role = _role_of(word)
    if role is None:
        return None
    singular, plural, possessive = folded in _SINGULAR, folded in _PLURAL, word != words[end]
    end += 1
    if end < len(words) and (place := words[end].removesuffix("'s")) in PLACE_NOUNS:
        plural = place.endswith("s")
        singular, placed, possessive = not plural, True, place != words[end]
        end += 1
    after = words[end] if end < len(words) else None
    owned = after in _APOSTROPHES and end + 1 < len(words) and words[end + 1] in PLACE_NOUNS
    return _Phrase(
        role=role,
        singular=singular,
        plural=plural,
        placed=placed,
        possessive=possessive or (plural and after in _APOSTROPHES),
        whole=after is None or after in _FOLLOWERS or not (after[0].isalpha() or after == "-"),
        end=end + 2 if owned else end,
    )
