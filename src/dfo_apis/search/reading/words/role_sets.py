"""The sets of places a question breaks a measure down over by a role word: "each donor's
GDP", "population by recipient".

A role word names such a set in six closed forms, for one of the measures the question asks:

- `each|every|all <role>('s) M`: "every donor's GDP";
- `<role>s' M`: "recipients' population";
- `M of|for each|every|all <role>`: "GDP of each donor country";
- `M of|for|in <role> countries`: "GDP of donor nations";
- `M by|per <role>`, alone or in a list: "population by year and recipient";
- `top N <role>s by M`: "top 10 donors by GDP".

A role word in any other place ("do lenders charge", "excluding donors", "Donors Forum")
names none. Neither does one whose measure the words around it leave open, since a note on a
part that did not ask for the set is false.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass

from dfo_apis.search.reading.words.function_words import FLOW_VERBS, FUNCTION_WORDS
from dfo_apis.search.reading.words.role_text import FOREIGN_PARTY_FORMS, fold_word
from dfo_apis.search.reading.words.word_runs import folded_words, run_starts
from dfo_data_tools.indexes.code_index.tokens import tokenize
from dfo_data_tools.platform.vocabulary.roles import ROLE_TEXT_AXES, RoleAxis
from dfo_data_tools.platform.vocabulary.whole_sets import ENGLISH_PARTIES, PLACE_NOUNS


@dataclass(frozen=True, slots=True)
class RoleSet:
    """A set of places a question names by a role word: the word's plural (`noun`: "donors",
    "acreedores") and the flow `axis` it names."""

    noun: str
    axis: RoleAxis


@dataclass(frozen=True, slots=True)
class _Party:
    """The set a role word names, and whether the word is a singular or a plural form.
    "Empfänger" is both."""

    named: RoleSet
    singular: bool
    plural: bool


def _party_words() -> dict[str, _Party]:
    forms = [(noun, plural, ROLE_TEXT_AXES[noun]) for noun, plural in ENGLISH_PARTIES.items()]
    forms += [
        (singular, plural, axis)
        for axis, pairs in FOREIGN_PARTY_FORMS.items()
        for singular, plural in pairs
    ]
    return {
        fold_word(word): _Party(
            named=RoleSet(noun=plural, axis=axis),
            singular=fold_word(word) == fold_word(singular),
            plural=fold_word(word) == fold_word(plural),
        )
        for singular, plural, axis in forms
        for word in (singular, plural)
    }


_PARTY_WORDS = _party_words()

# The words of the forms, in the languages the parser serves.
_EACH = frozenset({"each", "every", "cada", "chaque", "jeder", "jedes", "jedem", "jeden"})
_ALL = frozenset({"all"})
_OF = frozenset({"of", "for", "de", "des", "dos", "pour", "para", "von", "für"})
_IN = frozenset({"in", "en", "dans", "em"})
_BY = frozenset({"by", "per", "por", "par", "nach", "pro"})
_AND = frozenset({"and", "or", "&", "/", ",", "y", "e", "et", "und"})
_LEADING_PLACE_NOUNS = frozenset({"país", "países", "pays"})
_THE = frozenset({"the", "los", "les", "os"})
_APOSTROPHES = frozenset({"'", "\u2019"})
_NUMBERS = frozenset({"three", "five", "ten", "twenty"})

# Role words that name people as often as places, so "per" before one is a rate: "average loan
# per borrower".
_PEOPLE = frozenset({"beneficiaries", "borrowers", "lenders"})
# The measures whose own places are the party: every place of a series of exports exports.
_OWN_MEASURES: Mapping[str, str] = {"exporters": "export", "importers": "import"}

# The words that can follow a whole noun phrase. Another word makes a compound of it ("by donor
# type", "by recipient region"), and "of" narrows it ("all recipients of IDA loans").
_FOLLOWERS = (
    FUNCTION_WORDS
    | _AND
    | _BY
    | {"during", "until", "please", "sorted", "ranked", "en", "depuis", "seit", "desde"}
) - {"of"}
# The words that can stand before a possessive with no quantifier. Another word narrows the set
# to some of its members ("bilateral donors' GDP") or leaves it out ("excluding donors' GDP").
_LEADERS = (FUNCTION_WORDS | _AND | {"show", "list", "compare", "give", "plot", "rank"}) - {"than"}
_NEGATORS = frozenset({"not", "no", "non", "excluding", "exclude", "except", "without", "than"})
# The words that can stand between a measure and a form after it beside the ones its part reads:
# "aid Kenya received by donor", "loans broken down by lender".
_BETWEEN = FUNCTION_WORDS | FLOW_VERBS | {"broken", "down", "split"}
# The words inside a measure that make a plain "donor countries" after it describe the measure's
# purpose: "aid for refugees in donor countries".
_PURPOSE = frozenset({"for", "to"})
# The most words a measure's name can leave between a possessive and itself: "total" in "every
# donor's total population".
_MOST_LEADING_WORDS = 2


@dataclass(frozen=True, slots=True)
class _Phrase:
    """A role word up to token `end`. `placed` is whether a noun for a place stands beside it:
    "donor countries"."""

    party: _Party
    singular: bool
    possessive: bool
    placed: bool
    end: int


@dataclass(frozen=True, slots=True)
class _Stated:
    """The sets one form names, and where its measure stands: from token `at` on, or before
    it where `before`. `loose` is whether a word can stand between the two; before the form,
    whether the words its part reads can."""

    sets: tuple[RoleSet, ...]
    at: int
    before: bool
    loose: bool = True


def role_sets(
    query: str, *, measures: Sequence[str], claimed: Sequence[Iterable[str]]
) -> list[tuple[RoleSet, ...]]:
    """The sets of places ``query`` breaks each of ``measures`` down over by a role word, one
    per flow axis, in the order it names them. ``claimed`` are the query's words each measure's
    part reads besides its measure, such as its places and years, which can stand between the
    measure and a form after it: "GDP of Kenya in 2020 by donor"."""
    return _Question(query).sets(measures, claimed)


class _Question:
    """A question's tokens, read for the forms a role word names a set in."""

    def __init__(self, query: str) -> None:
        self._tokens = tokenize(query)
        self._words = [token.text.casefold() for token in self._tokens]
        self._is_word = [token.kind == "word" for token in self._tokens]

    def sets(
        self, measures: Sequence[str], claimed: Sequence[Iterable[str]]
    ) -> list[tuple[RoleSet, ...]]:
        runs = [self._runs(measure) for measure in measures]
        read = [
            {word for text in texts for word in folded_words(text)} | _BETWEEN for texts in claimed
        ]
        found: list[dict[RoleAxis, RoleSet]] = [{} for _ in measures]
        for stated in self._stated():
            owners = (
                self._before(stated.at, runs, read if stated.loose else None)
                if stated.before
                else self._after(stated.at, runs, loose=stated.loose)
            )
            for i in owners:
                for named in stated.sets:
                    if not _is_measured(named, measures[i]):
                        found[i].setdefault(named.axis, named)
        return [tuple(sets.values()) for sets in found]

    def _word(self, i: int) -> str | None:
        return self._words[i] if 0 <= i < len(self._words) else None

    def _runs(self, measure: str) -> list[tuple[int, int]]:
        """Where the words of `measure` stand in the question, as token spans."""
        at = [i for i, is_word in enumerate(self._is_word) if is_word]
        run = folded_words(measure)
        starts = run_starts([self._words[i] for i in at], run)
        return [(at[start], at[start + len(run) - 1] + 1) for start in starts]

    # The forms

    def _stated(self) -> Iterator[_Stated]:
        for i, word in enumerate(self._words):
            if self._word(i - 1) in _NEGATORS or self._quoted(i):
                continue
            if word in _BY:
                yield _Stated(self._listed(i + 1, rate=word in {"per", "pro"}), at=i, before=True)
            elif word in _OF and (phrase := self._quantified(i + 1)):
                if self._ends(phrase):
                    yield _Stated((phrase.party.named,), at=i, before=True)
            elif word in _OF | _IN:
                if (phrase := self._placed(i + 1)) and self._ends(phrase):
                    yield _Stated((phrase.party.named,), at=i, before=True, loose=False)
            elif word == "top":
                yield from self._ranked(i)
            elif (phrase := self._quantified(i)) is not None:
                yield _Stated(
                    (phrase.party.named,), at=phrase.end, before=False, loose=phrase.possessive
                )
            elif (
                (i == 0 or self._word(i - 1) in _LEADERS or not self._is_word[i - 1])
                and (phrase := self._phrase(i))
                and phrase.possessive
                and not phrase.singular
            ):
                yield _Stated((phrase.party.named,), at=phrase.end, before=False)

    def _listed(self, i: int, *, rate: bool) -> tuple[RoleSet, ...]:
        """The sets among the items of the list from token `i`, whose items are joined by
        "and" or a comma, each with its own "by" or none. In a list that can be the divisor of
        a `rate`, a word for people names none (`_PEOPLE`)."""
        sets: list[RoleSet] = []
        while i < len(self._words):
            if self._word(i) in _BY | _EACH - {"each", "every"}:
                i += 1
            phrase = self._phrase(i)
            if phrase is not None and phrase.singular and self._ends(phrase):
                if phrase.placed or not rate or phrase.party.named.noun not in _PEOPLE:
                    sets.append(phrase.party.named)
                i = phrase.end
            else:
                # One word can be an item of another kind: "by year and recipient".
                i += 1
            if self._word(i) not in _AND:
                break
            i += 1
        return tuple(sets)

    def _quantified(self, i: int) -> _Phrase | None:
        """The phrase after "each", "every" or "all" at token `i`, in the number it takes."""
        word = self._word(i)
        if word not in _EACH | _ALL or (phrase := self._phrase(i + 1)) is None:
            return None
        return phrase if phrase.singular == (word in _EACH) else None

    def _placed(self, i: int) -> _Phrase | None:
        """The phrase at token `i` where it is a plural with a noun for places: "donor
        countries", with or without "the"."""
        phrase = self._phrase(i + 1 if self._word(i) in _THE else i)
        return phrase if phrase and phrase.placed and not phrase.singular else None

    def _ranked(self, i: int) -> Iterator[_Stated]:
        """ "top 10 donors by GDP", from the "top" at token `i`."""
        count = self._word(i + 1)
        start = i + 2 if count is not None and (count.isdigit() or count in _NUMBERS) else i + 1
        phrase = self._phrase(start)
        if phrase and not phrase.singular and self._word(phrase.end) == "by":
            yield _Stated((phrase.party.named,), at=phrase.end + 1, before=False)

    def _phrase(self, i: int) -> _Phrase | None:
        """The role word at token `i` with the noun for a place before or after it."""
        placed = self._word(i) in _LEADING_PLACE_NOUNS
        if placed:
            i += 1
        word = self._word(i)
        if word is None:
            return None
        bare = word.removesuffix("'s")
        party = _PARTY_WORDS.get(fold_word(bare))
        if party is None:
            return None
        singular, end = party.singular, i + 1
        place = (self._word(end) or "").removesuffix("'s")
        if bare == word and place in PLACE_NOUNS:
            singular, placed = not place.endswith("s"), True
            word, bare, end = self._words[end], place, end + 1
        possessive = word != bare
        if not possessive and not singular and self._word(end) in _APOSTROPHES:
            possessive, end = True, end + 1
        return _Phrase(
            party=party, singular=singular, possessive=possessive, placed=placed, end=end
        )

    def _ends(self, phrase: _Phrase) -> bool:
        """Whether `phrase` is a whole noun phrase, which the word after it joins no compound
        with (`_FOLLOWERS`)."""
        after = self._word(phrase.end)
        return not phrase.possessive and (
            after is None
            or after in _FOLLOWERS
            or after.isdigit()
            or (not self._is_word[phrase.end] and after != "-")
        )

    def _quoted(self, i: int) -> bool:
        """Whether token `i` stands inside double quotation marks, as a title does."""
        return sum(word in {'"', "\u201c", "\u201d"} for word in self._words[:i]) % 2 == 1

    # The measure a form belongs to

    def _after(
        self, at: int, runs: Sequence[Sequence[tuple[int, int]]], *, loose: bool
    ) -> set[int]:
        """The measures the phrase that ends at token `at` leads: the one that starts there,
        and each one joined to it that ends the clause ("every donor's GDP and population")."""
        room = _MOST_LEADING_WORDS if loose else 0
        spans = [
            (max(start, at), end, i)
            for i, spans in enumerate(runs)
            for start, end in spans
            if end > at and start <= at + room and all(self._plain(j) for j in range(at, start))
        ]
        if not spans:
            return set()
        first = min(start for start, _end, _i in spans)
        owners = {i for start, _end, i in spans if start == first}
        end = max(end for start, end, _i in spans if start == first)
        while self._word(end) in _AND:
            joined = [
                (stop, i)
                for i, spans_of in enumerate(runs)
                for start, stop in spans_of
                if start == end + 1
            ]
            if not joined:
                break
            end = max(stop for stop, _i in joined)
            if self._word(end) not in _AND and not self._clause_ends(end):
                break
            owners |= {i for _stop, i in joined}
        return owners

    def _before(
        self,
        at: int,
        runs: Sequence[Sequence[tuple[int, int]]],
        read: Sequence[set[str]] | None,
    ) -> set[int]:
        """The measures the phrase that starts at token `at` follows: the nearest one before
        it, where only words its part reads (`read`) stand between the two. With no `read`,
        only function words and years can, and the measure states no purpose (`_PURPOSE`)."""
        spans = [
            (min(end, at), i)
            for i, spans in enumerate(runs)
            for start, end in spans
            if start < at
            and (read is not None or _PURPOSE.isdisjoint(self._words[start : min(end, at)]))
        ]
        if not spans:
            return set()
        nearest = max(end for end, _i in spans)
        return {
            i
            for end, i in spans
            if end == nearest
            and all(
                self._plain(j)
                and (
                    self._words[j].isdigit()
                    or self._words[j] in (FUNCTION_WORDS if read is None else read[i])
                )
                for j in range(nearest, at)
            )
        }

    def _plain(self, i: int) -> bool:
        """Whether token `i` is a word that joins no clause."""
        return self._is_word[i] and self._words[i] not in _AND

    def _clause_ends(self, i: int) -> bool:
        """Whether nothing or only a year follows from token `i`: "in 2020"."""
        after = self._word(i)
        if after is None or not self._is_word[i] or after.isdigit():
            return True
        return after in {"in", "for", "since", "from"} and (self._word(i + 1) or "").isdigit()


def _is_measured(named: RoleSet, measure: str) -> bool:
    """Whether every place of `measure` is one of `named` (`_OWN_MEASURES`)."""
    own = _OWN_MEASURES.get(named.noun)
    return own is not None and any(word.startswith(own) for word in folded_words(measure))


def posted_role_sets(
    open_roles: Iterable[str], *, ranked: Iterable[tuple[str, str | None]]
) -> tuple[RoleSet, ...]:
    """The sets a client's part asks for by a role word, one per flow axis: its `open_roles`,
    and the role words of each operation of `ranked`, a phrase and the flow axis it runs over
    ("top 10 donors" over the origin)."""
    posted = [(word, None) for word in open_roles]
    posted += [(word, over) for phrase, over in ranked if over for word in folded_words(phrase)]
    found: dict[RoleAxis, RoleSet] = {}
    for word, over in posted:
        party = _PARTY_WORDS.get(fold_word(word))
        if party is not None and over in (None, party.named.axis):
            found.setdefault(party.named.axis, party.named)
    return tuple(found.values())
