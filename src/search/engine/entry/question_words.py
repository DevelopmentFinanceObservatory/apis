"""What each word of a question says: `question_words`.

`QuestionWords` is the one record of a question that the corrections of its reading share
(`corrections`). It is built once for a text and holds what the text alone says: its words, and
where they name sectors, places, currencies, numbers and things left out. What a word is to a
reading depends on the parts, which the corrections change, so a method answers it for the parts
it is given (`claimed`, `entity_places`, `sector_names`).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from functools import cache, cached_property, lru_cache
from itertools import groupby
from typing import NamedTuple

from dfo_apis.search.models.request import ParsedPart
from dfo_apis.search.reading.matches.qualifier_lookup import COMPARISON_CONNECTIVES
from dfo_apis.search.reading.matches.stated_scope import negation_start
from dfo_apis.search.reading.words.function_words import (
    AMOUNT_WORDS,
    ASKING_WORDS,
    DATA_WORDS,
    FLOW_VERBS,
    FUNCTION_WORDS,
    NEGATION_CUE,
    TIME_WORDS,
)
from dfo_apis.search.reading.words.word_runs import folded_words, run_starts
from dfo_data_tools.indexes.code_index.model.five_tuples import fold_word
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.tokens import Token, tokenize, word_tokens
from dfo_data_tools.indexes.unit_words.currency_nouns import CURRENCY_NOUNS, CURRENCY_SINGULAR_NOUNS
from search.engine.entry.currency_words import CurrencyMention, currency_mentions
from search.engine.entry.entity_guard import WrittenPlace, written_places
from search.engine.entry.parsed_fields import PURPOSE_SYSTEM, code_numbers
from search.engine.purpose_words import purpose_only_words
from search.engine.sector_choices import choice_runs

# The official flows CRS records by sector: ODA, and other official flows.
AID_FLOWS = ("CRSTypeOfFlow10", "CRSTypeOfFlow21")

# Words that name nothing a sector could be.
PLAIN_WORDS = FUNCTION_WORDS | AMOUNT_WORDS | DATA_WORDS | FLOW_VERBS | ASKING_WORDS | TIME_WORDS

# Words that join two clauses, or two places of one list.
CONJUNCTIONS = COMPARISON_CONNECTIVES | {
    "and", "or", "plus", "while", "whereas", "but", "than", "with", "against", "as",
}  # fmt: skip

# The digits of a CRS sector's code. A purpose within one has five.
SECTOR_DIGITS = 3

# Separators written inside one name: "Water Supply & Sanitation", "Policies/Programmes",
# "Non-communicable diseases (NCDs)".
_NAME_SEPARATORS = frozenset({"&", "/", ",", "("})

_HYPHEN_BEFORE = re.compile(r"\w-\Z")
_HYPHEN_AFTER = re.compile(r"-\w")
_IN_CODE_BEFORE = re.compile(r"\w[._]\Z|_\Z")
_IN_CODE_AFTER = re.compile(r"\$|_|\.\w")

type Run = tuple[int, int]
"""The position of a run's first word, and the one after its last."""


class SectorName(NamedTuple):
    """The run of a whole purpose name, and the codes it names. Beside the parts, it is `placed`
    where a sector stands, and `leads` directly before a measure. A `choice` is a name of
    `SECTOR_CHOICES`, which no code has: it names every one of its codes, or none where it can
    mean several sectors."""

    start: int
    end: int
    codes: frozenset[str]
    placed: bool = False
    leads: bool = False
    choice: bool = False

    @property
    def sector(self) -> bool:
        return any(len(code) == SECTOR_DIGITS for code in self.codes)


@lru_cache(maxsize=64)
def _record(query: str, index: CodeIndex) -> QuestionWords:
    return QuestionWords(query, index)


def question_words(query: str) -> QuestionWords:
    """The record of `query`, or of another text whose words are read alike, as a measure's."""
    return _record(query, get_index())


@dataclass(frozen=True)
class QuestionWords:
    """The words of `query`, by their position, and what they say without its parts."""

    query: str
    index: CodeIndex

    @cached_property
    def tokens(self) -> tuple[Token, ...]:
        return word_tokens(self.query)

    @cached_property
    def folded(self) -> list[str]:
        return [token.text.casefold().removesuffix("'s") for token in self.tokens]

    @cached_property
    def currencies(self) -> list[CurrencyMention]:
        return currency_mentions(self.query)

    @cached_property
    def numbers(self) -> frozenset[int]:
        """The whole numbers it writes, the years among them."""
        return frozenset(int(number) for number in re.findall(r"\d+", self.query))

    @cached_property
    def places(self) -> list[WrittenPlace]:
        """The countries and regions it writes, less the words that only look like one: a
        currency ("US dollars", "US$"), a piece of a code ("DT.TDS.PROP.PS.CD") or of a word
        ("Inter-American"), and "AND", which is also Andorra's code."""
        query, places = self.query, written_places(self.query)
        edges = {edge for place in places for edge in (place.start, place.end)}

        def in_a_word(place: WrittenPlace) -> bool:
            """Whether a hyphen joins the place to what is no place, as "Kenya-Uganda" does not."""
            before = _HYPHEN_BEFORE.search(query, 0, place.start) and place.start - 1 not in edges
            after = _HYPHEN_AFTER.match(query, place.end) and place.end + 1 not in edges
            return bool(before or after)

        return [
            place
            for place in places
            if not in_a_word(place)
            and place.key not in CONJUNCTIONS
            and _currency_words().isdisjoint(
                (*folded_words(query[: place.start])[-1:], *folded_words(query[place.end :])[:1])
            )
            and not _IN_CODE_BEFORE.search(query, 0, place.start)
            and not _IN_CODE_AFTER.match(query, place.end)
        ]

    def left_out_by(self, start: int) -> re.Match[str] | None:
        """The cue that leaves out what stands at character `start`: "excluding"."""
        return NEGATION_CUE.match(self.query, negation_start(self.query, start), start)

    def code_spans(self, code: str) -> list[Run]:
        """The characters of each place where it writes the purpose `code` as a number."""
        return [*code_numbers(self.query, code, self.index)]

    def text(self, start: int, end: int) -> str:
        """The words as the question writes them, "&" as "and", which the code names write."""
        written = self.query[self.tokens[start].start : self.tokens[end - 1].end]
        closed = f"{written})" if written.count("(") > written.count(")") else written
        return " ".join(closed.replace("&", " and ").split())

    def runs(self, words: Sequence[str]) -> list[Run]:
        """Each run that is `words`."""
        return [(at, at + len(words)) for at in run_starts(self.folded, words)]

    def between(self, position: int) -> frozenset[str]:
        """The signs between the word before `position` and the word at it."""
        between = self.query[self.tokens[position - 1].end : self.tokens[position].start]
        return frozenset(between) - {" ", "\t", "\n"}

    def claimed(self, parts: Iterable[ParsedPart], *, entities: bool = True) -> list[str]:
        """The texts `parts` hold, whose words are spoken for: each measure, entity (with
        `entities`), source mention, code, qualifier, breakdown, purpose code, operation phrase,
        time and unit text, and each year a date gives."""
        return [
            text
            for part in parts
            for text in (
                part.variable_text,
                *(entity.text for entity in part.entities or () if entities),
                *(mention.text or "" for mention in part.sources),
                part.source_code or "",
                *part.qualifiers,
                *part.breakdowns,
                *part.purpose_codes,
                *(operation.phrase for operation in part.operations),
                part.time_text or "",
                part.unit_text or "",
                *(
                    str(year)
                    for date in part.dates or ()
                    for year in (date.start, date.end)
                    if year
                ),
            )
        ]

    def entity_places(self, parts: Iterable[ParsedPart]) -> list[Run]:
        """Each run that writes an entity of `parts`: its whole text, or where it is nowhere
        whole, two or more of its words, "World Health" of "World Health Organisation" for "World
        Health Organization"."""
        places: list[Run] = []
        for entity in (folded_words(e.text) for part in parts for e in part.entities or ()):
            if whole := self.runs(entity):
                places += whole
                continue
            own = {fold_word(word) for word in entity}
            held = [fold_word(word) in {*own, "and"} for word in self.folded]
            for its, run in groupby(range(len(held)), held.__getitem__):
                found = [*run]
                telling = {fold_word(self.folded[at]) for at in found} & (own - FUNCTION_WORDS)
                if its and len(telling) > 1:
                    places.append((found[0], found[-1] + 1))
        return places

    def names_outside(self, places: Sequence[Run]) -> list[SectorName]:
        """Every whole purpose name, the longest first, but those within one of `places`."""
        placed = {at for place in places for at in range(*place)}
        return [
            name
            for name, beside in self._names
            if beside <= placed
            and not any(start <= name.start and name.end <= end for start, end in places)
        ]

    def sector_names(self, parts: Iterable[ParsedPart] = ()) -> list[SectorName]:
        """The purpose names outside the entities of `parts`, in order."""
        return widest(
            self.names_outside(self.entity_places(parts)),
            lambda name: not PLAIN_WORDS.issuperset(self.folded[name.start : name.end]),
        )

    @cached_property
    def choices(self) -> list[SectorName]:
        """The names of `SECTOR_CHOICES` it writes, in order."""
        return [
            SectorName(
                start,
                end,
                frozenset(row.readings[0]) if len(row.readings) == 1 else frozenset(),
                choice=True,
            )
            for start, end, row in choice_runs(self.query)
        ]

    @cached_property
    def codes(self) -> frozenset[str]:
        """The codes of its `sector_names`."""
        return frozenset(code for name in self.sector_names() for code in name.codes)

    @cached_property
    def flows(self) -> list[str]:
        """The names of the official flows, "aid" among them."""
        rows = [row for code in AID_FLOWS if (row := self.index.code_by_dcid(code)) is not None]
        return ["aid", "aids", *(text for row in rows for text in (row.label, *row.synonyms))]

    @cached_property
    def _names(self) -> list[tuple[SectorName, frozenset[int]]]:
        """Every whole purpose name, the longest first, with the words that must be a place's for
        it to be one (`_short_name`). A number is no name, though "330" is a synonym of 331."""
        longest = _longest_name(self.index)
        found = []
        for start in range(len(self.tokens)):
            for end in self._ends(start, longest):
                text = self.text(start, end)
                codes = self._named(text) if re.search(r"[^\W\d]", text) else frozenset()
                beside = frozenset[int]()
                if not codes and end == start + 1:
                    codes, beside = self._short_name(start)
                if codes:
                    found.append((SectorName(start, end, codes), beside))
        return sorted(found, key=lambda each: each[0].start - each[0].end)

    def _named(self, text: str) -> frozenset[str]:
        rows = self.index.codes_by_tokens(tokenize(text))
        return frozenset(row.code for row in rows if row.code_system == PURPOSE_SYSTEM and row.code)

    def short_name(self, at: int, placed: Iterable[int] = ()) -> frozenset[str]:
        """The one purpose code the word at `at` is a name of once "sector" follows it: 311 for
        "agricultural", 210 for "transport". Empty for a word that names a code alone, one that
        names of other code systems hold ("financial"), and one beside another word that could be
        part of its name ("capacity building", "trade balance"), but for a word of a place
        (`placed`)."""
        codes, beside = self._short_name(at)
        return codes if beside.issubset(placed) else frozenset()

    def _short_name(self, at: int) -> tuple[frozenset[str], frozenset[int]]:
        """The code of `short_name`, and the words beside it that could be part of its name."""
        text = self.text(at, at + 1)
        if fold_word(self.folded[at]) not in purpose_only_words(self.index) or self._named(text):
            return frozenset(), frozenset()
        codes = self._named(f"{text} {self.index.declarations[PURPOSE_SYSTEM].plain_name}")
        beside = frozenset(
            near
            for near, gap in ((at - 1, at), (at + 1, at + 1))
            if 0 <= near < len(self.tokens)
            and not self.between(gap)
            and self.folded[near] not in PLAIN_WORDS
            and not any(self.folded[near] in folded_words(flow) for flow in self.flows)
        )
        return codes if len(codes) == 1 else frozenset(), beside

    def _ends(self, start: int, longest: int) -> Iterator[int]:
        """The ends of the runs from `start` that one name could cover, the longest first."""
        stop = min(len(self.tokens), start + longest)
        cut = (end for end in range(start + 1, stop) if not self.between(end) <= _NAME_SEPARATORS)
        return iter(range(next(cut, stop), start, -1))


def widest(names: Iterable[SectorName], counts: Callable[[SectorName], bool]) -> list[SectorName]:
    """The `names`, given the longest first, that `counts` admits, in order. Of names that share a
    word the longest stands: "water supply and sanitation" over "rural water supply"."""
    chosen: list[SectorName] = []
    for name in names:
        if counts(name) and all(name.end <= o.start or o.end <= name.start for o in chosen):
            chosen.append(name)
    return sorted(chosen)


@lru_cache(maxsize=4)
def _longest_name(index: CodeIndex) -> int:
    """The words of the longest name of a purpose, past which no run of a question is one."""
    names = (
        text
        for row in index.codes
        if row.code_system == PURPOSE_SYSTEM
        for text in (row.label, *row.synonyms)
    )
    return max((len(word_tokens(text)) for text in names), default=0)


@cache
def _currency_words() -> frozenset[str]:
    """The last word of each currency's name: "shillings"."""
    return frozenset(
        word
        for names in (CURRENCY_NOUNS, CURRENCY_SINGULAR_NOUNS)
        for noun in names.values()
        for word in folded_words(noun)[-1:]
    )
