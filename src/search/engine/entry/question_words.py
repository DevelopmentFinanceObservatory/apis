"""What each word of a question says.

`QuestionWords` is built once per text and holds only what the text alone says. What a word is to a
reading depends on the parts, which the corrections change, so methods take the parts.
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
from dfo_data_tools.indexes.code_index.model.shared import get_index, per_index
from dfo_data_tools.indexes.code_index.tokens import Token, tokenize, word_tokens
from dfo_data_tools.indexes.unit_words.currency_nouns import CURRENCY_NOUNS, CURRENCY_SINGULAR_NOUNS
from search.engine.entry.currency_words import CurrencyMention, currency_mentions
from search.engine.entry.entity_guard import WrittenPlace, written_places
from search.engine.entry.parsed_fields import PURPOSE_SYSTEM, code_numbers
from search.engine.purpose_words import purpose_only_words

AID_FLOWS = ("CRSTypeOfFlow10", "CRSTypeOfFlow21")

PLAIN_WORDS = FUNCTION_WORDS | AMOUNT_WORDS | DATA_WORDS | FLOW_VERBS | ASKING_WORDS | TIME_WORDS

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


class SectorName(NamedTuple):
    """The run of a whole purpose name and its codes. `placed` where a sector stands, `leads`
    directly before a measure.
    """

    start: int
    end: int
    codes: frozenset[str]
    placed: bool = False
    leads: bool = False

    @property
    def sector(self) -> bool:
        return any(len(code) == SECTOR_DIGITS for code in self.codes)


@per_index
def _records(index: CodeIndex) -> Callable[[str], QuestionWords]:
    return lru_cache(maxsize=64)(lambda query: QuestionWords(query, index))


def question_words(query: str) -> QuestionWords:
    return _records(get_index())(query)


@dataclass(frozen=True)
class QuestionWords:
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
        return frozenset(int(number) for number in re.findall(r"\d+", self.query))

    @cached_property
    def places(self) -> list[WrittenPlace]:
        """The countries and regions written, less words that only look like one: a currency, a
        piece of a code or word, and "AND", which is also Andorra's code.
        """
        query, places = self.query, written_places(self.query)
        edges = {edge for place in places for edge in (place.start, place.end)}

        def in_a_word(place: WrittenPlace) -> bool:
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
        return NEGATION_CUE.match(self.query, negation_start(self.query, start), start)

    def code_spans(self, code: str) -> list[Run]:
        return [*code_numbers(self.query, code, self.index)]

    def text(self, start: int, end: int) -> str:
        written = self.query[self.tokens[start].start : self.tokens[end - 1].end]
        closed = f"{written})" if written.count("(") > written.count(")") else written
        return " ".join(closed.replace("&", " and ").split())

    def runs(self, words: Sequence[str]) -> list[Run]:
        return [(at, at + len(words)) for at in run_starts(self.folded, words)]

    @cached_property
    def as_well_as(self) -> frozenset[int]:
        return frozenset(at for run in self.runs(["as", "well", "as"]) for at in range(*run))

    def between(self, position: int) -> frozenset[str]:
        between = self.query[self.tokens[position - 1].end : self.tokens[position].start]
        return frozenset(between) - {" ", "\t", "\n"}

    def claimed(self, parts: Iterable[ParsedPart], *, entities: bool = True) -> list[str]:
        """The texts `parts` hold, whose words are claimed."""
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
        """Each run that writes an entity of `parts`: its whole text, or failing that two or more of
        its words.
        """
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
        placed = {at for place in places for at in range(*place)}
        return [
            name
            for name, beside in self._names
            if beside <= placed
            and not any(start <= name.start and name.end <= end for start, end in places)
        ]

    def sector_names(self, parts: Iterable[ParsedPart] = ()) -> list[SectorName]:
        return widest(
            self.names_outside(self.entity_places(parts)),
            lambda name: not PLAIN_WORDS.issuperset(self.folded[name.start : name.end]),
        )

    @cached_property
    def codes(self) -> frozenset[str]:
        return frozenset(code for name in self.sector_names() for code in name.codes)

    @cached_property
    def flows(self) -> list[str]:
        rows = [row for code in AID_FLOWS if (row := self.index.code_by_dcid(code)) is not None]
        return ["aid", "aids", *(text for row in rows for text in (row.label, *row.synonyms))]

    @cached_property
    def _names(self) -> list[tuple[SectorName, frozenset[int]]]:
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
        """The one purpose code the word at `at` names once "sector" follows it ("agricultural").

        Empty for a word that names a code alone, one that names of other code systems hold
        ("financial"), and one beside a word that could be part of its name unless that word is of a
        place (`placed`).
        """
        codes, beside = self._short_name(at)
        return codes if beside.issubset(placed) else frozenset()

    def _short_name(self, at: int) -> tuple[frozenset[str], frozenset[int]]:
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
        stop = min(len(self.tokens), start + longest)
        cut = (end for end in range(start + 1, stop) if not self.between(end) <= _NAME_SEPARATORS)
        return iter(range(next(cut, stop), start, -1))


def widest(names: Iterable[SectorName], counts: Callable[[SectorName], bool]) -> list[SectorName]:
    """The `names`, given the longest first, that `counts` admits. Of names sharing a word the
    longest stands.
    """
    chosen: list[SectorName] = []
    for name in names:
        if counts(name) and all(name.end <= o.start or o.end <= name.start for o in chosen):
            chosen.append(name)
    return sorted(chosen)


@per_index
def _longest_name(index: CodeIndex) -> int:
    return max((len(name) for name in purpose_names(index)), default=0)


@per_index
def purpose_names(index: CodeIndex) -> tuple[tuple[str, ...], ...]:
    return tuple(
        tuple(token.text.casefold() for token in word_tokens(text))
        for row in index.codes
        if row.code_system == PURPOSE_SYSTEM
        for text in (row.label, *row.synonyms)
    )


@cache
def _currency_words() -> frozenset[str]:
    return frozenset(
        word
        for names in (CURRENCY_NOUNS, CURRENCY_SINGULAR_NOUNS)
        for noun in names.values()
        for word in folded_words(noun)[-1:]
    )
