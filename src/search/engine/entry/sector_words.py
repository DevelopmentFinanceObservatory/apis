"""Keep a sector in the query's own words where a reader wrote a number for it or left it out.

The parser contract's `purpose` holds the CRS purpose codes the query writes as numbers
(`parser_contract.TargetPart.purpose`). A reader can fill it from a name instead, "Aid to Kenya
for Conflict, Peace & Security" as the measure "aid" with code 152, or read the measure alone
and post the name in no field. `with_sector_words` drops each code the query does not write and
puts the name back in the part's measure, where the contract keeps a sector ("aid for basic
education"), so the bind and the coverage rule read the words the query uses.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from collections.abc import Set as AbstractSet
from typing import NamedTuple

from dfo_apis.search.models.doors.request import (
    PARSED_MAX_OPERATION_PHRASE_CHARS,
    PARSED_MAX_PART_QUALIFIERS,
    PARSED_MAX_VARIABLE_TEXT_CHARS,
    ParsedPart,
)
from dfo_apis.search.reading.words.function_words import (
    AMOUNT_WORDS,
    DATA_WORDS,
    FLOW_VERBS,
    FUNCTION_WORDS,
)
from dfo_apis.search.reading.words.word_runs import folded_words, run_starts, writes_words
from dfo_data_tools.indexes.code_index.model.five_tuples import fold_word
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.tokens import tokenize, word_tokens
from search.engine.entry.parsed_fields import PURPOSE_SYSTEM

# The prepositions a sector follows: "aid to Kenya for energy", "ODA in health".
_SECTOR_PREPOSITIONS = frozenset({"for", "in", "on"})

# Separators written inside one name: "Water Supply & Sanitation", "Policies/Programmes",
# "Non-communicable diseases (NCDs)".
_NAME_SEPARATORS = frozenset({"&", "/", ",", "("})

_ODA = "CRSTypeOfFlow10"

# The digits of a CRS sector's code. A purpose within one has five.
_SECTOR_DIGITS = 3

# Words that join two words of one phrase ("population policies and reproductive health").
_PHRASE_JOINERS = frozenset({"and", "of"})

# Words that ask for an amount or its date: "how much energy aid", "the latest health ODA".
_ASKING_WORDS = frozenset(
    {
        "much", "many", "more", "most", "latest", "recent", "current", "global", "show", "find",
        "give", "list", "compare", "search", "tell", "get", "see",
    }
)  # fmt: skip

# Words that name nothing a sector could be.
_PLAIN_WORDS = FUNCTION_WORDS | AMOUNT_WORDS | DATA_WORDS | FLOW_VERBS | _ASKING_WORDS


class _Phrase(NamedTuple):
    """A stretch of the query's words, `start` to `end` in its word tokens, `end` the first
    after it. `introduced` is whether one of `_SECTOR_PREPOSITIONS` stands before it, and
    `leads` whether a part's measure stands directly after it, the two places a sector takes."""

    start: int
    end: int
    introduced: bool = False
    leads: bool = False

    @property
    def placed(self) -> bool:
        return self.introduced or self.leads


def with_sector_words(
    parts: Sequence[ParsedPart], *, query: str, claimed: Sequence[str], index: CodeIndex
) -> list[ParsedPart]:
    """`parts`, a reader's of `query`, without the purpose codes `query` does not write, each
    sector the fields leave out back in its part's measure. `claimed` are the words the parts'
    fields hold.

    The sector is the longest whole name of a CRS purpose among the query's words with one
    no field claims, with the unclaimed words beside it, so "rural water supply and
    sanitation" keeps "rural" for the coverage rule to judge. Where no such name stands, a part
    that lost a code takes the unclaimed words that stand where a sector does, and
    failing those posts every unclaimed stretch as a qualifier, which the answer applies or
    says it did not, unless its own words name the code it lost.

    Without a lost code only a lone part takes a name, only a sector's (`_SECTOR_DIGITS`), and
    only where a sector stands: "PPP" in "GDP in PPP dollars" names a purpose code too."""
    grounded = [_without_unwritten_codes(part, query=query) for part in parts]
    losing = [
        i
        for i, (part, kept) in enumerate(zip(parts, grounded, strict=True))
        if len(kept.purpose_codes) < len(part.purpose_codes)
    ]
    if not losing and len(parts) != 1:
        return grounded
    reading = _QueryWords(
        query,
        claimed,
        measures=[part.variable_text for part in parts],
        places=[entity.text for part in parts for entity in part.entities or ()],
    )
    names = (
        reading.names(index)
        if losing
        else [phrase for phrase in reading.names(index, sectors_only=True) if phrase.placed]
    )
    if names:
        homes = _homes(names, losing or [0])
    elif losing and (loose := [phrase for phrase in reading.stretches() if phrase.placed]):
        homes = _homes(loose, losing)
    else:
        homes = {}
    if losing and not homes:
        words = [reading.text(phrase) for phrase in reading.stretches()]
        return [
            _with_qualifiers(part, words)
            if i in losing and not _names_lost_code(parts[i], part, index)
            else part
            for i, part in enumerate(grounded)
        ]
    return [
        _with_phrases(part, homes[i], reading) if i in homes else part
        for i, part in enumerate(grounded)
    ]


def _homes(phrases: Sequence[_Phrase], takers: Sequence[int]) -> dict[int, list[_Phrase]]:
    """The phrases each of the parts at `takers` takes: all of them for one part, one each in
    query order where there are as many, and none otherwise, since no word then says which
    part a phrase belongs to."""
    if len(takers) == 1:
        return {takers[0]: list(phrases)}
    if len(takers) == len(phrases):
        return {taker: [phrase] for taker, phrase in zip(takers, phrases, strict=True)}
    return {}


def _without_unwritten_codes(part: ParsedPart, *, query: str) -> ParsedPart:
    written = [
        code for code in part.purpose_codes if re.search(rf"(?<!\d){re.escape(code)}(?!\d)", query)
    ]
    if len(written) == len(part.purpose_codes):
        return part
    return part.model_copy(update={"purpose_codes": written})


def _names_lost_code(part: ParsedPart, kept: ParsedPart, index: CodeIndex) -> bool:
    """Whether the part's measure or qualifiers have a word of the name of each code `kept`
    lost, "health" in "health aid" with 120. A word of the flow's own name is none."""
    words = {word for text in (part.variable_text, *part.qualifiers) for word in folded_words(text)}
    flow = index.words_shared(_ODA, words) | {"aid"}
    named = {word for word in words - _PLAIN_WORDS if fold_word(word) not in flow}
    rows = [
        index.code_by_code(PURPOSE_SYSTEM, code)
        for code in part.purpose_codes
        if code not in kept.purpose_codes
    ]
    return all(row is not None and index.words_shared(row.dcid, named) for row in rows)


def _with_phrases(part: ParsedPart, phrases: list[_Phrase], reading: _QueryWords) -> ParsedPart:
    """`part` with `phrases` in its measure, before it where the query writes them so ("energy
    aid"), else after it ("aid for energy"), and in its place where they hold it ("food aid").
    Phrases a measure has no room for are its qualifiers."""
    words = [reading.text(phrase) for phrase in phrases]
    joined = " and ".join(words)
    if writes_words(joined, part.variable_text):
        measure = joined
    elif all(phrase.leads for phrase in phrases):
        measure = f"{joined} {part.variable_text}"
    else:
        measure = f"{part.variable_text} for {joined}"
    if len(measure) > PARSED_MAX_VARIABLE_TEXT_CHARS:
        return _with_qualifiers(part, words)
    return part.model_copy(update={"variable_text": measure})


def _with_qualifiers(part: ParsedPart, words: Sequence[str]) -> ParsedPart:
    """`part` with each of `words` as a qualifier, up to the door's caps."""
    added = [word[:PARSED_MAX_OPERATION_PHRASE_CHARS] for word in words]
    qualifiers = [*part.qualifiers, *added][:PARSED_MAX_PART_QUALIFIERS]
    return part.model_copy(update={"qualifiers": qualifiers})


class _QueryWords:
    """The words of a query, and which of them a field of its parts claims."""

    def __init__(
        self,
        query: str,
        claimed: Sequence[str],
        *,
        measures: Sequence[str],
        places: Sequence[str],
    ) -> None:
        self.query = query
        self.lone = len(measures) == 1
        self.tokens = word_tokens(query)
        self.folded = [token.text.casefold().removesuffix("'s") for token in self.tokens]
        held = {fold_word(word) for text in claimed for word in folded_words(text)}
        self.unread = [
            word not in _PLAIN_WORDS and fold_word(word) not in held for word in self.folded
        ]
        self.measure_starts = {
            start
            for measure in measures
            for start in run_starts(self.folded, folded_words(measure))
        }
        # An unread word may stand for a place posted under another name, "Canadian" for Canada.
        self.places_written = all(
            next(iter(run_starts(self.folded, folded_words(place))), None) is not None
            for place in places
        )

    def text(self, phrase: _Phrase) -> str:
        """The phrase as the query writes it, "&" as "and", which the code names write."""
        written = self.query[self.tokens[phrase.start].start : self.tokens[phrase.end - 1].end]
        closed = f"{written})" if written.count("(") > written.count(")") else written
        return " ".join(closed.replace("&", " and ").split())

    def names(self, index: CodeIndex, *, sectors_only: bool = False) -> list[_Phrase]:
        """The whole purpose names with an unclaimed word, the longest first at each place, in
        query order, each with the unclaimed words beside it. With `sectors_only`, the names of
        three-digit codes alone."""
        found: list[_Phrase] = []
        start = 0
        while start < len(self.tokens):
            end = next(
                (
                    e
                    for e in self._ends(start)
                    if self._names_purpose(start, e, index, sectors_only)
                ),
                None,
            )
            if end is None:
                start += 1
                continue
            floor = found[-1].end if found else 0
            first, last = self._widened(start, end, floor)
            found.append(self._phrase(first, last))
            start = last
        return found

    def stretches(self) -> list[_Phrase]:
        """The stretches of unclaimed words, each from its first to its last, across the plain
        words and name separators between them."""
        found: list[_Phrase] = []
        first: int | None = None
        last = 0
        for i, unread in enumerate(self.unread):
            if unread:
                first, last = (i if first is None else first), i + 1
            elif first is not None and self.folded[i] not in _PHRASE_JOINERS:
                found.append(self._phrase(first, last))
                first = None
        if first is not None:
            found.append(self._phrase(first, last))
        return found

    def _phrase(self, start: int, end: int) -> _Phrase:
        before = self.folded[start - 1] if start else ""
        if before == "the" and start > 1:
            before = self.folded[start - 2]
        return _Phrase(
            start,
            end,
            introduced=before in _SECTOR_PREPOSITIONS,
            leads=end in self.measure_starts,
        )

    def _widened(self, start: int, end: int, floor: int) -> tuple[int, int]:
        """The run from `start` to `end` with the unclaimed words beside it, or past one joiner,
        and no word before `floor`. The run as it is where the query writes a place of a part
        under another name, which one of those words may be."""
        if not self.places_written:
            return start, end
        while (step := self._step(start - 1, -1)) and start - step >= floor:
            start -= step
        while step := self._step(end, 1):
            end += step
        return start, end

    def _step(self, position: int, direction: int) -> int:
        """How many words from `position` in `direction` reach the next unclaimed word of the
        same phrase: one, two past a joiner, or 0 for none. A joiner in a query of several
        parts may join two of them, so no phrase reaches past it."""
        for step in (1, 2):
            at = position + (step - 1) * direction
            if not 0 <= at < len(self.tokens) or not self._adjacent(at + (direction < 0)):
                return 0
            if self.unread[at]:
                return step
            if not self.lone or self.folded[at] not in _PHRASE_JOINERS:
                return 0
        return 0

    def _ends(self, start: int) -> Iterator[int]:
        """The ends of the runs from `start` that one name could cover, the longest first."""
        end = start + 1
        while end < len(self.tokens) and self._separators(end) <= _NAME_SEPARATORS:
            end += 1
        return iter(range(end, start, -1))

    def _separators(self, position: int) -> AbstractSet[str]:
        between = self.query[self.tokens[position - 1].end : self.tokens[position].start]
        return frozenset(between) - {" ", "\t", "\n"}

    def _adjacent(self, position: int) -> bool:
        return not self._separators(position)

    def _names_purpose(self, start: int, end: int, index: CodeIndex, sectors_only: bool) -> bool:
        if not any(self.unread[start:end]):
            return False
        written = tokenize(self.text(_Phrase(start, end)))
        return any(
            row.code_system == PURPOSE_SYSTEM
            and (not sectors_only or len(row.code or "") == _SECTOR_DIGITS)
            for row in index.codes_by_tokens(written)
        )
