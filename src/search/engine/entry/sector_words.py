"""Keep a sector in the query's own words where a reader wrote a number for it or left it out.

The parser contract's `purpose` holds the CRS purpose codes the query writes as numbers
(`parser_contract.TargetPart.purpose`). A reader can fill it from a name instead, "Aid to Kenya
for Conflict, Peace & Security" as the measure "aid" with code 152, or read the measure alone
and post the name in no field. `with_sector_words` drops each code the query does not write. It
puts a name back in the measure it stands beside, and posts it as a qualifier where no
measure is sure to be its own, which the answer applies or says it did not.
"""

from __future__ import annotations

import functools
import re
from collections.abc import Callable, Iterable, Iterator, Sequence, Set
from itertools import groupby, takewhile
from typing import NamedTuple

from dfo_apis.search.models.doors.request import (
    PARSED_MAX_OPERATION_PHRASE_CHARS,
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

# The official flows CRS records by sector: ODA, and other official flows.
_AID_FLOWS = ("CRSTypeOfFlow10", "CRSTypeOfFlow21")

# The prepositions a sector follows: "aid to Kenya for energy", "ODA in health".
_SECTOR_PREPOSITIONS = frozenset({"for", "in", "on"})

# Separators written inside one name: "Water Supply & Sanitation", "Policies/Programmes",
# "Non-communicable diseases (NCDs)".
_NAME_SEPARATORS = frozenset({"&", "/", ",", "("})

# The digits of a CRS sector's code. A purpose within one has five.
_SECTOR_DIGITS = 3

# Words that ask for an amount or its date: "how much energy aid", "health ODA last year".
_ASKING_WORDS = frozenset(
    {
        "much", "many", "more", "most", "latest", "recent", "current", "global", "show", "find",
        "give", "list", "compare", "search", "tell", "get", "see", "last", "past", "next", "year",
        "years", "yearly", "annual", "annually", "decade", "decades", "month", "months",
        "quarter", "century", "today", "now", "versus", "vs", "compared", "comparison",
    }
)  # fmt: skip

# Words that name nothing a sector could be.
_PLAIN_WORDS = FUNCTION_WORDS | AMOUNT_WORDS | DATA_WORDS | FLOW_VERBS | _ASKING_WORDS


class _Name(NamedTuple):
    """A whole purpose name among the query's words, `end` the first after it. It is `placed`
    where a sector stands, and `leads` directly before the measure."""

    start: int
    end: int
    placed: bool
    leads: bool
    codes: frozenset[str]

    @property
    def sector(self) -> bool:
        return any(len(code) == _SECTOR_DIGITS for code in self.codes)


def with_sector_words(
    parts: Sequence[ParsedPart], *, query: str, claimed: Sequence[str], index: CodeIndex
) -> list[ParsedPart]:
    """`parts`, a reader's of `query`, without the purpose codes `query` does not write, and with
    the sector the fields leave out. `claimed` are the words the parts' fields hold.

    A sector is a whole purpose name no field claims, after "for", "in" or "on", or, for a
    three-digit code, directly before the measure. A purpose within a sector counts only
    where a code was lost. The name joins the measure it stands directly before, else the
    nearest one before it, where that is an aid part's that names no sector (`_owned`). Each other
    aid part that names none has it as a qualifier. The unclaimed words beside a name that joins
    are that part's qualifiers. A part that lost a code and takes no name posts every unclaimed
    word, unless its own words name the code, whatever its measure asks for. Any other part that
    asks for something else than aid stays as it is."""
    words = _QueryWords(query, claimed, parts)
    grounded = [
        part.model_copy(
            update={"purpose_codes": [c for c in part.purpose_codes if words.writes_code(c, index)]}
        )
        for part in parts
    ]
    aid = [i for i, part in enumerate(parts) if _asks_for_aid(part, index)]
    losing = {
        i
        for i, part in enumerate(parts)
        if len(grounded[i].purpose_codes) < len(part.purpose_codes)
        and not words.names_lost_code(part, grounded[i], index)
    }
    bare = [
        i
        for i in aid
        if not grounded[i].purpose_codes
        and not _QueryWords(parts[i].variable_text, (), ()).names(index, lambda name: True)
        and (i in losing or not parts[i].purpose_codes)
    ]
    kept = {code for part in grounded for code in part.purpose_codes}
    names = words.names(
        index, lambda name: name.sector or (name.placed and bool(losing)), besides=kept
    )
    placed = [name for name in names if name.placed]
    if not placed and not losing:
        return grounded
    asking = losing.union(aid)
    owned = _owned(placed, parts, asking, words)
    for i in asking:
        if i in bare and (own := owned.get(i)):
            others = [name for name in names if not name.placed]
            grounded[i] = _restored(grounded[i], sorted([*own, *others]), words)
        elif i in losing:
            # Where every word is claimed, another part has the name this one lost.
            lost = {*parts[i].purpose_codes}.difference(grounded[i].purpose_codes)
            phrases = words.stretches(index) or [
                words.text(name.start, name.end)
                for name in _QueryWords(query, (), parts).names(
                    index, lambda name, lost=lost: not lost.isdisjoint(name.codes)
                )
            ]
            grounded[i] = _with_qualifiers(grounded[i], phrases)
        elif i in bare and placed:
            phrases = [words.text(name.start, name.end) for name in names]
            grounded[i] = _with_qualifiers(grounded[i], phrases)
    return grounded


def _owned(
    names: Sequence[_Name], parts: Sequence[ParsedPart], asking: Set[int], words: _QueryWords
) -> dict[int, list[_Name]]:
    """The `names` each part's measure owns by its place in the query, by the part's position. A
    lone part owns them all. None where the measure of a part in `asking` has no place of its own, as in
    "aid for health and education" for two parts."""
    if len(parts) == 1:
        return {0: list(names)}
    places = words.measure_places(parts)
    if not places.keys() >= asking:
        return {}
    spans = sorted((span, i) for i, found in places.items() for span in found)
    owned: dict[int, list[_Name]] = {}
    for name in names:
        led = [i for span, i in spans if name.leads and words.leads(name.start, name.end, span)]
        before = [i for (_, end), i in spans if end <= name.start]
        if owner := led[:1] or before[-1:]:
            owned.setdefault(owner[0], []).append(name)
    return owned


def _restored(part: ParsedPart, names: Sequence[_Name], words: _QueryWords) -> ParsedPart:
    """`part` with the placed ones of `names` in its measure, where the query writes them:
    "energy aid", "aid for energy". A measure the name holds is written once ("food aid"). Names
    a measure has no room for are its qualifiers."""
    measure, rest = part.variable_text, []
    for name in names:
        text = words.text(name.start, name.end)
        if not name.placed:
            rest.append(text)
            continue
        rest += words.beside(name)
        if writes_words(text, measure):
            measure = text
        elif name.leads:
            measure = f"{text} {measure}"
        else:
            measure = f"{measure} {'for' if measure == part.variable_text else 'and'} {text}"
    if len(measure) > PARSED_MAX_VARIABLE_TEXT_CHARS:
        texts = [words.text(name.start, name.end) for name in names if name.placed]
        return _with_qualifiers(part, [*texts, *rest])
    return _with_qualifiers(part.model_copy(update={"variable_text": measure}), rest)


def _with_qualifiers(part: ParsedPart, phrases: Sequence[str]) -> ParsedPart:
    """`part` with `phrases` before its own qualifiers. `part_caps.within_caps` cuts the list to
    the door's cap and says so."""
    added = dict.fromkeys(phrase[:PARSED_MAX_OPERATION_PHRASE_CHARS] for phrase in phrases)
    return part.model_copy(update={"qualifiers": [*added, *part.qualifiers]}) if added else part


def _asks_for_aid(part: ParsedPart, index: CodeIndex) -> bool:
    """Whether the part's measure names an official flow, by "aid" or a name of its code."""
    rows = [row for code in _AID_FLOWS if (row := index.code_by_dcid(code)) is not None]
    names = ["aid", "aids", *(text for row in rows for text in (row.label, *row.synonyms))]
    return any(writes_words(part.variable_text, name) for name in names)


@functools.lru_cache(maxsize=4)
def _longest_name(index: CodeIndex) -> int:
    """The words of the longest name of a purpose, past which no run of a query is one."""
    return max(
        (
            len(word_tokens(text))
            for row in index.codes
            if row.code_system == PURPOSE_SYSTEM
            for text in (row.label, *row.synonyms)
        ),
        default=0,
    )


class _QueryWords:
    """The words of a query, and which of them no field of its parts claims."""

    def __init__(self, query: str, claimed: Iterable[str], parts: Sequence[ParsedPart]) -> None:
        self.query = query
        self.tokens = word_tokens(query)
        self.folded = [token.text.casefold().removesuffix("'s") for token in self.tokens]
        held = {fold_word(word) for text in claimed for word in folded_words(text)}
        self.unread = [
            word not in _PLAIN_WORDS and fold_word(word) not in held for word in self.folded
        ]
        self.measures = [
            span for part in parts for span in self._runs(folded_words(part.variable_text))
        ]
        # An unread word may stand for a place posted under another name, "Canadian" for Canada.
        self.places_written = all(
            run_starts(self.folded, folded_words(entity.text))
            for part in parts
            for entity in part.entities or ()
        )

    def text(self, start: int, end: int) -> str:
        """The words as the query writes them, "&" as "and", which the code names write."""
        written = self.query[self.tokens[start].start : self.tokens[end - 1].end]
        closed = f"{written})" if written.count("(") > written.count(")") else written
        return " ".join(closed.replace("&", " and ").split())

    def writes_code(self, code: str, index: CodeIndex) -> bool:
        """Whether the query writes `code` as a number of its own. A number that counts what
        follows it ("430 districts") is no code, unless the code's name follows ("120 health")."""
        row = index.code_by_code(PURPOSE_SYSTEM, code)
        for found in re.finditer(rf"(?<!\d)(?<!\d[.,]){re.escape(code)}(?!\d|[.,]\d)", self.query):
            after = sum(token.start < found.end() for token in self.tokens)
            counts = after < len(self.tokens) and self.unread[after] and not self._between(after)
            if not counts or (row and index.words_shared(row.dcid, [self.folded[after]])):
                return True
        return False

    def names_lost_code(self, part: ParsedPart, kept: ParsedPart, index: CodeIndex) -> bool:
        """Whether the part's own words name each code `kept` lost, "health aid" with 120, and
        the query has no other word of that name: "secondary" beside "education aid" with 113."""
        words = set(folded_words(" ".join((part.variable_text, *part.qualifiers))))
        flow = {"aid"}.union(*(index.words_shared(code, words) for code in _AID_FLOWS))
        own = {word for word in words - _PLAIN_WORDS if fold_word(word) not in flow}
        unread = [word for word, free in zip(self.folded, self.unread, strict=True) if free]
        rows = [
            index.code_by_code(PURPOSE_SYSTEM, code)
            for code in part.purpose_codes
            if code not in kept.purpose_codes
        ]
        return all(
            row is not None
            and index.words_shared(row.dcid, own)
            and not index.words_shared(row.dcid, unread)
            for row in rows
        )

    def names(
        self, index: CodeIndex, counts: Callable[[_Name], bool], *, besides: Iterable[str] = ()
    ) -> list[_Name]:
        """The whole purpose names with an unclaimed word that `counts` admits, in query order,
        less those of the codes `besides`. Of names that share a word the longest stands: "water
        supply and sanitation" over "rural water supply"."""
        found: list[_Name] = []
        for start in range(len(self.tokens)):
            for end in self._ends(start, _longest_name(index)):
                if codes := self._codes(start, end, index):
                    leads = any(self.leads(start, end, measure) for measure in self.measures)
                    name = _Name(start, end, self._introduced(start), leads, codes)
                    # A purpose within a sector stands after a preposition alone.
                    leads = leads and name.sector
                    name = name._replace(placed=name.placed or leads, leads=leads)
                    if counts(name):
                        found.append(name)
        chosen: list[_Name] = []
        for name in sorted(found, key=lambda name: name.start - name.end):
            if all(name.end <= other.start or other.end <= name.start for other in chosen):
                chosen.append(name)
        skipped = frozenset(besides)
        return sorted(name for name in chosen if name.codes.isdisjoint(skipped))

    def beside(self, name: _Name) -> list[str]:
        """The unclaimed words directly before and after `name`: "rural" of "rural water supply
        and sanitation". None for a name before its measure where one of them may be a place."""
        if name.leads and not self.places_written:
            return []
        first, last = name.start, name.end
        while first and self.unread[first - 1] and not self._between(first):
            first -= 1
        while last < len(self.tokens) and self.unread[last] and not self._between(last):
            last += 1
        runs = ((first, name.start), (name.end, last))
        return [self.text(start, end) for start, end in runs if start < end]

    def stretches(self, index: CodeIndex) -> list[str]:
        """The stretches of unclaimed words, across "and" and "of". Those after one of
        `_SECTOR_PREPOSITIONS` alone where another may be a place. A number is one where it is a
        purpose's code."""
        found: list[str] = []
        ats = range(len(self.tokens))
        for _, run in groupby(ats, lambda at: self.unread[at] or self.folded[at] in {"and", "of"}):
            if not (free := [at for at in run if self.unread[at]]):
                continue
            start, end = free[0], free[-1] + 1
            text = self.text(start, end)
            says = any(map(str.isalpha, text)) or index.code_by_code(PURPOSE_SYSTEM, text)
            if says and (self.places_written or self._introduced(start)):
                found.append(text)
        return found

    def _codes(self, start: int, end: int, index: CodeIndex) -> frozenset[str]:
        """The purpose codes the words from `start` to `end` are a whole name of. A number is no
        name, though "330" is a synonym of 331."""
        if not any(self.unread[start:end]):
            return frozenset()
        text = self.text(start, end)
        rows = index.codes_by_tokens(tokenize(text)) if re.search(r"[^\W\d]", text) else ()
        return frozenset(row.code for row in rows if row.code_system == PURPOSE_SYSTEM and row.code)

    def _ends(self, start: int, longest: int) -> Iterator[int]:
        """The ends of the runs from `start` that one name could cover, the longest first."""
        stop = min(len(self.tokens), start + longest)
        cut = (end for end in range(start + 1, stop) if not self._between(end) <= _NAME_SEPARATORS)
        return iter(range(next(cut, stop), start, -1))

    def _introduced(self, start: int) -> bool:
        """Whether one of `_SECTOR_PREPOSITIONS` stands before the word at `start`, across the
        unclaimed words directly before it ("for rural tourism") and "the"."""
        for at in range(start - 1, -1, -1):
            if self._between(at + 1) or self.folded[at] in _SECTOR_PREPOSITIONS:
                return not self._between(at + 1)
            if not (self.unread[at] or self.folded[at] == "the"):
                return False
        return False

    def leads(self, start: int, end: int, measure: tuple[int, int]) -> bool:
        """Whether `measure` stands directly after the words, or ends them ("food aid")."""
        first, last = measure
        return (first == end and not self._between(end)) or (start < first and last == end)

    def measure_places(self, parts: Sequence[ParsedPart]) -> dict[int, list[tuple[int, int]]]:
        """Where the query writes the measure of each part, by the part's position: whole, else
        the words before its sector ("aid" of "aid for energy"), the longest first and no word
        for two. Several parts of one wording have a place each, in the order of their places, and
        none has one where the counts or that order leave a doubt."""
        wordings: dict[tuple[str, ...], list[int]] = {}
        for i, part in enumerate(parts):
            measure = folded_words(part.variable_text)
            ahead = list(takewhile(lambda word: word not in _SECTOR_PREPOSITIONS, measure))
            wordings.setdefault(tuple(measure if self._runs(measure) else ahead), []).append(i)
        places: dict[int, list[tuple[int, int]]] = {}
        taken: set[int] = set()
        for wording in sorted(wordings, key=len, reverse=True):
            sharing = self._in_query_order([parts[i] for i in wordings[wording]])
            spans = [span for span in self._runs(wording) if taken.isdisjoint(range(*span))]
            taken.update(at for span in spans for at in range(*span))
            if spans and len(sharing) == 1:
                places[wordings[wording][0]] = spans
            elif len(spans) == len(sharing):
                places |= {wordings[wording][k]: [s] for k, s in zip(sharing, spans, strict=True)}
        return places

    def _in_query_order(self, parts: Sequence[ParsedPart]) -> list[int]:
        """The positions of `parts`, which share a measure, by the place each names alone. As
        posted where they name the same places, and empty where the query does not write each
        one's own place once."""
        named = [{entity.text.casefold() for entity in part.entities or ()} for part in parts]
        if all(places == named[0] for places in named):
            return list(range(len(parts)))
        firsts: list[int] = []
        for i, places in enumerate(named):
            others = {place for j, other in enumerate(named) if j != i for place in other}
            runs = [self._runs(folded_words(place)) for place in places - others]
            if not runs or any(len(found) != 1 for found in runs):
                return []
            firsts.append(min(found[0][0] for found in runs))
        return sorted(range(len(parts)), key=firsts.__getitem__)

    def _runs(self, words: Sequence[str]) -> list[tuple[int, int]]:
        return [(at, at + len(words)) for at in run_starts(self.folded, words)]

    def _between(self, position: int) -> frozenset[str]:
        """The signs between the word before `position` and the word at it."""
        between = self.query[self.tokens[position - 1].end : self.tokens[position].start]
        return frozenset(between) - {" ", "\t", "\n"}
