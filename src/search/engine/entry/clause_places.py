"""Give each part of a question the places its own clause writes.

A reader can read the first place of a question of several clauses as the place of all of them:
"Aid to Kenya for health and aid to Uganda for education" as two parts to Kenya.
`with_clause_places` reads the places again from the question's words. `lost_places` are the
places the question writes that its parts still do not have, and `misreads_clauses` tells a
reading whose parts are not the question's clauses.

A clause is found by the words of one part alone, "health" and "education" (`_anchors`). A place
is in the clause whose words it stands between, or that it is joined to with no conjunction or
punctuation between them, across a list of places ("aid to Kenya and Uganda for health"). A place
joined to two clauses, or to none, is in no clause for sure, and a part keeps what its reader
gave it there.

A part takes a place of its clause only on a side of the flow that is known and that none of its
reader's own places keeps. Any other part stays as its reader gave it, and the place it lacks is
lost, for the second reader to find. A place several parts share stays with each of them, "aid to
Kenya for health and education", and a clause that repeats no measure has the places of the one
before it on a side it does not write: "aid from Germany to Kenya for health and to Uganda for
education" is German aid in both.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from functools import cache
from itertools import pairwise
from typing import NamedTuple

from dfo_apis.search.models.doors.request import ParsedEntity, ParsedPart
from dfo_apis.search.reading.matches.qualifier_lookup import (
    COMPARISON_CONNECTIVES,
    EXCLUSION_CONNECTIVES,
)
from dfo_apis.search.reading.words.function_words import FUNCTION_WORDS, JOINING_PREPOSITIONS
from dfo_apis.search.reading.words.role_sets import measure_places
from dfo_apis.search.reading.words.word_runs import folded_words, run_starts, writes_words
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.tokens import word_tokens
from dfo_data_tools.indexes.unit_words.currency_nouns import CURRENCY_NOUNS, CURRENCY_SINGULAR_NOUNS
from dfo_data_tools.platform.vocabulary.roles import RoleAxis, role_axis_for_text
from search.engine.entry.entity_guard import WrittenPlace, same_place, written_places
from search.engine.entry.parser_parts import claimed_words
from search.engine.entry.sector_words import PLAIN_WORDS, sector_spans, sectors_named

# Words that join two clauses, or two places of one list.
_CONJUNCTIONS = COMPARISON_CONNECTIVES | {
    "and", "or", "plus", "while", "whereas", "but", "than", "with", "against", "as",
}  # fmt: skip
_BREAK = re.compile(r"[,;:.!?/()\n\u2013\u2014\uff0c\u3001\u060c]|\s-\s")
_INITIALS = re.compile(r"\b\w\.\w\Z")
_HYPHEN_BEFORE = re.compile(r"\w-\Z")
_HYPHEN_AFTER = re.compile(r"-\w")
_IN_CODE_BEFORE = re.compile(r"\w[._]\Z|_\Z")
_IN_CODE_AFTER = re.compile(r"\$|_|\.\w")

_ROLE_WORDS: dict[RoleAxis, str] = {"origin": "from", "destination": "to"}


class _Span(NamedTuple):
    """Words of the question, from the one at `start` to the one before `end`."""

    start: int
    end: int


class _Mention(NamedTuple):
    """A place where the question writes it."""

    span: _Span
    place: WrittenPlace


class _Question:
    """The words of a question and the places it writes: countries, regions, and the other names
    its parts have as entities."""

    def __init__(self, query: str, parts: Sequence[ParsedPart], index: CodeIndex) -> None:
        self.query = query
        self.tokens = word_tokens(query)
        self.folded = [token.text.casefold() for token in self.tokens]
        asked = {*asked_places(query, parts, index=index)}
        found = [
            _Mention(span, place)
            for place in _named(query)
            if place in asked or any(_has(part, place) for part in parts)
            if (span := self.span(place.start, place.end)) is not None
        ]
        for text in dict.fromkeys(e.text for part in parts for e in part.entities or ()):
            words = folded_words(text)
            for start in run_starts(self.folded, words):
                span = _Span(start, start + len(words))
                found.append(
                    _Mention(span, WrittenPlace(text, text, *self._chars(span), adjective=False))
                )
        self.placed = set[int]()
        """The words of the places, of which "African countries" is one and "African" no other."""
        self.mentions: list[_Mention] = []
        for mention in sorted(found, key=lambda m: m.span.start - m.span.end):
            if self.placed.isdisjoint(range(*mention.span)):
                self.placed.update(range(*mention.span))
                self.mentions.append(mention)
        self.mentions.sort()

    def span(self, start: int, end: int) -> _Span | None:
        at = [i for i, token in enumerate(self.tokens) if token.start < end and token.end > start]
        return _Span(at[0], at[-1] + 1) if at else None

    def _chars(self, span: _Span) -> tuple[int, int]:
        return self.tokens[span.start].start, self.tokens[span.end - 1].end

    def breaks(self, start: int, end: int) -> bool:
        """Whether a conjunction or punctuation stands between the word before `start` and the
        one at `end`."""
        if not _CONJUNCTIONS.isdisjoint(self.folded[start:end]):
            return True
        after = self.tokens[start - 1].end if start else 0
        if start - 1 in self.placed and _INITIALS.search(self.query, 0, after):
            after += 1  # the last point of "U.S."
        before = self.tokens[end].start if end < len(self.tokens) else len(self.query)
        return _BREAK.search(self.query, after, before) is not None

    def lead(self, mention: _Mention) -> str | None:
        """The word before the place, or before the list of places it is in: "to" of "to Kenya
        and Uganda"."""
        for at in range(mention.span.start - 1, -1, -1):
            word = self.folded[at]
            if at not in self.placed and word not in {"the", "and", "or"}:
                return word
        return None

    def side(self, mention: _Mention) -> RoleAxis | None:
        """The side of the flow the preposition before the place names."""
        return role_axis_for_text(self.lead(mention))

    def excludes(self, mention: _Mention) -> bool:
        """Whether the question leaves the place out: "except Kenya"."""
        return self.lead(mention) in EXCLUSION_CONNECTIVES


def with_clause_places(
    parts: Sequence[ParsedPart], *, query: str, index: CodeIndex
) -> list[ParsedPart]:
    """`parts`, a reader's of `query`, each with the places its own clause writes."""
    if len(parts) < 2:
        return list(parts)
    question = _Question(query, parts, index)
    if len(question.mentions) < 2 or (anchors := _anchors(parts, question, index)) is None:
        return list(parts)
    clauses = _clauses(question, anchors)
    elided = _elided(parts, question=question, anchors=anchors, clauses=clauses)
    placed = [
        _with_own(
            part,
            _own(question, clauses, i),
            question=question,
            clauses=clauses,
            elided=i in elided,
            parts=parts,
        )
        for i, part in enumerate(parts)
    ]
    for i, before in elided.items():
        placed[i] = _with_shared(placed[i], placed[before])
    return placed


def lost_places(parts: Sequence[ParsedPart], *, query: str) -> tuple[WrittenPlace, ...]:
    """The countries and regions `query` writes that are an entity of none of `parts`.

    One is not lost whose words are in another entity's ("African countries") or in another field,
    as a publisher or a base is ("share of all German aid"). In a measure an adjective is kept so
    ("aid per Syrian refugee"), and a noun with no preposition before it ("turkey meat exports"):
    "aid for Nepal" beside a part to Mali is a place misread. None is known to be
    lost where an entity has words the question does not, since a reader that translates a name
    may have read the place in it ("Banco Africano de Desarrollo"). "World" stands for "global"
    or "mondial", and for no country or region."""
    entities = [entity.text for part in parts for entity in part.entities or ()]
    written = _named(query)
    if any(
        not writes_words(query, text) and not any(same_place(place, text) for place in written)
        for text in entities
        if text.casefold() != "world"
    ):
        return ()
    measures = [folded_words(part.variable_text) for part in parts]
    blank = [part.model_copy(update={"variable_text": ""}) for part in parts]
    bases = [q.base for part in parts if (q := part.quantity) is not None and q.base]
    held = [folded_words(text) for text in (*claimed_words(blank), *bases)]
    lost = []
    for place in written:
        text = query[place.start : place.end]
        words = folded_words(text)
        starts = [(own, at) for own in measures for at in run_starts(own, words)]
        in_measure = any(
            place.adjective or at == 0 or own[at - 1] not in JOINING_PREPOSITIONS | {"the"}
            for own, at in starts
        )
        if not (
            in_measure
            or any(same_place(place, entity) for entity in entities)
            or any(run_starts(own, words) for own in held)
        ):
            lost.append(place)
    return tuple(lost)


def asked_places(
    query: str, parts: Sequence[ParsedPart], *, index: CodeIndex
) -> list[WrittenPlace]:
    """The countries and regions `query` writes as places to answer for, given its reading `parts`.

    One is part of a longer name when the word beside it, or before its "of", is one that no field
    of `parts`, sector or everyday word accounts for: "Bank of Uganda", "African Development Bank",
    "the Ukraine war"."""
    tokens = word_tokens(query)
    folded = [token.text.casefold().removesuffix("'s") for token in tokens]
    named = _named(query)
    texts = [query[place.start : place.end] for place in named]
    texts += [query[start:end] for start, end, _ in sector_spans(parts, query=query, index=index)]
    known = {_stem(word) for text in (*texts, *claimed_words(parts)) for word in folded_words(text)}
    known |= {_stem(word) for word in PLAIN_WORDS | _CONJUNCTIONS | EXCLUSION_CONNECTIVES}

    def foreign(at: int, start: int, end: int) -> bool:
        """Whether the word `at` is one of a longer name, across `start` to `end`."""
        if not 0 <= at < len(tokens) or _BREAK.search(query, start, end):
            return False
        return _stem(folded[at]) not in known and not folded[at].isdigit()

    asked = []
    for place in named:
        at = [i for i, t in enumerate(tokens) if t.start < place.end and t.end > place.start]
        if not at:
            continue
        before, after = at[0] - 1, at[-1] + 1
        while before >= 0 and folded[before] in {"the", "of"}:
            before -= 1
        if before >= 0 and foreign(before, tokens[before].end, place.start):
            continue
        possessive = tokens[at[-1]].text.casefold().endswith("'s")
        if (
            not possessive
            and after < len(tokens)
            and foreign(after, place.end, tokens[after].start)
        ):
            continue
        asked.append(place)
    return asked


def _named(query: str) -> list[WrittenPlace]:
    """The countries and regions `query` writes, less the words that only look like one: a
    currency ("US dollars", "US$"), a piece of a code ("DT.TDS.PROP.PS.CD") or of a word
    ("Inter-American"), and "AND", which is also Andorra's code."""
    places = written_places(query)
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
        and place.key not in _CONJUNCTIONS
        and _currency_words().isdisjoint(
            (*folded_words(query[: place.start])[-1:], *folded_words(query[place.end :])[:1])
        )
        and not _IN_CODE_BEFORE.search(query, 0, place.start)
        and not _IN_CODE_AFTER.match(query, place.end)
    ]


@cache
def _currency_words() -> frozenset[str]:
    """The last word of each currency's name: "shillings"."""
    return frozenset(
        word
        for names in (CURRENCY_NOUNS, CURRENCY_SINGULAR_NOUNS)
        for noun in names.values()
        for word in folded_words(noun)[-1:]
    )


def misreads_clauses(parts: Sequence[ParsedPart], *, query: str, index: CodeIndex) -> bool:
    """Whether `parts` do not have the clauses of `query`, a question of two or more places on
    one side of the flow: they merge them (`merges_clauses`), one has another part's place in its
    measure ("aid for Nepal"), none has a sector the question names, or two have pieces of one
    ("conflict", and "peace & security")."""
    question = _Question(query, parts, index)
    if not _pairs(question, parts):
        return False
    if len(parts) > 1:
        if any(
            not place.adjective and not _has(part, place)
            for part in parts
            for place in _named(part.variable_text)
        ):
            return True
        sectors = [span for span, _ in _sectors(parts, question, index)]
        anchors = _anchors(parts, question, index)
        if anchors is not None and any(
            sum(_overlap((sector, anchor)) for anchor in anchors) != 1 for sector in sectors
        ):
            return True
    return merges_clauses(parts, query=query, index=index)


def merges_clauses(parts: Sequence[ParsedPart], *, query: str, index: CodeIndex) -> bool:
    """Whether `parts` have a place of `query` for the measure of another clause, or lack it for
    that of its own.

    Parts that have both of two places on one side of the flow then have them for the measures of
    two clauses, "aid for health and aid for education" to Kenya and Uganda: a word the question
    writes once stands between the two, and another before both or after both. Or one part has a
    sector on each side of a place, or lacks a place its clause writes a side for ("to Kenya") or
    leaves out ("except Kenya")."""
    parts = [_without_sectors_as_places(part, index) for part in parts]
    question = _Question(query, parts, index)
    pairs = _pairs(question, parts)
    if not pairs:
        return False
    sectors = [span for span, _ in _sectors(parts, question, index)]
    if len(parts) > 1 and (anchors := _anchors(parts, question, index)) is not None:
        clauses = _clauses(question, anchors)
        return any(
            anchor.start <= sector.start < mention.span.start < other.start < anchor.end
            for anchor in anchors
            for sector, other in pairwise(sorted(sectors))
            for pair in pairs
            for mention in pair
        ) or any(
            question.excludes(mention) or question.side(mention) is not None
            for i, part in enumerate(parts)
            for mention in _own(question, clauses, i)
            if not any(_is(question, mention, entity) for entity in part.entities or ())
        )
    named = {_stem(question.folded[i]) for sector in sectors for i in range(*sector)}
    content = named.union(*map(_content, parts)) - FUNCTION_WORDS
    once = {
        i
        for i, word in enumerate(question.folded)
        if _stem(word) in content and i not in question.placed and question.folded.count(word) == 1
    }
    return any(
        once.intersection(range(one.span.end, other.span.start))
        and once.difference(range(one.span.start, other.span.end))
        for one, other in pairs
        if all(_has(part, one.place) and _has(part, other.place) for part in parts)
    )


def shares_in_doubt(parts: Sequence[ParsedPart], *, query: str, index: CodeIndex) -> bool:
    """Whether a part has a place of an earlier clause that the words do not settle: the clause of
    its own place writes the measure again. "Aid from Germany to Kenya and aid to Uganda" may ask
    for German aid to Uganda or for all of it."""
    question = _Question(query, parts, index)
    words = [folded_words(part.variable_text) for part in parts]
    measure = {_stem(word) for own in words for word in own} - FUNCTION_WORDS
    stems = [_stem(word) for word in question.folded]
    cuts = {len(stems)}
    for at, word in enumerate(stems):
        if word in measure and at not in question.placed and word in stems[:at]:
            while at and not question.breaks(at, at) and stems[at - 1] not in _CONJUNCTIONS:
                at -= 1
            cuts.add(at)
    for start, end in pairwise(sorted(cuts)):
        for part in parts:
            here, earlier = set[RoleAxis | None](), set[RoleAxis | None]()
            for entity in part.entities or ():
                at = [m.span.start for m in question.mentions if _is(question, m, entity)]
                if at := [i for i in at if i < end]:
                    if min(at) >= start:
                        here.add(role_axis_for_text(entity.role_text))
                    elif max(at) < start:
                        earlier.add(role_axis_for_text(entity.role_text))
            if here - {None} and earlier - here - {None}:
                return True
    return False


def _pairs(question: _Question, parts: Sequence[ParsedPart]) -> list[tuple[_Mention, _Mention]]:
    """Each two different places next to each other on one side of the flow."""
    sides: dict[RoleAxis, list[_Mention]] = {"origin": [], "destination": []}
    for mention in question.mentions:
        if (side := _role(parts, mention)) is not None:
            sides[side].append(mention)
    return [
        (one, other)
        for mentions in sides.values()
        for one, other in pairwise(mentions)
        if one.place.name != other.place.name
    ]


def _has(part: ParsedPart, place: WrittenPlace) -> bool:
    return any(same_place(place, entity.text) for entity in part.entities or ())


def _without_sectors_as_places(part: ParsedPart, index: CodeIndex) -> ParsedPart:
    """`part` without the sectors its reader took for places: "transport & storage"."""
    entities = part.entities or []
    kept = [entity for entity in entities if not sectors_named(entity.text, index)]
    return part.model_copy(update={"entities": kept}) if len(kept) < len(entities) else part


def _role(parts: Sequence[ParsedPart], mention: _Mention) -> RoleAxis | None:
    """The side of the flow `parts` have the place of `mention` on."""
    return next(
        (
            role_axis_for_text(entity.role_text)
            for part in parts
            for entity in part.entities or ()
            if same_place(mention.place, entity.text)
        ),
        None,
    )


def _content(part: ParsedPart) -> set[str]:
    """The words of a part's measure, qualifiers and codes, as `_stem` gives them."""
    texts = (part.variable_text, *part.qualifiers, *part.purpose_codes)
    return {_stem(word) for text in texts for word in folded_words(text)} - FUNCTION_WORDS


def _stem(word: str) -> str:
    """`word` without a plural "s": a reader may write "school" for "schools"."""
    return word[:-1] if len(word) > 3 and word.endswith("s") else word


def _anchors(
    parts: Sequence[ParsedPart], question: _Question, index: CodeIndex
) -> list[_Span] | None:
    """The stretch of the question each part's own words stand in: those of its measure, qualifiers
    and codes that no other part has, and the sectors its codes stand for, with the whole of a
    sector's name they are in, or its measure where it has none. None where a part has no such
    stretch, or two have one in common."""
    words = [_content(part) for part in parts]
    sectors = _sectors(parts, question, index)
    whole = measure_places(question.query, [part.variable_text for part in parts])
    anchors: list[_Span] = []
    for i, own in enumerate(words):
        others = set[str]().union(*(words[:i] + words[i + 1 :]))
        at = [
            j
            for j, word in enumerate(question.folded)
            if _stem(word) in own - others and j not in question.placed
        ]
        at += [
            j
            for span, codes in sectors
            if [k for k, each in enumerate(parts) if codes & {*each.purpose_codes}] == [i]
            for j in range(*span)
        ]
        if at:
            anchors.append(_Span(min(at), max(at) + 1))
        elif (place := whole[i]) is not None:
            anchors.append(_Span(place.start, place.end))
        else:
            return None
    if _overlap(anchors):
        return None
    for name, _ in sectors:
        wider = [
            _Span(min(anchor.start, name.start), max(anchor.end, name.end))
            if anchor.start < name.end and name.start < anchor.end
            else anchor
            for anchor in anchors
        ]
        if not _overlap(wider):
            anchors = wider
    return anchors


def _sectors(
    parts: Sequence[ParsedPart], question: _Question, index: CodeIndex
) -> list[tuple[_Span, frozenset[str]]]:
    """The names of sectors in the question, each with its codes."""
    return [
        (span, codes)
        for start, end, codes in sector_spans(parts, query=question.query, index=index)
        if (span := question.span(start, end)) is not None
    ]


def _overlap(spans: Sequence[_Span]) -> bool:
    return any(one.end > other.start for one, other in pairwise(sorted(spans)))


def _clauses(question: _Question, anchors: Sequence[_Span]) -> list[int | None]:
    """The part whose clause each place is in, None for one that is in none for sure."""
    clauses: list[int | None] = []
    ordered = sorted((anchor, i) for i, anchor in enumerate(anchors))
    for mention in question.mentions:
        start, end = mention.span
        inside = [i for anchor, i in ordered if anchor.start <= start and end <= anchor.end]
        before = [(anchor, i) for anchor, i in ordered if anchor.end <= start]
        after = [(anchor, i) for anchor, i in ordered if anchor.start >= end]
        joined = inside or [
            *(i for anchor, i in before[-1:] if _joined(question, anchor.end, start)),
            *(i for anchor, i in after[:1] if _joined(question, end, anchor.start)),
        ]
        clauses.append(joined[0] if len(joined) == 1 else None)
    return clauses


def _joined(question: _Question, start: int, end: int) -> bool:
    """Whether the words from `start` to `end` join a clause's own words to a place: no break
    stands between them but those of a list of places ("Kenya, Uganda and Ghana")."""
    inner = [m.span for m in question.mentions if start <= m.span.start and m.span.end <= end]
    edges = [start, *(edge for span in inner for edge in span), end]
    gaps = [(edges[i], edges[i + 1]) for i in range(0, len(edges), 2)]
    for at, (first, last) in enumerate(gaps):
        listed = (
            (at > 0 or first in {m.span.end for m in question.mentions})
            and (at < len(gaps) - 1 or last in {m.span.start for m in question.mentions})
            and FUNCTION_WORDS.issuperset(question.folded[first:last])
        )
        if not listed and question.breaks(first, last):
            return False
    return True


def _own(question: _Question, clauses: Sequence[int | None], index: int) -> list[_Mention]:
    """The places in the clause of the part at `index`."""
    return [m for m, clause in zip(question.mentions, clauses, strict=True) if clause == index]


def _missing(part: ParsedPart, own: Sequence[_Mention], question: _Question) -> list[_Mention]:
    """The places of `own`, the part's clause, that it asks for and `part` does not have."""
    missing = {
        mention.place.name: mention
        for mention in reversed(own)
        if not question.excludes(mention)
        and not any(_is(question, mention, entity) for entity in part.entities or ())
    }
    return list(reversed(missing.values()))


def _is(question: _Question, mention: _Mention, entity: ParsedEntity) -> bool:
    """Whether `entity` is the place of `mention`, both asked for or both left out."""
    return entity.excluded == question.excludes(mention) and same_place(mention.place, entity.text)


def _elided(
    parts: Sequence[ParsedPart],
    *,
    question: _Question,
    anchors: Sequence[_Span],
    clauses: Sequence[int | None],
) -> dict[int, int]:
    """Each part whose clause leaves its measure to the clause before it, as "and to Uganda for
    education" does after "aid to Kenya for health", with the part of that clause. In the order
    of the question."""
    ends = [
        max([anchor.end, *(mention.span.end for mention in _own(question, clauses, i))])
        for i, anchor in enumerate(anchors)
    ]
    elided = {}
    for before, i in pairwise(sorted(range(len(parts)), key=anchors.__getitem__)):
        end = ends[i]
        while end < len(question.folded) and not question.breaks(end, end + 1):
            end += 1
        named = question.placed.union(range(*anchors[i]))
        words = {at: word for at, word in enumerate(question.folded) if at not in named}
        measure = {_stem(word) for word in folded_words(parts[i].variable_text)} - FUNCTION_WORDS
        if any(_stem(word) in measure for at, word in words.items() if at < ends[before]) and all(
            word in FUNCTION_WORDS | _CONJUNCTIONS or word.isdigit()
            for at, word in words.items()
            if ends[before] <= at < end
        ):
            elided[i] = before
    return elided


def _with_own(
    part: ParsedPart,
    own: Sequence[_Mention],
    *,
    question: _Question,
    clauses: Sequence[int | None],
    elided: bool,
    parts: Sequence[ParsedPart],
) -> ParsedPart:
    """`part` with the places `own` of its clause, and on their sides none that only the clauses
    of other parts write. `part` itself where a place it lacks has no known side, or one that a
    place of its own keeps.

    A side is known from the preposition, or from the places replaced that are written alike:
    "French aid" after "German aid", and "Uganda for education" after "aid to Kenya for health"
    where the clause is `elided`. "French aid" after "aid to Kenya" has none. Where no place of
    the part is on a side, as for a population, neither is one of its clause."""
    entities = part.entities or []
    foreign: list[tuple[ParsedEntity, list[_Mention]]] = []
    for entity in entities:
        at = [
            (mention, clause)
            for mention, clause in zip(question.mentions, clauses, strict=True)
            if _is(question, mention, entity)
        ]
        if at and not any(clause is None or mention in own for mention, clause in at):
            foreign.append((entity, [mention for mention, _ in at]))

    def side(mention: _Mention) -> RoleAxis | None:
        if (written := question.side(mention)) is not None:
            return written
        alike = {
            role_axis_for_text(entity.role_text)
            for entity, written_at in foreign
            for other in written_at
            if other.place.adjective == mention.place.adjective
            and (elided or question.side(other) is None)
        }
        return alike.pop() if len(alike) == 1 else None

    sideless = bool(entities) and not any(role_axis_for_text(e.role_text) for e in entities)
    added: list[ParsedEntity] = []
    for mention in _missing(part, own, question):
        axis = None if sideless else side(mention)
        if axis is None and not sideless:
            return part
        added.append(_entity(mention, axis, parts=parts))
    present = [e for e in entities if any(_is(question, mention, e) for mention in own)]
    filled = _sides(added)
    sides = filled | _sides(present)
    kept = [
        entity
        for entity in entities
        if role_axis_for_text(entity.role_text) not in sides
        or not any(entity is each for each, _ in foreign)
    ]
    if not filled.isdisjoint(_sides(kept)) or not (added or len(kept) < len(entities)):
        return part
    return part.model_copy(update={"entities": [*kept, *added]})


def _sides(entities: Iterable[ParsedEntity]) -> set[RoleAxis | None]:
    return {role_axis_for_text(entity.role_text) for entity in entities}


def _entity(
    mention: _Mention, side: RoleAxis | None, *, parts: Sequence[ParsedPart]
) -> ParsedEntity:
    """The place of `mention` on `side`, under the name another part has it by."""
    names = (
        entity.text
        for part in parts
        for entity in part.entities or ()
        if same_place(mention.place, entity.text)
    )
    return ParsedEntity(
        text=next(names, mention.place.name),
        role_text=None if side is None else _ROLE_WORDS[side],
    )


def _with_shared(part: ParsedPart, before: ParsedPart) -> ParsedPart:
    """`part` with the places of `before` on each side of the flow it has none on."""
    filled = {None, *_sides(part.entities or ())}
    shared = [e for e in before.entities or () if role_axis_for_text(e.role_text) not in filled]
    if not shared:
        return part
    return part.model_copy(update={"entities": [*(part.entities or ()), *shared]})
