"""Notice a reading whose parts do not have the places their own clauses write.

A reader can read the first place of a question of several clauses as the place of all of them:
"Aid to Kenya for health and aid to Uganda for education" as two parts to Kenya. `lost_places`
are the places the question writes that no part has, and `misreads_clauses` tells a reading whose
parts are not the question's clauses. Either sends the question to the second reader. No place is
moved here: the words show that a reading does not fit more surely than which place a part should
have. `merges_clauses` tells what is certain enough to state when the second reading does not fit
either.

A clause is found by the words of one part alone, "health" and "education" (`_anchors`). A place
is in the clause whose words it stands between, or that it is joined to with no conjunction or
punctuation between them, across a list of places ("aid to Kenya and Uganda for health"). A place
joined to two clauses, or to none, is in no clause for sure and shows no misreading.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from itertools import pairwise
from typing import NamedTuple

from dfo_apis.search.models.doors.request import ParsedEntity, ParsedPart
from dfo_apis.search.reading.matches.qualifier_lookup import (
    EXCLUSION_CONNECTIVES,
)
from dfo_apis.search.reading.words.function_words import FUNCTION_WORDS, JOINING_PREPOSITIONS
from dfo_apis.search.reading.words.role_sets import measure_places
from dfo_apis.search.reading.words.word_runs import folded_words, run_starts, writes_words
from dfo_data_tools.platform.vocabulary.roles import RoleAxis, role_axis_for_text
from search.engine.entry.entity_guard import WrittenPlace, same_place
from search.engine.entry.question_words import (
    CONJUNCTIONS,
    PLAIN_WORDS,
    QuestionWords,
    question_words,
)
from search.engine.entry.sector_words import sectors_named

_BREAK = re.compile(r"[,;:.!?/()\n\u2013\u2014\uff0c\u3001\u060c]|\s-\s")
_INITIALS = re.compile(r"\b\w\.\w\Z")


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

    def __init__(self, words: QuestionWords, parts: Sequence[ParsedPart]) -> None:
        self.query, self.tokens = words.query, words.tokens
        self.folded = folded_words(words.query)
        self.sectors = [
            (_Span(name.start, name.end), name.codes)
            for name in words.sector_names(parts)
            if name.sector
        ]
        """The names of sectors in the question, each with its codes."""
        asked = {*asked_places(words, parts)}
        found = [
            _Mention(span, place)
            for place in words.places
            if place in asked or any(_has(part, place) for part in parts)
            if (span := self.span(place.start, place.end)) is not None
        ]
        for text in dict.fromkeys(e.text for part in parts for e in part.entities or ()):
            own = folded_words(text)
            for start in run_starts(self.folded, own):
                span = _Span(start, start + len(own))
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
        if not CONJUNCTIONS.isdisjoint(self.folded[start:end]):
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


def lost_places(words: QuestionWords, parts: Sequence[ParsedPart]) -> tuple[WrittenPlace, ...]:
    """The countries and regions the question writes that are an entity of none of `parts`.

    One is not lost whose words are in another entity's ("African countries") or in another field,
    as a publisher or a base is ("share of all German aid"). In a measure an adjective is kept so
    ("aid per Syrian refugee"), and a noun with no preposition before it ("turkey meat exports"):
    "aid for Nepal" beside a part to Mali is a place misread. None is known to be
    lost where an entity has words the question does not, since a reader that translates a name
    may have read the place in it ("Banco Africano de Desarrollo"). "World" stands for "global"
    or "mondial", and for no country or region."""
    entities = [entity.text for part in parts for entity in part.entities or ()]
    query, written = words.query, words.places
    if any(
        not writes_words(query, text) and not any(same_place(place, text) for place in written)
        for text in entities
        if text.casefold() != "world"
    ):
        return ()
    measures = [folded_words(part.variable_text) for part in parts]
    blank = [part.model_copy(update={"variable_text": ""}) for part in parts]
    bases = [q.base for part in parts if (q := part.quantity) is not None and q.base]
    # A place's own body is in that place: "Nigeria's government".
    held = [
        [word.removesuffix("'s") for word in folded_words(text)]
        for text in (*words.claimed(blank), *bases)
    ]
    lost = []
    for place in written:
        named = folded_words(query[place.start : place.end])
        starts = [(own, at) for own in measures for at in run_starts(own, named)]
        in_measure = any(
            place.adjective or at == 0 or own[at - 1] not in JOINING_PREPOSITIONS | {"the"}
            for own, at in starts
        )
        if not (
            in_measure
            or any(same_place(place, entity) for entity in entities)
            or any(run_starts(own, named) for own in held)
        ):
            lost.append(place)
    return tuple(lost)


def asked_places(words: QuestionWords, parts: Sequence[ParsedPart]) -> list[WrittenPlace]:
    """The countries and regions the question writes as places to answer for, given its reading `parts`.

    One is part of a longer name when the word beside it, or before its "of", is one that no field
    of `parts`, sector or everyday word accounts for: "Bank of Uganda", "African Development Bank",
    "the Ukraine war". A place at the start of the question, or after a conjunction or punctuation,
    stands alone: "Kenya GDP and Uganda inflation"."""
    query, tokens, folded = words.query, words.tokens, words.folded
    texts = [query[place.start : place.end] for place in words.places]
    texts += [
        query[tokens[name.start].start : tokens[name.end - 1].end]
        for name in words.sector_names(parts)
        if name.sector
    ]
    known = {_stem(word) for text in (*texts, *words.claimed(parts)) for word in folded_words(text)}
    known |= {_stem(word) for word in PLAIN_WORDS | CONJUNCTIONS | EXCLUSION_CONNECTIVES}

    def foreign(at: int, start: int, end: int) -> bool:
        """Whether the word `at` is one of a longer name, across `start` to `end`."""
        if not 0 <= at < len(tokens) or _BREAK.search(query, start, end):
            return False
        return _stem(folded[at]) not in known and not folded[at].isdigit()

    asked = []
    for place in words.places:
        at = [i for i, t in enumerate(tokens) if t.start < place.end and t.end > place.start]
        if not at:
            continue
        before, after = at[0] - 1, at[-1] + 1
        while before >= 0 and folded[before] in {"the", "of"}:
            before -= 1
        alone = at[0] == 0 or folded[at[0] - 1] in CONJUNCTIONS
        alone |= _BREAK.search(query, tokens[at[0] - 1].end, place.start) is not None
        if before >= 0 and foreign(before, tokens[before].end, place.start):
            continue
        possessive = tokens[at[-1]].text.casefold().endswith("'s")
        if (
            not (alone or possessive)
            and after < len(tokens)
            and foreign(after, place.end, tokens[after].start)
        ):
            continue
        asked.append(place)
    return asked


def misreads_clauses(words: QuestionWords, parts: Sequence[ParsedPart]) -> bool:
    """Whether `parts` do not have the clauses of a question of two or more places on
    one side of the flow: they merge them (`merges_clauses`), one has another part's place in its
    measure ("aid for Nepal"), none has a sector the question names, or two have pieces of one
    ("conflict", and "peace & security"). Or a part has a place of another clause beside one of its
    own, on any side: "ODA loans to Vietnam and grants from Japan" as Japanese grants to Vietnam.
    The words can mean that place for both, as in "aid from Germany to Kenya for health and to
    Uganda for education", so `merges_clauses` does not count it."""
    question = _Question(words, parts)
    anchors = _anchors(parts, question) if len(parts) > 1 else None
    if anchors is not None:
        clauses = _clauses(question, anchors)
        if any(all(_sides_written(part, i, question, clauses)) for i, part in enumerate(parts)):
            return True
    if not _pairs(question, parts):
        return False
    if len(parts) > 1:
        if any(
            not place.adjective and not _has(part, place)
            for part in parts
            for place in question_words(part.variable_text).places
        ):
            return True
        sectors = [span for span, _ in question.sectors]
        if anchors is not None and any(
            sum(_overlap((sector, anchor)) for anchor in anchors) != 1 for sector in sectors
        ):
            return True
    return merges_clauses(words, parts)


def merges_clauses(words: QuestionWords, parts: Sequence[ParsedPart]) -> bool:
    """Whether `parts` have a place of the question for the measure of another clause, or lack it for
    that of its own.

    Parts that have both of two places on one side of the flow then have them for the measures of
    two clauses, "aid for health and aid for education" to Kenya and Uganda: a word the question
    writes once and a conjunction or punctuation stand between the two, and another such word
    before both or after both. Or one part has a sector on each side of a place, lacks a place its
    clause writes a side for ("to Kenya") or leaves out ("except Kenya"), or has another clause's
    place on the side of its own."""
    parts = [_without_sectors_as_places(part) for part in parts]
    question = _Question(words, parts)
    pairs = _pairs(question, parts)
    if not pairs:
        return False
    sectors = [span for span, _ in question.sectors]
    if len(parts) > 1 and (anchors := _anchors(parts, question)) is not None:
        clauses = _clauses(question, anchors)
        return (
            any(
                anchor.start <= sector.start < mention.span.start < other.start < anchor.end
                for anchor in anchors
                for sector, other in pairwise(sorted(sectors))
                for pair in pairs
                for mention in pair
            )
            or any(
                question.excludes(mention) or question.side(mention) is not None
                for i, part in enumerate(parts)
                for mention in _own(question, clauses, i)
                if not any(_is(question, mention, entity) for entity in part.entities or ())
            )
            or any(
                not own.isdisjoint(others)
                for i, part in enumerate(parts)
                for own, others in [_sides_written(part, i, question, clauses)]
            )
        )
    named = {_stem(question.folded[i]) for sector in sectors for i in range(*sector)}
    content = named.union(*map(_content, parts)) - PLAIN_WORDS
    once = {
        i
        for i, word in enumerate(question.folded)
        if _stem(word) in content and i not in question.placed and question.folded.count(word) == 1
    }
    return any(
        once.intersection(range(one.span.end, other.span.start))
        and once.difference(range(one.span.start, other.span.end))
        for one, other in pairs
        if question.breaks(one.span.end, other.span.start)
        and all(_has(part, one.place) and _has(part, other.place) for part in parts)
    )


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


def _without_sectors_as_places(part: ParsedPart) -> ParsedPart:
    """`part` without the sectors its reader took for places: "transport & storage"."""
    entities = part.entities or []
    kept = [entity for entity in entities if not sectors_named(entity.text)]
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


def _anchors(parts: Sequence[ParsedPart], question: _Question) -> list[_Span] | None:
    """The stretch of the question each part's own words stand in: those of its measure, qualifiers
    and codes that no other part has, and the sectors its codes stand for, with the whole of a
    sector's name they are in, or its measure where it has none. None where a part has no such
    stretch, or two have one in common."""
    words = [_content(part) for part in parts]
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
            for span, codes in question.sectors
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
    for name, _ in question.sectors:
        wider = [
            _Span(min(anchor.start, name.start), max(anchor.end, name.end))
            if anchor.start < name.end and name.start < anchor.end
            else anchor
            for anchor in anchors
        ]
        if not _overlap(wider):
            anchors = wider
    return anchors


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


def _is(question: _Question, mention: _Mention, entity: ParsedEntity) -> bool:
    """Whether `entity` is the place of `mention`, both asked for or both left out."""
    return entity.excluded == question.excludes(mention) and same_place(mention.place, entity.text)


def _sides_written(
    part: ParsedPart, index: int, question: _Question, clauses: Sequence[int | None]
) -> tuple[set[RoleAxis | None], set[RoleAxis | None]]:
    """The sides of the flow the part at `index` has a place of its own clause on, and those it
    has one on that only the clauses of other parts write."""
    own, others = set[RoleAxis | None](), set[RoleAxis | None]()
    for entity in part.entities or ():
        at = {
            clause
            for mention, clause in zip(question.mentions, clauses, strict=True)
            if _is(question, mention, entity)
        }
        if index in at:
            own.add(role_axis_for_text(entity.role_text))
        elif at and None not in at:
            others.add(role_axis_for_text(entity.role_text))
    return own, others
