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

A part whose clause has a place on a side of the flow takes that side from its clause alone. One
whose clause has none keeps the reader's, so a place several parts share stays with each of them:
"aid to Kenya for health and education".
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from functools import cache
from itertools import pairwise
from typing import NamedTuple

from dfo_apis.search.models.doors.request import ParsedEntity, ParsedPart
from dfo_apis.search.reading.matches.qualifier_lookup import COMPARISON_CONNECTIVES
from dfo_apis.search.reading.words.function_words import FUNCTION_WORDS
from dfo_apis.search.reading.words.role_sets import measure_places
from dfo_apis.search.reading.words.word_runs import folded_words, run_starts, writes_words
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.tokens import word_tokens
from dfo_data_tools.indexes.unit_words.currency_nouns import CURRENCY_NOUNS, CURRENCY_SINGULAR_NOUNS
from dfo_data_tools.platform.vocabulary.roles import RoleAxis, role_axis_for_text
from search.engine.entry.entity_guard import WrittenPlace, same_place, written_places
from search.engine.entry.parser_parts import claimed_words
from search.engine.entry.sector_words import sector_spans, sectors_named

# Words that join two clauses, or two places of one list.
_CONJUNCTIONS = COMPARISON_CONNECTIVES | {
    "and", "or", "plus", "while", "whereas", "but", "than", "with", "against", "as",
}  # fmt: skip
_BREAK = re.compile(r"[,;:.!?/()\n\u2013\u2014\uff0c\u3001\u060c]|\s-\s")
_INITIALS = re.compile(r"\b\w\.\w\Z")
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

    def __init__(self, query: str, parts: Sequence[ParsedPart]) -> None:
        self.query = query
        self.tokens = word_tokens(query)
        self.folded = [token.text.casefold() for token in self.tokens]
        found = [
            _Mention(span, place)
            for place in _named(query)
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

    def side(self, mention: _Mention) -> RoleAxis | None:
        """The side the preposition before the place names, across the places of its list: "to
        Kenya and Uganda"."""
        for at in range(mention.span.start - 1, -1, -1):
            word = self.folded[at]
            if at not in self.placed and word not in {"the", "and", "or"}:
                return role_axis_for_text(word)
        return None


def with_clause_places(
    parts: Sequence[ParsedPart], *, query: str, index: CodeIndex
) -> list[ParsedPart]:
    """`parts`, a reader's of `query`, each with the places its own clause writes."""
    if len(parts) < 2:
        return list(parts)
    question = _Question(query, parts)
    if len(question.mentions) < 2 or (anchors := _anchors(parts, question, index)) is None:
        return list(parts)
    clauses = _clauses(question, anchors)
    return [
        _with_own(part, i, question=question, clauses=clauses, parts=parts)
        for i, part in enumerate(parts)
    ]


def lost_places(parts: Sequence[ParsedPart], *, query: str) -> tuple[str, ...]:
    """The countries and regions `query` writes that are an entity of none of `parts`, in its own
    words.

    One is not lost whose words are in another entity's ("African countries") or in another field,
    as a publisher or a base is ("share of all German aid"). In a measure only an adjective is
    kept so ("aid per Syrian refugee"), or any name where the parts have no place ("turkey meat
    imports"): "aid for Nepal" beside a part to Mali is a place misread. None is known to be
    lost where an entity has words the question does not, since a reader that translates a name
    may have read the place in it ("Banco Africano de Desarrollo")."""
    entities = [entity.text for part in parts for entity in part.entities or ()]
    written = _named(query)
    if any(
        not writes_words(query, text) and not any(same_place(place, text) for place in written)
        for text in entities
    ):
        return ()
    measures = [folded_words(part.variable_text) for part in parts]
    blank = [part.model_copy(update={"variable_text": ""}) for part in parts]
    bases = [q.base for part in parts if (q := part.quantity) is not None and q.base]
    held = [folded_words(text) for text in (*claimed_words(blank), *bases)]
    lost = []
    for place in written:
        text = query[place.start : place.end]
        among = held if entities and not place.adjective else [*held, *measures]
        if not any(same_place(place, entity) for entity in entities) and not any(
            run_starts(words, folded_words(text)) for words in among
        ):
            lost.append(text)
    return tuple(dict.fromkeys(lost))


def _named(query: str) -> list[WrittenPlace]:
    """The countries and regions `query` writes, less the words that only look like one: a
    currency ("US dollars", "US$"), a piece of a code ("DT.TDS.PROP.PS.CD") and "AND", which is
    also Andorra's code."""
    return [
        place
        for place in written_places(query)
        if place.key not in _CONJUNCTIONS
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
    one side of the flow.

    Parts that have both places then have them for the measures of two clauses, "aid for health
    and aid for education" to Kenya and Uganda: a word the question writes once stands between the
    two, and another before both or after both. Or one part has a sector on each side of a place
    or another part's place in its measure ("aid for Nepal"), no part has a sector the question
    names, or two have pieces of one ("conflict", and "peace & security")."""
    parts = [_without_sectors_as_places(part, index) for part in parts]
    question = _Question(query, parts)
    pairs = _pairs(question, parts)
    if not pairs:
        return False
    if len(parts) > 1 and any(
        not place.adjective and not _has(part, place)
        for part in parts
        for place in _named(part.variable_text)
    ):
        return True
    sectors = [span for span, _ in _sectors(parts, question, index)]
    if len(parts) > 1 and (anchors := _anchors(parts, question, index)) is not None:
        return any(
            sum(_overlap((sector, anchor)) for anchor in anchors) != 1 for sector in sectors
        ) or any(
            anchor.start <= sector.start < mention.span.start < other.start < anchor.end
            for anchor in anchors
            for sector, other in pairwise(sorted(sectors))
            for pair in pairs
            for mention in pair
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


def _with_own(
    part: ParsedPart,
    index: int,
    *,
    question: _Question,
    clauses: Sequence[int | None],
    parts: Sequence[ParsedPart],
) -> ParsedPart:
    """`part` with each place of its clause, and on their sides no place that only the clauses of
    other parts write."""
    entities = part.entities or []
    where = [
        {
            clause
            for mention, clause in zip(question.mentions, clauses, strict=True)
            if same_place(mention.place, entity.text)
        }
        for entity in entities
    ]
    foreign = [
        entity
        for entity, own in zip(entities, where, strict=True)
        if own and index not in own and None not in own
    ]
    own = [m for m, clause in zip(question.mentions, clauses, strict=True) if clause == index]
    present = [e for e in entities if any(same_place(m.place, e.text) for m in own)]
    missing = {
        mention.place.name: mention
        for mention in reversed(own)
        if not any(same_place(mention.place, entity.text) for entity in present)
    }
    added = [
        _entity(mention, part, foreign=foreign, question=question, parts=parts)
        for mention in reversed(missing.values())
    ]
    sides = {role_axis_for_text(entity.role_text) for entity in (*present, *added)}
    left = [e for e in foreign if role_axis_for_text(e.role_text) in sides]
    if not added and not left:
        return part
    kept = [entity for entity in entities if not any(entity is each for each in left)]
    return part.model_copy(update={"entities": [*kept, *added]})


def _entity(
    mention: _Mention,
    part: ParsedPart,
    *,
    foreign: Sequence[ParsedEntity],
    question: _Question,
    parts: Sequence[ParsedPart],
) -> ParsedEntity:
    """The place of `mention` as an entity of `part`: as another part has it, on the side its
    preposition names, or that of the places it stands in for. A part none of whose places is on
    a side gives it none, as for a population."""
    read = next(
        (e for other in parts for e in other.entities or () if same_place(mention.place, e.text)),
        ParsedEntity(text=mention.place.name),
    )
    roles = [role_axis_for_text(entity.role_text) for entity in part.entities or ()]
    if roles and not any(roles):
        return read.model_copy(update={"role_text": None})
    replaced = {role_axis_for_text(entity.role_text) for entity in foreign}
    axis = (
        question.side(mention)
        or (next(iter(replaced)) if len(replaced) == 1 else None)
        or role_axis_for_text(read.role_text)
    )
    return read.model_copy(update={"role_text": None if axis is None else _ROLE_WORDS[axis]})
