"""Admit the stretches of a raw-text query that ask to leave something out, and blank them before
any other reader sees the query.

Code reads the exclusion read's items and nothing else of a stretch's wording. Each admitted stretch
is one `LeftOut` record, shared by blanking, the source scope and the warnings.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import Literal

from pydantic import BaseModel, Field

from dfo_apis.search.reading.matches.qualifier_match import label_runs
from dfo_apis.search.reading.matches.source_scan import (
    english_source_name,
    written_as_source,
)
from dfo_apis.search.reading.matches.stated_scope import part_scope_intakes, scope_phrase_spans
from dfo_apis.search.reading.words.function_words import FUNCTION_WORDS, NEGATION_CUE
from dfo_apis.search.reading.words.normalise import normalise_query
from dfo_apis.search.scope.sources import (
    SourceCollection,
    SourceDictionary,
    match_source_words,
    normalise_source_text,
)
from dfo_apis.search.scope.state import ScopeIntake
from dfo_data_tools.indexes.code_index.model.shared import get_index, get_measure_index
from dfo_data_tools.indexes.code_index.tokens import Token, word_tokens
from dfo_data_tools.indexes.entity_resolution.pack.pack import (
    longest_geo_name_tokens,
    names_a_geo_place,
    organisations_named,
)

# A stretch's remainder neither starts nor ends on one of these.
_COORDINATORS = frozenset({"and", "or", "nor"})


class ExcludedItem(BaseModel):
    span: str = Field(description="Its words, copied verbatim from the question.")
    text: str = Field(description="Its usual English name, written out.")
    kind: Literal["source", "organisation", "other"]
    publisher: bool = Field(
        description="For a source or an organisation: the wording names it as where the "
        "numbers come from."
    )


class Exclusion(BaseModel):
    phrase: str = Field(description="The stretch, copied verbatim from the question.")
    items: list[ExcludedItem] = Field(
        description="Each thing the stretch leaves out, in the order it names them."
    )


class SourceRequest(BaseModel):
    phrase: str = Field(
        description="The words naming where the numbers come from, copied verbatim from the "
        "question."
    )
    items: list[ExcludedItem] = Field(
        description="Each source or organisation the stretch names, in the order it names them."
    )
    edition: str = Field(
        default="",
        description="The words of the question naming one edition, release, vintage or year "
        "of the source, copied verbatim; empty when the question asks for the source as a "
        "whole.",
    )


class ExclusionRead(BaseModel):
    exclusions: list[Exclusion] = Field(description="Empty when nothing is left out.")


@dataclass(frozen=True, slots=True)
class ExcludedSource:
    """A source a stretch leaves out.

    `publisher` wording ("data from the World Bank") differs from a bare name, which may name the
    organisation as a party to the flow. An item written only outside the phrase (`inside` false)
    yields to a request for the same source.
    """

    text: str
    name: str
    span: str
    refs: tuple[str, ...]
    organisation: bool
    publisher: bool
    parties: frozenset[str] = frozenset()
    inside: bool = False


@dataclass(frozen=True, slots=True)
class LeftOut:
    """One stretch the query requests leaving out, each part derived once by `admit_exclusions`
    and written as `normalise_query` writes the query: `phrase`, the span the answer quotes;
    `things`, the query's words for the items it leaves out; `at`, the offsets in
    `QueryReading.text` of the blanks each occurrence of it left, in query order and empty for
    a stretch that does not take any occurrence, which stays unblanked: its sources still leave out
    what the query writes them as (`source_scan.scan_sources`), and it is disclosed unless
    they are all it leaves out; and `shown`, the
    words the blank removed, which are all that is judged (`state.exclusion_requirements`).
    `phrase` and `shown` are one span but for an item after an applied scope phrase that has
    no negation cue attached to it (`_pieces`). `sources` are the sources its items name
    (`ExcludedSource`), and `sources_alone` says every item it leaves out is one of them, so
    the source scope applies all of it."""

    phrase: str
    things: tuple[str, ...]
    at: tuple[int, ...]
    shown: str
    sources: tuple[ExcludedSource, ...] = ()
    sources_alone: bool = False


@dataclass(frozen=True, slots=True)
class QueryReading:
    """`text` is the query with admitted stretches blanked."""

    text: str
    left_out: tuple[LeftOut, ...] = ()


def _normalised(query: str) -> tuple[str, list[int], list[int]] | None:
    """None when NFKC composes across a starter, so characters cannot map back."""
    chars: list[tuple[str, int, int]] = []
    starters = [i for i, c in enumerate(query) if i == 0 or not unicodedata.combining(c)]
    for start, end in pairwise([*starters, len(query)]):
        chars += [(c, start, end) for c in unicodedata.normalize("NFKC", query[start:end])]
    folded: list[tuple[str, int, int]] = []
    for c, start, end in chars:
        if not c.isspace():
            folded.append((c, start, end))
        elif folded and folded[-1][0] == " ":
            folded[-1] = (" ", folded[-1][1], end)
        else:
            folded.append((" ", start, end))
    while folded and folded[0][0] == " ":
        folded.pop(0)
    while folded and folded[-1][0] == " ":
        folded.pop()
    text = "".join(c for c, _, _ in folded)
    if text != normalise_query(query):
        return None
    return text, [start for _, start, _ in folded], [end for _, _, end in folded]


@dataclass(frozen=True, slots=True)
class _Base:
    text: str
    source: str
    starts: list[int]
    ends: list[int]
    fold: Callable[[str], str]


def _base(query: str) -> _Base:
    if (mapped := _normalised(query)) is not None:
        text, starts, ends = mapped
        return _Base(text, query, starts, ends, normalise_query)
    nfc = unicodedata.normalize("NFC", query)
    return _Base(
        nfc,
        nfc,
        list(range(len(nfc))),
        list(range(1, len(nfc) + 1)),
        lambda phrase: unicodedata.normalize("NFC", phrase).strip(),
    )


def _find(words: str, text: str, start: int = 0, end: int | None = None) -> list[tuple[int, int]]:
    """Whole-word, any-case occurrences, since the model may recase what it returns. Every string
    the read returns is located through this.
    """
    stop = len(text) if end is None else end
    ranges: list[tuple[int, int]] = []
    for match in re.compile(f"(?=({re.escape(words)}))", re.IGNORECASE).finditer(text, start, stop):
        first, last = match.span(1)
        if (
            last <= stop
            and not (first > 0 and text[first - 1].isalnum())
            and not (last < len(text) and text[last].isalnum())
        ):
            ranges.append((first, last))
    return ranges


@dataclass(frozen=True, slots=True)
class _Item:
    words: list[Token]
    lead: Token | None
    after_scope: bool


@dataclass(frozen=True, slots=True)
class _Piece:
    blank: tuple[int, int]
    phrase: tuple[int, int]
    shown: tuple[int, int]


def _items(phrase: str, intake: ScopeIntake | None) -> list[_Item]:
    """Split at commas and coordinators, outside the phrases stating the part's provider scope."""
    scopes = scope_phrase_spans(phrase, intake)
    items: list[_Item] = []
    words: list[Token] = []
    lead: Token | None = None
    after_scope = in_scope_noun = False
    previous_end = 0

    def close() -> None:
        nonlocal words, lead, after_scope
        if words:
            items.append(_Item(words, lead, after_scope))
            words, lead, after_scope = [], None, False

    for token in word_tokens(phrase):
        comma = "," in phrase[previous_end : token.start]
        previous_end = token.end
        coordinator = token.text.casefold() in _COORDINATORS
        if any(start <= token.start < end for start, end in scopes):
            # A coordinator before a scope phrase joins it to the item before, so it stays.
            close()
            lead = None
            after_scope = in_scope_noun = True
            continue
        if in_scope_noun and not (coordinator or comma):
            continue
        in_scope_noun = False
        if coordinator:
            close()
            lead = token
            continue
        if comma:
            close()
        words.append(token)
    close()
    return items


def _pieces(phrase: str, intake: ScopeIntake | None, left_words: frozenset[str]) -> list[_Piece]:
    """One stretch per negation cue, its items sharing it.

    Words with no cue, as in "and all humanitarian aid", join the stretch before. An item after an
    applied scope phrase quotes only what its blank removes, never the scope.
    """

    def own_cue(item: _Item) -> bool:
        first = next(
            (word for word in item.words if word.text.casefold() in left_words), item.words[0]
        )
        return bool(NEGATION_CUE.search(phrase, item.words[0].start, first.start))

    groups: list[list[_Item]] = []
    for item in _items(phrase, intake):
        if not groups or item.after_scope or own_cue(item):
            groups.append([item])
        else:
            groups[-1].append(item)
    pieces: list[_Piece] = []
    for group in groups:
        first = group[0]
        shown = (first.words[0].start, group[-1].words[-1].end)
        blank = (first.lead.start if first.lead is not None else shown[0], shown[1])
        cued = own_cue(first) or not first.after_scope
        pieces.append(_Piece(blank=blank, phrase=shown if cued else blank, shown=shown))
    return pieces


def _left_out_words(left_out: list[str], shown: str, *, whole: bool) -> list[str]:
    if whole:
        return left_out
    kept = {token.text.casefold() for token in word_tokens(shown)}
    items = [
        thing
        for thing in left_out
        if (tokens := word_tokens(thing)) and all(t.text.casefold() in kept for t in tokens)
    ]
    return items or [
        token.text
        for thing in left_out
        for token in word_tokens(thing)
        if token.text.casefold() in kept
    ]


@dataclass(frozen=True, slots=True)
class _Located:
    """One item of a read phrase at one of its occurrences.

    `span` is set only when the query first writes it inside the phrase. `named_as` has the forms
    written as a source name, wherever they lie.
    """

    item: ExcludedItem
    span: tuple[int, int] | None
    words: str
    written: bool
    outside: bool = False
    named_as: tuple[str, ...] = ()
    at: int | None = None

    @property
    def counts(self) -> bool:
        """An item the read calls other, written only outside the phrase, is disclosed
        independently.
        """
        return not (self.outside and self.item.kind == "other")


def _locate(
    item: ExcludedItem, text: str, phrase: tuple[int, int], fold: Callable[[str], str]
) -> _Located:
    """`item` read at the occurrence `phrase`.

    The item belongs to the exclusion the read put it in, wherever the query writes it, so word
    order does not decide what is left out. Position decides only what the stretch judges.
    """
    start, end = phrase
    words = fold(item.span)
    found = _find(words, text) if words else []
    named_as = (
        tuple(dict.fromkeys(text[s:e] for s, e in found if written_as_source(text[s:e])))
        if item.kind != "other"
        else ()
    )
    first = next(((s, e) for s, e in found if s >= start), None)
    if first is not None and first[0] < end:
        clipped = (first[0], min(first[1], end))
        return _Located(
            item,
            clipped,
            text[clipped[0] : clipped[1]],
            written=True,
            named_as=named_as,
            at=clipped[0],
        )
    return _Located(
        item,
        None,
        words,
        written=bool(found),
        outside=bool(found),
        named_as=named_as,
        at=found[0][0] if found else None,
    )


def _unplaced(item: ExcludedItem, text: str, fold: Callable[[str], str]) -> _Located:
    """An item with no occurrence of its phrase blanks nothing but still names its source, because
    the items decide the scope.
    """
    words = fold(item.span)
    found = _find(words, text) if words else []
    named_as = (
        tuple(dict.fromkeys(text[s:e] for s, e in found if written_as_source(text[s:e])))
        if item.kind != "other"
        else ()
    )
    return _Located(
        item, None, words, written=bool(found), named_as=named_as, at=found[0][0] if found else None
    )


def _excluded_sources(
    items: Sequence[_Located], dictionary: SourceDictionary | None
) -> tuple[tuple[ExcludedSource, ...], bool]:
    """The sources `items` name, and whether every item names one.

    Ordered by the query, never by the read, so a part's cap on source mentions drops the same one
    from any read.
    """
    if dictionary is None:
        return (), False
    named: list[tuple[tuple[bool, int, tuple[str, ...], str], ExcludedSource]] = []
    every = bool(items)
    for located in items:
        source = next(
            (
                resolved
                for written in located.named_as
                if (resolved := _resolved(located.item, written, dictionary)) is not None
            ),
            None,
        )
        if source is None:
            every = False
            continue
        order = (located.at is None, located.at or 0, source.refs, source.span.casefold())
        named.append((order, replace(source, inside=located.span is not None)))
    found: dict[tuple[str, ...], ExcludedSource] = {}
    for _, source in sorted(named, key=lambda pair: pair[0]):
        found.setdefault(source.refs, source)
    return tuple(found.values()), every and bool(found)


def _resolved(
    item: ExcludedItem, written: str, dictionary: SourceDictionary
) -> ExcludedSource | None:
    """The source named by the words, else by the English name less articles and data words.

    A short name must be written in capitals, so the French article "un" is not the UN.
    """
    if not written_as_source(written):
        return None
    name = english_source_name(normalise_query(item.text))
    for words in (written, name):
        if not words or not written_as_source(words):
            continue
        named = match_source_words(dictionary, words)
        members = named.members if isinstance(named, SourceCollection) else named
        if members:
            organisation = item.kind == "organisation"
            return ExcludedSource(
                text=words,
                name=item.text,
                span=written,
                refs=tuple(reference.ref for reference in members),
                organisation=organisation,
                publisher=item.publisher,
                parties=(
                    organisations_named(name) or organisations_named(normalise_source_text(written))
                    if organisation
                    else frozenset()
                ),
            )
    return None


def admit_exclusions(
    query: str, read: ExclusionRead, *, sources: SourceDictionary | None = None
) -> QueryReading:
    return _admit(query, read, sources=sources)


def _admit(
    query: str, read: ExclusionRead, *, sources: SourceDictionary | None = None
) -> QueryReading:
    """Blank every occurrence of each admitted stretch with ";".

    A stretch is admitted when it occurs as whole words, is shorter than the query, lies in no code,
    measure or party label (a phrase without a negation cue is exempt), and something outlives the
    provider-scope phrases, which their reader takes. The phrase decides the blank and the items the
    scope. A stretch the query does not write as read is kept unblanked, so the answer discloses it.
    """
    if not read.exclusions:
        return QueryReading(text=query)
    base = _base(query)
    normal = base.text
    read = _places_kept(read, base.fold)
    (intake,) = part_scope_intakes(message=normal, part_texts=[normal])
    # Keyed casefolded, so one stretch written in two cases is quoted once.
    quoted: dict[str, str] = {}
    shown: dict[str, str] = {}
    # What each stretch leaves out at each blank; the range is None when unblanked.
    things: dict[tuple[str, tuple[int, int] | None], list[str]] = {}
    held: dict[tuple[str, tuple[int, int] | None], list[_Located]] = {}
    for exclusion, occurrences in _occurrences(read, normal, base.fold):
        phrase = base.fold(exclusion.phrase) if exclusion is not None else ""
        if exclusion is None:
            readings = [(occurrence, []) for occurrence in occurrences]
            phrase = normal[slice(*occurrences[0])]
        elif occurrences:
            readings = [
                (
                    occurrence,
                    [_locate(item, normal, occurrence, base.fold) for item in exclusion.items],
                )
                for occurrence in occurrences
            ]
        else:
            readings = [(None, [_unplaced(item, normal, base.fold) for item in exclusion.items])]
        items = exclusion.items if exclusion is not None else []
        for index in range(len(items)):
            if not any(located[index].counts for _, located in readings):
                # The reading reads these words, so the item cannot be left out: disclose it alone.
                words = readings[0][1][index].words
                record = (words.casefold(), None)
                quoted.setdefault(record[0], words)
                shown.setdefault(record[0], words)
                things.setdefault(record, []).append(words)
                held.setdefault(record, [])
        for occurrence, located in readings:
            text = phrase if occurrence is None else normal[slice(*occurrence)]
            origin = 0 if occurrence is None else occurrence[0]
            inside = [item for item in located if item.counts and not item.outside]
            spans = list(dict.fromkeys(item.words for item in inside if item.words))
            left_words = frozenset(
                token.text.casefold() for words in spans for token in word_tokens(words)
            )
            pieces = _pieces(text, intake, left_words)
            for index, piece in enumerate(pieces):
                stretch = text[slice(*piece.phrase)]
                key = stretch.casefold()
                quoted.setdefault(key, stretch)
                words = shown.setdefault(key, text[slice(*piece.shown)])
                record = (
                    key,
                    None
                    if occurrence is None
                    else (origin + piece.blank[0], origin + piece.blank[1]),
                )
                own = [item for item in inside if _piece_of(item, origin, pieces) == index]
                things.setdefault(record, []).extend(
                    _left_out_words(
                        list(dict.fromkeys(item.words for item in own if item.words)),
                        words,
                        whole=piece.blank == (0, len(text)),
                    )
                )
                held.setdefault(record, []).extend(
                    item
                    for item in located
                    if item.counts and _piece_of(item, origin, pieces) == index
                )
    if not things:
        return QueryReading(text=query)
    stretches: dict[
        tuple[str, tuple[str, ...], tuple[ExcludedSource, ...], bool], list[tuple[int, int]]
    ] = {}
    for (key, blank), words in things.items():
        ranges = stretches.setdefault(
            (key, _distinct(words), *_excluded_sources(held[(key, blank)], sources)), []
        )
        if blank is not None:
            ranges.append(blank)
    if not any(stretches.values()):
        return QueryReading(
            text=query,
            left_out=tuple(
                LeftOut(quoted[key], words, (), shown[key], named, alone)
                for key, words, named, alone in stretches
            ),
        )

    starts, ends, source = base.starts, base.ends, base.source
    blanks: list[tuple[int, int]] = []
    for start, end in sorted(
        (starts[s], ends[e - 1]) for spans in stretches.values() for s, e in spans
    ):
        if blanks and start < blanks[-1][1]:
            blanks[-1] = (blanks[-1][0], max(end, blanks[-1][1]))
        else:
            blanks.append((start, end))
    pieces_out: list[str] = []
    offset = 0
    at: dict[int, int] = {}
    for start, end in blanks:
        pieces_out.append(source[offset:start])
        at[start] = sum(map(len, pieces_out))
        pieces_out.append(";")
        offset = end
    pieces_out.append(source[offset:])

    def blanks_of(spans: Sequence[tuple[int, int]]) -> tuple[int, ...]:
        firsts = sorted(starts[s] for s, _ in spans)
        return tuple(
            dict.fromkeys(
                next(at[start] for start, end in blanks if start <= first < end) for first in firsts
            )
        )

    return QueryReading(
        text="".join(pieces_out),
        left_out=tuple(
            LeftOut(quoted[key], words, blanks_of(spans), shown[key], named, alone)
            for (key, words, named, alone), spans in stretches.items()
        ),
    )


def _places_kept(read: ExclusionRead, fold: Callable[[str], str]) -> ExclusionRead:
    """End each phrase before places named after what it leaves out, so the blank never hides a
    party: "excluding standard grants from France" keeps France. A place that is the item stays.
    """
    exclusions = []
    for exclusion in read.exclusions:
        phrase = fold(exclusion.phrase)
        cut = _place_tail(phrase, [fold(item.span) for item in exclusion.items])
        exclusions.append(
            exclusion
            if cut is None
            else exclusion.model_copy(update={"phrase": phrase[:cut].rstrip(" ,;:")})
        )
    return read.model_copy(update={"exclusions": exclusions})


def _place_tail(phrase: str, spans: Sequence[str]) -> int | None:
    """The offset where a tail of function words and place names starts, after an item word."""
    tokens = word_tokens(phrase)
    longest = longest_geo_name_tokens()
    for words in spans:
        found = _find(words, phrase) if words else []
        if not found:
            continue
        start, end = found[0]
        content = False
        for index, token in enumerate(tokens):
            if token.start < start or token.start >= end:
                continue
            function = token.text.casefold() in FUNCTION_WORDS
            if function and content and _places_only(phrase, tokens[index:], longest):
                return token.start
            content = content or not function
    return None


def _places_only(phrase: str, tokens: Sequence[Token], longest: int) -> bool:
    places = 0
    index = 0
    while index < len(tokens):
        if tokens[index].text.casefold() in FUNCTION_WORDS:
            index += 1
            continue
        stop = next(
            (
                stop
                for stop in range(min(len(tokens), index + longest), index, -1)
                if names_a_geo_place(phrase[tokens[index].start : tokens[stop - 1].end])
            ),
            None,
        )
        if stop is None:
            return False
        places += 1
        index = stop
    return places > 0


def _occurrences(
    read: ExclusionRead, normal: str, fold: Callable[[str], str]
) -> list[tuple[Exclusion | None, list[tuple[int, int]]]]:
    """Pair each admitted exclusion with the occurrences it takes, in the read's order, never word
    order.

    - An occurrence inside a longer admitted phrase belongs to that phrase.
    - Phrases written alike take occurrences in turn, and a lone one takes all.
    - An exclusion left without one is absorbed if the others have its items, else disclosed.
    - A leftover occurrence is blanked and leaves out nothing.
    """
    admitted: list[tuple[Exclusion, str, list[tuple[int, int]]]] = []
    labels: tuple[tuple[int, int], ...] | None = None
    for exclusion in read.exclusions:
        phrase = fold(exclusion.phrase)
        if not phrase or len(phrase) >= len(normal):
            continue
        found = _find(phrase, normal)
        if found and NEGATION_CUE.search(phrase):
            if labels is None:
                labels = label_runs(normal, get_index(), get_measure_index())
            if any(lo <= s and e <= hi for s, e in found for lo, hi in labels):
                continue
        admitted.append((exclusion, phrase.casefold(), found))
    every = {occurrence for _, _, found in admitted for occurrence in found}

    def enclosing(occurrence: tuple[int, int]) -> list[tuple[int, int]]:
        start, end = occurrence
        return [(s, e) for s, e in every if s <= start and end <= e and e - s > end - start]

    free = {
        words: [occurrence for occurrence in found if not enclosing(occurrence)]
        for _, words, found in admitted
    }
    alike = Counter(words for _, words, found in admitted if found)
    taken: dict[str, int] = {}
    out: list[tuple[Exclusion | None, list[tuple[int, int]]]] = []
    for exclusion, words, found in admitted:
        if not found:
            out.append((exclusion, []))
            continue
        if not free[words]:
            outer = {occurrence for each in found for occurrence in enclosing(each)}
            holders = [other for other, _, taken_by in admitted if outer & set(taken_by)]
            if not _held_by(exclusion, holders):
                out.append((exclusion, []))
            continue
        if alike[words] == 1:
            out.append((exclusion, free[words]))
            continue
        k = taken.get(words, 0)
        taken[words] = k + 1
        if k < len(free[words]):
            out.append((exclusion, free[words][k : k + 1]))
            continue
        holders = [
            other
            for other, _ in out
            if other is not None and fold(other.phrase).casefold() == words
        ]
        if not _held_by(exclusion, holders):
            out.append((exclusion, []))
    for words, count in taken.items():
        out.extend((None, [occurrence]) for occurrence in free[words][count:])
    return out


def _held_by(exclusion: Exclusion, holders: Sequence[Exclusion]) -> bool:
    held = {
        name.casefold()
        for other in holders
        for item in other.items
        for name in (item.span, item.text)
    }
    return all(
        item.span.casefold() in held or item.text.casefold() in held for item in exclusion.items
    )


def _piece_of(item: _Located, origin: int, pieces: Sequence[_Piece]) -> int:
    if item.span is None:
        return len(pieces) - 1 if item.outside else 0
    offset = item.span[0] - origin
    return next(
        (index for index, piece in enumerate(pieces) if piece.shown[0] <= offset < piece.shown[1]),
        0,
    )


def _distinct(words: Sequence[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(words))
