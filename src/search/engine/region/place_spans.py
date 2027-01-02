"""Tell the codes the raw query names from words that belong to a place the part resolves.

A code naming only some of a place's words is the place's ("unspecified" in "developing countries
unspecified"). One running past the place keeps its reading. One naming the whole place keeps it
unless the place is the provider: "contributions to EU institutions" reads DAC1 aid type 2102,
"budget support from EU institutions" does not.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, NamedTuple

from dfo_apis.search.reading.matches.qualifier_match import (
    QualifierMatch,
    QualifierReadings,
    TextReading,
    VocabularyReading,
    token_occurrences,
)
from dfo_data_tools.indexes.code_index.tokens import tokenize

if TYPE_CHECKING:
    from search.engine.region.state import ResolveState


class PlaceSpan(NamedTuple):
    """`whole` marks a provider's span, where a code naming all of its words is the place's too."""

    start: int
    end: int
    whole: bool


type Spans = tuple[PlaceSpan, ...]


def provider_texts(state: ResolveState) -> tuple[str, ...]:
    names = [place.name for place in state.frame.places if place.direction == "origin"]
    return (*names, *(state.entity_words[name] for name in names if name in state.entity_words))


def place_spans(
    text: str | None, places: Iterable[str], *, providers: Collection[str] = ()
) -> Spans:
    if not text:
        return ()
    tokens = tokenize(text)
    return tuple(
        PlaceSpan(start, end, place in providers)
        for place in dict.fromkeys(places)
        for start, end in token_occurrences(tokens, place)
    )


def inside_places(start: int | None, end: int | None, spans: Spans) -> bool:
    """A range with no offsets lies inside no span."""
    if start is None or end is None:
        return False
    return any(
        span.start <= start
        and end <= span.end
        and (span.whole or (start, end) != (span.start, span.end))
        for span in spans
    )


def _outside(match: QualifierMatch, spans: Spans) -> bool:
    return not inside_places(match.start, match.end, spans)


def _reading_outside(reading: VocabularyReading, spans: Spans) -> VocabularyReading:
    return VocabularyReading(
        spans=tuple(s for s in reading.spans if not inside_places(s.start, s.end, spans)),
        matches=tuple(m for m in reading.matches if _outside(m, spans)),
        ties=tuple(t for t in reading.ties if all(_outside(row, spans) for row in t.rows)),
    )


def outside_places(reading: TextReading, spans: Spans) -> TextReading:
    if not spans:
        return reading
    return replace(
        reading,
        everywhere=_reading_outside(reading.everywhere, spans),
        by_vocabulary={
            vocabulary: _reading_outside(read, spans)
            for vocabulary, read in reading.by_vocabulary.items()
        },
    )


def readings_outside_places(
    readings: Sequence[QualifierReadings], spans: Spans
) -> tuple[QualifierReadings, ...]:
    return tuple(r for r in readings if _outside(r.code, spans))
