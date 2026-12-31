"""The codes the raw query names outside the words the part reads otherwise.

A code read from the raw query that names only some of the words of a place the part
resolves is a word of the place's name: "unspecified" in "developing countries
unspecified" is the place's, not CRS purpose 998. A code whose words run past the place
keeps its reading, so "regional aid to least developed countries" is DAC2a aid type 299
though "least developed countries" is a place. A code naming the whole place keeps its
reading only where the place is not the part's provider: DAC1 aid type 2102 is a provider's
contribution to the EU institutions, so "contributions to EU institutions" reads it and
"budget support from EU institutions", which names them as the provider, does not. A name of
`SECTOR_CHOICES` whose codes the part posts holds its words in the same way: "education" of
"secondary education" is not CRS purpose 110. Every reader of the raw query's codes reads them
through `outside_places`, the value support check through `inside_places`, and the no-vocabulary
scan skips each place's span (`place_spans`).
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
    """The character range of a span of the query naming a place, and whether a code naming
    all of its words is the place's too (`whole`), as it is for the part's provider."""

    start: int
    end: int
    whole: bool


type Spans = tuple[PlaceSpan, ...]


def provider_texts(state: ResolveState) -> tuple[str, ...]:
    """The texts naming the places the part directs to the origin end: each name, and the
    request's words for it (`ResolveState.entity_words`)."""
    names = [place.name for place in state.frame.places if place.direction == "origin"]
    return (*names, *(state.entity_words[name] for name in names if name in state.entity_words))


def place_spans(
    text: str | None, places: Iterable[str], *, providers: Collection[str] = ()
) -> Spans:
    """Each span of `text` naming one of `places` (`token_occurrences`), marked a
    provider's when `providers` has its place, none for no text."""
    if not text:
        return ()
    tokens = tokenize(text)
    return tuple(
        PlaceSpan(start, end, place in providers)
        for place in dict.fromkeys(places)
        for start, end in token_occurrences(tokens, place)
    )


def inside_places(start: int | None, end: int | None, spans: Spans) -> bool:
    """Whether the range `start` to `end` lies inside one of `spans` and covers less of it,
    or covers all of a `whole` span. A range with no offsets lies inside none."""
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
    """`reading` of the raw query less each span, match and tie lying in one of `spans`,
    the part's place names (`inside_places`), in every code system and in each
    vocabulary."""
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
    """`readings` of the raw query less each lying in one of `spans` (`inside_places`)."""
    return tuple(r for r in readings if _outside(r.code, spans))
