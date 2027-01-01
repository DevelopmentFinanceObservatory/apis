"""The stretches of a phrase that name a party the part binds, by a name Search reads it by.

The coverage rule, nomination and candidate menu count them as read, while the phrase a model reads
is unchanged.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from typing import Final

from dfo_apis.search.reading.matches.qualifier_match import read_qualifiers
from dfo_apis.search.reading.words.function_words import FUNCTION_WORDS
from dfo_apis.search.reading.words.normalise import span_occurrences
from dfo_apis.search.reading.words.unit_lexicon import (
    AMBIGUOUS_CURRENCY_NAMES,
    CURRENCY_ALIASES,
    MAX_PHRASE_WORDS,
)
from dfo_apis.search.reading.words.unit_lexicon import name_key as currency_name_key
from dfo_data_tools.indexes.code_index.model.shared import get_index, get_measure_index
from dfo_data_tools.indexes.code_index.tokens import Token, tokenize
from dfo_data_tools.indexes.entity_resolution.pack.pack import (
    geo_name_forms,
    geo_names,
    longest_geo_name_tokens,
    longest_stored_name_tokens,
    stored_name_forms,
)
from dfo_data_tools.indexes.entity_resolution.types import Group, Resolution, Resolved

type CharSpan = tuple[int, int]

_WORD_RE: Final = re.compile(r"\w+")
# A country's code can prefix these ("US$").
_CURRENCY_SYMBOLS: Final = frozenset(key for key in CURRENCY_ALIASES if len(key) == 1)
# The ending a name may take inside its token ("UK's").
_POSSESSIVE_RE: Final = re.compile(r"['\u2019]s?", re.IGNORECASE)


def _bound_dcids(resolution: Resolution) -> tuple[str, ...]:
    if isinstance(resolution, Resolved):
        return (resolution.entity.dcid,)
    if isinstance(resolution, Group):
        node = None if resolution.entity is None else resolution.entity.dcid
        return tuple(dcid for dcid in (resolution.dcid, node) if dcid is not None)
    return ()


def bound_party_spans(text: str, resolutions: Iterable[Resolution]) -> tuple[CharSpan, ...]:
    """The character ranges of `text` naming a party one of `resolutions` binds.

    Only these ranges count as read, so another copy of the same words in a longer name stays the
    phrase's alone. Matches are whole tokens, keep the name's capitals (so "us" or "au" never read
    as a party), and are rejected inside a longer name or a phrase the indexes read ("South Africa",
    "US$").
    """
    names = {
        name
        for resolution in resolutions
        for dcid in _bound_dcids(resolution)
        for name in geo_names(dcid)
        if name.casefold() not in FUNCTION_WORDS
    }
    if not names:
        return ()
    tokens = tokenize(text)
    words = list(_WORD_RE.finditer(text))
    read_phrases: list[CharSpan] | None = None
    taken: list[CharSpan] = []
    for name in sorted(names, key=lambda name: (-len(name), name)):
        for occurrence in span_occurrences(text, name):
            if not _written_as(name, occurrence.group()):
                continue
            span = _on_token_bounds(tokens, *occurrence.span())
            if span is None:
                continue
            start, end = span
            if any(start < other_end and other_start < end for other_start, other_end in taken):
                continue
            if _inside_another_name(text, words, *occurrence.span()):
                continue
            if read_phrases is None:
                read_phrases = _read_phrases(text)
            if _inside_a_read_phrase(text, words, read_phrases, *occurrence.span()):
                continue
            taken.append(span)
    return tuple(sorted(taken))


def _on_token_bounds(tokens: Sequence[Token], start: int, end: int) -> CharSpan | None:
    if not any(token.start == start for token in tokens):
        return None
    for token in tokens:
        if token.end == end:
            return start, end
        if token.start < end < token.end:
            rest = token.text[end - token.start :]
            return (start, token.end) if _POSSESSIVE_RE.fullmatch(rest) else None
    return None


def _read_phrases(text: str) -> list[CharSpan]:
    matches, ties = read_qualifiers(text, get_index(), get_measure_index())
    phrases = {match.matched_text for match in (*matches, *ties)}
    return [
        occurrence.span() for phrase in phrases for occurrence in span_occurrences(text, phrase)
    ]


def _inside_a_read_phrase(
    text: str,
    words: Sequence[re.Match[str]],
    read_phrases: Sequence[CharSpan],
    start: int,
    end: int,
) -> bool:
    if any(
        phrase_start <= start and end <= phrase_end and (phrase_start, phrase_end) != (start, end)
        for phrase_start, phrase_end in read_phrases
    ):
        return True
    if text[end : end + 1] in _CURRENCY_SYMBOLS:
        return True
    inside = [index for index, word in enumerate(words) if start <= word.start() < end]
    if not inside:
        return False
    first, last = inside[0], inside[-1]
    for begin in range(max(0, first - MAX_PHRASE_WORDS), first + 1):
        for stop in range(last, min(len(words), last + MAX_PHRASE_WORDS + 1)):
            if (begin, stop) == (first, last):
                continue
            key = currency_name_key(text[words[begin].start() : words[stop].end()])
            if key in CURRENCY_ALIASES or key in AMBIGUOUS_CURRENCY_NAMES:
                return True
    return False


def _written_as(name: str, stretch: str) -> bool:
    """Whether `stretch` keeps the capitals of `name`, and writes a code of two letters or fewer in
    capitals.
    """
    if sum(char.isalpha() for char in name) <= 2 and any(char.islower() for char in stretch):
        return False
    name_words, written = _WORD_RE.findall(name), _WORD_RE.findall(stretch)
    return all(
        word == stated
        for word, stated in zip(name_words, written, strict=True)
        if any(char.isalpha() for char in word) and not any(char.islower() for char in word)
    )


def _inside_another_name(text: str, words: Sequence[re.Match[str]], start: int, end: int) -> bool:
    """Whether the stretch lies inside a longer stored or geographic name, written as that name is."""
    inside = [index for index, word in enumerate(words) if start <= word.start() < end]
    if not inside:
        return False
    first, last = inside[0], inside[-1]
    reach = max(longest_stored_name_tokens(), longest_geo_name_tokens(), last - first + 1)
    for begin in range(max(0, last - reach + 1), first + 1):
        for stop in range(last, min(len(words), begin + reach)):
            if (begin, stop) == (first, last):
                continue
            stretch = text[words[begin].start() : words[stop].end()]
            forms = (*stored_name_forms(stretch), *geo_name_forms(stretch))
            if any(_same_words(form, stretch) and _written_as(form, stretch) for form in forms):
                return True
    return False


def _same_words(name: str, stretch: str) -> bool:
    return [word.casefold() for word in _WORD_RE.findall(name)] == [
        word.casefold() for word in _WORD_RE.findall(stretch)
    ]
