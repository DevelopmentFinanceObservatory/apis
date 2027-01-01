"""Where the raw-text door's variables sit in the raw query, and which are compared.

A reader rewrites variable text, so variables are located by content words; spans never overlap or
cross a comparison connective. Only a comparison connective marks variables separate.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import pairwise

from dfo_apis.search.reading.matches.qualifier_lookup import (
    COMPARISON_CONNECTIVES,
    joins,
)
from dfo_apis.search.reading.matches.qualifier_match import (
    governing_connectives,
)
from dfo_apis.search.reading.words.function_words import FUNCTION_WORDS
from dfo_data_tools.indexes.code_index.tokens import word_tokens


@dataclass(frozen=True, slots=True)
class VariableSpan:
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class SourceReading:
    """`separate` is parallel to the variables."""

    separate: tuple[bool, ...]
    read_connectives: frozenset[int]


def _content_words(text: str) -> set[str]:
    return {
        folded
        for token in word_tokens(text)
        if (folded := token.text.casefold()) not in FUNCTION_WORDS
    }


def locate_variables(query: str, variables: Sequence[str]) -> tuple[VariableSpan | None, ...]:
    """Each variable's span in `query`, or None.

    A variable with a unique content word starts there, so ones listed out of query order still
    locate. A span stops at a repeated word, another span's word or a comparison connective. Spans
    never overlap.
    """
    words = [_content_words(variable) for variable in variables]
    raw = word_tokens(query)
    folded = [token.text.casefold() for token in raw]
    claimed: set[int] = set()
    spans: list[VariableSpan | None] = []
    position = 0

    def first_of(wanted: set[str], since: int) -> int | None:
        return next(
            (at for at in range(since, len(raw)) if at not in claimed and folded[at] in wanted),
            None,
        )

    for i, own in enumerate(words):
        others = set().union(*(other for j, other in enumerate(words) if j != i))
        foreign = others - own
        distinct = own - others
        if distinct:
            first = first_of(distinct, position)
            if first is None:
                first = first_of(distinct, 0)
        else:
            first = first_of(own, position)
            if first is None:
                first = first_of(own, 0)
        if first is None:
            spans.append(None)
            continue
        read: set[str] = set()
        last = first
        at = first
        while at < len(raw):
            word = folded[at]
            if word in COMPARISON_CONNECTIVES and not distinct and read != own:
                restart = first_of(own, at + 1)
                if restart is None:
                    break
                first = last = at = restart
                read = set()
                continue
            if (
                at in claimed
                or word in COMPARISON_CONNECTIVES
                or word in foreign
                or word in read
                or read == own
            ):
                break
            if word in own:
                read.add(word)
                last = at
            at += 1
        if distinct:
            at = first - 1
            while at >= 0 and at not in claimed and read != own:
                word = folded[at]
                if word in own and word not in read:
                    read.add(word)
                    first = at
                elif word not in FUNCTION_WORDS:
                    break
                at -= 1
        claimed.update(range(first, last + 1))
        spans.append(VariableSpan(start=raw[first].start, end=raw[last].end))
        position = last + 1
    return tuple(spans)


def read_sources(query: str, variables: Sequence[str]) -> SourceReading:
    spans = locate_variables(query, variables)
    located = sorted(
        ((span, i) for i, span in enumerate(spans) if span is not None),
        key=lambda item: item[0].start,
    )
    ordered = [span for span, _ in located]
    counts = Counter(word for variable in variables for word in _content_words(variable))
    shared = frozenset(word for word, count in counts.items() if count > 1)
    governing = governing_connectives(query, ordered, transparent=shared)
    kinds = joins(query, ordered, governing, transparent=shared)
    compared: list[Sequence[tuple[VariableSpan, int]]] = [
        pair for pair, kind in zip(pairwise(located), kinds, strict=True) if kind == "comparison"
    ]
    for connective in governing:
        run = [item for item in located if item[0].start >= connective.governed[0]]
        if connective.kind == "comparison" and len(run) > 1:
            compared.append(run)
    separate = [False] * len(variables)
    marked: set[tuple[int, int]] = set()
    for span, i in (item for group in compared for item in group):
        separate[i] = True
        marked.add((span.start, span.end))
    read = frozenset(
        connective.start
        for connective in governing
        if connective.kind == "comparison" and connective.governed in marked
    )
    return SourceReading(separate=tuple(separate), read_connectives=read)


def unclaimed_stretches(
    query: str, *, claimed: Iterable[str], read_connectives: frozenset[int] = frozenset()
) -> tuple[str, ...]:
    """Stretches of `query` with a content word no claimed text has.

    A claimed content word or a read connective ends a stretch; a function word does not.
    """
    held = {token.text.casefold() for text in claimed for token in word_tokens(text)}
    stretches: list[str] = []
    first: int | None = None
    last = 0
    for token in word_tokens(query):
        folded = token.text.casefold()
        connective = token.start in read_connectives
        if folded in FUNCTION_WORDS and not connective:
            continue
        if connective or folded in held:
            if first is not None:
                stretches.append(query[first:last])
            first = None
            continue
        if first is None:
            first = token.start
        last = token.end
    if first is not None:
        stretches.append(query[first:last])
    return tuple(stretches)
