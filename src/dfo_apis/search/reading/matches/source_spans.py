"""The stretches of a query that no reading of it claims (`unclaimed_stretches`)."""

from __future__ import annotations

from collections.abc import Iterable

from dfo_apis.search.reading.words.function_words import FUNCTION_WORDS
from dfo_data_tools.indexes.code_index.tokens import word_tokens


def unclaimed_stretches(
    query: str, *, claimed: Iterable[str], read_connectives: frozenset[int] = frozenset()
) -> tuple[str, ...]:
    """The stretches of `query` that have a content word absent from `claimed` text, in query
    order, each from its first such word to its last. A content word present in `claimed` text
    and a connective at `read_connectives` end a stretch; a function word does not, so
    `"attributed to donors"` stays one stretch. With "climate finance commitments",
    "Germany" and "2022" claimed, "Germany attributed climate finance commitments 2022"
    leaves the stretch "attributed"."""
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
