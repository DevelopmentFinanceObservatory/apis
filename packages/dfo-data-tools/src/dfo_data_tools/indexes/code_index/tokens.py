"""One tokeniser for code labels and query text, and the token-sequence lookup on it.

A word is letters and digits, joined across inner hyphens, apostrophes and decimal points. Every
other visible character is a separator token. A label matches a query span when the words are equal,
casefolded, and each gap agrees: a query gap with no separator matches any label gap, and one with
separators only the same ones, so "health. Education" never reads "health education". "&" between
words is "and".
"""

from __future__ import annotations

import functools
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Literal

TokenKind = Literal["word", "sep"]

_TOKEN_RE = re.compile(
    r"(?P<word>[^\W_]+(?:(?:[-'\u2019]|(?<=\d)\.(?=\d))[^\W_]+)*)|(?P<sep>[^\w\s]|_)"
)


@dataclass(frozen=True, slots=True)
class Token:
    text: str
    kind: TokenKind
    start: int
    end: int


def _token_text(match: re.Match[str]) -> str:
    return match.group().replace("\u2019", "'")


# Longest text `tokenize` memoises. With `_KEPT_TEXTS` it bounds the memo's memory.
_KEPT_CHARS = 128
_KEPT_TEXTS = 4_096


def tokenize(text: str) -> tuple[Token, ...]:
    return _kept_tokens(text) if len(text) <= _KEPT_CHARS else _split(text)


def _split(text: str) -> tuple[Token, ...]:
    return tuple(
        Token(
            text=_token_text(match),
            kind="word" if match.lastgroup == "word" else "sep",
            start=match.start(),
            end=match.end(),
        )
        for match in _TOKEN_RE.finditer(text)
    )


_kept_tokens = functools.lru_cache(maxsize=_KEPT_TEXTS)(_split)


def word_tokens(text: str) -> tuple[Token, ...]:
    return tuple(token for token in tokenize(text) if token.kind == "word")


def words_of(text: str) -> list[str]:
    """Skips building tokens and leaves the memo of `tokenize` alone."""
    return [_token_text(match) for match in _TOKEN_RE.finditer(text) if match.lastgroup == "word"]


def singular(span: Sequence[Token]) -> tuple[Token, ...] | None:
    """The one plural limit the matcher makes. `None` for a lone character or another ending."""
    if not span:
        return None
    last = span[-1]
    if len(last.text) < 2 or not last.text.casefold().endswith("s"):
        return None
    return (
        *span[:-1],
        Token(text=last.text[:-1], kind=last.kind, start=last.start, end=last.end - 1),
    )


@dataclass(frozen=True, slots=True)
class _Key:
    words: tuple[str, ...]
    gaps: tuple[tuple[str, ...], ...]


def _key(tokens: Sequence[Token]) -> _Key | None:
    words: list[str] = []
    gaps: list[tuple[str, ...]] = []
    pending: list[str] = []
    for token in tokens:
        if token.kind == "sep":
            pending.append(token.text)
            continue
        if words:
            if "&" in pending:
                at = pending.index("&")
                gaps.append(tuple(pending[:at]))
                words.append("and")
                pending = pending[at + 1 :]
            gaps.append(tuple(pending))
        words.append(token.text.casefold())
        pending = []
    if not words:
        return None
    return _Key(words=tuple(words), gaps=tuple(gaps))


def _gaps_admit(
    label_gaps: tuple[tuple[str, ...], ...], query_gaps: tuple[tuple[str, ...], ...]
) -> bool:
    return all(
        not query_gap or query_gap == label_gap
        for label_gap, query_gap in zip(label_gaps, query_gaps, strict=True)
    )


def text_matches(label: str, tokens: Sequence[Token]) -> bool:
    label_key, query_key = _key(tokenize(label)), _key(tokens)
    return (
        label_key is not None
        and query_key is not None
        and label_key.words == query_key.words
        and _gaps_admit(label_key.gaps, query_key.gaps)
    )


class TokenLookup[T]:
    """`get` returns each matching item once, in the order of its first matching entry."""

    __slots__ = ("_by_words",)

    def __init__(self, entries: Iterable[tuple[str, T]]) -> None:
        by_words: dict[tuple[str, ...], list[tuple[tuple[tuple[str, ...], ...], T]]] = {}
        for text, item in entries:
            key = _key(tokenize(text))
            if key is not None:
                by_words.setdefault(key.words, []).append((key.gaps, item))
        self._by_words = by_words

    def get(self, tokens: Sequence[Token]) -> tuple[T, ...]:
        query = _key(tokens)
        if query is None:
            return ()
        found: dict[int, T] = {}
        for gaps, item in self._by_words.get(query.words, ()):
            if id(item) not in found and _gaps_admit(gaps, query.gaps):
                found[id(item)] = item
        return tuple(found.values())
