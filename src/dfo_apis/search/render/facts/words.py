"""Content words of a text, for comparing two phrasings."""

from __future__ import annotations

import string

FUNCTION_WORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "of",
        "in",
        "on",
        "for",
        "to",
        "and",
        "or",
        "per",
        "by",
        "with",
        "as",
        "at",
        "from",
    }
)


def content_words(text: str) -> frozenset[str]:
    """Split on whitespace only, so "Core/general" stays one word."""
    words: set[str] = set()
    for word in text.lower().split():
        core = word.strip(string.punctuation)
        if core and core not in FUNCTION_WORDS:
            words.add(core)
    return frozenset(words)
