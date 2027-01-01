"""The stretch of a request that writes a variable phrase extraction read from it."""

from __future__ import annotations

import re

_WORD = re.compile(r"\w+(?:-\w+)*")


def request_words(text: str) -> list[str]:
    """Hyphenated compounds are one word, so "non-concessional" has no "concessional"."""
    return [word.replace("-", "") for word in _WORD.findall(text.lower())]


def written_phrase(variable: str, query_text: str | None) -> str | None:
    """The request's spelling of a phrase extraction may reorder, or None."""
    if query_text is None:
        return None
    asked = set(request_words(variable))
    words = request_words(query_text)
    held = [position for position, word in enumerate(words) if word in asked]
    if not held:
        return None
    return " ".join(words[held[0] : held[-1] + 1])
