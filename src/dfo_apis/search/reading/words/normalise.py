from __future__ import annotations

import re
import unicodedata

_INTERNAL_WHITESPACE = re.compile(r"\s+")
WORD_RE = re.compile(r"\w+")


def normalise_query(query: str) -> str:
    """Case is kept: extraction can depend on it, and the layer-2 cache still shares case variants."""
    return _INTERNAL_WHITESPACE.sub(" ", unicodedata.normalize("NFKC", query).strip())


def span_occurrences(query: str, span: str) -> list[re.Match[str]]:
    if not span:
        return []
    return list(re.finditer(rf"(?<!\w){re.escape(span)}(?!\w)", query, flags=re.IGNORECASE))


def casefolded_words(text: str) -> list[str]:
    return [word.casefold() for word in WORD_RE.findall(text)]
