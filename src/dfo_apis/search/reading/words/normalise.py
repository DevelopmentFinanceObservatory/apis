from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence

_INTERNAL_WHITESPACE = re.compile(r"\s+")
WORD_RE = re.compile(r"\w+")


def normalise_query(query: str) -> str:
    """NFKC-normalise, strip, and collapse whitespace while preserving case.

    Layer 1 preserves case because extraction can depend on it. Layer 2 can
    still share results when case variants produce the same extraction.
    """
    return _INTERNAL_WHITESPACE.sub(" ", unicodedata.normalize("NFKC", query).strip())


def dedupe_stripped(values: Sequence[str]) -> list[str]:
    """Strip values and deduplicate them in first-seen order."""
    return list(dict.fromkeys(v.strip() for v in values))


def span_occurrences(query: str, span: str) -> list[re.Match[str]]:
    """Each whole occurrence of `span` in `query`, casing aside, in query order."""
    if not span:
        return []
    return list(re.finditer(rf"(?<!\w){re.escape(span)}(?!\w)", query, flags=re.IGNORECASE))


def casefolded_words(text: str) -> list[str]:
    """The casefolded words of `text`, in order."""
    return [word.casefold() for word in WORD_RE.findall(text)]
