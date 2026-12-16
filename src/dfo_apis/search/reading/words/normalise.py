from __future__ import annotations

import re
import unicodedata

_INTERNAL_WHITESPACE = re.compile(r"\s+")


def normalise_query(query: str) -> str:
    """NFKC-normalise, strip, and collapse whitespace while preserving case.

    Layer 1 preserves case because extraction can depend on it. Layer 2 can
    still share results when case variants produce the same extraction.
    """
    return _INTERNAL_WHITESPACE.sub(" ", unicodedata.normalize("NFKC", query).strip())
