"""Advisory heuristic for a likely entity name in variable text posted with no entities.

Capitalised common nouns can be false positives.
"""

from __future__ import annotations

import re

ENTITY_LIKE_PHRASING = "variable_text_entity_like"

_TITLE_CASE_RE = re.compile(r"[A-ZÀ-ÖØ-Þ][a-zà-öø-ÿ'\-]*$")
_STRIP_CHARS = ".,;:!?()\"'’"


def detect_entity_like_phrasing(text: str) -> str | None:
    """The first word is skipped, as sentences capitalise it."""
    words = text.split()
    for word in words[1:]:
        stripped = word.strip(_STRIP_CHARS)
        if stripped and _TITLE_CASE_RE.fullmatch(stripped):
            return stripped
    return None
