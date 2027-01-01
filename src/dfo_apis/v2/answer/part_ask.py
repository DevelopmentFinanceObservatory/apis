"""The phrases a route 4 part states in its members and not in its words.

The engine finds a left-out phrase or place in the request's query
(`parsed_fields.parsed_exclusions`), so the query writes each one, and none twice.
"""

from collections.abc import Mapping
from typing import Any

from dfo_apis.search.reading.words.word_runs import writes_words
from search.engine.entry.parsed_fields import PURPOSE_PHRASE


class NotAskable(ValueError):
    """A v1 re-ask that a route 4 body cannot state without dropping a pin."""


def unwritten_phrases(part: Mapping[str, Any]) -> list[str]:
    text = part["text"]
    phrases = [
        *(part.get("qualifiers") or ()),
        *(f"by {breakdown}" for breakdown in part.get("breakdowns") or ()),
        *(f"{PURPOSE_PHRASE} {code}" for code in part.get("purpose_codes") or ()),
        *(f"except {row['text']}" for row in part.get("entities") or () if row.get("exclude")),
    ]
    return [phrase for phrase in dict.fromkeys(phrases) if not writes_words(text, phrase)]
