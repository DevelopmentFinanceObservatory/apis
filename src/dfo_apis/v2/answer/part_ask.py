"""The phrases a route 4 part states in its members and not in its words:
`unwritten_phrases`, and `NotAskable` for a v1 re-ask that a route 4 body cannot state.

A part's `qualifiers`, `breakdowns` and `purpose_codes` each read as a phrase acting on its
measure (`parsed_fields.read_qualifiers`): a qualifier as written, a breakdown as
"by <breakdown>", a purpose code as "purpose code <number>". A place the part leaves out
reads as "except <place>". The engine finds a left-out phrase or place in the request's
query (`parsed_fields.parsed_exclusions`), so the query writes each phrase the part's
`text` does not already write, and none twice.

A `quantity.base` counts only where the part's `text` writes its words
(`ParsedQuantity.base`), so a base the text does not write is a qualifier left unapplied
(`unwritten_base`), which the v2 answer warns of on that part.
"""

from collections.abc import Mapping
from typing import Any

from dfo_apis.search.reading.words.word_runs import writes_words
from search.engine.entry.parsed_fields import PURPOSE_PHRASE


class NotAskable(ValueError):
    """A v1 re-ask that a route 4 body cannot state without dropping a pin."""


def unwritten_phrases(part: Mapping[str, Any]) -> list[str]:
    """The phrases the route 4 `part` states in its members that its `text` does not write
    as whole words, compared casefolded (`word_runs.writes_words`), in member order and
    each once."""
    text = part["text"]
    phrases = [
        *part.get("qualifiers", ()),
        *(f"by {breakdown}" for breakdown in part.get("breakdowns", ())),
        *(f"{PURPOSE_PHRASE} {code}" for code in part.get("purpose_codes", ())),
        *(f"except {row['text']}" for row in part.get("entities", ()) if row.get("exclude")),
    ]
    return [phrase for phrase in dict.fromkeys(phrases) if not writes_words(text, phrase)]


def unwritten_base(part: Mapping[str, Any]) -> str | None:
    """The `quantity.base` of the route 4 `part` whose words its `text` does not write, or
    `None`."""
    base = (part.get("quantity") or {}).get("base")
    return base if base is not None and not writes_words(part["text"], base) else None
