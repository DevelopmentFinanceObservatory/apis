"""Leave out a year that a reader gives and the question does not.

A reader can date a question without a time: "World Health Organisation aid to Kenya for 120" as
2026. The answer is then one year's figure, or none where that year has no data yet."""

from __future__ import annotations

import re
from collections.abc import Sequence

from dfo_apis.search.models.doors.request import ParsedDate, ParsedPart
from dfo_apis.search.reading.words.function_words import (
    AMOUNT_WORDS,
    ASKING_WORDS,
    DATA_WORDS,
    FLOW_VERBS,
    FUNCTION_WORDS,
    TIME_WORDS,
)
from dfo_apis.search.reading.words.word_runs import folded_words
from dfo_data_tools.platform.vocabulary.whole_sets import class_noun_axis
from search.engine.entry.currency_words import currency_mentions
from search.engine.entry.parser_parts import claimed_words

# Words that say when beside `TIME_WORDS`, or that ask for years to come.
_WHEN_WORDS = TIME_WORDS | {
    "after", "ago", "before", "currently", "during", "expected", "forecast", "forecasts", "future",
    "previous", "projected", "projection", "projections", "recently", "since", "this", "until",
    "when", "will",
}  # fmt: skip

# Words that say nothing of a time.
_TIMELESS_WORDS = (
    FUNCTION_WORDS | AMOUNT_WORDS | DATA_WORDS | FLOW_VERBS | ASKING_WORDS
) - _WHEN_WORDS


def without_invented_years(parts: Sequence[ParsedPart], *, query: str) -> list[ParsedPart]:
    """`parts`, a reader's of `query`, without each single year that `query` neither writes nor
    hints at.

    A word that no field of the parts holds, and that names no currency, may be the hint
    ("independence" for 1963), as may
    one that says when, so with either every year stays. So does a year whose last two digits
    `query` writes ("FY19"), and a range, which can come from an event."""
    if not any(_year(date) for part in parts for date in part.dates or ()):
        return list(parts)
    claimed = [*claimed_words(parts), *(mention.text for mention in currency_mentions(query))]
    held = {word for text in claimed for word in folded_words(text)}
    if any(
        word in _WHEN_WORDS
        or not (
            word in held | _TIMELESS_WORDS or word.isdigit() or class_noun_axis(word) is not None
        )
        for word in folded_words(query)
    ):
        return list(parts)
    written = {int(number) for number in re.findall(r"\d+", query)}

    def given(date: ParsedDate) -> bool:
        year = _year(date)
        return year is None or not written.isdisjoint({year, year % 100})

    return [
        part.model_copy(update={"dates": [date for date in part.dates if given(date)] or None})
        if part.dates
        else part
        for part in parts
    ]


def _year(date: ParsedDate) -> int | None:
    """The year of a `date` that is a single one."""
    return (date.start or date.end) if date.kind == "point" else None
