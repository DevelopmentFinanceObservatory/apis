"""The corrections of a reader's reading, in order: `CORRECTIONS`. A reader can lose, invent or
misfile a word, and the step that owns the field puts it right. Posted parts run only the steps
marked `posted`.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping, Sequence
from typing import Literal, NamedTuple

from dfo_apis.search.models.parts.envelope import Warning
from dfo_apis.search.models.request import (
    PARSED_MAX_VARIABLE_TEXT_CHARS,
    ParsedDate,
    ParsedPart,
)
from dfo_apis.search.reading.matches.qualifier_lookup import COMPARISON_CONNECTIVES
from dfo_apis.search.reading.matches.source_spans import read_sources, unclaimed_stretches
from dfo_apis.search.reading.words.function_words import TIME_WORDS
from dfo_apis.search.reading.words.word_runs import folded_words
from dfo_apis.search.retrieval.plans.read_plan import current_year
from dfo_data_tools.platform.vocabulary.whole_sets import class_noun_axis
from search.engine.entry.correction_tally import note_corrected
from search.engine.entry.currency_words import with_written_currencies
from search.engine.entry.interpreted import ReaderContext, Reading
from search.engine.entry.listed_sectors import sectors_left_out, with_listed_sectors
from search.engine.entry.operations import read_operations, with_operations
from search.engine.entry.parsed_fields import (
    part_dates,
    with_currency_qualifier,
    with_known_sources,
    with_local_currency,
    with_price_basis,
    with_unit_qualifiers,
)
from search.engine.entry.parser_parts import with_open_sides, with_sides_asked
from search.engine.entry.part_caps import most_parts, within_caps
from search.engine.entry.question_words import PLAIN_WORDS, QuestionWords, question_words
from search.engine.entry.sector_words import (
    asks_for_aid,
    compared_sectors,
    with_compared_apart,
    with_sector_words,
    with_written_codes,
)
from search.engine.region.state import qualifier_dropped_warning
from search.engine.sector_choices import with_added_codes

# Words that say when beside `TIME_WORDS`, or that ask for years to come.
_WHEN_WORDS = TIME_WORDS | {
    "after", "ago", "before", "currently", "during", "expected", "forecast", "forecasts", "future",
    "previous", "projected", "projection", "projections", "recently", "since", "this", "until",
    "when", "will",
}  # fmt: skip


type Parts = Sequence[ParsedPart]


class Step(NamedTuple):
    """A correction of the `field` it owns, which returns the parts it is given corrected, and what
    it says beside them. `name` is what a search's log line calls it where it changes a part
    (`correction_tally`). `posted` steps run on a request with parts too."""

    name: str
    field: str
    run: Callable[[QuestionWords, Reading], Parts | Reading]
    posted: bool = False


def _parts(correct: Callable[[QuestionWords, Parts], Parts]) -> Callable[..., Parts]:
    return lambda words, reading: correct(words, reading.parts)


def _each(correct: Callable[[ParsedPart], ParsedPart]) -> Callable[..., Parts]:
    return lambda _, reading: [correct(part) for part in reading.parts]


def _without_invented_years(words: QuestionWords, reading: Reading) -> Parts:
    """Drop each single year the question neither writes nor hints at, which a reader can give a
    question without a time. Any unheld word that may be the hint keeps every year.
    """
    parts = reading.parts
    if not any(_year(date) for part in parts for date in part.dates or ()):
        return parts
    claimed = [*words.claimed(parts), *(mention.text for mention in words.currencies)]
    timeless = {word for text in claimed for word in folded_words(text)} | PLAIN_WORDS
    if any(
        word in _WHEN_WORDS
        or not (word in timeless or word.isdigit() or class_noun_axis(word) is not None)
        for word in folded_words(words.query)
    ):
        return parts

    def given(date: ParsedDate) -> bool:
        year = _year(date)
        return year is None or not words.numbers.isdisjoint({year, year % 100})

    return [
        part.model_copy(
            update={"dates": [date for date in part.dates or () if given(date)] or None}
        )
        for part in parts
    ]


def _year(date: ParsedDate) -> int | None:
    return (date.start or date.end) if date.kind == "point" else None


def _currencies(words: QuestionWords, reading: Reading) -> Reading:
    parts, unread = with_written_currencies(words, reading.parts)
    return dataclasses.replace(reading, parts=parts, unread=unread)


def _sectors(words: QuestionWords, reading: Reading) -> Reading:
    parts, unapplied, left = with_sector_words(words, with_listed_sectors(words, reading.parts))
    missing = sectors_left_out(words, parts, [text for own in (*unapplied, *left) for text in own])
    for part, own in zip(parts, left, strict=True):
        own += missing if asks_for_aid(part) else []
    return dataclasses.replace(
        reading,
        parts=parts,
        unapplied=tuple(map(tuple, unapplied)),
        unread_sectors=tuple(map(tuple, left)),
    )


def _compared(words: QuestionWords, reading: Reading) -> Reading:
    posted = reading.posted
    sources = read_sources(words.query, [part.variable_text for part in posted])
    sectors = compared_sectors(words, posted)
    unclaimed = unclaimed_stretches(
        words.query,
        claimed=words.claimed([*posted, *reading.parts]),
        read_connectives=sources.read_connectives | sectors.connectives,
    )
    read = []
    for part, own, marked in zip(reading.parts, posted, sources.separate, strict=True):
        if marked or not sectors.codes.isdisjoint(own.purpose_codes):
            said = [q for q in part.qualifiers if q.casefold() not in COMPARISON_CONNECTIVES]
            part = part.model_copy(update={"separate": True, "qualifiers": said})
        read.append(part)
    return dataclasses.replace(reading, parts=read, unclaimed=unclaimed)


def _open_sides(_: QuestionWords, reading: Reading) -> Reading:
    opened = [with_open_sides(part) for part in reading.parts]
    every_place = frozenset(i for i, (_, named) in enumerate(opened) if named)
    return dataclasses.replace(reading, parts=[part for part, _ in opened], every_place=every_place)


def _with_and(part: ParsedPart) -> ParsedPart:
    """Names of codes write "&" as "and"."""
    measure = part.variable_text.replace(" & ", " and ")
    if len(measure) > PARSED_MAX_VARIABLE_TEXT_CHARS:
        return part
    return part.model_copy(update={"variable_text": measure})


def _with_derived_operations(words: QuestionWords, reading: Reading) -> Parts:
    """So a repost asks for the same without the question's words."""
    year, parts = current_year(), reading.parts
    dates = [part_dates(part, current_year=year) for part in parts]
    derived = read_operations(parts, dates, query=words.query, read=True, today_year=year)
    return [
        with_operations(part, [op for op in read.operations if op.verb != "share_of"])
        for part, read in zip(parts, derived, strict=True)
    ]


def _with_codes_once(part: ParsedPart) -> ParsedPart:
    said = [text for text in part.qualifiers if text.strip() not in part.purpose_codes]
    return part.model_copy(update={"qualifiers": said})


def _within_caps(_: QuestionWords, reading: Reading) -> Reading:
    capped = [within_caps(part) for part in reading.parts]
    return dataclasses.replace(
        reading, parts=[part for part, _ in capped], cut=tuple(cut for _, cut in capped)
    )


CORRECTIONS: Mapping[Literal["read", "asked", "normal"], tuple[Step, ...]] = {
    "read": (
        # First, on the reader's fields: a word a later step claims may be the hint.
        Step("invented_years", "dates", _without_invented_years),
        Step("written_codes", "purpose_codes", _parts(with_written_codes)),
        # After the codes the question writes, which it can compare.
        Step(
            "compared_sectors_apart",
            "separate",
            lambda words, own: with_compared_apart(words, own.parts, most=most_parts()),
        ),
        # After the parts are apart: each takes the currency at its position.
        Step("written_currencies", "unit", _currencies),
    ),
    "asked": (
        Step("sector_words", "variable_text", _sectors),
        # After the sectors, whose words are claimed only once a part has them.
        Step("compared_parts", "separate", _compared),
        Step("open_sides", "entities", _open_sides),
        # After the entities, which open the sides this step states in the question's word.
        Step(
            "sides_asked",
            "open_roles",
            lambda words, own: with_sides_asked(words, own.parts, posted=own.posted),
        ),
    ),
    # A part in the normal form stays as it is and is also its restatement.
    "normal": (
        Step("local_currency", "unit", _parts(with_local_currency)),
        # Before the unit's qualifiers are read, so a currency the measure is held in is one of
        # them.
        Step(
            "currency_qualifier",
            "unit",
            lambda words, own: [
                with_currency_qualifier(words, part, unclaimed=own.unclaimed) for part in own.parts
            ],
        ),
        Step(
            "unit_qualifiers",
            "qualifiers",
            _each(lambda part: with_unit_qualifiers(part, current_year=current_year())),
        ),
        # After the qualifiers, which can state the prices.
        Step("price_basis", "unit", _each(with_price_basis)),
        Step("written_and", "variable_text", _each(_with_and)),
        Step("unlisted_sources", "sources", _each(with_known_sources)),
        # After the qualifiers and dates are final.
        Step("derived_operations", "operations", _with_derived_operations),
        # After each step that adds to a list.
        Step("list_caps", "qualifiers", _within_caps),
        # A client names a sector as a reader does.
        Step("added_codes", "purpose_codes", _each(with_added_codes), posted=True),
        # After the codes are final.
        Step("codes_once", "purpose_codes", _each(_with_codes_once), posted=True),
    ),
}


def _answered(reading: Reading) -> tuple[object, ...]:
    """The unclaimed words only inform a later step."""
    said = (reading.unapplied, reading.unread_sectors, reading.cut)
    return (
        [*reading.parts],
        reading.unread,
        reading.every_place,
        *([[*words] for words in each if words] for each in said),
    )


def _run(
    stage: Literal["read", "asked", "normal"], reading: Reading, *, query: str, read: bool = True
) -> Reading:
    words = question_words(query)
    for step in (step for step in CORRECTIONS[stage] if read or step.posted):
        made = step.run(words, reading)
        made = made if isinstance(made, Reading) else dataclasses.replace(reading, parts=made)
        if _answered(made) != _answered(reading):
            note_corrected(step.name)
        reading = made
    return reading


def read_parts(parts: Parts, *, query: str) -> Reading:
    return _run("read", Reading(parts), query=query)


def read_parser_query(parts: Parts, *, query: str) -> Reading:
    """`query` is the question less what it leaves out."""
    return _run("asked", Reading(parts, posted=parts), query=query)


def normalise_read(
    parts: Parts, *, reader: ReaderContext | None
) -> tuple[list[ParsedPart], list[list[Warning]]]:
    """`parts` in the normal form, with the warnings of each. Without a `reader` only `posted` steps
    run.
    """
    query, given = (reader.query, reader.reading) if reader is not None else ("", Reading())
    given = dataclasses.replace(given, parts=parts)
    reading = _run("normal", given, query=query, read=reader is not None)
    unapplied, cut = given.unapplied or [()] * len(parts), reading.cut or [[]] * len(parts)
    return [*reading.parts], [
        [*map(qualifier_dropped_warning, words), *own]
        for words, own in zip(unapplied, cut, strict=True)
    ]
