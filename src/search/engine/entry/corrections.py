"""The corrections of a reader's reading, in their order: `CORRECTIONS`.

A reader on the parser contract can lose a word of the question, invent one, or write one in the
wrong field. Each `Step` puts one field right from the question's words (`QuestionWords`) and the
parts as the steps before it leave them, so a new correction has one place: the step that owns its
field. The steps run in three stages, since the exclusions and the resolver are read between them.

A request with parts has no reader to correct. It runs the steps marked `posted` alone.
"""

from __future__ import annotations

import dataclasses
import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from typing import Literal, NamedTuple

from dfo_apis.search.models.parts.envelope import Warning
from dfo_apis.search.models.request import (
    PARSED_MAX_VARIABLE_TEXT_CHARS,
    Operation,
    ParsedDate,
    ParsedPart,
)
from dfo_apis.search.reading.matches.qualifier_lookup import COMPARISON_CONNECTIVES
from dfo_apis.search.reading.matches.source_spans import read_sources, unclaimed_stretches
from dfo_apis.search.reading.words.dates import is_forecast_target
from dfo_apis.search.reading.words.extracted_date import ExtractedDate
from dfo_apis.search.reading.words.function_words import TIME_WORDS
from dfo_apis.search.reading.words.word_runs import folded_words
from dfo_apis.search.retrieval.plans.read_plan import current_year
from dfo_apis.search.runtime import answer_profile
from dfo_data_tools.platform.vocabulary.whole_sets import class_noun_axis
from search.engine.entry.currency_words import with_written_currencies
from search.engine.entry.interpreted import ReaderContext, Reading
from search.engine.entry.operations import read_operations
from search.engine.entry.parsed_fields import (
    extracted_dates,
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
    it says beside them. `posted` steps run on a request with parts too."""

    field: str
    run: Callable[[QuestionWords, Reading], Parts | Reading]
    posted: bool = False


def _parts(correct: Callable[[QuestionWords, Parts], Parts]) -> Callable[..., Parts]:
    """A correction that reads the words and the parts, and nothing said beside them."""
    return lambda words, reading: correct(words, reading.parts)


def _each(correct: Callable[[ParsedPart], ParsedPart]) -> Callable[..., Parts]:
    """A correction that reads one part at a time, and no word of the question."""
    return lambda _, reading: [correct(part) for part in reading.parts]


def _without_invented_years(words: QuestionWords, reading: Reading) -> Parts:
    """`parts` without each single year that the question neither writes nor hints at, which a
    reader can give a question without a time.

    A word that no field holds, and that names no currency, may be the hint ("independence" for
    1963), as may one that says when, so with either every year stays. So does a year whose last
    two digits the question writes ("FY19"), and a range, which can come from an event."""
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


_BY_YEAR = re.compile(r"\bby\s+(?:the\s+end\s+of\s+)?(\d{4})\b", re.IGNORECASE)


def _years_to_a_bound(words: QuestionWords, reading: Reading) -> Parts:
    """Each part's lone past year that the question writes only after "by" as the years up to it.
    A year to come stays the target of a forecast."""
    bounds = Counter(map(int, _BY_YEAR.findall(words.query)))
    if not bounds or not answer_profile.current().by_year_ends_window:
        return reading.parts
    written = Counter(map(int, re.findall(r"\d+", words.query)))

    def bounded(part: ParsedPart) -> ParsedPart:
        match part.dates:
            case [date] if (year := _year(date)) is not None:
                if year <= current_year() and 0 < bounds[year] == written[year]:
                    end = ParsedDate(kind="range", end=year)
                    return part.model_copy(update={"dates": [end]})
        return part

    return [bounded(part) for part in reading.parts]


def _year(date: ParsedDate) -> int | None:
    """The year of a `date` that is a single one."""
    return (date.start or date.end) if date.kind == "point" else None


def _currencies(words: QuestionWords, reading: Reading) -> Reading:
    parts, unread = with_written_currencies(words, reading.parts)
    return dataclasses.replace(reading, parts=parts, unread=unread)


def _sectors(words: QuestionWords, reading: Reading) -> Reading:
    parts, unapplied, left = with_sector_words(words, reading.parts)
    return dataclasses.replace(
        reading,
        parts=parts,
        unapplied=tuple(map(tuple, unapplied)),
        unread_sectors=tuple(map(tuple, left)),
    )


def _compared(words: QuestionWords, reading: Reading) -> Reading:
    """Each part that the question compares with another is `separate`, by the measures or the
    sectors posted, and the word that compares them is no qualifier and no unclaimed word."""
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
    """`part` with an "&" between two words of its measure as "and", which names of codes write."""
    measure = part.variable_text.replace(" & ", " and ")
    if len(measure) > PARSED_MAX_VARIABLE_TEXT_CHARS:
        return part
    return part.model_copy(update={"variable_text": measure})


def _with_derived_operations(words: QuestionWords, reading: Reading) -> Parts:
    """The parts posting the forecast and the ranks the door derives, so a repost asks for the same
    without the question's words. A share of a sibling part is read from the parts alone on every
    door, so it is left to `parsed.interpret_parts`."""
    year, parts = current_year(), reading.parts
    dates = [part_dates(part, current_year=year) for part in parts]
    derived = read_operations(parts, dates, query=words.query, read=True, today_year=year)
    return [
        with_operations(part, [op for op in read.operations if op.verb != "share_of"])
        for part, read in zip(parts, derived, strict=True)
    ]


def with_operations(part: ParsedPart, operations: Sequence[Operation]) -> ParsedPart:
    """`part` posting `operations` after those it has. A forecast among them takes the dates it
    targets out of the part's dates and time text, so the part posted back reads the
    forecast as given over the years with data. `part` itself when `operations` is
    empty."""
    if not operations:
        return part
    update: dict[str, object] = {"operations": [*part.operations, *operations]}
    if any(op.verb == "forecast" for op in operations):
        year = current_year()

        def targeted(dates: Sequence[ExtractedDate]) -> bool:
            return bool(dates) and all(is_forecast_target(d, today_year=year) for d in dates)

        if part.dates:
            kept = [
                date
                for date in part.dates
                if not targeted(extracted_dates([date], current_year=year))
            ]
            update["dates"] = kept or None
        elif targeted(part_dates(part, current_year=year)):
            update["time_text"] = None
    return part.model_copy(update=update)


def _with_codes_once(part: ParsedPart) -> ParsedPart:
    """`part` without each qualifier that is one of its purpose codes, which the code reads: "120"
    beside 120."""
    said = [text for text in part.qualifiers if text.strip() not in part.purpose_codes]
    return part.model_copy(update={"qualifiers": said})


def _within_caps(_: QuestionWords, reading: Reading) -> Reading:
    capped = [within_caps(part) for part in reading.parts]
    return dataclasses.replace(
        reading, parts=[part for part, _ in capped], cut=tuple(cut for _, cut in capped)
    )


CORRECTIONS: Mapping[Literal["read", "asked", "normal"], tuple[Step, ...]] = {
    # The reader's request, before the parsed door sees it.
    "read": (
        # First, on the reader's own fields: a word that a later step claims may be the hint.
        Step("dates", _without_invented_years),
        Step("dates", _years_to_a_bound),
        Step("purpose_codes", _parts(with_written_codes)),
        # After the codes the question writes, which it can compare.
        Step(
            "separate",
            lambda words, own: with_compared_apart(words, own.parts, most=most_parts()),
        ),
        # After the parts are apart: each takes the currency at its own place.
        Step("unit", _currencies),
    ),
    # The question with what it leaves out blanked. `parser_parts.with_sectors_read_as_places` has
    # read the entities, and `parser_parts.read_parser_parts` reads the parties that are no place
    # after these.
    "asked": (
        Step("variable_text", _sectors),
        # After the sectors, whose words are claimed only once a part has them.
        Step("separate", _compared),
        Step("entities", _open_sides),
        # After the entities, which open the sides that this step states in the question's word.
        Step(
            "open_roles", lambda words, own: with_sides_asked(words, own.parts, posted=own.posted)
        ),
    ),
    # The normal form, which states in the fields what only the question's words say. A part in it
    # stays as it is, and is its own restatement (`parsed.interpret_parts`).
    "normal": (
        Step("unit", _parts(with_local_currency)),
        # Before the unit's own qualifiers are read, so that a currency the measure is held in is
        # one of them.
        Step(
            "unit",
            lambda words, own: [
                with_currency_qualifier(words, part, unclaimed=own.unclaimed) for part in own.parts
            ],
        ),
        Step(
            "qualifiers",
            _each(lambda part: with_unit_qualifiers(part, current_year=current_year())),
        ),
        # After the qualifiers, which can state the prices.
        Step("unit", _each(with_price_basis)),
        Step("variable_text", _each(_with_and)),
        Step("sources", _each(with_known_sources)),
        # After the qualifiers and dates are final, which state them.
        Step("operations", _with_derived_operations),
        # After each step that adds to a list.
        Step("qualifiers", _within_caps),
        # On both doors: a client names a sector as a reader does.
        Step("purpose_codes", _each(with_added_codes), posted=True),
        # After the codes are final.
        Step("purpose_codes", _each(_with_codes_once), posted=True),
    ),
}


def _run(
    stage: Literal["read", "asked", "normal"], reading: Reading, *, query: str, read: bool = True
) -> Reading:
    words = question_words(query)
    for step in (step for step in CORRECTIONS[stage] if read or step.posted):
        made = step.run(words, reading)
        reading = made if isinstance(made, Reading) else dataclasses.replace(reading, parts=made)
    return reading


def read_parts(parts: Parts, *, query: str) -> Reading:
    """`parts`, a reader's of `query`, as the parsed door's request posts them."""
    return _run("read", Reading(parts), query=query)


def read_parser_query(parts: Parts, *, query: str) -> Reading:
    """`parts`, a reader's, read against `query`, the question less what it leaves out."""
    return _run("asked", Reading(parts, posted=parts), query=query)


def normalise_read(
    parts: Parts, *, reader: ReaderContext | None
) -> tuple[list[ParsedPart], list[list[Warning]]]:
    """`parts` in the normal form, and the warnings of each: for the words of the question it does
    not apply (`Reading.unapplied`), and for what is past the door's caps. Without a `reader` only
    the `posted` steps run."""
    query, given = (reader.query, reader.reading) if reader is not None else ("", Reading())
    given = dataclasses.replace(given, parts=parts)
    reading = _run("normal", given, query=query, read=reader is not None)
    unapplied, cut = given.unapplied or [()] * len(parts), reading.cut or [[]] * len(parts)
    return [*reading.parts], [
        [*map(qualifier_dropped_warning, words), *own]
        for words, own in zip(unapplied, cut, strict=True)
    ]
