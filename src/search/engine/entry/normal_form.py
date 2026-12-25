"""Write what a reader's query states into its parts, so the parts alone say it.

A reader on the parser contract posts parts that leave some of the query's reading
implicit: a currency the query writes as the measure's qualifier, a constant-prices unit
that names the price basis, a source mention that names no source, and the operations
the door derives (`operations.read_operations`). `normalise_read` writes each into the
part's fields. Its output is the normal form: `parsed.interpret_parts` reads it, and
it is the part's restatement, so a client posting the restatement back reads what the
reader's request read (`tests/apis/search/test_reader_closure.py`).
"""

from __future__ import annotations

from collections.abc import Sequence

from dfo_apis.search.models.doors.request import (
    PARSED_MAX_VARIABLE_TEXT_CHARS,
    Operation,
    ParsedPart,
)
from dfo_apis.search.models.parts.envelope import Warning
from dfo_apis.search.reading.words.dates import is_forecast_target
from dfo_apis.search.reading.words.extracted_date import ExtractedDate
from dfo_apis.search.reading.words.time_bind import parse_time_text
from dfo_apis.search.retrieval.plans.read_plan import current_year
from search.engine.entry.currency_words import currency_mentions
from search.engine.entry.interpreted import ReaderContext
from search.engine.entry.operations import read_operations
from search.engine.entry.parsed_fields import (
    extracted_dates,
    with_currency_qualifier,
    with_local_currency,
    with_price_basis,
    with_unit_qualifiers,
    without_unmatched_sources,
)
from search.engine.entry.part_caps import within_caps
from search.engine.region.state import qualifier_dropped_warning


def normalise_read(
    parts: Sequence[ParsedPart], *, reader: ReaderContext
) -> tuple[list[ParsedPart], list[list[Warning]]]:
    """`parts`, read by `reader`, in the normal form.

    - A local currency that the query names and the reading leaves out is the parts' unit
      (`parsed_fields.with_local_currency`), unless it is what the measure is held in ("debt
      denominated in local currency").
    - A currency the query writes as the measure's qualifier joins the qualifiers
      (`parsed_fields.with_currency_qualifier`), and constant prices alone name the price
      basis "real" (`parsed_fields.with_price_basis`). A currency that the answer is shown in
      (`currency_words.currency_mentions`) stays the unit.
    - A qualifier that states only the part's unit, or its unit and its time, is read as those
      (`parsed_fields.with_unit_qualifiers`).
    - An "&" between two words of the measure is "and", as the names of codes write it.
    - An included source mention whose words name no admitted source leaves the sources
      and joins the qualifiers (`parsed_fields.without_unmatched_sources`), so the part
      warns for it as a phrase not applied in place of refusing `source_not_resolved`, as
      the raw-text door's scan does.
    - The forecast and the ranks the door derives (`operations.read_operations`) join the
      operations, and the dates a derived forecast targets leave the dates and time text
      (`with_operations`), so a repost asks for the same forecast over the same years and
      the same ranks without the query's words. A share of a sibling part is read from the
      parts alone on every door, so it is left to `parsed.interpret_parts`.

    Each step leaves a part in the normal form as it is. A part the steps grow past one of
    the door's caps keeps the first entries of that list (`part_caps.within_caps`), so it
    and its restatement stay within them, and warns for the rest, as a part does for the words of
    the query it does not apply (`ReaderContext.unapplied`). Each part's warnings come back
    beside the parts."""
    year = current_year()
    mentions = currency_mentions(reader.query)
    shown = {code for mention in mentions if mention.unit for code in mention.codes}
    held = [mention.held for mention in mentions if "local" in mention.codes]
    if not held or not all(held):
        parts = with_local_currency(parts, query=reader.query)
    normal = []
    for part in parts:
        # "In Saudi Arabian riyals" says the unit, also where a place holds a word of it.
        if part.unit is not None and part.unit.currency not in shown:
            part = with_currency_qualifier(part, unclaimed=reader.unclaimed)
        part = with_price_basis(with_unit_qualifiers(part, current_year=year))
        measure = part.variable_text.replace(" & ", " and ")
        if measure != part.variable_text and len(measure) <= PARSED_MAX_VARIABLE_TEXT_CHARS:
            part = part.model_copy(update={"variable_text": measure})
        part, unmatched = without_unmatched_sources(part)
        if unmatched:
            part = part.model_copy(update={"qualifiers": [*part.qualifiers, *unmatched]})
        normal.append(part)
    dates = [_dates(part, year=year) for part in normal]
    derived = read_operations(normal, dates, query=reader.query, read=True, today_year=year)
    capped = [
        within_caps(
            with_operations(part, tuple(op for op in read.operations if op.verb != "share_of"))
        )
        for part, read in zip(normal, derived, strict=True)
    ]
    unapplied = reader.unapplied or [()] * len(parts)
    return [part for part, _ in capped], [
        [*map(qualifier_dropped_warning, words), *warnings]
        for words, (_, warnings) in zip(unapplied, capped, strict=True)
    ]


def _dates(part: ParsedPart, *, year: int) -> list[ExtractedDate]:
    if part.dates:
        return extracted_dates(part.dates, current_year=year)
    if part.time_text:
        return parse_time_text(part.time_text, current_year=year)[0]
    return []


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
        elif part.time_text and targeted(parse_time_text(part.time_text, current_year=year)[0]):
            update["time_text"] = None
    return part.model_copy(update=update)
