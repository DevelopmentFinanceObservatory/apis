"""Parse time phrases into the ``ExtractedDate`` form used by the parsed door.
The caller passes results to ``dates.dates_to_request`` for window semantics.

Input is stripped and casefolded. Four-digit years yield points. A bounded phrase is an
optional lead, a start year, a separator and an end, and the lead fixes the separator:
``between`` takes ``and``, ``from`` takes ``to`` or ``until``, and no lead takes ``to``,
``-`` or ``–``. A year end yields an ordered range; a latest end ("the latest", "most
recent year available") yields an open-ended range, as ``since``, ``depuis``, and
``desde`` do. The latest phrase alone yields a latest entry.

Wording measured from now resolves against the caller-supplied ``current_year``. Spans
back ("last 5 years", "la última década", "au cours des dix dernières années") yield
closed ranges that include the current year and include their count of years as
``trailing_years``: they ask for the newest years with data, which the resolver
settles after reading the observations (`dates.DateRequest`). "This decade" runs from the
decade's first year to the current one and trails nothing. Spans ahead ("the next 5
years", "los próximos cinco años") start the year after the current one, so a forecast
over them targets their last year and its window leaves the data years alone. "Last
year", "this year", "so far this year" and "next year" yield single years. "The past
year" and "the last year" are one trailing year. Bare "last year" is the previous
calendar year. A count of months trails as many years as it covers, part years rounded
up, so "the last 12 months" is one year and "the last 18 months" two. A span ahead with
no count ("the coming years") names no last year and stays unparsed. The relative rows read with
accents folded and after any leading "in", "during", "over", "for" or "within" and
their Spanish and French counterparts. An English "the" stays, since it separates "the
last year" from "last year".
``TIME_TEXT_FORMS`` lists every accepted form. Counts accept digits or number words
through twenty, and the fixed vocabulary covers English, French, and Spanish.

Other phrases, including reversed ranges, return an empty list and a
``TIME_TEXT_NOT_PARSED`` warning. The request stays valid and dateless.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable
from typing import NamedTuple

from dfo_apis.search.models.parts.envelope import Warning
from dfo_apis.search.reading.words.extracted_date import ExtractedDate
from dfo_data_tools.platform.wire.diagnostics import WarningSeverity

TIME_TEXT_NOT_PARSED: str = "time_text_not_parsed"

# "latest" and "most recent" take "the" and a "year"/"available" suffix. "current" and
# "now" stand alone.
_LATEST = r"(?:(?:the\s+)?(?:latest|most\s+recent)(?:\s+year)?(?:\s+available)?|current|now)"
_LATEST_RE = re.compile(rf"^{_LATEST}$")
_BOUNDED_RE = re.compile(
    r"^(?:(?P<lead>from|between|since|depuis|desde)\s+)?(?P<start>\d{4})"
    rf"(?:\s*(?P<separator>to|until|and|-|–)\s*(?P<end>\d{{4}}|{_LATEST}))?$"
)
# The separators each lead takes; `None` is a phrase that ends at its start year, a bare
# year without a lead and an open-ended range after a "since" lead.
_SEPARATORS_BY_LEAD: dict[str | None, frozenset[str | None]] = {
    None: frozenset({None, "to", "-", "–"}),
    "from": frozenset({"to", "until"}),
    "between": frozenset({"and"}),
    "since": frozenset({None}),
    "depuis": frozenset({None}),
    "desde": frozenset({None}),
}

# Every form the grammar accepts, as the not-parsed warning lists them. `YYYY` stands
# for a four-digit year and `N` for a count in digits or words up to twenty.
TIME_TEXT_FORMS: tuple[str, ...] = (
    "YYYY",
    "YYYY to YYYY",
    "YYYY-YYYY",
    "from YYYY to YYYY",
    "from YYYY until YYYY",
    "between YYYY and YYYY",
    "YYYY to latest",
    "from YYYY to the latest",
    "between YYYY and the latest",
    "since YYYY",
    "depuis YYYY",
    "desde YYYY",
    "latest",
    "the latest",
    "latest year available",
    "most recent",
    "current",
    "now",
    "last N years",
    "past N years",
    "in the last N years",
    "within the past N years",
    "last decade",
    "past decade",
    "over the last decade",
    "the past N decades",
    "recent years",
    "the last few years",
    "the past year",
    "the last year",
    "the last N months",
    "this decade",
    "the next N years",
    "the coming N years",
    "last year",
    "this year",
    "so far this year",
    "next year",
    "los últimos N años",
    "la última década",
    "las últimas N décadas",
    "los últimos años",
    "el último año",
    "los últimos N meses",
    "esta década",
    "los próximos N años",
    "el año pasado",
    "este año",
    "en lo que va del año",
    "el próximo año",
    "au cours des N dernières années",
    "les N derniers ans",
    "derniers N ans",
    "la dernière décennie",
    "ces dernières années",
    "la dernière année",
    "les N derniers mois",
    "cette décennie",
    "dans les N prochaines années",
    "l'année dernière",
    "l'année passée",
    "cette année",
    "depuis le début de l'année",
    "l'année prochaine",
)

# Number words one to twenty in English, Spanish and French, accents folded. Larger
# counts use digits.
_NUMBER_WORDS_BY_LANGUAGE: tuple[str, ...] = (
    "one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen twenty",
    "uno dos tres cuatro cinco seis siete ocho nueve diez once doce trece catorce quince "
    "dieciseis diecisiete dieciocho diecinueve veinte",
    "un deux trois quatre cinq six sept huit neuf dix onze douze treize quatorze quinze "
    "seize dix-sept dix-huit dix-neuf vingt",
)
_NUMBER_WORDS: dict[str, int] = {
    word: count
    for words in _NUMBER_WORDS_BY_LANGUAGE
    for count, word in enumerate(words.split(), start=1)
}
_COUNT = rf"(?P<count>\d{{1,3}}|{'|'.join(_NUMBER_WORDS)})"

# Words that may open a relative wording and add nothing to its years, in any number
# and order: "in the last 5 years", "durante los últimos 10 años", "au cours des dix
# dernières années". The English rows take "the" themselves.
_RELATIVE_LEADS_RE = re.compile(
    r"^(?:(?:in|during|over|for|within|en|durante|los|las|la|el"
    r"|au\s+cours\s+des?|pendant|durant|sur|dans|les|ces)\s+)*"
)

_DECADE_YEARS = 10
# "Recent years" states no count and reads as the last five years ending at the
# current year, as do "the last few years", "los últimos años" and "ces dernières
# années".
_RECENT_YEARS = 5
_THE = r"(?:the\s+)?"


class _Span(NamedTuple):
    """A span's first and last years, and the count of newest years it asks for when it
    trails back from now (`ExtractedDate.trailing_years`)."""

    start: int
    end: int
    trailing: int | None = None


# A span from its count and the current year.
_SpanYears = Callable[[int, int], _Span]


def _back(unit_years: int) -> _SpanYears:
    """Years counted back from now, the current year included: "last 10 years" from
    2026 is 2017 to 2026, trailing 10 years."""

    def span(count: int, current_year: int) -> _Span:
        years = count * unit_years
        return _Span(current_year - years + 1, current_year, trailing=years)

    return span


def _ahead(unit_years: int) -> _SpanYears:
    """Years counted on from the year after now: "the next 5 years" from 2026 is 2027 to
    2031, so a forecast over them targets 2031."""
    return lambda count, current_year: _Span(current_year + 1, current_year + count * unit_years)


def _months_back(count: int, current_year: int) -> _Span:
    """Months counted back from now trail as many years as they cover, a part year rounded
    up: 12 months from 2026 are 2026 alone, 18 are 2025 to 2026."""
    return _back(1)(-(-count // 12), current_year)


def _this_decade(_count: int, current_year: int) -> _Span:
    """The current decade so far: 2020 to 2026 from 2026."""
    return _Span(current_year - current_year % _DECADE_YEARS, current_year)


# Each row is a span measured from now, accents folded and leads removed, and the years
# it covers. A row without a count covers one unit.
_SPAN_ROWS: tuple[tuple[str, _SpanYears], ...] = (
    (rf"{_THE}(?:last|past)\s+{_COUNT}\s+years?", _back(1)),
    (rf"{_THE}(?:last|past)\s+decade", _back(_DECADE_YEARS)),
    (rf"{_THE}(?:last|past)\s+{_COUNT}\s+decades", _back(_DECADE_YEARS)),
    (rf"{_THE}(?:recent\s+years|(?:last|past)\s+few\s+years)", _back(_RECENT_YEARS)),
    (rf"{_THE}past\s+year|the\s+last\s+year", _back(1)),
    (rf"{_THE}(?:last|past)\s+{_COUNT}\s+months?", _months_back),
    (r"this\s+decade", _this_decade),
    (rf"{_THE}(?:next|coming)\s+{_COUNT}\s+years?", _ahead(1)),
    (rf"ultimos\s+{_COUNT}\s+anos", _back(1)),
    (r"ultima\s+decada", _back(_DECADE_YEARS)),
    (rf"ultimas\s+{_COUNT}\s+decadas", _back(_DECADE_YEARS)),
    (r"ultimos\s+anos|anos\s+recientes", _back(_RECENT_YEARS)),
    (r"ultimo\s+ano", _back(1)),
    (rf"ultimos\s+{_COUNT}\s+meses", _months_back),
    (r"esta\s+decada", _this_decade),
    (rf"proximos\s+{_COUNT}\s+anos", _ahead(1)),
    (rf"{_COUNT}\s+(?:dernieres\s+annees|derniers\s+ans)", _back(1)),
    (rf"dernieres\s+{_COUNT}\s+annees", _back(1)),
    (rf"derniers\s+{_COUNT}\s+ans", _back(1)),
    (r"derniere\s+decennie", _back(_DECADE_YEARS)),
    (rf"{_COUNT}\s+dernieres\s+decennies", _back(_DECADE_YEARS)),
    (r"dernieres\s+annees|annees\s+recentes", _back(_RECENT_YEARS)),
    (r"derniere\s+annee", _back(1)),
    (rf"{_COUNT}\s+derniers\s+mois", _months_back),
    (r"cette\s+decennie", _this_decade),
    (rf"{_COUNT}\s+prochaines\s+annees", _ahead(1)),
)
_RELATIVE_SPANS = tuple((re.compile(rf"^(?:{p})$"), f) for p, f in _SPAN_ROWS)
# Each row is a single year measured from now, read like the spans, and its offset
# from the current year.
_YEAR_ROWS: tuple[tuple[str, int], ...] = (
    (r"last\s+year", -1),
    (r"(?:so\s+far\s+)?this\s+year(?:\s+so\s+far)?", 0),
    (r"next\s+year", 1),
    (r"ano\s+pasado", -1),
    (r"este\s+ano|lo\s+que\s+va\s+del?\s+ano", 0),
    (r"proximo\s+ano|ano\s+(?:proximo|que\s+viene)", 1),
    (r"l'\s*(?:annee\s+(?:derniere|passee)|an\s+dernier)", -1),
    (r"cette\s+annee|depuis\s+le\s+debut\s+de\s+l'\s*annee", 0),
    (r"l'\s*(?:annee\s+prochaine|an\s+prochain)", 1),
)
_RELATIVE_YEARS = tuple((re.compile(rf"^(?:{p})$"), o) for p, o in _YEAR_ROWS)

_WARN_SEVERITY: WarningSeverity = "warn"


def parse_time_text(text: str, *, current_year: int) -> tuple[list[ExtractedDate], Warning | None]:
    """Parse a free-form time phrase into zero or more ExtractedDate entries
    -- the same structured shape raw_text's LLM extraction produces -- so a
    caller feeds the result through dates.dates_to_request() unchanged.
    Pure and deterministic. Returns dates or a warning without I/O. ``current_year`` resolves
    wording measured from now: a span back ("last N years", "last decade", "recent years",
    "the past year") is a closed range ending at that year that trails its count of years,
    "this decade" a closed range ending at that year, a span ahead ("the next N years") a
    closed range starting the year after it, and "last year", "this year" and "next year"
    are the years before, at and after it."""
    normalised = text.strip().casefold()

    if _LATEST_RE.match(normalised):
        return [ExtractedDate(kind="latest", start=None, end=None)], None

    bounded_match = _BOUNDED_RE.match(normalised)
    if bounded_match:
        dates = _bounded_dates(
            lead=bounded_match.group("lead"),
            start=bounded_match.group("start"),
            separator=bounded_match.group("separator"),
            end=bounded_match.group("end"),
        )
        return (dates, None) if dates else ([], _not_parsed_warning(text))

    relative = _RELATIVE_LEADS_RE.sub("", fold_accents(normalised), count=1)
    for pattern, span_years in _RELATIVE_SPANS:
        if span_match := pattern.match(relative):
            token = span_match.groupdict().get("count")
            count = 1 if token is None else _resolve_span_count(token)
            if count is None:
                return [], _not_parsed_warning(text)
            span = span_years(count, current_year)
            if span.start < 1:
                # Reject spans that start before year 1.
                return [], _not_parsed_warning(text)
            date = ExtractedDate(
                kind="range",
                start=str(span.start),
                end=str(span.end),
                trailing_years=span.trailing,
            )
            return [date], None
    for pattern, offset in _RELATIVE_YEARS:
        if pattern.match(relative):
            return [ExtractedDate(kind="point", start=str(current_year + offset))], None

    return [], _not_parsed_warning(text)


# A calendar year written in free text: 1900 to 2099, outside a longer number or an amount
# ("5,2025", "2025.5"), so the year a bounded phrase starts or ends at (`_BOUNDED_RE`) reads
# alone.
_TEXT_YEAR_RE = re.compile(r"(?<![\d.,])(?:19|20)\d{2}(?!\d|[.,]\d)")
_THE_BEFORE_RE = re.compile(r"\bthe\s+$")
# "2030 Agenda" and "Agenda 2030" name a programme, not a year.
_AGENDA_BEFORE_RE = re.compile(r"\bagenda\s+$")
_AGENDA_AFTER_RE = re.compile(r"^\s+agenda\b")


def _in_text(pattern: str) -> re.Pattern[str]:
    return re.compile(rf"(?<!\w)(?:{pattern})(?!\w)")


_RELATIVE_SPANS_IN_TEXT = tuple((_in_text(p), f) for p, f in _SPAN_ROWS)
_RELATIVE_YEARS_IN_TEXT = tuple((_in_text(p), o) for p, o in _YEAR_ROWS)


def scan_named_years(text: str, *, current_year: int) -> list[int]:
    """The calendar years free text names, ascending and without repeats: each four-digit
    year, which is a point or the end of a range ("2024 to 2028" names 2024 and 2028 only),
    "last year", "this year" and "next year" resolved against ``current_year``, and the
    first and last years of a span ahead ("the next 3 years" from 2026 names 2027 and
    2029). "2030 Agenda" and "Agenda 2030" name none. A span back ("the last couple of
    years", "the past 5 years") and "the last year" name none, since they ask for the
    newest years with data. The relative wording reads in the languages
    `parse_time_text` accepts."""
    folded = fold_accents(text.casefold())
    years = {
        int(m.group())
        for m in _TEXT_YEAR_RE.finditer(folded)
        if not (
            _AGENDA_BEFORE_RE.search(folded[: m.start()])
            or _AGENDA_AFTER_RE.search(folded[m.end() :])
        )
    }
    for pattern, offset in _RELATIVE_YEARS_IN_TEXT:
        for m in pattern.finditer(folded):
            # "the last year" is a span back, not the previous calendar year.
            if not _THE_BEFORE_RE.search(folded[: m.start()]):
                years.add(current_year + offset)
    for pattern, span_years in _RELATIVE_SPANS_IN_TEXT:
        for m in pattern.finditer(folded):
            token = m.groupdict().get("count")
            count = 1 if token is None else _resolve_span_count(token)
            if count is None:
                continue
            span = span_years(count, current_year)
            if span.start > current_year:
                years.update((span.start, span.end))
    return sorted(years)


def fold_accents(text: str) -> str:
    """`text` with combining accents dropped and a typographic apostrophe made plain, so
    "últimos años" reads as "ultimos anos" and "l’année" as "l'annee"."""
    decomposed = unicodedata.normalize("NFKD", text.replace("\u2019", "'"))
    return "".join(char for char in decomposed if not unicodedata.combining(char))


# The wordings of a last year with no first: those that include the year and those that stop
# before it.
_END_ALONE_RE = re.compile(
    r"^(?:(?P<before>before|prior\s+to|avant|antes\s+de)"
    r"|(?:up\s+)?(?:to|until)|till|through|by|hasta|jusqu'(?:en|a))"
    r"\s+(?P<year>(?:1[1-9]|20)\d{2})$"
)


def last_year_alone(text: str) -> int | None:
    """The last year of a phrase that names no first one: 2015 for "until 2015" and for
    "before 2016". `parse_time_text` reads no such phrase."""
    match = _END_ALONE_RE.match(fold_accents(text.strip().casefold()))
    if match is None:
        return None
    return int(match["year"]) - (match["before"] is not None)


def _bounded_dates(
    *, lead: str | None, start: str, separator: str | None, end: str | None
) -> list[ExtractedDate]:
    """The dates a lead, start year, separator and end phrase yield, or an empty list when
    the lead does not take the separator or a year end precedes the start."""
    if separator not in _SEPARATORS_BY_LEAD[lead]:
        return []
    if separator is None and lead is None:
        return [ExtractedDate(kind="point", start=start, end=None)]
    # A "since" lead or a latest end leaves the range open.
    if end is None or not end.isdigit():
        return [ExtractedDate(kind="range", start=start, end=None)]
    if int(start) > int(end):
        return []
    return [ExtractedDate(kind="range", start=start, end=end)]


def _resolve_span_count(token: str) -> int | None:
    """A relative-span count token (a bare digit string or a number word up to twenty
    in English, Spanish or French) resolved to a positive int, or None for a zero count
    ("last 0 years" is well-formed grammar with no representable range)."""
    count = int(token) if token.isdigit() else _NUMBER_WORDS[token]
    return count if count > 0 else None


def _not_parsed_warning(text: str) -> Warning:
    return Warning(
        code=TIME_TEXT_NOT_PARSED,
        severity=_WARN_SEVERITY,
        message=(
            f"time_text {text!r} did not match any recognised date grammar "
            f"({'; '.join(repr(form) for form in TIME_TEXT_FORMS)}, where YYYY is a "
            "four-digit year and N a count); treated as dateless."
        ),
    )


# Emitted when the parsed door receives no time_text and defaults to all periods.
# Supplied text outside the grammar gets TIME_TEXT_NOT_PARSED.
TIME_WINDOW_DEFAULTED = "time_window_defaulted"


def time_window_defaulted_warning() -> Warning:
    """The time_window_defaulted warning for a part with no time_text at all."""
    return Warning(
        code=TIME_WINDOW_DEFAULTED,
        severity=_WARN_SEVERITY,
        message="No years were given, so the answer covers every year with data.",
    )
