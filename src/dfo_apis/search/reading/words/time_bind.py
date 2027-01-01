"""Parse the parsed door's time phrases, in English, French and Spanish, into `ExtractedDate`.

`TIME_TEXT_FORMS` lists every accepted form; any other returns no dates and a warning, and the
request stays valid. Spans counted back include the current year and have `trailing_years`. Spans
ahead start next year and name no years without a count. "Last year" is the previous calendar year,
while "the last year" is one trailing year, so an English "the" is not stripped.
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

_LATEST = r"(?:(?:the\s+)?(?:latest|most\s+recent)(?:\s+year)?(?:\s+available)?|current|now)"
_LATEST_RE = re.compile(rf"^{_LATEST}$")
_BOUNDED_RE = re.compile(
    r"^(?:(?P<lead>from|between|since|depuis|desde)\s+)?(?P<start>\d{4})"
    rf"(?:\s*(?P<separator>to|until|and|-|–)\s*(?P<end>\d{{4}}|{_LATEST}))?$"
)
# `None` is a phrase that ends at its start year.
_SEPARATORS_BY_LEAD: dict[str | None, frozenset[str | None]] = {
    None: frozenset({None, "to", "-", "–"}),
    "from": frozenset({"to", "until"}),
    "between": frozenset({"and"}),
    "since": frozenset({None}),
    "depuis": frozenset({None}),
    "desde": frozenset({None}),
}

# `YYYY` is a four-digit year and `N` a count up to twenty in digits or words.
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

# Accents folded.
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

# The English rows take "the" themselves.
_RELATIVE_LEADS_RE = re.compile(
    r"^(?:(?:in|during|over|for|within|en|durante|los|las|la|el"
    r"|au\s+cours\s+des?|pendant|durant|sur|dans|les|ces)\s+)*"
)

_DECADE_YEARS = 10
# "Recent years" and the like read as the last five.
_RECENT_YEARS = 5
_THE = r"(?:the\s+)?"


class _Span(NamedTuple):
    start: int
    end: int
    trailing: int | None = None


_SpanYears = Callable[[int, int], _Span]


def _back(unit_years: int) -> _SpanYears:
    def span(count: int, current_year: int) -> _Span:
        years = count * unit_years
        return _Span(current_year - years + 1, current_year, trailing=years)

    return span


def _ahead(unit_years: int) -> _SpanYears:
    return lambda count, current_year: _Span(current_year + 1, current_year + count * unit_years)


def _months_back(count: int, current_year: int) -> _Span:
    """A part year rounds up: 18 months are two years."""
    return _back(1)(-(-count // 12), current_year)


def _this_decade(_count: int, current_year: int) -> _Span:
    return _Span(current_year - current_year % _DECADE_YEARS, current_year)


# Accents folded and leads removed; a row without a count covers one unit.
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
    """Parse a time phrase as raw_text extraction would shape it. Pure and deterministic."""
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


# Excludes numbers inside longer numbers and amounts ("5,2025", "2025.5").
_TEXT_YEAR_RE = re.compile(r"(?<![\d.,])(?:19|20)\d{2}(?!\d|[.,]\d)")
_THE_BEFORE_RE = re.compile(r"\bthe\s+$")
# "2030 Agenda" names a programme, not a year.
_AGENDA_BEFORE_RE = re.compile(r"\bagenda\s+$")
_AGENDA_AFTER_RE = re.compile(r"^\s+agenda\b")


def _in_text(pattern: str) -> re.Pattern[str]:
    return re.compile(rf"(?<!\w)(?:{pattern})(?!\w)")


_RELATIVE_SPANS_IN_TEXT = tuple((_in_text(p), f) for p, f in _SPAN_ROWS)
_RELATIVE_YEARS_IN_TEXT = tuple((_in_text(p), o) for p, o in _YEAR_ROWS)


def scan_named_years(text: str, *, current_year: int) -> list[int]:
    """The calendar years free text names, ascending. A span back and "the last year" name none,
    since they ask for the newest years with data.
    """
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
    decomposed = unicodedata.normalize("NFKD", text.replace("\u2019", "'"))
    return "".join(char for char in decomposed if not unicodedata.combining(char))


_END_ALONE_RE = re.compile(
    r"^(?:(?P<before>before|prior\s+to|avant|antes\s+de)"
    r"|(?:up\s+)?(?:to|until)|till|through|hasta|jusqu'(?:en|a))"
    r"\s+(?P<year>(?:1[1-9]|20)\d{2})$"
)


def last_year_alone(text: str) -> int | None:
    """The last year of a phrase with no first, such as "until 2015"; `parse_time_text` reads none."""
    match = _END_ALONE_RE.match(fold_accents(text.strip().casefold()))
    if match is None:
        return None
    return int(match["year"]) - (match["before"] is not None)


def _bounded_dates(
    *, lead: str | None, start: str, separator: str | None, end: str | None
) -> list[ExtractedDate]:
    if separator not in _SEPARATORS_BY_LEAD[lead]:
        return []
    if separator is None and lead is None:
        return [ExtractedDate(kind="point", start=start, end=None)]
    if end is None or not end.isdigit():
        return [ExtractedDate(kind="range", start=start, end=None)]
    if int(start) > int(end):
        return []
    return [ExtractedDate(kind="range", start=start, end=end)]


def _resolve_span_count(token: str) -> int | None:
    """None for a zero count, which has no range."""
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


TIME_WINDOW_DEFAULTED = "time_window_defaulted"


def time_window_defaulted_warning() -> Warning:
    return Warning(
        code=TIME_WINDOW_DEFAULTED,
        severity=_WARN_SEVERITY,
        message="No years were given, so the answer covers every year with data.",
    )
