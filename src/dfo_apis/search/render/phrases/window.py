from __future__ import annotations

import calendar
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from dfo_apis.search.models.terms.grammar import TimeWindow
from dfo_apis.search.models.terms.statvar import DateRange

# Tried from least to most specific.
_RESOLVED_DATE_FORMATS = ("%Y", "%Y-%m", "%Y-%m-%d")


def format_resolved_date(text: str) -> str:
    """Month names are locale-independent. Unknown formats pass through."""
    for fmt in _RESOLVED_DATE_FORMATS:
        try:
            parsed = datetime.strptime(text, fmt)
        except ValueError:
            continue
        if fmt == "%Y":
            return text
        if fmt == "%Y-%m":
            return f"{calendar.month_name[parsed.month]} {parsed.year}"
        return f"{parsed.day} {calendar.month_name[parsed.month]} {parsed.year}"
    return text


PeriodKind = Literal["in", "span", "since", "until"]


@dataclass(frozen=True, slots=True)
class Period:
    """The span a heading states, bounds as ISO dates at the served precision."""

    kind: PeriodKind
    start: str | None
    end: str | None

    @property
    def text(self) -> str:
        start = format_resolved_date(self.start) if self.start else ""
        end = format_resolved_date(self.end) if self.end else ""
        match self.kind:
            case "in":
                return f"in {end}"
            case "span":
                return f"{start} to {end}"
            case "since":
                return f"since {start}"
            case "until":
                return f"until {end}"


def served_period(served: DateRange | None, window: TimeWindow | None) -> Period | None:
    """The period the answer serves, or None when unknown. With no served bound the coverage
    `window` states it in years.
    """
    start, end = (served.start, served.end) if served is not None else (None, None)
    if start is None and end is None and window is not None:
        start = str(window.start_year) if window.start_year is not None else None
        end = str(window.end_year) if window.end_year is not None else None
    if start and end:
        return Period("in" if start == end else "span", start, end)
    if start:
        return Period("since", start, None)
    return Period("until", None, end) if end else None
