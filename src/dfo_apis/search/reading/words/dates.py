"""Turn a query's dates into one `DateRequest`, and find the years a forecast can target."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from dfo_apis.search.models.request import MAX_FORECAST_TARGET_YEAR
from dfo_apis.search.models.terms.grammar import HeldKind, TimeWindow
from dfo_apis.search.models.terms.scope_window import scope_window_settings
from dfo_apis.search.reading.words.extracted_date import ExtractedDate
from dfo_data_tools.indexes.source_facts.held_back import HELD_KINDS


@dataclass(frozen=True)
class TrailingSpan:
    """A span counted back from now. It ends at the newest year with data, at most `stale_years`
    early.
    """

    years: int
    stale_years: int

    def settled(self, newest: int, *, floor: int | None = None) -> TimeWindow:
        """Ending at `newest` and starting no earlier than `floor`, so it can be shorter."""
        start = newest - self.years + 1
        if floor is not None:
            start = max(start, floor)
        return TimeWindow(start_year=start, end_year=newest)


@dataclass(frozen=True)
class DateRequest:
    """A date window or a request for the latest year.

    A trailing request's `window` covers the named years, so check availability with `judged`.
    `reads_held` are excluded-year kinds the read serves until the answer settles `window.include`,
    which is not copied between requests. `posted_opt_in` keeps a resubmitted `include` as posted,
    so a stored identity keeps resolving once its partial year completes.
    """

    window: TimeWindow | None
    latest: bool
    trailing: TrailingSpan | None = None
    reads_held: frozenset[HeldKind] = frozenset()
    posted_opt_in: bool = False

    def __post_init__(self) -> None:
        if self.window is not None and self.latest:
            raise ValueError("DateRequest: set either window or latest=True, not both")
        if self.trailing is not None and (
            self.window is None
            or self.window.start_year is None
            or self.window.end_year is None
            or self.trailing.years < 1
            or self.window.end_year - self.window.start_year + 1 != self.trailing.years
        ):
            raise ValueError("DateRequest: a trailing span needs a window of its years")
        if self.reads_held and (self.window is None or self.trailing is not None):
            raise ValueError("DateRequest: only a window that does not trail reads held years")
        if self.posted_opt_in and (self.window is None or self.trailing is not None):
            raise ValueError("DateRequest: only a window that does not trail posts an opt-in")

    @property
    def read(self) -> TimeWindow | None:
        if not self.reads_held or self.window is None:
            return self.window
        return self.window.model_copy(update={"include": sorted(self.reads_held)})

    @property
    def judged(self) -> DateRequest:
        """For a trailing span, `window` widened back by `stale_years`."""
        if self.trailing is None:
            return self
        assert self.window is not None and self.window.start_year is not None
        return DateRequest(
            window=TimeWindow(
                start_year=self.window.start_year - self.trailing.stale_years,
                end_year=self.window.end_year,
            ),
            latest=False,
        )


def read_window(date_request: DateRequest | None) -> TimeWindow | None:
    """For a trailing span, every year of any span its newest year could settle on."""
    if date_request is None or date_request.trailing is None:
        return None if date_request is None else date_request.read
    judged = date_request.judged.window
    assert judged is not None and judged.start_year is not None
    return TimeWindow(
        start_year=judged.start_year - (date_request.trailing.years - 1),
        end_year=judged.end_year,
    )


def _parse_year(s: str | None) -> int | None:
    if not s:
        return None
    try:
        return int(str(s)[:4])
    except (ValueError, TypeError):
        return None


def dates_to_request(dates: list[ExtractedDate]) -> DateRequest | None:
    """Combine extracted dates; bounds take precedence over `latest`. None when neither parses."""
    if not dates:
        return None
    bounded = [d for d in dates if d.kind != "latest"]
    if len(bounded) == 1 and (trailing := _trailing_request(bounded[0])) is not None:
        return trailing
    starts: list[int] = []
    ends: list[int] = []
    has_latest = False
    for d in dates:
        if d.kind == "latest":
            has_latest = True
            continue
        s = _parse_year(d.start)
        e = _parse_year(d.end)
        if d.kind == "point":
            y = s if s is not None else e
            if y is not None:
                starts.append(y)
                ends.append(y)
        else:  # range
            if s is not None:
                starts.append(s)
            if e is not None:
                ends.append(e)
    if starts or ends:
        return DateRequest(
            window=TimeWindow(
                start_year=min(starts) if starts else None,
                end_year=max(ends) if ends else None,
            ),
            latest=False,
            reads_held=HELD_KINDS if ends else frozenset(),
        )
    if has_latest:
        return DateRequest(window=None, latest=True)
    return None


def _trailing_request(extracted: ExtractedDate) -> DateRequest | None:
    start, end = _parse_year(extracted.start), _parse_year(extracted.end)
    if extracted.trailing_years is None or start is None or end is None:
        return None
    return DateRequest(
        window=TimeWindow(start_year=start, end_year=end),
        latest=False,
        trailing=TrailingSpan(
            years=extracted.trailing_years,
            stale_years=scope_window_settings().trailing_stale_years,
        ),
    )


# Exactly four digits, whatever script sits beside them.
_YEAR_RE = re.compile(r"(?<!\d)\d{4}(?!\d)")


def target_years(text: str, *, today_year: int) -> list[int]:
    """Later than `today_year` and no later than the wire's `MAX_FORECAST_TARGET_YEAR`."""
    years = (int(match.group()) for match in _YEAR_RE.finditer(text))
    return [year for year in years if today_year < year <= MAX_FORECAST_TARGET_YEAR]


def date_target_year(extracted: ExtractedDate, *, today_year: int) -> int | None:
    """The later bound only: the earlier one never stands in for one past the forecast's reach."""
    later = extracted.end or extracted.start
    if not later:
        return None
    return max(target_years(later, today_year=today_year), default=None)


def is_forecast_target(extracted: ExtractedDate, *, today_year: int) -> bool:
    if extracted.kind == "latest" or (extracted.kind == "range" and not extracted.start):
        return False
    bounds = [bound for bound in (extracted.start, extracted.end) if bound]
    return bool(bounds) and all(target_years(bound, today_year=today_year) for bound in bounds)


def forecast_target_of(extracted: ExtractedDate, *, today_year: int) -> int | None:
    """A date reaching back to `today_year` is the window a forecast extends, so it has no target."""
    if not is_forecast_target(extracted, today_year=today_year):
        return None
    return date_target_year(extracted, today_year=today_year)


def without_forecast_targets(
    dates: Sequence[ExtractedDate], *, today_year: int
) -> list[ExtractedDate]:
    """`dates` less those a forecast targets, so a forecasting part resolves over years with data."""
    return [d for d in dates if not is_forecast_target(d, today_year=today_year)]
