"""The date window a query asks for, and the forecast target years its dates name.

`dates_to_request` turns the dates extracted from a query into one `DateRequest`, which the
answer reads as a window, a trailing span or the latest year with data. `target_years` and the
functions beside it say which years a forecast can project to, `targeted_forecast` sets a
forecast's target year and `without_forecast_targets` takes its target years out of the window.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from dfo_apis.search.models.doors.request import MAX_FORECAST_TARGET_YEAR, Operation
from dfo_apis.search.models.terms.grammar import HeldKind, TimeWindow
from dfo_apis.search.models.terms.scope_window import scope_window_settings
from dfo_apis.search.reading.words.extracted_date import ExtractedDate
from dfo_apis.search.reading.words.unit_lexicon import MIN_YEAR
from dfo_data_tools.indexes.source_facts.held_back import HELD_KINDS


@dataclass(frozen=True)
class TrailingSpan:
    """A span of `years` counted back from now ("the last five years"). It ends at the newest
    year with data, up to `stale_years` before the named calendar span."""

    years: int
    stale_years: int

    def settled(self, newest: int, *, floor: int | None = None) -> TimeWindow:
        """The range the span settles on once its data's newest year is `newest`: the
        `years` years ending there, starting no earlier than `floor`, so it can span fewer years.
        Every settlement of a trailing span reads this rule (`region.trailing.settle_trailing`,
        `retrieval.whole_reading.whole_reading`)."""
        start = newest - self.years + 1
        if floor is not None:
            start = max(start, floor)
        return TimeWindow(start_year=start, end_year=newest)


@dataclass(frozen=True)
class DateRequest:
    """A date window or a request for the latest year present in facets.

    `window` contains the requested years. A trailing request ("the last
    five years") also includes `trailing`. Its `window` covers the named calendar years,
    but the newest year with data in the admitted observation groups can be up to
    `TrailingSpan.stale_years` earlier. Use `judged` to check availability for a group or
    shape, so a group that ended before `window` is judged against the requested span.
    Member confirmation, unit selection and facet admission check every possible span
    (`read_window`). The answer reads and states the range ending with the newest year
    with data (`region.trailing.settle_trailing`).

    `reads_held` has the kinds of excluded year the request may serve, which its read
    serves (`read`) until the answer settles which of them its window includes
    (`region.facets.settled_opt_in`): every kind for a window the request's words close,
    a point or a range with an end year, and the posted `include` for a resubmitted
    identity. It survives narrowing (`region.convertibility.narrowed_request`), so a
    narrowed window settles again. `window.include` is the settled opt-in, the one the
    request's identity includes, and is not copied from one request to another.

    `posted_opt_in` marks a resubmitted range whose posted `include` stands as it was
    posted, regardless of the runs in its window, so Search answers under the posted spec_id
    and a stored identity keeps resolving once its partial year completes. A window
    narrowed from it (`region.convertibility.narrowed_request`) settles again.
    """

    window: TimeWindow | None
    latest: bool
    trailing: TrailingSpan | None = None
    reads_held: frozenset[HeldKind] = frozenset()
    posted_opt_in: bool = False

    def __post_init__(self) -> None:
        # A request includes exactly one of `window` or `latest`.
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
        """The window a read of this request reads: `window`, opting in to the excluded
        years `reads_held` names."""
        if not self.reads_held or self.window is None:
            return self.window
        return self.window.model_copy(update={"include": sorted(self.reads_held)})

    @property
    def judged(self) -> DateRequest:
        """The years used to check data availability: for a trailing
        span, `window` widened back by its `stale_years`, the years its newest year may lie
        in. Otherwise the request itself."""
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
    """The years a read confirming an answer's members reads for `date_request`: for a
    trailing span, every span of its count ending in its judged years (`DateRequest.judged`),
    the judged years widened back by `TrailingSpan.years - 1`. Otherwise the window it reads
    (`DateRequest.read`). None for a latest or dateless request."""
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
    """Combine extracted dates. Bounds take precedence over `latest`.

    A lone span counted back from now (`ExtractedDate.trailing_years`) yields a trailing
    request over the calendar years its words cover (`DateRequest.trailing`). Any other
    window with an end year reads every excluded year until the answer settles its opt-in
    (`DateRequest.reads_held`). Return
    `None` when no date bound parses and no `latest` entry exists.
    """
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
    """The trailing request for a span counted back from now, or None for any other date."""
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


# A run of exactly four digits, whatever script sits beside it: "2050年", "FY2050",
# "the 2050s". A longer run ("12000") has no year.
_YEAR_RE = re.compile(r"(?<!\d)\d{4}(?!\d)")


def target_years(text: str, *, today_year: int) -> list[int]:
    """The years `text` names that a forecast can project to: later than `today_year`
    and no later than `MAX_FORECAST_TARGET_YEAR`, the bound set by the wire `Operation`
    a target year to."""
    years = (int(match.group()) for match in _YEAR_RE.finditer(text))
    return [year for year in years if today_year < year <= MAX_FORECAST_TARGET_YEAR]


def dated_forecast_years(phrase: str, *, today_year: int) -> list[int]:
    """The years from `MIN_YEAR` to `today_year` a forecast's phrase names, when it names
    none the forecast can project to (`target_years`).

    A forecast whose phrase names years and no target year is a date the model misread,
    a past year ("in 1999") or the current one ("in 2026" in 2026): it can never project,
    and the window follows the years in the query. A phrase naming a target year ("from 2020
    to 2030") or no year at all ("forecast") gives none, and so does a count below
    `MIN_YEAR` ("forecast top 1000").
    """
    if target_years(phrase, today_year=today_year):
        return []
    years = [int(match.group()) for match in _YEAR_RE.finditer(phrase)]
    return [year for year in years if MIN_YEAR <= year <= today_year]


def date_target_year(extracted: ExtractedDate, *, today_year: int) -> int | None:
    """The year `extracted` gives a forecast as its target: its later named bound, a
    range's end or else its start, when that is a target year (`target_years`).

    The earlier bound never stands in for a later one a forecast cannot project to: a
    range from 2030 to 2300 does not give any target.
    """
    later = extracted.end or extracted.start
    if not later:
        return None
    return max(target_years(later, today_year=today_year), default=None)


def is_forecast_target(extracted: ExtractedDate, *, today_year: int) -> bool:
    """Whether `extracted` lies wholly after `today_year` and names only years a
    forecast can project to (`target_years`)."""
    if extracted.kind == "latest" or (extracted.kind == "range" and not extracted.start):
        return False
    bounds = [bound for bound in (extracted.start, extracted.end) if bound]
    return bool(bounds) and all(target_years(bound, today_year=today_year) for bound in bounds)


def targeted_forecast(
    operation: Operation, dates: Sequence[ExtractedDate], *, today_year: int
) -> Operation:
    """`operation`, a forecast, with its `target_year` set to the year it projects to: the
    latest target year (`target_years`) its phrase names ("in 2030", "预测2050年"), or else
    the latest `dates` give (`date_target_year`). A number past the bound is no year, so
    "forecast top 5000" beside the date 2030 targets 2030. A forecast naming no target year
    is returned as it is, and so is any other verb."""
    if operation.verb != "forecast":
        return operation
    phrase_years = target_years(operation.phrase, today_year=today_year)
    date_years = [
        year for d in dates if (year := date_target_year(d, today_year=today_year)) is not None
    ]
    target = max(phrase_years or date_years, default=None)
    return operation if target is None else operation.model_copy(update={"target_year": target})


def without_forecast_targets(
    dates: Sequence[ExtractedDate], *, today_year: int
) -> list[ExtractedDate]:
    """`dates` less those a forecast targets (`is_forecast_target`), so a forecasting part
    resolves over the years with data. Earlier dates, ranges that reach back to today or
    before, and dates past `MAX_FORECAST_TARGET_YEAR` stay, since they choose the data."""
    return [d for d in dates if not is_forecast_target(d, today_year=today_year)]
