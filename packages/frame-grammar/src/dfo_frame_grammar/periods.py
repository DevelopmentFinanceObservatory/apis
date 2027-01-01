"""The periods a window spans at a frame's grain. Listing and count read one plan, so they agree and
refuse alike.

A day frame may contain a day the calendar lacks, such as `2024-02-30`, which the grammar admits. A
day window spans every real day plus the observed days between its bounds.
"""

from __future__ import annotations

import calendar
import datetime
from dataclasses import dataclass

from dfo_frame_grammar.grammar import parse_time_period

_POINT_GRAINS = frozenset({"year", "month", "day"})


def count_periods(
    *,
    start: str,
    end: str,
    grain: str,
    observed: frozenset[str] = frozenset(),
    span: str | None = None,
) -> int:
    """Count the periods `period_sequence` lists, without listing them.

    Args:
        observed: The periods the frame contains. Not read on a span frame.
        span: The one span every row of a span frame contains, else `None`.

    Raises:
        ValueError: an unknown grain, a bound or period at the wrong grain or in year `0000`,
            `end` before `start`, or a window that excludes the span.
    """
    plan = _plan(start=start, end=end, grain=grain, observed=observed, span=span)
    if plan.span is not None:
        return 1
    return len(plan.indices) + len(plan.extras)


def period_sequence(
    *,
    start: str,
    end: str,
    grain: str,
    observed: frozenset[str] = frozenset(),
    span: str | None = None,
) -> tuple[str, ...]:
    """The window's periods in ascending order. Bounds are inclusive.

    Raises:
        ValueError: as `count_periods` raises.
    """
    plan = _plan(start=start, end=end, grain=grain, observed=observed, span=span)
    if plan.span is not None:
        return (plan.span,)
    listed = [_index_label(index, grain=grain) for index in plan.indices]
    if not plan.extras:
        return tuple(listed)
    # Zero-padded ISO days sort chronologically as strings, and extras never duplicate calendar
    # days.
    return tuple(sorted([*listed, *plan.extras]))


@dataclass(frozen=True, slots=True)
class _Plan:
    span: str | None
    indices: range
    extras: frozenset[str]


def _plan(
    *,
    start: str,
    end: str,
    grain: str,
    observed: frozenset[str],
    span: str | None,
) -> _Plan:
    if grain not in _POINT_GRAINS:
        raise ValueError(f"grain must be year, month or day, not {grain!r}")
    if span is not None:
        _check_span(start=start, end=end, grain=grain, span=span)
        return _Plan(span=span, indices=range(0), extras=frozenset())

    for period in (start, end):
        _point_fields(period, grain=grain)
    for period in observed:
        if start <= period <= end:
            _point_fields(period, grain=grain)
    if end < start:
        raise ValueError(f"window end {end!r} is before its start {start!r}")
    if grain != "day":
        lower = _point_index(start, grain=grain)
        upper = _point_index(end, grain=grain)
        return _Plan(span=None, indices=range(lower, upper + 1), extras=frozenset())

    lower_day, upper_day = _day_grain_bounds(start=start, end=end)
    extras = frozenset(
        period
        for period in observed
        if start <= period <= end and _real_day(period) is None
    )
    return _Plan(
        span=None,
        indices=range(lower_day.toordinal(), upper_day.toordinal() + 1),
        extras=extras,
    )


def _check_span(*, start: str, end: str, grain: str, span: str) -> None:
    """Each bound may be a span or a point at the span's grain.

    Raises:
        ValueError: another grain, or a window that does not cover the span.
    """
    lower, upper, held = (parse_time_period(one) for one in (start, end, span))
    if held.grain != grain:
        raise ValueError(f"span {span!r} is not at the frame's {grain} grain")
    if lower.grain != held.grain or upper.grain != held.grain:
        raise ValueError(
            f"window {start}..{end} is not at the {held.grain} grain of {span!r}"
        )
    if not lower.start <= held.start <= held.end <= upper.end:
        raise ValueError(
            f"window {start}..{end} does not cover the frame's period {span!r}"
        )


def _point_index(period: str, *, grain: str) -> int:
    fields = _point_fields(period, grain=grain)
    if grain == "year":
        return fields[0]
    return fields[0] * 12 + fields[1] - 1


def _index_label(index: int, *, grain: str) -> str:
    if grain == "year":
        return f"{index:04d}"
    if grain == "month":
        year, month_offset = divmod(index, 12)
        return f"{year:04d}-{month_offset + 1:02d}"
    return datetime.date.fromordinal(index).isoformat()


def _point_fields(period: str, *, grain: str) -> tuple[int, ...]:
    parsed = parse_time_period(period)
    if parsed.start != parsed.end or parsed.grain != grain:
        raise ValueError(f"{period!r} is not a {grain} period")
    fields = tuple(int(field) for field in period.split("-"))
    if grain == "day" and fields[0] < datetime.MINYEAR:
        raise ValueError(f"{period!r} is before 0001-01-01, the first day period")
    return fields


def _clamped_day(period: str) -> datetime.date:
    """For date arithmetic only, since the source publishes days such as `2024-02-30`."""
    year, month, day = _point_fields(period, grain="day")
    last_day = calendar.monthrange(year, month)[1]
    return datetime.date(year, month, min(day, last_day))


def _real_day(period: str) -> datetime.date | None:
    year, month, day = _point_fields(period, grain="day")
    if day > calendar.monthrange(year, month)[1]:
        return None
    return datetime.date(year, month, day)


def _day_grain_bounds(*, start: str, end: str) -> tuple[datetime.date, datetime.date]:
    """An invalid start advances past its clamped day. The first day falls after the last when the
    window has no calendar day.
    """
    start_valid = _real_day(start)
    lower = (
        start_valid
        if start_valid is not None
        else _clamped_day(start) + datetime.timedelta(days=1)
    )
    end_valid = _real_day(end)
    upper = end_valid if end_valid is not None else _clamped_day(end)
    return lower, upper
