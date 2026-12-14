"""The periods a window spans at a frame's grain: `period_sequence` lists
them and `count_periods` counts them. Both read one validated plan of the
window, so for every window they accept the count equals the listing's
length, and every window one refuses the other refuses with it.

A window is two `time_period` cells, `start` and `end`, both inclusive, with
`start` no later than `end`. A frame either contains one point grain (`year`,
`month` or `day`), and the window spans every period of that grain from
`start` to `end`, or contains rows that all share one span, an interval cell
such as `2018/2022`, and the window binds that span as its only period.
Each listed period is a zero-padded `time_period` cell: year 999 lists as
`0999`.

Day windows follow the grammar's rule for day cells: `parse_time_period`
accepts any day from 01 to 31 in any month, so a frame may contain a day the
calendar lacks, such as `2024-02-30`. A day window spans every calendar day
from `start` to `end` plus every observed period, a day the frame contains,
that falls between `start` and `end` as strings. An invalid bound is not a
calendar day: an invalid `start` begins the calendar days on the next real
day, an invalid `end` ends them on the last real day of its month, and
either joins the window only when the frame contains it. Only observed periods
from `start` to `end`, compared as strings, join the window, whatever
calendar day an outside one would clamp to. An observed period outside the
window is never read, so a malformed one, such as a day in year `0000`,
does not refuse the window. Day windows start at `0001-01-01`, the first day
`datetime.date` supports. A window bound in year `0000` raises `ValueError`.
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

    The count is the length of the window's index range plus its observed
    extras, so its work grows with the number of observed periods and does
    not depend on the window's length.

    Args:
        start: The window's first period, inclusive.
        end: The window's last period, inclusive.
        grain: The frame's grain: `year`, `month` or `day`. A span frame's
            grain is the grain of its span's ends.
        observed: The periods the frame contains. On a point frame each must be
            a point at `grain`. At day grain an observed day the calendar lacks
            joins the window. Not read on a span frame.
        span: The one span every row of a span frame contains, or `None` for a
            point frame.

    Returns:
        The number of periods the window spans.

    Raises:
        ValueError: `grain` is not `year`, `month` or `day`; on a point
            frame, a window bound or an `observed` entry that is not a point
            at `grain`, a day in year `0000`, or `end` before `start`; on a
            span frame, a span or bound at another grain, or a window that
            excludes the span. The message gives the rejected value.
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
    """List the periods a window spans at a frame's grain, in order.

    Args:
        start: The window's first period, inclusive.
        end: The window's last period, inclusive.
        grain: The frame's grain: `year`, `month` or `day`. A span frame's
            grain is the grain of its span's ends.
        observed: The periods the frame contains. On a point frame each must be
            a point at `grain`. At day grain an observed day the calendar lacks
            joins the window. Not read on a span frame.
        span: The one span every row of a span frame contains, or `None` for a
            point frame.

    Returns:
        Each period once, as a zero-padded `time_period` cell, in ascending
        order. A span frame's listing is the span alone.

    Raises:
        ValueError: as `count_periods` raises.
    """
    plan = _plan(start=start, end=end, grain=grain, observed=observed, span=span)
    if plan.span is not None:
        return (plan.span,)
    listed = [_index_label(index, grain=grain) for index in plan.indices]
    if not plan.extras:
        return tuple(listed)
    # Zero-padded ISO days sort chronologically as strings, invalid days
    # included, and the extras are disjoint from the calendar days.
    return tuple(sorted([*listed, *plan.extras]))


@dataclass(frozen=True, slots=True)
class _Plan:
    """A validated window: a span frame's span, or a point frame's index
    range at its grain plus the observed days the calendar lacks."""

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
    """Validate a window and reduce it to what both public functions read.

    Raises:
        ValueError: as `count_periods` raises.
    """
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

    # Every calendar day between `start` and `end` as strings lies within
    # the bounds, so the extras are exactly the invalid observed days.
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
    """Refuse a span frame's window unless it covers the span at its grain.

    Each bound may be any period at the span's grain, a span or a point, and
    the span itself may be a point.

    Raises:
        ValueError: the span or a bound at another grain than `grain`, or a
            window that does not cover the span.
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
    """A year or month period's position on its grain's line of periods."""
    fields = _point_fields(period, grain=grain)
    if grain == "year":
        return fields[0]
    return fields[0] * 12 + fields[1] - 1


def _index_label(index: int, *, grain: str) -> str:
    """The `time_period` cell at `index` on its grain's line of periods."""
    if grain == "year":
        return f"{index:04d}"
    if grain == "month":
        year, month_offset = divmod(index, 12)
        return f"{year:04d}-{month_offset + 1:02d}"
    return datetime.date.fromordinal(index).isoformat()


def _point_fields(period: str, *, grain: str) -> tuple[int, ...]:
    """Return a point period's year, month and day fields, as far as `grain` reaches.

    Raises:
        ValueError: `period` is a span, a point at another grain, a day in
            year `0000`, or not a period.
    """
    parsed = parse_time_period(period)
    if parsed.start != parsed.end or parsed.grain != grain:
        raise ValueError(f"{period!r} is not a {grain} period")
    fields = tuple(int(field) for field in period.split("-"))
    if grain == "day" and fields[0] < datetime.MINYEAR:
        raise ValueError(f"{period!r} is before 0001-01-01, the first day period")
    return fields


def _clamped_day(period: str) -> datetime.date:
    """Parse a day period, clamping a day the calendar lacks to its month's last.

    The grammar admits days such as `2024-02-30`, which the source publishes;
    the clamp serves date arithmetic only.
    """
    year, month, day = _point_fields(period, grain="day")
    last_day = calendar.monthrange(year, month)[1]
    return datetime.date(year, month, min(day, last_day))


def _real_day(period: str) -> datetime.date | None:
    """Return the calendar date of a day period, or `None` for a day the calendar lacks.

    Raises:
        ValueError: `period` is not a day period.
    """
    year, month, day = _point_fields(period, grain="day")
    if day > calendar.monthrange(year, month)[1]:
        return None
    return datetime.date(year, month, day)


def _day_grain_bounds(*, start: str, end: str) -> tuple[datetime.date, datetime.date]:
    """Return the first and last calendar days within `start`..`end`.

    An invalid start advances past its clamped day. An invalid end takes the
    clamp. The first day falls after the last when the window lacks
    calendar day, which leaves an empty ordinal range. An invalid day is
    never 31 December, so the advance stays within `datetime.date`.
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
