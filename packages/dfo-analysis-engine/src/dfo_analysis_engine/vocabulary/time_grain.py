"""Time-period grain classification and the one cell that covers a set of periods."""

from __future__ import annotations

from collections.abc import Iterable

from dfo_frame_grammar import TimeGrain, parse_time_period

__all__ = ["distinct_time_grains", "is_interval", "span_label", "time_grain"]

_GRAIN_ORDER: tuple[TimeGrain, ...] = ("year", "month", "day")


def time_grain(period: str) -> TimeGrain:
    """Raises:
    FrameError: `invalid_time_period` for an invalid cell.
    """
    return parse_time_period(period).grain


def distinct_time_grains(periods: Iterable[str]) -> tuple[TimeGrain, ...]:
    found = {time_grain(period) for period in periods}
    return tuple(grain for grain in _GRAIN_ORDER if grain in found)


def is_interval(period: str) -> bool:
    """Raises:
    FrameError: `invalid_time_period` for an invalid cell.
    """
    cell = parse_time_period(period)
    return cell.start != cell.end


def span_label(periods: Iterable[str]) -> str:
    """The cell from the earliest start to the latest end, the point when they are equal.

    Raises:
        ValueError: `periods` is empty or mixes grains.
    """
    cells = [parse_time_period(period) for period in periods]
    if not cells:
        raise ValueError("span_label needs at least one period")
    if len(grains := {cell.grain for cell in cells}) > 1:
        raise ValueError(f"span_label periods mix grains: {sorted(grains)}")
    start = min(cell.start for cell in cells)
    end = max(cell.end for cell in cells)
    return start if start == end else f"{start}/{end}"
