"""Whether a frame row's period reaches the period its source's import has only part of: a year 2025
row reaches a `2025-06` mark, a `2025-03` row does not.
"""

from __future__ import annotations

from dfo_frame_grammar import FrameError
from dfo_frame_grammar.grammar import parse_time_period

__all__ = ["reaches", "start_of"]

# Appended to a period's end, so a coarser period compares by its last day.
_LAST_DAY = {4: "-12-31", 7: "-31", 10: ""}


def reaches(period: str, mark: str) -> bool | None:
    """`None` when the frame grammar cannot read either."""
    try:
        end = parse_time_period(period).end
        start = parse_time_period(mark).start
    except FrameError:
        return None
    last_day = end + _LAST_DAY[len(end)]
    return last_day[: len(start)] >= start


def start_of(mark: str) -> str:
    """The mark's start, so marks of different grains order. An unreadable mark is returned
    unchanged.
    """
    try:
        return parse_time_period(mark).start
    except FrameError:
        return mark
