"""Year bounds shared by Search and materialisation."""

from collections.abc import Iterable
from functools import lru_cache
from typing import Protocol


class YearBounds(Protocol):
    @property
    def start_year(self) -> int | None: ...

    @property
    def end_year(self) -> int | None: ...


@lru_cache(maxsize=4_096)
def leading_year(time_period: str | None) -> int | None:
    """Cached, as rows and facets repeat a few periods."""
    if time_period is None:
        return None
    try:
        return int(str(time_period)[:4])
    except ValueError:
        return None


def in_window(date_str: str | None, window: YearBounds | None) -> bool:
    """Every date is inside `None`."""
    return window is None or bool(dates_within((date_str,), window))


def dates_within[D: str | None](dates: Iterable[D], window: YearBounds) -> list[D]:
    """Bounds are inclusive, and a date with no leading year counts as inside."""
    start, end = window.start_year, window.end_year
    return [
        d
        for d in dates
        if (year := leading_year(d)) is None
        or ((start is None or year >= start) and (end is None or year <= end))
    ]
