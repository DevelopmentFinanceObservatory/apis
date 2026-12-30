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
    """The leading year of `time_period`, or None when it has none. The string alone decides
    it, and rows and facets repeat the same few periods, so recent ones are kept."""
    if time_period is None:
        return None
    try:
        return int(str(time_period)[:4])
    except ValueError:
        return None


def in_window(date_str: str | None, window: YearBounds | None) -> bool:
    """Whether `date_str` is inside `window` (`dates_within`), as every date is inside None."""
    return window is None or bool(dates_within((date_str,), window))


def dates_within[D: str | None](dates: Iterable[D], window: YearBounds) -> list[D]:
    """The dates of `dates` inside `window`: both bounds are inclusive, and a date with no
    leading year (`leading_year`) is inside."""
    start, end = window.start_year, window.end_year
    return [
        d
        for d in dates
        if (year := leading_year(d)) is None
        or ((start is None or year >= start) and (end is None or year <= end))
    ]
