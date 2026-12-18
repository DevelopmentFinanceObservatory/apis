"""Year bounds shared by Search and materialisation."""

from typing import Protocol


class YearBounds(Protocol):
    @property
    def start_year(self) -> int | None: ...

    @property
    def end_year(self) -> int | None: ...


def leading_year(time_period: str | None) -> int | None:
    if time_period is None:
        return None
    try:
        return int(str(time_period)[:4])
    except ValueError:
        return None


def in_window(date_str: str | None, window: YearBounds | None) -> bool:
    """Apply inclusive bounds, keeping dates with no parseable year."""
    if window is None or (year := leading_year(date_str)) is None:
        return True
    return (window.start_year is None or year >= window.start_year) and (
        window.end_year is None or year <= window.end_year
    )
