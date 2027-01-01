"""The years a range read covers, and the window rule for role-bearing reads.

Search's role routes and the Datasets mint must both take years from `role_read_years`, so a window
the mint admits resolves on resubmit. Imports nothing from `search.engine`, so processes without the
engine extra load it. Call `scope_window_settings()` at the point of use, so tests can replace the
object.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from dfo_apis.search.models.terms.grammar import TimeWindow
from dfo_data_tools.materialise.vocabulary.window import RequestedWindow, election_window

if TYPE_CHECKING:
    from dfo_data_tools.indexes.series_coverage.schema import YearHorizon


class ScopeWindowSettings(BaseSettings):
    """The year floor and window-length cap of a role-bearing read, read from `SEARCH_*`
    environment variables. Field names are the `SEARCH_` env var name lowercased with that
    prefix stripped."""

    model_config = SettingsConfigDict(env_prefix="SEARCH_", extra="forbid")

    # An earlier or open start floors here, and at the coverage horizon's first recorded year.
    scope_min_year: int = 1960

    # The most years a role-bearing read may list. A span counted back from now counts the years
    # asked.
    scope_max_window_years: int = 80

    # How far before the asked span its newest year may fall; older than this departs
    # `year_unavailable`.
    trailing_stale_years: int = 3

    @model_validator(mode="after")
    def _validate_bounds(self) -> ScopeWindowSettings:
        if self.scope_min_year < 1:
            raise ValueError(f"SEARCH_SCOPE_MIN_YEAR must be >= 1; got {self.scope_min_year!r}")
        if self.scope_max_window_years < 1:
            raise ValueError(
                f"SEARCH_SCOPE_MAX_WINDOW_YEARS must be >= 1; got {self.scope_max_window_years!r}"
            )
        if self.trailing_stale_years < 0:
            raise ValueError(
                f"SEARCH_TRAILING_STALE_YEARS must be >= 0; got {self.trailing_stale_years!r}"
            )
        return self


# Built on first read, after `search.runtime.config` has loaded `.env`.
SETTINGS: ScopeWindowSettings | None = None


def scope_window_settings() -> ScopeWindowSettings:
    global SETTINGS
    if SETTINGS is None:
        SETTINGS = ScopeWindowSettings()
    return SETTINGS


def read_range(
    window: TimeWindow,
    *,
    clock_year: int | None,
    first_year: int | None = None,
    last_year: int | None = None,
) -> TimeWindow | None:
    """The years a range read covers for `window`, or None when none fits.

    An explicit end is kept, so a window past `clock_year` reads projections. An open end must match
    the datasets read of the same identity (`election_window`).
    """
    start = window.start_year
    if first_year is not None:
        start = first_year if start is None else max(start, first_year)
    end = election_window(
        RequestedWindow(
            kind="range", start_year=start, end_year=window.end_year, include=window.opt_in
        ),
        clock_year=clock_year,
        last_year=last_year,
    ).end_year
    if last_year is not None and end is not None:
        end = min(end, last_year)
    if start is not None and end is not None and start > end:
        return None
    return TimeWindow(start_year=start, end_year=end, include=window.include)


class WindowTooLong(Exception):
    """A role-bearing window longer than `scope_max_window_years`."""

    def __init__(
        self, *, read: TimeWindow, years: int, cap: int, first_year: int, last_year: int
    ) -> None:
        self.read = read
        self.years = years
        self.cap = cap
        self.first_year = first_year
        self.last_year = last_year
        super().__init__(f"the requested window spans {years} years, over the {cap}-year cap")


def first_read_year(horizon: YearHorizon) -> int:
    return max(scope_window_settings().scope_min_year, horizon.epoch_year)


def role_read_years(
    window: TimeWindow,
    *,
    horizon: YearHorizon,
    clock_year: int | None,
    asked_years: int | None = None,
) -> TimeWindow | None:
    """The years a role-bearing read of `window` lists, or None when none is left.

    Raises `WindowTooLong`; for a span counted back from now, `asked_years` is what the cap counts.
    """
    settings = scope_window_settings()
    first_year = first_read_year(horizon)
    years = read_range(
        window, clock_year=clock_year, first_year=first_year, last_year=horizon.max_year
    )
    if years is None:
        return None
    assert years.start_year is not None and years.end_year is not None  # both bounds set
    span = asked_years if asked_years is not None else years.end_year - years.start_year + 1
    if span > settings.scope_max_window_years:
        raise WindowTooLong(
            read=years,
            years=span,
            cap=settings.scope_max_window_years,
            first_year=first_year,
            last_year=horizon.max_year,
        )
    return years
