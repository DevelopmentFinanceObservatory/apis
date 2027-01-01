"""What a reading has at each place or role tuple, and whether one reading covers another.

Coverage is shown only from evidence, so an unsettled comparison reads as not covered and the
alternative stays.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Literal

from dfo_apis.search.models.terms.grammar import TimeWindow
from dfo_data_tools.datacommons.graph.wire.facets import Facet

type CoverageYears = TimeWindow | Literal["latest"] | None


def _year(date: str | None) -> int | None:
    return int(date[:4]) if date and date[:4].isdigit() else None


@dataclass(frozen=True, slots=True)
class ObservedYears:
    """`years` is `None` unless every data-bearing facet lists all its dated observations."""

    first: int | None
    last: int | None
    years: frozenset[int] | None

    def known(self) -> frozenset[int]:
        if self.years is not None:
            return self.years
        return frozenset(year for year in (self.first, self.last) if year is not None)

    def requested(self, window: TimeWindow) -> frozenset[int] | None:
        """`None` when the years are unbounded."""
        if self.years is not None:
            return frozenset(year for year in self.years if _inside(year, window))
        if self.first is None or self.last is None:
            return None
        start = self.first if window.start_year is None else max(self.first, window.start_year)
        end = self.last if window.end_year is None else min(self.last, window.end_year)
        return frozenset(range(start, end + 1))


def _inside(year: int, window: TimeWindow) -> bool:
    return (window.start_year is None or year >= window.start_year) and (
        window.end_year is None or year <= window.end_year
    )


type ReadingCoverage = Mapping[str, ObservedYears]
"""A key with nothing is absent."""


def holds_in(coverage: ReadingCoverage, window: TimeWindow | None) -> bool:
    """A span without its years counts when it overlaps the window."""
    return any(
        window is None or years.requested(window) != frozenset() for years in coverage.values()
    )


def observed_years(facets: Iterable[Facet]) -> ObservedYears | None:
    held = [f for f in facets if f.obs_count > 0]
    if not held:
        return None
    dated = [_year(d) for f in held for d in f.dates]
    complete = all(f.dates and f.dates_complete for f in held) and None not in dated
    firsts = [y for f in held if (y := _year(f.earliest_date)) is not None]
    lasts = [y for f in held if (y := _year(f.latest_date)) is not None]
    years = frozenset(y for y in dated if y is not None)
    return ObservedYears(
        first=min([*firsts, *years], default=None),
        last=max([*lasts, *years], default=None),
        years=years if complete else None,
    )


def _covers_at(a: ObservedYears | None, b: ObservedYears, window: CoverageYears) -> bool:
    if window is None:
        return a is not None
    if window == "latest":
        return a is not None and a.last is not None and b.last is not None and a.last >= b.last
    needed = b.requested(window)
    if needed is None:
        return False
    if not needed:
        return True
    return a is not None and needed <= a.known()


def covers(a: ReadingCoverage | None, b: ReadingCoverage | None, window: CoverageYears) -> bool:
    """Whether `a` is shown to cover every year `b` may have at every key `b` has data.

    Undated, `a` only needs data at each key. Under `"latest"` its last year must not be earlier.
    """
    if b is None:
        return False
    if not b:
        return True
    if a is None:
        return False
    return all(_covers_at(a.get(key), years, window) for key, years in b.items())
