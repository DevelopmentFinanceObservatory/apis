"""Filters materialised rows by year and records the applied window.

SDMX `/data` returns unwindowed rows. Unparseable periods are kept.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date
from typing import Literal

from dfo_data_tools.platform.vocabulary.window import leading_year as leading_year


@dataclass(frozen=True)
class RequestedWindow:
    """The years a request elects its facets under and reads its rows in.

    `end_unstated` marks a range whose `end_year` `election_window` filled in. `include` opts in to
    `"partial"` or `"projected"` rows. `recorded` is the read a `latest` rebuild repeats. `shared`
    asks a `latest` read for the latest year the named places share.
    """

    kind: Literal["all", "latest", "range"]
    start_year: int | None = None
    end_year: int | None = None
    end_unstated: bool = False
    include: frozenset[str] = frozenset()
    recorded: RecordedRead | None = None
    shared: bool = False


@dataclass(frozen=True)
class RecordedRead:
    """What a rebuild reads for one `latest` `StatVar`, and what the read must hold to reproduce it.

    `year` replaces the elected year; `None` elects as usual. `periods` are the exact `TIME_PERIOD`
    strings sent upstream, empty for records predating them, which read the whole `year`. `served`
    false expects zero rows.
    """

    year: int | None
    periods: tuple[str, ...] = ()
    served: bool = True
    newer: tuple[str, tuple[str, ...]] | None = None


def recorded_periods(window: RequestedWindow) -> list[str] | None:
    recorded = window.recorded if window.kind == "latest" else None
    if recorded is None or not recorded.periods:
        return None
    return sorted(set(recorded.periods))


def recorded_period(window: RequestedWindow) -> str | None:
    """`None` with no recorded read or period, or for a `StatVar` served nothing."""
    recorded = window.recorded if window.kind == "latest" else None
    if recorded is None or not recorded.served or len(recorded.periods) != 1:
        return None
    return recorded.periods[0]


def current_year() -> int:
    return date.today().year


def election_window(
    window: RequestedWindow, *, clock_year: int | None = None, last_year: int | None = None
) -> RequestedWindow:
    """The window a request elects and reads under.

    An open-ended range means recorded data and ends at the current year, so a projection-only facet
    does not lead. One starting after it ends at `last_year`, or stays open. Each door applies this
    once, so an answer and the dataset minted from its Spec read the same years.
    """
    if window.kind != "range" or window.end_year is not None:
        return window
    now = clock_year if clock_year is not None else current_year()
    if window.start_year is not None and window.start_year > now:
        return replace(window, end_year=last_year, end_unstated=True)
    return replace(window, end_year=now, end_unstated=True)


@dataclass(frozen=True)
class AppliedWindow:
    kind: str
    start_year: int | None
    end_year: int | None
    origin: Literal["query", "default", "coverage_clamp"]

    def as_trace_entry(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "start_year": self.start_year,
            "end_year": self.end_year,
            "origin": self.origin,
        }


def latest_period(
    periods: Iterable[str | None], *, year: int | None = None, pinned: str | None = None
) -> str | None:
    """The period a `latest` window serves for a `StatVar`: the newest of `periods`.

    Zero-padded strings order chronologically within a year. With `year`, only that year's, and
    `pinned` wins when present, so a newer period does not displace a rebuild's.
    """
    newest: tuple[int, str] | None = None
    for period in periods:
        if period is None or (leading := leading_year(period)) is None:
            continue
        if year is not None and leading != year:
            continue
        if year is not None and period == pinned:
            return period
        if newest is None or (leading, period) > newest:
            newest = (leading, period)
    return newest[1] if newest is not None else None


@dataclass(frozen=True)
class LatestYear:
    """The year a `latest` window served one `StatVar`.

    The same `facet_ids` and `omitted` elect the same `elected` year from the same index. `served`
    is `None` when no row was kept; `served_period` also in older records.
    """

    elected: int | None
    served: int | None
    facet_ids: tuple[str, ...] = ()
    omitted: tuple[tuple[str, str], ...] = ()
    served_period: str | None = None
    newer: tuple[str, tuple[str, ...]] | None = None

    @property
    def fell_back(self) -> bool:
        """The elected year has no row, so the newest period is served."""
        return self.elected is not None and self.served is not None and self.served != self.elected


@dataclass(frozen=True)
class ReadSeries:
    """`facet_ids` excludes continuing methods; `omitted` is rows dropped by conversion."""

    facet_ids: tuple[str, ...] = ()
    omitted: tuple[tuple[str, str], ...] = ()


def compute_applied_window(
    requested: RequestedWindow, served_years: tuple[int, int] | None
) -> AppliedWindow | None:
    """The applied window for served rows, `None` when none were served.

    An end the definition left unstated counts as open, so data ending earlier is not a clamp.
    """
    if served_years is None:
        return None
    served_start, served_end = served_years

    if requested.kind == "all":
        return AppliedWindow(
            kind="all", start_year=served_start, end_year=served_end, origin="default"
        )
    if requested.kind == "latest":
        return AppliedWindow(
            kind="latest", start_year=served_end, end_year=served_end, origin="query"
        )

    clamped = False
    if requested.start_year is not None:
        if served_start > requested.start_year:
            start_year = served_start
            clamped = True
        else:
            start_year = requested.start_year
    else:
        start_year = served_start

    if requested.end_year is not None and not requested.end_unstated:
        if served_end < requested.end_year:
            end_year = served_end
            clamped = True
        else:
            end_year = requested.end_year
    else:
        end_year = served_end

    origin: Literal["query", "coverage_clamp"] = "coverage_clamp" if clamped else "query"
    return AppliedWindow(kind="range", start_year=start_year, end_year=end_year, origin=origin)


@dataclass(frozen=True)
class Coverage:
    """Row and dimension counts, distinct refs, and applied window.

    `entity_refs` maps role labels to dcid sets and `years` to leading-year
    sets. It defaults empty. `dfo_data_tools.materialise.frames.columnar.coverage()` fills it.
    """

    rows: int
    dimensions: tuple[dict[str, object], ...]
    window: dict[str, object] | None
    entity_refs: Mapping[str, frozenset[str | int]] = field(default_factory=dict)


def unserved_entities(
    role_bindings: Mapping[str, Sequence[str]],
    served_entities_by_role: Mapping[str, set[str]],
) -> tuple[str, ...]:
    """Callers pass only plain dcid lists, as `ContainedIn` candidates are unknown here."""
    unserved: set[str] = set()
    for role, bound in role_bindings.items():
        served = served_entities_by_role.get(role, set())
        unserved.update(set(bound) - served)
    return tuple(sorted(unserved))


def coverage_below_scope(
    coverage: Coverage,
    *,
    applied_window: AppliedWindow | None,
    unserved: Collection[str],
) -> bool:
    """`False` for zero rows, which `empty_result` covers."""
    if coverage.rows == 0:
        return False
    if applied_window is not None and applied_window.origin == "coverage_clamp":
        return True
    return bool(unserved)
