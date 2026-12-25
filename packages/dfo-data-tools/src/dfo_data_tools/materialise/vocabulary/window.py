"""Filters materialised rows by year and records the applied window.

`dfo_data_tools.datacommons.sdmx` `/data` returns unwindowed rows, so `columnar` filters them
before frame construction. Unparseable periods remain included.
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

    `end_unstated` marks a range whose definition names no end year: `end_year` is then the
    year `election_window` ends it at. Election and the row filter read `end_year` alike.
    The applied window reads the mark, so data ending before `end_year` is the whole of
    what the definition asked for (`compute_applied_window`).

    `include` is the identity window's opt-in: the kinds of incomplete rows the read serves,
    `"partial"` and `"projected"`. Empty serves neither.

    `recorded` is, for a `latest` window, the read of a recorded version a rebuild repeats
    (`RecordedRead`). None elects and reads as usual.

    `shared` says of a `latest` window that the reader names its places, so the read serves the
    latest year they share (`candidates.shared_latest_year`) where the source gives one.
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
    """What a rebuild of a recorded version reads for one `latest` `StatVar`, and what that
    read must hold to reproduce the version.

    `year` is the year the read serves in place of the year the coverage index elects
    (`served_rows.family_latest_year`): the year the version served. None elects as usual.

    `periods` are the exact `TIME_PERIOD` strings every reader sends upstream
    (`recorded_periods`). A `StatVar` the version served carries the one period its rows had
    (`2024-01`). A `StatVar` it served no row of carries the periods its siblings served,
    so the rebuild asks for it at the same periods. Empty for a version recorded before
    reads recorded their period (`LatestYear.served_period`): such a rebuild reads the
    whole `year`, as the version's own read did.

    `served` is the expectation the read is checked against
    (`generation.require_pinned_period`): rows at `periods` alone when True, zero rows when
    False. Anything else would make a different version.

    `newer` is what the version recorded of a newer year (`LatestYear.newer`), which the rebuild
    records again.
    """

    year: int | None
    periods: tuple[str, ...] = ()
    served: bool = True
    newer: tuple[str, tuple[str, ...]] | None = None


def recorded_periods(window: RequestedWindow) -> list[str] | None:
    """The exact periods a rebuild of a recorded version reads under `window`
    (`RecordedRead.periods`), sorted. None for a window that is not `latest`, one that
    repeats no recorded read, and one whose record holds no period, which read as usual."""
    recorded = window.recorded if window.kind == "latest" else None
    if recorded is None or not recorded.periods:
        return None
    return sorted(set(recorded.periods))


def recorded_period(window: RequestedWindow) -> str | None:
    """The one period a recorded version served a `StatVar` under `window`, which its rows
    must be at (`columnar.elected_rows`). None for a window with no recorded read, a record
    holding no period, and a `StatVar` the version served nothing of."""
    recorded = window.recorded if window.kind == "latest" else None
    if recorded is None or not recorded.served or len(recorded.periods) != 1:
        return None
    return recorded.periods[0]


def current_year() -> int:
    """The calendar year an open-ended range ends at (`election_window`)."""
    return date.today().year


def election_window(
    window: RequestedWindow, *, clock_year: int | None = None, last_year: int | None = None
) -> RequestedWindow:
    """The window a request with `window` elects its facets under and reads its rows in.

    A range with an open end means recorded data: it ends at the current year
    (`clock_year`, or `current_year()` when None), so a facet with only projection years
    does not lead a request that names no end, and no later year is read. A range that
    starts after the current year asks about the future, so it ends at `last_year`, the
    last year in its caller's coverage, or stays open without one. A closed range,
    `latest` and `all` are kept, so a closed range past the current year elects and reads
    the facet with those years.

    Each door applies it once, where it turns a requested window into the window it reads:
    the datasets adapter when it builds a request from an identity
    (`dfo_apis.datasets.identities.adapter.to_materialisation_request`), and Search when it builds a read
    plan's years (`dfo_apis.search.retrieval.plans.read_plan.read_range`). An answer and a dataset
    minted from its Spec therefore elect and read under the same years. An identity keeps
    the open end it was given, and the returned window marks its end as unstated.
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
    """The period a `latest` window serves for one `StatVar` that elected no year. It is the
    newest of `periods`, the greatest leading year and, within that year, the greatest period
    string, which orders zero-padded `YYYY`, `YYYY-MM` and `YYYY-MM-DD` chronologically. Null
    periods and periods without a leading year are skipped. None when none is left. With
    `year`, the newest of the periods whose leading year it is: the period a `StatVar` that
    elected `year` serves (`LatestYear`). With `year` and `pinned`, a period of `year` a
    rebuild pins (`recorded_period`), `pinned` itself when it is among
    `periods`, so a newer period of the same year does not displace it.

    A `StatVar` serves its one period on every read, place-keyed and role-bearing alike, and
    only from groups with a row in that period. A Datasets
    read reduces a `StatVar`'s rows by it (`columnar.latest_rows`, `columnar.elected_rows`), and
    Search reduces its plan (`dfo_apis.search.retrieval.plans.plan_kinds.PairPlan.served`) and the
    preview it reads (`observations.fetch._at_latest_periods`) by it."""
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
    """The year a `latest` window served one `StatVar`. `elected` is the year the coverage
    index elected for it (`dfo_data_tools.materialise.run.served_rows.elected_latest_year`), None for a `StatVar`
    that elects none: one outside the index, one with a facet finer than a year, one
    with years only after the index's build year. `served` is the year of the rows the
    read kept, None when it kept none, and `served_period` their newest period as the source
    states it (`2024-06`), None when it kept none and in a record made before reads
    recorded it. `facet_ids` and `omitted` are what the election
    counted: the observation group of the facets the read dispatched, less the `(graph role, entity)`
    rows a conversion left out. The same request, facets and omissions elect the same year
    from the same index. `newer` is the newer year that some of the named places lack, and those
    places, where the year is the one they share (`RequestedWindow.shared`)."""

    elected: int | None
    served: int | None
    facet_ids: tuple[str, ...] = ()
    omitted: tuple[tuple[str, str], ...] = ()
    served_period: str | None = None
    newer: tuple[str, tuple[str, ...]] | None = None

    @property
    def fell_back(self) -> bool:
        """Whether the `StatVar` elected a year no row of the read has, and so serves the
        newest period available across its observation groups."""
        return self.elected is not None and self.served is not None and self.served != self.elected


@dataclass(frozen=True)
class ReadSeries:
    """The observation groups used when reading one `StatVar` under any window.
    `facet_ids` records the dispatched facets, excluding continuing methods.
    `omitted` records the `(graph role, entity)` rows dropped by conversion.
    `LatestYear` uses these groups for a `latest` window, where continuation
    never applies."""

    facet_ids: tuple[str, ...] = ()
    omitted: tuple[tuple[str, str], ...] = ()


def compute_applied_window(
    requested: RequestedWindow, served_years: tuple[int, int] | None
) -> AppliedWindow | None:
    """Returns the applied window for served rows.

    - `served_years=None` returns `None` and pairs with `empty_result`.
    - `all` uses served bounds with origin `default`.
    - `latest` uses the served maximum for both bounds with origin `query`.
    - `range` sets origin `coverage_clamp` when a stated bound is shortened.
      Open bounds resolve to served values. Otherwise origin is `query`. An end year the
      definition left unstated (`RequestedWindow.end_unstated`) is an open bound: data
      ending before the year the range was ended at falls short of nothing asked.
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
    """Sorted, deduplicated bound dcids missing from served coverage.

    `role_bindings` includes plain dcid lists only. Callers omit
    `ContainedIn` bindings because their candidate sets are unknown here.
    """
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
    """Whether `applied_window.origin` is `coverage_clamp` or some bound entity is missing:
    `unserved` lists the missing ones (`unserved_entities`) no other warning names.

    Returns `False` for zero rows, leaving that case to the `empty_result`
    warning.
    """
    if coverage.rows == 0:
        return False
    if applied_window is not None and applied_window.origin == "coverage_clamp":
        return True
    return bool(unserved)
