from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import cast

import numpy as np
import pyarrow as pa
from dfo_frame_grammar.rolling import ANCHOR_SHARE

from dfo_data_tools.indexes.series_coverage.coverage_types import MissingYear, Role, YearCount
from dfo_data_tools.indexes.series_coverage.kernels.key_codes import (
    ROLE_COLUMNS,
    SERIES_COLUMNS,
    decode_codes,
    dictionary_codes,
    keys_in,
    row_series,
    series_key_table,
)
from dfo_data_tools.indexes.series_coverage.kernels.year_masks import (
    series_holding,
    window_words,
    year_bounds,
    year_only_words,
)
from dfo_data_tools.indexes.series_coverage.schema import (
    ABSENT_ENTITY,
    DONOR_COLUMN,
    RECIPIENT_COLUMN,
    VARIABLE_COLUMN,
    YearHorizon,
)

__all__ = [
    "FamilyLatest",
    "missing_year",
]


# The calendar years `Headline.recent_years` counts and `elected_year` elects among, the
# latest year with data included.
HEADLINE_YEARS = 3


def elected_year(series_by_year: Mapping[int, int]) -> int | None:
    """The year a `latest` read of one variable serves, based on the number of observation groups
    present in each year. Of the three calendar years ending at the newest year with data, it elects
    the newest year with at least `ANCHOR_SHARE` as many groups as the fullest year. Years omitted
    from `series_by_year` have no groups. None when no observation groups have data. A
    caller leaves out the years it does not elect among, as `CoverageIndex.elected_family_year`
    leaves out those after the index's build year.

    The counts are of observation groups before any `latest` reduction. After reduction to one year,
    the remaining groups elect again: with 44, 85 and 91 groups, the rule elects the middle year;
    the 85 groups in that year elect the newest when counted alone."""
    newest = max((year for year, series in series_by_year.items() if series > 0), default=None)
    if newest is None:
        return None
    recent = {
        year: series_by_year.get(year, 0) for year in range(newest, newest - HEADLINE_YEARS, -1)
    }
    floor = ANCHOR_SHARE * max(recent.values())
    return next(year for year, series in recent.items() if series >= floor)


@dataclass(frozen=True, slots=True)
class FamilyLatest:
    """The year a `latest` read serves, and the number of observation groups it serves
    (`CoverageIndex.family_latest`)."""

    year: int
    series: int


type SeriesKeyTuple = tuple[str, str, str]
"""One series' `(variable, recipient, donor)` key, `ABSENT_ENTITY` for a role it does not
bind (`SeriesYears.keys`)."""


def series_keys(keys: Iterable[SeriesKeyTuple]) -> pa.Table:
    """A table of observation group `keys`, one `(variable, recipient, donor)` row each, in the key
    columns `LatestRead` takes."""
    columns: tuple[list[str], list[str], list[str]] = ([], [], [])
    for key in keys:
        for values, value in zip(columns, key, strict=True):
            values.append(value)
    return pa.table(
        {
            name: pa.array(values, type=pa.string())
            for name, values in zip(SERIES_COLUMNS, columns, strict=True)
        }
    )


@dataclass(frozen=True, slots=True)
class LatestRead:
    """The observation groups observed by a `latest` read.

    Each row has `VARIABLE_COLUMN`, `RECIPIENT_COLUMN` and `DONOR_COLUMN`
    (`series_keys`). `ABSENT_ENTITY` marks an unbound role.

    `served` lists groups present in the cross-section after all filters.
    `read` lists groups fetched successfully. A group in `read` and absent
    from `served` is known absent in the served year. Keep the index's dates
    for groups that were skipped or whose dispatch failed. A mint reads all
    selected groups and passes `read=None`.
    """

    served: pa.Table
    read: pa.Table | None = None

    def holding(self, keys: pa.Table, indexed: np.ndarray) -> np.ndarray:
        """Whether each observation group of `keys`, a table of the same key columns, has the year
        read: served when the read read it, else as `indexed`, whether the index dates it in
        the year, says. Matched in Arrow and numpy, decoding no key."""
        holding = keys_in(keys, self.served)
        if self.read is None:
            return holding
        return np.where(keys_in(keys, self.read), holding, indexed)


@dataclass(frozen=True, slots=True)
class MissingGroups:
    """The observation groups that `missing_year` counts: their `keys`, one row each, and the
    `latest` year of each before the year served."""

    keys: pa.Table
    latest: np.ndarray

    def counted(self) -> MissingYear:
        return MissingYear(
            series=len(self.latest),
            start_year=int(self.latest.min()),
            end_year=int(self.latest.max()),
        )


def missing_year(
    keys: pa.Table,
    masks: np.ndarray,
    *,
    latest_read: LatestRead | None,
    year: int,
    horizon: YearHorizon,
) -> MissingYear | None:
    """Find selected observation groups omitted from the `latest` cross-section for `year`.

    `keys` has one row per selected group. `masks` has each group's
    `(series, mask_words)` year mask after the period cut. `latest_read`
    records the read outcome. Use the read's result for observed groups
    and the index for unread groups or when `latest_read` is None.

    Date each missing group at its newest indexed year before `year`.
    Groups with values only after `year` are omitted. `recent_years` counts
    them in the years they occur. Served groups absent from the index also
    have no usable date. Return None if no group is missing with an older date.

    Search and Datasets use this calculation via `CoverageIndex.missing_at`
    and `CoverageIndex.headline`. A mint reads all selected groups. Search's
    per-pair preview includes successful dispatches and its bulk preview
    includes the pairs it dispatched.
    """
    found = missing_groups(keys, masks, latest_read=latest_read, year=year, horizon=horizon)
    return None if found is None else found.counted()


def missing_groups(
    keys: pa.Table,
    masks: np.ndarray,
    *,
    latest_read: LatestRead | None,
    year: int,
    horizon: YearHorizon,
) -> MissingGroups | None:
    """The groups that `missing_year` counts, `None` when it counts none."""
    if not keys.num_rows:
        return None
    indexed = year_only_words(masks, year, horizon).any(axis=1)
    holding = indexed if latest_read is None else latest_read.holding(keys, indexed)
    before = masks[~holding] & window_words(horizon, first_year=None, last_year=year - 1)
    dated = before.any(axis=1)
    if not dated.any():
        return None
    return MissingGroups(
        keys=keys.filter(pa.array(~holding)).filter(pa.array(dated)),
        latest=year_bounds(before[dated], horizon)[1],
    )


def to_build_year(masks: np.ndarray, *, horizon: YearHorizon, build_year: int | None) -> np.ndarray:
    """`masks` without the years after `build_year`."""
    return masks & window_words(horizon, first_year=None, last_year=build_year)


def year_parties(
    rows: pa.Table, masks: np.ndarray, year: int, *, horizon: YearHorizon
) -> dict[Role, frozenset[str]]:
    """The distinct provider and recipient dcids of `rows` with an observation in `year`, as
    `year_count` counts them, without a role that has none. `rows` is in one chunk."""
    active = year_only_words(masks, year, horizon).any(axis=1)
    parties: dict[Role, frozenset[str]] = {}
    for role, column in ROLE_COLUMNS.items():
        dictionary = cast("pa.DictionaryArray", rows[column].chunk(0)).dictionary
        held = np.zeros(len(dictionary), dtype=bool)
        held[dictionary_codes(rows[column])[active]] = True
        found = frozenset(decode_codes(dictionary, np.flatnonzero(held)))
        if members := found - {ABSENT_ENTITY}:
            parties[role] = members
    return parties


def year_count(rows: pa.Table, masks: np.ndarray, year: int, *, horizon: YearHorizon) -> YearCount:
    """`rows`' observation group, and their distinct provider and recipient dcids, with an
    observation in `year`, a year inside the horizon. `masks` is `rows`'
    `(rows, mask_words)` year-mask matrix."""
    active_rows = rows.filter(pa.array(year_only_words(masks, year, horizon).any(axis=1)))
    series = (
        active_rows.select([VARIABLE_COLUMN, RECIPIENT_COLUMN, DONOR_COLUMN])
        .group_by([VARIABLE_COLUMN, RECIPIENT_COLUMN, DONOR_COLUMN])
        .aggregate([])
        .num_rows
    )
    role_members = year_parties(rows, masks, year, horizon=horizon)
    return YearCount(
        year=year,
        observations=series,
        series=series,
        role_counts={role: len(members) for role, members in role_members.items()},
        role_members=role_members,
    )


def elected_count(
    rows: pa.Table,
    masks: np.ndarray,
    elected: Mapping[str, int],
    *,
    horizon: YearHorizon,
    build_year: int | None,
    variable_codes: Mapping[str, int],
) -> YearCount:
    """The counts of the newest year a variable of `rows` heads under `latest`, over
    the rows of the variables heading it. A variable heads its `elected` year or,
    absent from `elected`, its latest year up to `build_year`, and no year when it
    has none that early. With no variable heading a year, each heads its latest.
    `rows` are grouped by variable and `masks` is their `(rows, mask_words)` year-mask
    matrix."""
    rows = rows.combine_chunks()
    codes = dictionary_codes(rows[VARIABLE_COLUMN])
    starts = np.flatnonzero(np.r_[True, codes[1:] != codes[:-1]])
    held = np.bitwise_or.reduceat(masks, starts)
    built = to_build_year(held, horizon=horizon, build_year=build_year)
    heads = built.any(axis=1)
    if not heads.any():
        built, heads = held, np.ones(len(starts), dtype=bool)
    years = np.full(len(starts), -1, dtype=np.int64)
    years[heads] = year_bounds(built[heads], horizon)[1]
    for variable, year in elected.items():
        years[codes[starts] == variable_codes.get(variable, -1)] = year
    year = int(years.max())
    serving = np.isin(codes, codes[starts][years == year])
    return year_count(rows.filter(pa.array(serving)), masks[serving], year, horizon=horizon)


def elected_over(masks: np.ndarray, *, horizon: YearHorizon, build_year: int | None) -> int | None:
    """The year `elected_year` elects over the observation group of `(series, mask_words)` year
    `masks`, among the three years ending at the newest one any has up to
    `build_year`; None when none has a year that early."""
    held = to_build_year(
        np.bitwise_or.reduce(masks, axis=0), horizon=horizon, build_year=build_year
    )
    if not held.any():
        return None
    newest = int(year_bounds(held[None, :], horizon)[1][0])
    year = elected_year(
        {
            year: series_holding(masks, year, horizon)
            for year in range(newest, newest - HEADLINE_YEARS, -1)
        }
    )
    assert year is not None  # `newest` has an observation group
    return year


def seen_at(
    rows: pa.Table, masks: np.ndarray, year: int, latest_read: LatestRead, *, horizon: YearHorizon
) -> np.ndarray:
    """Clear years from `year` onward in `masks` for groups the read found absent.

    `masks` is the `(rows, mask_words)` matrix for `rows`. Use `latest_read`
    to identify groups read successfully but absent from the served cross-section.
    Keep the index's dates for unread groups.
    """
    rows = rows.combine_chunks()
    series, inverse = row_series(rows)
    keys = series_key_table(rows, series)
    indexed = np.ones(keys.num_rows, dtype=bool)
    missed = ~latest_read.holding(keys, indexed)[inverse]
    if not missed.any():
        return masks
    seen = masks.copy()
    seen[missed] &= window_words(horizon, first_year=None, last_year=year - 1)
    return seen


def series_missing(
    rows: pa.Table,
    masks: np.ndarray,
    *,
    latest_read: LatestRead | None,
    year: int,
    horizon: YearHorizon,
) -> MissingYear | None:
    """`missing_year` over the observation group of `rows`, each a `(variable, recipient, donor)`
    key across its facets, whose `(rows, mask_words)` year masks are
    `masks`."""
    rows = rows.combine_chunks()
    series, inverse = row_series(rows)
    order = np.argsort(inverse, kind="stable")
    starts = np.flatnonzero(np.r_[True, np.diff(inverse[order]) != 0])
    merged = np.bitwise_or.reduceat(masks[order], starts, axis=0)
    return missing_year(
        series_key_table(rows, series),
        merged,
        latest_read=latest_read,
        year=year,
        horizon=horizon,
    )
