"""Resolve "latest" across populations and apply whole-period offsets, so every service lands on the
same period.

A caller that hashes a resolved period into an identity hashes `ANCHOR_RULE` beside it.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Hashable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import ClassVar, Final

from dfo_frame_grammar.grammar import TimeGrain, TimePeriod, parse_time_period

ANCHOR_RULE: Final = "half1"
ANCHOR_SHARE: Final = Fraction(1, 2)


class RollingError(ValueError):
    """`code` names the refusal, and each subclass is named for its code."""

    code: ClassVar[str]


class RollingAnchorUnresolved(RollingError):  # noqa: N818 -- named for its code
    """No period qualifies in every population."""

    code = "rolling_anchor_unresolved"


class RollingGrainUnsupported(RollingError):  # noqa: N818 -- named for its code
    """A span, mixed grains, or a moved day period."""

    code = "rolling_grain_unsupported"


@dataclass(frozen=True)
class Anchor[K: Hashable]:
    """`left_out` lists `(population index, key)` for each key with no row at `period`."""

    period: str
    left_out: tuple[tuple[int, K], ...]


def latest_anchor[K: Hashable](
    populations: Sequence[Mapping[K, Collection[str]]],
) -> Anchor[K]:
    """The newest period for which at least `ANCHOR_SHARE` of each population's keys have data.

    Keys with no periods still count towards the population size.

    Raises:
        RollingAnchorUnresolved: No population, no keys, or no period qualifies.
        RollingGrainUnsupported: A label is a span, or grains mix.
        FrameError: `invalid_time_period`.
    """
    if not populations:
        raise RollingAnchorUnresolved("no population to resolve 'latest' over")

    grains: set[TimeGrain] = set()
    held: list[dict[K, set[str]]] = []
    for population in populations:
        series: dict[K, set[str]] = {}
        for key, labels in population.items():
            points = [_point(label) for label in labels]
            grains.update(point.grain for point in points)
            series[key] = {point.start for point in points}
        held.append(series)
    if len(grains) > 1:
        raise RollingGrainUnsupported(
            f"'latest' needs one time grain, found {', '.join(sorted(grains))}"
        )

    qualifying: set[str] | None = None
    for index, series in enumerate(held):
        if not series:
            raise RollingAnchorUnresolved(f"population {index} has no series")
        holders = Counter(period for periods in series.values() for period in periods)
        passing = {
            period
            for period, count in holders.items()
            if count >= ANCHOR_SHARE * len(series)
        }
        qualifying = passing if qualifying is None else qualifying & passing

    if not qualifying:
        raise RollingAnchorUnresolved(
            f"no period is held by at least {ANCHOR_SHARE} of the series in every "
            "population"
        )

    period = max(qualifying)
    left_out = tuple(
        (index, key)
        for index, series in enumerate(held)
        for key, periods in series.items()
        if period not in periods
    )
    return Anchor(period=period, left_out=left_out)


def shift_period(period: str, offset: int) -> str:
    """Move `period` by `offset` periods. Days do not move, since observed days need not be
    consecutive.

    `offset` must be an `int`, so convert an integral float read from JSON.

    Raises:
        TypeError: `offset` is not an `int`.
        RollingGrainUnsupported: a span, or a day moved.
        FrameError: `invalid_time_period`, including a move outside years 0000 to 9999.
    """
    if type(offset) is not int:
        raise TypeError(f"offset must be an int, got {type(offset).__name__}")
    point = _point(period)
    if offset == 0:
        return point.start
    if point.grain == "day":
        raise RollingGrainUnsupported(
            f"a day-grain period moves by offset 0 only, got {offset} for {period!r}"
        )
    if point.grain == "year":
        shifted = f"{int(point.start) + offset:04d}"
    else:
        year, month = divmod(_month_index(point.start) + offset, 12)
        shifted = f"{year:04d}-{month + 1:02d}"
    return parse_time_period(shifted).start


def _point(label: str) -> TimePeriod:
    parsed = parse_time_period(label)
    if parsed.start != parsed.end:
        raise RollingGrainUnsupported(
            f"a relative period needs point periods, got the span {label!r}"
        )
    return parsed


def _month_index(month: str) -> int:
    year, month_of_year = month.split("-")
    return int(year) * 12 + int(month_of_year) - 1
