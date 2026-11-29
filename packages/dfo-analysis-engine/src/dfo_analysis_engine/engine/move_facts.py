"""The facts a caller needs to offer ready-to-send `rank` and `aggregate` calls on a frame
(`MoveFacts`): whether each call shape would refuse, and with which code, and what the
frame's measure and periods are. `dfo_analysis_engine.calls.move_facts` states them,
reading each code from the checks `calls.call_verb` makes before it computes a value
(`calls.checked_call`).

The shapes are the ones dfo-ai renders, all under `aggregation="sum"`. For each entity
role R they are `rank` with `rank_by=[R]`, windowed on the frame's last period when that
is a point, and `aggregate` with `group_by=[R, "time_period"]`. For the frame it is
`aggregate` with `group_by=["time_period"]`.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass

from dfo_analysis_engine.refusal import RefusalCode


@dataclass(frozen=True, kw_only=True)
class PeriodFacts:
    """The periods a frame holds: `count` distinct periods, from `first` to `last`, and
    `complete_through`, the last period before the first one served partly reported or
    projected. `first` and `last` are None for a frame of no rows. `complete_through` is
    None too when the first period is partial, and when nothing states which periods are
    partial."""

    count: int
    first: str | None
    last: str | None
    complete_through: str | None


@dataclass(frozen=True, kw_only=True)
class RoleMoveFacts:
    """One entity role: `count` distinct values, and the refusal code of `rank` with
    `rank_by=[column]` and of `aggregate` with `group_by=[column, "time_period"]`, each
    None when the call passes every check made before a value is computed."""

    column: str
    count: int
    rank: RefusalCode | None
    sum_over: RefusalCode | None


@dataclass(frozen=True, kw_only=True)
class SummedRead:
    """A summed read of a frame's `stat_vars` StatVars, as the analysis runner reads a
    root of several (`{"by": ["time_period"], "op": "sum"}`): `refusal` is the
    `rollup_not_summable` precondition it refuses with, None when it sums."""

    refusal: str | None
    stat_vars: int


@dataclass(frozen=True, kw_only=True)
class MoveFacts:
    """The facts over one frame that guard the calls a caller offers on it.

    `rows` is the frame's row count, `units` its distinct declared units and
    `stat_vars` its distinct StatVars. `facets_uniform` is whether each facet axis
    holds at most one declared value (`common.narrow_and_resolve`'s facet rule).
    `composed_unit` is whether a declared unit is a composed unit. `dimensionless`
    and `ordinal` are what the caller states. `sum_all` is the refusal code of
    `aggregate` with `group_by=["time_period"]`, None when it passes every check made
    before a value is computed. `additive_across_entities` and `summed_read` come from
    outside the engine.
    """

    rows: int
    periods: PeriodFacts
    units: int
    stat_vars: int
    facets_uniform: bool
    additive_across_entities: bool | None = None
    dimensionless: bool | None
    ordinal: bool
    composed_unit: bool
    summed_read: SummedRead | None = None
    sum_all: RefusalCode | None
    roles: tuple[RoleMoveFacts, ...]


def period_facts(periods: Collection[str], partial: Collection[str] | None) -> PeriodFacts:
    """The `PeriodFacts` of `periods`, of which `partial` are served partly reported or
    projected; None when nothing states which are, which leaves no period complete."""
    ordered = sorted(periods)
    complete_through = None
    if partial is not None:
        for period in ordered:
            if period in partial:
                break
            complete_through = period
    return PeriodFacts(
        count=len(ordered),
        first=ordered[0] if ordered else None,
        last=ordered[-1] if ordered else None,
        complete_through=complete_through,
    )
