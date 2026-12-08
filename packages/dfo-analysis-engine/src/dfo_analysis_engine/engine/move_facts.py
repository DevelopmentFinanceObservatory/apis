"""The facts a caller needs to offer ready-to-send analysis calls on a frame (`MoveFacts`):
the windowed calls the engine checked over it, each with its exact arguments and the code it
refuses with, whether each sum would refuse, and what the frame's measure and periods are.
`dfo_analysis_engine.calls.move_facts` states them, reading each code from the checks
`calls.call_verb` makes before it computes a value (`calls.checked_call`), and a growth's by
running the verb.

The sums, all under `aggregation="sum"`, are `aggregate` with `group_by=["time_period"]` for
the frame and with `group_by=[R, "time_period"]` for each entity role R. The windowed calls
(`StatedCall`) end at the frame's last complete period (`PeriodFacts.complete_through`).

Facts with `checked` false come from reading the frame's columns alone, one column at a time
(`calls.unchecked_move_facts`): a frame past the facts' cell cap or time budget states them, and
the checks that read its rows, each sum's code and the calls, do not run.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import Field

from dfo_analysis_engine.refusal import RefusalCode


@dataclass(frozen=True, kw_only=True)
class PeriodFacts:
    """The periods a frame has: `count` distinct periods, from `first` to `last`, and
    `complete_through`, the last period before the first one served partly reported or
    projected. `first` and `last` are None for a frame of no rows. `complete_through` is
    None too when the first period is partial, and when nothing states which periods are
    partial."""

    count: int
    first: str | None
    last: str | None
    complete_through: str | None


MOVE_FACTS_VERSION = 2
"""The shape of `MoveFacts`, which `MoveFacts.version` states. Version 2 states the windowed
calls (`MoveFacts.calls`) in place of each role's rank code."""


@dataclass(frozen=True, kw_only=True)
class RoleMoveFacts:
    """One entity role: `count` distinct values, and the refusal code of `aggregate` with
    `group_by=[column, "time_period"]`, None when the call passes every check made before a
    value is computed."""

    column: str
    count: int
    sum_over: RefusalCode | None


@dataclass(frozen=True, kw_only=True)
class StatedCall:
    """A call over the frame the engine checked: `verb`, `arguments`, every argument of the
    call but `verb` and its frame slot, and `code`, the refusal the engine gives that exact
    call over the frame, None when it runs. A `rank`'s code is every refusal `call_verb` gives
    before it reduces and the coverage floor. A `growth`'s is the verb's run."""

    verb: Literal["rank", "growth"]
    arguments: Mapping[str, str | list[str]]
    code: RefusalCode | None


@dataclass(frozen=True, kw_only=True)
class SummedRead:
    """A summed read of a frame's `stat_vars` statistical variables, as the analysis runner reads a
    root of several (`{"by": ["time_period"], "op": "sum"}`): `refusal` is the
    `rollup_not_summable` precondition it refuses with, None when it sums."""

    refusal: str | None
    stat_vars: int


@dataclass(frozen=True, kw_only=True)
class MoveFacts:
    """The facts over one frame that guard the calls a caller offers on it.

    `version` is the shape's (`MOVE_FACTS_VERSION`). `rows` is the frame's row count,
    `units` its distinct declared units and `stat_vars` its distinct statistical variables.
    `facets_uniform` is whether each facet axis has at most one declared value
    (`common.narrow_and_resolve`'s facet rule). `composed_unit` is whether a declared unit
    is a composed unit. `dimensionless` and `ordinal` are what the caller states. `sum_all`
    is the refusal code of `aggregate` with `group_by=["time_period"]`, None when it passes
    every check made before a value is computed. `additive_across_entities`,
    `measure_is_count` and `summed_read` come from outside the engine.

    `calls` are the windowed calls checked over the frame, each ending at
    `periods.complete_through`, and none when that is no calendar year: a `rank` per entity
    role, `rank_by=[R]` and `aggregation="sum"` over that year alone, then at most one
    `growth` from `periods.first` to it, over every role with more than one value. The
    growth states the first `change` the verb computes at least one entity for, trying
    `relative` first only when `dimensionless` is False, or the first tried, with its code,
    when neither computes.

    `checked` is False when the engine ran no check over the frame's rows, for a frame past
    the facts' cell cap or time budget: `calls` is empty, and `sum_all` and each role's
    `sum_over` are None without a check. Every other fact reads the frame's columns and is
    stated as when `checked` is True. The wire leaves `checked` out when it is True, and
    `measure_is_count` out when it is None.
    """

    version: int = MOVE_FACTS_VERSION
    rows: int
    periods: PeriodFacts
    units: int
    stat_vars: int
    facets_uniform: bool
    additive_across_entities: bool | None = None
    measure_is_count: Annotated[bool | None, Field(exclude_if=lambda known: known is None)] = None
    dimensionless: bool | None
    ordinal: bool
    composed_unit: bool
    summed_read: SummedRead | None = None
    sum_all: RefusalCode | None
    roles: tuple[RoleMoveFacts, ...]
    calls: tuple[StatedCall, ...]
    checked: Annotated[bool, Field(exclude_if=lambda checked: checked)] = True


def period_facts(periods: Collection[str], partial: Collection[str] | None) -> PeriodFacts:
    """The `PeriodFacts` of `periods`, of which `partial` are served partly reported or
    projected; None when nothing states which are, which does not leave any period complete."""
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
