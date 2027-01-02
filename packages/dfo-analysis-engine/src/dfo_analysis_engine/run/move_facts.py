"""The facts a caller needs to offer ready-to-send analysis calls on a frame (`MoveFacts`).

Facts with `checked` false come from the frame's columns alone: a frame past the facts' cell cap or
time budget gets no check that reads its rows.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import Field

from dfo_analysis_engine.refusal import RefusalCode


@dataclass(frozen=True, kw_only=True)
class PeriodFacts:
    """The distinct periods of a frame. `complete_through` is the last period before the first
    partly reported or projected one, `None` where nothing states which are partial.
    """

    count: int
    first: str | None
    last: str | None
    complete_through: str | None


MOVE_FACTS_VERSION = 2
"""The shape of `MoveFacts`, which `MoveFacts.version` states."""


@dataclass(frozen=True, kw_only=True)
class RoleMoveFacts:
    """One entity role. The refusal code of summing over it is `None` when the call passes every
    check made before a value is computed.
    """

    column: str
    count: int
    sum_over: RefusalCode | None


@dataclass(frozen=True, kw_only=True)
class StatedCall:
    """A call the engine checked over the frame. `code` is the refusal of that exact call, `None`
    when it runs.
    """

    verb: Literal["rank", "growth"]
    arguments: Mapping[str, str | list[str]]
    code: RefusalCode | None


@dataclass(frozen=True, kw_only=True)
class SummedRead:
    """`refusal` is the `rollup_not_summable` precondition a summed read refuses with, `None` when
    it sums.
    """

    refusal: str | None
    stat_vars: int


@dataclass(frozen=True, kw_only=True)
class MoveFacts:
    """The facts over one frame that guard the calls a caller offers on it.

    `additive_across_entities` and `summed_read` come from outside the engine. `calls` is empty when
    `periods.complete_through` is no calendar year.

    When `checked` is False, `calls` is empty and `sum_all` and each role's `sum_over` are `None`
    without a check. The wire leaves `checked` out when it is True.
    """

    version: int = MOVE_FACTS_VERSION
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
    calls: tuple[StatedCall, ...]
    checked: Annotated[bool, Field(exclude_if=lambda checked: checked)] = True


def period_facts(periods: Collection[str], partial: Collection[str] | None) -> PeriodFacts:
    """`partial` is `None` when nothing states which periods are partial, which leaves none
    complete.
    """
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
