"""Whether a frame row is excluded unless its window opts in (`RequestedWindow.include`): a
projected row, or one of a period its source's import has only part of.

A row of unknown status is served. A composite's rows are judged by the component serving the
variable (`source_of`). The mint cuts and records exclusions by the one `judge`, so cut and record
agree.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, timedelta
from functools import cache
from typing import TYPE_CHECKING, Final, Literal

from dfo_data_tools.indexes.binding.catalogue import CatalogueNotBound, current_catalogue
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import Catalogue, Undocumented
from dfo_data_tools.indexes.source_facts.member_folds import is_projection, partial_mark
from dfo_data_tools.indexes.source_facts.partial_period import reaches, start_of

if TYPE_CHECKING:
    from dfo_data_tools.platform.vocabulary.window import YearBounds

__all__ = [
    "HELD_KINDS",
    "HeldKind",
    "HeldRun",
    "Judgement",
    "cut_catalogue",
    "held_back",
    "judge",
    "judge_facet",
    "judge_period",
    "last_period_before",
    "last_year_before",
    "source_of",
]

_log = logging.getLogger(__name__)

type HeldKind = Literal["partial", "projected"]
HELD_KINDS: Final[frozenset[HeldKind]] = frozenset({"partial", "projected"})


@dataclass(frozen=True, slots=True)
class HeldRun:
    """A run of excluded years, including both endpoints."""

    kind: HeldKind
    source: str
    start_year: int
    end_year: int

    def overlaps(self, window: YearBounds | None) -> bool:
        if window is None:
            return True
        return (window.end_year is None or window.end_year >= self.start_year) and (
            window.start_year is None or window.start_year <= self.end_year
        )

    def served(self, window: YearBounds | None, *, include: frozenset[str]) -> bool:
        return self.kind in include and self.overlaps(window)


@dataclass(frozen=True, slots=True)
class Judgement:
    """`partial_period` is set on a `partial` judgement only."""

    status: Literal["partial", "projected", "unknown"]
    partial_period: str | None = None


_UNKNOWN: Final = Judgement(status="unknown")
_PROJECTED: Final = Judgement(status="projected")


def source_of(provenance: str, stat_var: str, *, component_of: Mapping[str, str]) -> str:
    return component_of.get(stat_var.removeprefix("dcid:"), provenance)


def judge(
    *, source: str | None, method: str | None, period: str, catalogue: Catalogue
) -> Judgement | None:
    """`None` for a complete actual row."""
    return judge_period(judge_facet(source=source, method=method, catalogue=catalogue), period)


def judge_facet(
    *, source: str | None, method: str | None, catalogue: Catalogue
) -> Judgement | None:
    """The facet's judgement without a period; apply `judge_period` to each row."""
    if is_projection(source, method):
        return _PROJECTED
    if source is None:
        return _UNKNOWN
    try:
        mark = partial_mark(catalogue, source)
    except Undocumented:
        warn_undocumented(source)
        return _UNKNOWN
    return None if mark is None else Judgement(status="partial", partial_period=mark)


def judge_period(judged: Judgement | None, period: str) -> Judgement | None:
    if judged is None or judged.partial_period is None:
        return judged
    reached = reaches(period, judged.partial_period)
    if reached is None:
        return _UNKNOWN
    return judged if reached else None


@cache
def warn_undocumented(source: str) -> None:
    _log.warning(
        "held-back cut: the origin catalogue documents no source %s; its rows are served unjudged",
        source,
    )


def held_back(judgement: Judgement | None, *, include: frozenset[str]) -> bool:
    return (
        judgement is not None and judgement.status in HELD_KINDS and judgement.status not in include
    )


def last_year_before(judgement: Judgement) -> int | None:
    """The newest year a `partial` mark does not reach, else `None`."""
    if judgement.partial_period is None:
        return None
    try:
        return int(start_of(judgement.partial_period)[:4]) - 1
    except ValueError:
        return None


def last_period_before(judgement: Judgement, *, period: str) -> str | None:
    """The newest period, at `period`'s grain, that a `partial` mark does not reach: a `2025-06`
    mark leaves years through `2024`, months through `2025-05`.
    """
    if judgement.partial_period is None:
        return None
    try:
        start = date.fromisoformat(_padded(start_of(judgement.partial_period)))
    except ValueError:
        return None
    match len(period):
        case 4:
            return str(start.year - 1)
        case 7:
            return (
                f"{start.year - 1}-12"
                if start.month == 1
                else f"{start.year}-{start.month - 1:02d}"
            )
        case 10:
            return (start - timedelta(days=1)).isoformat()
        case _:
            return None


def _padded(start: str) -> str:
    return {4: f"{start}-01-01", 7: f"{start}-01"}.get(len(start), start)


def cut_catalogue() -> Catalogue:
    """Raises `CatalogueNotBound`: without a catalogue a read cannot tell which periods are partial,
    so it refuses.
    """
    try:
        return current_catalogue()
    except CatalogueNotBound as error:
        raise CatalogueNotBound(
            "a read that does not opt in to partial periods judges its rows against the "
            "origin catalogue, and none is bound to this context"
        ) from error
