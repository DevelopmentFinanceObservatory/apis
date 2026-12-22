"""Whether a frame row is one a read excludes unless its window opts in to it
(`window.RequestedWindow.include`): a row of the period its source's import has only part
of, or a projected row.

A row is judged by its source, its `measurementMethod` and its `time_period` cell:

- `projected`: the `(source, measurementMethod)` pair is declared a projection pair
  (`member_folds.projection_methods`, its members' declarations joined for a dataset id),
  whatever period the row has. An estimate under an undeclared pair is an actual row.
- `partial`: the row reaches the period its source's import has only part of
  (`member_folds.partial_mark`, `partial_period.reaches`). A declared dataset's rows include
  its id, and they reach a period any of its member provenances marks.
- `unknown`: the catalogue documents no such source, the row names none, or the frame grammar
  cannot read the mark or the period. Nothing says, so the row is served.

A row's source is its `provenance` cell, and in a composite's frame the component serving its
variable (`source_of`), since every row of a composite includes the composite's provenance. The
mint cuts excluded rows (`columnar.held_back_mask`) and records what an opted-in frame has
(`dfo_apis.datasets.versions.manifests.coverage.incomplete_after`) by the one `judge`, so the cut and the record agree.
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
"""A class of rows a read holds back unless its window's `include` names it."""

HELD_KINDS: Final[frozenset[HeldKind]] = frozenset({"partial", "projected"})


@dataclass(frozen=True, slots=True)
class HeldRun:
    """One run of excluded years of `kind` from `source`, including both endpoints."""

    kind: HeldKind
    source: str
    start_year: int
    end_year: int

    def overlaps(self, window: YearBounds | None) -> bool:
        """Whether the read's year bounds and this run share a year."""
        if window is None:
            return True
        return (window.end_year is None or window.end_year >= self.start_year) and (
            window.start_year is None or window.start_year <= self.end_year
        )

    def served(self, window: YearBounds | None, *, include: frozenset[str]) -> bool:
        """Whether the read opts into this run's kind and includes a year of it."""
        return self.kind in include and self.overlaps(window)


@dataclass(frozen=True, slots=True)
class Judgement:
    """What a row is, other than a complete actual one. `partial_period` is the source's mark
    on a `partial` judgement, `None` on the others."""

    status: Literal["partial", "projected", "unknown"]
    partial_period: str | None = None


_UNKNOWN: Final = Judgement(status="unknown")
_PROJECTED: Final = Judgement(status="projected")


def source_of(provenance: str, stat_var: str, *, component_of: Mapping[str, str]) -> str:
    """The source a row with `provenance` and `stat_var` cells is judged by: the provenance of
    the composite component serving `stat_var` (`component_of`, by bare `StatVar` dcid), else
    `provenance` itself."""
    return component_of.get(stat_var.removeprefix("dcid:"), provenance)


def judge(
    *, source: str | None, method: str | None, period: str, catalogue: Catalogue
) -> Judgement | None:
    """The judgement of a row of `source` under `method` at the `time_period` cell `period`,
    against `catalogue`'s partial marks (see the module docstring). `None` for a complete
    actual row."""
    return judge_period(judge_facet(source=source, method=method, catalogue=catalogue), period)


def judge_facet(
    *, source: str | None, method: str | None, catalogue: Catalogue
) -> Judgement | None:
    """What `judge` reads of a row besides its period, the same for every row of a facet:
    `partial` with the source's mark where `catalogue` gives it one, which `judge_period`
    then holds against each period, and otherwise the judgement of all its rows."""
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
    """The judgement of a row at `period` of a facet judged `judged` (`judge_facet`)."""
    if judged is None or judged.partial_period is None:
        return judged
    reached = reaches(period, judged.partial_period)
    if reached is None:
        return _UNKNOWN
    return judged if reached else None


@cache
def warn_undocumented(source: str) -> None:
    """Logs, once per process, that rows of `source` are served unjudged: the catalogue
    documents no such source, so its partial period is unknown."""
    _log.warning(
        "held-back cut: the origin catalogue documents no source %s; its rows are served unjudged",
        source,
    )


def held_back(judgement: Judgement | None, *, include: frozenset[str]) -> bool:
    """Whether a read whose window opts in to `include` excludes a row judged `judgement`:
    a partial or projected row whose kind `include` does not name."""
    return (
        judgement is not None and judgement.status in HELD_KINDS and judgement.status not in include
    )


def last_year_before(judgement: Judgement) -> int | None:
    """The newest calendar year before the period a `partial` judgement's mark starts in, the
    newest year whose rows the mark does not reach. `None` for any other judgement, and for a
    mark the frame grammar cannot read."""
    if judgement.partial_period is None:
        return None
    try:
        return int(start_of(judgement.partial_period)[:4]) - 1
    except ValueError:
        return None


def last_period_before(judgement: Judgement, *, period: str) -> str | None:
    """The newest period at the grain of the `time_period` cell `period` (a year, `2025-09`
    or `2025-09-30`) that a `partial` judgement's mark does not reach: the period before the
    one with the mark's start. A `2025-06` mark leaves a year read through `2024` and a
    month read through `2025-05`. `None` for any other judgement, and for a mark or a grain
    the frame grammar or this rule cannot read."""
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
    """`start`, a period's first day at its grain, as a full date."""
    return {4: f"{start}-01-01", 7: f"{start}-01"}.get(len(start), start)


def cut_catalogue() -> Catalogue:
    """The origin catalogue bound to the read, which the partial cut judges rows against.

    Raises:
        CatalogueNotBound: no catalogue is bound, so the read cannot tell which periods its
            sources have only part of and refuses.
    """
    try:
        return current_catalogue()
    except CatalogueNotBound as error:
        raise CatalogueNotBound(
            "a read that does not opt in to partial periods judges its rows against the "
            "origin catalogue, and none is bound to this context"
        ) from error
