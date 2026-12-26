"""The newest period of a facet that a read serves, by the rules of `held_back` and the origin
catalogue bound now.

A facet is judged by its source and its measurement method alone, so this needs none of the
arrays of the coverage index, whose own cut (`dfo_data_tools.indexes.series_coverage.reads.held_cut`)
judges its years with `served_through`."""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache, partial

from dfo_data_tools.indexes.binding.catalogue import current_build_id, current_source_scope
from dfo_data_tools.indexes.source_facts.held_back import (
    HELD_KINDS,
    Judgement,
    cut_catalogue,
    held_back,
    judge_facet,
    judge_period,
    last_period_before,
)
from dfo_data_tools.indexes.source_facts.member_folds import is_projection


def served_through(
    *, source: str | None, method: str | None, newest: int, include: frozenset[str] = frozenset()
) -> int | None:
    """The newest year a read opting in to `include` serves of an annual facet of `source`
    under `method` whose newest year is `newest` (`served_until` at year grain): the year
    before its source's partial period when that period reaches `newest`, and None for a
    projection pair. The coverage index has annual facets alone
    (`dfo_data_tools.release.format.MASK_PERIODS`), so it cuts its years by this.

    Raises:
        CatalogueNotBound: `include` does not name `"partial"` and no origin catalogue is
            bound (`held_back.cut_catalogue`).
    """
    through = served_until(source=source, method=method, newest=str(newest), include=include)
    return None if through is None else int(through)


def served_until(
    *, source: str | None, method: str | None, newest: str, include: frozenset[str] = frozenset()
) -> str | None:
    """The newest period a read opting in to `include` serves of a facet of `source` under
    `method` whose newest period is `newest`, at `newest`'s grain, by the judge a mint
    cuts its rows with (`held_back.judge`): `newest` when the read excludes no periods, the period before the one with its source's partial
    mark when that mark reaches `newest` (`held_back.last_period_before`: a `2025-06` mark serves a monthly facet
    through `2025-05` and an annual one through `2024`), and None for a projection pair,
    whose every period is projected. The partial mark is the bound origin catalogue's, read
    at query time, so a read opting in to `"partial"` includes the periods a default read excludes. A mark or a period the rule cannot read leaves `newest` served, as a mint serves a
    row it cannot judge.

    Raises:
        CatalogueNotBound: `include` does not name `"partial"` and no origin catalogue is
            bound (`held_back.cut_catalogue`).
    """
    return facet_cut(source=source, method=method, include=include)(newest)


def facet_cut(
    *, source: str | None, method: str | None, include: frozenset[str] = frozenset()
) -> Callable[[str], str | None]:
    """`served_until` of a facet of `source` under `method`, as a function of the period
    alone, for a read of many of its periods: the source is judged here, once, against the
    catalogue bound now (`held_back.judge_facet`).

    Raises:
        CatalogueNotBound: as `served_until` does.
    """
    if include >= HELD_KINDS:
        return _whole
    if "partial" in include:
        return _nothing if is_projection(source, method) else _whole
    judged = judge_facet(source=source, method=method, catalogue=cut_catalogue())
    if judged is None or not held_back(judged, include=include):
        return _whole
    if judged.partial_period is None:
        return _nothing
    return partial(_served_under, judged.partial_period)


def _whole(period: str) -> str:
    return period


def _nothing(_period: str) -> None:
    return None


@lru_cache(maxsize=16_384)
def _served_under(mark: str, period: str) -> str:
    """The newest period, at the grain of `period`, that a source marked partial at `mark`
    serves of a facet ending at `period`. The two strings alone decide it."""
    judgement = judge_period(Judgement(status="partial", partial_period=mark), period)
    if judgement is None:
        return period
    return last_period_before(judgement, period=period) or period


type CutBasis = tuple[str, frozenset[str] | None]
"""What a cut depends on that can differ between two reads of one request (`cut_basis`)."""


def cut_basis() -> CutBasis:
    """The bound catalogue's build and source scope, which decide the partial mark `facet_cut`
    judges a source by: a scope admitting some members of a dataset judges it by theirs alone
    (`member_folds.admitted_members`). A value kept from a cut is kept under this. The build is
    empty where no catalogue is bound."""
    return current_build_id(default=str), current_source_scope()
