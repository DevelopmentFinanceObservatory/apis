"""The newest period of a facet a read serves, by the rules of `held_back`, without the coverage
index's arrays.
"""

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
    """The newest year served of an annual facet, `None` for a projection.

    Raises:
        CatalogueNotBound: `include` lacks `"partial"` and no catalogue is bound.
    """
    through = served_until(source=source, method=method, newest=str(newest), include=include)
    return None if through is None else int(through)


def served_until(
    *, source: str | None, method: str | None, newest: str, include: frozenset[str] = frozenset()
) -> str | None:
    """The newest period served, at `newest`'s grain, `None` for a projection. A mark or period that
    cannot be read leaves `newest` served.

    Raises:
        CatalogueNotBound: `include` lacks `"partial"` and no catalogue is bound.
    """
    return facet_cut(source=source, method=method, include=include)(newest)


def facet_cut(
    *, source: str | None, method: str | None, include: frozenset[str] = frozenset()
) -> Callable[[str], str | None]:
    """`served_until` as a function of the period, judging the source once.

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
    judgement = judge_period(Judgement(status="partial", partial_period=mark), period)
    if judgement is None:
        return period
    return last_period_before(judgement, period=period) or period


type CutBasis = tuple[str, frozenset[str] | None]


def cut_basis() -> CutBasis:
    """Anything keeping a cut's result must key on this: the catalogue build and source scope decide
    the partial mark.
    """
    return current_build_id(default=str), current_source_scope()
