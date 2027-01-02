"""Partly reported and projected runs in an answer's sources.

Search states every run on `resolved.coverage.held_back` whatever the window, and marks it served
only when the window's `include` names its kind and has a year of it. Runs are read by the rules and
entries the mint uses. Only the mint, which reads rows, states a partial run's reported share.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Iterator, Sequence
from typing import TYPE_CHECKING

from dfo_apis.search.models.spec.coverage import HeldBack
from dfo_apis.search.models.terms.grammar import HeldKind, TimeWindow
from dfo_apis.search.models.terms.identity import IdentityWindow, IdentityWindowRange
from dfo_apis.search.retrieval.plans.plan_kinds import (
    BulkPlan,
    PairPlan,
    ReadPlan,
)
from dfo_apis.search.retrieval.plans.plan_series import (
    PlanYears,
    opt_in,
)
from dfo_apis.search.retrieval.plans.read_plan import (
    read_range,
)
from dfo_data_tools.indexes.source_facts.held_back import HELD_KINDS, HeldRun, cut_catalogue
from dfo_data_tools.indexes.source_facts.member_folds import dataset_name
from dfo_data_tools.materialise.facets.candidates import bound_coverage_facets_of
from dfo_data_tools.materialise.facets.held_runs import merged_runs, read_runs

if TYPE_CHECKING:
    from dfo_data_tools.datacommons.graph.wire.facets import Facet
    from dfo_data_tools.indexes.series_coverage.index import CoverageIndex

__all__ = [
    "HeldRun",
    "contained_kinds",
    "held_back",
    "held_runs",
    "merged_held_back",
    "plan_runs",
    "window_held_back",
]


def _member_reads(
    plan: ReadPlan, coverage_index: CoverageIndex | None
) -> Iterator[tuple[Sequence[Facet], Collection[str]]]:
    """Each member's candidates and the facet ids the plan dispatches of them.

    Members without a probe are read in one pass, so a bulk plan scans the index once.
    """
    roles = plan.roles
    probes = plan.probes if isinstance(plan, PairPlan) else {}
    unprobed = [sv for sv in plan.members if probes.get(sv) is None]
    read = (
        bound_coverage_facets_of(stat_vars=unprobed, bound=roles.bound, coverage=coverage_index)
        if unprobed and coverage_index is not None and roles is not None
        else {}
    )
    for sv in plan.members:
        probe = probes.get(sv)
        if probe is not None:
            candidates: Sequence[Facet] = probe.candidates
        elif sv in read:
            candidates = read[sv]
        else:
            continue
        if isinstance(plan, BulkPlan):
            dispatched = {*plan.selected.get(sv, ()), *plan.continuing}
        else:
            dispatched = {
                *plan.selections.get(sv, ()),
                *(f for s in plan.series if s.stat_var == sv for f in s.group_ids),
            }
        yield candidates, dispatched


def held_runs(plan: ReadPlan, *, coverage_index: CoverageIndex | None) -> tuple[HeldRun, ...]:
    """Every run of excluded years past the served actual years, partial runs first.

    Raises:
        CatalogueNotBound: no origin catalogue is bound, so partial marks cannot be read.
    """
    cut_catalogue()
    return read_runs(_member_reads(plan, coverage_index))


def plan_runs(plan: ReadPlan, *, coverage_index: CoverageIndex | None) -> tuple[HeldRun, ...]:
    """The runs recorded on `plan`, else read now."""
    if plan.held_runs is not None:
        return plan.held_runs
    return held_runs(plan, coverage_index=coverage_index)


def contained_kinds(window: TimeWindow, runs: Iterable[HeldRun]) -> frozenset[HeldKind]:
    """The opt-in a window needs to serve the `runs` it overlaps."""
    return frozenset(run.kind for run in runs if run.overlaps(window))


def held_back(plan: ReadPlan, runs: Iterable[HeldRun]) -> list[HeldBack]:
    return _stated(runs, years=plan.years, include=opt_in(plan.years), names=_catalogue_names())


def window_held_back(window: IdentityWindow, runs: Iterable[HeldRun]) -> list[HeldBack]:
    """The runs of a composite's parts as Search states them, which must match how a mint of the
    composite states them.
    """
    years, include = _window_read(window)
    return _stated(runs, years=years, include=include, names=_catalogue_names())


def merged_held_back(window: IdentityWindow, stated: Iterable[HeldBack]) -> list[HeldBack]:
    """The runs several answers state, merged per kind and source."""
    held = list(stated)
    names = {h.source: h.source_name for h in held}
    runs = merged_runs(
        HeldRun(kind=h.kind, source=h.source, start_year=h.start_year, end_year=h.end_year)
        for h in held
    )
    years, include = _window_read(window)
    return _stated(runs, years=years, include=include, names=names.get)


def _window_read(window: IdentityWindow) -> tuple[PlanYears, frozenset[HeldKind]]:
    """The years and kinds a read of `window` covers. An open end stops at the clock year, as in the
    mint's election.
    """
    include = frozenset(window.include or ())
    if not isinstance(window, IdentityWindowRange):
        return None, include
    years = read_range(TimeWindow(start_year=window.start_year, end_year=window.end_year))
    return (years, include) if years is not None else (None, frozenset())


def _catalogue_names() -> Callable[[str], str | None]:
    """The source names a mint gives its excluded runs."""
    catalogue = cut_catalogue()
    return lambda source: dataset_name(source, catalogue=catalogue)


def _stated(
    runs: Iterable[HeldRun],
    *,
    years: PlanYears,
    include: frozenset[HeldKind],
    names: Callable[[str], str | None],
) -> list[HeldBack]:
    assert include <= HELD_KINDS, include
    bounds = years if isinstance(years, TimeWindow) else None
    return [
        HeldBack(
            kind=run.kind,
            served=run.served(bounds, include=include),
            source=run.source,
            source_name=names(run.source),
            start_year=run.start_year,
            end_year=run.end_year,
            reported_share=None,
        )
        for run in runs
    ]
