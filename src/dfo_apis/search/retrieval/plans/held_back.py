"""Partly reported and projected runs in an answer's sources. Search reports them
on `resolved.coverage.held_back` regardless of the window and uses them to decide
a named window's opt-in.

The runs are read from facet metadata by the rules the mint records its cut runs by
(`dfo_data_tools.materialise.facets.held_runs.read_runs`), over the entries the mint reads: each member's
candidates merged across the places or role tuples the answer names, and the facet ids the
plan dispatches of them. A pair plan takes each member's probe (`PairPlan.probes`,
the probe a mint builds from its bound places), and a role-bearing one without a probe the
candidates of the coverage probe a mint reads (`dfo_data_tools.materialise.facets.candidates.coverage_probe`), read
alone, with the group's selection and continuation for a bulk read. Every bulk plan is
role-bearing (`read_plan.plan_role_read`).

A `partial` run is the partly reported period through the newest year in the
served facets. A `projected` run extends a served observation group past its
actual years. Only the mint, which reads the rows, states a partial run's
reported share, so Search states none.

Every run is stated, whatever the read's window. It is served when the window's `include`
names its kind and the window has a year of it. Several answers merged into one state the
union of their runs (`merged_held_back`).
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
from dfo_data_tools.indexes.source_facts.held_back import HELD_KINDS, cut_catalogue
from dfo_data_tools.indexes.source_facts.member_folds import dataset_name
from dfo_data_tools.materialise.facets.candidates import bound_coverage_facets_of
from dfo_data_tools.materialise.facets.held_runs import HeldRun, merged_runs, read_runs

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
    """Each member of `plan`'s candidates and the facet ids the plan dispatches of them: its
    probe's (`PairPlan.probes`, else for a role-bearing plan those of the coverage probe a
    mint reads, without the probe's admission and breadth, which no run reads) and its
    served groups, or in bulk the group's selection and continuation. The members without
    a probe read their coverage candidates in one pass (`bound_coverage_facets_of`), so a
    bulk plan over a large family scans the index once."""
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
    """Every run of excluded years in `plan`'s sources past its served actual years,
    whatever its window (module docstring), partial runs first.

    Raises:
        CatalogueNotBound: no origin catalogue is bound, so partial marks cannot be read.
    """
    cut_catalogue()
    return read_runs(_member_reads(plan, coverage_index))


def plan_runs(plan: ReadPlan, *, coverage_index: CoverageIndex | None) -> tuple[HeldRun, ...]:
    """The runs recorded on `plan` when the answer reported them (`ReadPlan.held_runs`, set
    by `facets.filters.plan_answer`), else read now (`held_runs`), for a plan no answer
    stated, such as one a preview derived from it."""
    if plan.held_runs is not None:
        return plan.held_runs
    return held_runs(plan, coverage_index=coverage_index)


def _overlaps(years: PlanYears, run: HeldRun) -> bool:
    """Whether a read of `years` has a year of `run`: every date, `latest` (which serves
    each group's newest year, including a later run when the read opts in), or a range sharing
    a year with it."""
    if not isinstance(years, TimeWindow):
        return True
    return (years.end_year is None or years.end_year >= run.start_year) and (
        years.start_year is None or years.start_year <= run.end_year
    )


def contained_kinds(window: TimeWindow, runs: Iterable[HeldRun]) -> frozenset[HeldKind]:
    """The kinds of `runs` overlapping `window`, the opt-in a window naming those
    years needs to serve them."""
    return frozenset(run.kind for run in runs if _overlaps(window, run))


def held_back(plan: ReadPlan, runs: Iterable[HeldRun]) -> list[HeldBack]:
    """Every run of `runs`, whatever the read's window, as Search states them, each served
    when the window's `include` names its kind (`plan_series.opt_in`) and the window has a
    year of it, and named by the origin catalogue's provenance table."""
    return _stated(runs, years=plan.years, include=opt_in(plan.years), names=_catalogue_names())


def window_held_back(window: IdentityWindow, runs: Iterable[HeldRun]) -> list[HeldBack]:
    """Every run of `runs`, a composite's (merged from its component plans by
    `answer.composite_answer.read_composite_plans`), as Search states them under the
    identity's `window`, as a mint of the composite states them
    (`dfo_apis.datasets.versions.manifests.coverage.held_back_coverage`): each served when the window's `include`
    names its kind and the years a read of the window covers have a year of it
    (`_window_read`), and named by the origin catalogue's provenance table."""
    years, include = _window_read(window)
    return _stated(runs, years=years, include=include, names=_catalogue_names())


def merged_held_back(window: IdentityWindow, stated: Iterable[HeldBack]) -> list[HeldBack]:
    """The runs several answers state (`stated`, each answer's `Coverage.held_back`) as the
    answer merging them under the identity's `window` states them: merged per kind and
    source (`held_runs.merged_runs`), as one read of the answers' union merges its sources'
    runs, each served as `window_held_back` serves it, and named as the answers named it."""
    held = list(stated)
    names = {h.source: h.source_name for h in held}
    runs = merged_runs(
        HeldRun(kind=h.kind, source=h.source, start_year=h.start_year, end_year=h.end_year)
        for h in held
    )
    years, include = _window_read(window)
    return _stated(runs, years=years, include=include, names=names.get)


def _window_read(window: IdentityWindow) -> tuple[PlanYears, frozenset[HeldKind]]:
    """The years a read of the identity's `window` covers and the kinds it serves: a range
    ending where a read of it ends (`read_plan.read_range`), so an open end stops at the
    clock year as the mint's election does, or every date for an `all` or `latest` window,
    and the kinds its `include` names. An empty range serves neither kind."""
    include = frozenset(window.include or ())
    if not isinstance(window, IdentityWindowRange):
        return None, include
    years = read_range(TimeWindow(start_year=window.start_year, end_year=window.end_year))
    return (years, include) if years is not None else (None, frozenset())


def _catalogue_names() -> Callable[[str], str | None]:
    """The name the bound origin catalogue's provenance table gives each source, as a mint's
    excluded run names it (`dfo_data_tools.indexes.source_facts.member_folds.dataset_name`): for a declared dataset's
    id, the name its members' rows share, else its declared label."""
    catalogue = cut_catalogue()
    return lambda source: dataset_name(source, catalogue=catalogue)


def _stated(
    runs: Iterable[HeldRun],
    *,
    years: PlanYears,
    include: frozenset[HeldKind],
    names: Callable[[str], str | None],
) -> list[HeldBack]:
    """`runs` as Search states them, each served when `include` names its kind and a read of
    `years` has a year of it (`_overlaps`), and named by `names`."""
    assert include <= HELD_KINDS, include
    return [
        HeldBack(
            kind=run.kind,
            served=run.kind in include and _overlaps(years, run),
            source=run.source,
            source_name=names(run.source),
            start_year=run.start_year,
            end_year=run.end_year,
            reported_share=None,
        )
        for run in runs
    ]
