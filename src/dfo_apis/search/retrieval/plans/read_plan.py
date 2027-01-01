"""Choose what the observation preview reads: a `PairPlan` listing each group, or a `BulkPlan` when
a role-bearing population exceeds `obs_preview_max_pairs`.

Both elect as a mint of the Spec does, so the preview, headline and download agree with it. Counts,
dates, members and sources come from the rows left after filters, unit decisions and omissions.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from dfo_apis.search.families.series.reading_coverage import (
    ReadingCoverage,
    observed_years,
)
from dfo_apis.search.models.spec.observations import ServedLatest
from dfo_apis.search.models.terms.grammar import TimeWindow
from dfo_apis.search.models.terms.scope_window import read_range as _read_range
from dfo_apis.search.models.terms.scope_window import role_read_years
from dfo_apis.search.reading.words.dates import read_window
from dfo_apis.search.render.observations import PreviewMode, preview_mode
from dfo_apis.search.retrieval.plans.elected_dataset import (
    elected_datasets,
    provenance_axis,
    publishes,
)
from dfo_apis.search.retrieval.plans.facet_election import (
    RoleBulkCandidate,
)
from dfo_apis.search.retrieval.plans.plan_kinds import (
    BulkPlan,
    Election,
    PairPlan,
    ReadPlan,
    names_places,
    plan_pairs,
)
from dfo_apis.search.retrieval.plans.plan_series import (
    PlanRoles,
    PlanSeries,
    PlanYears,
    ServedDates,
    ServedYears,
    dates_within,
    facet_dates,
    has_points,
    kept_dates,
    kept_points,
    opt_in,
    role_election,
    series_dates,
    served_dates_hull,
    year_of,
)
from dfo_apis.search.runtime import request_clock
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.indexes.binding.catalogue import current_unit_hold
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.views.members import absent_readings
from dfo_data_tools.indexes.series_coverage.coverage_types import COVERAGE_ROLE_AXES
from dfo_data_tools.indexes.series_coverage.schema import ABSENT_ENTITY
from dfo_data_tools.indexes.statvar_members.role_elections import antichain_minimal_ids
from dfo_data_tools.materialise.facets.candidates import (
    MemberProbe,
    NationalCurrency,
)
from dfo_data_tools.materialise.facets.national_currency import NationalCurrencyHold

if TYPE_CHECKING:
    from dfo_apis.search.families.series.member_facts import MemberFacts
    from dfo_apis.search.reading.words.dates import DateRequest
    from dfo_apis.search.retrieval.plans.facet_policy import DeclaredPolicies
    from dfo_data_tools.indexes.series_coverage.schema import YearHorizon


def current_year() -> int:
    return request_clock.today().year


class NoYearsToRead(Exception):
    """An empty range after applying the coverage horizon. The resolver answers `no_observations`."""


def read_range(
    window: TimeWindow, *, first_year: int | None = None, last_year: int | None = None
) -> TimeWindow | None:
    """The years a range read covers, which must be those a mint of the answer's Spec reads."""
    return _read_range(
        window, clock_year=current_year(), first_year=first_year, last_year=last_year
    )


def plan_years(
    date_request: DateRequest | None,
    *,
    first_year: int | None = None,
    last_year: int | None = None,
) -> PlanYears:
    """The years a preview for `date_request` reads.

    Raises:
        NoYearsToRead: the range has no year.
    """
    if date_request is None:
        return None
    if date_request.latest:
        return "latest"
    window = date_request.read
    assert window is not None  # DateRequest's either/or invariant
    return _range_years(window, first_year=first_year, last_year=last_year)


def confirming_years(date_request: DateRequest | None) -> PlanYears:
    """The years a member-confirming read covers: for a trailing span, every span its answer can
    settle on.

    Raises:
        NoYearsToRead: the range has no year.
    """
    window = read_window(date_request)
    if window is None:
        return plan_years(date_request)
    return _range_years(window)


def _range_years(
    window: TimeWindow, *, first_year: int | None = None, last_year: int | None = None
) -> TimeWindow:
    years = read_range(window, first_year=first_year, last_year=last_year)
    if years is None:
        raise NoYearsToRead
    return years


def reads_dates(
    date_request: DateRequest | None, places: Collection[str] = (), *, share_latest_year: bool
) -> bool:
    """Whether an election for `date_request` reads facet dates, as a mint's probe does."""
    return date_request is not None and (
        not date_request.latest or names_places(places, share_latest_year=share_latest_year)
    )


@dataclass(frozen=True)
class RoleYears:
    """A role read's plan years and, for a range, every year in it (`listed`)."""

    years: PlanYears
    listed: tuple[str, ...] | None

    @property
    def bounds(self) -> tuple[int | None, int | None]:
        """None bounds for a `latest` or dateless read, which confirms on every year."""
        if isinstance(self.years, TimeWindow):
            return self.years.start_year, self.years.end_year
        return None, None


def role_years(date_request: DateRequest | None, horizon: YearHorizon) -> RoleYears:
    """The years a role read confirms on, plans and lists, by the rule the Datasets mint admits a
    window.

    Raises:
        NoYearsToRead: the range has no year.
        WindowTooLong: the range exceeds `scope_max_window_years`.
    """
    window = read_window(date_request)
    if date_request is None or window is None:
        return RoleYears(years=plan_years(date_request), listed=None)
    years = role_read_years(
        window,
        horizon=horizon,
        clock_year=current_year(),
        asked_years=None if date_request.trailing is None else date_request.trailing.years,
    )
    if years is None:
        raise NoYearsToRead
    assert years.start_year is not None and years.end_year is not None  # both bounds set
    listed = tuple(str(y) for y in range(years.start_year, years.end_year + 1))
    return RoleYears(years=years, listed=listed)


def opted_in[P: PairPlan | BulkPlan](plan: P, include: Collection[str]) -> P:
    """`plan` stating `include` as its opt-in, where its window excludes all those kinds so every
    read serves them alike.
    """
    if not isinstance(plan.years, TimeWindow):
        return plan
    stated = sorted(include) or None
    served = plan.served_years
    if served is not None and isinstance(served.elected_under, TimeWindow):
        served = replace(
            served, elected_under=served.elected_under.model_copy(update={"include": stated})
        )
    return replace(
        plan, years=plan.years.model_copy(update={"include": stated}), served_years=served
    )


def year_window(year: int, years: PlanYears) -> TimeWindow:
    return TimeWindow(start_year=year, end_year=year, include=sorted(opt_in(years)) or None)


def minimal_constraint_svs(
    sv_dcids: Sequence[str], member_constraints: Mapping[str, Mapping[str, str]]
) -> list[str]:
    """The antichain-minimal members, so a family's total and part do not appear together.

    Members with unknown constraints are kept, since an empty default could remove a valid sibling.
    """
    readings = absent_readings(get_index())
    keys_by_sv = {
        sv: frozenset(member_constraints[sv]) for sv in sv_dcids if sv in member_constraints
    }
    return list(antichain_minimal_ids(keys_by_sv, sv_dcids, readings=readings))


def points_in_years(facet: Facet, years: PlanYears) -> int:
    """The observation count of `facet` within `years`, as option coverage shows it."""
    if not isinstance(years, TimeWindow):
        if facet.dates and facet.dates_complete:
            return len(kept_points(facet, facet.dates, include=frozenset()))
        span = (facet.earliest_date, facet.latest_date)
        return facet.obs_count if kept_dates(facet, span) is not None else 0
    if not has_points([facet], years):
        return 0
    if facet.dates and facet.dates_complete:
        inside = dates_within(facet.dates, years)
        return len(kept_points(facet, inside, include=years.opt_in))
    return facet.obs_count


@dataclass(frozen=True)
class WindowGap:
    """The asked years a place has no point in, and the dates served with the window removed."""

    years: TimeWindow
    first: str | None
    last: str | None


def asked_years(date_request: DateRequest | None) -> TimeWindow | None:
    """The years the request asks for, without the coverage floor and cap of a role read. None for
    latest, dateless or empty ranges.
    """
    if date_request is None or (window := date_request.read) is None:
        return None
    return read_range(window)


def window_gap(plan: ReadPlan | None, years: TimeWindow) -> WindowGap:
    """The gap left by a range read that found no point. `plan` is the answer's plan with the window
    removed, so no separate election runs.
    """
    first, last = (
        served_dates_hull(served_dates(plan).values()) if plan is not None else None
    ) or (
        None,
        None,
    )
    return WindowGap(years=years, first=first, last=last)


def plan_window_gap(plan: ReadPlan, date_request: DateRequest | None) -> WindowGap | None:
    """The gap of a pair plan that has no point in the requested range. None for a bulk plan, a
    request with no range, or candidates with no data.
    """
    years = asked_years(date_request)
    if years is None or not isinstance(plan, PairPlan):
        return None
    if not any(f.obs_count > 0 for s in plan.series for f in s.candidates):
        return None
    return window_gap(plan.every_date(), years)


def served_latest(
    plan: ReadPlan,
    served: Mapping[tuple[str, tuple[tuple[str, str], ...]], Sequence[tuple[object, ...]]],
    *,
    read: Collection[tuple[str, tuple[tuple[str, str], ...]]] | None,
    as_planned: bool,
) -> ServedLatest | None:
    """Summarise the groups a role-bearing `latest` preview served.

    `read` lists the groups successfully read, None for all; the rest keep their coverage-index
    dates. Returns None when the planned headline stands.
    """
    if plan.years != "latest" or plan.roles is None or not served:
        return None
    years = {year_of(str(point[0])) for points in served.values() for point in points}
    if len(years) != 1 or (year := years.pop()) is None:
        return None
    elected = plan.elected_years or {}
    if as_planned and all(elected.get(sv) == year for sv in plan.members):
        return None
    roles = set(plan.roles.role_names.values())
    by_role: dict[str, set[str]] = {}
    for _sv, role_tuple in served:
        for role, dcid in role_tuple:
            if role in roles and dcid != ABSENT_ENTITY:
                by_role.setdefault(role, set()).add(dcid)
    return ServedLatest(
        year=year,
        series=len(served),
        role_counts={role: len(dcids) for role, dcids in by_role.items()},
        served=frozenset(served),
        read=None if read is None else frozenset(read),
    )


def read_in_years[P: PairPlan | BulkPlan](plan: P, years: frozenset[int]) -> P | None:
    """`plan` read over the span of `years`, keeping the facets elected under its window. None when
    it has none of those years.

    A bulk plan lists only those years, but its population and row counts follow the span. A
    composite preview uses this to match its component mint. `latest` plans are refused, since
    served years cannot narrow them.
    """
    own = plan.years
    assert own != "latest", "a plan read in served years reads a range or every date"
    kept = sorted(
        year
        for year in years
        if own is None
        or (
            (own.start_year is None or own.start_year <= year)
            and (own.end_year is None or year <= own.end_year)
        )
    )
    if not kept:
        return None
    served = ServedYears(years=frozenset(kept), elected_under=own)
    span = served.span
    if isinstance(plan, BulkPlan):
        return replace(
            plan,
            years=span,
            read_years=tuple(str(year) for year in kept),
            served_years=served,
            held_runs=None,
        )
    each = [year_window(year, own) for year in kept]

    def kept_series(s: PlanSeries) -> bool:
        if not s.candidates:
            return True
        facets = s.candidates if s.unservable else s.group
        return any(has_points(facets, y) for y in each)

    return replace(
        plan,
        years=span,
        series=tuple(s for s in plan.series if kept_series(s)),
        served_years=served,
        held_runs=None,
    )


def served_units(plan: ReadPlan) -> frozenset[str | None]:
    """The native units of the facets `plan` serves."""
    if isinstance(plan, PairPlan):
        return frozenset(s.group[0].unit for s in plan.served if s.group)
    if plan.population == 0:
        return frozenset()
    return frozenset(facet.unit for facet in plan.served_facets)


def served_facet_keys(plan: ReadPlan) -> frozenset[tuple[str | None, str | None]]:
    if isinstance(plan, PairPlan):
        return frozenset((f.unit, provenance_axis(f)) for s in plan.served for f in s.group)
    if plan.population == 0:
        return frozenset()
    return frozenset((facet.unit, provenance_axis(facet)) for facet in plan.served_facets)


def plan_roles(plan: ReadPlan) -> tuple[str, ...]:
    if plan.roles is not None:
        return tuple(dict.fromkeys(plan.roles.role_names.values()))
    if isinstance(plan, BulkPlan):
        return ()
    return tuple(dict.fromkeys(role for s in plan.series for role, _dcid in s.role_tuple))


def served_role_entities(plan: ReadPlan, role: str) -> frozenset[str]:
    if isinstance(plan, PairPlan):
        return frozenset(dcid for s in plan.served for r, dcid in s.role_tuple if r == role)
    return frozenset().union(
        *(
            candidate.pairs.members_with_data(first_year=first, last_year=last, role=role)
            for _sv, candidate, (first, last) in plan.member_pairs()
        )
    )


def dated_without_complete_dates(facets: Iterable[Facet]) -> bool:
    return any(f.obs_count > 0 and (not f.dates or not f.dates_complete) for f in facets)


def series_years(series: PlanSeries, years: PlanYears) -> frozenset[int]:
    """Kept dates' years when facets have complete dates, else every year of the span."""
    if years != "latest" and not dated_without_complete_dates(series.group):
        read = years if isinstance(years, TimeWindow) else None
        return frozenset(year for d in series.point_dates(read) if (year := year_of(d)) is not None)
    span = series_dates(series, years)
    first, last = (year_of(span[0]), year_of(span[1])) if span is not None else (None, None)
    return (
        frozenset(range(first, last + 1)) if first is not None and last is not None else frozenset()
    )


def read_years(plan: ReadPlan) -> frozenset[int]:
    """The years a read of `plan` can find a row in."""
    if isinstance(plan, PairPlan) and plan.years != "latest":
        return frozenset[int]().union(*(series_years(s, plan.years) for s in plan.served))
    spans = (
        [plan.series_dates(s) for s in plan.served]
        if isinstance(plan, PairPlan)
        else served_dates(plan).values()
    )
    years: set[int] = set()
    for span in spans:
        first, last = (year_of(span[0]), year_of(span[1])) if span else (None, None)
        if first is not None and last is not None:
            years.update(range(first, last + 1))
    return frozenset(years)


def series_points(series: PlanSeries, read: TimeWindow | None) -> int:
    """Count the points `series` serves within `read`.

    Materialise keeps one row per date across facets sharing provenance, method and unit. With
    incomplete dates, each facet's observations are counted.
    """
    if dated_without_complete_dates(series.group):
        return sum(f.obs_count for f in series.group)
    return len(series.point_dates(read))


def facets_served(plan: ReadPlan) -> list[Facet]:
    """The facets `plan` serves, which coverage counts and every answer cites.

    A pair plan orders them by points, then source and facet id, so a first answer and its resubmit
    cite the same order whatever order places were probed in.
    """
    if isinstance(plan, PairPlan):
        read = plan.years if isinstance(plan.years, TimeWindow) else None
        points: dict[str | None, int] = {}
        facets: list[Facet] = []
        for s in plan.served:
            n = 1 if plan.years == "latest" else series_points(s, read)
            for provenance in {provenance_axis(f) for f in s.group}:
                points[provenance] = points.get(provenance, 0) + n
            facets.extend(s.group)
        return sorted(
            facets,
            key=lambda f: (
                -points[provenance_axis(f)],
                provenance_axis(f) or "",
                f.facet_id or "",
            ),
        )
    if plan.elected is None:
        return []
    served = plan.served_facet_ids
    return [
        Facet(
            obs_count=c.pair_count,
            earliest_date=None,
            latest_date=c.latest_date,
            facet_id=c.facet_id,
            provenance_id=c.provenance_id,
        )
        for c in (
            *plan.served_facets,
            *(plan.candidates[facet_id] for facet_id in plan.continuing if facet_id not in served),
        )
    ]


def served_dates(plan: ReadPlan) -> dict[str, ServedDates]:
    """The first and last dates served for each `StatVar`; bulk reads are at year grain.

    Coverage's window and every answer's variable dates come from here, so they agree.
    """
    if isinstance(plan, PairPlan):
        by_sv: dict[str, list[ServedDates]] = {}
        for s in plan.served:
            if (dates := plan.series_dates(s)) is not None:
                by_sv.setdefault(s.stat_var, []).append(dates)
        return {
            sv: hull
            for sv, spans in by_sv.items()
            if (hull := served_dates_hull(spans)) is not None
        }
    if plan.elected is None:
        return {}
    served: dict[str, ServedDates] = {}
    for sv in plan.served_members:
        first, last = plan.member_years(sv)
        if plan.years == "latest":
            if first is not None and any(
                c.pairs.n_with_data(first_year=first, last_year=last)
                for c in plan.selected_candidates(sv)
            ):
                served[sv] = (str(first), str(first))
            continue
        spans = [
            kept
            for c in plan.served_candidates(sv)
            if (span := c.pairs.year_span(first_year=first, last_year=last)) is not None
            and (kept := kept_dates(c, (str(span[0]), str(span[1])), include=opt_in(plan.years)))
            is not None
        ]
        if spans:
            served[sv] = (
                min(start for start, _end in spans if start is not None),
                max(end for _start, end in spans if end is not None),
            )
    return served


def series_facets(plan: ReadPlan | None) -> list[Facet | RoleBulkCandidate]:
    """One facet per served observation group, with the provenance, method and unit its preview
    dispatches.
    """
    if plan is None:
        return []
    if isinstance(plan, BulkPlan):
        return list(plan.served_facets) if plan.population > 0 else []
    return [s.group[0] for s in plan.served]


def served_provenances(plan: ReadPlan | None) -> tuple[str, ...]:
    return tuple(
        dict.fromkeys(
            provenance for facet in series_facets(plan) if (provenance := provenance_axis(facet))
        )
    )


def data_years(plan: ReadPlan | None) -> tuple[int, int] | None:
    """The first and last years of each served group across every date, unclipped by the plan's
    years as `served_dates` is. None if absent or unbounded.
    """
    if plan is None:
        return None
    if isinstance(plan, PairPlan):
        hull = served_dates_hull(
            d for s in plan.served for d in s.group_dates(None) if d is not None
        )
        if hull is None:
            return None
        first, last = year_of(hull[0]), year_of(hull[1])
        return (first, last) if first is not None and last is not None else None
    spans = [
        span
        for _sv, c, (first, last) in plan.member_pairs()
        if c.pairs.year_span(first_year=first, last_year=last) is not None
        and (span := c.pairs.year_span(first_year=None, last_year=None)) is not None
    ]
    if not spans:
        return None
    return min(start for start, _end in spans), max(end for _start, end in spans)


def serves_continuation(plan: ReadPlan | None) -> bool:
    """Whether `plan` serves a point from a facet continuing an observation group past its last
    period, cut as a mint's `continuation_mask` cuts it.

    A scope read takes the last date from all the group's candidates, since a mint serves the whole
    selection. After `read_in_years` only dates in served years count. A bare last year is compared
    by year, since a full date in it would sort after it as a string.
    """
    if plan is None:
        return False
    served = plan.served_years
    if isinstance(plan, BulkPlan):
        if served is not None:
            return any(
                year in served.years
                for sv in plan.served_members
                for _facet_id, _role_tuple, by_year in plan.continued_years(sv)
                for year, _n in by_year
            )
        return any(
            sum(counts.values()) > sum(plan.elected_pairs[sv].values())
            for sv, counts in plan.continued_pairs.items()
        )
    windows: list[PlanYears] = (
        [plan.years]
        if served is None
        else [year_window(year, plan.years) for year in sorted(served.years)]
    )
    for s in plan.served:
        selection = plan.selections.get(s.stat_var, frozenset())
        continuing = [f for f in s.group if f.facet_id not in selection]
        if not continuing:
            continue
        hull = served_dates_hull(
            d
            for f in s.candidates
            if f.facet_id in selection and (d := facet_dates(f, plan.election_years))
        )
        last = hull[1] if hull is not None else None
        for f in continuing:
            for window in windows:
                dates = facet_dates(f, window)
                if dates is not None and dates[1] is not None and _after_last(dates[1], last):
                    return True
    return False


def _after_last(date: str, last: str | None) -> bool:
    if last is None:
        return True
    if not (len(last) == 4 and last.isdigit()):
        return date > last
    year = year_of(date)
    return year is not None and year > int(last)


def plan_coverage(plan: ReadPlan) -> ReadingCoverage | None:
    """The years served at each role tuple. None for a bulk plan, whose year spans may have gaps."""
    if isinstance(plan, BulkPlan):
        return None
    by_key: dict[str, list[Facet]] = {}
    for s in plan.served:
        by_key.setdefault(s.key[1], []).extend(s.group)
    return {
        key: years
        for key, facets in by_key.items()
        if (years := observed_years(facets)) is not None
    }


def serves_nothing(plan: ReadPlan) -> bool:
    """Whether `plan` should answer `no_observations`. Groups that no facet can dispatch keep the
    answer, so the preview can say why.
    """
    if isinstance(plan, BulkPlan):
        return plan.population == 0
    return not plan.served and not plan.unservable


def held_stat_vars(plan: ReadPlan) -> frozenset[str]:
    if isinstance(plan, PairPlan):
        return frozenset(s.stat_var for s in plan.held)
    if plan.population == 0:
        return frozenset()
    return frozenset(plan.served_members)


def stat_vars_with_points(plan: ReadPlan | None) -> frozenset[str]:
    if plan is None:
        return frozenset()
    if isinstance(plan, PairPlan):
        return frozenset(s.stat_var for s in plan.held)
    return frozenset(
        sv
        for sv in plan.served_members
        for first, last in (plan.member_years(sv),)
        if any(
            c.pairs.n_with_data(first_year=first, last_year=last)
            for c in plan.selected_candidates(sv)
        )
    )


def newest_served_year(plan: ReadPlan) -> int | None:
    lasts = (year_of(last) for _first, last in served_dates(plan).values())
    return max((year for year in lasts if year is not None), default=None)


def misses_judged_years(plan: ReadPlan, date_request: DateRequest | None) -> bool:
    """Whether `plan` has no data in the judged years. A trailing span reads wider years to confirm
    members, and points before the judged years do not count.
    """
    if serves_nothing(plan):
        return True
    if date_request is None or date_request.trailing is None:
        return False
    judged = date_request.judged.window
    assert judged is not None and judged.start_year is not None
    newest = newest_served_year(plan)
    return newest is None or newest < judged.start_year


def unserved_members(plan: ReadPlan | None) -> tuple[str, ...]:
    """The populated members the answer's one group or unit decision leaves out, in member order, as
    a mint names them in `coverage_below_scope`.
    """
    if plan is None or serves_nothing(plan):
        return ()
    named = {*plan.unserved, *plan.left_out}
    return tuple(sv for sv in plan.members if sv in named)


type RoleEntity = tuple[str, str]
"""A role key (`observationAbout`, `origin` or `destination`) and a dcid."""


def unserved_entities(plan: ReadPlan | None) -> frozenset[RoleEntity]:
    """The asked entities with no served point on a role, each role judged separately.

    Empty for no plan, a scope read (its places are not named) and a plan serving nothing.
    """
    if plan is None or serves_nothing(plan):
        return frozenset()
    bound = plan.roles.bound if plan.roles is not None else {}
    if isinstance(plan, PairPlan):
        if plan.scope:
            return frozenset()
        role_names = plan.roles.role_names if plan.roles is not None else {}
        key_by_role_name = {
            name: COVERAGE_ROLE_AXES[coverage_role] for coverage_role, name in role_names.items()
        }
        asked = {("observationAbout", dcid) for dcid in plan.places}
        asked.update(
            (COVERAGE_ROLE_AXES[coverage_role], dcid)
            for coverage_role, dcids in bound.items()
            for dcid in dcids
        )
        served = {
            (key_by_role_name.get(role, role), dcid)
            for s in plan.served
            for role, dcid in s.role_tuple
        }
        return frozenset(asked - served)
    if plan.elected is None or plan.roles is None:
        return frozenset()
    unserved: set[RoleEntity] = set()
    for coverage_role, asked_dcids in bound.items():
        if (role := plan.roles.role_names.get(coverage_role)) is None:
            continue
        served_dcids = frozenset().union(
            *(
                c.pairs.members_with_data(first_year=first, last_year=last, role=role)
                for _sv, c, (first, last) in plan.member_pairs()
            )
        )
        key = COVERAGE_ROLE_AXES[coverage_role]
        unserved.update((key, dcid) for dcid in asked_dcids - served_dcids)
    return frozenset(unserved)


def in_elected_datasets(plan: ReadPlan, member_facts: Mapping[str, MemberFacts]) -> ReadPlan:
    """`plan` with each family member kept to its elected dataset and elected again.

    A mint filters before it ranks and agrees declared defaults over the members still populated, so
    every resolver must pass its plan through here.
    """
    datasets = elected_datasets(member_facts)
    if not datasets:
        return plan
    indexed = replace(plan, index_sourced=all(sv in datasets for sv in plan.members))
    return indexed.narrowed(lambda sv, candidate: publishes(datasets, sv, candidate))


def preview_years(plan: ReadPlan | None) -> PlanYears:
    return plan.years if plan is not None else None


def plan_probes(plan: ReadPlan | None) -> Mapping[str, MemberProbe] | None:
    return plan.probes if isinstance(plan, PairPlan) else None


def plan_role_read(
    sv_dcids: Sequence[str],
    entity_lists: Sequence[Sequence[str]],
    *,
    years: PlanYears,
    read_years: Sequence[str] | None,
    candidates: Callable[[Sequence[str]], Mapping[str, RoleBulkCandidate]],
    series_count: Callable[[Sequence[str]], int],
    pair_series: Callable[[Sequence[str]], Iterable[PlanSeries]],
    member_probes: Callable[[Sequence[str]], Mapping[str, MemberProbe]],
    roles: PlanRoles,
    declared: DeclaredPolicies,
    elect: Election,
) -> ReadPlan:
    """Plan a role-bearing preview's read: per pair when both the bound pairs and the counted groups
    fit `obs_preview_max_pairs`, else one bulk read.

    `pair_series` and `member_probes` are called only for a pair plan, so neither is built for a
    bulk one.
    """
    members = tuple(sv_dcids)
    mode = preview_mode(
        role_bearing=True,
        places_defaulted=False,
        bound_pairs=len(members) * math.prod(len(entities) for entities in entity_lists),
        series_count=lambda: series_count(members),
    )
    if mode is not PreviewMode.ROLE_BULK:
        return plan_pairs(
            pair_series(members),
            share_latest_year=False,
            members=members,
            years=years,
            roles=roles,
            probes=member_probes(members),
            declared=declared,
            elect=elect,
        )
    merged = candidates(members)
    listed = tuple(read_years) if read_years is not None else None
    return BulkPlan(
        members=members,
        years=years,
        read_years=listed,
        **role_election(
            merged, members=members, read_years=listed, declared=declared, include=opt_in(years)
        )._asdict(),
        candidates=merged,
        roles=roles,
        declared=declared,
        elect=elect,
    )


# A national-currency binding applies to subject-only reads.
_HELD_NATIONAL_CURRENCY = NationalCurrency(role="observationAbout")


def plan_standard(
    facets_by_series: Mapping[tuple[str, str], Sequence[Facet]],
    *,
    share_latest_year: bool,
    members: Sequence[str],
    years: PlanYears,
    scope: bool = False,
    places: Sequence[str] = (),
    deadline: float | None = None,
    declared: DeclaredPolicies,
) -> PairPlan:
    """Plan a standard preview at `observationAbout`, or with `scope` one facet across every place.
    `places` includes those with no facet.
    """
    kept = set(members)
    return plan_pairs(
        (
            PlanSeries(
                stat_var=sv, role_tuple=(("observationAbout", entity),), candidates=tuple(facets)
            )
            for (sv, entity), facets in facets_by_series.items()
            if sv in kept
        ),
        share_latest_year=share_latest_year,
        members=members,
        years=years,
        scope=scope,
        places=places,
        deadline=deadline,
        declared=declared,
        national_currency=(
            _HELD_NATIONAL_CURRENCY
            if isinstance(current_unit_hold(), NationalCurrencyHold)
            else None
        ),
    )
