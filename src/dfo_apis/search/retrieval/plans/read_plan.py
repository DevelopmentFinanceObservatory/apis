"""Choose what the observation preview reads when resolving the answer.

Every consumer uses the `ReadPlan` on `Materialised.read_plan`.

- A `PairPlan` lists candidates keyed by `(stat_var, role tuple)` with their
  facets and the facet group selected for each. All members and places share
  the group serving the most members. The election uses `PairPlan.probes` and
  `dfo_data_tools.materialise.facets.group_facets.elect_probes`, as a mint of the Spec does. With one
  member, elect its method as well (`dfo_data_tools.materialise.run.served_rows.select_member_facets`),
  whether or not the index resolved it. `series_facets` records the lead facet
  of each candidate's group. `PairPlan.uncovered` lists eligible groups with
  data in the requested years only outside the selected facet group. They serve
  no observations. A scope-defaulted read elects one facet across all places
  (`facet_election.rank_scope_candidates`).
- A `BulkPlan` reads one facet for a role-bearing population when its bound-pair
  count or observation-group count exceeds `obs_preview_max_pairs`
  (`dfo_apis.search.render.observations.preview_mode`). The merged role
  index supplies the election over all members (`facet_election.select_role_candidate`).
  A single member also elects its method (`role_election`). A bulk plan can
  cover 1.6 million pairs without listing them.

Both plans use the antichain-minimal members and apply the `plan_years` window
before counting, ranking or dispatching. A pair plan builds only groups with data
in that window. Under `latest`, select one period for the entire read and serve
only groups with data at that period (`PairPlan.served`). Role-bearing `latest`
plans calculate `elected_years` once across the pooled rows before reduction. The
preview, headline and download use that election. A facet ranks by the number
of groups with data in the window, the years they cover, then facet count
(`dfo_data_tools.materialise.facets.facets.rank_candidates`), as in a mint of the same Spec.

Apply the request's facet filter once (`narrowed`). Decide requested units over
the same probes (`region.convertibility.decide_spec_unit`) and narrow the plan
to the elected units before dispatch. For native-currency conversion, remove
rows for entities without a unique currency (`omitting`). Counts, dates, members
and sources then reflect the rows served.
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
    """The year of the request's UTC day (`request_clock.today`)."""
    return request_clock.today().year


class NoYearsToRead(Exception):
    """An empty range after applying the coverage horizon (`read_range`). The resolver
    answers `no_observations`."""


def read_range(
    window: TimeWindow, *, first_year: int | None = None, last_year: int | None = None
) -> TimeWindow | None:
    """The years a range read covers for `window`, on every route, at this module's clock
    (`dfo_apis.search.models.terms.scope_window.read_range`). A plan's years are therefore the years a mint of the
    answer's Spec elects and reads under."""
    return _read_range(
        window, clock_year=current_year(), first_year=first_year, last_year=last_year
    )


def plan_years(
    date_request: DateRequest | None,
    *,
    first_year: int | None = None,
    last_year: int | None = None,
) -> PlanYears:
    """The years a preview for `date_request` reads, on every route: a range from
    `read_range` over the years it asks for (`DateRequest.read`, its opt-in included),
    whose bounds a role read passes from its coverage horizon. Raise `NoYearsToRead` when
    the range has no year."""
    if date_request is None:
        return None
    if date_request.latest:
        return "latest"
    window = date_request.read
    assert window is not None  # DateRequest's either/or invariant
    return _range_years(window, first_year=first_year, last_year=last_year)


def confirming_years(date_request: DateRequest | None) -> PlanYears:
    """The years a read confirming an answer's members reads for `date_request`: `plan_years`
    over `dates.read_window`, which for a trailing span has every span its answer can
    settle on. Raise `NoYearsToRead` when the range has no year."""
    window = read_window(date_request)
    if window is None:
        return plan_years(date_request)
    return _range_years(window)


def _range_years(
    window: TimeWindow, *, first_year: int | None = None, last_year: int | None = None
) -> TimeWindow:
    """`read_range` over `window`, raising `NoYearsToRead` when it has no year."""
    years = read_range(window, first_year=first_year, last_year=last_year)
    if years is None:
        raise NoYearsToRead
    return years


def reads_dates(
    date_request: DateRequest | None, places: Collection[str] = (), *, share_latest_year: bool
) -> bool:
    """Whether a facet read that elects for `date_request` reads each facet's dates: under a
    range alone, the one window an election judges by dates
    (`dfo_data_tools.materialise.facets.facets.overlaps_window`), as a mint's probe does, and under
    `latest` where the answer names `places` (`names_places`)."""
    return date_request is not None and (
        not date_request.latest or names_places(places, share_latest_year=share_latest_year)
    )


@dataclass(frozen=True)
class RoleYears:
    """A role read's years for one request over a coverage horizon (`role_years`): the
    plan's years, and for a range the SDMX year list (`listed`), every year in it."""

    years: PlanYears
    listed: tuple[str, ...] | None

    @property
    def bounds(self) -> tuple[int | None, int | None]:
        """The first and last year a coverage lookup confirms on; both None for a
        `latest` or dateless read, which confirms on every year."""
        if isinstance(self.years, TimeWindow):
            return self.years.start_year, self.years.end_year
        return None, None


def role_years(date_request: DateRequest | None, horizon: YearHorizon) -> RoleYears:
    """The years a role read confirms on, plans and lists for `date_request`, on every
    role route: for a range, `dfo_apis.search.models.terms.scope_window.role_read_years`, the rule the Datasets
    mint admits a window by. Raise `NoYearsToRead` when the range has no year, and
    `dfo_apis.search.models.terms.scope_window.WindowTooLong` when it exceeds `scope_max_window_years`,
    which for a trailing span counts the years it asks for. A trailing span reads every
    span its answer can settle on (`dates.read_window`)."""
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
    """`plan` stating `include` as its range's opt-in (`TimeWindow.include`), for a plan read
    for every excluded year whose window excludes all kinds in `include`
    (`region.facets.settled_opt_in`), which every read of it therefore serves alike. A plan
    reading `latest` or every date is unchanged."""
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
    """A window for `year` that preserves `years`' opt-in kinds (`opt_in`)."""
    return TimeWindow(start_year=year, end_year=year, include=sorted(opt_in(years)) or None)


def minimal_constraint_svs(
    sv_dcids: Sequence[str], member_constraints: Mapping[str, Mapping[str, str]]
) -> list[str]:
    """Return antichain-minimal members, preserving `sv_dcids` order.

    This keeps a family's total and part from appearing together. Members missing from
    `member_constraints` have unknown constraint sets, so the antichain keeps them. An empty
    default could remove a valid sibling.
    """
    readings = absent_readings(get_index())
    keys_by_sv = {
        sv: frozenset(member_constraints[sv]) for sv in sv_dcids if sv in member_constraints
    }
    return list(antichain_minimal_ids(keys_by_sv, sv_dcids, readings=readings))


def points_in_years(facet: Facet, years: PlanYears) -> int:
    """The observation count for `facet` within `years`, as shown in option coverage.
    Within a range, `kept_points` counts retained dates when dates are complete. Otherwise
    use the full count if the facet overlaps the range (`has_points`), or zero if it does
    not. For `latest` and every-date reads, count retained dates when complete; otherwise
    use `kept_dates` to return zero if no period remains, or the full count."""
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
    """Data unavailable at a place with no point in the requested years: those years (`asked_years`),
    and the first and last dates the selected facets serve with the window removed
    (None when it serves none). A carrier with such a gap answers `no_observations` for the
    window, its `year_unavailable` fact built from it alone
    (`engine.departures.window_gap_fact`)."""

    years: TimeWindow
    first: str | None
    last: str | None


def asked_years(date_request: DateRequest | None) -> TimeWindow | None:
    """The requested years, using the standard route's rules
    (`read_range` with no coverage floor or cap): an open start stays open, and an open end
    stops at the current year unless the request starts after it. Every window answer names
    these. A role read's horizon-clamped years (`role_years`) serve its read alone. A
    trailing span asks for the calendar years its words cover.
    None for a latest or dateless request, or a range with no years."""
    if date_request is None or (window := date_request.read) is None:
        return None
    return read_range(window)


def window_gap(plan: ReadPlan | None, years: TimeWindow) -> WindowGap:
    """The gap the years asked (`asked_years`) leave in an answer whose read did not find any point
    in the years it read. Only a range leaves one, so `years` is a range: a `latest` or
    every-date read has a point wherever data is available (`has_points`).

    `plan` is the plan the same answer builds with the window removed. The span is the
    first and last dates that plan serves (`served_dates`), so the departure names the years a
    dateless answer states and runs no separate election. None states no span."""
    first, last = (
        served_dates_hull(served_dates(plan).values()) if plan is not None else None
    ) or (
        None,
        None,
    )
    return WindowGap(years=years, first=first, last=last)


def plan_window_gap(plan: ReadPlan, date_request: DateRequest | None) -> WindowGap | None:
    """Describe a pair plan's coverage outside an empty requested range. Read the same
    candidates with the range removed (`window_gap`, `PairPlan.every_date`), keeping any
    provenance pin. Return `None` for `latest` or dateless requests, bulk plans whose
    candidates cannot extend outside the window, or plans with no candidate data."""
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
    """Summarise the groups a role-bearing `latest` preview served, keyed by `StatVar`
    and role tuple. Each point in `served` starts with its date. Count the groups and
    distinct dcids per graph role in their one served year, as a mint counts that year.
    `read` lists all groups successfully read, or `None` for every group in the plan.
    Undispatched and failed groups keep their coverage-index dates.

    Return `None` for another window, a preview with no groups or with multiple years, or
    a preview that confirms the planned headline. If `as_planned` is true for the groups
    the preview read and every member elected the observed year, keep the planned headline.
    A changed result can restate it (`observations.fetch._restated_headline`)."""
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
    """`plan` read over the closed span of the years of `years` its years cover, keeping
    the facets it elected under its years and that window for every later election
    (`ServedYears`, `election_years`). Every observation group, pair, count and limit it states then
    reads the span. A pair plan keeps an observation group whose elected facets have a point
    in one of those years (`has_points`, `PairPlan.held`), an unservable group whose
    candidates have one (`PlanSeries.unservable`), and a group whose candidates the facet
    filter removed, which the read counts as rejected; a bulk plan lists those years alone
    as its SDMX year list (`BulkPlan.read_years`), so a bulk read does not take any row of a year
    inside the span that `years` leaves out. None when its years have no year of
    `years`. A bulk plan's population and row counts (`BulkPlan.population`,
    `BulkPlan.observation_count`) follow the span of the years kept, so they are exact when
    those years are contiguous.

    A composite's component preview reads its plan over the years the composite serves
    (`scope.composite.component_preview`), so it previews the facets a Datasets mint of the
    component elects under the component's window. Every such plan reads a range or
    every date: a `latest` plan reads one period per `StatVar`, which served years cannot
    narrow, and is refused."""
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
    """The native unit of each facet `plan` serves, None for a facet with no unit: the
    elected facets of each served observation group, which share one unit, or in bulk the facets the
    group's selection serves (`BulkPlan.served_facets`) while they serve any pair."""
    if isinstance(plan, PairPlan):
        return frozenset(s.group[0].unit for s in plan.served if s.group)
    if plan.population == 0:
        return frozenset()
    return frozenset(facet.unit for facet in plan.served_facets)


def served_facet_keys(plan: ReadPlan) -> frozenset[tuple[str | None, str | None]]:
    """The native unit and provenance-axis value (`provenance_axis`, a declared dataset's id
    for a member's facet) of each facet `plan` serves (`served_units`)."""
    if isinstance(plan, PairPlan):
        return frozenset((f.unit, provenance_axis(f)) for s in plan.served for f in s.group)
    if plan.population == 0:
        return frozenset()
    return frozenset((facet.unit, provenance_axis(facet)) for facet in plan.served_facets)


def plan_roles(plan: ReadPlan) -> tuple[str, ...]:
    """The graph roles `plan` reads its rows at: a role-bearing read's role names, else the
    roles bound by its observation groups."""
    if plan.roles is not None:
        return tuple(dict.fromkeys(plan.roles.role_names.values()))
    if isinstance(plan, BulkPlan):
        return ()
    return tuple(dict.fromkeys(role for s in plan.series for role, _dcid in s.role_tuple))


def served_role_entities(plan: ReadPlan, role: str) -> frozenset[str]:
    """The entities `plan` serves on graph role `role`: those its served groups bind there,
    or in bulk those the served facets' pairs have data there in each member's years.
    Both read the plan and the coverage index in memory."""
    if isinstance(plan, PairPlan):
        return frozenset(dcid for s in plan.served for r, dcid in s.role_tuple if r == role)
    return frozenset().union(
        *(
            candidate.pairs.members_with_data(first_year=first, last_year=last, role=role)
            for _sv, candidate, (first, last) in plan.member_pairs()
        )
    )


def dated_without_complete_dates(facets: Iterable[Facet]) -> bool:
    """Whether any data-bearing facet lacks a complete dated read."""
    return any(f.obs_count > 0 and (not f.dates or not f.dates_complete) for f in facets)


def series_years(series: PlanSeries, years: PlanYears) -> frozenset[int]:
    """The years a standard observation group serves under `years`: its kept dates' years when its
    facets include them all (`PlanSeries.point_dates`), else every year of its span."""
    if years != "latest" and not dated_without_complete_dates(series.group):
        read = years if isinstance(years, TimeWindow) else None
        return frozenset(year for d in series.point_dates(read) if (year := year_of(d)) is not None)
    span = series_dates(series, years)
    first, last = (year_of(span[0]), year_of(span[1])) if span is not None else (None, None)
    return (
        frozenset(range(first, last + 1)) if first is not None and last is not None else frozenset()
    )


def read_years(plan: ReadPlan) -> frozenset[int]:
    """The years a read of `plan` can find a row in: each pair series' own (`series_years`),
    under `latest` the one year it serves (`PairPlan.series_dates`), and for a bulk plan every
    year of each member's span (`served_dates`)."""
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
    """Count the points `series` serves within `read`, or across all dates if it is None.
    Materialise keeps one row per date across facets with the same provenance, method and
    unit, regardless of observation period (`dfo_data_tools.materialise.frames.facet_collapse`'s grain key). Apply
    the partial-mark rules from `read` to each facet (`PlanSeries.point_dates`). If any data-bearing
    facet has incomplete dates, count each facet's observations instead."""
    if dated_without_complete_dates(series.group):
        return sum(f.obs_count for f in series.group)
    return len(series.point_dates(read))


def facets_served(plan: ReadPlan) -> list[Facet]:
    """The facets `plan` serves: each observation group's elected facets, or in bulk the facets the
    group's selection serves (`BulkPlan.served_facets`) and those continuing the lead
    (`BulkPlan.continuing`), each as one facet including its
    provenance. Coverage counts its sources from them and every
    answer cites them (`region.facets.cited_facets`), so the count, the sentence and
    `resolved_sources` state the sources the preview reads.

    A pair plan orders them by source. Sum the point counts across all groups served by
    each source (one point per group under `latest`, otherwise `series_points` in the
    plan's years). Sort by largest sum, then provenance axis value
    (`elected_dataset.provenance_axis`), then facet
    id. The order is the plan's alone, so a first answer and its resubmit cite the same
    sources in the same order whatever order their places were probed in."""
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
    """The first and last dates among the points `plan` serves for each `StatVar`. For
    pair reads, use its served groups (`series_dates`). For bulk reads, use the pairs
    in dispatched facets (`BulkPlan.served_candidates`) within the member's years
    (`BulkPlan.member_years`), at year grain. Under `latest`, that is the member's elected
    year (`BulkPlan.member_year`). `kept_dates` removes excluded years. Omit a `StatVar` with
    no dated point in the plan.

    Coverage states its window from these dates and every answer dates its statistical variables from
    them (`spec_build.build_stat_vars`), so the years a sentence names are years the
    preview reads, on a first answer and on a resubmit alike."""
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
    """One facet per observation group `plan` serves, including the provenance, method
    and unit its preview dispatches. Use the lead from the group's facet election
    (`GroupElection.served`), whose facets share all three save the estimated method
    continuing it past its last year and, in an index-resolved family of several members,
    the method each observation group represents, or in bulk each facet the group's selection serves
    (`BulkPlan.served_facets`), the lead first."""
    if plan is None:
        return []
    if isinstance(plan, BulkPlan):
        return list(plan.served_facets) if plan.population > 0 else []
    return [s.group[0] for s in plan.served]


def served_provenances(plan: ReadPlan | None) -> tuple[str, ...]:
    """The distinct provenances from `series_facets`, in serving
    order, each read on the provenance axis (`elected_dataset.provenance_axis`), so a member
    provenance appears as its declared dataset's id."""
    return tuple(
        dict.fromkeys(
            provenance for facet in series_facets(plan) if (provenance := provenance_axis(facet))
        )
    )


def data_years(plan: ReadPlan | None) -> tuple[int, int] | None:
    """The first and last years of data served by `plan` across every date: the span
    of each served group's facets (`facet_dates` under no window), or in bulk the elected
    facet's pairs for each served `StatVar` with data in its years (`member_pairs`),
    unclipped by them. `served_dates` clips to those years, so its first date in a range
    can sit after a gap in the data. Return `None` if the plan is absent or no served
    group has both bounds."""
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
    """Whether `plan` serves a point from a facet continuing an observation group past its last period
    (`dfo_data_tools.materialise.facets.facets.continuation`). A facet outside the member's original selection
    (`PairPlan.selections`) supplies a continuation if it serves a date after the last
    date the selection has for that group (`dfo_data_tools.materialise.frames.columnar.continuation_mask`).
    A scope read serves one facet of the selection, and a mint of its Spec all of them,
    so take the last date from the group's candidates under the election window
    (`election_years`), as a mint cuts its rows to them before it masks them and as
    `BulkPlan.selected_ends` reads them. In bulk a continuing facet serves when
    it adds an observation to a role tuple (`BulkPlan.continued_pairs`). A plan
    `read_in_years` narrowed serves a continuation only where it has a date in a year the
    plan serves (`ServedYears.years`), since its reads keep their points in those years
    alone, so a continuation dated in a year of the span the plan does not serve serves no
    point. A selection's last date read under a range clips to a bare year where its facet
    lacks complete dates (`facet_dates`), and a full date in that same year would pass it as
    a string, so a bare last date is compared by year (`year_of`), narrowed plan or not.
    False for no plan."""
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
    """Whether `date` falls after `last`, a selection's last date (`serves_continuation`).
    It compares by year (`year_of`) where `last` is a bare year, else as dates. True when the selection
    has no date."""
    if last is None:
        return True
    if not (len(last) == 4 and last.isdigit()):
        return date > last
    year = year_of(date)
    return year is not None and year > int(last)


def plan_coverage(plan: ReadPlan) -> ReadingCoverage | None:
    """The years `plan` serves at each role tuple, keyed by its joined dcids
    (`PlanSeries.key`), across every `StatVar` it serves there (`PairPlan.served`), from each
    served group's facets. None for a bulk plan, whose pairs include year spans and not the
    years between, so no comparison can show it covers another."""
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
    """Whether `plan` should answer `no_observations` because it serves no observation
    group or, for a bulk read, no pair with data in its years.
    An observation group with points in the plan's years that no facet can dispatch
    (`PairPlan.unservable`) keeps the answer, whose preview says why it serves nothing."""
    if isinstance(plan, BulkPlan):
        return plan.population == 0
    return not plan.served and not plan.unservable


def held_stat_vars(plan: ReadPlan) -> frozenset[str]:
    """The statistical variables with an available point in `plan`'s years: those of its selected observation groups
    (`PairPlan.held`), or in bulk the members its read serves while it serves any pair."""
    if isinstance(plan, PairPlan):
        return frozenset(s.stat_var for s in plan.held)
    if plan.population == 0:
        return frozenset()
    return frozenset(plan.served_members)


def stat_vars_with_points(plan: ReadPlan | None) -> frozenset[str]:
    """The variables with a point in the years their plan reads. Use `PairPlan.held`
    for pair plans and, for bulk plans, the served members whose selected
    facets have a pair with data in their years (`BulkPlan.member_years`). Empty for
    no plan."""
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
    """The newest year `plan` has a point in, inside its years
    (`served_dates`), or None when it serves no dated point."""
    lasts = (year_of(last) for _first, last in served_dates(plan).values())
    return max((year for year in lasts if year is not None), default=None)


def misses_judged_years(plan: ReadPlan, date_request: DateRequest | None) -> bool:
    """Whether `plan` has no data in the years `date_request` judges by
    (`dates.DateRequest.judged`), so the answer is one for the window: it serves nothing
    (`serves_nothing`), or for a span counted back from now every point it serves lies
    before the judged years, though inside the wider years it read to confirm its members."""
    if serves_nothing(plan):
        return True
    if date_request is None or date_request.trailing is None:
        return False
    judged = date_request.judged.window
    assert judged is not None and judged.start_year is not None
    newest = newest_served_year(plan)
    return newest is None or newest < judged.start_year


def unserved_members(plan: ReadPlan | None) -> tuple[str, ...]:
    """The members of `plan` with data that the answer's one group leaves out, in member
    order, as a mint of the answer's Spec names them in `coverage_below_scope`'s
    `unserved_members`: those the plan's election leaves out (`PairPlan.unserved`,
    `BulkPlan.unserved`), and
    those the answer's unit decision leaves out (`left_out`). A member with no candidate
    is not named, as the mint names no unpopulated member. Empty for no plan and for a plan
    serving nothing, whose answer has no data at all. The answer names them in a
    `member_unavailable` departure (`engine.departures.spec_departure_facts`)."""
    if plan is None or serves_nothing(plan):
        return ()
    named = {*plan.unserved, *plan.left_out}
    return tuple(sv for sv in plan.members if sv in named)


type RoleEntity = tuple[str, str]
"""An entity on one role: its role key as an identity keys it (`spec_id.entity_role_key`:
`observationAbout`, `origin` or `destination`) and its dcid."""


def unserved_entities(plan: ReadPlan | None) -> frozenset[RoleEntity]:
    """The entities `plan` was asked to read on each role and serves no point at on that
    role: they have no data in its years, or contain it only in a facet outside the one group,
    or the one bulk facet, the plan serves. An entity bound on two roles is served or not
    on each separately. A provider that is also a member of the recipient group is unserved as
    a recipient when it gives nothing to itself, and served as the provider. An answer naming
    one states so in an `entity_unavailable` departure
    (`engine.departures.spec_departure_facts`).

    A pair plan checks `places` as subjects and the entities on its bound roles. It serves
    an entity on a role if a served observation group binds it there. Under `latest`, an
    entity whose observations end before its `StatVar`'s served period is unserved. A bulk plan was asked
    for the entities its roles bind, and serves on each role those its served facets include
    a pair with data for in the member's years (`BulkPlan.member_pairs`). Empty for no plan,
    for a scope read, whose places the answer does not name, and for a plan serving nothing,
    whose answer has no data at all. An entity whose rows a conversion left out of every
    `StatVar` (`omitting`) is unserved, since the plan drops its observation groups."""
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
    """`plan` with each member of an index-resolved family keeping only the candidates its
    elected dataset publishes (`elected_dataset.publishes`), and every group and bulk facet
    elected again from them (`narrowed`), under the defaults its populated members then
    declare (`declared_defaults`). A mint filters a member's candidates by the same test
    before it ranks (`dfo_data_tools.materialise.facets.candidates.dataset_candidates`), and agrees on declared
    defaults over the members still populated
    (`dfo_data_tools.materialise.facets.group_facets._group_declared_policies`), so an answer and a mint of its Spec elect within one dataset and under one method, and a
    member with data under another dataset alone serves nothing. Every resolver passes
    its plan through here. A plan every member of which has an elected dataset reads an
    index-resolved family, so its group agrees on provenance and unit alone
    (`PairPlan.index_sourced`, `BulkPlan.index_sourced`), as the mint's does
    (`MaterialisationRequest.index_sourced`). A plan none of whose members has an elected
    dataset is returned as it is."""
    datasets = elected_datasets(member_facts)
    if not datasets:
        return plan
    indexed = replace(plan, index_sourced=all(sv in datasets for sv in plan.members))
    return indexed.narrowed(lambda sv, candidate: publishes(datasets, sv, candidate))


def preview_years(plan: ReadPlan | None) -> PlanYears:
    """The years an answer reads (`plan.years`), which its unit election and facet options
    read too. An answer with no plan reads no facet: every date."""
    return plan.years if plan is not None else None


def plan_probes(plan: ReadPlan | None) -> Mapping[str, MemberProbe] | None:
    """Each member's election input in a pair plan (`PairPlan.probes`), which a unit
    decision reads so it elects the group the plan serves. None for a bulk plan or no plan,
    whose decision probes for itself."""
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
    """Plan a role-bearing preview's read over `sv_dcids`, every election under the defaults
    its members declare (`declared`).

    `sv_dcids` are the members the role-class election keeps
    (`role_resolve.elect_admitted_role_class`, the mint's `dfo_data_tools.indexes.statvar_members.role_elections.elect_role_class`), and
    the preview reads each of them at each role pair of `entity_lists`, one list per bound
    role. An observation group is one full role tuple, an open role's members
    included, as the bulk read serves it. The preview mode rule
    (`dfo_apis.search.render.observations.preview_mode`) decides. The plan reads each observation group independently when
    two counts fit `obs_preview_max_pairs`, the members times the bound pairs and
    `series_count(members)`, which counts groups with points in the plan's years from
    coverage. Only then does `pair_series(members)` build the groups and
    `member_probes(members)` each member's election input, so neither is built for a plan
    that reads in bulk. Above the cap one bulk read serves the facet
    `facet_election.select_role_candidate` elects from `candidates(members)` inside
    `read_years`. Either plan has `elect`, the one election of the year its `latest` read
    serves every member in (`PairPlan.elected_years`, `BulkPlan.elected_years`).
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


# The binding for a national-currency read, which applies to subject-only reads
# (`pipeline._phase_unit_hold_shape`, `facets.national_currency_unservable`).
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
    """A standard preview's plan: each `(stat_var, place)` group of `members` read at
    `observationAbout`, or with `scope` one facet elected across every place, under the
    defaults the members declare (`declared`). `places` are the places the read was asked
    for, including places with no facet. A plan at one place reads each variable's whole
    breadth by `deadline` when a tie needs it (`plan_pairs`). Under a national-currency
    unit binding (`dfo_data_tools.materialise.facets.national_currency.NationalCurrencyHold`) each place's facets
    have only its currency, so the group selects no one unit, as a mint of the
    binding does (`PairPlan.national_currency`)."""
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
