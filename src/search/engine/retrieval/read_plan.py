"""Decide once, at resolve time, what an answer's observation preview reads.

Every resolver builds one `ReadPlan` per answer and records it on `Materialised.read_plan`,
and every consumer reads that plan rather than derive its own:

- A `PairPlan` reads each series on its own: every candidate series `(stat_var, role
  tuple)` with its candidate facets and the group the preview dispatches for it. The
  members share one group across every place and role tuple the answer names, elected
  over every member's probe as a mint of the answer's Spec elects it (`PairPlan.probes`,
  `materialise.group_facets.elect_probes`): the group serving the most members. A plan of
  one member elects it alone, its method included, as a mint of one StatVar does
  (`materialise.generation._select_member_facets`), index-resolved or not. Each series
  names its group's ranked lead (`series_facets`). A series the group does not cover serves
  nothing, so a member the group leaves out serves nothing and its series are
  `PairPlan.uncovered`. A scope-defaulted read serves the one facet
  elected across every place (`facet_election.rank_scope_candidates`).
- A `BulkPlan` reads a role-bearing population whose bound pairs or series pass
  `obs_preview_max_pairs` (`search.observations.preview_mode`) in one read of one facet,
  elected over the merged role index as a group of its members
  (`facet_election.select_role_candidate`). One member elects its method too, as its mint
  does (`role_election`). Its pairs can run to 1.6M and are not listed.

Both carry the antichain-minimal members the preview reads and the years it reads
(`plan_years`). The years apply before anything is counted, ranked or built: a per-pair
plan builds only the series holding a point in them, and under `latest` serves one period
for the whole read from the series holding it (`PairPlan.served`), as a mint of the
answer's Spec does. A role-bearing plan elects that year once, over the pooled rows every
member holds before any reduction (`elected_years`), and each of its `latest` reductions,
the headline and the download read the year there. Every facet election ranks
a facet by the series it holds a point at in the years, then by the years of them its span
covers, then by its count (`materialise.facets.rank_candidates`, the election a mint of
the answer's Spec runs under
the same window). A request's facet filter narrows a plan once (`narrowed`), and
every consumer reads the narrowed plan. A unit request is decided over the same probes
(`region.convertibility.decide_spec_unit`), its elected units narrow the plan, and its
conversion preview dispatches the narrowed plan's groups. A conversion into each entity's
own currency then leaves out the rows of entities no currency names (`omitting`), so every
count, date, member and source an answer states is one of the rows it serves.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import TYPE_CHECKING, NamedTuple

from code_index.shared import get_index
from materialise.facets import (
    FACET_AXES,
    FacetBinding,
    MemberProbe,
    NationalCurrency,
    overlaps_window,
    read_as_datasets,
    read_variable_breadths,
    subject_probe,
)
from materialise.group_facets import elect_probes, is_populated
from materialise.national_currency import NationalCurrencyHold
from materialise.window import RequestedWindow, latest_period
from origin_catalogue.context import current_unit_hold
from search.engine import extract as _extract
from search.engine.clients.graph import Facet
from search.engine.extract import read_window
from search.engine.reading_coverage import CoverageYears, ReadingCoverage, observed_years
from search.engine.retrieval.elected_dataset import (
    elected_datasets,
    provenance_axis,
    publishes,
)
from search.engine.retrieval.facet_election import (
    RoleBulkCandidate,
    merge_scope_candidates,
    rank_scope_candidates,
    role_continuation,
    role_group_selection,
    scope_served,
    select_role_candidate,
    window_of,
)
from search.models import HeldKind, MissingYear, ServedLatest, TimeWindow, in_window
from search.observations import PreviewMode, preview_mode
from search.scope_window import read_range as _read_range
from search.scope_window import role_read_years
from series_coverage.coverage_types import COVERAGE_ROLE_AXES
from series_coverage.index import served_until
from series_coverage.schema import ABSENT_ENTITY
from statvar_members import AbsentReading, antichain_minimal_ids

if TYPE_CHECKING:
    from materialise.graph import FacetDefaultPolicy
    from materialise.held_runs import HeldRun
    from search.engine.clients.sdmx import RoleFacetCandidate, RoleTuple
    from search.engine.extract import DateRequest
    from search.engine.retrieval.facet_policy import DeclaredPolicies
    from search.engine.retrieval.member_facts import MemberFacts
    from series_coverage.index import BoundRoles
    from series_coverage.index import Role as CoverageRole
    from series_coverage.schema import YearHorizon

type PlanYears = CoverageYears
"""The years a preview reads: a year range, `"latest"` for the read's one latest period
(`materialise.window.latest_period`), or None for every date."""

type YearBounds = tuple[int | None, int | None]
"""A read's first and last years, None for an open bound."""

type Admits = Callable[[str, Facet | RoleFacetCandidate], bool]
"""A request's facet filter as one rule: whether it admits a candidate of a StatVar."""

type Omission = tuple[str, str, str]
"""`(stat_var, graph role, entity)`: the rows of a StatVar binding an entity on a role, which
a conversion into each entity's own currency leaves out because no single currency names the
entity (`region.convertibility.UnitCoverage.omitted`)."""

type Omissions = frozenset[Omission]

type DeclaredDefaults = Mapping[str, FacetDefaultPolicy]
"""The default each facet axis of a plan's members declares in the graph, by axis. It is the
policy every populated member declares on the axis (`plan_declared_defaults`), and every
election of the plan serves it where the members hold it, as a mint of its Spec does
(`materialise.group_facets.elect_group`)."""

type Election = Callable[[ReadPlan], Mapping[str, int]]
"""The one year a `latest` read of a role-bearing plan serves every member, counted over the
pooled rows that plan holds before any reduction (`retrieval.coverage.plan_election`), keyed
by member. Every member maps to that year, and the mapping is empty when no year is elected,
where the read serves the newest period across its members."""


def _omitted_by_role(omitted: Omissions, stat_var: str) -> dict[str, frozenset[str]]:
    """The entities `omitted` leaves out of `stat_var`'s rows, by graph role."""
    by_role: dict[str, set[str]] = {}
    for sv, role, entity in omitted:
        if sv == stat_var:
            by_role.setdefault(role, set()).add(entity)
    return {role: frozenset(entities) for role, entities in by_role.items()}


def current_year() -> int:
    """Read through `search.engine.extract.date` so tests share its pinned clock."""
    return _extract.date.today().year


class NoYearsToRead(Exception):
    """A range request whose bounds, once floored and capped to the coverage horizon, leave
    no year to read (`read_range`). The resolver answers `no_observations`."""


def read_range(
    window: TimeWindow, *, first_year: int | None = None, last_year: int | None = None
) -> TimeWindow | None:
    """The years a range read covers for `window`, on every route, at this module's clock
    (`search.scope_window.read_range`). A plan's years are therefore the years a mint of the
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
    the range holds no year."""
    if date_request is None:
        return None
    if date_request.latest:
        return "latest"
    window = date_request.read
    assert window is not None  # DateRequest's own either/or invariant
    return _range_years(window, first_year=first_year, last_year=last_year)


def confirming_years(date_request: DateRequest | None) -> PlanYears:
    """The years a read confirming an answer's members reads for `date_request`: `plan_years`
    over `extract.read_window`, which for a trailing span holds every span its answer can
    settle on. Raise `NoYearsToRead` when the range holds no year."""
    window = read_window(date_request)
    if window is None:
        return plan_years(date_request)
    return _range_years(window)


def _range_years(
    window: TimeWindow, *, first_year: int | None = None, last_year: int | None = None
) -> TimeWindow:
    """`read_range` over `window`, raising `NoYearsToRead` when it holds no year."""
    years = read_range(window, first_year=first_year, last_year=last_year)
    if years is None:
        raise NoYearsToRead
    return years


def reads_dates(date_request: DateRequest | None) -> bool:
    """Whether a facet read that elects for `date_request` reads each facet's dates: under a
    range alone, the one window an election judges by dates
    (`materialise.facets.overlaps_window`), as a mint's probe does."""
    return date_request is not None and not date_request.latest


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
    role route: for a range, `search.scope_window.role_read_years`, the rule the Datasets
    mint admits a window by. Raise `NoYearsToRead` when the range holds no year, and
    `search.scope_window.WindowTooLong` when it holds more than `scope_max_window_years`,
    which for a trailing span counts the years it asks for. A trailing span reads every
    span its answer can settle on (`extract.read_window`)."""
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


def plan_window(years: PlanYears) -> RequestedWindow:
    """`years` as the window materialise ranks and reads a series with, its opt-in
    (`opt_in`) included."""
    if years is None:
        return RequestedWindow(kind="all")
    if years == "latest":
        return RequestedWindow(kind="latest")
    return RequestedWindow(
        kind="range", start_year=years.start_year, end_year=years.end_year, include=years.opt_in
    )


def opted_in[P: PairPlan | BulkPlan](plan: P, include: Collection[str]) -> P:
    """`plan` stating `include` as its range's opt-in (`TimeWindow.include`), for a plan read
    under every held-back year whose window holds none of the kinds `include` leaves out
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


def opt_in(years: PlanYears) -> frozenset[HeldKind]:
    """The held-back years a read of `years` serves (`TimeWindow.include`): none under
    `latest` or every date, which Search never opts in."""
    return years.opt_in if isinstance(years, TimeWindow) else frozenset()


def year_window(year: int, years: PlanYears) -> TimeWindow:
    """The one year `year` as a window keeping `years`' opt-in (`opt_in`), so a judgement
    of one year of a read holds back what the read holds back."""
    return TimeWindow(start_year=year, end_year=year, include=sorted(opt_in(years)) or None)


def _absent_readings() -> Mapping[str, AbsentReading]:
    """Map each code system to its `absent_reading` for `enumerate_members`.

    Read from the in-memory CodeIndex on each call. This keeps `statvar_members` independent
    of `code_index`.
    """
    return {
        code_system: declaration.absent_reading
        for code_system, declaration in get_index().declarations.items()
    }


def minimal_constraint_svs(
    sv_dcids: Sequence[str], member_constraints: Mapping[str, Mapping[str, str]]
) -> list[str]:
    """Return antichain-minimal members, preserving `sv_dcids` order.

    This keeps a family's total and part from appearing together. Members missing from
    `member_constraints` have unknown constraint sets, so the antichain keeps them. An empty
    default could remove a valid sibling.
    """
    readings = _absent_readings()
    keys_by_sv = {
        sv: frozenset(member_constraints[sv]) for sv in sv_dcids if sv in member_constraints
    }
    return list(antichain_minimal_ids(keys_by_sv, sv_dcids, readings=readings))


@dataclass(frozen=True)
class PlanRoles:
    """A role-bearing read's bound roles in coverage terms (`bound`), and the graph role
    each coverage role names on the wire (`role_names`), which the headline reads."""

    bound: BoundRoles
    role_names: Mapping[CoverageRole, str]


@dataclass(frozen=True)
class PlanSeries:
    """One series a per-series preview can read: `stat_var` at the entities `role_tuple`
    binds, its candidate facets, and the group the preview dispatches for it (`group`): the
    facets of its member's one group that the series holds, empty when it holds none.

    `rows` is the series' recipient and donor for the headline's served rows, `None` on a
    role its variable does not declare, and is itself None for a series that is not
    role-bearing. A role-bearing series binds every role the shape places, an open one
    included, so it is one series per full role tuple, as the bulk read serves it.
    """

    stat_var: str
    role_tuple: RoleTuple
    candidates: tuple[Facet, ...]
    rows: tuple[str | None, str | None] | None = None
    group: tuple[Facet, ...] = ()

    @property
    def key(self) -> tuple[str, str]:
        """`(stat_var, the role tuple's dcids joined by "|")`."""
        return self.stat_var, "|".join(dcid for _role, dcid in self.role_tuple)

    @property
    def group_ids(self) -> frozenset[str]:
        return frozenset(f.facet_id for f in self.group if f.facet_id is not None)

    @property
    def latest_period(self) -> str | None:
        """The newest period its group's facets state (`materialise.window.latest_period`
        over their latest dates) less the years a read holds back of each (`kept_dates`),
        the one a read of the series alone serves under `latest`, as a mint holds back a
        series' newest rows and serves the year before (`materialise.generation`)."""
        return latest_period(
            dates[1]
            for f in self.group
            if (dates := kept_dates(f, (f.earliest_date, f.latest_date))) is not None
        )

    @property
    def unservable(self) -> bool:
        """Whether the series holds data that no read can dispatch: no candidate carries a
        facet id, the key every read dispatches by. A series whose facets all lie outside
        its member's group is dispatchable and not served (`PairPlan.uncovered`)."""
        return any(f.obs_count > 0 for f in self.candidates) and not any(
            f.facet_id is not None for f in self.candidates
        )


def has_points(facets: Sequence[Facet], years: PlanYears) -> bool:
    """Whether any of `facets` holds a point under `years`, by the rule every election
    narrows a window with (`materialise.facets.overlaps_window`): its dates when it carries
    them all, else its span, less the years a read holds back of it (`kept_dates`)."""
    return any(facet_dates(f, years) is not None for f in facets)


def _holds_points(facet: Facet, years: PlanYears) -> bool:
    """Whether `facet` holds a point under `years` before any year is held back
    (`has_points`)."""
    return facet.obs_count > 0 and overlaps_window(facet, window=plan_window(years))


def kept_dates(
    facet: Facet | RoleFacetCandidate,
    dates: ServedDates,
    *,
    include: frozenset[str] = frozenset(),
) -> ServedDates | None:
    """`dates`, the first and last dates of `facet`'s points, less the periods a read opting
    in to `include` holds back of it (`series_coverage.index.served_until`), as a mint cuts
    its rows (`materialise.columnar.held_back_mask`): ending in the period before the one
    holding its source's partial mark, at the last date's grain, where that mark reaches the
    last date, and None for a projection pair or a span left with no period. So a `2025-06`
    mark ends a monthly span at `2025-05` and an annual one at `2024`. A facet carrying all
    its dates ends at the last of them kept (`kept_points`). A last date the rule cannot read
    is kept."""
    first, last = dates
    if last is None:
        return dates
    through = served_until(
        source=provenance_axis(facet),
        method=facet.measurement_method,
        newest=last,
        include=include,
    )
    if through is None:
        return None
    if through == last:
        return dates
    if first is not None and first > through:
        return None
    if isinstance(facet, Facet) and facet.dates and facet.dates_complete:
        inside = (d for d in facet.dates if (first is None or d >= first) and d <= last)
        kept = kept_points(facet, inside, include=include)
        return (first, max(kept)) if kept else None
    return first, through


def kept_points(
    facet: Facet | RoleFacetCandidate, dates: Iterable[str], *, include: frozenset[str]
) -> list[str]:
    """`dates`, dates of `facet`'s points, less those a read opting in to `include` holds
    back, each judged at its own period as a mint judges each row
    (`materialise.columnar.held_back_mask`, `series_coverage.index.served_until`): a date
    its source's partial mark reaches, and every one of a projection pair. A date the rule
    cannot read is kept."""
    return [
        d
        for d in dates
        if served_until(
            source=provenance_axis(facet),
            method=facet.measurement_method,
            newest=d,
            include=include,
        )
        == d
    ]


def points_in_years(facet: Facet, years: PlanYears) -> int:
    """The observations `facet` holds under `years`, the count option coverage states.
    Inside a range: its dates there a read of the range keeps (`kept_points`) when it
    carries them all, else its whole count when it holds a point there (`has_points`), the
    most its points can reach, and zero without one. Under `latest` or every date, which
    opt in to no held-back year: its dates a read keeps when it carries them all, else zero
    for a projection pair, whose every point is held back (`kept_dates`), and its whole
    count otherwise."""
    if not isinstance(years, TimeWindow):
        if facet.dates and facet.dates_complete:
            return len(kept_points(facet, facet.dates, include=frozenset()))
        span = (facet.earliest_date, facet.latest_date)
        return facet.obs_count if kept_dates(facet, span) is not None else 0
    if not has_points([facet], years):
        return 0
    if facet.dates and facet.dates_complete:
        inside = (d for d in facet.dates if in_window(d, years))
        return len(kept_points(facet, inside, include=years.opt_in))
    return facet.obs_count


type ServedDates = tuple[str | None, str | None]
"""The first and last dates of a set of points, None for a bound no facet states."""


def _hull(spans: Iterable[ServedDates]) -> ServedDates | None:
    """The earliest first and latest last date across `spans`, or None when none states one."""
    spans = list(spans)
    firsts = [first for first, _last in spans if first]
    lasts = [last for _first, last in spans if last]
    if not firsts and not lasts:
        return None
    return min(firsts, default=None), max(lasts, default=None)


def facet_dates(facet: Facet, years: PlanYears) -> ServedDates | None:
    """The first and last dates `facet` holds under `years` by the point rule (`has_points`),
    or None when it holds no point there. Inside a range, a facet carrying all its dates
    gives the dates in the range, and one without gives its span clipped to the range, the
    most its points can reach. An every-date or `latest` read gives its whole span. Each
    leaves out the years a read of `years` holds back of `facet` (`kept_dates`, `opt_in`)."""
    if not _holds_points(facet, years):
        return None
    if not isinstance(years, TimeWindow):
        dates: ServedDates = (
            facet.earliest_date or min(facet.dates, default=None),
            facet.latest_date or max(facet.dates, default=None),
        )
        return kept_dates(facet, dates)
    include = opt_in(years)
    if facet.dates and facet.dates_complete:
        inside = [d for d in facet.dates if in_window(d, years)]
        return kept_dates(facet, (min(inside), max(inside)), include=include)
    first, last = facet.earliest_date, facet.latest_date
    if years.start_year is not None and (
        (year := year_of(first)) is None or year < years.start_year
    ):
        first = str(years.start_year)
    if years.end_year is not None and ((year := year_of(last)) is None or year > years.end_year):
        last = str(years.end_year)
    return kept_dates(facet, (first, last), include=include)


@dataclass(frozen=True)
class WindowGap:
    """Data held at the place with no point in the years asked: those years (`asked_years`),
    and the first and last dates of the series an every-date read of the held facets serves
    (None when it serves none). A carrier holding one answers `no_observations` for the
    window, its `year_unavailable` fact built from it alone
    (`engine.departures.window_gap_fact`)."""

    years: TimeWindow
    first: str | None
    last: str | None


def asked_years(date_request: DateRequest | None) -> TimeWindow | None:
    """The years a range request asks for, read as the standard route reads them
    (`read_range` with no coverage floor or cap): an open start stays open, and an open end
    stops at the current year unless the request starts after it. Every window answer names
    these; a role read's horizon-clamped years (`role_years`) serve its read alone. A
    trailing span asks for the calendar years its words cover.
    None for a latest or dateless request, or a range holding no year."""
    if date_request is None or (window := date_request.read) is None:
        return None
    return read_range(window)


def window_gap(plan: ReadPlan | None, years: TimeWindow) -> WindowGap:
    """The gap the years asked (`asked_years`) leave in an answer whose read found no point
    in the years it read. Only a range leaves one, so `years` is a range: a `latest` or
    every-date read holds a point wherever data is held (`has_points`).

    `plan` is the plan the same answer builds with the window removed. The span is the
    first and last dates that plan serves (`served_dates`), so the departure names the years a
    dateless answer states and runs no election of its own. None states no span."""
    first, last = (_hull(served_dates(plan).values()) if plan is not None else None) or (
        None,
        None,
    )
    return WindowGap(years=years, first=first, last=last)


def plan_window_gap(plan: ReadPlan, date_request: DateRequest | None) -> WindowGap | None:
    """The gap the years a range request asks (`asked_years`) leave in what `plan` holds, for
    a plan that serves nothing (`serves_nothing`): the span the same series serve with the
    window removed (`window_gap` over `PairPlan.every_date`). A plan narrowed to a pinned
    source holds that source's candidates alone, so the gap names the span the pinned series
    runs. None for a `latest` or dateless request, for a bulk plan, whose candidates hold the
    plan's years alone, and for a plan holding no data."""
    years = asked_years(date_request)
    if years is None or not isinstance(plan, PairPlan):
        return None
    if not any(f.obs_count > 0 for s in plan.series for f in s.candidates):
        return None
    return window_gap(plan.every_date(), years)


def year_of(date: str | None) -> int | None:
    """The leading year of `date`, or None when it has none."""
    try:
        return int(str(date)[:4])
    except (ValueError, TypeError):
        return None


def served_latest(
    plan: ReadPlan,
    served: Mapping[tuple[str, tuple[tuple[str, str], ...]], Sequence[tuple[object, ...]]],
    *,
    read: Mapping[tuple[str, tuple[tuple[str, str], ...]], Sequence[tuple[object, ...]]],
    unseen: Collection[tuple[str, tuple[tuple[str, str], ...]]] = (),
) -> ServedLatest | None:
    """What a `latest` preview of role-bearing `plan` served when the headline its plan
    counted (`retrieval.coverage.answer_headline`) no longer describes it: the year of the
    one period its `served` series hold, each keyed by StatVar and role tuple with its
    points dated first, the series count, and each of the plan's graph roles' distinct
    dcids among them, as a mint of the Spec serving that period counts its rows. That is
    when it fell back to a year other than the one it elected, or served the elected year
    but found no row there of the `unseen` series, read for it. None when the plan elected
    no year, serves nothing, or served the elected year from every series it read for it.

    `read` holds every series a fallback read returned, before it kept the one period,
    each at its newest period. The series among them with no point in the served year,
    and the span of their own newest years, are the ones a headline of that year leaves
    out (`ServedLatest.missing`)."""
    elected = next(iter((plan.elected_years or {}).values()), None)
    if plan.years != "latest" or plan.roles is None or elected is None or not served:
        return None
    years = {year_of(str(point[0])) for points in served.values() for point in points}
    if len(years) != 1 or (year := years.pop()) is None or (year == elected and not unseen):
        return None
    roles = set(plan.roles.role_names.values())
    by_role: dict[str, set[str]] = {}
    for _sv, role_tuple in served:
        for role, dcid in role_tuple:
            if role in roles and dcid != ABSENT_ENTITY:
                by_role.setdefault(role, set()).add(dcid)
    newest: list[int] = []
    for points in read.values() if year != elected else ():
        held = {held for point in points if (held := year_of(str(point[0]))) is not None}
        if held and year not in held:
            newest.append(max(held))
    return ServedLatest(
        year=year,
        series=len(served),
        role_counts={role: len(dcids) for role, dcids in by_role.items()},
        missing=MissingYear(series=len(newest), start_year=min(newest), end_year=max(newest))
        if newest
        else None,
        fell_back=year != elected,
        unseen=frozenset(unseen) if year == elected else frozenset(),
    )


def _scope_group(
    series: Sequence[PlanSeries],
    *,
    members: Sequence[str],
    years: PlanYears,
    declared_defaults: DeclaredDefaults,
) -> tuple[tuple[str, ...], frozenset[str]]:
    """The facet ids a scope-defaulted read serves at every place, and the selection a mint
    of the answer's Spec serves (`facet_election.scope_served`). The read serves the one
    facet elected across every place under `declared_defaults`, led by the places it holds
    a point at under `years` (`facet_election.rank_scope_candidates`), then the facets
    continuing the selection past each series' last year, which the mint dispatches too.
    Empty when no place holds a facet."""
    facets_by_entity: dict[str, list[Facet]] = {}
    for s in series:
        facets_by_entity.setdefault(s.role_tuple[0][1], []).extend(s.candidates)
    merged = merge_scope_candidates(facets_by_entity, list(facets_by_entity))
    if not merged:
        return (), frozenset()
    window = plan_window(years)
    lead = rank_scope_candidates(
        merged, stat_vars=members, window=window, policies=declared_defaults
    )[0]
    selection, continuing = scope_served(lead, merged, window=window)
    return (lead.facet_id, *continuing), frozenset(selection)


def series_probes(
    series: Sequence[PlanSeries],
    *,
    places: Sequence[str] = (),
    deadline: float | None = None,
) -> dict[str, MemberProbe]:
    """Each member's probe from its own series: their candidates merged by facet id and each
    facet's count of the series it holds a point at (`materialise.facets.subject_probe`, the
    probe a mint builds from its bound places). A standard plan's series are every place the
    answer names, so the plan and a mint rank the same candidates. When the answer names one
    place, `places`, each probe carries its variable's whole breadth, read by `deadline` only
    if a tie needs it, as a mint of the answer's Spec reads it
    (`materialise.facets.read_variable_breadths`)."""
    by_sv: dict[str, dict[str, tuple[Facet, ...]]] = {}
    for s in series:
        by_sv.setdefault(s.stat_var, {})[s.key[1]] = s.candidates
    breadths = read_variable_breadths(list(by_sv), places=places, deadline=deadline)
    return {
        sv: replace(subject_probe(by_series, list(by_series)), variable_breadth=breadths.get(sv))
        for sv, by_series in by_sv.items()
    }


def _member_groups(
    probes: Mapping[str, MemberProbe],
    *,
    years: PlanYears,
    index_sourced: bool,
    declared_defaults: DeclaredDefaults,
    national_currency: NationalCurrency | None,
) -> tuple[dict[str, tuple[Facet, ...]], dict[str, frozenset[str]], tuple[str, ...]]:
    """The facets of the one group every member's preview dispatches at every series, in
    serving order, and each member's selection (`PairPlan.selections`): one election over
    every member's probe under `years` (`materialise.group_facets.elect_probes`), led by the
    series each facet holds a point at summed across the members, with a tie broken on the
    facets' places across the whole variables. The elected facets come first and the facets
    continuing them past their last year after (`materialise.facets.continuation`), which a
    mint of the answer's Spec dispatches too. A member the group does not serve holds no
    facet and no selection, and the populated ones among them are returned last, in member
    order (`GroupElection.unserved`). `index_sourced` lets an index-resolved family's members agree on
    provenance and unit alone, as its mint does (`MaterialisationRequest.index_sourced`), and
    the group serves each of `declared_defaults` it holds. Each member's facets lead with the
    election's ranked top among those it serves (`GroupElection.served`). Under
    `national_currency` the group selects no one unit, as a mint of the binding does, since
    each place's candidates hold only its own currency (`plan_standard`)."""
    group = elect_probes(
        probes,
        window=plan_window(years),
        index_sourced=index_sourced,
        policies=declared_defaults,
        bindings=(
            {"unit": FacetBinding(state="national_currency", national_currency=national_currency)}
            if national_currency is not None
            else None
        ),
    )
    if group is None:
        return dict.fromkeys(probes, ()), {}, ()
    groups: dict[str, tuple[Facet, ...]] = {}
    selections: dict[str, frozenset[str]] = {}
    for member, (sv, probe) in enumerate(probes.items()):
        groups[sv] = group.served(member, probe.candidates)
        if selected := group.selected(member):
            selections[sv] = selected
    stat_vars = list(probes)
    return groups, selections, tuple(stat_vars[member] for member in group.unserved)


def _elect_groups(
    series: Sequence[PlanSeries],
    *,
    members: Sequence[str],
    years: PlanYears,
    scope: bool,
    probes: Mapping[str, MemberProbe],
    index_sourced: bool,
    declared_defaults: DeclaredDefaults,
    national_currency: NationalCurrency | None = None,
) -> tuple[tuple[PlanSeries, ...], str | None, dict[str, frozenset[str]], tuple[str, ...]]:
    """Each series with the group its preview dispatches, a scope read's one facet, each
    member's selection (`PairPlan.selections`), and the members the group leaves out
    (`PairPlan.unserved`), none on a scope read. A series holds its member's group where it
    has those facets, and no group elsewhere. One member elects as a mint of one StatVar
    does, with no `index_sourced` exemption for its method."""
    if scope:
        group, selection = _scope_group(
            series, members=members, years=years, declared_defaults=declared_defaults
        )
        return (
            tuple(replace(s, group=_group_of(s.candidates, group)) for s in series),
            group[0] if group else None,
            dict.fromkeys(members, selection),
            (),
        )
    groups, selections, unserved = _member_groups(
        probes,
        years=years,
        index_sourced=index_sourced and len(members) > 1,
        declared_defaults=declared_defaults,
        national_currency=national_currency,
    )
    ids = {
        sv: tuple(f.facet_id for f in group if f.facet_id is not None)
        for sv, group in groups.items()
    }
    return (
        tuple(replace(s, group=_group_of(s.candidates, ids.get(s.stat_var, ()))) for s in series),
        None,
        selections,
        unserved,
    )


def _group_of(candidates: Sequence[Facet], group: Sequence[str]) -> tuple[Facet, ...]:
    """The `candidates` in `group`, in its serving order, so a series' group leads with the
    facet it was elected by (`series_facets`)."""
    position = {facet_id: index for index, facet_id in enumerate(group)}
    return tuple(
        sorted(
            (f for f in candidates if f.facet_id in position),
            key=lambda f: position[f.facet_id or ""],
        )
    )


def _elected_years(plan: ReadPlan) -> Mapping[str, int] | None:
    """The year each member of `plan` elects for a `latest` read (`plan.elect`), or None
    for a plan holding no election or reading a range or every date, which no election
    dates."""
    if plan.elect is None or plan.roles is None or plan.years != "latest":
        return None
    return plan.elect(plan)


def holds_year(series: PlanSeries, year: int) -> bool:
    """Whether `series`' group holds a point in `year` (`has_points`)."""
    return has_points(series.group, TimeWindow(start_year=year, end_year=year))


@dataclass(frozen=True)
class ServedYears:
    """How `read_in_years` narrowed a plan: the years its reads serve (`years`), and
    `elected_under`, the years it elected its facets under before narrowing, its own window,
    which every election of the narrowed plan keeps reading. A Datasets mint of a composite elects each
    component's facets under the component's own window and keeps the years the composite
    serves afterwards (`materialise.composite.compose_components`)."""

    years: frozenset[int]
    elected_under: PlanYears

    @property
    def span(self) -> TimeWindow:
        """The closed span of `years`, the narrowed plan's own years, keeping the opt-in of
        the window it elected under (`opt_in`)."""
        return TimeWindow(
            start_year=min(self.years),
            end_year=max(self.years),
            include=sorted(opt_in(self.elected_under)) or None,
        )


def _election_years(plan: ReadPlan) -> PlanYears:
    """The years every election of `plan` reads: those it elected under before
    `read_in_years` narrowed it (`ServedYears.elected_under`), else its own."""
    return plan.years if plan.served_years is None else plan.served_years.elected_under


@dataclass(frozen=True)
class PairPlan:
    """A per-series read: every candidate series of `members` with its member's elected
    group.

    `held` keeps the series whose group has a point under `years`, and `served` those of them
    the preview dispatches. That is every one, except that under `latest` the read serves
    one period, from the series holding it: the year it elected (`elected_years`), or
    without one the newest period its held series reach. `elect` is the election a
    role-bearing plan was built with, which every plan derived from it runs over its own
    rows. A scope-defaulted read (`scope`) serves `scope_facet_id` at every place.
    `selections` holds each member's facet ids a mint of the answer's Spec serves before any
    continuation: those matching the one group's selections at its cadence, absent for a
    member the group does not serve. A series' group holds all of them, a scope read's only
    `scope_facet_id`. `unserved` holds the populated members the one group leaves out, in
    member order (`GroupElection.unserved`), and `left_out` the members a unit decision
    leaves out (`leaving_out`), whose candidates the filter then removed: both serve nothing,
    and the answer names them (`unserved_members`). `index_sourced` marks an index-resolved
    family, whose group of several members agrees on provenance and unit alone
    (`in_elected_datasets`), and `declared` the defaults each member declares in the graph,
    under which every election of the plan runs (`declared_defaults`). `roles` is set for a role-bearing read. `probes` holds each
    member's election input (`plan_pairs`): its candidates merged across every place and
    role tuple the answer names, and each facet's series count. A unit decision reads the same probes. `places`
    are the places a standard read was asked for, with or without a series
    (`unserved_entities`); a role-bearing read was asked for the entities `roles` binds.
    `omitted` are the rows a conversion leaves out (`omitting`), whose series the plan no
    longer holds. `served_years` is set on a plan `read_in_years` narrowed: `years` is then
    the span of the years it serves, and each read elects within its group under the
    window the plan elected under (`election_years`). `request_filtered` marks a plan a
    request's own facet filter or conversion period narrowed (`facets.filter_answer`,
    `convertibility.over_conversion_period`), whose election read inputs its identity does
    not state. Every plan derived from it keeps the mark. A trailing answer's window is its
    identity's own, so `windowed` alone leaves it unmarked. `held_runs` holds the runs of
    held-back years the plan's sources hold, read once by the answer that states the plan
    (`facets.plan_answer`); a plan whose dispatch changes (`narrowed`, `windowed`,
    `omitting`, `read_in_years`) holds none until it is stated again.
    """

    members: tuple[str, ...]
    years: PlanYears
    series: tuple[PlanSeries, ...] = ()
    scope: bool = False
    scope_facet_id: str | None = None
    selections: Mapping[str, frozenset[str]] = field(default_factory=dict)
    unserved: tuple[str, ...] = ()
    left_out: frozenset[str] = frozenset()
    roles: PlanRoles | None = None
    places: tuple[str, ...] = ()
    omitted: Omissions = frozenset()
    index_sourced: bool = False
    declared: DeclaredPolicies = field(kw_only=True)
    probes: Mapping[str, MemberProbe] = field(default_factory=dict, compare=False)
    elect: Election | None = field(default=None, compare=False, repr=False)
    served_years: ServedYears | None = None
    request_filtered: bool = field(default=False, compare=False)
    held_runs: tuple[HeldRun, ...] | None = field(default=None, compare=False, repr=False)
    national_currency: NationalCurrency | None = None

    @property
    def declared_defaults(self) -> DeclaredDefaults:
        """The defaults every populated member declares (`plan_declared_defaults`), which
        the plan's groups serve where they hold them."""
        return plan_declared_defaults(self.declared, populated_members(self))

    @property
    def election_years(self) -> PlanYears:
        """The years an election of this plan reads (`_election_years`)."""
        return _election_years(self)

    @property
    def held(self) -> tuple[PlanSeries, ...]:
        """The series whose group holds a point under `years`: the rows a read of every
        series fetches before a `latest` window reduces them."""
        return tuple(s for s in self.series if has_points(s.group, self.years))

    @cached_property
    def elected_years(self) -> Mapping[str, int] | None:
        """The one year a `latest` read of this plan serves, keyed by member, counted once
        over the held series of every member less the rows it omits (`elect`). Empty when
        no year is elected, and the read serves the newest period across its members. None
        for a plan that is not role-bearing, holds no election or reads a range or every
        date."""
        return _elected_years(self)

    def elected_year(self, sv: str) -> int | None:
        """The year this plan's `latest` read serves `sv` in by election (`elected_years`),
        or None when the plan reads other years or `sv` elected none."""
        if self.years != "latest":
            return None
        return (self.elected_years or {}).get(sv)

    @property
    def served(self) -> tuple[PlanSeries, ...]:
        """The series the preview reads and the answer states. Under `latest`, the held
        series at the read's one period, as a mint of the answer's Spec keeps every
        member's rows at that period alone (`materialise.generation._GroupRowStreamer`). With
        a year elected (`elected_years`), the series whose group holds a point in it
        (`holds_year`). With none, the series at the newest period any held series reaches
        (`materialise.window.latest_period` over each one's `PlanSeries.latest_period`): a
        series whose own latest period is earlier serves nothing, and a read none of whose
        held series states a latest date keeps them all. Otherwise every held series."""
        held = self.held
        if self.years != "latest":
            return held
        elected = self.elected_years or {}
        latest = latest_period(s.latest_period for s in held if s.stat_var not in elected)
        return tuple(
            s
            for s in held
            if (
                holds_year(s, elected[s.stat_var])
                if s.stat_var in elected
                else latest in (None, s.latest_period)
            )
        )

    def series_dates(self, series: PlanSeries) -> ServedDates | None:
        """The first and last dates of the points this plan serves of `series`, one of its
        served series: the year its member elected (`elected_year`), else the dates
        `series_dates` reads under the plan's years."""
        year = self.elected_year(series.stat_var)
        if year is not None:
            return str(year), str(year)
        return series_dates(series, self.years)

    @property
    def unservable(self) -> tuple[PlanSeries, ...]:
        """The series holding a point under `years` that no facet can dispatch
        (`PlanSeries.unservable`). A scope read has none: a place lacking its one facet is
        outside the read by design."""
        if self.scope:
            return ()
        return tuple(
            s for s in self.series if s.unservable and has_points(s.candidates, self.years)
        )

    @property
    def uncovered(self) -> tuple[PlanSeries, ...]:
        """The series holding a point under `years` in a facet outside their member's group,
        which the answer names and serves no data for. A scope read has none, as it has no
        `unservable` series."""
        if self.scope:
            return ()
        return tuple(
            s
            for s in self.series
            if not s.unservable
            and not has_points(s.group, self.years)
            and has_points(s.candidates, self.years)
        )

    def omitting(self, omitted: Omissions) -> PairPlan:
        """This plan without the series binding an entity whose rows `omitted` leaves out of
        their StatVar. Every group stays as elected, as the read elects over the member's
        whole probe before it leaves those rows out. Under `latest` the rest then decide
        the read's period (`elected_years`, `served`), as a read omits before it
        reduces."""
        if not omitted:
            return self
        return replace(
            self,
            series=tuple(
                s
                for s in self.series
                if not any((s.stat_var, role, dcid) in omitted for role, dcid in s.role_tuple)
            ),
            omitted=self.omitted | omitted,
            held_runs=None,
        )

    def narrowed(self, admits: Admits) -> PairPlan:
        """This plan under a request's facet filter: each series and each member's probe
        keep the candidates `admits` accepts, and every group is elected again from them."""

        def kept(sv: str, candidates: Iterable[Facet]) -> tuple[Facet, ...]:
            return tuple(c for c in candidates if admits(sv, c))

        narrowed = plan_pairs(
            [replace(s, candidates=kept(s.stat_var, s.candidates)) for s in self.series],
            members=self.members,
            years=self.years,
            scope=self.scope,
            roles=self.roles,
            places=self.places,
            probes={
                sv: replace(probe, candidates=kept(sv, probe.candidates))
                for sv, probe in self.probes.items()
            }
            or None,
            index_sourced=self.index_sourced,
            declared=self.declared,
            elect=self.elect,
            national_currency=self.national_currency,
        )
        return replace(
            narrowed,
            omitted=self.omitted,
            left_out=self.left_out,
            request_filtered=self.request_filtered,
        )

    def every_date(self) -> PairPlan:
        """This plan's series and probes read over every date: the plan the same answer
        builds with its window removed."""
        return self.windowed(None)

    def windowed(self, years: PlanYears) -> PairPlan:
        """This plan's series and probes read over `years`, every group elected again under
        them: the plan the same answer builds under that window, for a window inside the
        plan's own years, whose series it then holds."""
        dated = plan_pairs(
            self.series,
            members=self.members,
            years=years,
            scope=self.scope,
            roles=self.roles,
            places=self.places,
            probes=self.probes or None,
            index_sourced=self.index_sourced,
            declared=self.declared,
            elect=self.elect,
            national_currency=self.national_currency,
        )
        return replace(
            dated,
            omitted=self.omitted,
            left_out=self.left_out,
            request_filtered=self.request_filtered,
        )

    def leaving_out(self, members: Collection[str]) -> PairPlan:
        """This plan naming `members` as left out by the answer's unit decision
        (`left_out`)."""
        return replace(self, left_out=self.left_out | frozenset(members))


@dataclass(frozen=True)
class BulkPlan:
    """A bulk role read: one group's facets across every pair of `members`.

    `candidates` are the facets merged over the role index the read builds for `members`
    inside `read_years`, the SDMX year list (None for `latest` and dateless reads, and for a
    range too long to list, which no bulk read can serve). `facet_id` leads the election
    over them (`facet_election.select_role_candidate`), and `selected` holds each served
    member's facet ids the group's selection serves, `facet_id` first where the member holds
    it (`facet_election.role_group_selection`): under `index_sourced` a member of several
    holding the group's provenance and unit under another method's facet serves that facet,
    and one member serves its elected method alone (`role_election`). `continuing`
    holds the facets continuing the lead past its last year
    (`facet_election.role_continuation`), which the read dispatches beside the selection, as
    a mint of the answer's Spec does (`role_election`). `unserved` holds the populated
    members the group leaves out (`GroupElection.unserved`), as `PairPlan.unserved` does. `omitted` are the
    rows a conversion leaves out (`omitting`), whose pairs the candidates no longer hold,
    and `omitted_served` the members one of whose omitted rows falls in their years
    (`member_years`). Under `latest` every member serves the read's one year
    (`member_year`), as a mint of the answer's Spec reduces every member to one period. `elect` is the
    election the plan was built with, which every plan derived from it runs over its own
    rows (`elected_years`). `index_sourced` marks an index-resolved family, whose members
    agree on provenance and unit alone (`in_elected_datasets`), and `declared` the defaults
    each member declares in the graph, under which the election runs, as
    `PairPlan.declared` does. `left_out` holds the members
    a unit decision leaves out (`leaving_out`), as `PairPlan.left_out` does.
    `served_years` is set on a plan `read_in_years` narrowed: `years` is then the span of
    the years it serves and `read_years` those years alone, while the collapse ranks and
    the continuation's cut read the window the plan elected under (`election_bounds`).
    `request_filtered` marks a plan a request's own facet filter or window narrowed, as
    `PairPlan.request_filtered` does, and `held_runs` holds the runs its sources hold, as
    `PairPlan.held_runs` does.
    """

    members: tuple[str, ...]
    years: PlanYears
    read_years: tuple[str, ...] | None = None
    facet_id: str | None = None
    selected: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    unserved: tuple[str, ...] = ()
    continuing: tuple[str, ...] = ()
    candidates: Mapping[str, RoleBulkCandidate] = field(default_factory=dict, compare=False)
    roles: PlanRoles | None = None
    omitted: Omissions = frozenset()
    omitted_served: frozenset[str] = frozenset()
    index_sourced: bool = False
    declared: DeclaredPolicies = field(kw_only=True)
    left_out: frozenset[str] = frozenset()
    elect: Election | None = field(default=None, compare=False, repr=False)
    served_years: ServedYears | None = None
    request_filtered: bool = field(default=False, compare=False)
    held_runs: tuple[HeldRun, ...] | None = field(default=None, compare=False, repr=False)

    @property
    def declared_defaults(self) -> DeclaredDefaults:
        """The defaults every populated member declares (`plan_declared_defaults`), which
        the election serves where the members hold them."""
        return plan_declared_defaults(self.declared, populated_members(self))

    @property
    def election_years(self) -> PlanYears:
        """The years an election of this plan reads (`_election_years`)."""
        return _election_years(self)

    def leaving_out(self, members: Collection[str]) -> BulkPlan:
        """This plan naming `members` as left out by the answer's unit decision
        (`left_out`)."""
        return replace(self, left_out=self.left_out | frozenset(members))

    @cached_property
    def elected_years(self) -> Mapping[str, int] | None:
        """The one year a `latest` read of this plan serves, keyed by member, counted once
        over every pair of the facets each member dispatches less the rows it omits
        (`elect`). Empty when no year is elected, and the read serves the year of the newest
        period across its members (`member_year`). None for a plan that holds no election or
        reads a range or every date."""
        return _elected_years(self)

    @property
    def elected(self) -> RoleBulkCandidate | None:
        """The candidate leading the group the bulk read serves, or None with no
        candidate."""
        return self.candidates.get(self.facet_id) if self.facet_id is not None else None

    @property
    def served_facet_ids(self) -> tuple[str, ...]:
        """Every facet id the group's selection serves at some member (`selected`), the
        lead first, then in member order."""
        return tuple(
            dict.fromkeys(facet_id for sv in self.members for facet_id in self.selected.get(sv, ()))
        )

    @property
    def served_facets(self) -> tuple[RoleBulkCandidate, ...]:
        """The candidates of `served_facet_ids` holding a pair with data in the years the
        read serves a member it is selected for (`member_years`): the facets the preview
        reads. Under `latest` a selected facet holding no pair in its member's one year
        serves nothing."""
        return tuple(
            candidate
            for facet_id in self.served_facet_ids
            if (candidate := self.candidates.get(facet_id)) is not None
            and any(
                c.pairs.n_with_data(first_year=first, last_year=last)
                for sv in self.served_members
                if facet_id in self.selected.get(sv, ())
                for first, last in (self.member_years(sv),)
                for c in candidate.by_sv.get(sv, ())
            )
        )

    def selected_candidates(self, sv: str) -> list[RoleFacetCandidate]:
        """`sv`'s pairs under the facets the group's selection serves it (`selected`)."""
        return [
            c
            for facet_id in self.selected.get(sv, ())
            if (candidate := self.candidates.get(facet_id)) is not None
            for c in candidate.by_sv.get(sv, ())
        ]

    @property
    def served_members(self) -> tuple[str, ...]:
        """The members the read serves: those holding pairs under a facet the group's
        selection serves them (`selected_candidates`), in member order. A filter narrowing
        the plan per StatVar can drop a member while the group stays elected, so coverage,
        the headline and the bulk read all take their members here."""
        return tuple(sv for sv in self.members if self.selected_candidates(sv))

    def member_year(self, sv: str) -> int | None:
        """The year a `latest` read serves `sv` in, the read's one year: the year it elected
        (`elected_years`), or with none the year of the newest period across the read, the
        leading year of `materialise.window.latest_period` over the latest dates of every
        served member's pairs less the years a read holds back of each (`kept_dates`) and
        under the facets its group's selection serves it. Both are read after any omission
        (`omitting`). Coverage knows only years, so the plan fixes the year and the bulk read
        reduces the points within it by the same definition. None for a member the facets its
        group's selection serves it hold no dated pair of."""
        if self.elected is None:
            return None
        if (year := (self.elected_years or {}).get(sv)) is not None:
            return year
        if not any(
            kept_dates(c, (None, c.latest_date)) is not None for c in self.selected_candidates(sv)
        ):
            return None
        return self._newest_year

    @cached_property
    def _newest_year(self) -> int | None:
        """The year of the newest period any served member's pairs reach under the facets
        its group's selection serves it, less the years a read holds back (`member_year`)."""
        return year_of(
            latest_period(
                dates[1]
                for member in self.served_members
                for c in self.selected_candidates(member)
                if (dates := kept_dates(c, (None, c.latest_date))) is not None
            )
        )

    def member_years(self, sv: str) -> YearBounds:
        """The years the read serves `sv` in: under `latest` the read's one year alone
        (`member_year`), as a mint reduces every member to one period, else the plan's
        range, unbounded for a dateless read."""
        if self.years == "latest":
            year = self.member_year(sv)
            return year, year
        if isinstance(self.years, TimeWindow):
            return self.years.start_year, self.years.end_year
        return None, None

    def election_bounds(self, sv: str) -> YearBounds:
        """The years an election among `sv`'s facets reads, for the collapse's ranks and the
        continuation's cut. They are the years the read serves it in (`member_years`) or, for
        a plan `read_in_years` narrowed, the bounds of the window it elected under
        (`election_years`), as a mint of a composite's component ranks over its own
        window."""
        years = self.election_years
        if self.served_years is None or years == "latest":
            return self.member_years(sv)
        if isinstance(years, TimeWindow):
            return years.start_year, years.end_year
        return None, None

    def served_candidates(self, sv: str) -> list[RoleFacetCandidate]:
        """`sv`'s candidates the read dispatches: those of the facets the group's selection
        serves it (`selected_candidates`), then those of the facets continuing the lead
        (`continuing`) that the selection does not already serve."""
        selected = self.selected.get(sv, ())
        return [
            *self.selected_candidates(sv),
            *(
                c
                for facet_id in self.continuing
                if facet_id not in selected
                for c in self.candidates[facet_id].by_sv.get(sv, ())
            ),
        ]

    def member_pairs(self) -> Iterator[tuple[str, RoleFacetCandidate, YearBounds]]:
        """Each served member's pairs under the facets the read dispatches
        (`served_candidates`), one candidate at a time, with the years the read serves that
        member in (`member_years`). Every member, entity and span a bulk plan states reads
        its pairs here. A pair two of the facets hold is yielded under each, so a count
        across them reads `counted_pairs`."""
        for sv in self.served_members:
            years = self.member_years(sv)
            for candidate in self.served_candidates(sv):
                yield sv, candidate, years

    @cached_property
    def pair_members(self) -> frozenset[str]:
        """The members the pairs hold data for in their member's years under the facets
        the read dispatches (`member_pairs`, `members_with_data`), read once per plan for
        the scope an answer lists and its coverage counts (`coverage.scope_members`)."""
        members: set[str] = set()
        for _sv, c, (first, last) in self.member_pairs():
            members |= c.pairs.members_with_data(first_year=first, last_year=last)
        return frozenset(members)

    @property
    def merges(self) -> bool:
        """Whether a member's pairs read more than one facet: a facet continuing the lead
        (`continuing`), or a selection of several (`selected`). Such a plan counts its pairs
        once across their facets (`counted_pairs`)."""
        return bool(self.continuing) or any(len(ids) > 1 for ids in self.selected.values())

    @cached_property
    def elected_pairs(self) -> Mapping[str, Mapping[RoleTuple, int]]:
        """Each served member's role tuples with an observation under the facets the group's
        selection serves it (`selected_candidates`) in its years, each with the observations
        it serves there: one facet's own, or across several the points a mint keeps of them
        (`_collapsed_counts`). Empty with no election."""
        counted: dict[str, Mapping[RoleTuple, int]] = {}
        for sv in self.served_members:
            candidates = self.selected_candidates(sv)
            years = self.member_years(sv)
            if len(self.selected.get(sv, ())) > 1:
                counted[sv] = _collapsed_counts(candidates, *years)
            else:
                counted[sv] = _tuple_counts(candidates, *years)
        return counted

    @property
    def counted_pairs(self) -> Mapping[str, Mapping[RoleTuple, int]]:
        """Each served member's role tuples with an observation the read serves in its
        years, each with the observations it serves there, counted once across the facets
        they read: `continued_pairs` with a continuation, else `elected_pairs`."""
        return self.continued_pairs if self.continuing else self.elected_pairs

    def selected_ends(self, sv: str, bounds: YearBounds | None = None) -> Mapping[RoleTuple, int]:
        """Each role tuple of `sv` with the last year the facets the group's selection serves
        it (`selected_candidates`) hold a point in at it, within `bounds`, by default the
        years its election reads (`election_bounds`), less the years a read of the window it
        elected under holds back of each (`_kept_years`). A continuation serves the tuple only
        after that year (`materialise.columnar.continuation_mask`), which reads the rows the
        mint kept after its held-back cut (`materialise.columnar.selected_mask`)."""
        first, last = self.election_bounds(sv) if bounds is None else bounds
        ends: dict[RoleTuple, int] = {}
        for c in self.selected_candidates(sv):
            counted = c.pairs.year_counts(first_year=first, last_year=last)
            kept = self._kept_years(c, counted)
            for role_tuple, by_year in counted:
                if held := [year for year, _n in by_year if year in kept]:
                    ends[role_tuple] = max(held[-1], ends.get(role_tuple, held[-1]))
        return ends

    def _kept_years(
        self,
        candidate: RoleFacetCandidate,
        counted: Sequence[tuple[RoleTuple, tuple[tuple[int, int], ...]]],
    ) -> frozenset[int]:
        """The years of `counted`, `candidate`'s observations by year at each role tuple,
        that a read of the window this plan elected under (`election_years`) keeps of it
        (`kept_points`), judged once per year."""
        years = sorted({year for _role_tuple, by_year in counted for year, _n in by_year})
        kept = kept_points(
            candidate, (str(year) for year in years), include=opt_in(self.election_years)
        )
        return frozenset(int(year) for year in kept)

    def continued_years(
        self, sv: str, years: YearBounds | None = None
    ) -> Iterator[tuple[str, RoleTuple, tuple[tuple[int, int], ...]]]:
        """Each role tuple of `sv` under a facet continuing the lead that the group's
        selection does not serve it, with the facet id and the observations by year it keeps
        there: those in `years`, by default the member's years (`member_years`), after the
        tuple's last year under the selected facets (`selected_ends`), every one where they
        hold none, less the years a read holds back of it (`_kept_years`), as
        `materialise.columnar.continuation_mask` keeps a continuation's rows.
        That last year reads `years` when given, as a mint cuts its rows to the years it
        ranks over before it masks them, else the years the election reads. Coverage counts
        by year, so a year the selected facets hold keeps none of the continuation. A tuple
        keeping no year is left out."""
        first, last = self.member_years(sv) if years is None else years
        lead = self.selected_candidates(sv)
        ends = self.selected_ends(sv, years)
        for c in self.served_candidates(sv)[len(lead) :]:
            counted = c.pairs.year_counts(first_year=first, last_year=last)
            served = self._kept_years(c, counted)
            for role_tuple, by_year in counted:
                end = ends.get(role_tuple)
                if kept := tuple(
                    (y, n) for y, n in by_year if y in served and (end is None or y > end)
                ):
                    yield c.facet_id, role_tuple, kept

    @cached_property
    def continued_pairs(self) -> Mapping[str, Mapping[RoleTuple, int]]:
        """Each served member's role tuples with an observation the read serves in its
        years, each with the observations it serves there, under a plan with `continuing`
        facets: the selected facets' (`elected_pairs`), then those a continuing facet keeps
        after the selected facets' (`continued_years`). Each facet's tuples are read once
        with their observations by year (`RolePairs.year_counts`), as ranking the joined
        candidate decoded every tuple (`facet_election.rank_role_candidates`).
        Empty without `continuing`."""
        if not self.continuing:
            return {}
        counted: dict[str, Mapping[RoleTuple, int]] = {}
        for sv in self.served_members:
            counts = dict(self.elected_pairs[sv])
            for _facet_id, role_tuple, by_year in self.continued_years(sv):
                counts[role_tuple] = counts.get(role_tuple, 0) + sum(n for _y, n in by_year)
            counted[sv] = counts
        return counted

    @cached_property
    def population(self) -> int:
        """The series the read can serve: one per full role tuple with an observation in its
        member's years under the facets the read dispatches (`member_pairs`, or
        `counted_pairs` when its pairs read several facets (`merges`)). The bulk read's
        truncation baseline, counted once per plan, which coverage, the answer's facets and
        each served-nothing gate read."""
        if self.merges:
            return sum(len(counts) for counts in self.counted_pairs.values())
        return sum(
            c.pairs.n_with_data(first_year=first, last_year=last)
            for _sv, c, (first, last) in self.member_pairs()
        )

    @property
    def observation_count(self) -> int:
        """The observations the read serves across every pair in its member's years
        (`member_pairs`, or `counted_pairs` when its pairs read several facets).

        The coverage index counts years with data, one per observation because the graph
        release refuses a facet whose period is not `P1Y` and a role-bearing series with
        two observations in a year (`graph_release.platform.build_platform_parts`)."""
        if self.merges:
            return sum(sum(counts.values()) for counts in self.counted_pairs.values())
        return sum(
            c.pairs.n_obs(first_year=first, last_year=last)
            for _sv, c, (first, last) in self.member_pairs()
        )

    @property
    def max_pair_observations(self) -> int:
        """The most observations the read serves at one full role tuple in its member's
        years (`member_pairs`, or `counted_pairs` when its pairs read several facets)."""
        if self.merges:
            return max(
                (n for counts in self.counted_pairs.values() for n in counts.values()),
                default=0,
            )
        return max(
            (
                c.pairs.max_n_obs(first_year=first, last_year=last)
                for _sv, c, (first, last) in self.member_pairs()
            ),
            default=0,
        )

    def narrowed(self, admits: Admits) -> BulkPlan:
        """This plan under a request's facet filter: each candidate keeps the pairs of the
        members whose facet `admits` accepts, and the read serves the top of the survivors'
        ranking, as a plan built from the admitted candidates would."""
        candidates: dict[str, RoleBulkCandidate] = {}
        for facet_id, candidate in self.candidates.items():
            by_sv = {
                sv: kept
                for sv, per_sv in candidate.by_sv.items()
                if (kept := [c for c in per_sv if admits(sv, c)])
            }
            if by_sv == candidate.by_sv:
                candidates[facet_id] = candidate
            elif by_sv:
                kept_all = [c for per_sv in by_sv.values() for c in per_sv]
                candidates[facet_id] = replace(
                    candidate,
                    by_sv=by_sv,
                    pair_count=sum(c.pair_count for c in kept_all),
                    latest_date=max(
                        (c.latest_date for c in kept_all if c.latest_date), default=None
                    ),
                )
        election = role_election(
            candidates,
            members=self.members,
            read_years=self.read_years,
            index_sourced=self.index_sourced,
            declared=self.declared,
            include=opt_in(self.years),
        )
        return replace(self, **election._asdict(), candidates=candidates, held_runs=None)

    def windowed(self, years: TimeWindow) -> BulkPlan:
        """This plan read over `years`, a range with both bounds inside the plan's own
        years: its year list is the range's, and the facet is elected again inside it, as a
        plan built under that window elects from the same candidates."""
        assert years.start_year is not None and years.end_year is not None
        listed = tuple(str(year) for year in range(years.start_year, years.end_year + 1))
        election = role_election(
            self.candidates,
            members=self.members,
            read_years=listed,
            index_sourced=self.index_sourced,
            declared=self.declared,
            include=opt_in(years),
        )
        return replace(self, **election._asdict(), years=years, read_years=listed, held_runs=None)

    def omitting(self, omitted: Omissions) -> BulkPlan:
        """This plan with each candidate's pairs leaving out the tuples that bind an entity
        whose rows `omitted` leaves out of their StatVar (`RolePairs.excluding`). The facet
        and its continuation stay elected, as the read elects them before it leaves those
        rows out. A member whose omitted entity held a pair in its years under the facets the
        read dispatches (`served_candidates`, `member_years`) joins `omitted_served`; under
        `latest` a member's year is the one its remaining pairs elect, so an omission in
        another year confirms nothing there."""
        if not omitted:
            return self
        candidates: dict[str, RoleBulkCandidate] = {}
        for facet_id, candidate in self.candidates.items():
            by_sv = {
                sv: [_without(c, _omitted_by_role(omitted, sv)) for c in per_sv]
                for sv, per_sv in candidate.by_sv.items()
            }
            if by_sv == candidate.by_sv:
                candidates[facet_id] = candidate
                continue
            kept = [c for per_sv in by_sv.values() for c in per_sv]
            candidates[facet_id] = replace(
                candidate,
                by_sv=by_sv,
                pair_count=sum(c.pair_count for c in kept),
                latest_date=max((c.latest_date for c in kept if c.latest_date), default=None),
            )
        narrowed = replace(
            self, candidates=candidates, omitted=self.omitted | omitted, held_runs=None
        )
        if self.elected is None:
            return narrowed
        served: set[str] = set()
        for sv, role, entity in omitted:
            first, last = narrowed.member_years(sv)
            if any(
                entity in c.pairs.members_with_data(first_year=first, last_year=last, role=role)
                for c in self.served_candidates(sv)
            ):
                served.add(sv)
        if served <= self.omitted_served:
            return narrowed
        stated = replace(narrowed, omitted_served=self.omitted_served | served)
        if "elected_years" in vars(narrowed):
            # `omitted_served` selects no row, so the election `narrowed` ran stands.
            vars(stated)["elected_years"] = narrowed.elected_years
        return stated


class RoleElection(NamedTuple):
    """A bulk read's election (`role_election`), as the `BulkPlan` fields it sets."""

    facet_id: str | None
    selected: dict[str, tuple[str, ...]]
    unserved: tuple[str, ...]
    continuing: tuple[str, ...]


def role_election(
    candidates: Mapping[str, RoleBulkCandidate],
    *,
    members: Sequence[str],
    read_years: Sequence[str] | None,
    index_sourced: bool = False,
    declared: DeclaredPolicies,
    include: frozenset[str] = frozenset(),
) -> RoleElection:
    """The election a bulk read of `members` serves from `candidates` inside `read_years`
    under the defaults every member `candidates` populates declares (`declared`,
    `plan_declared_defaults`): the lead of the members' one group
    (`facet_election.select_role_candidate`), each member's facet ids its selection serves
    and the members it leaves out (`facet_election.role_group_selection`), and the facets
    continuing the lead there (`facet_election.role_continuation`), or None and nothing
    with no candidate. `index_sourced` lets several members agree on provenance and unit
    alone. One member elects its method too, as a mint of one StatVar does
    (`materialise.generation._select_member_facets`), so every election and re-election of
    a one-member read serves the facets that mint serves. Each reads the window opting in
    to `include`, the read's held-back years (`opt_in`)."""
    declared_defaults = plan_declared_defaults(
        declared, _bulk_populated(candidates, members=members)
    )
    index_sourced = index_sourced and len(members) > 1
    best = select_role_candidate(
        candidates,
        stat_vars=members,
        time_period=read_years,
        index_sourced=index_sourced,
        policies=declared_defaults,
        include=include,
    )
    if best is None:
        return RoleElection(None, {}, (), ())
    selected, unserved = role_group_selection(
        candidates,
        stat_vars=members,
        time_period=read_years,
        lead=best.facet_id,
        index_sourced=index_sourced,
        policies=declared_defaults,
        include=include,
    )
    return RoleElection(
        best.facet_id,
        selected,
        unserved,
        role_continuation(best, candidates, window=window_of(read_years, include=include)),
    )


def _tuple_counts(
    candidates: Iterable[RoleFacetCandidate], first: int | None, last: int | None
) -> dict[RoleTuple, int]:
    """Each role tuple `candidates` hold an observation for in `first`..`last`, with the
    observations they hold there."""
    counts: dict[RoleTuple, int] = {}
    for c in candidates:
        for role_tuple, n_obs in c.pairs.head(
            c.pair_count, first_year=first, last_year=last, with_data=True
        ):
            counts[role_tuple] = counts.get(role_tuple, 0) + n_obs
    return counts


def _collapsed_counts(
    candidates: Iterable[RoleFacetCandidate], first: int | None, last: int | None
) -> dict[RoleTuple, int]:
    """`_tuple_counts` across facets a mint collapses (`materialise.facet_collapse`), which
    keeps one row per date of facets sharing a unit, method and provenance; facets of
    different methods add. Coverage holds counts by year and no dates, so facets of one
    identity count a tuple's year once, at the larger of their counts there, which is
    exact, since every facet the index holds is annual and dates a year once."""
    tuples: dict[RoleTuple, int] = {}
    by_year: dict[tuple[RoleTuple, tuple[str | None, ...], int], int] = {}
    for c in candidates:
        identity = (c.unit, c.measurement_method, provenance_axis(c))
        for role_tuple, counts in c.pairs.year_counts(first_year=first, last_year=last):
            for year, n_obs in counts:
                key = (role_tuple, identity, year)
                by_year[key] = max(n_obs, by_year.get(key, 0))
    for (role_tuple, _identity, _year), n_obs in by_year.items():
        if n_obs:
            tuples[role_tuple] = tuples.get(role_tuple, 0) + n_obs
    return tuples


def _without(
    candidate: RoleFacetCandidate, by_role: Mapping[str, frozenset[str]]
) -> RoleFacetCandidate:
    """`candidate` without the tuples binding one of `by_role`'s entities on its role: its
    pairs, members, tuple count and latest year read only the remaining tuples."""
    dropped = {
        role: entities & candidate.members_by_role.get(role, frozenset())
        for role, entities in by_role.items()
    }
    if not any(dropped.values()):
        return candidate
    pairs = candidate.pairs
    for role, entities in dropped.items():
        if entities:
            pairs = pairs.excluding(role=role, dcids=entities)
    span = pairs.year_span(first_year=None, last_year=None)
    return replace(
        candidate,
        pairs=pairs,
        members_by_role={
            role: members - dropped.get(role, frozenset())
            for role, members in candidate.members_by_role.items()
        },
        pair_count=pairs.n_with_data(first_year=None, last_year=None),
        latest_date=str(span[1]) if span is not None else None,
    )


type ReadPlan = PairPlan | BulkPlan


def read_in_years[P: PairPlan | BulkPlan](plan: P, years: frozenset[int]) -> P | None:
    """`plan` read over the closed span of the years of `years` its own years hold, keeping
    the facets it elected under its own years and that window for every later election
    (`ServedYears`, `election_years`). Every series, pair, count and limit it states then
    reads the span. A per-series plan keeps the series whose group holds a point in one of
    those years (`has_points`, as `PairPlan.held` tests it), an unservable series whose
    candidates hold one (`PlanSeries.unservable`), and a series whose candidates the facet
    filter removed, which the read counts as rejected; a bulk plan lists those years alone
    as its SDMX year list (`BulkPlan.read_years`), so a bulk read takes no row of a year
    inside the span that `years` leaves out. None when its own years hold no year of
    `years`. A bulk plan's population and row counts (`BulkPlan.population`,
    `BulkPlan.observation_count`) follow the span of the years kept, so they are exact when
    those years are contiguous.

    A composite's component preview reads its plan over the years the composite serves
    (`scope.composite.component_preview`), so it previews the facets a Datasets mint of the
    component elects under the component's own window. Every such plan reads a range or
    every date: a `latest` plan reads one period per StatVar, which served years cannot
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
    group of each served series, whose facets share one unit, or in bulk the facets the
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
    roles its series bind."""
    if plan.roles is not None:
        return tuple(dict.fromkeys(plan.roles.role_names.values()))
    if isinstance(plan, BulkPlan):
        return ()
    return tuple(dict.fromkeys(role for s in plan.series for role, _dcid in s.role_tuple))


def served_role_entities(plan: ReadPlan, role: str) -> frozenset[str]:
    """The entities `plan` serves on graph role `role`: those its served series bind there,
    or in bulk those the served facets' pairs hold data for there in each member's years.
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


def series_points(series: PlanSeries, read: TimeWindow | None) -> int:
    """The points a series serves inside `read` (every date when None): one per date across
    its group, since materialise keeps one row per date of facets sharing a provenance,
    method and unit, whatever their observation period (`materialise.facet_collapse`'s
    grain key), less the dates a read of `read` holds back of each facet (`kept_points`). A
    group with a data-bearing facet whose dates are incomplete counts each facet's
    observations."""
    if dated_without_complete_dates(series.group):
        return sum(f.obs_count for f in series.group)
    return len(series_point_dates(series, read))


def series_point_dates(series: PlanSeries, read: TimeWindow | None) -> frozenset[str]:
    """The dates of the points a series whose group lists every date serves inside `read`
    (every date when None), less those a read of `read` holds back of each facet
    (`kept_points`)."""
    include = read.opt_in if read is not None else frozenset()
    return frozenset(
        d
        for f in series.group
        for d in kept_points(
            f, (d for d in f.dates if read is None or in_window(d, read)), include=include
        )
    )


def facets_served(plan: ReadPlan) -> list[Facet]:
    """The facets `plan` serves: each served series' group, or in bulk the facets the
    group's selection serves (`BulkPlan.served_facets`) and those continuing the lead
    (`BulkPlan.continuing`), each as one facet carrying its
    provenance. Coverage counts its sources from them and every
    answer cites them (`region.facets.cited_facets`), so the count, the sentence and
    `resolved_sources` state the sources the preview reads.

    A per-series plan lists them by source: most points served first (one per series under
    `latest`, else `series_points` in the plan's years, summed across the series a source
    serves), then by provenance axis value (`elected_dataset.provenance_axis`), then by facet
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


def series_dates(series: PlanSeries, years: PlanYears) -> ServedDates | None:
    """The first and last dates of the points `series` serves under `years`, or None when
    its group states none. Under `latest` that is its group's latest period alone
    (`PlanSeries.latest_period`), which a served series shares with its StatVar unless the
    StatVar elected its year (`PairPlan.series_dates`), and otherwise the dates its group's
    facets hold under `years` (`facet_dates`)."""
    if years == "latest":
        latest = series.latest_period
        return (latest, latest) if latest is not None else None
    return _hull(d for f in series.group if (d := facet_dates(f, years)) is not None)


def served_dates(plan: ReadPlan) -> dict[str, ServedDates]:
    """Each StatVar's first and last dates among the points `plan` serves: across its
    served series (`series_dates`), or in bulk across the pairs of the facets the read
    dispatches (`BulkPlan.served_candidates`) inside the member's years
    (`BulkPlan.member_years`), at year grain, which under `latest` is the member's one
    year alone (`BulkPlan.member_year`). Neither holds a year a read holds back
    (`kept_dates`). A StatVar the plan serves no dated point of is absent.

    Coverage states its window from these dates and every answer dates its StatVars from
    them (`spec_build.build_stat_vars`), so the years a sentence names are years the
    preview reads, on a first answer and on a resubmit alike."""
    if isinstance(plan, PairPlan):
        by_sv: dict[str, list[ServedDates]] = {}
        for s in plan.served:
            if (dates := plan.series_dates(s)) is not None:
                by_sv.setdefault(s.stat_var, []).append(dates)
        return {sv: hull for sv, spans in by_sv.items() if (hull := _hull(spans)) is not None}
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
    """One facet per series `plan` serves, carrying the provenance, method and unit its
    preview dispatches: the election's ranked lead among a served series' group
    (`GroupElection.served`), whose facets share all three save the estimated method
    continuing it past its last year and, in an index-resolved family of several members,
    the method each series holds, or in bulk each facet the group's selection serves
    (`BulkPlan.served_facets`), the lead first."""
    if plan is None:
        return []
    if isinstance(plan, BulkPlan):
        return list(plan.served_facets) if plan.population > 0 else []
    return [s.group[0] for s in plan.served]


def served_provenances(plan: ReadPlan | None) -> tuple[str, ...]:
    """The distinct provenances of the series `plan` serves (`series_facets`), in serving
    order, each read on the provenance axis (`elected_dataset.provenance_axis`), so a member
    provenance appears as its declared dataset's id."""
    return tuple(
        dict.fromkeys(
            provenance for facet in series_facets(plan) if (provenance := provenance_axis(facet))
        )
    )


def data_years(plan: ReadPlan | None) -> tuple[int, int] | None:
    """The first and last years the series `plan` serves hold over every date: the span
    of each served series' facets (`facet_dates` under no window), or in bulk the elected
    facet's pairs for each served StatVar holding data in its years (`member_pairs`),
    unclipped by them. `served_dates` clips to those years, so its first date in a range
    can sit after a gap the series holds. This span says where the data starts and ends.
    None for no plan, and when no served series states both bounds."""
    if plan is None:
        return None
    if isinstance(plan, PairPlan):
        hull = _hull(d for s in plan.served for f in s.group if (d := facet_dates(f, None)))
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
    """Whether `plan` serves a point from a facet continuing a series past its last period
    (`materialise.facets.continuation`). A facet in a served series' group outside its
    member's selection (`PairPlan.selections`) continues the series: it serves when it holds
    a date under the plan's years after the last date any facet of the selection holds at
    that series, the rows `materialise.columnar.continuation_mask` keeps. A scope read
    serves one facet of the selection, and a mint of its Spec all of them, so the last date
    is read from the series' candidates, under the years the plan's election reads
    (`election_years`), as a mint cuts its rows to them before it masks them and as
    `BulkPlan.selected_ends` reads them. In bulk a continuing facet serves when
    it adds an observation to a role tuple (`BulkPlan.continued_pairs`). A plan
    `read_in_years` narrowed serves a continuation only where it holds a date in a year the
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
        hull = _hull(
            d
            for f in s.candidates
            if f.facet_id in selection and (d := facet_dates(f, plan.election_years))
        )
        last = hull[1] if hull is not None else None
        for f in s.group:
            if f.facet_id in selection:
                continue
            for window in windows:
                dates = facet_dates(f, window)
                if dates is not None and dates[1] is not None and _after_last(dates[1], last):
                    return True
    return False


def _after_last(date: str, last: str | None) -> bool:
    """Whether `date` falls after `last`, a selection's last date (`serves_continuation`).
    It compares by year (`year_of`) where `last` is a bare year, else as dates. True when the selection
    holds no date."""
    if last is None:
        return True
    if not (len(last) == 4 and last.isdigit()):
        return date > last
    year = year_of(date)
    return year is not None and year > int(last)


def plan_coverage(plan: ReadPlan) -> ReadingCoverage | None:
    """The years `plan` serves at each role tuple, keyed by its joined dcids
    (`PlanSeries.key`), across every StatVar it serves there (`PairPlan.served`), from each
    served series' group. None for a bulk plan, whose pairs carry year spans and not the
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
    """Whether `plan`'s preview reads no point, so the answer is `no_observations`: no
    series served, or a bulk read whose served facets hold no pair with data in its years.
    A series holding a point in the plan's years that no facet can dispatch
    (`PairPlan.unservable`) keeps the answer, whose preview says why it serves nothing."""
    if isinstance(plan, BulkPlan):
        return plan.population == 0
    return not plan.served and not plan.unservable


def held_stat_vars(plan: ReadPlan) -> frozenset[str]:
    """The StatVars `plan` holds a point of in its years: those of its held series
    (`PairPlan.held`), or in bulk the members its read serves while it serves any pair."""
    if isinstance(plan, PairPlan):
        return frozenset(s.stat_var for s in plan.held)
    if plan.population == 0:
        return frozenset()
    return frozenset(plan.served_members)


def stat_vars_with_points(plan: ReadPlan | None) -> frozenset[str]:
    """The StatVars `plan` serves a point of in the years it serves each: a per-series
    plan's held series (`PairPlan.held`), a bulk plan's served members whose selected
    facets hold a pair with data in their own years (`BulkPlan.member_years`). Empty for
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
    """The newest year any series `plan` serves holds a point in, inside its years
    (`served_dates`), or None when it serves no dated point."""
    lasts = (year_of(last) for _first, last in served_dates(plan).values())
    return max((year for year in lasts if year is not None), default=None)


def misses_judged_years(plan: ReadPlan, date_request: DateRequest | None) -> bool:
    """Whether `plan` holds no data in the years `date_request` judges by
    (`extract.DateRequest.judged`), so the answer is one for the window: it serves nothing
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


def populated_members(plan: ReadPlan) -> frozenset[str]:
    """The members of `plan` a mint counts as populated (`materialise.group_facets.is_populated`):
    a per-series plan's members whose probe or series holds a candidate carrying a facet id,
    a bulk plan's those a candidate holds pairs for."""
    if isinstance(plan, BulkPlan):
        return _bulk_populated(plan.candidates, members=plan.members)
    return _pair_populated(plan.series, plan.probes)


def _bulk_populated(
    candidates: Mapping[str, RoleBulkCandidate], *, members: Sequence[str]
) -> frozenset[str]:
    """The `members` a candidate of a bulk read holds pairs for (`populated_members`)."""
    return frozenset(
        sv for sv in members if is_populated(c for c in candidates.values() if sv in c.by_sv)
    )


def _pair_populated(
    series: Iterable[PlanSeries], probes: Mapping[str, MemberProbe]
) -> frozenset[str]:
    """The members whose probe or series holds a candidate carrying a facet id
    (`populated_members`)."""
    return frozenset(
        sv for sv, probe in probes.items() if is_populated(probe.candidates)
    ) | frozenset(s.stat_var for s in series if is_populated(s.candidates))


def unserved_members(plan: ReadPlan | None) -> tuple[str, ...]:
    """The members of `plan` holding data that the answer's one group leaves out, in member
    order, as a mint of the answer's Spec names them in `coverage_below_scope`'s
    `unserved_members`: those the plan's election leaves out (`PairPlan.unserved`,
    `BulkPlan.unserved`), and
    those the answer's unit decision leaves out (`left_out`). A member holding no candidate
    is not named, as the mint names no unpopulated member. Empty for no plan and for a plan
    serving nothing, whose answer holds no data at all. The answer names them in a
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
    role: they hold no data in its years, or hold it only in a facet outside the one group,
    or the one bulk facet, the plan serves. An entity bound on two roles is served or not
    on each separately. A donor that is also a member of the recipient group is unserved as
    a recipient when it gives nothing to itself, and served as the donor. An answer naming
    one states so in an `entity_unavailable` departure
    (`engine.departures.spec_departure_facts`).

    A per-series plan was asked for its `places` as subjects and the entities its roles
    bind, and serves those a served series binds on the same role. Under `latest` an entity
    whose series end before their StatVar's latest period is unserved. A bulk plan was asked
    for the entities its roles bind, and serves on each role those its served facets hold
    a pair with data for in the member's years (`BulkPlan.member_pairs`). Empty for no plan,
    for a scope read, whose places the answer does not name, and for a plan serving nothing,
    whose answer holds no data at all. An entity whose rows a conversion left out of every
    StatVar (`omitting`) is unserved, since the plan reads none of its series."""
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


def plan_declared_defaults(
    declared: DeclaredPolicies, members: Iterable[str]
) -> dict[str, FacetDefaultPolicy]:
    """The default every one of `members` declares on each facet axis (`declared`), by axis.
    An axis some member declares nothing on, or on which members declare different defaults,
    is absent and the deployment ranking chooses it. A plan passes its populated members
    (`populated_members`), as a mint's group agrees over its populated members
    (`materialise.group_facets._group_declared_policies`)."""
    members = list(members)
    defaults: dict[str, FacetDefaultPolicy] = {}
    for axis in FACET_AXES:
        policies = {declared.get(sv, {}).get(axis) for sv in members}
        if len(policies) == 1 and (policy := policies.pop()) is not None:
            defaults[axis] = policy
    return defaults


def in_elected_datasets(plan: ReadPlan, member_facts: Mapping[str, MemberFacts]) -> ReadPlan:
    """`plan` with each member of an index-resolved family keeping only the candidates its
    elected dataset publishes (`elected_dataset.publishes`), and every group and bulk facet
    elected again from them (`narrowed`), under the defaults its populated members then
    declare (`declared_defaults`). A mint filters a member's candidates by the same test
    before it ranks (`materialise.facets.dataset_candidates`), and agrees on declared
    defaults over the members still populated
    (`materialise.group_facets._group_declared_policies`), so an answer and a mint of its Spec elect within one dataset and under one method, and a
    member holding data under another dataset alone serves nothing. Every resolver passes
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
    """Each member's election input in a per-series plan (`PairPlan.probes`), which a unit
    decision reads so it elects the group the plan serves. None for a bulk plan or no plan,
    whose decision probes for itself."""
    return plan.probes if isinstance(plan, PairPlan) else None


def _as_datasets(facets: tuple[Facet, ...]) -> tuple[Facet, ...]:
    """`facets` as a mint reads them (`materialise.facets.read_as_datasets`): `facets` itself
    when no facet is a declared dataset's member."""
    read = read_as_datasets(facets)
    return facets if all(a is b for a, b in zip(read, facets, strict=True)) else tuple(read)


def _series_as_datasets(series: PlanSeries) -> PlanSeries:
    """`series` with its candidates and group read as a mint reads them (`_as_datasets`)."""
    candidates, group = _as_datasets(series.candidates), _as_datasets(series.group)
    if candidates is series.candidates and group is series.group:
        return series
    return replace(series, candidates=candidates, group=group)


def _probe_as_datasets(probe: MemberProbe) -> MemberProbe:
    """`probe` with its candidates read as a mint reads them (`_as_datasets`)."""
    candidates = _as_datasets(probe.candidates)
    return probe if candidates is probe.candidates else replace(probe, candidates=candidates)


def plan_pairs(
    series: Iterable[PlanSeries],
    *,
    members: Sequence[str],
    years: PlanYears,
    scope: bool = False,
    roles: PlanRoles | None = None,
    probes: Mapping[str, MemberProbe] | None = None,
    places: Sequence[str] = (),
    deadline: float | None = None,
    index_sourced: bool = False,
    declared: DeclaredPolicies,
    elect: Election | None = None,
    national_currency: NationalCurrency | None = None,
) -> PairPlan:
    """A per-series plan over `series`, each member's group elected under `years` from its
    probe: `probes`, or with none each member's own series (`series_probes`), which a plan
    asked for one place and no scope builds with each variable's whole breadth, read by
    `deadline` if a tie needs it. A role-bearing
    plan passes the coverage probe a mint reads (`materialise.facets.coverage_probe`), since
    its series are only the role tuples holding a point in the years, and `elect`, the
    election of the year its `latest` read serves each member in. `index_sourced` marks an
    index-resolved family (`PairPlan.index_sourced`), and `declared` the defaults each
    member declares, those every populated member declares serving where a group holds them
    (`PairPlan.declared_defaults`). `national_currency` elects under a unit bound to each
    place's national currency (`PairPlan.national_currency`). Every candidate is read as a mint
    reads it (`materialise.facets.read_as_datasets`) before any election, so the member
    provenances of a declared dataset elect as one table whatever dataset a member's family
    elects."""
    series = [_series_as_datasets(s) for s in series]
    if probes is not None:
        probes = {sv: _probe_as_datasets(probe) for sv, probe in probes.items()}
    if probes is None:
        probes = series_probes(
            series,
            places=() if scope else places,
            deadline=deadline,
        )
    declared_defaults = plan_declared_defaults(declared, _pair_populated(series, probes))
    elected, facet_id, selections, unserved = _elect_groups(
        series,
        members=members,
        years=years,
        scope=scope,
        probes=probes,
        index_sourced=index_sourced,
        declared_defaults=declared_defaults,
        national_currency=national_currency,
    )
    return PairPlan(
        members=tuple(members),
        years=years,
        series=elected,
        scope=scope,
        scope_facet_id=facet_id,
        selections=selections,
        unserved=unserved,
        roles=roles,
        probes=probes,
        places=tuple(places),
        index_sourced=index_sourced,
        declared=declared,
        elect=elect,
        national_currency=national_currency,
    )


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
    (`role_resolve._elect_role_class`, the mint's `statvar_members.elect_role_class`), and
    the preview reads each of them at each role pair of `entity_lists`, one list per bound
    role. A series is one full role tuple, an open role's members
    included, as the bulk read serves it. The preview mode rule
    (`search.observations.preview_mode`) decides. The plan reads each series on its own when
    two counts fit `obs_preview_max_pairs`, the members times the bound pairs and
    `series_count(members)`, the series holding a point in the plan's years, counted from
    coverage. Only then does `pair_series(members)` build the series and
    `member_probes(members)` each member's election input, so neither is built for a plan
    that reads in bulk. Above the cap one bulk read serves the facet
    `facet_election.select_role_candidate` elects from `candidates(members)` inside
    `read_years`. Either plan holds `elect`, the one election of the year its `latest` read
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


# The binding a national-currency hold reads under: it holds subject-only reads alone
# (`pipeline._phase_unit_hold_shape`, `facets.national_currency_unservable`).
_HELD_NATIONAL_CURRENCY = NationalCurrency(role="observationAbout")


def plan_standard(
    facets_by_series: Mapping[tuple[str, str], Sequence[Facet]],
    *,
    members: Sequence[str],
    years: PlanYears,
    scope: bool = False,
    places: Sequence[str] = (),
    deadline: float | None = None,
    declared: DeclaredPolicies,
) -> PairPlan:
    """A standard preview's plan: each `(stat_var, place)` series of `members` read at
    `observationAbout`, or with `scope` one facet elected across every place, under the
    defaults the members declare (`declared`). `places` are the places the read was asked
    for, including any holding no facet. A plan at one place reads each variable's whole
    breadth by `deadline` when a tie needs it (`plan_pairs`). Under a national-currency
    unit hold (`materialise.national_currency.NationalCurrencyHold`) each place's facets
    hold only its own currency, so the group selects no one unit, as a mint of the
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
