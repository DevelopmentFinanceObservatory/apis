from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import TYPE_CHECKING, NamedTuple

from dfo_apis.search.families.series.reading_coverage import CoverageYears
from dfo_apis.search.models.terms.grammar import HeldKind, TimeWindow
from dfo_apis.search.retrieval.plans.elected_dataset import provenance_axis
from dfo_apis.search.retrieval.plans.facet_election import (
    RoleBulkCandidate,
    merge_scope_candidates,
    rank_scope_candidates,
    role_continuation,
    role_group_selection,
    scope_served,
    select_role_candidate,
    window_of,
)
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.indexes.source_facts.served_periods import CutBasis, cut_basis, facet_cut
from dfo_data_tools.materialise.facets.candidates import (
    FACET_AXES,
    FacetBinding,
    MemberProbe,
    NationalCurrency,
    read_as_datasets,
    read_variable_breadths,
)
from dfo_data_tools.materialise.facets.facets import overlaps_window, subject_probe
from dfo_data_tools.materialise.facets.group_facets import elect_probes, is_populated
from dfo_data_tools.materialise.vocabulary.window import RequestedWindow, latest_period

if TYPE_CHECKING:
    from dfo_apis.search.retrieval.clients.sdmx import RoleFacetCandidate, RoleTuple
    from dfo_apis.search.retrieval.plans.facet_policy import DeclaredPolicies
    from dfo_data_tools.datacommons.graph.wire.facets import FacetDefaultPolicy
    from dfo_data_tools.indexes.series_coverage.coverage_types import BoundRoles
    from dfo_data_tools.indexes.series_coverage.coverage_types import Role as CoverageRole


type PlanYears = CoverageYears
"""The years a preview reads: a year range, `"latest"` for the read's one latest period
(`materialise.window.latest_period`), or None for every date."""


type YearBounds = tuple[int | None, int | None]
"""A read's first and last years, None for an open bound."""


type _WindowKey = tuple[YearBounds, frozenset[HeldKind], CutBasis]
"""What the dates a group serves under a window depend on beside its facets (`_window_key`)."""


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


def omitted_by_role(omitted: Omissions, stat_var: str) -> dict[str, frozenset[str]]:
    """The entities `omitted` leaves out of `stat_var`'s rows, by graph role."""
    by_role: dict[str, set[str]] = {}
    for sv, role, entity in omitted:
        if sv == stat_var:
            by_role.setdefault(role, set()).add(entity)
    return {role: frozenset(entities) for role, entities in by_role.items()}


def plan_window(years: PlanYears) -> RequestedWindow:
    """`years` as the window materialise ranks and reads an observation group with, its opt-in
    (`opt_in`) included."""
    if years is None:
        return RequestedWindow(kind="all")
    if years == "latest":
        return RequestedWindow(kind="latest")
    return RequestedWindow(
        kind="range", start_year=years.start_year, end_year=years.end_year, include=years.opt_in
    )


_NO_OPT_IN: frozenset[HeldKind] = frozenset()


def opt_in(years: PlanYears) -> frozenset[HeldKind]:
    """The excluded years a read of `years` serves (`TimeWindow.include`): empty for
    `latest` or every date, which Search never opts in. Every empty set is the one shared
    object, since each kept count holds it (`PlanSeries.point_dates`)."""
    return (years.opt_in if isinstance(years, TimeWindow) else None) or _NO_OPT_IN


def _window_key(years: PlanYears) -> _WindowKey:
    """The key a group keeps its dates under `years` by. `latest` and every date share one,
    as `facet_dates` reads both alike, and no range does, since a `TimeWindow` states a bound."""
    bounds = (years.start_year, years.end_year) if isinstance(years, TimeWindow) else (None, None)
    return bounds, opt_in(years), cut_basis()


@dataclass(frozen=True)
class PlanRoles:
    """A role-bearing read's bound roles in coverage terms (`bound`), and the graph role
    each coverage role names on the wire (`role_names`), which the headline reads."""

    bound: BoundRoles
    role_names: Mapping[CoverageRole, str]


@dataclass(frozen=True)
class PlanSeries:
    """One preview observation group, keyed by `stat_var` and `role_tuple`. `candidates`
    has the available facets. `group` has the facets to dispatch and is empty if none match.

    `rows` gives the recipient and provider used to count headline coverage. It uses
    `None` for each undeclared role, and is itself `None` for a standard read. A role-bearing
    group binds every role on the shape, including open roles, as a bulk read does.
    `_point_dates` has the dates `point_dates` counted and `_group_dates` those `group_dates`
    read, each by its window and the catalogue they were cut under (`_window_key`).
    """

    stat_var: str
    role_tuple: RoleTuple
    candidates: tuple[Facet, ...]
    rows: tuple[str | None, str | None] | None = None
    group: tuple[Facet, ...] = ()
    _point_dates: dict[_WindowKey, tuple[str, ...]] = field(
        default_factory=dict, init=False, compare=False, repr=False
    )
    _group_dates: dict[_WindowKey, tuple[ServedDates | None, ...]] = field(
        default_factory=dict, init=False, compare=False, repr=False
    )

    @property
    def key(self) -> tuple[str, str]:
        """`(stat_var, the role tuple's dcids joined by "|")`."""
        return self.stat_var, "|".join(dcid for _role, dcid in self.role_tuple)

    @property
    def group_ids(self) -> frozenset[str]:
        return frozenset(f.facet_id for f in self.group if f.facet_id is not None)

    @property
    def latest_period(self) -> str | None:
        """The newest period selected by `dfo_data_tools.materialise.vocabulary.window.latest_period` after partial-mark
        filtering (`kept_dates`). This is the period the group serves under `latest`, as
        the mint omits rows after a source's partial mark and serves the preceding period
        (`dfo_data_tools.materialise.run.generation`)."""
        return latest_period(
            dates[1]
            for f in self.group
            if (dates := kept_dates(f, (f.earliest_date, f.latest_date))) is not None
        )

    def point_dates(self, read: TimeWindow | None) -> tuple[str, ...]:
        """The distinct point dates this group serves within `read`, or across all dates when
        it is None, after applying the partial-mark rules from `read` to each facet
        (`kept_points`). They are counted once per window and catalogue (`cut_basis`), as an
        answer's coverage, sources and download each read them."""
        key = _window_key(read)
        include = opt_in(read)
        if (counted := self._point_dates.get(key)) is None:
            counted = tuple(
                dict.fromkeys(
                    d
                    for f in self.group
                    for d in kept_points(
                        f,
                        f.dates if read is None else dates_within(f.dates, read),
                        include=include,
                    )
                )
            )
            self._point_dates[key] = counted
        return counted

    def group_dates(self, years: PlanYears) -> tuple[ServedDates | None, ...]:
        """The first and last dates of each facet of `group` under `years` (`facet_dates`), in
        its order. They are read once per window and catalogue (`_window_key`), and every plan
        holding this group shares them."""
        key = _window_key(years)
        if (dates := self._group_dates.get(key)) is None:
            dates = self._group_dates[key] = tuple(facet_dates(f, years) for f in self.group)
        return dates

    def has_points(self, years: PlanYears) -> bool:
        """Whether `group` has a point under `years`, by the rule of the function `has_points`."""
        return any(dates is not None for dates in self.group_dates(years))

    @property
    def unservable(self) -> bool:
        """Whether no read can dispatch this data: the candidates have no facet id, which
        every read needs to dispatch. An observation group whose facets all lie outside its member's
        group is dispatchable but not served (`PairPlan.uncovered`)."""
        return any(f.obs_count > 0 for f in self.candidates) and not any(
            f.facet_id is not None for f in self.candidates
        )


def has_points(facets: Sequence[Facet], years: PlanYears) -> bool:
    """Whether any of `facets` has a point in `years` after applying the election's window
    rule (`dfo_data_tools.materialise.facets.facets.overlaps_window`): use its dates when complete, otherwise its
    span after partial-mark filtering (`kept_dates`)."""
    return any(facet_dates(f, years) is not None for f in facets)


def kept_dates(
    facet: Facet | RoleFacetCandidate,
    dates: ServedDates,
    *,
    include: frozenset[str] = frozenset(),
) -> ServedDates | None:
    """Return the first and last dates from `dates` that remain among `facet`'s points after
    applying the source's partial mark (`dfo_data_tools.indexes.source_facts.served_periods.served_until`), as the mint
    filters rows (`dfo_data_tools.materialise.frames.columnar.held_back_mask`). `include` opts into periods marked as partial or projected. If a partial mark reaches the
    last date and the read has not opted into it, the span ends at the preceding period at
    that date's grain: a `2025-06` mark leaves a monthly span through `2025-05` and an
    annual span through `2024`. Complete facet dates are filtered individually
    (`kept_points`). Return None when no period remains, including a projection pair the read
    has not opted into. Keep a last date the rule cannot read."""
    first, last = dates
    if last is None:
        return dates
    through = facet_cut(
        source=provenance_axis(facet), method=facet.measurement_method, include=include
    )(last)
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
    """The dates among `dates` that remain among `facet`'s points after applying the
    source's partial-mark rule (`dfo_data_tools.materialise.frames.columnar.held_back_mask`,
    `dfo_data_tools.indexes.source_facts.served_periods.served_until`). `include`
    opts into marked periods. The rule checks each date as the mint checks each row. It also
    filters every date of a projection pair. Keep a date the rule cannot read. No dates need no
    catalogue."""
    dates = tuple(dates)
    if not dates:
        return []
    cut = facet_cut(source=provenance_axis(facet), method=facet.measurement_method, include=include)
    return [d for d in dates if cut(d) == d]


type ServedDates = tuple[str | None, str | None]
"""The first and last dates of a set of points, None for a bound no facet states."""


def served_dates_hull(spans: Iterable[ServedDates]) -> ServedDates | None:
    """The earliest first and latest last date across `spans`, or None when none states one."""
    spans = list(spans)
    firsts = [first for first, _last in spans if first]
    lasts = [last for _first, last in spans if last]
    if not firsts and not lasts:
        return None
    return min(firsts, default=None), max(lasts, default=None)


def facet_dates(facet: Facet, years: PlanYears) -> ServedDates | None:
    """The first and last dates of `facet` within `years` under the point rule (`has_points`),
    or None if it has no point there. Within a range, use complete dates inside the range or
    the facet's span clipped to it, which is the most its points can reach. An every-date or
    `latest` read uses the whole span after `kept_dates` applies its opt-in rules (`opt_in`).
    For a read of `years`, apply that rule to `facet`."""
    if facet.obs_count <= 0:
        return None
    if not isinstance(years, TimeWindow):
        dates: ServedDates = (
            facet.earliest_date or min(facet.dates, default=None),
            facet.latest_date or max(facet.dates, default=None),
        )
        return kept_dates(facet, dates)
    include = opt_in(years)
    if facet.dates and facet.dates_complete:
        inside = dates_within(facet.dates, years)
        return kept_dates(facet, (min(inside), max(inside)), include=include) if inside else None
    if not overlaps_window(facet, window=plan_window(years)):
        return None
    first, last = facet.earliest_date, facet.latest_date
    if years.start_year is not None and (
        (year := year_of(first)) is None or year < years.start_year
    ):
        first = str(years.start_year)
    if years.end_year is not None and ((year := year_of(last)) is None or year > years.end_year):
        last = str(years.end_year)
    return kept_dates(facet, (first, last), include=include)


def dates_within(dates: Iterable[str], window: TimeWindow) -> list[str]:
    """The dates of `dates` inside `window`, by the rule of
    `dfo_data_tools.platform.vocabulary.window.in_window`: both bounds are inclusive, and a
    date with no leading year (`year_of`) is inside."""
    start, end = window.start_year, window.end_year
    return [
        d
        for d in dates
        if (year := year_of(d)) is None
        or ((start is None or year >= start) and (end is None or year <= end))
    ]


@lru_cache(maxsize=4_096)
def year_of(date: str | None) -> int | None:
    """The leading year of `date`, or None when it has none. The string alone decides it, and
    the facets of a plan repeat the same few dates, so recent ones are kept."""
    try:
        return int(str(date)[:4])
    except (ValueError, TypeError):
        return None


def _scope_group(
    series: Sequence[PlanSeries],
    *,
    members: Sequence[str],
    years: PlanYears,
    declared_defaults: DeclaredDefaults,
) -> tuple[tuple[str, ...], frozenset[str]]:
    """The facet ids a scope-defaulted read serves at every place, and the selection a mint
    of the answer's Spec serves (`facet_election.scope_served`). The read serves the one
    facet elected across every place under `declared_defaults`, led by the places with a point
    under `years` (`facet_election.rank_scope_candidates`), then the facets
    continuing the selection past each observation group's last year, which the mint dispatches too.
    Empty when no place has a facet."""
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
    """Build each member's probe by merging candidate facets by ID and counting groups with
    points at each facet (`dfo_data_tools.materialise.facets.facets.subject_probe`). A standard plan probes every
    named place, as a mint does. For a single place, read the variable's whole breadth
    by `deadline` if needed to break a tie
    (`dfo_data_tools.materialise.facets.candidates.read_variable_breadths`)."""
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
    """The facets of the shared election in dispatch order and each member's selection
    (`PairPlan.selections`). Elect over every member's probe under `years`
    (`dfo_data_tools.materialise.facets.group_facets.elect_probes`). Rank by the number of observation groups
    with points at each facet, summed across members, and break ties using the
    facets' places across the whole variables. The elected facets come first and the facets
    continuing them past their last year after (`dfo_data_tools.materialise.facets.facets.continuation`), which a
    mint of the answer's Spec dispatches too. A member the group does not serve has no
    facet and no selection, and the populated ones among them are returned last, in member
    order (`GroupElection.unserved`). `index_sourced` lets an index-resolved family's members agree on
    provenance and unit alone, as its mint does (`MaterialisationRequest.index_sourced`), and
    the group serves each default in `declared_defaults`. Each member's facets lead with the
    election's ranked top among those it serves (`GroupElection.served`). Under
    `national_currency` the group selects no one unit, as a mint of the binding does, since
    each place's candidates have only its currency (`plan_standard`)."""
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


def elect_groups(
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
    """Each observation group with the group its preview dispatches, a scope read's one facet, each
    member's selection (`PairPlan.selections`), and the members the group leaves out
    (`PairPlan.unserved`), none on a scope read. An observation group has its member's group where it
    has those facets, and no group elsewhere. One member elects as a mint of one `StatVar`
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
    """The `candidates` in `group`, in its serving order, so an observation group's group leads with the
    facet it was elected by (`series_facets`)."""
    position = {facet_id: index for index, facet_id in enumerate(group)}
    return tuple(
        sorted(
            (f for f in candidates if f.facet_id in position),
            key=lambda f: position[f.facet_id or ""],
        )
    )


def holds_year(series: PlanSeries, year: int) -> bool:
    """Whether `series`' group has a point in `year` (`has_points`)."""
    return series.has_points(TimeWindow(start_year=year, end_year=year))


@dataclass(frozen=True)
class ServedYears:
    """How `read_in_years` narrowed a plan: the years its reads serve (`years`), and
    `elected_under`, the years it elected its facets under before narrowing, its window,
    which every election of the narrowed plan keeps reading. A Datasets mint of a composite elects each
    component's facets under the component's window and keeps the years the composite
    serves afterwards (`dfo_data_tools.materialise.run.composite.compose_components`)."""

    years: frozenset[int]
    elected_under: PlanYears

    @property
    def span(self) -> TimeWindow:
        """The closed span of `years`, the narrowed plan's years, keeping the opt-in of
        the window it elected under (`opt_in`)."""
        return TimeWindow(
            start_year=min(self.years),
            end_year=max(self.years),
            include=sorted(opt_in(self.elected_under)) or None,
        )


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
    alone. One member elects its method too, as a mint of one `StatVar` does
    (`dfo_data_tools.materialise.run.served_rows.select_member_facets`), so every election and re-election of
    a one-member read serves the facets that mint serves. Each reads the window opting in
    to `include`, the read's excluded years (`opt_in`)."""
    declared_defaults = plan_declared_defaults(
        declared, bulk_populated(candidates, members=members)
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


def tuple_counts(
    candidates: Iterable[RoleFacetCandidate], first: int | None, last: int | None
) -> dict[RoleTuple, int]:
    """Each role tuple `candidates` have an observation for in `first`..`last`, with the
    observations they contain there."""
    counts: dict[RoleTuple, int] = {}
    for c in candidates:
        for role_tuple, n_obs in c.pairs.head(
            c.pair_count, first_year=first, last_year=last, with_data=True
        ):
            counts[role_tuple] = counts.get(role_tuple, 0) + n_obs
    return counts


def collapsed_counts(
    candidates: Iterable[RoleFacetCandidate], first: int | None, last: int | None
) -> dict[RoleTuple, int]:
    """`tuple_counts` across facets a mint collapses (`dfo_data_tools.materialise.frames.facet_collapse`), which
    keeps one row per date of facets sharing a unit, method and provenance; facets of
    different methods add. Coverage records counts by year and no dates, so facets of one
    identity count a tuple's year once, at the larger of their counts there, which is
    exact, since every facet in the index is annual and dates a year once."""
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


def without(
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


def series_dates(series: PlanSeries, years: PlanYears) -> ServedDates | None:
    """The first and last dates of the points `series` serves under `years`, or None when
    its group states none. Under `latest` that is its group's latest period alone
    (`PlanSeries.latest_period`), which a served group shares with its `StatVar` unless the
    `StatVar` elected its year (`PairPlan.series_dates`), and otherwise the dates its group's
    facets cover under `years` (`facet_dates`)."""
    if years == "latest":
        latest = series.latest_period
        return (latest, latest) if latest is not None else None
    return served_dates_hull(d for d in series.group_dates(years) if d is not None)


def bulk_populated(
    candidates: Mapping[str, RoleBulkCandidate], *, members: Sequence[str]
) -> frozenset[str]:
    """The `members` a candidate of a bulk read has pairs for (`populated_members`)."""
    return frozenset(
        sv for sv in members if is_populated(c for c in candidates.values() if sv in c.by_sv)
    )


def pair_populated(
    series: Iterable[PlanSeries], probes: Mapping[str, MemberProbe]
) -> frozenset[str]:
    """The members whose probe or observation group has a candidate with a facet ID
    (`populated_members`)."""
    return frozenset(
        sv for sv, probe in probes.items() if is_populated(probe.candidates)
    ) | frozenset(s.stat_var for s in series if is_populated(s.candidates))


def plan_declared_defaults(
    declared: DeclaredPolicies, members: Iterable[str]
) -> dict[str, FacetDefaultPolicy]:
    """The default every one of `members` declares on each facet axis (`declared`), by axis.
    An axis some member declares nothing on, or on which members declare different defaults,
    is absent and the deployment ranking chooses it. A plan passes its populated members
    (`populated_members`), as a mint's group agrees over its populated members
    (`dfo_data_tools.materialise.facets.group_facets._group_declared_policies`)."""
    members = list(members)
    defaults: dict[str, FacetDefaultPolicy] = {}
    for axis in FACET_AXES:
        policies = {declared.get(sv, {}).get(axis) for sv in members}
        if len(policies) == 1 and (policy := policies.pop()) is not None:
            defaults[axis] = policy
    return defaults


def _as_datasets(facets: tuple[Facet, ...]) -> tuple[Facet, ...]:
    """`facets` as a mint reads them (`dfo_data_tools.materialise.facets.candidates.read_as_datasets`): `facets` itself
    when no facet is a declared dataset's member."""
    read = read_as_datasets(facets)
    return facets if all(a is b for a, b in zip(read, facets, strict=True)) else tuple(read)


def series_as_datasets(series: PlanSeries) -> PlanSeries:
    """`series` with its candidates and group read as a mint reads them (`_as_datasets`)."""
    candidates, group = _as_datasets(series.candidates), _as_datasets(series.group)
    if candidates is series.candidates and group is series.group:
        return series
    return replace(series, candidates=candidates, group=group)


def probe_as_datasets(probe: MemberProbe) -> MemberProbe:
    """`probe` with its candidates read as a mint reads them (`_as_datasets`)."""
    candidates = _as_datasets(probe.candidates)
    return probe if candidates is probe.candidates else replace(probe, candidates=candidates)
