from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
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
from dfo_data_tools.platform.vocabulary.window import dates_within as dates_within
from dfo_data_tools.platform.vocabulary.window import leading_year as year_of

if TYPE_CHECKING:
    from dfo_apis.search.retrieval.clients.sdmx import RoleFacetCandidate, RoleTuple
    from dfo_apis.search.retrieval.plans.facet_policy import DeclaredPolicies
    from dfo_data_tools.datacommons.graph.wire.facets import FacetDefaultPolicy
    from dfo_data_tools.indexes.series_coverage.coverage_types import BoundRoles
    from dfo_data_tools.indexes.series_coverage.coverage_types import Role as CoverageRole


type PlanYears = CoverageYears
"""A year range, `"latest"`, or None for every date."""


type YearBounds = tuple[int | None, int | None]

type _WindowKey = tuple[YearBounds, frozenset[HeldKind], CutBasis]

type Admits = Callable[[str, Facet | RoleFacetCandidate], bool]

type Omission = tuple[str, str, str]
"""`(stat_var, graph role, entity)` rows a currency conversion leaves out, as no single currency
names the entity.
"""


type Omissions = frozenset[Omission]


type DeclaredDefaults = Mapping[str, FacetDefaultPolicy]
"""The default each facet axis declares in the graph for every populated member."""


def omitted_by_role(omitted: Omissions, stat_var: str) -> dict[str, frozenset[str]]:
    by_role: dict[str, set[str]] = {}
    for sv, role, entity in omitted:
        if sv == stat_var:
            by_role.setdefault(role, set()).add(entity)
    return {role: frozenset(entities) for role, entities in by_role.items()}


def plan_window(years: PlanYears) -> RequestedWindow:
    if years is None:
        return RequestedWindow(kind="all")
    if years == "latest":
        return RequestedWindow(kind="latest")
    return RequestedWindow(
        kind="range", start_year=years.start_year, end_year=years.end_year, include=years.opt_in
    )


_NO_OPT_IN: frozenset[HeldKind] = frozenset()


def opt_in(years: PlanYears) -> frozenset[HeldKind]:
    """The excluded years a read of `years` serves. Search never opts in for `latest` or every date.
    The empty set is shared because each cached count stores it.
    """
    return (years.opt_in if isinstance(years, TimeWindow) else None) or _NO_OPT_IN


def _window_key(years: PlanYears) -> _WindowKey:
    bounds = (years.start_year, years.end_year) if isinstance(years, TimeWindow) else (None, None)
    return bounds, opt_in(years), cut_basis()


@dataclass(frozen=True)
class PlanRoles:
    """A role-bearing read's bound roles. `family` includes the variables with no point in its
    years.
    """

    bound: BoundRoles
    role_names: Mapping[CoverageRole, str]
    family: tuple[str, ...] = field(default=(), compare=False)


@dataclass(frozen=True)
class PlanSeries:
    """One preview observation group. `group` has the facets to dispatch, empty if none match.

    `rows` are the recipient and provider pairs counted for headline coverage, None for a standard
    read.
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
        return self.stat_var, "|".join(dcid for _role, dcid in self.role_tuple)

    @property
    def group_ids(self) -> frozenset[str]:
        return frozenset(f.facet_id for f in self.group if f.facet_id is not None)

    @property
    def latest_period(self) -> str | None:
        """The period the group serves under `latest`: a mint omits rows after a partial mark."""
        return latest_period(
            dates[1]
            for f in self.group
            if (dates := kept_dates(f, (f.earliest_date, f.latest_date))) is not None
        )

    def point_dates(self, read: TimeWindow | None) -> tuple[str, ...]:
        """The distinct dates this group serves within `read` after partial marks, cached by window
        and cut catalogue.
        """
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
        """Each group facet's first and last dates under `years`, cached by window and cut
        catalogue.
        """
        key = _window_key(years)
        if (dates := self._group_dates.get(key)) is None:
            dates = self._group_dates[key] = tuple(facet_dates(f, years) for f in self.group)
        return dates

    def has_points(self, years: PlanYears) -> bool:
        return any(dates is not None for dates in self.group_dates(years))

    @property
    def unservable(self) -> bool:
        """Whether no candidate has a facet id, which every read needs to dispatch."""
        return any(f.obs_count > 0 for f in self.candidates) and not any(
            f.facet_id is not None for f in self.candidates
        )


def has_points(facets: Sequence[Facet], years: PlanYears) -> bool:
    """Whether any facet has a point in `years`, by the election's window rule."""
    return any(facet_dates(f, years) is not None for f in facets)


def kept_dates(
    facet: Facet | RoleFacetCandidate,
    dates: ServedDates,
    *,
    include: frozenset[str] = frozenset(),
) -> ServedDates | None:
    """The part of `dates` left after the source's partial mark, unless `include` opts into it; None
    when nothing is left.

    A cut span ends at the preceding period at the date's grain. A date the rule cannot read is
    kept.
    """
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
    """`dates` filtered by the source's partial mark as the mint filters rows. An unreadable date is
    kept, and no dates need no catalogue.
    """
    dates = tuple(dates)
    if not dates:
        return []
    cut = facet_cut(source=provenance_axis(facet), method=facet.measurement_method, include=include)
    return [d for d in dates if cut(d) == d]


type ServedDates = tuple[str | None, str | None]


def served_dates_hull(spans: Iterable[ServedDates]) -> ServedDates | None:
    spans = list(spans)
    firsts = [first for first, _last in spans if first]
    lasts = [last for _first, last in spans if last]
    if not firsts and not lasts:
        return None
    return min(firsts, default=None), max(lasts, default=None)


def facet_dates(facet: Facet, years: PlanYears) -> ServedDates | None:
    """The dates of `facet` within `years`, or None with no point there. A range without complete
    dates clips the facet's span to it.
    """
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


def _scope_group(
    series: Sequence[PlanSeries],
    *,
    members: Sequence[str],
    years: PlanYears,
    declared_defaults: DeclaredDefaults,
) -> tuple[tuple[str, ...], frozenset[str]]:
    """The facets a scope read serves at every place, and the selection a mint of the answer's Spec
    serves.
    """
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
    """Each member's election input, merged across every named place. A single place reads the
    variable's whole breadth if a tie needs it.
    """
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
    """The shared election's facets in dispatch order, each member's selection and the populated
    members left out, elected as a mint of the Spec elects.

    Under `national_currency` no one unit is selected, since each place has only its currency.
    """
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
    """Each observation group with the facets to dispatch, the scope facet, the selections and the
    unserved members.
    """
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
    position = {facet_id: index for index, facet_id in enumerate(group)}
    return tuple(
        sorted(
            (f for f in candidates if f.facet_id in position),
            key=lambda f: position[f.facet_id or ""],
        )
    )


def holds_year(series: PlanSeries, year: int) -> bool:
    return series.has_points(TimeWindow(start_year=year, end_year=year))


@dataclass(frozen=True)
class ServedYears:
    """How `read_in_years` narrowed a plan.

    Elections keep reading `elected_under`, because a composite mint elects under the component's
    window and cuts to the served years afterwards.
    """

    years: frozenset[int]
    elected_under: PlanYears

    @property
    def span(self) -> TimeWindow:
        """The closed span of `years`, keeping the window's opt-in."""
        return TimeWindow(
            start_year=min(self.years),
            end_year=max(self.years),
            include=sorted(opt_in(self.elected_under)) or None,
        )


class RoleElection(NamedTuple):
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
    """The election a bulk read of `members` serves, under the defaults its populated members
    declare.

    One member elects its method too, as a mint of one `StatVar` does.
    """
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
    """`tuple_counts` across facets a mint collapses to one row per date.

    Counting the larger of two facets' counts per year is exact only because every indexed facet is
    annual.
    """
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
    """The dates of the points `series` serves under `years`; under `latest`, its latest period
    alone.
    """
    if years == "latest":
        latest = series.latest_period
        return (latest, latest) if latest is not None else None
    return served_dates_hull(d for d in series.group_dates(years) if d is not None)


def bulk_populated(
    candidates: Mapping[str, RoleBulkCandidate], *, members: Sequence[str]
) -> frozenset[str]:
    return frozenset(
        sv for sv in members if is_populated(c for c in candidates.values() if sv in c.by_sv)
    )


def pair_populated(
    series: Iterable[PlanSeries], probes: Mapping[str, MemberProbe]
) -> frozenset[str]:
    return frozenset(
        sv for sv, probe in probes.items() if is_populated(probe.candidates)
    ) | frozenset(s.stat_var for s in series if is_populated(s.candidates))


def plan_declared_defaults(
    declared: DeclaredPolicies, members: Iterable[str]
) -> dict[str, FacetDefaultPolicy]:
    """The default every one of `members` declares on each facet axis.

    An axis with a missing or differing declaration is absent. Pass populated members only, as a
    mint's group does.
    """
    members = list(members)
    defaults: dict[str, FacetDefaultPolicy] = {}
    for axis in FACET_AXES:
        policies = {declared.get(sv, {}).get(axis) for sv in members}
        if len(policies) == 1 and (policy := policies.pop()) is not None:
            defaults[axis] = policy
    return defaults


def _as_datasets(facets: tuple[Facet, ...]) -> tuple[Facet, ...]:
    read = read_as_datasets(facets)
    return facets if all(a is b for a, b in zip(read, facets, strict=True)) else tuple(read)


def series_as_datasets(series: PlanSeries) -> PlanSeries:
    candidates, group = _as_datasets(series.candidates), _as_datasets(series.group)
    if candidates is series.candidates and group is series.group:
        return series
    return replace(series, candidates=candidates, group=group)


def probe_as_datasets(probe: MemberProbe) -> MemberProbe:
    candidates = _as_datasets(probe.candidates)
    return probe if candidates is probe.candidates else replace(probe, candidates=candidates)
