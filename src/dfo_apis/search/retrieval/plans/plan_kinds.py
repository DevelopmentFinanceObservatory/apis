from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import TYPE_CHECKING

from dfo_analysis_engine.run.anchor import MAX_NAMED, SharedYear
from dfo_apis.search.models.terms.grammar import TimeWindow
from dfo_apis.search.retrieval.plans.facet_election import RoleBulkCandidate
from dfo_apis.search.retrieval.plans.plan_series import (
    Admits,
    DeclaredDefaults,
    Omissions,
    PlanRoles,
    PlanSeries,
    PlanYears,
    ServedDates,
    ServedYears,
    YearBounds,
    bulk_populated,
    collapsed_counts,
    elect_groups,
    has_points,
    holds_year,
    kept_dates,
    kept_points,
    omitted_by_role,
    opt_in,
    pair_populated,
    plan_declared_defaults,
    probe_as_datasets,
    role_election,
    series_as_datasets,
    series_dates,
    series_probes,
    tuple_counts,
    without,
    year_of,
)
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.indexes.source_facts.served_periods import CutBasis, cut_basis
from dfo_data_tools.materialise.facets.candidates import (
    MemberProbe,
    NationalCurrency,
    PendingBreadth,
    shared_latest_year,
)
from dfo_data_tools.materialise.vocabulary.window import latest_period

if TYPE_CHECKING:
    from dfo_apis.search.retrieval.clients.sdmx import RoleFacetCandidate, RoleTuple
    from dfo_apis.search.retrieval.plans.facet_policy import DeclaredPolicies
    from dfo_data_tools.materialise.facets.held_runs import HeldRun


type Election = Callable[[ReadPlan], Mapping[str, int]]
"""The one year a `latest` read of a role-bearing plan serves every member, counted over the
pooled rows that plan holds before any reduction (`retrieval.coverage.plan_election`), keyed
by member. Every member maps to that year, and the mapping is empty when no year is elected,
where the read serves the newest period across its members."""


def _elected_years(plan: ReadPlan) -> Mapping[str, int] | None:
    """The year each member of `plan` elects for a `latest` read (`plan.elect`), or None
    for a plan with no election or reading a range or every date, which no election
    dates."""
    if plan.elect is None or plan.years != "latest":
        return None
    return plan.elect(plan)


def names_places(places: Collection[str], *, share_latest_year: bool) -> bool:
    """Whether a `/v2` answer names `places`, 2 to `MAX_NAMED` of them, so that its `latest` read
    serves the year they share, as a build of its dataset does
    (`datasets.serving.builds.engine_query.sharing_years`)."""
    return 1 < len(set(places)) <= MAX_NAMED and share_latest_year


def _shared_years(plan: ReadPlan) -> Mapping[str, int]:
    """The year the places of a standard `plan` share, keyed by member, empty where they share
    none."""
    shared = shared_year(plan)
    return {} if shared is None else dict.fromkeys(plan.members, shared.year)


def shared_year(plan: ReadPlan | None) -> SharedYear | None:
    """The latest year the places of `plan` share
    (`dfo_data_tools.materialise.facets.candidates.shared_latest_year`), `None` for a plan that
    elects its year another way."""
    if not isinstance(plan, PairPlan) or plan.elect is not _shared_years or plan.years != "latest":
        return None
    return shared_latest_year({(s.stat_var, s.key[1]): s.group for s in plan.series})


def _election_years(plan: ReadPlan) -> PlanYears:
    """The years every election of `plan` reads: those it elected under before
    `read_in_years` narrowed it (`ServedYears.elected_under`), else the plan's window."""
    return plan.years if plan.served_years is None else plan.served_years.elected_under


@dataclass(frozen=True)
class PairPlan:
    """A preview plan with every candidate observation group and its elected facets.

    `held` keeps groups whose elected facets contain a point under `years`. `served` is
    the subset the preview dispatches. Under `latest`, use each member's elected year
    (`elected_years`). For groups without an elected year, use the newest period across those groups.
    Other windows dispatch all groups in `held`. `elect` is the election a
    role-bearing plan was built with, which every plan derived from it uses for its
    rows. A scope-defaulted read (`scope`) uses `scope_facet_id` as its lead at every place
    and can dispatch continuing facets.
    `selections` has each member's facet ids a mint of the answer's Spec serves before any
    continuation: those matching the one group's selections at its cadence, absent for a
    member the group does not serve. An observation group can dispatch any of them.
    `unserved` has the populated members the one group leaves out, in
    member order (`GroupElection.unserved`), and `left_out` the members a unit decision
    leaves out (`leaving_out`), whose candidates the filter then removed: both serve nothing,
    and the answer names them (`unserved_members`). `index_sourced` marks an index-resolved
    family, whose group of several members agrees on provenance and unit alone
    (`in_elected_datasets`), and `declared` the defaults each member declares in the graph,
    under which every election of the plan runs (`declared_defaults`). `roles` is set for a role-bearing read. `probes` has each
    member's election input (`plan_pairs`): its candidates merged across every place and
    role tuple the answer names, and the number of groups with data at each facet. A unit decision
    reads the same probes. `places`
    are the places a standard read was asked for, with or without an observation group
    (`unserved_entities`). A role-bearing read was asked for the entities `roles` binds.
    `omitted` lists conversion omissions (`omitting`). Exclude observation groups that bind
    those members and roles. `served_years` is set on a plan `read_in_years` narrowed. `years` is then
    the span of the years it serves, and each read elects within its group under the
    window the plan elected under (`election_years`). `request_filtered` marks a plan a
    request's facet filter or conversion period narrowed (`facets.filter_answer`,
    `convertibility.over_conversion_period`), whose election read inputs its identity does
    not state. Every plan derived from it keeps the mark. A trailing answer's window is its
    identity, so `windowed` alone leaves it unmarked. `held_runs` has the runs of
    excluded years represented by the plan's sources, read once by the answer that states the plan
    (`facets.plan_answer`); a plan whose dispatch changes (`narrowed`, `windowed`,
    `omitting`, `read_in_years`) has none until it is stated again.
    `_held` and `_served` have the groups `held` and `served` found, by the catalogue their
    points were cut under (`served_periods.cut_basis`). One plan is read under several source
    scopes: a part elects and previews under its own, and a preview launched once the part has
    returned reads the same plan under the request's (`enrichment._launch_trailing_tasks`). A
    plan the part memo stores answers later requests too, all of the catalogue build and code
    index its key fixes (`response_cache_keys.part_memo_key`).
    """

    share_latest_year: bool = field(kw_only=True)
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
    _held: dict[CutBasis, tuple[PlanSeries, ...]] = field(
        default_factory=dict, init=False, compare=False, repr=False
    )
    _served: dict[CutBasis, tuple[PlanSeries, ...]] = field(
        default_factory=dict, init=False, compare=False, repr=False
    )

    @property
    def declared_defaults(self) -> DeclaredDefaults:
        """The defaults every populated member declares (`plan_declared_defaults`), which
        the plan's groups serve where they apply."""
        return plan_declared_defaults(self.declared, populated_members(self))

    @property
    def election_years(self) -> PlanYears:
        """The years an election of this plan reads (`_election_years`)."""
        return _election_years(self)

    @property
    def held(self) -> tuple[PlanSeries, ...]:
        """The groups whose elected facets have a point under `years`, before a `latest`
        window reduces them, walked once per catalogue."""
        basis = cut_basis()
        if (held := self._held.get(basis)) is None:
            held = tuple(s for s in self.series if has_points(s.group, self.years))
            self._held[basis] = held
        return held

    @cached_property
    def elected_years(self) -> Mapping[str, int] | None:
        """The one year a `latest` read of this plan serves, keyed by member, counted once
        over all groups of each member minus omissions (`elect`). Empty when
        no year is elected, and the read serves the newest period across its members. None
        for a plan that is not role-bearing, has no election or reads a range or every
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
        """The observation groups dispatched by the preview. For `latest`, include each
        group with a point in its member's elected year (`elected_years`, `holds_year`).
        Among groups without an elected year, keep those that reach the newest period
        (`PlanSeries.latest_period`), or all of them if no newest date is known. Other
        windows dispatch all groups with data in the requested years (`held`). Reduced once
        per catalogue."""
        held = self.held
        if self.years != "latest":
            return held
        basis = cut_basis()
        if (served := self._served.get(basis)) is None:
            served = self._served[basis] = self._reduced(held)
        return served

    def _reduced(self, held: tuple[PlanSeries, ...]) -> tuple[PlanSeries, ...]:
        """The groups of `held` a `latest` read dispatches (`served`)."""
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
        """The first and last dates this plan serves for `series`. Both bounds are the
        member's elected year if set. Otherwise use the dates within the plan's window."""
        year = self.elected_year(series.stat_var)
        if year is not None:
            return str(year), str(year)
        return series_dates(series, self.years)

    def years_read(self, series: PlanSeries, years: PlanYears) -> PlanYears:
        """The years of a read of `series` under `years`: under `latest` the member's elected year
        if set (`elected_year`)."""
        year = self.elected_year(series.stat_var) if years == "latest" else None
        return years if year is None else TimeWindow(start_year=year, end_year=year)

    @property
    def unservable(self) -> tuple[PlanSeries, ...]:
        """The observation groups with points in `years` that no facet can dispatch
        (`PlanSeries.unservable`). A scope read has none: a place lacking its one facet is
        outside the read by design."""
        if self.scope:
            return ()
        return tuple(
            s for s in self.series if s.unservable and has_points(s.candidates, self.years)
        )

    @property
    def uncovered(self) -> tuple[PlanSeries, ...]:
        """Groups with points in `years` only outside their member's elected facets.
        The answer names them without data. Scope reads omit them."""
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
        """Drop observation groups with a variable, role and entity tuple in `omitted`.
        Keep the facet election, as the read elects over the member's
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
        """This plan under a request's facet filter: each observation group and each member's probe
        keep the candidates `admits` accepts, and every group is elected again from them."""

        def kept(sv: str, candidates: Iterable[Facet]) -> tuple[Facet, ...]:
            return tuple(c for c in candidates if admits(sv, c))

        narrowed = plan_pairs(
            [replace(s, candidates=kept(s.stat_var, s.candidates)) for s in self.series],
            share_latest_year=self.share_latest_year,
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

    def over_members(self, members: Collection[str]) -> PairPlan:
        """The plan of a read of `members` alone, some of this plan's members: their observation
        groups and probes, elected again without the others'. A `latest` read then serves the
        newest period `members` reach, and any read the facet group that serves `members`
        best. Reads no graph: a tie that needs a whole-variable breadth no election has read
        raises `VariableBreadthUnreadError` and notes no degraded read."""

        def unread(probe: MemberProbe) -> MemberProbe:
            breadth = probe.variable_breadth
            if isinstance(breadth, PendingBreadth):
                return replace(probe, variable_breadth=breadth.known())
            return probe

        kept = plan_pairs(
            [s for s in self.series if s.stat_var in members],
            share_latest_year=self.share_latest_year,
            members=[sv for sv in self.members if sv in members],
            years=self.years,
            scope=self.scope,
            roles=self.roles,
            places=self.places,
            probes=(
                {sv: unread(probe) for sv, probe in self.probes.items() if sv in members}
                if self.probes
                else None
            ),
            index_sourced=self.index_sourced,
            declared=self.declared,
            elect=self.elect,
            national_currency=self.national_currency,
        )
        return replace(
            kept,
            omitted=self.omitted,
            left_out=self.left_out,
            request_filtered=self.request_filtered,
        )

    def every_date(self) -> PairPlan:
        """Re-elect the existing candidates and probes with the window removed."""
        return self.windowed(None)

    def windowed(self, years: PlanYears) -> PairPlan:
        """Re-elect from the same observation groups and probes under `years`. For a
        narrower window, this matches what the corresponding answer reads."""
        dated = plan_pairs(
            self.series,
            share_latest_year=self.share_latest_year,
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
    over them (`facet_election.select_role_candidate`), and `selected` has each served
    member's facet ids the group's selection serves, `facet_id` first where the member selects
    it (`facet_election.role_group_selection`): under `index_sourced` a member of several
    with the group's provenance and unit under another method's facet is also served,
    and one member serves its elected method alone (`role_election`). `continuing`
    has the facets continuing the lead past its last year
    (`facet_election.role_continuation`), which the read dispatches beside the selection, as
    a mint of the answer's Spec does (`role_election`). `unserved` has the populated
    members the group leaves out (`GroupElection.unserved`), as `PairPlan.unserved` does. `omitted` are the
    rows a conversion leaves out (`omitting`), whose pairs the candidates do not include,
    and `omitted_served` the members one of whose omitted rows falls in their years
    (`member_years`). Under `latest` every member serves the read's one year
    (`member_year`), as a mint of the answer's Spec reduces every member to one period. `elect` is the
    election the plan was built with, which every plan derived from it uses for its
    rows (`elected_years`). `index_sourced` marks an index-resolved family, whose members
    agree on provenance and unit alone (`in_elected_datasets`), and `declared` the defaults
    each member declares in the graph, under which the election runs, as
    `PairPlan.declared` does. `left_out` has the members
    a unit decision leaves out (`leaving_out`), as `PairPlan.left_out` does.
    `served_years` is set on a plan `read_in_years` narrowed: `years` is then the span of
    the years it serves and `read_years` those years alone, while the collapse ranks and
    the continuation's cut read the window the plan elected under (`election_bounds`).
    `request_filtered` marks a plan a request's facet filter or window narrowed, as
    `PairPlan.request_filtered` does, and `held_runs` lists the runs its sources return, as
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
        the election serves where members have them."""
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
        period across its members (`member_year`). None for a plan that has no election or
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
        """The candidates in `served_facet_ids` with a data-bearing pair in the years the
        read serves a member it is selected for (`member_years`): the facets the preview
        reads. Under `latest` a selected facet with no pair in its member's one year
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
        """The members the read serves: those with pairs under a facet the group's
        selection serves them (`selected_candidates`), in member order. A filter narrowing
        the plan per `StatVar` can drop a member while the group stays elected, so coverage,
        the headline and the bulk read all take their members here."""
        return tuple(sv for sv in self.members if self.selected_candidates(sv))

    def member_year(self, sv: str) -> int | None:
        """The year a `latest` read serves `sv`: its elected year (`elected_years`), or, if
        none was elected, the year of the newest period across the read
        (`dfo_data_tools.materialise.vocabulary.window.latest_period`). That period is based
        on the latest dates of every served pair after partial-mark filtering (`kept_dates`)
        and uses the facets selected for the member. Both values are read after omissions
        (`omitting`). Coverage records only years, so the plan fixes the year and the bulk
        read counts points within it by the same rule. Return None if the selected facets have
        no dated pair for this member."""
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
        """The year of the newest period in any served member's pairs, using the selected
        facets and partial-mark filtering applied by `member_year`."""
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
        (`election_years`), as a mint of a composite's component ranks over the component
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
        its pairs here. A pair shared by two facets is yielded under each, so a count
        across them reads `counted_pairs`."""
        for sv in self.served_members:
            years = self.member_years(sv)
            for candidate in self.served_candidates(sv):
                yield sv, candidate, years

    @cached_property
    def pair_members(self) -> frozenset[str]:
        """The members for which the pairs have data in their member's years under the facets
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
        it serves there: the points from one facet, or the points a mint keeps across several
        (`collapsed_counts`). Empty with no election."""
        counted: dict[str, Mapping[RoleTuple, int]] = {}
        for sv in self.served_members:
            candidates = self.selected_candidates(sv)
            years = self.member_years(sv)
            if len(self.selected.get(sv, ())) > 1:
                counted[sv] = collapsed_counts(candidates, *years)
            else:
                counted[sv] = tuple_counts(candidates, *years)
        return counted

    @property
    def counted_pairs(self) -> Mapping[str, Mapping[RoleTuple, int]]:
        """Each served member's role tuples with an observation the read serves in its
        years, each with the observations it serves there, counted once across the facets
        they read: `continued_pairs` with a continuation, else `elected_pairs`."""
        return self.continued_pairs if self.continuing else self.elected_pairs

    def selected_ends(self, sv: str, bounds: YearBounds | None = None) -> Mapping[RoleTuple, int]:
        """For each role tuple of `sv`, return the last year with a point in its selected
        facets (`selected_candidates`) within `bounds`, or within the election years by default
        (`election_bounds`). `_kept_years` applies the election window's partial-mark rules.
        A continuation serves the tuple only after that year (`dfo_data_tools.materialise.frames.columnar.continuation_mask`),
        matching the rows the mint retains after its partial-mark filter
        (`dfo_data_tools.materialise.frames.columnar.selected_mask`)."""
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
        """For each role tuple of `sv` not served by the selected facets, return the continuation
        facet id and its observations by year. Keep observations inside `years`, or the
        member's years (`member_years`) by default, after the tuple's last year in the selected
        facets (`selected_ends`) and after partial-mark filtering (`_kept_years`). This follows
        `dfo_data_tools.materialise.frames.columnar.continuation_mask`. When `years` is given, apply it before the
        mint's continuation mask. Otherwise use the election years. Coverage counts by year,
        so a continuation does not count a year already counted by the selected facets. Omit
        a tuple with no remaining years."""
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
        """Count one observation group per full role tuple with data in its member's
        years under the facets the read dispatches (`member_pairs`, or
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
        release refuses a facet whose period is not `P1Y` and a role-bearing observation group with
        two observations in a year (`dfo_data_tools.release.parts.platform.build_platform_parts`)."""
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
        """This plan read over `years`, a range with both bounds inside the plan's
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
        whose rows `omitted` leaves out of their `StatVar` (`RolePairs.excluding`). The facet
        and its continuation stay elected, as the read elects them before it leaves those
        rows out. A member whose omitted entity had a pair in its years under the facets the
        read dispatches (`served_candidates`, `member_years`) joins `omitted_served`; under
        `latest` a member's year is the one its remaining pairs elect, so an omission in
        another year confirms nothing there."""
        if not omitted:
            return self
        candidates: dict[str, RoleBulkCandidate] = {}
        for facet_id, candidate in self.candidates.items():
            by_sv = {
                sv: [without(c, omitted_by_role(omitted, sv)) for c in per_sv]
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


type ReadPlan = PairPlan | BulkPlan


def populated_members(plan: ReadPlan) -> frozenset[str]:
    """The members of `plan` a mint counts as populated (`dfo_data_tools.materialise.facets.group_facets.is_populated`):
    a pair plan's members whose probe or observation group has a candidate with a facet ID,
    a bulk plan's those a candidate has pairs for."""
    if isinstance(plan, BulkPlan):
        return bulk_populated(plan.candidates, members=plan.members)
    return pair_populated(plan.series, plan.probes)


def plan_pairs(
    series: Iterable[PlanSeries],
    *,
    share_latest_year: bool,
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
    """Build a pair plan of groups in `series`, electing each member's facets under `years`
    from `probes` or from the member's groups (`series_probes`). A plan
    asked for one place and no scope builds with each variable's whole breadth, read by
    `deadline` if a tie needs it. A role-bearing
    plan passes the coverage probe a mint reads (`dfo_data_tools.materialise.facets.candidates.coverage_probe`), since
    its groups include only the role tuples with a point in the years, and `elect`, the
    election of the year its `latest` read serves each member in. `index_sourced` marks an
    index-resolved family (`PairPlan.index_sourced`), and `declared` the defaults each
    member declares, those every populated member declares serving where a group contains them
    (`PairPlan.declared_defaults`). `national_currency` elects under a unit bound to each
    place's national currency (`PairPlan.national_currency`). Every candidate is read as a mint
    reads it (`dfo_data_tools.materialise.facets.candidates.read_as_datasets`) before any election, so the member
    provenances of a declared dataset elect as one table whatever dataset a member's family
    elects."""
    series = [series_as_datasets(s) for s in series]
    if probes is not None:
        probes = {sv: probe_as_datasets(probe) for sv, probe in probes.items()}
    if probes is None:
        probes = series_probes(
            series,
            places=() if scope else places,
            deadline=deadline,
        )
    declared_defaults = plan_declared_defaults(declared, pair_populated(series, probes))
    elected, facet_id, selections, unserved = elect_groups(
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
        share_latest_year=share_latest_year,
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
        elect=(
            _shared_years
            if roles is None
            and not scope
            and years == "latest"
            and names_places(places, share_latest_year=share_latest_year)
            else elect
        ),
        national_currency=national_currency,
    )
