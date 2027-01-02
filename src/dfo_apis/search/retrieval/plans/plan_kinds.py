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
"""The one year a `latest` read serves, by member; empty when no year is elected."""


def _elected_years(plan: ReadPlan) -> Mapping[str, int] | None:
    if plan.elect is None or plan.years != "latest":
        return None
    return plan.elect(plan)


def names_places(places: Collection[str], *, share_latest_year: bool) -> bool:
    """Whether a `/v2` answer names `places`, so its `latest` read serves the year they share, as a
    dataset build does.
    """
    return 1 < len(set(places)) <= MAX_NAMED and share_latest_year


def _shared_years(plan: ReadPlan) -> Mapping[str, int]:
    shared = shared_year(plan)
    return {} if shared is None else dict.fromkeys(plan.members, shared.year)


def shared_year(plan: ReadPlan | None) -> SharedYear | None:
    """The latest year the places of `plan` share, None for a plan that elects its year another way."""
    if not isinstance(plan, PairPlan) or plan.elect is not _shared_years or plan.years != "latest":
        return None
    return shared_latest_year({(s.stat_var, s.key[1]): s.group for s in plan.series})


def _election_years(plan: ReadPlan) -> PlanYears:
    return plan.years if plan.served_years is None else plan.served_years.elected_under


@dataclass(frozen=True)
class PairPlan:
    """A preview plan of candidate observation groups and their elected facets.

    `held` keeps groups with a point under `years`; `served` is the subset dispatched. Plans derived
    from this one reuse `elect`, and every election runs under `declared`. `probes` merge each
    member's candidates across every named place and role tuple. `served_years` is set only by
    `read_in_years`. A plan whose dispatch changes drops `held_runs` until it is stated again.
    `_held` and `_served` are keyed by cut catalogue: one plan is read under several source scopes.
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
        return plan_declared_defaults(self.declared, populated_members(self))

    @property
    def election_years(self) -> PlanYears:
        return _election_years(self)

    @property
    def held(self) -> tuple[PlanSeries, ...]:
        """The groups with a point under `years`, before a `latest` reduction."""
        basis = cut_basis()
        if (held := self._held.get(basis)) is None:
            held = tuple(s for s in self.series if s.has_points(self.years))
            self._held[basis] = held
        return held

    @cached_property
    def elected_years(self) -> Mapping[str, int] | None:
        """The elected year of each member for a `latest` read, empty when none is elected. None for
        a plan with no election to run.
        """
        return _elected_years(self)

    def elected_year(self, sv: str) -> int | None:
        if self.years != "latest":
            return None
        return (self.elected_years or {}).get(sv)

    @property
    def served(self) -> tuple[PlanSeries, ...]:
        """The groups the preview dispatches. Under `latest`, those with a point in their member's
        elected year, or else those reaching the newest period.
        """
        held = self.held
        if self.years != "latest":
            return held
        basis = cut_basis()
        if (served := self._served.get(basis)) is None:
            served = self._served[basis] = self._reduced(held)
        return served

    def _reduced(self, held: tuple[PlanSeries, ...]) -> tuple[PlanSeries, ...]:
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
        """The first and last dates this plan serves for `series`."""
        year = self.elected_year(series.stat_var)
        if year is not None:
            return str(year), str(year)
        return series_dates(series, self.years)

    def years_read(self, series: PlanSeries, years: PlanYears) -> PlanYears:
        year = self.elected_year(series.stat_var) if years == "latest" else None
        return years if year is None else TimeWindow(start_year=year, end_year=year)

    @property
    def unservable(self) -> tuple[PlanSeries, ...]:
        """Groups with points in `years` that no facet can dispatch. A scope read has none by
        design.
        """
        if self.scope:
            return ()
        return tuple(
            s for s in self.series if s.unservable and has_points(s.candidates, self.years)
        )

    @property
    def uncovered(self) -> tuple[PlanSeries, ...]:
        """Groups with points in `years` only outside their member's elected facets. Scope reads
        omit them.
        """
        if self.scope:
            return ()
        return tuple(
            s
            for s in self.series
            if not s.unservable
            and not s.has_points(self.years)
            and has_points(s.candidates, self.years)
        )

    def omitting(self, omitted: Omissions) -> PairPlan:
        """Drop groups binding an omitted entity, keeping the facet election: a read elects over the
        member's whole probe before it leaves rows out.
        """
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
        """This plan under a request's facet filter, elected again from the admitted candidates."""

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
        """The plan of a read of `members` alone, elected again without the others.

        Reads no graph: a tie needing an unread whole-variable breadth raises
        `VariableBreadthUnreadError` and notes no degraded read.
        """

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
        return self.windowed(None)

    def windowed(self, years: PlanYears) -> PairPlan:
        """Re-elect from the same observation groups and probes under `years`."""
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
        return replace(self, left_out=self.left_out | frozenset(members))


@dataclass(frozen=True)
class BulkPlan:
    """A bulk role read: one group's facets across every pair of `members`.

    `facet_id` leads the election over `candidates`. The read dispatches each member's `selected`
    facets and the `continuing` ones, as a mint of the answer's Spec does. `read_years` is None for
    `latest` and dateless reads, and for a range too long to list. Under `latest` every member
    serves one year. `omitted` rows are already excluded from the candidates' pairs. A plan narrowed
    by `read_in_years` still ranks and continues over the window it elected under.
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
        return plan_declared_defaults(self.declared, populated_members(self))

    @property
    def election_years(self) -> PlanYears:
        return _election_years(self)

    def leaving_out(self, members: Collection[str]) -> BulkPlan:
        return replace(self, left_out=self.left_out | frozenset(members))

    @cached_property
    def elected_years(self) -> Mapping[str, int] | None:
        """The elected year of each member for a `latest` read, empty when none is elected. None for
        a plan with no election to run.
        """
        return _elected_years(self)

    @property
    def elected(self) -> RoleBulkCandidate | None:
        return self.candidates.get(self.facet_id) if self.facet_id is not None else None

    @property
    def served_facet_ids(self) -> tuple[str, ...]:
        """Every facet id selected at some member, the lead first."""
        return tuple(
            dict.fromkeys(facet_id for sv in self.members for facet_id in self.selected.get(sv, ()))
        )

    @property
    def served_facets(self) -> tuple[RoleBulkCandidate, ...]:
        """The served facets with data in the years of a member that selects them."""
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
        return [
            c
            for facet_id in self.selected.get(sv, ())
            if (candidate := self.candidates.get(facet_id)) is not None
            for c in candidate.by_sv.get(sv, ())
        ]

    @property
    def served_members(self) -> tuple[str, ...]:
        """Members with pairs under a selected facet. A per-`StatVar` filter can drop one while the
        group stays elected, so every count takes members from here.
        """
        return tuple(sv for sv in self.members if self.selected_candidates(sv))

    def member_year(self, sv: str) -> int | None:
        """The year a `latest` read serves `sv`: the elected year, else that of the newest period
        across the read after partial marks.

        None when the selected facets have no dated pair for this member.
        """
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
        return year_of(
            latest_period(
                dates[1]
                for member in self.served_members
                for c in self.selected_candidates(member)
                if (dates := kept_dates(c, (None, c.latest_date))) is not None
            )
        )

    def member_years(self, sv: str) -> YearBounds:
        """The years the read serves `sv` in."""
        if self.years == "latest":
            year = self.member_year(sv)
            return year, year
        if isinstance(self.years, TimeWindow):
            return self.years.start_year, self.years.end_year
        return None, None

    def election_bounds(self, sv: str) -> YearBounds:
        """The years an election among `sv`'s facets reads: after `read_in_years`, still the window
        the plan elected under, as a composite mint ranks.
        """
        years = self.election_years
        if self.served_years is None or years == "latest":
            return self.member_years(sv)
        if isinstance(years, TimeWindow):
            return years.start_year, years.end_year
        return None, None

    def served_candidates(self, sv: str) -> list[RoleFacetCandidate]:
        """The candidates the read dispatches for `sv`: selected, then continuing."""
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
        """Each served member's dispatched pairs with its years.

        A pair shared by two facets is yielded under each, so a count across them must use
        `counted_pairs`.
        """
        for sv in self.served_members:
            years = self.member_years(sv)
            for candidate in self.served_candidates(sv):
                yield sv, candidate, years

    @cached_property
    def pair_members(self) -> frozenset[str]:
        members: set[str] = set()
        for _sv, c, (first, last) in self.member_pairs():
            members |= c.pairs.members_with_data(first_year=first, last_year=last)
        return frozenset(members)

    @property
    def merges(self) -> bool:
        """Whether a member reads several facets, so its pairs must be counted once across them."""
        return bool(self.continuing) or any(len(ids) > 1 for ids in self.selected.values())

    @cached_property
    def elected_pairs(self) -> Mapping[str, Mapping[RoleTuple, int]]:
        """Observations per role tuple of each served member under its selected facets. Empty with
        no election.
        """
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
        """Observations per role tuple the read serves, counted once across facets."""
        return self.continued_pairs if self.continuing else self.elected_pairs

    def selected_ends(self, sv: str, bounds: YearBounds | None = None) -> Mapping[RoleTuple, int]:
        """The last year each role tuple of `sv` has in the selected facets, after partial marks.

        A continuation serves the tuple only after that year, as the mint's `continuation_mask`
        does.
        """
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
        """The years of `counted` that a read of the election window keeps after partial marks."""
        years = sorted({year for _role_tuple, by_year in counted for year, _n in by_year})
        kept = kept_points(
            candidate, (str(year) for year in years), include=opt_in(self.election_years)
        )
        return frozenset(int(year) for year in kept)

    def continued_years(
        self, sv: str, years: YearBounds | None = None
    ) -> Iterator[tuple[str, RoleTuple, tuple[tuple[int, int], ...]]]:
        """The continuation's observations by year for each role tuple of `sv`: only years after the
        selected facets end, after partial marks.

        A given `years` applies before the continuation cut, otherwise the election years do.
        """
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
        """`elected_pairs` plus what the continuing facets add after them. Empty without
        `continuing`.
        """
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
        """The number of role tuples with served data, which is the bulk read's truncation baseline."""
        if self.merges:
            return sum(len(counts) for counts in self.counted_pairs.values())
        return sum(
            c.pairs.n_with_data(first_year=first, last_year=last)
            for _sv, c, (first, last) in self.member_pairs()
        )

    @property
    def observation_count(self) -> int:
        """The observations the read serves. A year with data counts as one because the graph
        release refuses non-annual facets and two observations in a year.
        """
        if self.merges:
            return sum(sum(counts.values()) for counts in self.counted_pairs.values())
        return sum(
            c.pairs.n_obs(first_year=first, last_year=last)
            for _sv, c, (first, last) in self.member_pairs()
        )

    @property
    def max_pair_observations(self) -> int:
        """The most observations the read serves at one role tuple."""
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
        """This plan under a request's facet filter, as a plan built from the admitted candidates
        would be.
        """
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
        """This plan read over a bounded range inside its years, electing again there."""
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
        """This plan without the pairs binding an omitted entity, keeping the elected facet and its
        continuation.

        `omitted_served` gains the members that had an omitted pair in the years they serve.
        """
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
    """The members a mint counts as populated."""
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
    """Build a pair plan, electing each member's facets under `years`.

    A role-bearing plan must pass the mint's coverage probe as `probes`, since its groups include
    only role tuples with a point in the years.
    """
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
