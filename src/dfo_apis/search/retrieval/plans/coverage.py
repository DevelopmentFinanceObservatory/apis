"""Build an answer's coverage and headline from its read plan.

Both count and date what the preview serves over the whole population, never the part a preview
delivers.

A facet's `n_obs` counts its observations because the graph release refuses a facet whose period is
not `P1Y` and a role-bearing group with two observations in a year. Apart from the coverage index
lookups, nothing here does I/O.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import cache, partial
from typing import TYPE_CHECKING

from dfo_apis.search.models.spec.coverage import (
    BreadthDim,
    CoverageBare,
    CoverageBreadth,
    CoverageExact,
    Headline,
    HeadlineYear,
    MissingYear,
    PartiesByYear,
)
from dfo_apis.search.models.terms.grammar import (
    TimeWindow,
)
from dfo_apis.search.models.terms.identity import (
    IdentityBindingSet,
    IdentityBindingValue,
    IdentityFacetBinding,
    IdentityFacetValueAbsent,
    binding_admits_value,
)
from dfo_apis.search.retrieval.plans.elected_dataset import provenance_axis
from dfo_apis.search.retrieval.plans.plan_kinds import (
    BulkPlan,
    Election,
    PairPlan,
    ReadPlan,
)
from dfo_apis.search.retrieval.plans.plan_series import (
    PlanYears,
    opt_in,
    year_of,
)
from dfo_apis.search.retrieval.plans.read_plan import (
    dated_without_complete_dates,
    facets_served,
    series_points,
    served_dates,
    stat_vars_with_points,
)
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.views.party_kinds import party_counts, party_split
from dfo_data_tools.indexes.series_coverage.coverage_types import (
    COVERAGE_ROLE_AXES,
    SeriesSelection,
)
from dfo_data_tools.indexes.series_coverage.reads.latest import HEADLINE_YEARS
from dfo_data_tools.indexes.series_coverage.reads.series_years import KeptYears
from dfo_data_tools.indexes.series_coverage.schema import (
    DONOR_COLUMN,
    RECIPIENT_COLUMN,
    VARIABLE_COLUMN,
)

if TYPE_CHECKING:
    from dfo_apis.search.reading.words.dates import DateRequest
    from dfo_data_tools.indexes.series_coverage.coverage_types import BoundRoles
    from dfo_data_tools.indexes.series_coverage.coverage_types import Role as CoverageRole
    from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
    from dfo_data_tools.indexes.series_coverage.reads.latest import LatestRead
    from dfo_data_tools.platform.vocabulary.roles import RoleAxis

MEMBER_VARIABLES_LABEL = "variables"

type ServedRow = tuple[str, str, str | None, str | None]
"""A variable, facet id, recipient and donor; `None` matches any dcid on that role."""


@dataclass(frozen=True)
class CoverageForm:
    """The labels of an answer's coverage dimensions. `open_axis` is set for a discovered role scope
    and makes the coverage a breadth summary led by the members served.
    """

    facet_label: str = "sources"
    obs_label: str = "observations"
    counts_places: bool = False
    variables: bool = False
    open_axis: tuple[str, CoverageRole] | None = None


def citable_source_ids(facets: Sequence[Facet]) -> list[str]:
    """The distinct declared datasets (or plain provenances) of `facets`, in order."""
    return list(dict.fromkeys(provenance for f in facets if (provenance := provenance_axis(f))))


def stated_window(plan: ReadPlan) -> TimeWindow | None:
    """The years spanned by the dates `plan` serves, even where a range left its bounds open. A
    range that serves nothing states its years.
    """
    if plan.years is None:
        return None
    years = [
        year
        for dates in served_dates(plan).values()
        for date in dates
        if (year := year_of(date)) is not None
    ]
    if not years:
        if isinstance(plan.years, TimeWindow):
            return TimeWindow(start_year=plan.years.start_year, end_year=plan.years.end_year)
        return None
    return TimeWindow(start_year=min(years), end_year=max(years))


def scope_members(plan: ReadPlan, form: CoverageForm) -> list[str]:
    """The members of a defaulted scope that `plan` serves, totals included.

    Coverage's breadth dimension, the `role_scope_defaulted` warning and the role's
    `RoleAxisFact.member_count` count these without totals (`party_split`), so the three agree.
    """
    if isinstance(plan, BulkPlan):
        return sorted(plan.pair_members)
    if form.open_axis is not None:
        _label, role = form.open_axis
        index = 0 if role == "recipient" else 1
        return sorted(
            {member for s in plan.served if s.rows is not None and (member := s.rows[index])}
        )
    return list(dict.fromkeys(s.role_tuple[0][1] for s in plan.served))


def open_role_dim(
    label: str, members: Collection[str], *, role: CoverageRole, sv_dcids: Iterable[str]
) -> BreadthDim:
    """The breadth of an open `role`, its residual members counted apart, as the role's axis fact
    and warning count them.
    """
    index = get_index()
    split = party_split(
        members,
        axis=COVERAGE_ROLE_AXES[role],
        parties=index.parties,
        datasets=index.statvar_provenances(sv_dcids),
    )
    return BreadthDim(
        label=label, count=split.member_count, residual_count=split.residual_count or None
    )


def _variables_dim(count: int) -> BreadthDim:
    return BreadthDim(label=MEMBER_VARIABLES_LABEL, count=count)


def answer_coverage(
    plan: ReadPlan, form: CoverageForm
) -> CoverageExact | CoverageBreadth | CoverageBare:
    """The coverage of what `plan` serves.

    Where a served facet has incomplete dates in a range or `latest` window, the observation count
    is the largest single facet's lifetime count.
    """
    if isinstance(plan, BulkPlan):
        return _bulk_coverage(plan, form)
    return _pair_coverage(plan, form)


def _pair_coverage(
    plan: PairPlan, form: CoverageForm
) -> CoverageExact | CoverageBreadth | CoverageBare:
    if not any(s.candidates for s in plan.series):
        return CoverageBare(has_data=False)
    served = plan.served
    facets = facets_served(plan)
    read = plan.years if isinstance(plan.years, TimeWindow) else None
    window = stated_window(plan)
    facet_dim = BreadthDim(
        label=form.facet_label,
        count=(
            len(scope_members(plan, form))
            if form.counts_places
            else len(citable_source_ids(facets))
        ),
    )
    variables = [_variables_dim(len({s.stat_var for s in served}))] if form.variables else []

    if window is not None and dated_without_complete_dates(facets):
        return CoverageBreadth(
            kind="breadth",
            has_data=any(f.obs_count > 0 for f in facets),
            dimensions=[
                facet_dim,
                BreadthDim(
                    label=form.obs_label, count=max((f.obs_count for f in facets), default=0)
                ),
                *variables,
            ],
            window=window,
        )

    if plan.years == "latest" and window is not None:
        per_series = [1 for s in served if plan.series_dates(s) is not None]
    else:
        per_series = [series_points(s, read) for s in served]
    observation_count, obs_dim_count = sum(per_series), max(per_series, default=0)

    if form.open_axis is not None:
        label, role = form.open_axis
        return CoverageBreadth(
            has_data=bool(served),
            window=window,
            dimensions=[
                open_role_dim(
                    label,
                    scope_members(plan, form),
                    role=role,
                    sv_dcids={s.stat_var for s in served},
                ),
                facet_dim,
                *variables,
            ],
        )
    return CoverageExact(
        kind="exact",
        has_data=observation_count > 0,
        observation_count=observation_count,
        evidence="facet_metadata",
        dimensions=[facet_dim, BreadthDim(label=form.obs_label, count=obs_dim_count), *variables],
        window=window,
    )


def _bulk_coverage(plan: BulkPlan, form: CoverageForm) -> CoverageExact | CoverageBreadth:
    window = stated_window(plan)
    facet_dim = BreadthDim(
        label=form.facet_label, count=len(citable_source_ids(facets_served(plan)))
    )
    served_svs = {
        sv
        for sv, c, (first, last) in plan.member_pairs()
        if c.pairs.n_with_data(first_year=first, last_year=last)
    }
    variables = [_variables_dim(len(served_svs))] if form.variables else []
    if form.open_axis is not None:
        label, role = form.open_axis
        return CoverageBreadth(
            has_data=plan.population > 0,
            window=window,
            dimensions=[
                open_role_dim(label, scope_members(plan, form), role=role, sv_dcids=served_svs),
                facet_dim,
                *variables,
            ],
        )
    observation_count = plan.observation_count
    obs_dim_count = plan.max_pair_observations
    return CoverageExact(
        kind="exact",
        has_data=observation_count > 0,
        observation_count=observation_count,
        evidence="facet_metadata",
        dimensions=[facet_dim, BreadthDim(label=form.obs_label, count=obs_dim_count), *variables],
        window=window,
    )


def served_rows(plan: ReadPlan) -> frozenset[ServedRow]:
    """The elected facets of each served observation group, with `None` for an undeclared role."""
    if isinstance(plan, BulkPlan):
        return frozenset(
            (sv, c.facet_id, None, None)
            for sv in plan.served_members
            for c in plan.served_candidates(sv)
        )
    return frozenset(
        (s.stat_var, facet_id, *(s.rows or (None, None)))
        for s in plan.served
        for facet_id in s.group_ids
    )


def held_rows(plan: ReadPlan) -> frozenset[ServedRow]:
    """The coverage rows before the `latest` reduction."""
    if isinstance(plan, BulkPlan):
        return served_rows(plan)
    return frozenset(
        (s.stat_var, facet_id, *(s.rows or (None, None)))
        for s in plan.held
        for facet_id in s.group_ids
    )


def plan_election(coverage_index: CoverageIndex) -> Election:
    """The election a role-bearing plan is built with: one year for every member's `latest` read,
    over the rows before any reduction less conversion omissions.

    It must match what a mint of the answer's Spec elects (`family_latest_year`). The mapping is
    empty when no year is elected.
    """

    def elect(plan: ReadPlan) -> Mapping[str, int]:
        assert plan.roles is not None  # only a role-bearing plan has an election
        year = coverage_index.elected_family_year(
            selections=[
                SeriesSelection(
                    variables=plan.members,
                    bound=plan.roles.bound,
                    served=held_rows(plan),
                    excluded=coverage_exclusions(plan),
                )
            ],
            include=opt_in(plan.years),
        )
        return {} if year is None else dict.fromkeys(plan.members, year)

    return elect


def latest_election(plan: ReadPlan, years: PlanYears) -> Mapping[str, int] | None:
    """The year per member that a `latest` read elected under `years`. None for other windows, empty
    without an election.
    """
    return (plan.elected_years or {}) if years == "latest" else None


def counted_rows(plan: ReadPlan, elected: Mapping[str, int] | None) -> frozenset[ServedRow]:
    """The headline and download rows. Members in `elected` use `held_rows`, which the caller counts
    in their elected year.
    """
    served = served_rows(plan)
    if not elected:
        return served
    return frozenset(row for row in served if row[0] not in elected) | frozenset(
        row for row in held_rows(plan) if row[0] in elected
    )


def answer_headline(
    plan: ReadPlan,
    coverage_index: CoverageIndex,
    *,
    date_request: DateRequest | None,
    kept_years: KeptYears | None = None,
) -> Headline | None:
    """The headline of a role-bearing plan, or None for any other plan.

    Counts are clipped to the years the request names: a span counted back from now reads years
    before them (`dates.read_window`). Rows a conversion or `kept_years` leaves out do not count.
    """
    if plan.roles is None:
        return None
    window = plan.years if isinstance(plan.years, TimeWindow) else None
    first = window.start_year if window is not None else None
    last = window.end_year if window is not None else None
    asked = date_request.window if date_request is not None else None
    if asked is not None and asked.start_year is not None:
        first = asked.start_year if first is None else max(first, asked.start_year)
    if asked is not None and asked.end_year is not None:
        last = asked.end_year if last is None else min(last, asked.end_year)
    elected = latest_election(plan, plan.years)
    headline = headline_from_coverage_index(
        coverage_index,
        variables=plan.members,
        bound=plan.roles.bound,
        role_dcid_by_coverage_role=plan.roles.role_names,
        date_request=date_request,
        served=counted_rows(plan, elected),
        excluded=coverage_exclusions(plan),
        first_year=first,
        last_year=last,
        elected=elected,
        kept_years=kept_years,
    )
    if headline is None or elected is None:
        return headline
    return headline.model_copy(
        update={"missing_year": latest_missing_year(plan, coverage_index, year=headline.year)}
    )


def bound_facet_ids(
    facets: Mapping[str, IdentityFacetBinding] | None, coverage_index: CoverageIndex
) -> frozenset[str] | None:
    """The facet ids admitted by the unit and method bindings of `facets`, or None where neither is
    bound. A unit request converts and filters nothing.
    """
    bindings = {
        axis: binding
        for axis, binding in (facets or {}).items()
        if axis in ("unit", "measurementMethod")
        and isinstance(
            binding, IdentityBindingValue | IdentityBindingSet | IdentityFacetValueAbsent
        )
    }
    if not bindings:
        return None
    return frozenset(
        facet_id
        for facet_id, metadata in coverage_index.facet_metadata.items()
        if all(
            binding_admits_value(
                binding, metadata.unit if axis == "unit" else metadata.measurement_method
            )
            for axis, binding in bindings.items()
        )
    )


def neighbouring_parties(
    plan: ReadPlan,
    coverage_index: CoverageIndex,
    *,
    headline: Headline,
    facets: Mapping[str, IdentityFacetBinding] | None,
    kept_years: KeptYears | None,
) -> tuple[PartiesByYear, PartiesByYear]:
    """The parties a role-bearing `plan` counts in the three years ending at the headline's newest,
    and those the rest of the dataset has, which `stated_parties` compares.

    The rest is every other variable of the family and every unelected facet of an elected dataset,
    less those `facets` rule out. Where the rest is not known, only the headline's year is counted.
    """
    assert plan.roles is not None
    bound = plan.roles.bound
    family = tuple(dict.fromkeys((*plan.members, *plan.roles.family)))
    metadata = coverage_index.facet_metadata

    @cache
    def dataset(facet_id: str) -> str | None:
        facet = metadata.get(facet_id)
        return None if facet is None else provenance_axis(facet)

    def read(rows: Collection[tuple[str, str]], years: Sequence[int]) -> PartiesByYear:
        if not rows or not years:
            return {}
        found = coverage_index.year_parties(
            variables=sorted({sv for sv, _ in rows}),
            bound=bound,
            years=years,
            served=[(sv, facet_id, None, None) for sv, facet_id in rows],
            excluded=coverage_exclusions(plan),
            include=opt_in(plan.years),
            kept_years=kept_years,
        )
        return {
            year: {COVERAGE_ROLE_AXES[role]: held for role, held in parties.items()}
            for year, parties in found.items()
        }

    elected = {(sv, facet_id) for sv, facet_id, *_ in held_rows(plan)}
    if isinstance(plan.years, TimeWindow):
        with_points = stat_vars_with_points(plan)
        elected = {row for row in elected if row[0] in with_points}
    datasets = {dataset(facet_id) for _, facet_id in elected}
    if None in datasets or not all(map(coverage_index.covers, family)):
        return read(elected, [headline.year]), {}
    admitted = bound_facet_ids(facets, coverage_index)
    end = headline.recent_years[0].year
    years = range(end, end - HEADLINE_YEARS, -1)
    unelected = [
        (sv, facet_id)
        for sv in family
        for facet_id in coverage_index.facet_summary.facet_ids(sv)
        if (sv, facet_id) not in elected
        and dataset(facet_id) in datasets
        and (admitted is None or facet_id in admitted)
    ]
    return read(elected, years), read(unelected, [year for year in years if year != headline.year])


def stated_parties(
    counted: PartiesByYear,
    *,
    uncounted: PartiesByYear,
    unrated: Collection[int],
    datasets: Collection[str],
) -> dict[int, dict[RoleAxis, int]]:
    """Members per flow axis for each year of `counted` that can be stated.

    A year is omitted where the rest of the dataset (`uncounted`) has a member the count lacks,
    where a missing exchange rate refuses it (`unrated`), or where it has no party. A group total
    left out of the count is not a missing member.
    """
    parties = get_index().parties

    def lacks(axis: RoleAxis, held: frozenset[str], found: frozenset[str]) -> bool:
        if found <= held:
            return False
        split = partial(party_split, axis=axis, parties=parties, datasets=datasets)
        return split(held | found) != split(held)

    stated: dict[int, dict[RoleAxis, int]] = {}
    for year, held in counted.items():
        if year in unrated or any(
            lacks(axis, held.get(axis, frozenset()), found)
            for axis, found in uncounted.get(year, {}).items()
        ):
            continue
        if counts := party_counts(held, parties=parties, datasets=datasets):
            stated[year] = counts
    return stated


def latest_missing_year(
    plan: ReadPlan,
    coverage_index: CoverageIndex,
    *,
    year: int,
    latest_read: LatestRead | None = None,
) -> MissingYear | None:
    """The groups missing from a role-bearing `latest` read in `year`, dated by the index where the
    preview did not read them. None if no group is missing.
    """
    assert plan.roles is not None
    found = coverage_index.missing_at(
        selection=SeriesSelection(
            variables=plan.members,
            bound=plan.roles.bound,
            served=held_rows(plan),
            excluded=coverage_exclusions(plan),
        ),
        latest_read=latest_read,
        year=year,
    )
    if found is None:
        return None
    return MissingYear(series=found.series, start_year=found.start_year, end_year=found.end_year)


def latest_unread_at(
    plan: ReadPlan, coverage_index: CoverageIndex, *, year: int, latest_read: LatestRead
) -> list[tuple[str, str, str]]:
    """The keys the index dates in `year` that the preview did not read, less conversion omissions."""
    assert plan.roles is not None
    found = coverage_index.unread_at(
        selection=SeriesSelection(
            variables=plan.members,
            bound=plan.roles.bound,
            served=held_rows(plan),
            excluded=coverage_exclusions(plan),
        ),
        latest_read=latest_read,
        year=year,
    )
    columns = (
        found[name].to_pylist() for name in (VARIABLE_COLUMN, RECIPIENT_COLUMN, DONOR_COLUMN)
    )
    return list(zip(*columns, strict=True))


def coverage_exclusions(plan: ReadPlan) -> list[tuple[str, CoverageRole, str]]:
    """The rows a conversion leaves out, as `(variable, coverage role, dcid)` for the coverage index
    to drop.
    """
    if plan.roles is None:
        return []
    coverage_role = {graph: role for role, graph in plan.roles.role_names.items()}
    return [
        (sv, coverage_role[role], entity)
        for sv, role, entity in plan.omitted
        if role in coverage_role
    ]


def headline_from_coverage_index(
    coverage_index: CoverageIndex,
    *,
    variables: Sequence[str],
    bound: BoundRoles,
    role_dcid_by_coverage_role: Mapping[CoverageRole, str],
    date_request: DateRequest | None,
    served: Iterable[ServedRow],
    excluded: Iterable[tuple[str, CoverageRole, str]] = (),
    first_year: int | None = None,
    last_year: int | None = None,
    elected: Mapping[str, int] | None = None,
    latest_read: LatestRead | None = None,
    kept_years: KeptYears | None = None,
) -> Headline | None:
    """The exact latest-year headline for `variables`, counting only `served` rows within the year
    bounds, so it names the year the preview reaches.

    `missing_year` is computed separately, over the groups available before reduction. A role absent
    from `role_dcid_by_coverage_role` is left off the wire. Returns None when no candidate survives.
    """
    named_window = date_request.window if date_request is not None else None
    result = coverage_index.headline(
        variables=variables,
        bound=bound,
        served=served,
        excluded=excluded,
        first_year=first_year,
        last_year=last_year,
        elected=elected,
        include=named_window.opt_in if named_window is not None else frozenset(),
        latest_read=latest_read,
        kept_years=kept_years,
    )
    if result is None:
        return None

    def role_dcid_counts(counts: Mapping[CoverageRole, int]) -> dict[str, int]:
        return {
            role_dcid_by_coverage_role[coverage_role]: count
            for coverage_role, count in counts.items()
            if coverage_role in role_dcid_by_coverage_role
        }

    return Headline(
        year=result.year,
        year_named=named_window is not None,
        named_window=None
        if named_window is None
        else TimeWindow(start_year=named_window.start_year, end_year=named_window.end_year),
        observations=result.observations,
        series=result.series,
        role_counts=role_dcid_counts(result.role_counts),
        recent_years=[
            HeadlineYear(
                year=counted.year,
                observations=counted.observations,
                series=counted.series,
                role_counts=role_dcid_counts(counted.role_counts),
            )
            for counted in result.recent_years
        ],
    )
