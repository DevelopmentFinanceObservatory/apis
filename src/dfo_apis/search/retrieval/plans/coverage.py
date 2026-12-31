"""Build an answer's coverage and headline from its read plan.

Coverage counts and dates what the plan's preview serves, over the whole population, never
the part a preview delivers (`read_plan`):

- A pair plan (`PairPlan`) dispatches the elected facets of each observation group.
  Materialise collapses duplicate grain keys (`dfo_data_tools.materialise.frames.facet_collapse`). Coverage
  counts distinct dates when available and uses facet lifetime counts if the dates are
  incomplete (`read_plan.series_points`). Under `latest`, count one point per group with
  data at its served period (`PairPlan.served`). A range counts dated points within its
  bounds. A scope-defaulted plan uses one lead facet across all places and can dispatch
  continuing facets.
- A bulk role plan (`BulkPlan`) serves its elected facet across every pair of each member
  in that member's years (`BulkPlan.member_years`). Under `latest` those are the read's one
  year alone (`BulkPlan.member_year`). It counts each pair's years
  with data (`n_obs`), which are its observations, since the graph release refuses a facet
  whose period is not `P1Y` and a role-bearing group with two observations in a year
  (`dfo_data_tools.release.parts.platform.build_platform_parts`).

The window a range or `latest` answer states spans the years of the dates the plan serves
(`read_plan.served_dates`), the dates each `StatVar` is dated from.

The headline counts the plan's served rows (`served_rows`) inside the plan's years. Under
`latest` a role-bearing plan elects one year for every member once, over the pooled rows
available before any reduction (`plan_election`, which the plan runs as `elected_years`), and the
plan's reductions, the headline and the download read it there (`latest_election`,
`counted_rows`). Option coverage plans each option's facets the same way. This module
performs no I/O beyond the coverage index lookups the headline and bulk counts make.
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

# Shared label for served-variable coverage.
MEMBER_VARIABLES_LABEL = "variables"

type ServedRow = tuple[str, str, str | None, str | None]
"""A served coverage row pattern: variable, facet id, recipient and donor, where `None`
matches any dcid on that role."""


@dataclass(frozen=True)
class CoverageForm:
    """How an answer states its coverage: the labels of its source and observation
    dimensions, whether the first dimension counts the places served (`counts_places`, for a
    place set) instead of citable sources, whether a `variables` dimension counts the
    statistical variables served, and for a discovered role scope the open axis's label and coverage role
    (`open_axis`), which makes the coverage a breadth summary led by the members served."""

    facet_label: str = "sources"
    obs_label: str = "observations"
    counts_places: bool = False
    variables: bool = False
    open_axis: tuple[str, CoverageRole] | None = None


def citable_source_ids(facets: Sequence[Facet]) -> list[str]:
    """Return ordered distinct provenance axis values (`elected_dataset.provenance_axis`),
    the id of the declared dataset each facet's provenance is a member of, which is the
    provenance itself for a plain table, so the answer cites the dataset.

    Facets without one contribute nothing. Duplicates, including facets with
    different `facet_id` values, count as one source.
    """
    return list(dict.fromkeys(provenance for f in facets if (provenance := provenance_axis(f))))


def stated_window(plan: ReadPlan) -> TimeWindow | None:
    """The window coverage states for `plan`: the span of the years of the dates it serves
    (`read_plan.served_dates`), earliest to latest, whether a range named its bounds or left
    them open. A range that serves nothing states its years, a `latest` read with no
    dated point states none, and an every-date read states none."""
    if plan.years is None:
        return None
    years = [
        year
        for dates in served_dates(plan).values()
        for date in dates
        if (year := year_of(date)) is not None
    ]
    if not years:
        # The years alone: the window's opt-in is the identity's, stated on its trace.
        if isinstance(plan.years, TimeWindow):
            return TimeWindow(start_year=plan.years.start_year, end_year=plan.years.end_year)
        return None
    return TimeWindow(start_year=min(years), end_year=max(years))


def scope_members(plan: ReadPlan, form: CoverageForm) -> list[str]:
    """The members of a defaulted scope that `plan` serves.

    For a discovered role scope (`form.open_axis`) they are the open role's dcids, sorted:
    those of the served groups, or in bulk those the elected facet contains data for inside
    each member's years (`BulkPlan.pair_members`). Otherwise they are the places of the
    served groups in dispatch order. An answer lists it as its scope (`ResolvedSpec.scope`),
    totals included. Coverage's open-role breadth dimension, the `role_scope_defaulted`
    warning and the role's `RoleAxisFact.member_count` count it without its totals
    (`dfo_data_tools.indexes.code_index.views.party_kinds.party_split`), so the three agree."""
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
    """The breadth dimension of an open `role`: how many of its `members` a frame minted
    `without_party_totals` contains on its axis (`dfo_data_tools.indexes.series_coverage.coverage_types.
    COVERAGE_ROLE_AXES`), its parties and residual members together, and how many of them
    are residual (`dfo_data_tools.indexes.code_index.views.party_kinds.party_split`), read in the datasets that publish `sv_dcids`,
    as the role's axis fact and warning count them."""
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
    """The coverage of what `plan` serves, stated in `form`. Evidence is `facet_metadata`.

    A plan with no candidate returns `CoverageBare` without data. A range or `latest` window
    over a served data-bearing facet without complete dates returns `CoverageBreadth` with
    the largest individual facet's lifetime count in its observation dimension.
    Otherwise the observation dimension is the largest count across groups.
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
        # Count one point for each group with a served date.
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
    """The elected facets of each served observation group at its recipient and provider,
    with `None` for an undeclared role. For bulk reads include the elected and continuing
    facets for every served member and pair (`BulkPlan.served_candidates`)."""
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
    """The coverage rows before the `latest` reduction, used by `plan_election`.
    For pair reads use the facets in each group in `PairPlan.held` at its recipient and
    provider. For bulk reads use every pair in the dispatched facets (`served_rows`)."""
    if isinstance(plan, BulkPlan):
        return served_rows(plan)
    return frozenset(
        (s.stat_var, facet_id, *(s.rows or (None, None)))
        for s in plan.held
        for facet_id in s.group_ids
    )


def plan_election(coverage_index: CoverageIndex) -> Election:
    """The election a role-bearing plan is built with (`read_plan.plan_role_read`): the one
    year a `latest` read of every member serves (`CoverageIndex.elected_family_year`), over
    the rows available before any reduction (`held_rows`) less those a conversion leaves
    out, as a mint of the answer's Spec elects it (`dfo_data_tools.materialise.run.generation
    .family_latest_year`). Every member maps to that year, and a member with no row in it
    serves nothing. With no year elected the mapping is empty and the read serves the newest
    period across its members. The plan runs it once (`PairPlan.elected_years`,
    `BulkPlan.elected_years`), and nothing else elects for a plan."""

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
    """The year `plan`'s `latest` read elected, keyed by member, for a count of it under
    `years` (`ReadPlan.elected_years`). Return `None` for other windows. A `latest` plan
    without an election returns an empty mapping."""
    return (plan.elected_years or {}) if years == "latest" else None


def counted_rows(plan: ReadPlan, elected: Mapping[str, int] | None) -> frozenset[ServedRow]:
    """The coverage rows for the headline and download. For members in `elected` use
    `held_rows`, which the caller counts in their elected year. For the other members use
    `served_rows`."""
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
    """The headline of a role-bearing plan: the latest year its served rows reach inside its
    years clipped to the years the request names (`DateRequest.window`), with that year's
    counts, and under `latest` the year the read elected (`latest_election`), with the
    counts of the observation groups with data in that year. The rows a conversion leaves out
    (`ReadPlan.omitted`) count for nothing, nor do the years `kept_years` leaves out of a
    group. The clip keeps the count inside the years the
    headline names: a span counted back from now that keeps its request reads every span it
    may settle on (`dates.read_window`), years before the ones it names. Under `latest` it
    states the observation groups with no value in the served year
    (`latest_missing_year`), as the index dates them before any read. None for a plan that
    is not role-bearing."""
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
    """The coverage facet ids whose unit and method the ref, set and null-ref bindings of
    `facets` on those axes admit (`binding_admits_value`, the rule a pinned read serves by).
    It is `None` where neither axis has such a binding. A unit request or national-currency unit
    converts across units and filters nothing."""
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
    """The parties a role-bearing `plan` counts in the three calendar years ending at the
    newest of `headline`'s `recent_years`, and those the rest of the dataset has in the
    years other than the headline's, which `stated_parties` compares.

    A year counts the parties of the variables with a point in the plan's window, under the
    facets the plan elected, at every pair of its places. The rest is every other variable of
    the family (`PlanRoles.family`), and any facet of an elected dataset the plan did not
    elect, whatever its unit and method, less those the identity's `facets` rule out
    (`bound_facet_ids`). It is read where there is any. The rows a conversion leaves out count
    for nothing, as in `answer_headline`. The headline's year alone is counted where the rest
    is not known: the index has no elected provenance, or no row of a variable of the
    family."""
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
        # A plan narrowed to a window keeps the members with a point in the wider one alone.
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
    """How many members each flow axis has in each year of `counted` a count is stated for,
    as `party_counts` counts them in `datasets`, for a table and a composite alike. A year has
    no entry where `uncounted`, the rest of what the dataset has at the places, has a member
    the count lacks, where it is one of `unrated`, those a missing exchange rate refuses, and
    where it has no party. A group total the count leaves out is no member it lacks."""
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
    """Describe groups missing from a role-bearing `latest` read in `year`. Consider
    `held_rows` minus conversion omissions and use each missing group's newest indexed
    year before `year` (`dfo_data_tools.indexes.series_coverage.reads.latest.missing_year`). `latest_read` keys groups
    by `(variable, recipient, donor)`. Use the index for groups the preview did not read,
    or for every group if `latest_read` is `None`. Return `None` if no group is missing."""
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
    """The `(variable, recipient, donor)` keys in `held_rows` that the index dates in
    `year` and the preview did not read. Exclude conversion omissions
    (`CoverageIndex.unread_at`)."""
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
    """The rows a conversion leaves out of a role-bearing `plan` (`ReadPlan.omitted`), as
    `(variable, coverage role, dcid)` for the coverage index to drop. Empty for a plan that
    is not role-bearing."""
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
    """Build the exact latest-year headline for `variables` under `bound`, counting only the
    `served` rows inside `[first_year, last_year]` less the `excluded` `(variable, role,
    dcid)` rows and the years `kept_years` leaves out of a group, so the headline names the year the preview's points reach. A `latest`
    read passes the year each variable `elected` (`CoverageIndex.headline`), and once it has
    read, what it observed in `latest_read`, keyed by `(variable, recipient, donor)`.
    Exclude groups the preview read but did not serve from that year's counts. Compute
    `missing_year` separately over the groups available before reduction (`latest_missing_year`).

    Return `None` when no candidate survives. Map coverage labels such as
    `donor` and `recipient` to Data Commons role dcids for the wire. Omit roles
    absent from the mapping.

    The counts are for the latest year with data inside `[first_year, last_year]`,
    which a read plan sets to the years it reads (`answer_headline`). `named_window` is
    the request's window, a single year, a range or an open range, and `year_named` is
    true whenever there is one. Both are unset for a `latest` request and for no
    request. The counts leave out the years the request's window does not opt in to
    (`CoverageIndex.headline`). `named_window` states its years alone.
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
