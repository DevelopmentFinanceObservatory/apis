"""Discover open role scopes and build role indexes from coverage.

Indexes use real coverage pairs, since a provider by recipient cross product runs to millions.
Coverage lookups are local, so only a year window can be refused. Unit, source and method filters
are echoed only, because coverage has no per-row facet metadata.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from dfo_apis.search.models.spec.coverage import CoverageBare
from dfo_apis.search.models.terms.scope_window import WindowTooLong
from dfo_apis.search.models.terms.vocab import EntityRoleKey
from dfo_apis.search.retrieval.clients.sdmx import RoleFacetCandidate, RoleFacetIndex
from dfo_apis.search.retrieval.materialise.results import (
    Materialised,
    MemberPopulation,
    NoDataDraft,
    UnsupportedDraft,
)
from dfo_apis.search.retrieval.plans.coverage import (
    CoverageForm,
    answer_coverage,
    answer_headline,
    plan_election,
    scope_members,
)
from dfo_apis.search.retrieval.plans.elected_dataset import (
    check_elected_datasets,
    elected_datasets,
    published,
    published_by_stat_var,
)
from dfo_apis.search.retrieval.plans.facet_election import (
    RoleBulkCandidate,
    merge_role_candidates,
    with_declared_lifetime,
)
from dfo_apis.search.retrieval.plans.facet_policy import DeclaredPolicies
from dfo_apis.search.retrieval.plans.plan_kinds import (
    ReadPlan,
)
from dfo_apis.search.retrieval.plans.plan_series import (
    PlanRoles,
    PlanSeries,
)
from dfo_apis.search.retrieval.plans.read_plan import (
    NoYearsToRead,
    RoleYears,
    asked_years,
    in_elected_datasets,
    misses_judged_years,
    plan_role_read,
    role_years,
    window_gap,
)
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.indexes.code_index.model.shared import dataset_of
from dfo_data_tools.indexes.series_coverage.schema import ABSENT_ENTITY
from dfo_data_tools.materialise.facets.candidates import MemberProbe, coverage_probe
from dfo_data_tools.materialise.vocabulary.errors import DatasetDisagreementError
from dfo_data_tools.platform.vocabulary.roles import GENERIC_ROLE_WORDING, RoleAxis, axis_for_role

if TYPE_CHECKING:
    from dfo_apis.search.families.series.member_facts import MemberFacts
    from dfo_apis.search.reading.words.dates import DateRequest
    from dfo_apis.search.retrieval.clients.sdmx import RoleTuple
    from dfo_data_tools.indexes.series_coverage.coverage_types import BoundRoles, FacetCoverage
    from dfo_data_tools.indexes.series_coverage.coverage_types import Role as CoverageRole
    from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
    from dfo_data_tools.indexes.series_coverage.reads.pair_rows import (
        PairRows,
    )
    from dfo_data_tools.indexes.series_coverage.schema import FacetMetadata
    from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot

logger = logging.getLogger(__name__)

# No `StatVar` states unit or measurementMethod, so member admission skips them.
FACET_AXES = ("unit", "provenance", "measurementMethod")


DEFAULT_FACET_LABEL = "sources"


COVERAGE_ROLE_FOR_AXIS: dict[RoleAxis, CoverageRole] = {
    "destination": "recipient",
    "origin": "donor",
}


def _opposite_flow_axis(axis: RoleAxis) -> RoleAxis:
    return "origin" if axis == "destination" else "destination"


@dataclass(frozen=True)
class DiscoveredScope:
    """Resolved scope and filters for an open role axis.

    `member_dcids` are the members with data in the years read, and the plan may serve a subset.
    Only the opposite-role filter in `filters` narrows coverage.
    """

    axis: EntityRoleKey
    role_name: str
    member_dcids: list[str]
    filters: dict[str, list[str]]


def facet_axis_filters_from_bound_values(
    bound_values: Mapping[str, Sequence[str]],
) -> dict[str, list[str]]:
    return {axis: list(bound_values[axis]) for axis in FACET_AXES if bound_values.get(axis)}


def open_role_axis_members(
    role_index_by_sv: Mapping[str, Sequence[RoleFacetCandidate]],
    *,
    role_name: str,
    svs: Sequence[str],
) -> frozenset[str]:
    """Each `role_name` dcid in the candidates, complete only when the role index is."""
    members: set[str] = set()
    for sv in svs:
        for candidate in role_index_by_sv.get(sv, ()):
            members.update(candidate.members_by_role.get(role_name, ()))
    return frozenset(members)


def _entity_role_key(role_name: str) -> EntityRoleKey:
    """Callers must pass a placed role."""
    flow_axis = axis_for_role(role_name)
    if flow_axis is None:
        raise AssertionError(
            f"role name {role_name!r} reached role-scope discovery with no flow axis; "
            "a discovery caller must only ever pass a role_names_by_axis-placed name"
        )
    return flow_axis


def _bound_role_filter(role_name: str | None, dcids: Sequence[str]) -> dict[str, list[str]]:
    if role_name and dcids:
        return {role_name: list(dcids)}
    return {}


_SCOPE_TOO_BROAD_REMEDY = (
    "name an entity on this axis, narrow the requested time window, or bind "
    "a source/unit/method facet to narrow the scope"
)


def scope_too_broad(*, axis: RoleAxis, detail: str) -> UnsupportedDraft:
    """The window refusal, raised before any coverage lookup."""

    return UnsupportedDraft(
        code="scope_too_broad",
        pointer=f"/definition/identity/entities/{axis}",
        detail=f"{detail}; {_SCOPE_TOO_BROAD_REMEDY}",
    )


def _role_tuple_for_pair(
    *, role_name: str, member: str, opposite_role_name: str | None, opposite: str
) -> RoleTuple:
    """An unbound opposite role still names the dcid in the observed pair."""
    if opposite_role_name:
        return tuple(sorted(((role_name, member), (opposite_role_name, opposite))))
    return ((role_name, member),)


@dataclass(frozen=True)
class _CoverageRolePairs:
    rows: PairRows
    variable: str
    facet_id: str
    role_name: str
    opposite_role_name: str | None
    member_is_donor: bool

    def head(
        self,
        limit: int,
        *,
        first_year: int | None,
        last_year: int | None,
        with_data: bool = False,
    ) -> list[tuple[RoleTuple, int]]:
        has_opposite = self.opposite_role_name is not None
        member_sorts_first = (
            self.opposite_role_name is None or self.role_name < self.opposite_role_name
        )
        pairs = self.rows.head_pairs(
            variable=self.variable,
            facet_id=self.facet_id,
            limit=limit,
            first_year=first_year,
            last_year=last_year,
            member_is_donor=self.member_is_donor,
            has_opposite=has_opposite,
            member_sorts_first=member_sorts_first,
            with_data=with_data,
        )
        return [(self._role_tuple(member, opposite), n_obs) for member, opposite, n_obs in pairs]

    def year_counts(
        self, *, first_year: int | None, last_year: int | None
    ) -> list[tuple[RoleTuple, tuple[tuple[int, int], ...]]]:
        pairs = self.rows.pair_year_counts(
            variable=self.variable,
            facet_id=self.facet_id,
            first_year=first_year,
            last_year=last_year,
            member_is_donor=self.member_is_donor,
            has_opposite=self.opposite_role_name is not None,
        )
        return [(self._role_tuple(member, opposite), counts) for member, opposite, counts in pairs]

    def _role_tuple(self, member: str, opposite: str | None) -> RoleTuple:
        if opposite is None:
            return ((self.role_name, member),)
        return _role_tuple_for_pair(
            role_name=self.role_name,
            member=member,
            opposite_role_name=self.opposite_role_name,
            opposite=opposite,
        )

    def n_obs(self, *, first_year: int | None, last_year: int | None) -> int:
        return self.rows.n_obs(
            variable=self.variable,
            facet_id=self.facet_id,
            first_year=first_year,
            last_year=last_year,
        )

    def n_with_data(self, *, first_year: int | None, last_year: int | None) -> int:
        return self.rows.rows_with_data(
            variable=self.variable,
            facet_id=self.facet_id,
            first_year=first_year,
            last_year=last_year,
        )

    def max_n_obs(self, *, first_year: int | None, last_year: int | None) -> int:
        return self.rows.max_n_obs(
            variable=self.variable,
            facet_id=self.facet_id,
            first_year=first_year,
            last_year=last_year,
        )

    def year_span(self, *, first_year: int | None, last_year: int | None) -> tuple[int, int] | None:
        return self.rows.year_span(
            variable=self.variable,
            facet_id=self.facet_id,
            first_year=first_year,
            last_year=last_year,
        )

    def members_with_data(
        self, *, first_year: int | None, last_year: int | None, role: str | None = None
    ) -> frozenset[str]:
        on_member_role = role is None or role == self.role_name
        return self.rows.members_with_data(
            variable=self.variable,
            facet_id=self.facet_id,
            member_is_donor=self.member_is_donor if on_member_role else not self.member_is_donor,
            first_year=first_year,
            last_year=last_year,
        )

    def excluding(self, *, role: str, dcids: frozenset[str]) -> _CoverageRolePairs:
        if role == self.role_name:
            member_is_donor = self.member_is_donor
        elif role == self.opposite_role_name:
            member_is_donor = not self.member_is_donor
        else:
            return self
        column: CoverageRole = "donor" if member_is_donor else "recipient"
        return replace(self, rows=self.rows.excluding(role=column, dcids=dcids))


def _role_index_from_coverage(
    confirmed_svs: Sequence[str],
    rows: PairRows,
    *,
    facet_metadata: Mapping[str, FacetMetadata],
    role_name: str,
    opposite_role_name: str | None,
    member_is_donor: bool,
) -> dict[str, list[RoleFacetCandidate]]:
    role_index_by_sv: dict[str, list[RoleFacetCandidate]] = {sv: [] for sv in confirmed_svs}
    for group in rows.groups():
        candidates = role_index_by_sv.get(group.variable)
        if candidates is None:
            continue
        members, opposites = (
            (group.donors, group.recipients)
            if member_is_donor
            else (group.recipients, group.donors)
        )
        members_by_role = {role_name: members}
        if opposite_role_name:
            members_by_role[opposite_role_name] = opposites
        meta = facet_metadata.get(group.facet_id)
        candidates.append(
            RoleFacetCandidate(
                facet_id=group.facet_id,
                members_by_role=members_by_role,
                pair_count=group.pair_count if opposite_role_name else len(members),
                latest_date=str(group.last_year),
                pairs=_CoverageRolePairs(
                    rows=rows,
                    variable=group.variable,
                    facet_id=group.facet_id,
                    role_name=role_name,
                    opposite_role_name=opposite_role_name,
                    member_is_donor=member_is_donor,
                ),
                provenance_id=meta.provenance_id if meta else None,
                measurement_method=meta.measurement_method if meta else None,
                unit=meta.unit if meta else None,
                scaling_factor=meta.scaling_factor if meta else None,
                observation_period=meta.observation_period if meta else None,
            )
        )
    return role_index_by_sv


def role_index_for_named_entities(
    sv_dcids: Sequence[str],
    obs_entities: Mapping[str, Sequence[str]],
    *,
    time_period: Sequence[str] | None,
    coverage_index: CoverageIndex,
) -> dict[str, list[RoleFacetCandidate]]:
    """Build a role index for caller-named entities. Reuse the request's `coverage_index` so the
    result shares its snapshot.
    """
    role_by_axis: dict[RoleAxis, str] = {}
    for role_name in obs_entities:
        axis = axis_for_role(role_name)
        if axis is not None:
            role_by_axis[axis] = role_name
    member_axis: RoleAxis = "destination" if "destination" in role_by_axis else "origin"
    assert member_axis in role_by_axis, (
        f"obs_entities {sorted(obs_entities)!r} names no role this deployment's flow-axis "
        "table places on either the origin or destination axis"
    )
    opposite_axis = _opposite_flow_axis(member_axis)
    member_role = role_by_axis[member_axis]
    opposite_role = role_by_axis.get(opposite_axis)
    member_coverage_role = COVERAGE_ROLE_FOR_AXIS[member_axis]

    first_year = int(time_period[0]) if time_period is not None else None
    last_year = int(time_period[-1]) if time_period is not None else None

    # An empty `BoundRoles` set would match no rows.
    bound: dict[CoverageRole, frozenset[str]] = {}
    member_set = frozenset(obs_entities.get(member_role) or ())
    if member_set:
        bound[member_coverage_role] = member_set
    if opposite_role is not None:
        opposite_set = frozenset(obs_entities.get(opposite_role) or ())
        if opposite_set:
            bound[COVERAGE_ROLE_FOR_AXIS[opposite_axis]] = opposite_set
    rows = coverage_index.pair_rows(
        variables=list(sv_dcids), bound=bound, first_year=first_year, last_year=last_year
    )
    return _role_index_from_coverage(
        sv_dcids,
        rows,
        facet_metadata=coverage_index.facet_metadata,
        role_name=member_role,
        opposite_role_name=opposite_role,
        member_is_donor=member_coverage_role == "donor",
    )


def lifetime_role_facets(
    coverage_index: CoverageIndex, *, variables: Sequence[str], bound: BoundRoles
) -> dict[str, list[Facet]]:
    """Every facet of each variable at the `bound` roles over all years, as a mint's probe reads
    them.
    """
    facet_metadata = coverage_index.facet_metadata
    return {
        candidate.variable: [
            facet_from_coverage(facet, facet_metadata.get(facet.facet_id))
            for facet in candidate.facets
        ]
        for candidate in coverage_index.filter_candidates(variables=variables, bound=bound)
    }


def check_minted_role_members(
    coverage_index: CoverageIndex,
    *,
    minted: Sequence[str],
    member_facts: Mapping[str, MemberFacts],
    bound: BoundRoles,
) -> dict[str, list[Facet]]:
    """Check each member a mint serves against its lifetime facets, and return those.

    Raises `DatasetDisagreementError` where a member with no elected dataset has facets from two
    members of one declared dataset.
    """
    lifetime = lifetime_role_facets(coverage_index, variables=minted, bound=bound)
    datasets = elected_datasets(member_facts)
    check_elected_datasets(datasets, lifetime)
    for stat_var, facets in lifetime.items():
        if stat_var not in datasets:
            _refuse_split_dataset(stat_var, facets)
    return lifetime


def _refuse_split_dataset(stat_var: str, facets: Sequence[Facet]) -> None:
    members: dict[str, set[str]] = {}
    for facet in facets:
        provenance = facet.provenance_id
        if facet.facet_id is None or provenance is None:
            continue
        if (dataset := dataset_of(provenance)) != provenance:
            members.setdefault(dataset, set()).add(provenance)
    for dataset, held in sorted(members.items()):
        if len(held) > 1:
            raise DatasetDisagreementError(
                f"{stat_var!r} is published at the bound entities by members {sorted(held)!r} "
                f"of dataset {dataset!r}, and no index family elects the dataset for it, so a "
                "role-bearing read would serve one member's facet alone",
                dataset=dataset,
                stat_var=stat_var,
            )


def facet_from_coverage(facet: FacetCoverage, meta: FacetMetadata | None) -> Facet:
    """A coverage candidate as a dated facet, with one date per year whatever its cadence, so dates
    are no evidence that it is annual.
    """
    dates = tuple(str(year) for year, count in sorted(facet.year_counts.items()) if count)
    return Facet(
        earliest_date=str(facet.first_year),
        latest_date=str(facet.last_year),
        obs_count=facet.n_obs,
        dates=dates,
        dates_complete=True,
        dates_coarsened=True,
        facet_id=facet.facet_id,
        provenance_id=meta.provenance_id if meta else None,
        measurement_method=meta.measurement_method if meta else None,
        unit=meta.unit if meta else None,
        scaling_factor=meta.scaling_factor if meta else None,
        observation_period=meta.observation_period if meta else None,
    )


def pair_series(
    coverage_index: CoverageIndex,
    *,
    variables: Sequence[str],
    bound: BoundRoles,
    role_names: Mapping[CoverageRole, str],
    years: RoleYears,
) -> list[PlanSeries]:
    """Each role pair's observation group with a point in `years`. A variable with no provider has
    `ABSENT_ENTITY` there.
    """
    facet_metadata = coverage_index.facet_metadata
    pair_roles = tuple(role_names)
    first_year, last_year = years.bounds
    per_pair = coverage_index.pair_facet_candidates(
        variables=variables,
        bound=bound,
        pair_roles=pair_roles,
        first_year=first_year,
        last_year=last_year,
    )
    series: list[PlanSeries] = []
    for (variable, dcids), coverages in sorted(per_pair.items()):
        by_role = {
            role: dcid
            for role, dcid in zip(pair_roles, dcids, strict=True)
            if dcid != ABSENT_ENTITY
        }
        series.append(
            PlanSeries(
                stat_var=variable,
                role_tuple=tuple(
                    sorted((role_names[role], dcid) for role, dcid in by_role.items())
                ),
                candidates=tuple(
                    facet_from_coverage(facet, facet_metadata.get(facet.facet_id))
                    for facet in coverages
                ),
                rows=(by_role.get("recipient"), by_role.get("donor")),
            )
        )
    return series


def pair_series_count(
    coverage_index: CoverageIndex,
    *,
    variables: Sequence[str],
    bound: BoundRoles,
    role_names: Mapping[CoverageRole, str],
    years: RoleYears,
) -> int:
    """The number of groups `pair_series` would build, without building them."""
    first_year, last_year = years.bounds
    return coverage_index.pair_count(
        variables=variables,
        bound=bound,
        pair_roles=tuple(role_names),
        first_year=first_year,
        last_year=last_year,
    )


def member_probes(
    coverage_index: CoverageIndex, *, variables: Sequence[str], bound: BoundRoles
) -> dict[str, MemberProbe]:
    """Each variable's election input: the coverage probe a mint reads under the same bound roles."""
    return {
        variable: coverage_probe(stat_var=variable, bound=bound, coverage=coverage_index)
        for variable in variables
    }


@dataclass(frozen=True)
class _ScopeRead:
    members: list[str]
    confirmed_svs: list[str]
    role_index_by_sv: dict[str, list[RoleFacetCandidate]]
    plan: ReadPlan | None


def _read_scope(
    coverage_index: CoverageIndex,
    *,
    surviving_svs: list[str],
    member_facts: Mapping[str, MemberFacts],
    declared: DeclaredPolicies,
    axis: CoverageRole,
    bound: BoundRoles,
    role_name: str,
    opposite_role_name: str | None,
    opposite_dcids: Sequence[str],
    years: RoleYears,
) -> _ScopeRead:
    """Read the open `axis` under `years` and plan its preview. Each variable elects one group
    across its pairs over all years, as a named read does.
    """
    opposite_coverage_role: CoverageRole = "donor" if axis == "recipient" else "recipient"
    # A pair binds every role the shape places, bound or open.
    role_names: dict[CoverageRole, str] = {axis: role_name}
    if opposite_role_name:
        role_names[opposite_coverage_role] = opposite_role_name
    first_year, last_year = years.bounds
    members = sorted(
        coverage_index.open_axis(
            variables=surviving_svs,
            axis=axis,
            bound=bound,
            first_year=first_year,
            last_year=last_year,
        )
    )
    if not members:
        return _ScopeRead(members, [], {}, None)
    rows = coverage_index.pair_rows(
        variables=surviving_svs, bound=bound, first_year=first_year, last_year=last_year
    )
    surviving_index = published_by_stat_var(
        elected_datasets(member_facts),
        _role_index_from_coverage(
            surviving_svs,
            rows,
            facet_metadata=coverage_index.facet_metadata,
            role_name=role_name,
            opposite_role_name=opposite_role_name,
            member_is_donor=axis == "donor",
        ),
    )
    confirmed_svs = [sv for sv in surviving_svs if surviving_index[sv]]
    if not confirmed_svs:
        return _ScopeRead(members, [], {}, None)
    role_index_by_sv = {sv: surviving_index[sv] for sv in confirmed_svs}
    entity_lists = [members, list(opposite_dcids)] if opposite_dcids else [members]
    plan = plan_role_read(
        confirmed_svs,
        entity_lists,
        years=years.years,
        read_years=years.listed,
        candidates=lambda read: bulk_candidates(
            role_index_by_sv, read, bound=bound, coverage_index=coverage_index, declared=declared
        ),
        series_count=lambda read: pair_series_count(
            coverage_index, variables=read, bound=bound, role_names=role_names, years=years
        ),
        pair_series=lambda read: pair_series(
            coverage_index, variables=read, bound=bound, role_names=role_names, years=years
        ),
        member_probes=lambda read: member_probes(coverage_index, variables=read, bound=bound),
        roles=PlanRoles(bound=bound, role_names=role_names, family=tuple(surviving_svs)),
        declared=declared,
        elect=plan_election(coverage_index),
    )
    plan = in_elected_datasets(plan, member_facts)
    return _ScopeRead(members, confirmed_svs, role_index_by_sv, plan)


def bulk_candidates(
    index: RoleFacetIndex,
    read: Sequence[str],
    *,
    bound: BoundRoles,
    coverage_index: CoverageIndex,
    declared: DeclaredPolicies,
) -> dict[str, RoleBulkCandidate]:
    """The candidates a bulk read elects from, including a declared default with no pair in the
    years, merged with each facet's span over every year.
    """
    lifetime = coverage_index.facet_spans(variables=read, bound=bound)
    return merge_role_candidates(
        with_declared_lifetime(
            index, lifetime, declared=declared, facet_metadata=coverage_index.facet_metadata
        ),
        read,
        lifetime=lifetime,
    )


def _no_point_in_years(
    coverage_index: CoverageIndex,
    *,
    surviving_svs: list[str],
    admitted_dcids: Sequence[str],
    axis: CoverageRole,
    bound: BoundRoles,
    role_name: str,
    opposite_role_name: str | None,
    opposite_dcids: Sequence[str],
    date_request: DateRequest | None,
    member_facts: dict[str, MemberFacts],
    declared: DeclaredPolicies,
    member_population_exact: bool,
    role_declaration_unverified: bool,
) -> Materialised | None:
    """The result for an open axis with members only outside the asked range. None for a latest or
    dateless request, or no data in any year.
    """

    years = asked_years(date_request)
    if years is None:
        return None
    members = coverage_index.open_axis(variables=surviving_svs, axis=axis, bound=bound)
    if not members:
        return None
    held = coverage_index.filter_candidates(variables=surviving_svs, bound={**bound, axis: members})
    facet_metadata = coverage_index.facet_metadata
    datasets = elected_datasets(member_facts)
    by_sv = {
        c.variable: facets
        for c in held
        if (
            facets := published(
                datasets,
                c.variable,
                (facet_from_coverage(f, facet_metadata.get(f.facet_id)) for f in c.facets),
            )
        )
    }
    sv = next((sv for sv in surviving_svs if sv in by_sv), None)
    if sv is None:
        return None
    dateless = _read_scope(
        coverage_index,
        surviving_svs=surviving_svs,
        member_facts=member_facts,
        declared=declared,
        axis=axis,
        bound=bound,
        role_name=role_name,
        opposite_role_name=opposite_role_name,
        opposite_dcids=opposite_dcids,
        years=role_years(None, coverage_index.horizon),
    )
    return Materialised(
        sv_dcids=[sv],
        facets_by_sv={sv: by_sv[sv]},
        has_data=False,
        coverage=CoverageBare(has_data=False, window=date_request.window if date_request else None),
        available_at_place=True,
        window_gap=window_gap(dateless.plan, years),
        role_declaration_unverified=role_declaration_unverified,
        member_facts=member_facts,
        population=MemberPopulation(
            admitted=len(admitted_dcids),
            admitted_dcids=tuple(admitted_dcids),
            confirmed=0,
            exact=member_population_exact,
        ),
    )


def discover_role_scope(
    *,
    surviving_svs: list[str],
    admitted_dcids: Sequence[str],
    member_facts: dict[str, MemberFacts],
    declared: DeclaredPolicies,
    member_population_exact: bool,
    role_declaration_unverified: bool = False,
    open_flow_axis: RoleAxis,
    role_name: str,
    opposite_role_name: str | None,
    opposite_dcids: Sequence[str],
    facet_filters: Mapping[str, Sequence[str]],
    date_request: DateRequest | None,
    coverage_snapshot: CoverageSnapshot,
    facet_label: str = DEFAULT_FACET_LABEL,
    within: frozenset[str] | None = None,
) -> Materialised | NoDataDraft | UnsupportedDraft:
    """Discover members on an open role axis and resolve them from coverage.

    The caller filters `member_facts`, and this narrows only by coverage. A window above the year
    cap returns `scope_too_broad`. Lookup, plan and year list share one set of years, so a confirmed
    member is always served. `within` joins the one bound every read takes, so members, coverage and
    headline count that population alone.
    """

    years: RoleYears | None
    try:
        years = role_years(date_request, coverage_snapshot.index.horizon)
    except NoYearsToRead:
        years = None
    except WindowTooLong as too_long:
        return scope_too_broad(axis=open_flow_axis, detail=str(too_long))

    filters: dict[str, list[str]] = {
        **_bound_role_filter(opposite_role_name, opposite_dcids),
        **{axis: list(dcids) for axis, dcids in facet_filters.items() if dcids},
    }

    coverage_index = coverage_snapshot.index
    discover_coverage_role = COVERAGE_ROLE_FOR_AXIS[open_flow_axis]
    opposite_coverage_role = COVERAGE_ROLE_FOR_AXIS[_opposite_flow_axis(open_flow_axis)]
    bound: BoundRoles = {
        **({opposite_coverage_role: frozenset(opposite_dcids)} if opposite_dcids else {}),
        **({discover_coverage_role: within} if within is not None else {}),
    }
    check_minted_role_members(
        coverage_index, minted=surviving_svs, member_facts=member_facts, bound=bound
    )
    read = (
        _read_scope(
            coverage_index,
            surviving_svs=surviving_svs,
            member_facts=member_facts,
            declared=declared,
            axis=discover_coverage_role,
            bound=bound,
            role_name=role_name,
            opposite_role_name=opposite_role_name,
            opposite_dcids=opposite_dcids,
            years=years,
        )
        if years is not None
        else None
    )
    if (
        read is None
        or not read.members
        or (read.plan is not None and misses_judged_years(read.plan, date_request))
    ):
        return _no_point_in_years(
            coverage_index,
            surviving_svs=surviving_svs,
            admitted_dcids=admitted_dcids,
            axis=discover_coverage_role,
            bound=bound,
            role_name=role_name,
            opposite_role_name=opposite_role_name,
            opposite_dcids=opposite_dcids,
            date_request=date_request,
            member_facts=member_facts,
            declared=declared,
            member_population_exact=member_population_exact,
            role_declaration_unverified=role_declaration_unverified,
        ) or NoDataDraft(reason="no_observations", sv_dcids=surviving_svs)
    if read.plan is None:
        return NoDataDraft(reason="no_observations", sv_dcids=surviving_svs)
    members, confirmed_svs, plan = read.members, read.confirmed_svs, read.plan
    role_index_by_sv = read.role_index_by_sv
    form = CoverageForm(
        facet_label=facet_label,
        variables=True,
        open_axis=(GENERIC_ROLE_WORDING.noun(open_flow_axis).plural, discover_coverage_role),
    )
    coverage = answer_coverage(plan, form)
    headline = answer_headline(plan, coverage_index, date_request=date_request)

    discovered = DiscoveredScope(
        axis=_entity_role_key(role_name),
        role_name=role_name,
        member_dcids=members,
        filters=filters,
    )
    return Materialised(
        sv_dcids=confirmed_svs,
        has_data=True,
        coverage=coverage,
        scope_member_dcids=scope_members(plan, form),
        discovered_scope=discovered,
        role_index_by_sv=role_index_by_sv,
        read_plan=plan,
        coverage_form=form,
        role_declaration_unverified=role_declaration_unverified,
        member_facts=member_facts,
        headline=headline,
        coverage_stamp=coverage_snapshot.stamp,
        population=MemberPopulation(
            admitted=len(admitted_dcids),
            admitted_dcids=tuple(admitted_dcids),
            confirmed=len(confirmed_svs),
            exact=member_population_exact,
        ),
    )
