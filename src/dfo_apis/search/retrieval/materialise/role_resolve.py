from __future__ import annotations

import logging
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from dfo_apis.search.families.series.member_facts import (
    IndexMemberFacts,
    MemberFacts,
)
from dfo_apis.search.families.series.member_order import bind_aware_order
from dfo_apis.search.families.shape import ShapeDraft, is_role_bearing, role_names_by_axis
from dfo_apis.search.families.values.bound_values import (
    declared_role_signature,
    shape_member_facts,
    undeclared_bound_roles,
)
from dfo_apis.search.families.values.measure_election import (
    bound_values_from_bindings,
    shape_query,
)
from dfo_apis.search.families.values.walked_members import (
    held_family_exact,
    index_open_role_keys,
)
from dfo_apis.search.models.spec.coverage import CoverageBare
from dfo_apis.search.models.terms.scope_window import WindowTooLong
from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
from dfo_apis.search.retrieval.materialise.results import (
    BoundValuesUnrealisable,
    Materialised,
    MemberConflict,
    MemberPopulation,
    NoDataDraft,
)
from dfo_apis.search.retrieval.materialise.role_scope import (
    FACET_AXES,
    bulk_candidates,
    check_minted_role_members,
    discover_role_scope,
    facet_axis_filters_from_bound_values,
    facet_from_coverage,
    member_probes,
    pair_series,
    pair_series_count,
    role_index_for_named_entities,
    scope_too_broad,
)
from dfo_apis.search.retrieval.plans.coverage import (
    CoverageForm,
    answer_coverage,
    answer_headline,
    plan_election,
)
from dfo_apis.search.retrieval.plans.elected_dataset import elected_datasets, published
from dfo_apis.search.retrieval.plans.facet_policy import DeclaredPolicies, read_declared_policies
from dfo_apis.search.retrieval.plans.plan_kinds import (
    ReadPlan,
)
from dfo_apis.search.retrieval.plans.plan_series import (
    PlanRoles,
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
from dfo_apis.search.runtime.errors import GraphInfraError, RoleSignatureError
from dfo_data_tools.datacommons.graph.reads.node_arcs import declared_role_refresh_deadline
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.views.members import absent_readings
from dfo_data_tools.indexes.statvar_members.role_elections import (
    constraints_resolve,
    elect_role_class,
)
from dfo_data_tools.platform.vocabulary.arc_markers import UNRESOLVED_NODE
from dfo_data_tools.platform.vocabulary.declared_roles import roles_by_axis

if TYPE_CHECKING:
    from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
    from dfo_apis.search.reading.words.dates import DateRequest
    from dfo_apis.search.retrieval.clients.sdmx import EngineSdmxClient
    from dfo_apis.search.retrieval.materialise.results import UnsupportedDraft
    from dfo_data_tools.indexes.code_index.views.members import FamilyQuery
    from dfo_data_tools.indexes.series_coverage.coverage_types import BoundRoles, Role
    from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
    from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot
    from dfo_data_tools.platform.vocabulary.roles import RoleAxis

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _ScopeDecision:
    discovering: bool
    open_axis: RoleAxis | None
    companion_open_axis: RoleAxis | None
    role_open_origin: bool


def _anchor_axis(names: Mapping[RoleAxis, str]) -> RoleAxis:
    """The flow axis a role-bearing answer is confirmed at: destination when the shape has it."""
    return "destination" if "destination" in names else "origin"


def _binds_an_entity(
    names: Mapping[RoleAxis, str], *, subject_dcids: Sequence[str], origin_dcids: Sequence[str]
) -> bool:
    """A destination entity on a shape with no destination role counts, and confirmation refuses it
    `role_incompatible`.
    """
    return bool(subject_dcids) or (_anchor_axis(names) == "origin" and bool(origin_dcids))


def _may_bind_an_entity(
    names: Mapping[RoleAxis, str], *, subject_dcids: Sequence[str], origin_dcids: Sequence[str]
) -> bool:
    """Elected members can declare fewer roles than the shape, so a bound origin may be enough."""
    return bool(subject_dcids) or ("origin" in names and bool(origin_dcids))


def _decide_scope(
    *,
    discover_scope: bool,
    names: dict[RoleAxis, str],
    subject_dcids: list[str],
    origin_dcids: Sequence[str],
) -> _ScopeDecision:
    """Choose one open axis to discover. With nothing bound it is destination, with origin as
    companion.
    """
    discovering = False
    open_axis: RoleAxis | None = None
    companion_open_axis: RoleAxis | None = None
    role_open_origin = False
    if discover_scope:
        if "destination" in names and not subject_dcids:
            discovering = True
            open_axis = "destination"
            if "origin" in names and not origin_dcids:
                companion_open_axis = "origin"
        elif (
            "destination" not in names
            and "origin" in names
            and not origin_dcids
            and not subject_dcids
        ):
            discovering = True
            open_axis = "origin"
        elif "destination" in names and subject_dcids and "origin" in names and not origin_dcids:
            role_open_origin = True
    return _ScopeDecision(discovering, open_axis, companion_open_axis, role_open_origin)


def _constraints_resolve(member: MemberFacts, *, excluding: Collection[str] = ()) -> bool:
    """The mint walk's test that every declared constraint resolves to a node."""
    values = {
        **dict.fromkeys(member.read_unresolved_constraints(), UNRESOLVED_NODE),
        **member.read_constraints(),
    }
    declared = [p for p in member.read_declared_constraint_properties() if p not in excluding]
    return constraints_resolve(declared, values)


def _mint_admits(member: MemberFacts, bound_values: Mapping[str, Sequence[str]]) -> bool:
    """Whether the mint can admit `member`: every declared constraint resolves and every bound
    property is asserted at a bound value. The index filter, mint and resubmit apply the same
    rule, so an answer never lists a member the mint does not serve.
    """
    if not _constraints_resolve(member):
        return False
    constraints = member.read_constraints()
    return all(constraints.get(prop) in values for prop, values in bound_values.items())


def _mint_conflicts(
    member_facts: Mapping[str, MemberFacts], bound_values: Mapping[str, Sequence[str]]
) -> tuple[MemberConflict, ...]:
    """Each member's conflict with `bound_values`, without repeats. A member with an unresolved
    constraint has none, since no unbinding admits it.
    """

    conflicts: dict[MemberConflict, None] = {}
    for member in member_facts.values():
        if not _constraints_resolve(member):
            continue
        constraints = member.read_constraints()
        conflicts[
            MemberConflict(
                properties=frozenset(
                    prop
                    for prop, values in bound_values.items()
                    if constraints.get(prop) not in values
                ),
                fully_bound=all(prop in constraints for prop in bound_values),
            )
        ] = None
    return tuple(conflicts)


def _constraint_values(bound_values: Mapping[str, list[str]]) -> dict[str, list[str]]:
    """Facet axes describe observations and no member asserts one, so they are left out."""
    return {prop: values for prop, values in bound_values.items() if prop not in FACET_AXES}


def unrealisable_bound_values(
    shape: ShapeDraft, query: FamilyQuery, bindings: list[SlotBindingDraft]
) -> BoundValuesUnrealisable | None:
    """The refusal when no member asserts every bound value and unbinding would admit one, else
    None. Lets a caller unbind before any place is read.
    """

    constraint_values = _constraint_values(bound_values_from_bindings(bindings))
    member_facts, _index_sourced = shape_member_facts(shape, query)
    if any(_mint_admits(member, constraint_values) for member in member_facts.values()):
        return None
    conflicts = _mint_conflicts(member_facts, constraint_values)
    return BoundValuesUnrealisable(conflicts=conflicts) if conflicts else None


def _no_subject_outcome(*, names: dict[RoleAxis, str]) -> NoDataDraft:
    if "destination" not in names and "origin" in names:
        # The variable resolved, but this deployment cannot place its role on a flow axis.
        return NoDataDraft(reason="role_not_resolved")
    return NoDataDraft(reason="variable_not_resolved")


def _filter_and_rank_surviving(
    member_facts: dict[str, MemberFacts],
    bound_values: dict[str, list[str]],
) -> list[str]:
    surviving_svs: list[str] = []
    for sv_dcid, member in member_facts.items():
        if _mint_admits(member, bound_values):
            surviving_svs.append(sv_dcid)
        else:
            logger.debug(
                "graph_confirm_resolve: dropped sv %r, which does not assert every bound "
                "property at a value in %r",
                sv_dcid,
                bound_values,
            )

    surviving_svs.sort(
        key=lambda dcid: sum(
            1 for prop in member_facts[dcid].read_constraints() if prop not in bound_values
        )
    )
    return surviving_svs


def _refresh_declared_roles(
    surviving_svs: list[str],
    member_facts: dict[str, MemberFacts],
    *,
    index_sourced: bool,
    minted_role_keys: list[str],
    open_role_keys: list[str],
    graph: EngineGraphClient,
    deadline: float | None,
) -> bool:
    """Refresh index roles from the graph and return whether they remain unverified. On failure the
    frozen roles stay, and partial reads never count as verified.
    """
    if not (index_sourced and (minted_role_keys or open_role_keys)):
        return False

    try:
        with declared_role_refresh_deadline(deadline):
            live_properties = graph.node_observation_properties_batch(surviving_svs)
    except (GraphInfraError, TimeoutError):
        logger.warning(
            "graph_confirm_resolve: the declared-role refresh over %d index-sourced "
            "member(s) failed or ran past its deadline; keeping the roles frozen "
            "at export",
            len(surviving_svs),
        )
        return True

    for sv_dcid in surviving_svs:
        member = member_facts[sv_dcid]
        if not isinstance(member, IndexMemberFacts):
            # Index sourcing is all-or-nothing.
            logger.warning(
                "graph_confirm_resolve: index-sourced population carries a "
                "non-index member %r; its declared roles stay as read",
                sv_dcid,
            )
            continue
        roles = live_properties.get(sv_dcid) or ("observationAbout",)
        member_facts[sv_dcid] = replace(
            member, row=replace(member.row, observation_properties=roles)
        )
    return False


def _drop_undeclared_role_members(
    surviving_svs: list[str],
    member_facts: dict[str, MemberFacts],
    minted_role_keys: list[str],
) -> list[str]:
    undeclared = undeclared_bound_roles(
        minted_role_keys, {sv_dcid: member_facts[sv_dcid] for sv_dcid in surviving_svs}
    )
    if not undeclared:
        return surviving_svs
    logger.info(
        "graph_confirm_resolve: dropped %d member(s) missing a bound role of %r: %r",
        len(undeclared),
        minted_role_keys,
        undeclared,
    )
    return [sv_dcid for sv_dcid in surviving_svs if sv_dcid not in undeclared]


def elect_admitted_role_class(
    surviving_svs: list[str],
    member_facts: dict[str, MemberFacts],
    role_keys: Collection[str],
    open_role_keys: Collection[str],
) -> list[str] | None:
    """Reduce admitted members to the role class the mint elects, None on a tie.

    The shared `elect_role_class` rule lets a breakdown over an unbound constraint or role give way
    to the total the mint serves.
    """
    electing = [sv for sv in surviving_svs if member_facts[sv].constraints_known()]
    election = elect_role_class(
        {sv: member_facts[sv].read_constraints() for sv in electing},
        {sv: member_facts[sv].read_declared_roles() for sv in electing},
        electing,
        role_keys=role_keys,
        open_role_keys=open_role_keys,
        readings=absent_readings(get_index()),
    )
    if election.tied:
        return None
    elected = frozenset(election.members)
    dropped = frozenset(electing) - elected
    kept = [sv for sv in surviving_svs if sv not in dropped]
    if dropped:
        logger.info(
            "graph_confirm_resolve: dropped %d member(s) the role-class election reduces: %r",
            len(surviving_svs) - len(kept),
            [sv for sv in surviving_svs if sv in dropped],
        )
    return kept


@dataclass(frozen=True)
class _RoleBearingConfirmation:
    confirmed_svs: list[str]
    # None when the years asked lie outside the coverage horizon.
    plan: ReadPlan | None
    facets_by_sv: dict[str, list[Facet]]
    # None when the shape declares no destination role.
    destination_confirmed: set[str] | None
    coverage_index: CoverageIndex
    # Each member's lifetime facets when a range read serves no point.
    held_outside_years: dict[str, list[Facet]]
    dateless_plan: ReadPlan | None


def role_plan(
    confirmed_svs: Sequence[str],
    *,
    family: Sequence[str] = (),
    member_facts: Mapping[str, MemberFacts],
    names: Mapping[RoleAxis, str],
    subject_dcids: Sequence[str],
    origin_dcids: Sequence[str],
    bound_roles: BoundRoles,
    years: RoleYears,
    coverage_index: CoverageIndex,
    declared: DeclaredPolicies,
) -> ReadPlan:
    """Plan a role answer's preview read over `confirmed_svs`, on the years confirmation used. Role
    pairs are built only once counted and within the pair cap.
    """
    # A pair binds every role the shape places, bound or open, so an open origin reads one group per
    # provider, as the bulk read does.
    by_axis: dict[RoleAxis, Sequence[str]] = {
        "destination": subject_dcids,
        "origin": origin_dcids,
    }
    coverage_role: dict[RoleAxis, Role] = {"destination": "recipient", "origin": "donor"}
    role_names: dict[Role, str] = {
        coverage_role[axis]: names[axis] for axis in ("destination", "origin") if axis in names
    }
    entity_lists = [by_axis[axis] for axis in ("destination", "origin") if by_axis[axis]]
    entities = {
        names[axis]: list(by_axis[axis]) for axis in ("destination", "origin") if axis in names
    }
    time_period = list(years.listed) if years.listed is not None else None
    plan = plan_role_read(
        confirmed_svs,
        entity_lists,
        years=years.years,
        read_years=years.listed,
        candidates=lambda members: bulk_candidates(
            role_index_for_named_entities(
                members, entities, time_period=time_period, coverage_index=coverage_index
            ),
            members,
            bound=bound_roles,
            coverage_index=coverage_index,
            declared=declared,
        ),
        series_count=lambda members: pair_series_count(
            coverage_index,
            variables=members,
            bound=bound_roles,
            role_names=role_names,
            years=years,
        ),
        pair_series=lambda members: pair_series(
            coverage_index,
            variables=members,
            bound=bound_roles,
            role_names=role_names,
            years=years,
        ),
        member_probes=lambda members: member_probes(
            coverage_index, variables=members, bound=bound_roles
        ),
        roles=PlanRoles(bound=bound_roles, role_names=role_names, family=tuple(family)),
        declared=declared,
        elect=plan_election(coverage_index),
    )
    return in_elected_datasets(plan, member_facts)


def _confirm_role_bearing(
    *,
    names: dict[RoleAxis, str],
    subject_dcids: list[str],
    origin_dcids: Sequence[str],
    surviving_svs: list[str],
    bindings_admitted_dcids: tuple[str, ...],
    member_facts: dict[str, MemberFacts],
    declared: DeclaredPolicies,
    member_population_exact: bool,
    roles_unverified: bool,
    bound_values: dict[str, list[str]],
    discovering: bool,
    open_axis: RoleAxis | None,
    companion_open_axis: RoleAxis | None,
    date_request: DateRequest | None,
    coverage_snapshot: CoverageSnapshot,
    facet_label: str,
    within: Mapping[RoleAxis, frozenset[str]],
) -> Materialised | NoDataDraft | UnsupportedDraft | _RoleBearingConfirmation:
    """Confirm members against coverage at the anchor axis.

    A matching coverage row confirms a variable and facet, and all are kept.
    """

    destination = names.get("destination")
    if destination is None:
        if discovering and open_axis == "origin":
            return discover_role_scope(
                surviving_svs=surviving_svs,
                admitted_dcids=bindings_admitted_dcids,
                member_facts=member_facts,
                declared=declared,
                member_population_exact=member_population_exact,
                role_declaration_unverified=roles_unverified,
                open_flow_axis="origin",
                role_name=names["origin"],
                opposite_role_name=None,
                opposite_dcids=(),
                facet_filters=facet_axis_filters_from_bound_values(bound_values),
                date_request=date_request,
                coverage_snapshot=coverage_snapshot,
                facet_label=facet_label,
                within=within.get("origin"),
            )
        if subject_dcids or not origin_dcids:
            return NoDataDraft(reason="role_incompatible")
    elif not subject_dcids:
        destination_result = discover_role_scope(
            surviving_svs=surviving_svs,
            admitted_dcids=bindings_admitted_dcids,
            member_facts=member_facts,
            declared=declared,
            member_population_exact=member_population_exact,
            role_declaration_unverified=roles_unverified,
            open_flow_axis="destination",
            role_name=destination,
            opposite_role_name=names.get("origin"),
            opposite_dcids=origin_dcids,
            facet_filters=facet_axis_filters_from_bound_values(bound_values),
            date_request=date_request,
            coverage_snapshot=coverage_snapshot,
            facet_label=facet_label,
            within=within.get("destination"),
        )
        if companion_open_axis is not None and isinstance(destination_result, Materialised):
            destination_result.also_defaulted_axis = companion_open_axis
        return destination_result

    coverage_index = coverage_snapshot.index
    bound_roles: BoundRoles = {}
    if subject_dcids:
        bound_roles = {"recipient": frozenset(subject_dcids)}
    if origin_dcids:
        bound_roles = {**bound_roles, "donor": frozenset(origin_dcids)}

    # Confirm on the years the plan reads, so a member with data only outside them is not confirmed.
    years: RoleYears | None
    try:
        years = role_years(date_request, coverage_index.horizon)
    except NoYearsToRead:
        if asked_years(date_request) is None:
            return NoDataDraft(reason="no_observations", sv_dcids=surviving_svs)
        years = None
    except WindowTooLong as too_long:
        return scope_too_broad(axis=_anchor_axis(names), detail=str(too_long))

    facet_metadata = coverage_index.facet_metadata
    # Judge an index-family member on its elected dataset's facets, which the mint serves, before
    # any window narrows them.
    datasets = elected_datasets(member_facts)
    lifetime = check_minted_role_members(
        coverage_index, minted=surviving_svs, member_facts=member_facts, bound=bound_roles
    )
    confirmed_svs: list[str] = []
    facets_by_sv: dict[str, list[Facet]] = {}
    destination_confirmed: set[str] = set()
    plan: ReadPlan | None = None
    if years is not None:
        first_year, last_year = years.bounds
        coverage_by_sv = {
            candidate.variable: candidate
            for candidate in coverage_index.filter_candidates(
                variables=surviving_svs,
                bound=bound_roles,
                first_year=first_year,
                last_year=last_year,
            )
        }
        for sv_dcid in surviving_svs:
            candidate = coverage_by_sv.get(sv_dcid)
            if candidate is None:
                continue
            facets = published(
                datasets,
                sv_dcid,
                (
                    facet_from_coverage(facet, facet_metadata.get(facet.facet_id))
                    for facet in candidate.facets
                ),
            )
            if not facets:
                continue
            destination_confirmed.add(sv_dcid)
            confirmed_svs.append(sv_dcid)
            facets_by_sv[sv_dcid] = facets
        plan = role_plan(
            confirmed_svs,
            family=surviving_svs,
            member_facts=member_facts,
            names=names,
            subject_dcids=subject_dcids,
            origin_dcids=origin_dcids,
            bound_roles=bound_roles,
            years=years,
            coverage_index=coverage_index,
            declared=declared,
        )

    held_outside_years: dict[str, list[Facet]] = {}
    if asked_years(date_request) is not None and (
        plan is None or not confirmed_svs or misses_judged_years(plan, date_request)
    ):
        held_outside_years = {
            sv: facets
            for sv, found in lifetime.items()
            if (facets := published(datasets, sv, found))
        }
    dateless_plan = (
        role_plan(
            [sv for sv in surviving_svs if sv in held_outside_years],
            family=surviving_svs,
            member_facts=member_facts,
            names=names,
            subject_dcids=subject_dcids,
            origin_dcids=origin_dcids,
            bound_roles=bound_roles,
            years=role_years(None, coverage_index.horizon),
            coverage_index=coverage_index,
            declared=declared,
        )
        if held_outside_years
        else None
    )
    return _RoleBearingConfirmation(
        held_outside_years=held_outside_years,
        dateless_plan=dateless_plan,
        confirmed_svs=confirmed_svs,
        plan=plan,
        facets_by_sv=facets_by_sv,
        destination_confirmed=destination_confirmed if destination is not None else None,
        coverage_index=coverage_index,
    )


@dataclass
class AdmittedPopulation:
    """The admitted member population. `names` maps flow axes to the survivors' agreed roles."""

    surviving_svs: list[str]
    member_facts: dict[str, MemberFacts]
    names: dict[RoleAxis, str]
    bindings_admitted: int
    bindings_admitted_dcids: tuple[str, ...]
    roles_unverified: bool
    member_population_exact: bool
    open_axes: frozenset[RoleAxis]
    """The open axes the identity names as open roles."""


def admit_population(
    shape: ShapeDraft,
    *,
    query: FamilyQuery,
    bound_values: dict[str, list[str]],
    names: dict[RoleAxis, str],
    subject_dcids: list[str],
    origin_dcids: Sequence[str],
    open_role_keys: list[str],
    graph: EngineGraphClient,
    deadline: float | None,
) -> NoDataDraft | AdmittedPopulation:
    """Source, filter, rank and role-check this shape's members.

    One role class is elected under the bound roles, and `names` is recomputed from it. Where the
    index elected the family, open roles are the keys that joined that election, since only those
    guarantee the mint elects the same dataset and members. An empty population returns
    `NoDataDraft` with `variable_not_resolved`, `binding_mismatch`, `role_incompatible` or
    `role_signature_incompatible`.
    """

    constraint_values = _constraint_values(bound_values)

    member_facts, index_sourced = shape_member_facts(shape, query)
    if not member_facts:
        return NoDataDraft(reason="variable_not_resolved")

    # Discovery does not receive the `ShapeDraft`.
    member_population_exact = (
        index_sourced or shape.sv_arc_facts_complete or held_family_exact(shape)
    )

    surviving_svs = _filter_and_rank_surviving(member_facts, constraint_values)
    if not surviving_svs:
        if conflicts := _mint_conflicts(member_facts, constraint_values):
            return BoundValuesUnrealisable(conflicts=conflicts)
        # A value is still mismatched when some member fails only on bound properties.
        return NoDataDraft(
            reason=(
                "binding_mismatch"
                if any(
                    _constraints_resolve(member, excluding=constraint_values)
                    for member in member_facts.values()
                )
                else "variable_not_resolved"
            )
        )

    # Mint a key for every bound axis, including undeclared ones, so such a shape is
    # `role_incompatible`.
    minted_role_keys = [
        axis for axis, dcids in (("destination", subject_dcids), ("origin", origin_dcids)) if dcids
    ]

    roles_unverified = _refresh_declared_roles(
        surviving_svs,
        member_facts,
        index_sourced=index_sourced,
        minted_role_keys=minted_role_keys,
        open_role_keys=open_role_keys,
        graph=graph,
        deadline=deadline,
    )

    # Snapshot before role filtering.
    bindings_admitted = len(surviving_svs)
    bindings_admitted_dcids = tuple(surviving_svs)

    surviving_svs = _drop_undeclared_role_members(surviving_svs, member_facts, minted_role_keys)
    if not surviving_svs:
        return NoDataDraft(reason="role_incompatible")

    elected = elect_admitted_role_class(
        surviving_svs, member_facts, minted_role_keys, open_role_keys
    )
    if elected is None:
        return NoDataDraft(reason="role_signature_incompatible")
    surviving_svs = elected
    try:
        names = roles_by_axis(
            declared_role_signature({sv_dcid: member_facts[sv_dcid] for sv_dcid in surviving_svs})
        )
    except (RoleSignatureError, ValueError):
        return NoDataDraft(reason="role_signature_incompatible")

    joined = index_open_role_keys(query) if index_sourced else None
    minted_open_keys = open_role_keys if joined is None else joined
    return AdmittedPopulation(
        surviving_svs=surviving_svs,
        member_facts=member_facts,
        names=names,
        bindings_admitted=bindings_admitted,
        bindings_admitted_dcids=bindings_admitted_dcids,
        roles_unverified=roles_unverified,
        member_population_exact=member_population_exact,
        open_axes=frozenset(axis for axis in names if axis in minted_open_keys),
    )


def role_members_served(
    member_facts: dict[str, MemberFacts],
    bound_values: Mapping[str, Sequence[str]],
    role_keys: Collection[str],
    open_role_keys: Collection[str],
) -> list[str]:
    """The members an answer lists for a population the code index does not decide. Election ties
    stay.
    """
    holding = [sv for sv, member in member_facts.items() if _mint_admits(member, bound_values)]
    return elect_admitted_role_class(holding, member_facts, role_keys, open_role_keys) or holding


def zero_observation_carrier(
    *,
    surviving_svs: list[str],
    member_facts: dict[str, MemberFacts],
    bound_values: dict[str, list[str]],
    date_request: DateRequest | None,
    open_origin_dcids: frozenset[str] | None,
    roles_unverified: bool,
    bindings_admitted: int,
    bindings_admitted_dcids: tuple[str, ...],
    member_population_exact: bool,
    held_outside_years: Mapping[str, list[Facet]],
    dateless_plan: ReadPlan | None,
    open_axes: frozenset[RoleAxis],
) -> Materialised:
    """The result for an admitted population with no point in the years read.

    With data in other years it has the first such member, its gap and `available_at_place=True`,
    else one representative with no facets.
    """

    # Only a range can leave stored data outside the years read.
    years = asked_years(date_request)
    held = {
        sv: list(facets)
        for sv, facets in held_outside_years.items()
        if years is not None and any(f.obs_count > 0 for f in facets)
    }
    representative_sv = (
        next(iter(held)) if held else bind_aware_order(surviving_svs, member_facts, bound_values)[0]
    )
    return Materialised(
        sv_dcids=[representative_sv],
        facets_by_sv={representative_sv: held[representative_sv]} if held else None,
        has_data=False,
        coverage=CoverageBare(has_data=False, window=date_request.window if date_request else None),
        available_at_place=bool(held),
        window_gap=window_gap(dateless_plan, years) if held and years is not None else None,
        open_origin_dcids=open_origin_dcids,
        open_axes=open_axes,
        role_declaration_unverified=roles_unverified,
        member_facts=member_facts,
        population=MemberPopulation(
            admitted=bindings_admitted,
            admitted_dcids=bindings_admitted_dcids,
            confirmed=0,
            exact=member_population_exact,
        ),
    )


def _assemble_materialised(
    *,
    confirmed_svs: list[str],
    plan: ReadPlan,
    facets_by_sv: dict[str, list[Facet]],
    destination_confirmed: set[str] | None,
    open_origin_dcids: frozenset[str] | None,
    roles_unverified: bool,
    member_facts: dict[str, MemberFacts],
    bindings_admitted: int,
    bindings_admitted_dcids: tuple[str, ...],
    member_population_exact: bool,
    date_request: DateRequest | None,
    facet_label: str,
    obs_label: str,
    coverage_index: CoverageIndex,
    coverage_snapshot: CoverageSnapshot,
    open_axes: frozenset[RoleAxis],
) -> Materialised:
    form = CoverageForm(facet_label=facet_label, obs_label=obs_label, variables=True)
    coverage = answer_coverage(plan, form)

    headline = answer_headline(plan, coverage_index, date_request=date_request)

    return Materialised(
        sv_dcids=confirmed_svs,
        has_data=True,
        coverage=coverage,
        coverage_form=form,
        facets_by_sv=facets_by_sv,
        read_plan=plan,
        destination_confirmed=destination_confirmed,
        open_origin_dcids=open_origin_dcids,
        open_axes=open_axes,
        role_declaration_unverified=roles_unverified,
        member_facts=member_facts,
        headline=headline,
        coverage_stamp=coverage_snapshot.stamp,
        population=MemberPopulation(
            admitted=bindings_admitted,
            admitted_dcids=bindings_admitted_dcids,
            confirmed=len(confirmed_svs),
            exact=member_population_exact,
        ),
    )


def graph_confirm_resolve(
    *,
    shape: ShapeDraft,
    bindings: list[SlotBindingDraft],
    subject_dcids: list[str],
    origin_dcids: Sequence[str] | None = None,
    graph: EngineGraphClient,
    sdmx: EngineSdmxClient,
    date_request: DateRequest | None = None,
    deadline: float | None = None,
    facet_label: str = "sources",
    obs_label: str = "observations",
    discover_scope: bool = False,
    open_axes: frozenset[RoleAxis] = frozenset(),
    coverage_snapshot: CoverageSnapshot,
    within: Mapping[RoleAxis, frozenset[str]] | None,
) -> Materialised | NoDataDraft | UnsupportedDraft:
    """Filter a role-bearing shape's members by bound values, then confirm observations.

    A shape declaring no role raises `ValueError`, and `sdmx` is unused. One coverage snapshot gives
    both index and stamp, so an artefact swap cannot split them. An unbound axis in `open_axes` is
    only a preference in the election, since recall is a sample. `within` limits discovery to listed
    members. A bound destination with no observations returns an unavailable `Materialised` with
    empty facets.
    """

    if not is_role_bearing(shape):
        raise ValueError(
            f"shape {shape.shape_id!r} declares no role; a standard shape resolves through "
            "standard_resolve"
        )
    origin_dcids = list(origin_dcids or [])
    names = role_names_by_axis(shape)
    # Survivors' scope can only widen the shape's, so refuse early only when nothing could be
    # confirmed or discovered.
    if (
        not _may_bind_an_entity(names, subject_dcids=subject_dcids, origin_dcids=origin_dcids)
        and not _decide_scope(
            discover_scope=discover_scope,
            names=names,
            subject_dcids=subject_dcids,
            origin_dcids=origin_dcids,
        ).discovering
    ):
        return _no_subject_outcome(names=names)

    bound_values = bound_values_from_bindings(bindings)

    bound_axes: list[RoleAxis] = [
        axis
        for axis, dcids in (("destination", subject_dcids), ("origin", origin_dcids))
        if axis in names and dcids
    ]
    open_role_keys: list[str] = sorted(frozenset(open_axes).difference(bound_axes))
    admitted = admit_population(
        shape,
        query=shape_query(shape, bindings, bound_axes, open_role_keys=open_role_keys),
        bound_values=bound_values,
        names=names,
        subject_dcids=subject_dcids,
        origin_dcids=origin_dcids,
        open_role_keys=open_role_keys,
        graph=graph,
        deadline=deadline,
    )
    if not isinstance(admitted, AdmittedPopulation):
        return admitted
    elected_open_axes = admitted.open_axes
    surviving_svs = admitted.surviving_svs
    # The request deadline bound to the context bounds the read.
    declared = read_declared_policies(graph, surviving_svs, deadline=None)
    member_facts = admitted.member_facts
    names = admitted.names
    # An optional role only a dropped breakdown declared opens no axis.
    scope = _decide_scope(
        discover_scope=discover_scope,
        names=names,
        subject_dcids=subject_dcids,
        origin_dcids=origin_dcids,
    )
    if (
        not _binds_an_entity(names, subject_dcids=subject_dcids, origin_dcids=origin_dcids)
        and not scope.discovering
    ):
        return _no_subject_outcome(names=names)
    bindings_admitted = admitted.bindings_admitted
    bindings_admitted_dcids = admitted.bindings_admitted_dcids
    roles_unverified = admitted.roles_unverified
    member_population_exact = admitted.member_population_exact

    confirmation = _confirm_role_bearing(
        names=names,
        subject_dcids=subject_dcids,
        origin_dcids=origin_dcids,
        surviving_svs=surviving_svs,
        bindings_admitted_dcids=bindings_admitted_dcids,
        member_facts=member_facts,
        declared=declared,
        member_population_exact=member_population_exact,
        roles_unverified=roles_unverified,
        bound_values=bound_values,
        discovering=scope.discovering,
        open_axis=scope.open_axis,
        companion_open_axis=scope.companion_open_axis,
        date_request=date_request,
        coverage_snapshot=coverage_snapshot,
        facet_label=facet_label,
        within=within or {},
    )
    if not isinstance(confirmation, _RoleBearingConfirmation):
        # A no-data outcome over elected members includes their open axes too.
        if isinstance(confirmation, Materialised) or (
            isinstance(confirmation, NoDataDraft) and confirmation.sv_dcids
        ):
            confirmation.open_axes = elected_open_axes
        return confirmation
    confirmed_svs = confirmation.confirmed_svs
    plan = confirmation.plan
    coverage_index = confirmation.coverage_index

    # Read all survivors, since provider membership can exist without destination confirmation.
    open_origin_dcids: frozenset[str] | None = None
    if scope.role_open_origin:
        open_origin_dcids = coverage_index.open_axis(
            variables=surviving_svs, axis="donor", bound={"recipient": frozenset(subject_dcids)}
        )

    # Data in other years makes this an answer about the window.
    if plan is None or not confirmed_svs or misses_judged_years(plan, date_request):
        return zero_observation_carrier(
            surviving_svs=surviving_svs,
            member_facts=member_facts,
            bound_values=bound_values,
            date_request=date_request,
            open_origin_dcids=open_origin_dcids,
            roles_unverified=roles_unverified,
            bindings_admitted=bindings_admitted,
            bindings_admitted_dcids=bindings_admitted_dcids,
            member_population_exact=member_population_exact,
            held_outside_years=confirmation.held_outside_years,
            dateless_plan=confirmation.dateless_plan,
            open_axes=elected_open_axes,
        )

    return _assemble_materialised(
        confirmed_svs=confirmed_svs,
        plan=plan,
        facets_by_sv=confirmation.facets_by_sv,
        destination_confirmed=confirmation.destination_confirmed,
        open_origin_dcids=open_origin_dcids,
        roles_unverified=roles_unverified,
        member_facts=member_facts,
        bindings_admitted=bindings_admitted,
        bindings_admitted_dcids=bindings_admitted_dcids,
        member_population_exact=member_population_exact,
        date_request=date_request,
        facet_label=facet_label,
        obs_label=obs_label,
        coverage_index=coverage_index,
        coverage_snapshot=coverage_snapshot,
        open_axes=elected_open_axes,
    )
