"""Re-read member arcs and verify their shared five-tuple and shape."""

from __future__ import annotations

from dataclasses import replace
from typing import cast

from dfo_apis.search.families.series.facts import read_five_tuple, value_for
from dfo_apis.search.families.shape import identity_shape_for
from dfo_apis.search.families.values.bound_values import (
    shape_member_facts,
)
from dfo_apis.search.families.values.group_ids import group_shape_id
from dfo_apis.search.families.values.measure_election import (
    elect_measure_family,
    identity_names_measure_family,
    identity_query,
    index_decides_membership,
)
from dfo_apis.search.families.values.measure_families import (
    synthetic_shape_for_identity,
)
from dfo_apis.search.models.parts.envelope import Warning
from dfo_apis.search.models.parts.warning_codes import MEMBERS_ABSENT_FROM_GRAPH
from dfo_apis.search.models.terms.identity import IdentityShapeSchema
from dfo_apis.search.retrieval.graph_reads.derive import member_group_class
from dfo_apis.search.runtime.errors import (
    EngineInfraError,
    EngineInputError,
    FamilyNotResolvableError,
    MembershipTooBroadError,
    RoleSignatureError,
)
from dfo_data_tools.indexes.code_index.model.shared import get_index, get_measure_index
from dfo_data_tools.indexes.code_index.views.members import FamilyQuery, bind_slot_value
from dfo_data_tools.platform.vocabulary.arc_markers import UNRESOLVED_NODE
from dfo_data_tools.platform.wire.named import named_capped
from search.engine.envelope import now_ms
from search.engine.region.definition_request import _identity_slots_to_wire
from search.engine.region.definition_results import _no_data_region, _scope_too_broad_region
from search.engine.region.definition_state import _DefinitionState
from search.engine.region.result import RegionResult


def _family_measurement_qualifier(arcs: dict) -> str | None:
    value = value_for(arcs, "measurementQualifier")
    if value is not None:
        return value
    nodes = arcs.get("measurementQualifier", {}).get("nodes", [])
    return UNRESOLVED_NODE if nodes else None


def _index_family_members(state: _DefinitionState, query: FamilyQuery) -> list[str] | RegionResult:
    """The family's indexed rows for an index-decided identity, or `no_matching_slice` when none."""
    # A synthetic shape has no members, so it must not read as an exact elected set, whose empty
    # members `shape_member_facts` would return.
    shape = replace(
        synthetic_shape_for_identity(cast(IdentityShapeSchema, state.inp.identity.shape)),
        sv_arc_facts_complete=False,
    )
    members, _index_sourced = shape_member_facts(shape, query)
    if not members:
        return _no_data_region("no_matching_slice")
    return list(members)


def _elected_members(state: _DefinitionState) -> list[str] | RegionResult:
    """Elect the members of the posted identity's family as the Datasets mint does, or return its
    refusal.

    An index family with no row and a settled walk with no member return `no_matching_slice`, where
    the mint refuses `spec_not_exportable`. A walk past its deadline or a failed graph read raises
    and fails the request. A walk that runs the full read raises `state.deadline` to the bound it
    ran to, so later phases share that bound.
    """
    identity = state.inp.identity
    query = identity_query(identity)
    if identity_names_measure_family(identity, get_measure_index().axes):
        index = get_index()
        election = elect_measure_family(
            synthetic_shape_for_identity(cast(IdentityShapeSchema, identity.shape)),
            index,
            get_measure_index().axes,
            query,
        )
        if election is None:
            return _no_data_region()
        # The index family with the elected values bound equals the mint's family for the Spec
        # stated with them. The elected partition's rows declare only slot keys, so every forced
        # axis has a slot.
        forced = election.forced
        state.measure_elected_properties = frozenset(prop for prop, _value in forced)
        for prop, value in forced:
            query = bind_slot_value(index, query, prop, value)
        return _index_family_members(state, query)
    if index_decides_membership(identity):
        return _index_family_members(state, query)
    if state.role_class_walks is None:
        raise EngineInfraError(
            "materialise graph client not initialised; cannot elect the members of a "
            "standard identity"
        )
    try:
        walked = state.role_class_walks.family(query, (), deadline=state.deadline)
    except RoleSignatureError:
        return _no_data_region("role_signature_incompatible")
    except FamilyNotResolvableError:
        return _no_data_region("variable_not_resolved")
    except MembershipTooBroadError as exc:
        return _scope_too_broad_region(state.inp.identity, str(exc))
    if walked.value is None:
        return _no_data_region("no_matching_slice")
    group = walked.value.group
    if group.full_read and walked.value.bound is not None:
        state.deadline = walked.value.bound
    return [member.stat_var for member in group.members]


def _members_absent_warning(absent: list[str]) -> Warning:
    return Warning(
        code=MEMBERS_ABSENT_FROM_GRAPH,
        severity="warn",
        message=(
            f"{len(absent)} of the series this definition holds are not in the graph, so the "
            f"answer leaves them out: {named_capped(absent)}"
        ),
    )


def _phase_reread_arcs(state: _DefinitionState) -> RegionResult | None:
    """Elect the identity's members, verify their shared five-tuple and regenerate the shape.

    Members with no arcs in the graph drop under a warning, and `no_data` returns if none remain.
    Mixed five-tuples raise `request_invalid` and a regenerated shape mismatch raises
    `shape_mismatch` (422).

    The `walk` and `reread_arcs` timings are disjoint, so they sum to the phase's wall time.
    """
    t0 = now_ms()
    try:
        try:
            elected = _elected_members(state)
        finally:
            state.timing["walk"] = now_ms() - t0
        if isinstance(elected, RegionResult):
            return elected
        state.stat_var_dcids = elected

        arcs_map = state.graph.node_arcs_batch(state.stat_var_dcids)
        absent = [sv for sv in state.stat_var_dcids if arcs_map.get(sv) is None]
        if absent:
            state.warnings.append(_members_absent_warning(absent))
        state.stat_var_dcids = [sv for sv in state.stat_var_dcids if arcs_map.get(sv) is not None]
        if not state.stat_var_dcids:
            return _no_data_region(warnings=tuple(state.warnings))
        confirmed_arcs: dict[str, dict] = {sv: a for sv, a in arcs_map.items() if a is not None}
        state.confirmed_arcs = confirmed_arcs

        five_tuples = {sv: read_five_tuple(confirmed_arcs[sv]) for sv in state.stat_var_dcids}
        unique_fts = set(five_tuples.values())
        if len(unique_fts) > 1:
            detail = (
                "the identity's elected members span multiple five-tuple shapes; "
                "a candidate is one shape"
            )
            raise EngineInputError(
                detail,
                code="request_invalid",
            )

        ft = state.ft = next(iter(unique_fts))
        state.family_measurement_qualifiers = frozenset(
            _family_measurement_qualifier(arcs) for arcs in confirmed_arcs.values()
        )

        # Structural equality verifies the identity. The shape id comes from the members alone, as
        # derive gives it, so a resubmit keeps its answer's id.
        classes = [member_group_class(dcid, ft, arcs) for dcid, arcs in confirmed_arcs.items()]
        families = {family.properties if family else None for _role_bearing, family in classes}
        state.index_family = classes[0][1] if len(families) == 1 else None
        state.regenerated_shape_id = group_shape_id(
            ft,
            role_bearing=any(role_bearing for role_bearing, _family in classes),
            family=state.index_family,
        )
        regenerated_shape = identity_shape_for(
            pop_type_dcid=(ft.population_type or ""),
            meas_prop_dcid=(ft.measured_property or ""),
            stat_type_dcid=(ft.stat_type or ""),
            meas_qual_dcid=ft.measurement_qualifier,
            meas_denom_dcid=ft.measurement_denominator,
            meas_denom_unresolved=ft.denominator_unresolved,
        )

        if regenerated_shape != state.inp.identity.shape.model_dump(exclude_none=True):
            detail = "shape does not match the five-tuple of the identity's elected members"
            raise EngineInputError(
                detail,
                code="shape_mismatch",
                status=422,
                pointer="/input/identity/shape",
            )
        state.posted_slots = _identity_slots_to_wire(state.inp.identity.slots, confirmed_arcs)
        return None
    finally:
        state.timing["reread_arcs"] = now_ms() - t0 - state.timing["walk"]
