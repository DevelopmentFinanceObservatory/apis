from __future__ import annotations

import dataclasses
import functools
from collections.abc import Mapping, Sequence

from dfo_apis.search.families.identity_edit import population_members
from dfo_apis.search.families.series.member_facts import MemberFacts
from dfo_apis.search.families.shape import identity_shape_for, is_role_bearing
from dfo_apis.search.families.values.bound_values import shape_member_facts
from dfo_apis.search.families.values.measure_election import identity_query
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.models.response import Unsupported
from dfo_apis.search.models.terms.grammar import GraphRef, TimeWindow
from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
from dfo_apis.search.retrieval.materialise.results import (
    BoundValuesUnrealisable,
    Materialised,
    MaterialisedCandidates,
    NoDataDraft,
    UnsupportedDraft,
)
from dfo_apis.search.retrieval.plans.elected_dataset import (
    elected_datasets,
    published_by_stat_var,
)
from dfo_apis.search.retrieval.plans.read_plan import NoYearsToRead, PlanYears, role_years
from dfo_apis.search.runtime.errors import EngineInputError, raise_if
from dfo_data_tools.indexes.binding.catalogue import unit_lifted_reads
from dfo_data_tools.materialise.facets.candidates import role_bearing_facet_candidates_of
from dfo_data_tools.platform.vocabulary.declared_roles import axis_noun
from search.engine.envelope import now_ms
from search.engine.region.definition_request import (
    _facet_filter_from_bindings,
    _requested_window_for_id,
    _source_dcids_from_facets_provenance,
)
from search.engine.region.definition_state import _DefinitionState
from search.engine.region.grounding import _build_entity, memoised_labels, role_bindings
from search.engine.region.materialise_step import (
    NoDataMaterialise,
    UnsupportedMaterialise,
    interpret_materialised,
    run_materialise,
)
from search.engine.region.observations.entities import open_role_axis
from search.engine.region.place_context import settle_place, settled_shape
from search.engine.region.result import RegionResult
from search.engine.region.unrealisable import unbind_posted
from search.engine.spec_build import build_slot, build_unsupported_definition, pair_slot_drafts

type MaterialiseResult = Materialised | NoDataDraft | MaterialisedCandidates | UnsupportedDraft


def _raise_candidate_facet_refusal(state: _DefinitionState, draft: NoDataDraft) -> None:
    """Refuse a missing role-bearing facet before returning scoped no-data.

    Source admission can empty coverage before the later facet gate, and an unavailable pin must
    remain a client-correctable `facet_not_available`.
    """
    if (
        draft.reason != "no_observations"
        or not draft.sv_dcids
        or not is_role_bearing(state.shape_draft)
    ):
        return
    with unit_lifted_reads():
        member_facts, _index_sourced = shape_member_facts(
            state.shape_draft, identity_query(state.inp.identity)
        )
        try:
            years = role_years(state.date_request, state.coverage.index.horizon).years
            no_years = False
        except NoYearsToRead:
            years, no_years = None, True
        raise_role_candidate_refusal(
            state,
            draft.sv_dcids,
            member_facts=member_facts,
            role_bindings=state.place.roles.resolved_entities,
            years=years,
            no_years=no_years,
        )


def raise_role_candidate_refusal(
    state: _DefinitionState,
    sv_dcids: Sequence[str],
    *,
    member_facts: Mapping[str, MemberFacts] | None,
    role_bindings: Mapping[str, list[str]],
    years: PlanYears,
    no_years: bool = False,
) -> None:
    """Refuse a facet binding that no admitted candidate facet serves. A provenance pin is judged
    over lifetime candidates, method and unit over those in `years`.
    """
    # Imported here to avoid a cycle during region package initialisation.
    from search.engine.facet_refusals import candidate_facet_refusal

    datasets = elected_datasets(member_facts)
    facets = state.inp.identity.facets
    lifetime = published_by_stat_var(
        datasets,
        role_bearing_facet_candidates_of(
            stat_vars=sv_dcids, role_bindings=role_bindings, coverage=state.coverage.index
        ),
    )
    windowed = lifetime
    if {"measurementMethod", "unit"} & (facets or {}).keys():
        if no_years:
            windowed = {sv: [] for sv in lifetime}
        elif isinstance(years, TimeWindow):
            windowed = published_by_stat_var(
                datasets,
                role_bearing_facet_candidates_of(
                    stat_vars=list(lifetime),
                    role_bindings=role_bindings,
                    coverage=state.coverage.index,
                    first_year=years.start_year,
                    last_year=years.end_year,
                ),
            )
    raise_if(
        candidate_facet_refusal(
            state.graph,
            windowed,
            facets,
            provenance_facets_by_sv=lifetime,
            elected_units=state.elected_units,
            deadline=state.deadline,
        )
    )


def _graph_labels(graph: EngineGraphClient, dcids: Sequence[str]) -> list[str]:
    graph_labels = graph.node_labels_batch(list(dcids))
    return [graph_labels.get(dcid, dcid) for dcid in dcids]


def _draft_grounded_values(binding: SlotBindingDraft | None) -> list[GraphRef]:
    """Only `.ref` is read, so dcids serve as labels."""
    if binding is None or binding.kind not in ("value", "set"):
        return []
    return [GraphRef(ref=d, label=d) for d in binding.value_dcids]


def _unsupported_definition(state: _DefinitionState) -> dict[str, object]:
    roles = state.place.roles.roles
    id_slots = [
        build_slot(
            slot_draft,
            binding,
            _draft_grounded_values(binding),
            property_ref=(
                GraphRef(ref=slot_draft.property_dcid, label=slot_draft.property_dcid)
                if slot_draft.property_dcid
                else None
            ),
        )
        for slot_draft, binding in pair_slot_drafts(state.shape_draft.slot_keys, state.bindings)
    ]
    id_entities = [
        _build_entity(role, GraphRef(ref=dcid, label=dcid), None, {})
        for dcid, role in role_bindings(roles)
    ]
    return build_unsupported_definition(
        identity_shape_for(
            pop_type_dcid=state.shape_draft.pop_type_dcid,
            meas_prop_dcid=state.shape_draft.meas_prop_dcid,
            stat_type_dcid=state.shape_draft.stat_type_dcid,
            meas_qual_dcid=state.shape_draft.meas_qual_dcid,
            meas_denom_dcid=state.shape_draft.meas_denom_dcid,
            meas_denom_unresolved=state.shape_draft.meas_denom_unresolved,
        ),
        id_slots,
        identity_version=state.identity_version,
        entities=id_entities,
        open_roles=state.inp.identity.open_roles or (),
        requested_window=_requested_window_for_id(state.date_request),
    )


def _unsupported_region(
    state: _DefinitionState, code: str, *, pointer: str, detail: str
) -> RegionResult:
    return RegionResult(
        variable_text=None,
        status="unsupported",
        specs=(),
        no_data_reason=None,
        warnings=state.refusal_warnings(),
        timing_by_step={},
        unsupported=Unsupported(
            code=code,
            pointer=pointer,
            detail=detail,
            definition=_unsupported_definition(state),
        ),
    )


def _bound_facet_filter(state: _DefinitionState) -> None:
    _source_dcids = state.source_dcids = _source_dcids_from_facets_provenance(
        state.inp.identity.facets
    )
    state.facet_filter = _facet_filter_from_bindings(
        state.graph,
        _source_dcids,
        state.inp.identity.facets,
        deadline=state.deadline,
        plan=state.definition_plan,
    )


def _phase_materialise(state: _DefinitionState) -> RegionResult | None:
    """Materialise the representative `StatVar` over the place context.

    Returns a terminal result, or None to go on to `_phase_ground_build`. Bound values that no
    member has together are unbound, departing by name, and grounding refuses them. An open role the
    identity names and the members do not serve refuses `open_role_unavailable`.
    """
    resolved_entities = state.place.roles.resolved_entities

    def materialise() -> MaterialiseResult:
        return run_materialise(
            state.shape_draft,
            state.bindings,
            resolved_entities,
            identity_version=state.identity_version,
            graph=state.graph,
            sdmx=state.sdmx,
            date_request=state.date_request,
            deadline=state.deadline,
            place_dcids=state.place.probe_places,
            default_presence=state.place.presence_for(state.default_presence),
            open_axes=state.place.roles.open_axes,
            coverage=state.coverage,
            within=population_members(state.inp.populations),
        )

    t0 = now_ms()
    mat_result = materialise()
    while isinstance(mat_result, BoundValuesUnrealisable):
        unbind_posted(state, mat_result)
        mat_result = materialise()
    state.mat_result = mat_result
    state.timing["materialise"] = now_ms() - t0

    state.opposite_labels = memoised_labels(functools.partial(_graph_labels, state.graph))
    outcome = interpret_materialised(
        mat_result,
        boundary_roles=state.place.roles.roles,
        label_of=state.opposite_labels,
        warnings=state.warnings,
        # A resubmit has no request words, so it names no whole population.
        unnamed_wholes=(),
    )
    # Terminal before every other check, none of which applies to an unsupported draft.
    if isinstance(outcome, UnsupportedMaterialise):
        return _unsupported_region(
            state,
            outcome.code,
            pointer=outcome.pointer,
            detail=outcome.detail,
        )
    if isinstance(outcome, NoDataMaterialise):
        if isinstance(mat_result, NoDataDraft):
            _raise_candidate_facet_refusal(state, mat_result)
        return RegionResult(
            variable_text=None,
            status="no_data",
            specs=(),
            no_data_reason=outcome.reason,
            warnings=tuple(state.warnings),
            timing_by_step={},
            no_data_role_axis=(
                open_role_axis(state.shape_draft, resolved_entities)
                if outcome.reason == "no_observations"
                else None
            ),
        )
    assert isinstance(mat_result, Materialised)

    _bound_facet_filter(state)

    # Read the answer over the context its result settles.
    state.place = settle_place(state.place, mat_result, state.warnings)
    state.shape_draft = settled_shape(state.shape_draft, mat_result)

    # An unsettled family (`membership_unverified`) cannot name its total.
    if mat_result.family_total_absent is not None and not state.family_settled:
        mat_result = state.mat_result = dataclasses.replace(mat_result, family_total_absent=None)
    _refuse_unserved_open_roles(state, mat_result)
    return None


def _refuse_unserved_open_roles(state: _DefinitionState, mat_result: Materialised) -> None:
    """Refuse `open_role_unavailable` when the answer drops an open role the identity names.

    A posted identity is the whole definition, so answering without the role would give another
    `spec_id`.
    """
    unserved = sorted(frozenset(state.inp.identity.open_roles or ()) - mat_result.open_axes)
    if not unserved:
        return
    nouns = " or ".join(f"every {axis_noun(axis)}" for axis in unserved)
    raise EngineInputError(
        f"The identity asks for {nouns}, and the StatVars this definition elects "
        "give no series per member on that axis. A fresh search that asks "
        "for the role elects whatever definition serves it, if one does.",
        code="open_role_unavailable",
        status=422,
        pointer="/input/identity/open_roles",
    )
