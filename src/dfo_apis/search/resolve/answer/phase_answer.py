"""Mint the plan and set the part's status over the evidence materialisation read
(`_phase_outcome`).

Candidates come first, where the status rule offers readings beside the elected shape
(`resolution.resolve_candidates`). Else the elected shape's read answers: no data or
unsupported (`_no_data_answer`), or grounding (`_ground_elected_answer`) and the definite
Spec (`_assemble_definite_answer`). A bound unit is checked before grounding. Assembly
builds the Spec, applies no-data carve-outs, and attaches buffered or streamed options
and observations.
"""

from __future__ import annotations

import asyncio
import dataclasses
import functools
from collections.abc import Callable
from typing import cast

from dfo_apis.search.families.values.measure_election import (
    served_open_axes,
    slot_expansions,
)
from dfo_apis.search.families.values.walked_members import (
    apply_declaration_version,
    apply_slot_expansions,
)
from dfo_apis.search.models.parts.warning_codes import (
    NO_MEMBER_ASSERTS_BOUND_PROPERTIES,
    NO_MEMBER_HAS_DATA_AT_PLACE,
)
from dfo_apis.search.models.spec.spec import (
    NearestRealSpec,
    Spec,
)
from dfo_apis.search.models.terms.entity import (
    Entity,
)
from dfo_apis.search.models.terms.grammar import (
    Slot,
)
from dfo_apis.search.reading.words.unit_text import with_unit_lexicon_version
from dfo_apis.search.resolve.answer.candidates.phase_place_materialise import (
    _nearest_real_for,
    note_denominator_unverified,
    refuse_unserved_quantity,
)
from dfo_apis.search.resolve.answer.candidates.resolution import resolve_candidates
from dfo_apis.search.resolve.answer.closing import (
    _drop_related_read,
    component_reads,
    failed_closed,
    finished_scope,
)
from dfo_apis.search.resolve.answer.composite_answer import CompositeRelaunch
from dfo_apis.search.resolve.answer.definite_answer import (
    _answer_unit_filter,
    _decide_answer_scope,
    _DefiniteCoverage,
    _DefiniteSetup,
    _DefiniteSpec,
    _fetch_definite_observations,
    _gather_definite_coverage,
    _install_filtered_answer,
    _over_answer_years,
    _preview_reader,
    _runs_unit_conversion,
    _start_assemble_definite,
)
from dfo_apis.search.resolve.answer.phase_shared import (
    UNIT_CONVERSION_REFUSALS,
    code_unit_unservable,
    unit_conversion_refusal,
    withdraw_typed_unit,
)
from dfo_apis.search.resolve.answer.reading import (
    named_entity_data,
    roles_read,
)
from dfo_apis.search.resolve.answer.refusals import (
    _unsupported,
    national_currency_refusal,
)
from dfo_apis.search.resolve.election.requirements import answer_terms, refusal_terms, settle_answer
from dfo_apis.search.resolve.facets.arcs import (
    inapplicable_slots_from_member_facts,
    unresolved_slots_from_member_facts,
)
from dfo_apis.search.resolve.facets.convertibility import (
    convertible_answer,
    decide_spec_unit,
    elected_unit_refs,
    survivor_declared_roles,
)
from dfo_apis.search.resolve.facets.filters import (
    FacetAdmission,
    answer_facets,
    filter_answer,
)
from dfo_apis.search.resolve.facets.scope import (
    build_scope,
    fetch_scope_members,
    scope_axis,
    stated_scope_members,
)
from dfo_apis.search.resolve.facets.scope_decision import (
    ScopeDecision,
)
from dfo_apis.search.resolve.facets.un_system import member_labels
from dfo_apis.search.resolve.grounding.ground import (
    _build_entity,
    _ground_answer,
    build_identity_entities,
    check_breakdown_settled,
    requested_window_from_date_request,
)
from dfo_apis.search.resolve.grounding.materialise_step import (
    family_total_absent_departure,
    lone_breakdown_absent,
)
from dfo_apis.search.resolve.grounding.observations.dispatch import (
    _attach_observations,
)
from dfo_apis.search.resolve.grounding.observations.entities import (
    _observation_entities,
    open_role_axis,
    scope_axis_dcids,
)
from dfo_apis.search.resolve.grounding.related_read import (
    start_answer_related_read,
    with_related,
)
from dfo_apis.search.resolve.grounding.state import (
    ResolveState,
)
from dfo_apis.search.resolve.grounding.state_records import (
    AnswerMark,
    MeasureFamily,
    MintedComposite,
    raised_facts,
    whole_totals_as_read,
)
from dfo_apis.search.resolve.options.coverage import (
    counted_slot_options,
    measure_served_counter,
)
from dfo_apis.search.resolve.options.relaunch import _relaunch_place_options, _relaunch_slot_options
from dfo_apis.search.resolve.places.place_roles import request_named_groups
from dfo_apis.search.resolve.records.envelope import _emit_step, now_ms
from dfo_apis.search.resolve.records.probe_results import (
    _ObsProbeResult,
)
from dfo_apis.search.resolve.records.result import RegionResult, answered_roles
from dfo_apis.search.resolve.records.spec.spec_build import (
    build_spec,
)
from dfo_apis.search.resolve.records.spec.spec_parts import (
    bind_when_slot,
    build_shape_model,
    build_stat_vars,
)
from dfo_apis.search.retrieval.materialise.results import (
    Materialised,
    NoDataDraft,
    UnsupportedDraft,
)
from dfo_apis.search.retrieval.plans.elected_dataset import elected_datasets
from dfo_apis.search.retrieval.plans.read_plan import plan_probes
from dfo_apis.search.retrieval.units.conversion import (
    bound_prices,
    counted_conversion,
    served_prices,
    with_unit_conversion,
)
from dfo_apis.search.retrieval.units.conversion_catalogue import current_conversion_catalogue
from dfo_apis.search.retrieval.units.unit_refs import unit_currency, unit_prices
from dfo_apis.search.runtime.errors import EngineInfraError
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.materialise.vocabulary.errors import (
    DefaultFacetUndefinedError,
    FacetBindingUnsupportedError,
    FacetNotAvailableError,
)


async def _decide_bound_unit_convertibility(
    state: ResolveState, mat_result: Materialised
) -> RegionResult | None:
    """Check a request-form unit once per `StatVar` before grounding or observation fetch.

    Map ``RecipeNotDeclaredError`` to ``recipe_not_declared``, ``RateCoverageGapError`` to
    ``rate_coverage_gap``, ``NonCurrencyUnitError`` to ``facet_binding_unsupported``, and
    missing-facet errors to ``facet_not_available``. A conversion refusal of the raw-text
    door's typed unit phrase withdraws the request instead (`withdraw_typed_unit`), and the
    leg answers unconverted. Missing clients raise
    ``EngineInfraError``. Ref-form and unbound units are no-ops. Success stores selections
    on ``state``. Recipe errors retain their cause.
    """
    if state.unit_request is None:
        return None
    if state.materialise_graph is None or state.materialise_sdmx is None:
        raise EngineInfraError(
            "materialise graph/sdmx client not initialised; cannot decide this "
            "bound unit request's own convertibility"
        )
    # Reuse discovered members so unit decisions and observation fetches probe the same scope.
    _decision_destination_dcids, _decision_origin_dcids = scope_axis_dcids(
        mat_result, state.place.probe_places
    )
    _decision_role_bindings, _ = _observation_entities(
        state.shape_draft,
        destination_dcids=_decision_destination_dcids,
        destination_dcid=state.place.roles.obs_destination_dcid,
        origin_dcids=_decision_origin_dcids or state.place.roles.origin_dcids,
    )
    # With no probe entity, the later bound-unit gate returns ``facet_not_available``.
    if not _decision_role_bindings:
        return None
    _declared_roles = survivor_declared_roles(mat_result)
    try:
        _decided_selections = await asyncio.to_thread(
            decide_spec_unit,
            mat_result.sv_dcids,
            unit_request=state.unit_request,
            role_bindings=_decision_role_bindings,
            declared_roles=_declared_roles,
            # The plan's years. Unit-filtered coverage is computed afterwards.
            years=mat_result.preview_years,
            graph=state.materialise_graph,
            sdmx=state.materialise_sdmx,
            coverage=state.coverage.index,
            # The decision ranks the candidates the answer's plan elects from.
            probes=plan_probes(mat_result.read_plan),
            datasets=elected_datasets(mat_result.member_facts),
            deadline=state.deadline,
        )
        # Share this election with coverage narrowing and observation fetches. Repeating it
        # would repeat the graph/SDMX read.
        state.unit_elected_selections = _decided_selections
    except UNIT_CONVERSION_REFUSALS as exc:
        if withdraw_typed_unit(state, exc):
            return None
        return unit_conversion_refusal(state, exc, unit_request=state.unit_request)
    except (FacetNotAvailableError, DefaultFacetUndefinedError):
        # No eligible facet exists on at least one axis.
        return state.no_data("facet_not_available", llm_usage=state.var_usage)
    return None


async def _ground_elected_answer(state: ResolveState) -> RegionResult | None:
    """Check bound-unit convertibility, then ground facets, slots, refs, and entities.

    Recompute slot status from resolved member facts. Assembly builds the Spec.
    """
    # The phase spine narrows this result to ``Materialised``. The attribute loses that
    # narrowing here.
    mat_result = cast(Materialised, state.mat_result)
    # A request whose years only a conversion's period can narrow reads its related
    # measures beside the unit decision. A trailing request reads them once it has settled
    # its years (`_over_answer_years`).
    if state.date_request is None or state.date_request.trailing is None:
        start_answer_related_read(state, mat_result)

    early = await _decide_bound_unit_convertibility(state, mat_result)
    if early is not None:
        # A refusal states no related measures, so the read started for them stops.
        _drop_related_read(state)
        return early

    t0 = now_ms()

    # Coverage, the headline and the preview's read plan take the same filter once, before
    # any election (`filter_answer`): per-`StatVar` unit elections for a unit request, else the
    # literal unit filter, else the twin cluster's currency. A `series` code's pin has the
    # reads to its unit (`pipeline_phases._unit_hold`), and a national-currency pin refuses a plan
    # it cannot serve place by place (`phase_shared.code_unit_unservable`).
    if state.unit_request is not None:
        _admission = FacetAdmission(
            elected_units=elected_unit_refs(state.unit_elected_selections or {})
        )
    else:
        _admission = FacetAdmission(axes=_answer_unit_filter(state, mat_result))
    try:
        if unservable := code_unit_unservable(state, mat_result.read_plan):
            raise unservable
        _filtered = filter_answer(
            mat_result,
            _admission,
            date_request=state.date_request,
            coverage_index=state.coverage.index,
        )
    except (FacetNotAvailableError, FacetBindingUnsupportedError) as exc:
        _drop_related_read(state)
        return national_currency_refusal(state, exc)
    state.date_request = _filtered.date_request
    mat_result, _filtered = _over_answer_years(state, mat_result, _filtered, _admission)
    _install_filtered_answer(state, mat_result, _filtered)

    # A member contains data at the place but no point in the years read: the answer is
    # ``no_observations`` for the window, and `state.no_data` includes the `year_unavailable`
    # fact the carrier's gap gives, naming the years asked and the span the indicator covers. The
    # registry's gates name no window case, so the answer has no flagged match. The answer
    # reads the selected member, so one that is not its family's total warns as an answer
    # showing it does. An unbound qualifier ranks first, and its refusal flags the grounded
    # Spec (`_assemble_carve_outs`).
    if mat_result.window_gap is not None and not refusal_terms(
        state, state.shape_draft, state.bindings
    ):
        if mat_result.family_total_absent is not None:
            state.depart(
                *family_total_absent_departure(
                    mat_result.family_total_absent,
                    spec=None,
                    variable_text=state.variable,
                    label_of=state.label_dcids,
                )
            )
        return state.no_data(
            "no_observations",
            nearest_real=await _nearest_real_for(state),
            llm_usage=state.var_usage,
        )

    # A bound unit's conversion runs over the filtered plan once, where the bound-unit gate
    # will read it (`_runs_unit_conversion`), so coverage, the headline and the plan leave
    # out the rows it omits before grounding reads them (`convertible_answer`). The gate
    # reports its outcome. A carve-out answers from the plan as filtered.
    if await asyncio.to_thread(_runs_unit_conversion, state, mat_result, _filtered.plan):
        _converted, state.unit_coverage = await asyncio.to_thread(
            convertible_answer,
            mat_result,
            _filtered,
            state.unit_elected_selections,
            graph=state.materialise_graph,
            sdmx=state.materialise_sdmx,
            rate_cache=state.rate_cache,
            dated_facets=state.graph,
            deadline=state.deadline,
            date_request=state.date_request,
            coverage_index=state.coverage.index,
        )
        if _converted is not _filtered:
            _filtered = _converted
            state.unit_gate_plan = _filtered.plan
            _install_filtered_answer(state, mat_result, _filtered)

    # The preview converts by the unit request once units are elected per `StatVar`.
    _converted_by = state.unit_request if state.unit_elected_selections is not None else None
    grounding_result = await asyncio.to_thread(
        _ground_answer,
        state.shape_draft,
        state.bindings,
        mat_result.sv_dcids,
        # The answer lists the totals its read bound on axes the part leaves out, as a
        # resubmit of its composite lists them, and its identity leaves them out.
        roles_read(state.place.roles.roles, state.reading),
        state.graph,
        # The filtered plan names the sources: under a unit request, the facets it serves
        # in the elected units. A conversion preview may read facets outside it.
        _filtered.plan,
        state.entity_label_text_by_dcid,
        unit_request=_converted_by,
        member_facts=mat_result.member_facts,
        open_axes=state.place.roles.open_axes,
    )

    (
        five_tuple_refs,
        role_refs,
        slots,
        slot_key_models,
        sv_refs,
        entity_objects_data,
        source_refs,
        slot_options,
        _draft_inapplicable_slots,  # unused: draft-kind-derived, see below for why
        _ground_warnings,
        labels,
    ) = grounding_result
    state.slots = slots
    state.source_refs = source_refs
    # A unit outside the `Currency<ISO>` convention reads the graph's currency units.
    state.answer_facets = await asyncio.to_thread(
        answer_facets,
        _filtered.plan,
        labels,
        bound_axes=state.bound_facet_axes,
        request_basis=state.unit_request_basis,
        unit_request=_converted_by,
        currency_of=functools.partial(unit_currency, state.graph, deadline=state.deadline),
        prices_of=functools.partial(unit_prices, state.graph, deadline=state.deadline),
        qualifier=state.shape_draft.meas_qual_dcid,
        member_facts=mat_result.member_facts,
    )
    state.slot_options = slot_options
    state.warnings.extend(_ground_warnings)

    # Resolved member facts describe the materialised population. Index-sourced shapes can
    # include members absent from ``shape_draft.sv_arc_facts``. Empty ``sv_dcids`` yields no
    # inapplicable slots. Add dropped measure axes after member-derived slots.
    inapplicable_slots = (
        inapplicable_slots_from_member_facts(
            slots=slots,
            sv_dcids=mat_result.sv_dcids,
            member_facts=mat_result.member_facts or {},
        )
        if mat_result.sv_dcids
        else []
    )
    already_inapplicable = set(inapplicable_slots)
    inapplicable_slots = inapplicable_slots + [
        axis for axis in state.measure_dropped_axes if axis not in already_inapplicable
    ]
    state.inapplicable_slots = inapplicable_slots
    unresolved_slots = (
        unresolved_slots_from_member_facts(
            slots=slots,
            sv_dcids=mat_result.sv_dcids,
            member_facts=mat_result.member_facts or {},
        )
        if mat_result.sv_dcids
        else []
    )
    state.unresolved_slots = unresolved_slots

    # Shape counts use admitted members until `build_spec` restates them as the family's
    # where it states the mint's family digest. Elected `StatVar` refs are representatives. A
    # missing population occurs only for hand-built ``Materialised`` results and uses the
    # fallback.
    shape_model = build_shape_model(
        state.shape_draft,
        slot_key_models,
        five_tuple_refs,
        member_count=(
            mat_result.population.admitted if mat_result.population is not None else len(sv_refs)
        ),
        members=mat_result.served_members,
    )
    state.shape_model = shape_model

    # Build from resolved member facts, which can include index-sourced statistical variables.
    stat_vars = build_stat_vars(
        sv_refs,
        state.shape_draft.shape_id,
        slots,
        # The filtered plan dates each `StatVar`, as it names the sources.
        plan=_filtered.plan,
        destination_confirmed=mat_result.destination_confirmed,
        member_facts=mat_result.member_facts or {},
    )
    state.stat_vars = stat_vars

    entity_objects: list[Entity] = [
        _build_entity(role_draft, entity_ref, entity_type_ref, role_refs)
        for role_draft, entity_ref, entity_type_ref in entity_objects_data
    ]
    state.entity_objects = entity_objects
    # Hash the same role-dispatched entities presented in the response, but the totals the
    # read bound, which the request did not name.
    identity_entities = build_identity_entities(
        named_entity_data(entity_objects_data, state.reading), role_refs
    )
    state.identity_entities = identity_entities

    state.timing["answer"] = now_ms() - t0
    await _emit_step(
        state.emit,
        state.variable_index,
        "answer",
        ms=state.timing["answer"],
    )


def _build_definite_spec(
    state: ResolveState,
    mat_result: Materialised,
    slots: list[Slot],
    setup: _DefiniteSetup,
    coverage: _DefiniteCoverage,
) -> _DefiniteSpec:
    """Build the scope and Spec from materialised data, coverage, and resolve state."""
    # A defaulted or discovered scope lists the members the filtered plan serves, the ones
    # coverage counts.
    scope = None
    scope_member_dcids = stated_scope_members(mat_result, state.elected_plan)
    if scope_member_dcids is not None:
        scope_labels, scope_types = fetch_scope_members(scope_member_dcids, graph=state.graph)
        scope = build_scope(scope_axis(mat_result), scope_member_dcids, scope_labels, scope_types)

    # Assemble the Spec from the expanded slots (`_assemble_definite_answer`).
    # Grounding reads the family before assembly starts.
    measure_partition, measure_siblings = cast(MeasureFamily, state.measure_family)
    served_member_facts = mat_result.member_facts or {}
    served_members = [served_member_facts[dcid] for dcid in mat_result.sv_dcids]
    # Record served values for every open constraint axis.
    open_axis_facts = served_open_axes(
        state.bindings,
        mat_result.sv_dcids,
        served_member_facts,
        value_labels=state.shape_draft.value_labels or {},
    )
    minted = coverage.minted
    spec = build_spec(
        composite=None if minted is None else minted.mint,
        shape=state.shape_model,
        slots=slots,
        stat_vars=state.stat_vars,
        entities=state.entity_objects,
        coverage=state.elected_coverage,
        plan=state.elected_plan,
        pin_scope=state.pin_scope,
        headline=state.elected_headline,
        coverage_index=state.coverage.index,
        coverage_stamp=mat_result.coverage_stamp,
        scope=scope,
        default_reading=state.default_reading,
        stated_form=state.stated_form,
        resolved_sources=state.source_refs,
        facets=state.answer_facets,
        # The confirmed count is exact unless measured over a capped recall sample. A
        # missing population occurs only on hand-built materialised results.
        stat_vars_member_count=(
            mat_result.population.confirmed if mat_result.population is not None else None
        ),
        stat_vars_member_count_exact=(
            mat_result.population.member_count_exact if mat_result.population is not None else True
        ),
        walked=state.walked,
        slot_options=coverage.slot_options,
        entity_options=coverage.entity_options,
        facet_options=coverage.facet_options,
        available_at_place=setup.available_at_place,
        confidence=setup.confidence,
        requested_window=requested_window_from_date_request(state.date_request),
        identity_entities=state.identity_entities,
        open_roles=mat_result.open_axes,
        inapplicable_slots=state.inapplicable_slots,
        unresolved_slots=state.unresolved_slots,
        # Use qualifier bindings after election vetting and repair.
        text_recognized_properties=state.text_recognized_properties,
        grouped_properties=state.grouped_properties,
        # The trace is judged under the unit request the answer is served under, as its
        # carve-outs judge it (`settle_answer`).
        query_qualifiers=answer_terms(
            state,
            state.shape_draft,
            state.bindings,
            served=bound_prices(setup.facet_bindings),
        ),
        facet_bindings=setup.facet_bindings,
        # Record properties forced by measure election.
        measure_elected_properties=state.measure_elected_properties,
        defaulted_properties=state.defaulted_properties,
        measure_partition=measure_partition,
        measure_siblings=measure_siblings,
        open_axis_facts=open_axis_facts,
        role_axis_facts=setup.role_axis_facts,
        named_groups=request_named_groups(state, state.place.roles),
        measure_served_rows=measure_served_counter(setup.served_filter),
        answer=coverage.answer,
    )
    check_breakdown_settled(state.shape_draft, state.walked, spec)
    spec = with_unit_conversion(
        spec,
        members=served_members,
        plans=(state.elected_plan,) if state.elected_plan is not None else (),
    )

    # The request, warnings, and basis are already on the Spec. State only the lexicon
    # version.
    if state.bound_unit_outcome is not None:
        spec = with_unit_lexicon_version(spec, state.bound_unit_outcome)
    spec = apply_declaration_version(spec, state.bindings)
    if minted is not None:
        # A Spec minted as a composite counts its defaulted scope over the composite's
        # parties (`CompositeMint.role_scope_warnings`).
        state.warnings[:] = minted.mint.role_scope_warnings(state.warnings, spec)
    family_total_absent = mat_result.family_total_absent or lone_breakdown_absent(
        state.breakdown,
        shape=state.shape_draft,
        bindings=state.bindings,
        served=mat_result.sv_dcids,
    )
    if family_total_absent is not None:
        state.family_total_absent[spec.spec_id] = family_total_absent

    return _DefiniteSpec(
        spec=spec,
        measure_partition=measure_partition,
        measure_siblings=measure_siblings,
        open_axis_facts=open_axis_facts,
    )


async def _assemble_carve_outs(
    state: ResolveState,
    mat_result: Materialised,
    spec: Spec,
    *,
    decision: ScopeDecision | None,
    minted: MintedComposite | None = None,
) -> RegionResult | None:
    """Apply the remaining no-data gates after Spec construction. ``None`` means definite.

    Qualifier refusal precedes missing-slice and observation checks. Bound-unit availability
    is already verified by ``bound_unit_gate_reason``. `spec`, the flagged match each gate
    names, is minted as `minted` where it is a composite, and includes the warning of
    `decision`, the scope decided for it (`_show_decision`).
    """
    matched = () if minted is None else (minted,)
    # Judge the final answer on every requirement (`requirements.settle_answer`). One it
    # leaves unmet refuses before any broader answer can pass as definite, naming the terms
    # its trace records. The candidates path judges its answers the same way. The answer is
    # judged under the unit request its Spec is served under, which meets a price basis.
    unbound_qualifiers = settle_answer(
        state, state.shape_draft, state.bindings, served=served_prices(spec)
    )
    if unbound_qualifiers:
        _show_decision(state, decision)
        return state.no_data(
            "qualifier_not_bound",
            flagged_match=(spec,),
            matched=matched,
            gate=None,
            llm_usage=state.var_usage,
            unbound_qualifiers=unbound_qualifiers,
        )

    # Keep the matched Spec as ``flagged_match`` when no group member has data at the
    # place. Read the materialised value directly. Confidence masks it when no place is
    # named. A defaulted country scope can establish ``False``.
    if mat_result.available_at_place is False:
        _show_decision(state, decision)
        return state.no_data(
            "no_observations",
            flagged_match=(spec,),
            matched=matched,
            gate=NO_MEMBER_HAS_DATA_AT_PLACE,
            nearest_real=await _nearest_real_for(state),
            llm_usage=state.var_usage,
        )

    # Without a named place, ``has_data=False`` means no member asserted every bound
    # property. Report the matched Spec as ``flagged_match``.
    if state.destination_dcid is None and not mat_result.has_data:
        _show_decision(state, decision)
        return state.no_data(
            "no_matching_slice",
            flagged_match=(spec,),
            matched=matched,
            gate=NO_MEMBER_ASSERTS_BOUND_PROPERTIES,
            llm_usage=state.var_usage,
        )

    # A data-bearing result must have at least one `StatVar`.
    if not state.stat_vars:
        return state.no_data("no_observations", llm_usage=state.var_usage)
    return None


def _show_decision(state: ResolveState, decision: ScopeDecision | None) -> None:
    """Add the warnings of `decision`, the scope decided for the answer a carve-out refusal
    shows as its flagged match, to the part's once each (`ScopeDecision.warnings`): a reading the
    bilateral default cannot reach says it reads total ODA, as a candidate a refusal shows
    does (`candidate_collapse._shown`)."""
    for warning in () if decision is None else decision.warnings:
        if warning not in state.warnings:
            state.warnings.append(warning)


async def _finalize_definite_result(
    state: ResolveState,
    mat_result: Materialised,
    setup: _DefiniteSetup,
    coverage: _DefiniteCoverage,
    definite_spec: _DefiniteSpec,
    decision: ScopeDecision,
) -> RegionResult:
    """Attach eager SSE data and related measures, launch relaunch tasks, and return the
    definite result, which includes `decision`, the scope the finished answer states
    (`finished_scope`, `RegionResult.scope_decision`). The preview follows it.

    A Spec minted as a composite (`MintedComposite`) launches none of its table's slot
    options, place options or preview, which would stream under the composite's spec_id. It
    includes the closure that reads the composite's preview per component
    (`composite_answer.CompositeRelaunch`), which `pipeline_phases._with_composite_preview`
    launches. Its `whole_total_available` warnings are read over the identity its rows were
    read for and the populations its roles were read within
    (`state_records.whole_totals_as_read`)."""
    spec = await with_related(definite_spec.spec, state.related_read)
    minted = state.minted if decision.composite else None
    if not decision.composite and state.include_observations and not state.stream_observations:
        # A bound-unit check fetches observations whether or not a preview is asked for.
        # Without one the answer states nothing from that fetch, as its resubmit, which
        # fetches only for a preview, states nothing. A preview the early decision skipped
        # as a composite's is read here.
        observations = coverage.obs_result or await _fetch_definite_observations(setup, state)
        spec = _attach_observations(spec, observations, state.warnings)
    # Include facet data on the immediate SSE response, including for unbound axes.
    if state.stream_observations and coverage.eager_obs_availability is not None:
        spec = _attach_observations(
            spec,
            coverage.eager_obs_availability,
            state.warnings,
            include_points=False,
        )

    family = state.family_total_absent_departures((spec,))
    relaunch_slot_options = functools.partial(
        _relaunch_slot_options,
        state=state,
        shape_draft=state.shape_draft,
        bindings=state.bindings,
        entities=state.place.roles.resolved_entities,
        open_axes=state.place.roles.open_axes,
        # Option relaunches use the same probe entities as the initial task.
        place_dcids=setup.flat_probe_entities,
        entity_options=coverage.entity_options_raw,
        default_facet_probe=setup.facet_probe,
        facets_pinned=setup.facets_pinned,
        variable_labels=member_labels((spec,)),
        date_request=state.date_request,
    )
    # A composite streams no option of the table it read.
    stream_slot_options = state.stream_slot_options and minted is None
    slot_options_task = (
        relaunch_slot_options(spec.spec_id, setup.slot_options_raw) if stream_slot_options else None
    )

    # Place options require both the graph reader and their dedicated executor. Omit the
    # task when either dependency is absent.
    place_options_materialise_graph = state.materialise_graph
    stream_place_options = (
        stream_slot_options
        and place_options_materialise_graph is not None
        and state.place_options_pool is not None
    )
    relaunch_place_options = functools.partial(
        _relaunch_place_options,
        state=state,
        place_options_materialise_graph=cast(GraphReader, place_options_materialise_graph),
    )
    place_options_task = relaunch_place_options(spec) if stream_place_options else None

    # Create the deferred SSE task only after the Spec has an ID for correlation.
    observations_task: asyncio.Task[_ObsProbeResult] | None = None
    observations_relaunch: Callable[[str], asyncio.Task[_ObsProbeResult]] | None = None
    # A composite's preview reads each component (`pipeline_phases._with_composite_preview`).
    if minted is not None:
        observations_relaunch = CompositeRelaunch(
            spec=spec, reads=component_reads(state), served=minted.mint.served
        )
    elif not decision.composite and state.stream_observations:
        observations_relaunch = _preview_reader(state, setup.preview).relaunch(
            member_labels((spec,))
        )
        observations_task = observations_relaunch(spec.spec_id)

    return RegionResult(
        variable_text=state.variable,
        status="definite",
        specs=(spec,),
        no_data_reason=None,
        warnings=(
            *state.warnings,
            *(warning for warning, _fact in family),
            *whole_totals_as_read(spec, minted, coverage=state.coverage.index),
        ),
        departure_facts={**state.departure_facts, **raised_facts(family)},
        timing_by_step=dict(state.timing),
        llm_usage=state.var_usage,
        slot_options_task=slot_options_task,
        facet_probe=setup.facet_probe,
        slot_options_relaunch=relaunch_slot_options if stream_slot_options else None,
        place_options_task=place_options_task,
        place_options_relaunch=relaunch_place_options if stream_place_options else None,
        observations_task=observations_task,
        observations_relaunch=observations_relaunch,
        preview_read=setup.preview,
        measure_partition=definite_spec.measure_partition,
        measure_siblings=definite_spec.measure_siblings,
        open_axis_facts=definite_spec.open_axis_facts,
        option_axis_facts=setup.option_axis_facts,
        served_filter=setup.served_filter,
        served_members=tuple((mat_result.member_facts or {})[dcid] for dcid in mat_result.sv_dcids),
        served_plans=(state.elected_plan,) if state.elected_plan is not None else (),
        coverage_form=mat_result.coverage_form,
        units_elected=state.unit_request is not None,
        role_axis_facts=tuple(setup.role_axis_facts),
        member_population=mat_result.population,
        answered_roles=answered_roles(state.shape_draft),
        scope_decision=decision,
    )


async def _assemble_definite_answer(state: ResolveState, mark: AnswerMark) -> RegionResult:
    """Build the Spec, apply no-data gates, and return the terminal result. `mark` is what
    the part had raised and judged before the elected answer was grounded
    (`_phase_outcome`), so an answer that fails closed restores the part to it
    (`failed_closed`)."""
    mat_result = cast(Materialised, state.mat_result)

    # Bind the when-slot to the extracted window before assembling the Spec
    slots = apply_slot_expansions(
        bind_when_slot(state.slots, window=state.elected_coverage.window),
        slot_expansions(state.bindings),
    )

    setup = _start_assemble_definite(state, mat_result)
    # Every menu the answer, its coverage probe and its trailing events offer is counted
    # first, so an option that would serve nothing is dropped everywhere. The count runs beside
    # the coverage reads, which wait on the network.
    count_task = asyncio.create_task(
        asyncio.to_thread(
            counted_slot_options,
            state.slot_options,
            slots=state.slots,
            shape=state.shape_draft,
            bindings=state.bindings,
            plan=state.elected_plan,
            member_facts=mat_result.member_facts or {},
            served_filter=setup.served_filter,
            facets_pinned=setup.counts_pinned,
            conversion=counted_conversion(
                state.elected_plan, setup.facet_bindings, catalogue=current_conversion_catalogue()
            ),
        )
    )

    # The scope is decided from the answer's identity beside the coverage reads, so the
    # preview read can wait on it (`_gather_definite_coverage`).
    decision_task = asyncio.create_task(
        asyncio.to_thread(_decide_answer_scope, state, mat_result, slots, setup)
    )
    gathered = await _gather_definite_coverage(
        state, mat_result, setup, count_task, decision_task, mark
    )
    if isinstance(gathered, RegionResult):
        return gathered
    coverage = gathered
    state.slot_options = coverage.counted.options
    setup = dataclasses.replace(
        setup,
        slot_options_raw=coverage.counted.options,
        option_axis_facts=coverage.counted.facts,
    )

    # The scope's label and type reads run off the event loop so the request deadline can fire.
    definite_spec = await asyncio.to_thread(
        _build_definite_spec, state, mat_result, slots, setup, coverage
    )
    state.state_reelected_reading(definite_spec.spec)

    early = await _assemble_carve_outs(
        state, mat_result, definite_spec.spec, decision=coverage.decision, minted=coverage.minted
    )
    if early is not None:
        return early
    # The scope the answer states is checked once, before its related read is awaited or
    # any of its trailing tasks launch.
    decision = await finished_scope(
        state,
        definite_spec.spec,
        decision=coverage.decision,
        minted=coverage.minted,
        reading=state.reading,
    )
    if decision is None:
        # Read as a composite, with no scope stating the composite it is.
        return failed_closed(state, mark)
    note_denominator_unverified(state, state.shape_draft, spec_id=definite_spec.spec.spec_id)

    return await _finalize_definite_result(
        state, mat_result, setup, coverage, definite_spec, decision
    )


async def _phase_outcome(state: ResolveState) -> RegionResult:
    """The part's terminal result over the evidence materialisation read.

    The status rule offers candidates when ambiguity yields data
    (`resolution.resolve_candidates`). Otherwise the elected shape answers alone: its
    no-data or unsupported read refuses (`_no_data_answer`), a bound unit it cannot convert
    to or a window containing no point refuses at grounding (`_ground_elected_answer`), and
    else the definite Spec is minted (`_assemble_definite_answer`).
    """
    result = await resolve_candidates(state, rate_cache=state.rate_cache)
    if result is None:
        result = await _no_data_answer(state)
    if result is not None:
        return result
    # Mark the elected answer before grounding so a refusal can discard its warnings
    # and judgements (`ResolveState.mark_answer`, `failed_closed`).
    mark = state.mark_answer()
    result = await _ground_elected_answer(state)
    if result is None:
        result = await _assemble_definite_answer(state, mark)
    return result


async def _no_data_answer(state: ResolveState) -> RegionResult | None:
    """The elected shape's no-data or unsupported result, ``None`` when materialisation
    found data.

    Attach nearest-real suggestions for ``no_observations``. An elected shape the quantity
    gate found does not serve the leg's quantity answers nothing alone, so the refusal the
    gate deferred to the fan-out stands when the fan-out left the elected shape's path
    (`refuse_unserved_quantity`).
    """
    if (refused := await refuse_unserved_quantity(state)) is not None:
        return refused
    mat_result = state.mat_result

    if isinstance(mat_result, NoDataDraft):
        # Relax constraint bindings to suggest nearby data when observations are missing.
        nearest_real: tuple[NearestRealSpec, ...] | None = None
        if mat_result.reason == "no_observations":
            nearest_real = await _nearest_real_for(state)
        if (
            refused := state.source_code_no_data(mat_result.reason, llm_usage=state.var_usage)
        ) is not None:
            return refused
        return RegionResult(
            variable_text=state.variable,
            status="no_data",
            specs=(),
            no_data_reason=mat_result.reason,
            warnings=tuple(state.warnings),
            departure_facts=dict(state.departure_facts),
            timing_by_step=dict(state.timing),
            settled_dataset=state.settled_dataset(),
            nearest_real=nearest_real,
            llm_usage=state.var_usage,
            no_data_role_axis=(
                open_role_axis(state.shape_draft, state.place.roles.resolved_entities)
                if mat_result.reason == "no_observations"
                else None
            ),
        )

    if isinstance(mat_result, UnsupportedDraft):
        return _unsupported(
            state,
            mat_result.code,
            pointer=mat_result.pointer,
            detail=mat_result.detail,
            llm_usage=state.var_usage,
            facets=mat_result.facets,
        )

    # Treat unexpected resolver outcomes as ``no_observations``.
    if not isinstance(mat_result, Materialised):
        return state.no_data("no_observations", llm_usage=state.var_usage)

    return None
