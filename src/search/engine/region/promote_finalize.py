"""Finalise the definite result, including option relaunches and observations."""

from __future__ import annotations

from typing import cast

from dfo_apis.search.families.series.member_facts import ArcsMemberFacts
from dfo_apis.search.models.parts.envelope import (
    Warning,
)
from dfo_apis.search.models.spec.observations import (
    SpecObservations,
)
from dfo_apis.search.models.spec.spec import (
    Spec,
)
from dfo_apis.search.models.terms.identity import (
    IdentityFacetValueRequest,
    IdentityUnitRequest,
)
from dfo_apis.search.retrieval.materialise.results import Materialised
from dfo_apis.search.retrieval.plans.elected_dataset import elected_datasets
from dfo_apis.search.retrieval.plans.read_plan import plan_window_gap, serves_nothing
from dfo_apis.search.retrieval.units.conversion_catalogue import current_conversion_catalogue
from dfo_apis.search.retrieval.units.departures import window_gap_fact
from dfo_data_tools.materialise.rates.recipes import RateCoverageGapError, cause_from_recipe_error
from search.engine.envelope import now_ms
from search.engine.region.bound_unit_gate import bound_unit_gate_reason, unit_served
from search.engine.region.convertibility import option_pins, rate_gap
from search.engine.region.facet_probe import FacetProbe, facet_probe
from search.engine.region.observations.bulk_scope import bulk_scope_for
from search.engine.region.observations.dispatch import (
    PreviewRead,
    PreviewReader,
    _attach_observations,
)
from search.engine.region.observations.party_totals import LeftOutTotals, plan_party_totals
from search.engine.region.option_coverage import (
    _build_and_enrich_entity_options,
    _maybe_build_facet_options,
    _maybe_enrich_slot_options,
)
from search.engine.region.phase_timing import timed_step
from search.engine.region.promote_ground import (
    keeps_every_year,
    read_whole_total_warnings,
    unit_refusal_input_error,
)
from search.engine.region.promote_relaunch import PromoteRelaunch, bind_relaunches
from search.engine.region.promote_results import _no_data_region
from search.engine.region.promote_state import _PromoteState
from search.engine.region.related_read import joined_related, stating_related
from search.engine.region.result import RegionResult, answered_roles
from search.engine.region.scope import scope_unsettled, stated_menus
from search.engine.region.state import EngineOptions, _elected_stat_vars
from search.engine.region.un_system import member_labels
from search.engine.region.unshown_reads import shows_preview


def _promote_facet_probe(state: _PromoteState, mat_result: Materialised) -> FacetProbe:
    """What the resubmitted spec's facet options are judged over: its posted facets,
    admitted per `StatVar` by the elected units."""
    return facet_probe(
        mat_result.sv_dcids,
        state.probe_role_entities,
        years=mat_result.preview_years,
        pins=option_pins(state.inp.identity.facets, state.elected_unit),
        datasets=elected_datasets(mat_result.member_facts),
    )


def _request_form_unit(state: _PromoteState) -> IdentityUnitRequest | None:
    """The posted identity's request-form unit, None for a ref-form or absent unit."""
    _unit_binding = (state.inp.identity.facets or {}).get("unit")
    return _unit_binding.request if isinstance(_unit_binding, IdentityFacetValueRequest) else None


def _preview_read(
    state: _PromoteState,
    mat_result: Materialised,
    *,
    unit_request: IdentityUnitRequest | None,
) -> PreviewRead:
    """What the resubmitted answer's preview reads, buffered or streamed. Declared roles are
    read from the resolved arcs, because flagged carriers omit `member_facts`."""
    bulk = bulk_scope_for(state.place, mat_result, sdmx=state.sdmx)
    return PreviewRead(
        sv_dcids=tuple(mat_result.sv_dcids),
        obs_entities=state.obs_entities,
        plan=state.narrowed_plan,
        facet_filter=state.facet_filter,
        bulk_places=bulk.places if bulk is not None else None,
        member_facts={
            dcid: ArcsMemberFacts(arcs=arcs) for dcid, arcs in state.resolved_arcs.items()
        },
        unit_request=unit_request,
        elected=state.elected_unit,
        years=state.preview_years,
        party_totals=_party_totals(state),
    )


def _party_totals(state: _PromoteState) -> LeftOutTotals | None:
    """The party-totals cut of the resubmit's preview: a version 2 definition's where its plan
    leaves party totals out, as its build cuts them (`party_totals.plan_party_totals`). A
    spec1 identity keeps them, as its build does."""
    plan = state.definition_plan
    return None if plan is None else plan_party_totals(plan)


def _preview_reader(state: _PromoteState, read: PreviewRead) -> PreviewReader:
    """`read` bound to the resubmit's clients."""
    return PreviewReader(
        read=read,
        graph=state.graph,
        sdmx=state.sdmx,
        materialise_graph=state.materialise_graph,
        materialise_sdmx=state.materialise_sdmx,
        rate_cache=state.rate_cache,
        deadline=state.deadline,
        coverage=state.coverage,
    )


def _fetch_finalize_observations(
    state: _PromoteState, read: PreviewRead, spec: Spec
) -> tuple[SpecObservations, Warning | None] | None:
    """Fetch the preview when streamed or included observations are requested and the answer
    `spec` shows it (`unshown_reads.shows_preview`).

    Return the fetch with its warning, or None when no preview is read. A streamed
    request reads it for the immediate response's facets. The relaunch sends the points."""
    state.fetched_obs = None
    if not (state.stream_observations or state.include_observations):
        return None
    if not shows_preview(read, spec):
        return None
    _fetch = _preview_reader(state, read).observations()
    state.fetched_obs = _fetch[0]
    return _fetch


def _bound_unit_refusal(
    state: _PromoteState,
    mat_result: Materialised,
) -> RegionResult | None:
    """The refusal a fresh request returns at the bound-unit gate for the same narrowed plan,
    or None when the gate passes. The refusal has no Spec, so it includes the warnings a
    fresh refusal does (`_PromoteState.refusal_warnings`). A served row the elected
    conversion cannot convert (`convertibility.unit_coverage`) answers
    `rate_coverage_gap` with its cause, as a fresh request does; a recipe or unit refusal
    there raises the input error the resubmit's unit decision raises
    (`unit_refusal_input_error`). The conversion ran once over the narrowed plan
    (`_PromoteState.unit_coverage`). A pass whose conversion omits the rows of entities no
    currency names adds `currency_unmapped_omitted` to the state's warnings, as a fresh
    request does."""
    gate_plan = state.unit_gate_plan if state.unit_gate_plan is not None else state.narrowed_plan
    reason = bound_unit_gate_reason(
        gate_plan, state.obs_entities, unit_served(state.elected_unit, mat_result.sv_dcids)
    )
    if reason is not None:
        return _no_data_region(
            state.variable_text,
            reason,
            warnings=state.refusal_warnings(),
            elected_stat_vars=_elected_stat_vars(state.mat_result, state.shape_draft),
        )
    coverage = state.unit_coverage
    if coverage.refusal is None:
        if (
            omitted := coverage.omitted_warning(catalogue=current_conversion_catalogue())
        ) is not None:
            state.warnings.append(omitted)
        return None
    exc = coverage.refusal[1]
    if not isinstance(exc, RateCoverageGapError):
        raise unit_refusal_input_error(exc) from exc
    return _no_data_region(
        state.variable_text,
        "rate_coverage_gap",
        warnings=state.refusal_warnings(),
        elected_stat_vars=_elected_stat_vars(state.mat_result, state.shape_draft),
        cause=cause_from_recipe_error(exc),
        rate_gap=rate_gap(
            mat_result,
            _request_form_unit(state),
            state.elected_unit,
            # A composite refused here keeps every year it serves.
            whole=state.composite is not None or keeps_every_year(state.inp),
            composite=state.composite,
        ),
    )


def _enrich_finalize_options(
    state: _PromoteState,
    mat_result: Materialised,
    spec: Spec,
    resubmit_warnings: tuple[Warning, ...],
) -> tuple[Spec, tuple[Warning, ...]]:
    """Probe option coverage and build facet options only after both phases confirm a
    definite result. A streamed request with option coverage reads facet options in its
    trailing probe instead.

    Always record an `options` timing entry. Entity options return raw counts without coverage
    probes when labels are disabled."""
    _opts_t0 = now_ms()
    if state.include_option_coverage:
        _slot_options, _coverage_warn = _maybe_enrich_slot_options(
            state.shape_draft,
            state.bindings,
            state.slot_options,
            identity_version=state.identity_version,
            entities=state.place.roles.resolved_entities,
            open_axes=state.place.roles.open_axes,
            date_request=state.date_request,
            graph=state.graph,
            materialise_graph=state.materialise_graph,
            place_dcids=state.flat_probe_entities,
            include_option_coverage=True,
            facets_pinned=bool(state.inp.identity.facets),
        )
        if _coverage_warn is not None:
            resubmit_warnings = (
                *resubmit_warnings,
                _coverage_warn.model_copy(update={"spec_id": spec.spec_id}),
            )
        _stated = stated_menus(_slot_options, unsettled=scope_unsettled(mat_result))
        spec = state.spec = spec.model_copy(
            update={"resolved": spec.resolved.model_copy(update={"slot_options": _stated})}
        )
    if not state.stream_slot_options:
        _facet_options, _facet_coverage_warn = _maybe_build_facet_options(
            _promote_facet_probe(state, mat_result),
            graph=state.graph,
            coverage=state.coverage.index,
            deadline=state.deadline,
        )
        if _facet_coverage_warn is not None:
            resubmit_warnings = (
                *resubmit_warnings,
                _facet_coverage_warn.model_copy(update={"spec_id": spec.spec_id}),
            )
        spec = state.spec = spec.model_copy(
            update={"resolved": spec.resolved.model_copy(update={"facet_options": _facet_options})}
        )
    if state.role_axis_facts:
        # Reusing role-axis facts from grounding avoids a materialise read.
        _entity_options_raw, _entity_options, _entity_warn = _build_and_enrich_entity_options(
            state.shape_draft,
            state.place.roles.resolved_entities,
            state.entities,
            list(mat_result.sv_dcids),
            date_request=state.date_request,
            graph=state.graph,
            sdmx=state.sdmx,
            include_option_coverage=state.include_option_coverage,
            role_axis_facts=state.role_axis_facts,
            place_dcids=state.flat_probe_entities,
        )
        state.entity_options_raw = _entity_options_raw
        if _entity_warn is not None:
            resubmit_warnings = (
                *resubmit_warnings,
                _entity_warn.model_copy(update={"spec_id": spec.spec_id}),
            )
        spec = state.spec = spec.model_copy(
            update={
                "resolved": spec.resolved.model_copy(update={"entity_options": _entity_options})
            }
        )
    # Timing covers inline enrichment and excludes the trailing SSE probe.
    state.timing["options"] = now_ms() - _opts_t0
    return spec, resubmit_warnings


def _attach_finalize_observations(
    state: _PromoteState,
    spec: Spec,
    fetched_obs: SpecObservations | None,
    resubmit_warnings: tuple[Warning, ...],
) -> tuple[Spec, tuple[Warning, ...]]:
    """Attach the requested preview. Streamed points arrive in the trailing event.

    Return the updated Spec and warnings."""
    if fetched_obs is not None and (state.stream_observations or state.include_observations):
        # Fetch warnings precede refusal. Streamed points arrive in the trailing event.
        _resubmit_warnings_list = list(resubmit_warnings)
        spec = state.spec = _attach_observations(
            spec,
            (fetched_obs, None),
            _resubmit_warnings_list,
            include_points=state.include_observations and not state.stream_observations,
        )
        resubmit_warnings = tuple(_resubmit_warnings_list)
    return spec, resubmit_warnings


def _promote_relaunch(
    state: _PromoteState, mat_result: Materialised, spec: Spec
) -> PromoteRelaunch:
    """The facts the definite answer's options probes read, apart from the request's clients.
    Built after options are enriched, since the slot-options probe includes the raw entity
    options finalisation fills."""
    return PromoteRelaunch(
        shape_draft=state.shape_draft,
        bindings=state.bindings,
        entities=state.place.roles.resolved_entities,
        open_axes=state.place.roles.open_axes,
        date_request=state.date_request,
        place_dcids=state.flat_probe_entities,
        entity_options=state.entity_options_raw,
        facet_probe=_promote_facet_probe(state, mat_result),
        facets_pinned=bool(state.inp.identity.facets),
        variable_labels=member_labels((spec,)),
    )


def _phase_finalize(state: _PromoteState) -> RegionResult:
    """Build relaunches, resolve the preview and option coverage, and return the definite result.

    A narrowed plan that serves nothing returns `no_observations` first, with the
    `year_unavailable` fact a range's gap in the plan's candidates gives
    (`read_plan.plan_window_gap`)."""
    mat_result = cast(Materialised, state.mat_result)
    spec = state.spec

    # A resubmit whose narrowed plan serves no point in its years, under its window or its
    # facet pins, answers `no_observations` (`read_plan.serves_nothing`) before any preview
    # is fetched. Under a range its `year_unavailable` fact names the years asked and the span
    # the observation group the plan serves runs, as an unpinned window answer's does.
    if state.narrowed_plan is not None and serves_nothing(state.narrowed_plan):
        return _no_data_region(
            state.variable_text,
            "no_observations",
            warnings=state.refusal_warnings(),
            elected_stat_vars=_elected_stat_vars(state.mat_result, state.shape_draft),
            window_gap_fact=window_gap_fact(
                plan_window_gap(state.narrowed_plan, state.date_request)
            ),
        )

    # A request-form unit passes the fresh request's bound-unit gate, decided from the
    # narrowed plan, before any preview is fetched.
    _unit_request = _request_form_unit(state)
    if _unit_request is not None and (
        (refusal := _bound_unit_refusal(state, mat_result)) is not None
    ):
        return refusal
    preview_read = _preview_read(state, mat_result, unit_request=_unit_request)
    with timed_step(state, "finalize_preview"):
        _fetch = _fetch_finalize_observations(state, preview_read, spec)
    # A requested preview's warning joins the answer, stamped with its Spec.
    resubmit_warnings = state.definite_warnings(spec.spec_id)
    _fetched_obs = None
    if _fetch is not None:
        _fetched_obs, _fetch_warn = _fetch
        if _fetch_warn is not None:
            resubmit_warnings = (
                *resubmit_warnings,
                _fetch_warn.model_copy(update={"spec_id": spec.spec_id}),
            )

    spec, resubmit_warnings = _enrich_finalize_options(state, mat_result, spec, resubmit_warnings)
    spec, resubmit_warnings = _attach_finalize_observations(
        state, spec, _fetched_obs, resubmit_warnings
    )
    with timed_step(state, "finalize_related"):
        spec = stating_related(spec, joined_related(state.related_read))
    with timed_step(state, "finalize_wholes"):
        resubmit_warnings = (
            *resubmit_warnings,
            *read_whole_total_warnings(state, spec),
        )

    relaunch_t0 = now_ms()
    relaunch = _promote_relaunch(state, mat_result, spec)
    region = RegionResult(
        variable_text=state.variable_text,
        status="definite",
        specs=(spec,),
        no_data_reason=None,
        warnings=resubmit_warnings,
        timing_by_step=dict(state.timing),
        facet_probe=_promote_facet_probe(state, mat_result),
        promote_relaunch=relaunch,
        preview_read=preview_read,
        observation_entities=state.obs_entities,
        facet_filter=state.facet_filter,
        measure_partition=state.measure_partition,
        measure_siblings=state.measure_siblings,
        open_axis_facts=state.open_axis_facts,
        option_axis_facts=state.option_axis_facts,
        served_filter=state.served_filter,
        served_members=state.served_members,
        served_plans=(state.narrowed_plan,) if state.narrowed_plan is not None else (),
        coverage_form=mat_result.coverage_form,
        units_elected=state.elected_units is not None,
        role_axis_facts=state.role_axis_facts,
        member_population=mat_result.population,
        answered_roles=answered_roles(state.shape_draft),
    )
    bound = bind_relaunches(
        region,
        identity_version=state.identity_version,
        graph=state.graph,
        sdmx=state.sdmx,
        coverage=state.coverage,
        options=EngineOptions(
            include_option_coverage=state.include_option_coverage,
            stream_slot_options=state.stream_slot_options,
            include_observations=state.include_observations,
            stream_observations=state.stream_observations,
            materialise_graph=state.materialise_graph,
            materialise_sdmx=state.materialise_sdmx,
            rate_cache=state.rate_cache,
            population_memo=state.population_memo,
            place_options_pool=state.place_options_pool,
            deadline=state.deadline,
        ),
    )
    state.timing["finalize_relaunch"] = now_ms() - relaunch_t0
    return bound
