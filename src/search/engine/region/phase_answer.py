"""Mint the plan and set the part's status over the evidence materialisation read
(`_phase_outcome`).

Candidates come first, where the status rule offers readings beside the elected shape
(`candidates.resolve_candidates`). Else the elected shape's read answers: no data or
unsupported (`_no_data_answer`), or grounding (`_ground_elected_answer`) and the definite
Spec (`_assemble_definite_answer`). A bound unit is checked before grounding. Assembly
builds the Spec, applies no-data carve-outs, and attaches buffered or streamed options
and observations.
"""

from __future__ import annotations

import asyncio
import dataclasses
import functools
import logging
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

from dfo_apis.search.families.values.measure_election import (
    OptionServedFact,
    served_open_axes,
    slot_expansions,
)
from dfo_apis.search.families.values.measure_families import (
    MeasurePartition,
    OpenAxisFact,
)
from dfo_apis.search.families.values.walked_members import (
    apply_declaration_version,
    apply_slot_expansions,
)
from dfo_apis.search.models.parts.envelope import (
    Warning,
)
from dfo_apis.search.models.parts.warning_codes import (
    DEFLATOR_MISSING_OMITTED,
    NO_MEMBER_ASSERTS_BOUND_PROPERTIES,
    NO_MEMBER_HAS_DATA_AT_PLACE,
)
from dfo_apis.search.models.spec.observations import (
    SpecObservations,
)
from dfo_apis.search.models.spec.options import (
    EntityOptions,
    FacetOptions,
    SlotOptions,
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
    TimeWindow,
)
from dfo_apis.search.models.terms.identity import (
    IdentityFacetBinding,
    IdentityFacetValueRequest,
    IdentityUnitRequest,
)
from dfo_apis.search.models.terms.vocab import (
    Confidence,
)
from dfo_apis.search.reading.words.unit_text import with_unit_lexicon_version
from dfo_apis.search.retrieval.materialise.results import (
    Materialised,
    NoDataDraft,
    UnsupportedDraft,
)
from dfo_apis.search.retrieval.plans.elected_dataset import elected_datasets
from dfo_apis.search.retrieval.plans.plan_kinds import ReadPlan
from dfo_apis.search.retrieval.plans.read_plan import plan_probes
from dfo_apis.search.retrieval.units.conversion import (
    ConversionPeriod,
    bound_prices,
    counted_conversion,
    pins_facets,
    served_prices,
    with_unit_conversion,
)
from dfo_apis.search.retrieval.units.conversion_catalogue import current_conversion_catalogue
from dfo_apis.search.retrieval.units.unit_refs import unit_currency, unit_prices
from dfo_apis.search.runtime import answer_profile
from dfo_apis.search.runtime.errors import (
    EngineInfraError,
    GraphDeadlineFailure,
    GraphInfraError,
)
from dfo_data_tools.indexes.binding.catalogue import current_catalogue
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.materialise.vocabulary.errors import (
    DefaultFacetUndefinedError,
    FacetBindingUnsupportedError,
    FacetNotAvailableError,
)
from search.engine.envelope import _emit_step, now_ms
from search.engine.region.arcs import (
    inapplicable_slots_from_member_facts,
    unresolved_slots_from_member_facts,
)
from search.engine.region.bound_unit_gate import bound_unit_gate_reason, unit_served
from search.engine.region.candidates import resolve_candidates
from search.engine.region.composite_answer import ComponentReads, CompositeRelaunch
from search.engine.region.convertibility import (
    composite_omission_departure,
    conversion_period_departure,
    convertible_answer,
    decide_spec_unit,
    deflator_omission_departure,
    elected_unit_refs,
    narrowed_request,
    option_pins,
    over_conversion_period,
    survivor_declared_roles,
    unit_gate,
    unit_request_period,
)
from search.engine.region.facet_probe import FacetProbe, facet_probe
from search.engine.region.facets import (
    FacetAdmission,
    FilteredAnswer,
    answer_facets,
    asked_as_declared,
    cluster_currency_binding,
    filter_answer,
    held_cluster_filter,
    narrow_facets_by_sv_to_filter,
)
from search.engine.region.grounding import (
    EntityRoles,
    _build_entity,
    _ground_answer,
    _place_confidence,
    build_identity_entities,
    check_breakdown_settled,
    requested_window_from_date_request,
    restate_role_scope_warnings,
    role_bindings,
)
from search.engine.region.headline_word import (
    providers_with_the_headline,
    stated_headline_phrases,
    unread_headline,
)
from search.engine.region.index_reads import read_index
from search.engine.region.materialise_step import (
    family_total_absent_departure,
    lone_breakdown_absent,
)
from search.engine.region.observations.bulk_scope import bulk_scope_for
from search.engine.region.observations.dispatch import (
    PreviewRead,
    PreviewReader,
    _attach_observations,
    bind_preview_reader,
)
from search.engine.region.observations.entities import (
    _flat_obs_entities,
    _observation_entities,
    coverage_probe_role_entities,
    open_role_axis,
    scope_axis_dcids,
)
from search.engine.region.observations.party_totals import (
    minted_party_totals,
)
from search.engine.region.option_coverage import (
    CountedSlotOptions,
    RoleServedFilter,
    _build_and_enrich_entity_options,
    _maybe_build_facet_options,
    _maybe_enrich_slot_options,
    counted_slot_options,
    measure_served_counter,
    role_axis_facts_for_materialised,
    role_served_filter,
)
from search.engine.region.phase_place_materialise import (
    _nearest_real_for,
    note_denominator_unverified,
    refuse_unserved_quantity,
)
from search.engine.region.phase_shared import (
    UNIT_CONVERSION_REFUSALS,
    _unsupported,
    asks_for_declared_unit,
    bind_unit_request,
    code_unit_unservable,
    drop_unit_request,
    national_currency_refusal,
    own_base_year,
    renamed_by_unit,
    unit_conversion_refusal,
    withdraw_typed_unit,
)
from search.engine.region.place_roles import request_named_groups
from search.engine.region.probe_results import (
    _ObsProbeResult,
)
from search.engine.region.reading import (
    ReadingDecision,
    ReadScope,
    composite_as_read,
    decide_read_scope,
    named_entity_data,
    roles_read,
)
from search.engine.region.refs import side_by_side
from search.engine.region.related_read import (
    cancel_related_reads,
    start_answer_related_read,
    with_related,
)
from search.engine.region.relaunch import _relaunch_place_options, _relaunch_slot_options
from search.engine.region.requirements import (
    answer_terms,
    record_headline,
    refusal_terms,
    settle_answer,
)
from search.engine.region.result import FacetAxisFilter, RegionResult, answered_roles
from search.engine.region.scope import (
    build_scope,
    fetch_scope_members,
    scope_axis,
    scope_unsettled,
    stated_scope_members,
)
from search.engine.region.scope_decision import (
    ScopeDecision,
    decide_after_read,
    states_answer,
)
from search.engine.region.state import (
    AnswerMark,
    MeasureFamily,
    MintedComposite,
    ResolveState,
    raised_facts,
    whole_totals_as_read,
)
from search.engine.region.trailing import SettledTrailing, passed_over_departure, settle_trailing
from search.engine.region.un_system import member_labels
from search.engine.region.unshown_reads import (
    reads_preview_early,
    shows_preview,
)
from search.engine.spec_build import (
    AnswerIdentity,
    RoleAxisFactInput,
    answer_identity,
    bind_when_slot,
    build_shape_model,
    build_spec,
    build_stat_vars,
)

if TYPE_CHECKING:
    from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
    from dfo_apis.search.scope.composite import CompositeMint
    from search.engine.region.candidates import _Candidate

logger = logging.getLogger(__name__)


def _answer_facet_probe(
    state: ResolveState, mat_result: Materialised, probe_role_entities: dict[str, list[str]]
) -> FacetProbe:
    """What this answer's facet options are judged over. Its one possible pin is the bound
    unit request the spec's identity includes, admitted per `StatVar` by the elected units, or
    the unit pinned by its `series` code."""
    bindings: dict[str, IdentityFacetBinding] | None = (
        {"unit": IdentityFacetValueRequest(request=cast(IdentityUnitRequest, state.unit_request))}
        if state.bound_unit_outcome is not None
        else ({"unit": state.code_unit} if state.code_unit is not None else None)
    )
    return facet_probe(
        mat_result.sv_dcids,
        probe_role_entities,
        years=mat_result.preview_years,
        pins=option_pins(bindings, state.unit_elected_selections),
        datasets=elected_datasets(mat_result.member_facts),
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
    ``EngineInfraError``. Ref-form and unbound units are no-ops, and a unit
    that the series is declared in is dropped (`asks_for_declared_unit`). One that would only
    rename its figures is refused as a conversion is (`renamed_by_unit`). Success stores selections
    on ``state``. Recipe errors retain their cause.
    """
    if asks_for_declared_unit(state, state.shape_draft):
        drop_unit_request(state)
        state.unit_as_declared = True
    if state.unit_request is None:
        return None
    if renamed := renamed_by_unit(state, state.shape_draft, mat_result.sv_dcids):
        if withdraw_typed_unit(state, renamed.refusal, shown=renamed.are):
            return None
        return unit_conversion_refusal(state, renamed.refusal, unit_request=state.unit_request)
    graph, sdmx = state.materialise_graph, state.materialise_sdmx
    if graph is None or sdmx is None:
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

    def decided(unit_request: IdentityUnitRequest):
        return asyncio.to_thread(
            decide_spec_unit,
            mat_result.sv_dcids,
            unit_request=unit_request,
            role_bindings=_decision_role_bindings,
            declared_roles=_declared_roles,
            # The plan's years. Unit-filtered coverage is computed afterwards.
            years=mat_result.preview_years,
            graph=graph,
            sdmx=sdmx,
            coverage=state.coverage.index,
            # The decision ranks the candidates the answer's plan elects from.
            probes=plan_probes(mat_result.read_plan),
            datasets=elected_datasets(mat_result.member_facts),
            deadline=state.deadline,
        )

    try:
        _decided_selections = await decided(state.unit_request)
        if (own := own_base_year(state, mat_result, _decided_selections)) is not None:
            bind_unit_request(state, own)
            _decided_selections = await decided(state.unit_request)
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


def _over_conversion_period(
    state: ResolveState,
    mat_result: Materialised,
    filtered: FilteredAnswer,
    admission: FacetAdmission,
    *,
    settled: SettledTrailing | None,
) -> tuple[Materialised, FilteredAnswer]:
    """The answer a unit request shows when its conversion tables cover only part of the
    years `filtered` serves (`convertibility.unit_request_period`): the request reads the
    period's window from here on, the plan is read over it and filtered again, and the
    answer departs `year_unavailable` naming the table and the years asked, which for a
    trailing request `settled` are the years its words cover. Otherwise both as they are,
    emitting `settled.departure` if present. The conversion's departure
    replaces the stale one, so the answer states its years once; a span a member passed
    over in election shortened says so, over the years shown, where the period starts at
    the year that member set (`trailing.passed_over_departure`). A part that answers as a
    composite keeps the years on both sides of a missing deflator, as a posted one does
    (`_composite_as_read`). Either way an answer
    whose deflators leave out some entities' rows departs `year_unavailable` naming them
    (`convertibility.deflator_omission_departure`)."""
    stale = settled.departure if settled is not None else None
    if state.unit_request is None or state.unit_elected_selections is None:
        if stale is not None:
            state.depart(*stale)
        return mat_result, filtered
    catalogue = current_conversion_catalogue()
    period = unit_request_period(
        filtered.plan,
        state.unit_request,
        state.unit_elected_selections,
        declared_roles=survivor_declared_roles(mat_result),
        catalogue=catalogue,
        composite=_composite_as_read(state),
    )
    if period is not None:
        requested = (
            settled.asked
            if settled is not None
            else state.date_request.window
            if state.date_request is not None
            else None
        )
        mat_result, filtered, shown = _narrowed_to_period(
            state, mat_result, admission, period, requested=requested
        )
        if (
            settled is not None
            and (passed := passed_over_departure(settled, shown=shown, first_year=period.years[0]))
            is not None
        ):
            state.depart(*passed)
    elif stale is not None:
        state.depart(*stale)
    omission = deflator_omission_departure(
        filtered.plan,
        state.unit_request,
        coverage_index=state.coverage.index,
        catalogue=catalogue,
    )
    if omission is not None:
        state.depart(*omission)
    return mat_result, filtered


def _composite_as_read(state: ResolveState) -> CompositeMint | None:
    """The composite the part answers as over the years it now requests
    (`reading.composite_as_read`)."""
    return composite_as_read(
        state.reading,
        identity_version=state.identity_version,
        unit_request=state.unit_request,
        date_request=state.date_request,
        coverage=state.coverage,
    )


def _depart_composite_omission(state: ResolveState, composite: CompositeMint) -> None:
    """Depart the years the answer's deflators leave out over the rows of every component of
    `composite`, the one it is minted as (`convertibility.composite_omission_departure`), in
    place of those of the one table it read."""
    if state.unit_request is None or state.unit_elected_selections is None:
        return
    omission = composite_omission_departure(composite, catalogue=current_conversion_catalogue())
    if omission is None:
        return
    state.warnings[:] = [w for w in state.warnings if w.code != DEFLATOR_MISSING_OMITTED]
    state.depart(*omission)


def _over_trailing_years(
    state: ResolveState, mat_result: Materialised, filtered: FilteredAnswer
) -> tuple[Materialised, FilteredAnswer, SettledTrailing | None]:
    """Settle the trailing window using the newest year in the admitted plan
    (`trailing.settle_trailing`). The remaining request uses that window.
    `_over_conversion_period` emits any stale departure. Without a trailing
    settlement, return the original result and plan with None."""
    settled = settle_trailing(
        mat_result,
        filtered,
        date_request=state.date_request,
        coverage_index=state.coverage.index,
    )
    if settled is not None:
        state.date_request = settled.date_request
        state.mat_result = mat_result = settled.mat
        filtered = settled.filtered
    return mat_result, filtered, settled


def _over_answer_years(
    state: ResolveState,
    mat_result: Materialised,
    filtered: FilteredAnswer,
    admission: FacetAdmission,
) -> tuple[Materialised, FilteredAnswer]:
    """The answer over its final years: a trailing span's settled years
    (`_over_trailing_years`), narrowed to a conversion's period (`_over_conversion_period`).
    The related-measures read the answer joins reads those years: one started before them
    stands where they did not change, else one starts here and runs beside the rest of the
    answer (`related_read.start_answer_related_read`)."""
    mat_result, filtered, settled = _over_trailing_years(state, mat_result, filtered)
    mat_result, filtered = _over_conversion_period(
        state, mat_result, filtered, admission, settled=settled
    )
    start_answer_related_read(state, mat_result)
    return mat_result, filtered


def _narrowed_to_period(
    state: ResolveState,
    mat_result: Materialised,
    admission: FacetAdmission,
    period: ConversionPeriod,
    *,
    requested: TimeWindow | None,
) -> tuple[Materialised, FilteredAnswer, str]:
    """The answer read over `period`'s window, departing `year_unavailable` naming the
    table that leaves the other years out and `requested`, the years asked
    (`_over_conversion_period`), with the years it shows."""
    state.date_request = narrowed_request(state.date_request, period)
    mat_result = over_conversion_period(mat_result, period, date_request=state.date_request)
    state.mat_result = mat_result
    filtered = filter_answer(
        mat_result,
        admission,
        date_request=state.date_request,
        coverage_index=state.coverage.index,
    )
    state.date_request = filtered.date_request
    warning, fact = conversion_period_departure(period, requested=requested, plan=filtered.plan)
    state.depart(warning, fact)
    assert fact.shown is not None
    return mat_result, filtered, fact.shown


def _answer_unit_filter(
    state: ResolveState, mat_result: Materialised
) -> dict[str, FacetAxisFilter] | None:
    """The literal unit filter, else the answer's twin cluster currency
    (`held_cluster_filter`) when the request binds no unit and its `series` code pins none.
    A code's pin narrowed the reads instead (`pipeline._unit_hold`)."""
    if (
        state.unit_facet_filter is not None
        or state.unit_request is not None
        or state.code_unit is not None
    ):
        return state.unit_facet_filter
    return held_cluster_filter(mat_result, state.cluster_currency)


def _install_filtered_answer(
    state: ResolveState, mat_result: Materialised, filtered: FilteredAnswer
) -> None:
    """Record the answer's coverage, headline, read plan and the request it settled
    (`facets.plan_answer`), whose window's opt-in the identity states, and restate the
    discovered-scope warning to count the members that plan serves, as the scope list and
    coverage do. A part whose read elected a composite (`ResolveState.reading`) counts the
    composite's parties instead, once its Spec is minted (`_build_definite_spec`)."""
    state.date_request = filtered.date_request
    state.elected_coverage = filtered.coverage
    state.elected_headline = filtered.headline
    state.elected_plan = filtered.plan
    reading = state.reading
    if state.opposite_labels is not None and (reading is None or reading.table is None):
        restate_role_scope_warnings(
            state.warnings,
            mat_result,
            members=stated_scope_members(mat_result, filtered.plan),
            boundary_roles=state.place.roles.roles,
            label_of=state.opposite_labels,
            unnamed_wholes=state.place.roles.unnamed_wholes,
        )


def _gate_carve_out(state: ResolveState, mat_result: Materialised) -> bool:
    """Whether a carve-out answers before the bound-unit gate is read: no member with data at
    the place, no place and no data, or a requirement the answer leaves unmet
    (`requirements.refusal_terms`, `_assemble_carve_outs`). The requirements are judged under
    the unit request the answer's identity binds (`_answer_facet_bindings`), as the Spec's
    carve-out judges them, so a part this refuses never reaches an answer."""
    return (
        mat_result.available_at_place is False
        or (state.destination_dcid is None and not mat_result.has_data)
        or bool(
            refusal_terms(
                state,
                state.shape_draft,
                state.bindings,
                served=bound_prices(_answer_facet_bindings(state, mat_result)),
            )
        )
    )


def _answer_observation_entities(
    state: ResolveState, mat_result: Materialised
) -> tuple[dict[str, list[str]], Warning | None]:
    """The entities the answer's observations bind by role, discovered members on their
    declared flow axis, with the warning their derivation raises (`_observation_entities`)."""
    roles = state.place.roles
    scope_destination_dcids, scope_origin_dcids = scope_axis_dcids(
        mat_result, state.place.probe_places
    )
    return _observation_entities(
        state.shape_draft,
        destination_dcids=scope_destination_dcids,
        destination_dcid=roles.obs_destination_dcid,
        origin_dcids=scope_origin_dcids or roles.origin_dcids,
    )


def _runs_unit_conversion(
    state: ResolveState, mat_result: Materialised, plan: ReadPlan | None
) -> bool:
    """Whether the bound-unit gate will read the answer's conversion: a bound unit, no
    carve-out ahead of the gate (`_gate_carve_out`), a `StatVar` to convert, and a plan that
    serves a `StatVar` the unit decision serves under its elected unit (`convertibility.unit_gate`). The plan the
    gate read is recorded for the final gate (`ResolveState.unit_gate_plan`)."""
    if state.bound_unit_outcome is None or not mat_result.sv_dcids:
        return False
    if _gate_carve_out(state, mat_result):
        return False
    obs_entities, _warning = _answer_observation_entities(state, mat_result)
    gate = unit_gate(
        mat_result,
        plan,
        state.unit_elected_selections,
        obs_entities,
        graph=state.materialise_graph,
        deadline=state.deadline,
    )
    state.unit_gate_plan = gate.plan
    return gate.reason is None


def _scope_beside_grounding(
    state: ResolveState, mat_result: Materialised, roles: EntityRoles
) -> list[str]:
    """The answer's scope members (`stated_scope_members`), when their labels and types can be
    read beside grounding, else none, which leaves the read to `_build_definite_spec`.

    The members come from the filtered plan, which is settled before grounding. They are read
    early only for an answer sure to build a Spec: a bound unit can still refuse at the gate,
    and a read within a composite's population can fail closed. A member that is also in
    `roles` waits too, since grounding reads its label and type and the later read takes them
    from the graph client's cache."""
    if state.bound_unit_outcome is not None or (
        state.reading is not None and state.reading.table is not None
    ):
        return []
    members = stated_scope_members(mat_result, state.elected_plan) or []
    return members if {dcid for dcid, _role in role_bindings(roles)}.isdisjoint(members) else []


def _early_scope_names(
    members: list[str], *, graph: EngineGraphClient
) -> tuple[dict[str, str], dict[str, str]] | None:
    """`fetch_scope_members`, or `None` when the graph fails it, since the Spec's build reads
    them again and decides what a failure costs the answer. A read that ran out of time raises,
    so that no answer waits for it twice."""
    try:
        return fetch_scope_members(members, graph=graph)
    except GraphDeadlineFailure:
        raise
    except GraphInfraError:
        logger.warning("the scope read beside grounding failed", exc_info=True)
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
    # reads to its unit (`pipeline._unit_hold`), and a national-currency pin refuses a plan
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
        _filtered = await read_index(
            filter_answer,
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
            composite=await asyncio.to_thread(_composite_as_read, state),
        )
        if _converted is not _filtered:
            _filtered = _converted
            state.unit_gate_plan = _filtered.plan
            _install_filtered_answer(state, mat_result, _filtered)

    # The preview converts by the unit request once units are elected per `StatVar`.
    _converted_by = state.unit_request if state.unit_elected_selections is not None else None
    # The answer lists the totals its read bound on axes the part leaves out, as a resubmit
    # of its composite lists them, and its identity leaves them out.
    _roles = roles_read(state.place.roles.roles, state.reading)
    _ground = functools.partial(
        _ground_answer,
        state.shape_draft,
        state.bindings,
        mat_result.sv_dcids,
        _roles,
        state.graph,
        # The filtered plan names the sources: under a unit request, the facets it serves
        # in the elected units. A conversion preview may read facets outside it.
        _filtered.plan,
        state.entity_label_text_by_dcid,
        unit_request=_converted_by,
        member_facts=mat_result.member_facts,
        open_axes=state.place.roles.open_axes,
    )
    if _scope := _scope_beside_grounding(state, mat_result, _roles):
        state.scope_names, grounding_result = await asyncio.to_thread(
            side_by_side, functools.partial(_early_scope_names, _scope, graph=state.graph), _ground
        )
    else:
        state.scope_names = None
        grounding_result = await asyncio.to_thread(_ground)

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
    if state.unit_as_declared:
        state.answer_facets = asked_as_declared(state.answer_facets)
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


@dataclasses.dataclass(frozen=True)
class _DefiniteSetup:
    """Read-only setup shared by one definite assembly."""

    available_at_place: bool | None
    confidence: Confidence | None
    obs_entities: dict[str, list[str]]
    probe_role_entities: dict[str, list[str]]
    flat_probe_entities: list[str]
    role_axis_facts: list[RoleAxisFactInput]
    # What the answer's preview reads, buffered or streamed (`dispatch.PreviewRead`).
    preview: PreviewRead
    entity_task: asyncio.Task[tuple[list[EntityOptions], list[EntityOptions], Warning | None]]
    slot_options_raw: list[SlotOptions]
    facet_probe: FacetProbe
    t0: int
    # The facets the answer's identity binds (`_answer_facet_bindings`), None when it binds
    # none.
    facet_bindings: dict[str, IdentityFacetBinding] | None
    # The answer's served test for counting options in memory. None for a subject-place
    # family (`option_coverage.role_served_filter`).
    served_filter: RoleServedFilter | None = None
    # What `slot_options_raw` was counted from (`option_coverage.option_axis_facts`).
    option_axis_facts: tuple[OptionServedFact, ...] = ()

    @property
    def facets_pinned(self) -> bool:
        """Whether the answer's identity binds a facet, which makes every option count the
        coverage probe states an upper bound."""
        return self.facet_bindings is not None

    @property
    def counts_pinned(self) -> bool:
        """Whether the identity binds a facet value the in-memory counts do not apply
        (`unit.conversion.pins_facets`), which makes each an upper bound."""
        return pins_facets(self.facet_bindings)


def _start_assemble_definite(state: ResolveState, mat_result: Materialised) -> _DefiniteSetup:
    """Build shared assembly inputs and launch entity options before other coverage probes."""
    # No-place results keep ``available_at_place=None``. A no-data match has no confidence.
    # Otherwise confidence uses the representative score.
    available_at_place, confidence = _place_confidence(
        destination_dcid=state.destination_dcid,
        available_at_place=mat_result.available_at_place,
        representative_score=state.shape_draft.representative_score,
        has_data=mat_result.has_data,
        retrieved=state.shape_draft.retrieved,
        sole_reading=state.status_plan.sole,
    )

    # Probe the region members confirmed during materialisation.
    destination_dcids = state.place.probe_places
    roles = state.place.roles
    # Build observation entities before coverage tasks so their fetch can overlap.
    obs_entities, obs_entities_warn = _answer_observation_entities(state, mat_result)
    if obs_entities_warn is not None:
        state.warnings.append(obs_entities_warn)
    # Option probes use a narrower entity set than observations and exclude discovered-scope
    # members. This keeps candidate and single-shape probes aligned.
    probe_role_entities = coverage_probe_role_entities(
        state.shape_draft,
        mat_result,
        destination_dcids=destination_dcids,
        destination_dcid=roles.obs_destination_dcid,
        origin_dcids=roles.origin_dcids,
    )
    # Bulk reads apply only to a plural, defaulted country scope. Single-place scopes use
    # the per-pair path.
    bulk_scope = bulk_scope_for(state.place, mat_result, sdmx=state.sdmx)
    # Entity options have no bound-unit gate, so launch them immediately. Their raw
    # values feed relaunch. Shared role-axis facts keep options and Spec aligned.
    t0 = now_ms()
    role_axis_facts = role_axis_facts_for_materialised(
        mat_result, shape=state.shape_draft, plan=state.elected_plan
    )
    entity_task = asyncio.create_task(
        asyncio.to_thread(
            _build_and_enrich_entity_options,
            state.shape_draft,
            roles.resolved_entities,
            state.entity_objects,
            mat_result.sv_dcids,
            date_request=state.date_request,
            graph=state.graph,
            sdmx=state.sdmx,
            include_option_coverage=state.include_option_coverage,
            role_axis_facts=role_axis_facts,
            place_dcids=destination_dcids,
        )
    )

    # Request-form elections filter observations through the elected selections. A flat
    # literal-unit predicate would reject converted observations, whose facets report native units.
    preview = PreviewRead(
        sv_dcids=tuple(mat_result.sv_dcids),
        obs_entities=obs_entities,
        plan=state.elected_plan,
        facet_filter=(
            None if state.unit_request is not None else _answer_unit_filter(state, mat_result)
        ),
        bulk_places=bulk_scope.places if bulk_scope is not None else None,
        member_facts=mat_result.member_facts,
        unit_request=state.unit_request,
        elected=state.unit_elected_selections,
        years=None,
        # The definition the answer is minted as decides the cut (`_minted_setup`).
        party_totals=None,
    )

    facet_bindings = _answer_facet_bindings(state, mat_result)
    return _DefiniteSetup(
        available_at_place=available_at_place,
        confidence=confidence,
        obs_entities=obs_entities,
        probe_role_entities=probe_role_entities,
        flat_probe_entities=_flat_obs_entities(probe_role_entities),
        role_axis_facts=role_axis_facts,
        preview=preview,
        entity_task=entity_task,
        slot_options_raw=state.slot_options,
        facet_probe=_answer_facet_probe(state, mat_result, probe_role_entities),
        t0=t0,
        facet_bindings=facet_bindings,
        served_filter=role_served_filter(
            state.shape_draft,
            probe_role_entities,
            open_axes=state.place.roles.open_axes,
            years=mat_result.preview_years,
            coverage=state.coverage.index,
            facets_pinned=pins_facets(facet_bindings),
            plan=state.elected_plan,
            conversion=counted_conversion(
                state.elected_plan, facet_bindings, catalogue=current_conversion_catalogue()
            ),
        ),
    )


def component_reads(state: ResolveState) -> ComponentReads:
    """The request clients a composite answer's component reads run on, with the request's
    catalogue as the part found it, before its source scope narrowed it."""
    return ComponentReads(
        identity_version=state.identity_version,
        graph=state.graph,
        sdmx=state.sdmx,
        coverage=state.coverage,
        materialise_graph=state.materialise_graph,
        materialise_sdmx=state.materialise_sdmx,
        rate_cache=state.rate_cache,
        deadline=state.deadline,
        catalogue=state.request_catalogue or current_catalogue(),
    )


def _preview_reader(state: ResolveState, read: PreviewRead) -> PreviewReader:
    """`read` bound to the request's clients."""
    return bind_preview_reader(state, read)


async def _fetch_definite_observations(
    setup: _DefiniteSetup, state: ResolveState
) -> tuple[SpecObservations, Warning | None]:
    """Read the answer's preview in a worker thread, for the buffered and SSE paths alike."""
    return await asyncio.to_thread(_preview_reader(state, setup.preview).observations)


def _decide_answer_scope(
    state: ResolveState, mat_result: Materialised, slots: list[Slot], setup: _DefiniteSetup
) -> ReadScope:
    """The scope the answer `_build_definite_spec` builds from `slots` states, built over
    the identity `build_spec` mints from the same arguments (`spec_build.answer_identity`)
    before the options are counted, so a composite answer launches no preview of the one
    table it read. `build_spec` takes that identity as given, since every argument it reads
    (`state`, `slots`, `mat_result.open_axes` and `setup.facet_bindings`) remains unchanged
    from here to there. The scope applies the provider choice the read elected
    (`ResolveState.reading`) and mints the Spec as the composite it compiles, where it
    compiles one (`reading.decide_read_scope`)."""
    answer = answer_identity(
        state.shape_model,
        slots,
        state.stat_vars,
        state.entity_objects,
        identity_version=state.identity_version,
        identity_entities=state.identity_entities,
        open_roles=mat_result.open_axes,
        requested_window=requested_window_from_date_request(state.date_request),
        facet_bindings=setup.facet_bindings,
        facets=state.answer_facets,
        resolved_sources=state.source_refs,
        plan=state.elected_plan,
        pin_scope=state.pin_scope,
        named_groups=request_named_groups(state, state.place.roles),
    )
    return decide_read_scope(
        answer,
        state.reading,
        identity_version=state.identity_version,
        selection=state.scope_selection,
        operations=state.operations,
        excluded=state.excluded_sources,
        coverage=state.coverage,
        catalogue=state.request_catalogue,
    )


async def _preview_unless_composite(
    scope: asyncio.Task[ReadScope], setup: _DefiniteSetup, state: ResolveState
) -> tuple[SpecObservations, Warning | None] | None:
    """The answer's preview (`_fetch_definite_observations`), read once its scope is
    decided. It is None for an answer whose scope compiles a composite, whose preview reads
    each component (`pipeline._with_composite_preview`)."""
    decided = await scope
    decision = decided.decision
    if decision is None or decision.composite:
        return None
    return await _fetch_definite_observations(_minted_setup(setup, decided.answer), state)


def _minted_setup(setup: _DefiniteSetup, answer: AnswerIdentity) -> _DefiniteSetup:
    """`setup` with its preview and its served test cut as a build of the definition the
    answer is minted as cuts its frame (`party_totals.minted_party_totals`). So the preview,
    buffered or streamed, the counted menus and the dataset the answer names agree."""
    party_totals = minted_party_totals(answer.identity)
    preview = dataclasses.replace(setup.preview, party_totals=party_totals)
    served_filter = (
        None
        if setup.served_filter is None
        else dataclasses.replace(setup.served_filter, party_totals=party_totals)
    )
    return dataclasses.replace(setup, preview=preview, served_filter=served_filter)


async def _count_minted_options(
    state: ResolveState,
    mat_result: Materialised,
    setup: _DefiniteSetup,
    scope: asyncio.Task[ReadScope],
) -> CountedSlotOptions:
    """The answer's counted menus (`counted_slot_options`). Where the request's answers leave
    party totals out (`AnswerProfile.party_totals_left_out`), the count waits for the scope and takes the
    cut of the definition the answer is minted as (`_minted_setup`). Any other count runs
    beside the scope decision, as does one of an answer that leaves the unshown out, which
    counts nothing (`counted_slot_options`)."""
    if (
        answer_profile.current().party_totals_left_out
        and not answer_profile.current().unshown_left_out
    ):
        setup = _minted_setup(setup, (await scope).answer)
    return await asyncio.to_thread(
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


@dataclasses.dataclass(frozen=True)
class _DefiniteCoverage:
    """Coverage results shared by Spec construction and finalisation."""

    # The answer's counted menus and what they were counted from (`counted_slot_options`).
    counted: CountedSlotOptions
    # The identity the answer's scope was decided over, which `build_spec` mints the Spec from.
    answer: AnswerIdentity
    # The scope decided over `answer` before the preview launched (`_decide_answer_scope`),
    # which the finished answer is checked against (`finished_scope`).
    decision: ScopeDecision
    # The composite the Spec is minted as, where its scope compiles one.
    minted: MintedComposite | None
    slot_options: list[SlotOptions]
    facet_options: list[FacetOptions]
    entity_options_raw: list[EntityOptions]
    entity_options: list[EntityOptions]
    obs_result: tuple[SpecObservations, Warning | None] | None
    eager_obs_availability: tuple[SpecObservations, Warning | None] | None


def _bound_unit_refusal(
    state: ResolveState, mat_result: Materialised, setup: _DefiniteSetup
) -> RegionResult | None:
    """The answer a bound unit request refuses with at the gate, or None when the elected
    plan serves a `StatVar` the unit decision serves under its unit and every served row converts, as grounding
    found it (`ResolveState.unit_coverage`). A pass whose conversion omits the rows of
    entities no currency names adds `currency_unmapped_omitted` to the answer's warnings."""
    gate_plan = state.unit_gate_plan if state.unit_gate_plan is not None else state.elected_plan
    reason = bound_unit_gate_reason(
        gate_plan,
        setup.obs_entities,
        unit_served(state.unit_elected_selections, mat_result.sv_dcids),
    )
    if reason is not None:
        return state.no_data(reason, llm_usage=state.var_usage)
    # Grounding ran the conversion on every path that reaches here (`_runs_unit_conversion`).
    coverage = state.unit_coverage
    if coverage.refusal is None:
        if (
            omitted := coverage.omitted_warning(catalogue=current_conversion_catalogue())
        ) is not None:
            state.warnings.append(omitted)
        return None
    # A bound outcome guarantees the unit request.
    return unit_conversion_refusal(
        state, coverage.refusal[1], unit_request=cast(IdentityUnitRequest, state.unit_request)
    )


async def _gather_definite_coverage(
    state: ResolveState,
    mat_result: Materialised,
    setup: _DefiniteSetup,
    count_task: asyncio.Task[CountedSlotOptions],
    decision_task: asyncio.Task[ReadScope],
    mark: AnswerMark,
) -> RegionResult | _DefiniteCoverage:
    """Check bound-unit availability, run eligible coverage probes, and await their tasks.

    `count_task` counts the answer's menus (`counted_slot_options`) beside the entity,
    facet and observation reads. The slot probe starts from its counted menus once it
    ends. `decision_task` decides the answer's scope (`_decide_answer_scope`), which the
    preview read waits on. An answer whose scope compiles a composite reads no preview
    here, buffered or streamed, nor does one whose preview waits for its Spec's count of
    series (`unshown_reads.reads_preview_early`), and the decision and the composite it
    mints are kept for the finished answer's check (`finished_scope`,
    `_DefiniteCoverage.decision` and `.minted`). A decision that mints no composite for rows
    read within one answers `failed_closed` back to `mark`. Unit refusals return a terminal
    result before slot and facet probes launch. Record option probe timing and return the
    coverage bundle otherwise.
    """
    # A known carve-out guarantees no definite result, so the part reads no preview and
    # runs no option probe.
    refuses = _gate_carve_out(state, mat_result)
    skip_coverage_probe = refuses or not state.stat_vars

    # The bound unit is decided from the answer's read plan before any fetch, so a request
    # without a preview reads none: the plan must serve a `StatVar` the unit decision serves, under its elected unit
    # (`bound_unit_gate`), and every row it serves must convert (`unit_coverage`). A
    # known carve-out decides first.
    if state.bound_unit_outcome is not None and not skip_coverage_probe:
        refusal = _bound_unit_refusal(state, mat_result, setup)
        if refusal is not None:
            tasks = (setup.entity_task, count_task, decision_task)
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            return refusal

    # Launch slot/facet probes with the buffered observations fetch to overlap network waits.
    # Facet options are built for every answer. A streamed request with option coverage
    # reads them in its trailing probe instead.
    slot_task: asyncio.Task[tuple[list[SlotOptions], Warning | None]] | None = None
    facet_task: asyncio.Task[tuple[list[FacetOptions], Warning | None]] | None = None
    if state.include_option_coverage and not skip_coverage_probe:
        slot_task = asyncio.create_task(_probe_counted_slot_options(state, setup, count_task))
    if not state.stream_slot_options and not skip_coverage_probe:
        facet_task = asyncio.create_task(
            asyncio.to_thread(
                _maybe_build_facet_options,
                setup.facet_probe,
                graph=state.graph,
                coverage=state.coverage.index,
                deadline=state.deadline,
            )
        )
    obs_fetch_task: asyncio.Task[tuple[SpecObservations, Warning | None] | None] | None = None
    if (
        state.include_observations
        and not state.stream_observations
        and not refuses
        and reads_preview_early(setup.preview)
    ):
        obs_fetch_task = asyncio.create_task(_preview_unless_composite(decision_task, setup, state))
    facet_options: list[FacetOptions] = []
    obs_result: tuple[SpecObservations, Warning | None] | None = None
    eager_obs_availability: tuple[SpecObservations, Warning | None] | None = None
    try:
        # Streaming defers points, but status and ``resolved.facets`` belong on the
        # immediate response. Fetch eagerly for every streamed preview but a composite's.
        # A later task sends points.
        if state.stream_observations and not refuses:
            eager_obs_availability = await _preview_unless_composite(decision_task, setup, state)
        answer_scope = await decision_task
        if answer_scope.decision is None:
            # Read within a composite's population, with no scope minting the composite.
            return failed_closed(state, mark)
        decision = answer_scope.decision
        found = await asyncio.to_thread(
            unread_headline, state, state.shape_draft, answer_scope.answer.identity, decision
        )
        unread = record_headline(state, found, elected=True)
        state.query_qualifiers = [*state.query_qualifiers, *unread]
        if unread:
            state.headline_providers = await asyncio.to_thread(
                providers_with_the_headline, answer_scope.answer.identity, decision
            )
        state.headline_phrases = await asyncio.to_thread(
            stated_headline_phrases,
            state,
            state.shape_draft,
            answer_scope.answer.identity,
            decision,
        )
        counted = await count_task
        # Keep the counted options unless a coverage probe ran.
        slot_options = counted.options
        entity_options_raw, entity_options, entity_coverage_warn = await setup.entity_task
        if entity_coverage_warn is not None:
            state.warnings.append(entity_coverage_warn)
        obs_result = await obs_fetch_task if obs_fetch_task is not None else None
        if slot_task is not None:
            slot_options, coverage_warn = await slot_task
            if coverage_warn is not None:
                state.warnings.append(coverage_warn)
        if facet_task is not None:
            facet_options, facet_coverage_warn = await facet_task
            if facet_coverage_warn is not None:
                state.warnings.append(facet_coverage_warn)
    finally:
        # Cancel and await pending worker tasks so cancellation cannot detach them.
        pending = [
            t
            for t in (
                setup.entity_task,
                count_task,
                decision_task,
                obs_fetch_task,
                slot_task,
                facet_task,
            )
            if t is not None and not t.done()
        ]
        if pending:
            for t in pending:
                t.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
    # Time inline enrichment only. Trailing SSE probes are excluded from response latency.
    state.timing["options"] = now_ms() - setup.t0

    return _DefiniteCoverage(
        counted=counted,
        answer=answer_scope.answer,
        decision=decision,
        minted=answer_scope.minted,
        slot_options=slot_options,
        facet_options=facet_options,
        entity_options_raw=entity_options_raw,
        entity_options=entity_options,
        obs_result=obs_result,
        eager_obs_availability=eager_obs_availability,
    )


async def _probe_counted_slot_options(
    state: ResolveState, setup: _DefiniteSetup, count_task: asyncio.Task[CountedSlotOptions]
) -> tuple[list[SlotOptions], Warning | None]:
    """Probe the menus `count_task` leaves uncounted (`_maybe_enrich_slot_options`) once it
    has counted them."""
    counted = await count_task
    return await asyncio.to_thread(
        _maybe_enrich_slot_options,
        state.shape_draft,
        state.bindings,
        counted.options,
        identity_version=state.identity_version,
        entities=state.place.roles.resolved_entities,
        open_axes=state.place.roles.open_axes,
        date_request=state.date_request,
        graph=state.graph,
        materialise_graph=state.materialise_graph,
        # Option probes use filtered entities. Observation fetches use the resolved scope.
        place_dcids=setup.flat_probe_entities,
        include_option_coverage=True,
        facets_pinned=setup.facets_pinned,
    )


def _answer_facet_bindings(
    state: ResolveState, mat_result: Materialised
) -> dict[str, IdentityFacetBinding] | None:
    """The facets the answer's identity binds: its bound unit request, else the unit its
    `series` code pins (`ResolveState.code_unit`), else its twin cluster's currency
    (`_cluster_currency_bindings`). None when it binds none."""
    if state.code_unit is not None:
        return {"unit": state.code_unit}
    if state.bound_unit_outcome is not None:
        # A bound outcome guarantees a unit request. The type checker cannot include that
        # attribute invariant through this access.
        return {
            "unit": IdentityFacetValueRequest(request=cast(IdentityUnitRequest, state.unit_request))
        }
    return _cluster_currency_bindings(state, mat_result)


def _cluster_currency_bindings(
    state: ResolveState, mat_result: Materialised
) -> dict[str, IdentityFacetBinding] | None:
    """The identity's unit binding for an answer narrowed to its twin cluster's currency,
    at its read (`ResolveState.cluster_currency`) or after it (`held_cluster_filter`)
    (`cluster_currency_binding`), so a mint of the Spec serves the same facets; else None."""
    if state.unit_facet_filter is not None or state.unit_request is not None:
        return None
    facet_filter = held_cluster_filter(mat_result, state.cluster_currency)
    if facet_filter is None:
        return None
    narrowed = narrow_facets_by_sv_to_filter(mat_result.facets_by_sv, facet_filter) or {}
    return {"unit": cluster_currency_binding([f for fs in narrowed.values() for f in fs])}


@dataclasses.dataclass(frozen=True)
class _DefiniteSpec:
    """The assembled Spec and its measure-partition/open-axis facts,
    `_finalize_definite_result`'s remaining inputs from `_build_definite_spec`."""

    spec: Spec
    measure_partition: MeasurePartition | None
    measure_siblings: tuple[MeasurePartition, ...]
    open_axis_facts: tuple[OpenAxisFact, ...]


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
        scope_labels, scope_types = (
            state.scope_names
            if state.scope_names is not None
            else fetch_scope_members(scope_member_dcids, graph=state.graph)
        )
        scope = build_scope(
            scope_axis(mat_result),
            scope_member_dcids,
            scope_labels,
            scope_types,
            unsettled=scope_unsettled(mat_result),
        )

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
        identity_version=state.identity_version,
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
        _depart_composite_omission(state, minted.mint)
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


def _drop_related_read(state: ResolveState) -> None:
    """Cancel the related-measures read started for the answer (`ResolveState.related_read`),
    whose result nothing will state."""
    if state.related_read is not None:
        cancel_related_reads((state.related_read,))
        state.related_read = None


def failed_closed(
    state: ResolveState,
    mark: AnswerMark,
    *,
    candidate: _Candidate | None = None,
    refusal: FacetNotAvailableError | FacetBindingUnsupportedError | None = None,
) -> RegionResult:
    """The refusal of an answer that cannot stand, describing `candidate` where the
    candidates door answers (`ResolveState.no_data(candidate=)`). It is the answer to
    `refusal` where its national-currency filtering refused
    (`phase_shared.national_currency_refusal`), else no_data `facet_not_available` for a
    definite answer read as a composite that no scope states. The refused answer contributes nothing: the part's warnings, departure
    facts, re-election warning and judgement are restored to `mark`, taken where its
    producer's answer became specific, before the elected answer is grounded or the
    candidates are (`ResolveState.mark_answer`), and the related-measures read started for
    it is cancelled."""
    state.restore(mark)
    _drop_related_read(state)
    if refusal is not None:
        return national_currency_refusal(state, refusal, candidate=candidate)
    return state.no_data("facet_not_available", candidate=candidate, llm_usage=state.var_usage)


async def finished_scope(
    state: ResolveState,
    spec: Spec,
    *,
    decision: ScopeDecision | None,
    minted: MintedComposite | None,
    reading: ReadingDecision | None,
) -> ScopeDecision | None:
    """The scope the finished definite answer `spec` states. It is `decision`, decided
    before the preview launched, where that decision states `spec`
    (`scope_decision.states_answer`), judged by `reading`, the reading the answer's rows
    were read under, and `minted`, the composite its Spec was minted as. Any other is a
    decision made for another answer, so `spec` is decided again
    (`scope_decision.decide_after_read`), which chooses nothing and fails closed. That
    decision reads coverage and scans families, so it alone runs off the event loop. It
    returns None where `spec` is minted as a composite or its rows were read within a
    composite's population, and the caller answers `failed_closed` in its place. Only a
    returned decision keeps `minted` on the state (`ResolveState.minted`).

    Each producer of a definite answer, `_assemble_definite_answer` and
    `candidate_collapse._assemble_definite`, calls it once, before its related read is
    awaited or any of its trailing tasks launch, and includes the decision it returns on the
    result (`RegionResult.scope_decision`)."""
    minted_as_spec = minted is not None and minted.mint.spec_id == spec.spec_id
    read_within = reading is not None and reading.table is not None
    if decision is None or not states_answer(
        decision, spec, minted=minted_as_spec, read_within=read_within
    ):
        logger.warning(
            "scope decided for %s before the preview launched, but the answer is %s",
            None if decision is None else decision.spec_id,
            spec.spec_id,
        )
        decision = await asyncio.to_thread(
            decide_after_read,
            spec,
            identity_version=state.identity_version,
            minted=minted_as_spec,
            read_within=read_within,
            selection=state.scope_selection,
            operations=state.operations,
            excluded=state.excluded_sources,
            coverage=state.coverage,
        )
    if decision is not None:
        state.minted = minted
    return decision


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
    (`composite_answer.CompositeRelaunch`), which `pipeline._with_composite_preview`
    launches. Its `whole_total_available` warnings are read over the identity its rows were
    read for and the populations its roles were read within
    (`state.whole_totals_as_read`)."""
    spec = await with_related(definite_spec.spec, state.related_read)
    minted = state.minted if decision.composite else None
    if not decision.composite and state.include_observations and not state.stream_observations:
        # A bound-unit check fetches observations whether or not a preview is asked for.
        # Without one the answer states nothing from that fetch, as its resubmit, which
        # fetches only for a preview, states nothing. A preview the early decision skipped
        # as a composite's is read here, as is one that waited for the Spec's count of series,
        # where the answer shows it.
        observations = coverage.obs_result
        if observations is None and shows_preview(setup.preview, spec):
            observations = await _fetch_definite_observations(setup, state)
        if observations is not None:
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
    # A composite's preview reads each component (`pipeline._with_composite_preview`).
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
    # The scope is decided from the answer's identity beside the coverage reads, so the
    # preview read can wait on it (`_gather_definite_coverage`), and so can the count
    # (`_count_minted_options`).
    decision_task = asyncio.create_task(
        asyncio.to_thread(_decide_answer_scope, state, mat_result, slots, setup)
    )
    # Every menu the answer, its coverage probe and its trailing events offer is counted
    # first, so an option that would serve nothing is dropped everywhere. The count runs beside
    # the coverage reads, which wait on the network.
    count_task = asyncio.create_task(_count_minted_options(state, mat_result, setup, decision_task))
    gathered = await _gather_definite_coverage(
        state, mat_result, setup, count_task, decision_task, mark
    )
    if isinstance(gathered, RegionResult):
        return gathered
    coverage = gathered
    state.slot_options = coverage.counted.options
    setup = dataclasses.replace(
        _minted_setup(setup, coverage.answer),
        slot_options_raw=coverage.counted.options,
        option_axis_facts=coverage.counted.facts,
    )

    # The scope's label and type reads, where grounding did not make them, run off the event
    # loop so the request deadline can fire.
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
    (`candidates.resolve_candidates`). Otherwise the elected shape answers alone: its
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
