from __future__ import annotations

import dataclasses
import functools
import logging
from collections.abc import Collection, Mapping
from types import MappingProxyType
from typing import NamedTuple, NoReturn, cast

from dfo_spec_kit import identity as identity_core

from dfo_apis.search.families.series.member_facts import ArcsMemberFacts
from dfo_apis.search.families.shape import is_role_bearing
from dfo_apis.search.families.values.measure_election import (
    entity_role_keys,
    served_open_axes,
    shape_query,
    slot_expansions,
)
from dfo_apis.search.families.values.measure_families import (
    observed_measure_family,
)
from dfo_apis.search.families.values.walked_members import (
    apply_declaration_version,
    apply_slot_expansions,
    canonicalise_identity,
)
from dfo_apis.search.models.parts.envelope import (
    Warning,
)
from dfo_apis.search.models.parts.warning_codes import (
    NO_MEMBER_ASSERTS_BOUND_PROPERTIES,
    NO_MEMBER_HAS_DATA_AT_PLACE,
)
from dfo_apis.search.models.spec.spec import (
    Spec,
)
from dfo_apis.search.models.spec.spec_id import bound_facet_axes, identity_spec_id
from dfo_apis.search.models.spec.trace import (
    ResolvedQualifier,
)
from dfo_apis.search.models.terms.grammar import ProvenanceRef, Shape, Slot
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
    IdentityFacetValueNationalCurrency,
    IdentityFacetValueRequest,
    IdentityUnitRequest,
)
from dfo_apis.search.models.terms.statvar import StatVar
from dfo_apis.search.models.terms.vocab import (
    EntityRoleKey,
    NoDataGate,
    NoDataReason,
)
from dfo_apis.search.retrieval.materialise.results import Materialised
from dfo_apis.search.retrieval.plans.elected_dataset import elected_datasets
from dfo_apis.search.retrieval.plans.read_plan import plan_probes, serves_nothing
from dfo_apis.search.retrieval.units.conversion import (
    ConversionPeriod,
    counted_conversion,
    pins_facets,
    with_unit_conversion,
)
from dfo_apis.search.retrieval.units.conversion_catalogue import current_conversion_catalogue
from dfo_apis.search.retrieval.units.departures import window_gap_fact
from dfo_apis.search.retrieval.units.unit_refs import unit_currency, unit_prices
from dfo_apis.search.runtime.errors import (
    EngineInfraError,
    EngineInputError,
    MintedQueryMismatch,
    raise_if,
)
from dfo_apis.stores.specs.runtime import import_search_query
from dfo_apis.stores.specs.v2 import FamilyUnplaced
from dfo_data_tools.indexes.binding.catalogue import unit_lifted_reads
from dfo_data_tools.indexes.code_index.model.shared import get_index, get_measure_index
from dfo_data_tools.materialise.rates.recipes import (
    NonCurrencyUnitError,
    RateCoverageGapError,
    RecipeNotDeclaredError,
    RoleAxisConflictError,
    RoleAxisNotDeclaredError,
    cause_from_recipe_error,
)
from dfo_data_tools.materialise.vocabulary.errors import (
    DefaultFacetUndefinedError,
    FacetBindingUnsupportedError,
    FacetNotAvailableError,
)
from dfo_data_tools.platform.wire.named import named_capped
from search.engine.envelope import now_ms
from search.engine.region.arcs import inapplicable_slots_from_arcs, unresolved_slots_from_arcs
from search.engine.region.convertibility import (
    BoundFacetCombinationsCeilingExceededError,
    UnitCoverageRefusal,
    bound_facet_refs,
    composite_omission_departure,
    conversion_period_departure,
    convertible_answer,
    decide_spec_unit,
    deflator_omission_departure,
    elected_unit_refs,
    narrowed_request,
    over_conversion_period,
    survivor_declared_roles,
    unit_gate,
    unit_request_period,
)
from search.engine.region.definition_materialise import _graph_labels, raise_role_candidate_refusal
from search.engine.region.definition_request import (
    DefinitionPayload,
    _facet_filter_from_bindings,
    _rebind_source_slot,
    _requested_window_for_id,
    _source_dcids_from_facets_provenance,
    _unit_request_basis_from_facets,
    definition_named_groups,
    posted_definition_plan,
    unit_hold_emptied,
)
from search.engine.region.definition_results import _no_data_region
from search.engine.region.definition_state import _DefinitionState
from search.engine.region.facets import (
    FacetAdmission,
    FilteredAnswer,
    answer_facets,
    filter_answer,
    national_currency_unservable,
)
from search.engine.region.grounding import (
    _build_entity,
    _ground_answer,
    _place_confidence,
    restate_role_scope_warnings,
)
from search.engine.region.materialise_step import (
    definition_family_total_absent_departure,
)
from search.engine.region.observations.entities import (
    _flat_obs_entities,
    answer_observation_entities,
    coverage_probe_role_entities,
)
from search.engine.region.observations.party_totals import plan_party_totals
from search.engine.region.option_coverage import (
    counted_slot_options,
    measure_served_counter,
    role_axis_facts_for_materialised,
    role_served_filter,
)
from search.engine.region.phase_timing import timed_step
from search.engine.region.related_read import submit_related_read
from search.engine.region.requirements import posted_refusal_terms, settle_posted
from search.engine.region.result import RegionResult
from search.engine.region.scope import (
    build_scope,
    fetch_scope_members,
    scope_axis,
    scope_unsettled,
    stated_scope_members,
)
from search.engine.region.state import _elected_stat_vars
from search.engine.region.whole_totals import newer_year_warnings, whole_total_warnings
from search.engine.spec_build import (
    AnswerIdentity,
    answer_identity,
    bind_when_slot,
    build_shape_model,
    build_spec,
    build_stat_vars,
)

logger = logging.getLogger(__name__)


def _decide_unit_convertibility(state: _DefinitionState, mat_result: Materialised) -> None:
    """Decide convertibility once per `StatVar` for a request-form unit, before facet refusal.

    The elected facets narrow grounding, coverage, availability and observations alike.

    Raises:
        EngineInfraError: the materialise clients are missing.
        EngineInputError: the unit cannot be decided or converted.
    """
    _unit_binding = (state.inp.identity.facets or {}).get("unit")
    _convertibility_request = (
        _unit_binding.request if isinstance(_unit_binding, IdentityFacetValueRequest) else None
    )
    if _convertibility_request is None:
        return
    if state.materialise_graph is None or state.materialise_sdmx is None:
        raise EngineInfraError(
            "materialise graph/sdmx client not initialised; cannot decide this "
            "bound unit request's own convertibility"
        )
    # The observations preview probes the same set.
    _decision_role_bindings, _ = answer_observation_entities(
        state.shape_draft, mat_result, state.place
    )
    # No entity to decide for. The facet-refusal gates handle it.
    if not _decision_role_bindings:
        return
    _bound_facets = bound_facet_refs(state.inp.identity.facets, state.source_dcids)
    _declared_roles = survivor_declared_roles(mat_result)
    try:
        state.elected_unit = decide_spec_unit(
            mat_result.sv_dcids,
            unit_request=_convertibility_request,
            role_bindings=_decision_role_bindings,
            declared_roles=_declared_roles,
            bound_facets=_bound_facets,
            years=mat_result.preview_years,
            graph=state.materialise_graph,
            sdmx=state.materialise_sdmx,
            coverage=state.coverage.index,
            probes=plan_probes(mat_result.read_plan),
            datasets=elected_datasets(mat_result.member_facts),
            deadline=state.deadline,
        )
    except NonCurrencyUnitError as exc:
        raise unit_refusal_input_error(exc) from exc
    except (RoleAxisNotDeclaredError, RoleAxisConflictError) as exc:
        detail = str(exc)
        raise EngineInputError(
            detail,
            code="request_invalid",
            status=422,
            pointer="/input/facets/unit",
        ) from exc
    except BoundFacetCombinationsCeilingExceededError as exc:
        detail = str(exc)
        raise EngineInputError(
            detail,
            code="facet_probe_ceiling",
            status=422,
            pointer="/input/facets/unit",
        ) from exc
    except (RecipeNotDeclaredError, RateCoverageGapError) as exc:
        raise unit_refusal_input_error(exc) from exc
    except (FacetNotAvailableError, DefaultFacetUndefinedError) as exc:
        # Refused before the observations fetch, as `facet_refusal` does.
        detail = exc.detail or str(exc)
        raise EngineInputError(
            detail,
            code="facet_not_available",
            status=422,
            pointer="/input/facets/unit",
        ) from exc


def unit_refusal_input_error(exc: UnitCoverageRefusal) -> EngineInputError:
    if isinstance(exc, NonCurrencyUnitError):
        detail = str(exc)
        return EngineInputError(
            detail,
            code=exc.code,
            status=exc.status,
            pointer="/input/facets/unit",
        )
    detail = exc.detail or str(exc)
    return EngineInputError(
        detail,
        code=exc.code,
        status=exc.status,
        pointer="/input/facets/unit",
        cause=cause_from_recipe_error(exc),
    )


def _narrow_ground_facets(state: _DefinitionState, mat_result: Materialised) -> None:
    """Rebuild the facet filter after unit convertibility and apply it before any election, so a
    resubmit states what its first answer did.
    """
    _elected_units = state.elected_units = (
        elected_unit_refs(state.elected_unit) if state.elected_unit is not None else None
    )
    _facet_filter = state.facet_filter = _facet_filter_from_bindings(
        state.graph,
        state.source_dcids,
        state.inp.identity.facets,
        elected_units=_elected_units,
        deadline=state.deadline,
        plan=state.definition_plan,
    )
    unit = (state.inp.identity.facets or {}).get("unit")
    try:
        if isinstance(unit, IdentityFacetValueNationalCurrency):
            raise_if(national_currency_unservable(mat_result.read_plan))
        _filtered = filter_answer(
            mat_result,
            FacetAdmission(axes=_facet_filter, elected_units=_elected_units),
            date_request=state.date_request,
            coverage_index=state.coverage.index,
        )
    except (FacetNotAvailableError, FacetBindingUnsupportedError) as exc:
        raise EngineInputError(
            exc.detail or str(exc),
            code=exc.code,
            status=exc.status,
            pointer="/input/facets/unit",
        ) from exc
    _install_narrowed_answer(state, mat_result, _filtered)


def keeps_every_year(inp: DefinitionPayload) -> bool:
    """Whether the answer is minted under an id that names every year of its window: a stored
    definition or identity version 2. A narrower read would state fewer years than its build
    reads.
    """
    if inp.stored or inp.minted_as is not None:
        return True
    return inp.composite is not None and inp.composite.identity_version == 2


def _over_conversion_period(state: _DefinitionState, mat_result: Materialised) -> Materialised:
    """The answer over the conversion period when the tables cover only part of the served years,
    departing `year_unavailable`. Unchanged for a stored definition or a composite that serves a
    year outside the period.
    """
    request = _converted_by(state)
    if request is None:
        return mat_result
    catalogue = current_conversion_catalogue()
    period = (
        unit_request_period(
            state.narrowed_plan,
            request,
            state.elected_unit or {},
            declared_roles=survivor_declared_roles(mat_result),
            catalogue=catalogue,
            composite=state.composite,
        )
        if not keeps_every_year(state.inp)
        else None
    )
    if period is not None and not _outlived_by_composite(state, period):
        mat_result = _narrowed_to_period(state, mat_result, period)
    omission = deflator_omission_departure(
        state.narrowed_plan, request, coverage_index=state.coverage.index, catalogue=catalogue
    )
    if state.composite is not None:
        omission = composite_omission_departure(state.composite, catalogue=catalogue) or omission
    if omission is not None:
        state.warnings.append(state.depart(*omission))
    return mat_result


def _outlived_by_composite(state: _DefinitionState, period: ConversionPeriod) -> bool:
    """Whether the composite serves a year outside `period`, so an answer over the period alone
    would state fewer years than the dataset has.
    """
    first, last = period.years
    if state.composite is not None:
        years = state.composite.years
    elif period.limited_by == "deflators":
        years = sorted(state.preview_years or ())
    else:
        years = []
    return bool(years) and (years[0] < first or years[-1] > last)


def _narrowed_to_period(
    state: _DefinitionState, mat_result: Materialised, period: ConversionPeriod
) -> Materialised:
    requested = state.date_request.window if state.date_request is not None else None
    state.date_request = narrowed_request(state.date_request, period)
    mat_result = over_conversion_period(mat_result, period, date_request=state.date_request)
    state.mat_result = mat_result
    _narrow_ground_facets(state, mat_result)
    state.warnings.append(
        state.depart(
            *conversion_period_departure(period, requested=requested, plan=state.narrowed_plan)
        )
    )
    return mat_result


def _install_narrowed_answer(
    state: _DefinitionState, mat_result: Materialised, filtered: FilteredAnswer
) -> None:
    state.date_request = filtered.date_request
    state.narrowed_coverage = filtered.coverage
    state.narrowed_headline = filtered.headline
    state.narrowed_plan = filtered.plan
    if state.opposite_labels is not None and state.composite is None:
        restate_role_scope_warnings(
            state.warnings,
            mat_result,
            members=stated_scope_members(mat_result, filtered.plan),
            boundary_roles=state.place.roles.roles,
            label_of=state.opposite_labels,
        )


class _GroundedModels(NamedTuple):
    slots: list[Slot]
    shape: Shape
    stat_vars: list[StatVar]
    source_refs: list[ProvenanceRef]
    labels: dict[str, str]
    inapplicable_slots: list[str]
    unresolved_slots: list[str]


def _ground_answer_and_models(
    state: _DefinitionState, mat_result: Materialised, roles: list[tuple[str, EntityRoleKey]]
) -> _GroundedModels:
    t0 = now_ms()
    grounding = _ground_answer(
        state.shape_draft,
        state.bindings,
        mat_result.sv_dcids,
        roles,
        state.graph,
        state.narrowed_plan,
        unit_request=_converted_by(state),
        member_facts=mat_result.member_facts,
        open_axes=state.place.roles.open_axes,
    )
    (
        five_tuple_refs,
        role_refs,
        slots,
        slot_key_models,
        sv_refs,
        entity_data,
        source_refs,
        slot_options,
        _draft_inapplicable_slots,  # unused: draft-kind-derived, see below for why
        _ground_warnings,
        labels,
    ) = grounding
    state.slot_options = slot_options
    state.ground_warnings = list(_ground_warnings)

    # The wire's unbound state means both widened and inapplicable, so derive slot states from
    # confirmed arcs.
    inapplicable_slots = inapplicable_slots_from_arcs(
        slots=slots,
        sv_dcids=state.resolved_stat_var_dcids,
        arcs_by_sv=state.resolved_arcs,
    )
    unresolved_slots = unresolved_slots_from_arcs(
        slots=slots,
        sv_dcids=state.resolved_stat_var_dcids,
        arcs_by_sv=state.resolved_arcs,
    )

    # The admitted population can exceed the winner count. A flagged carrier has no population
    # record.
    shape_model = build_shape_model(
        state.shape_draft,
        slot_key_models,
        five_tuple_refs,
        member_count=(
            mat_result.population.admitted if mat_result.population is not None else len(sv_refs)
        ),
        members=mat_result.served_members,
    )
    stat_vars = build_stat_vars(
        sv_refs,
        state.shape_draft.shape_id,
        slots,
        plan=state.narrowed_plan,
        destination_confirmed=mat_result.destination_confirmed,
        arcs_by_sv=state.resolved_arcs,
    )
    state.entities = [_build_entity(rd, er, etr, role_refs) for rd, er, etr in entity_data]
    slots = bind_when_slot(slots, window=state.narrowed_coverage.window)
    slots = _rebind_source_slot(slots, state.source_dcids, state.graph, deadline=state.deadline)
    state.timing["answer"] = now_ms() - t0
    return _GroundedModels(
        slots=slots,
        shape=shape_model,
        stat_vars=stat_vars,
        source_refs=source_refs,
        labels=labels,
        inapplicable_slots=inapplicable_slots,
        unresolved_slots=unresolved_slots,
    )


def _derive_observation_entities(state: _DefinitionState, mat_result: Materialised) -> None:
    """Derive the observation and probe entities before grounding, which the facet check, conversion
    and option probe read.
    """
    place = state.place
    state.obs_entities, state.obs_entities_warning = answer_observation_entities(
        state.shape_draft, mat_result, place
    )
    # Coverage probes do not fan out across recipients. Observations do.
    state.probe_role_entities = coverage_probe_role_entities(
        state.shape_draft,
        mat_result,
        destination_dcids=place.probe_places,
        destination_dcid=place.roles.obs_destination_dcid,
        origin_dcids=place.roles.origin_dcids,
    )
    state.flat_probe_entities = _flat_obs_entities(state.probe_role_entities)


def _converted_by(state: _DefinitionState) -> IdentityUnitRequest | None:
    unit = (state.inp.identity.facets or {}).get("unit")
    if state.elected_unit is None or not isinstance(unit, IdentityFacetValueRequest):
        return None
    return unit.request


def _member_query(definition: BaseIdentity) -> dict:
    document = (
        BaseIdentity.model_validate(posted_definition_plan(definition).query.document).model_dump(
            mode="json", exclude_none=True
        )
        if definition.identity_version == 2
        else definition.model_dump(mode="json", exclude_none=True)
    )
    for member in ("facets", "open_roles"):
        if not document.get(member):
            document.pop(member, None)
    return identity_core.build_projection(document)


def _as_read(answer: AnswerIdentity, minted_as: BaseIdentity) -> BaseIdentity:
    """`minted_as` as the engine reads it for `answer`, so a definition that differs only in form
    compares equal.
    """
    if minted_as.identity_version == 2:
        return minted_as
    if answer.identity.identity_version != 2:
        return canonicalise_identity(minted_as)
    try:
        imported = import_search_query(
            minted_as.model_dump(mode="json", exclude_none=True), family=answer.identity.family
        )
    except identity_core.IdentityError:
        return minted_as
    return BaseIdentity.model_validate(imported)


def _without_values(
    definition: BaseIdentity, unread: Mapping[str, Collection[str]]
) -> BaseIdentity:
    if not unread:
        return definition
    document = definition.model_dump(mode="json", exclude_none=True)
    for slot in document["slots"]:
        binding = slot["binding"]
        if binding["state"] != "set" or slot["property"] not in unread:
            continue
        refs = [ref for ref in binding["refs"] if ref not in unread[slot["property"]]]
        slot["binding"] = (
            {"state": "set", "refs": refs} if len(refs) > 1 else {"state": "value", "ref": refs[0]}
        )
    return BaseIdentity.model_validate(document)


def minted_answer(
    answer: AnswerIdentity,
    minted_as: BaseIdentity,
    *,
    unread: Mapping[str, Collection[str]] = MappingProxyType({}),
) -> AnswerIdentity:
    """`answer` minted as the posted identity `minted_as`. `unread` values have no member, so
    leaving them out reads the same rows.

    Raises:
        EngineInputError: `requested_option_unavailable`, for a source the definition plan does not
            admit.
        MintedQueryMismatch: the answer's member query differs from that of `minted_as`.
    """
    spec_id = identity_spec_id(minted_as)
    if minted_as.identity_version == 2:
        plan = posted_definition_plan(minted_as)
        outside = sorted({s.ref for s in answer.resolved_sources if not plan.admits_facet(s.ref)})
        if outside:
            raise EngineInputError(
                f"Dataset {spec_id} reads only its family's datasets, and its members "
                f"resolve from {', '.join(outside)}",
                code="requested_option_unavailable",
                status=422,
                pointer="/input/identity/family",
            )
    read = _member_query(answer.identity)
    posted = _member_query(_as_read(answer, _without_values(minted_as, unread)))
    if read != posted:
        members = sorted(
            key for key in read.keys() | posted.keys() if read.get(key) != posted.get(key)
        )
        raise MintedQueryMismatch(spec_id, members=members)
    return dataclasses.replace(answer, spec_id=spec_id, identity=minted_as)


def _ground_and_build_spec(
    state: _DefinitionState, mat_result: Materialised, roles: list[tuple[str, EntityRoleKey]]
) -> Spec:
    """Ground the answer and build the Spec. Option-coverage probes wait until the result is
    definite.
    """
    grounded = _ground_answer_and_models(state, mat_result, roles)
    facet_options: list = []
    # A flagged-unavailable Spec is low confidence. A no-place non-match leaves it unset.
    _available_at_place, _confidence = _place_confidence(
        destination_dcid=state.entity_dcid,
        available_at_place=mat_result.available_at_place,
        representative_score=state.shape_draft.representative_score,
        has_data=mat_result.has_data,
        retrieved=state.shape_draft.retrieved,
    )
    _scope = None
    _scope_member_dcids = stated_scope_members(mat_result, state.narrowed_plan)
    if _scope_member_dcids is not None:
        _scope_labels, _scope_types = fetch_scope_members(_scope_member_dcids, graph=state.graph)
        _scope = build_scope(
            scope_axis(mat_result),
            _scope_member_dcids,
            _scope_labels,
            _scope_types,
            unsettled=scope_unsettled(mat_result),
        )
    slots = apply_slot_expansions(grounded.slots, slot_expansions(state.bindings))
    _served_members = _served_member_facts(state)
    _survivor_facts = dict(zip(state.resolved_stat_var_dcids, _served_members, strict=True))
    _open_axis_facts = served_open_axes(
        state.bindings,
        mat_result.sv_dcids,
        _survivor_facts,
        value_labels=state.shape_draft.value_labels or {},
    )
    state.open_axis_facts = _open_axis_facts
    # Count menus before the Spec takes them, so finalisation starts from the counted ones.
    _conversion = counted_conversion(
        state.narrowed_plan, state.inp.identity.facets, catalogue=current_conversion_catalogue()
    )
    _served_filter = role_served_filter(
        state.shape_draft,
        state.probe_role_entities,
        open_axes=state.place.roles.open_axes,
        years=mat_result.preview_years,
        coverage=state.coverage.index,
        facets_pinned=pins_facets(state.inp.identity.facets),
        plan=state.narrowed_plan,
        conversion=_conversion,
        # Counted under the definition's party-totals cut, as its preview and build are.
        party_totals=(
            None if state.definition_plan is None else plan_party_totals(state.definition_plan)
        ),
    )
    _counted = counted_slot_options(
        state.slot_options,
        slots=slots,
        shape=state.shape_draft,
        bindings=state.bindings,
        plan=state.narrowed_plan,
        member_facts=_survivor_facts,
        served_filter=_served_filter,
        facets_pinned=pins_facets(state.inp.identity.facets),
        conversion=_conversion,
    )
    state.slot_options = _counted.options
    state.option_axis_facts = _counted.facts
    state.served_filter = _served_filter
    state.served_members = tuple(_served_members)
    _role_axis_facts = role_axis_facts_for_materialised(
        mat_result, shape=state.shape_draft, plan=state.narrowed_plan
    )
    state.role_axis_facts = tuple(_role_axis_facts)
    named_groups = definition_named_groups(state.inp, graph=state.graph, deadline=state.deadline)
    facets = answer_facets(
        state.narrowed_plan,
        grounded.labels,
        bound_axes=dict.fromkeys(bound_facet_axes(slots, state.inp.identity.facets), "bound"),
        request_basis=_unit_request_basis_from_facets(state.inp.identity.facets),
        unit_request=_converted_by(state),
        currency_of=functools.partial(unit_currency, state.graph, deadline=state.deadline),
        prices_of=functools.partial(unit_prices, state.graph, deadline=state.deadline),
        qualifier=state.shape_draft.meas_qual_dcid,
        member_facts=_survivor_facts,
    )
    requested_window = _requested_window_for_id(state.date_request)
    minted = (
        None
        if state.inp.minted_as is None
        else minted_answer(
            answer_identity(
                grounded.shape,
                slots,
                grounded.stat_vars,
                state.entities,
                identity_version=state.identity_version,
                identity_entities=None,
                open_roles=mat_result.open_axes,
                requested_window=requested_window,
                facet_bindings=state.inp.identity.facets,
                facets=facets,
                resolved_sources=grounded.source_refs,
                plan=state.narrowed_plan,
                pin_scope=None,
                named_groups=named_groups,
            ),
            state.inp.minted_as,
            unread=state.unread_values,
        )
    )
    spec = state.spec = build_spec(
        identity_version=state.identity_version,
        composite=state.composite,
        answer=minted,
        shape=grounded.shape,
        slots=slots,
        stat_vars=grounded.stat_vars,
        entities=state.entities,
        coverage=state.narrowed_coverage,
        plan=state.narrowed_plan,
        preview_years=state.preview_years,
        headline=state.narrowed_headline,
        coverage_index=state.coverage.index,
        coverage_stamp=mat_result.coverage_stamp,
        scope=_scope,
        resolved_sources=grounded.source_refs,
        facets=facets,
        slot_options=state.slot_options,
        facet_options=facet_options,
        available_at_place=_available_at_place,
        confidence=_confidence,
        requested_window=requested_window,
        open_roles=mat_result.open_axes,
        inapplicable_slots=grounded.inapplicable_slots,
        unresolved_slots=grounded.unresolved_slots,
        # `exact` is False when the population was measured over a capped recall sample.
        stat_vars_member_count=(
            mat_result.population.confirmed if mat_result.population is not None else None
        ),
        stat_vars_member_count_exact=(
            mat_result.population.member_count_exact if mat_result.population is not None else True
        ),
        facet_bindings=state.inp.identity.facets,
        # No text is parsed on resubmit, so bindings keep their binder provenance.
        measure_elected_properties=state.measure_elected_properties,
        measure_partition=state.measure_partition,
        measure_siblings=state.measure_siblings,
        open_axis_facts=_open_axis_facts,
        role_axis_facts=_role_axis_facts,
        named_groups=named_groups,
        measure_served_rows=measure_served_counter(_served_filter),
        walked=state.walked,
    )
    spec = with_unit_conversion(
        spec,
        members=_served_members,
        plans=(state.narrowed_plan,) if state.narrowed_plan is not None else (),
    )
    spec = state.spec = apply_declaration_version(spec, state.bindings)
    if state.composite is not None:
        state.warnings[:] = state.composite.role_scope_warnings(state.warnings, spec)
    # Slots the posted identity leaves open count as named, so no lone breakdown is stated.
    if (family_total_absent := mat_result.family_total_absent) is not None:
        state.ground_warnings.append(
            state.depart(
                *definition_family_total_absent_departure(
                    family_total_absent,
                    spec=spec,
                    label_of=functools.partial(_graph_labels, state.graph),
                )
            )
        )
    return spec


def _no_data_gate_holds(
    state: _DefinitionState, mat_result: Materialised, required: tuple[ResolvedQualifier, ...]
) -> bool:
    return (
        bool(required)
        or mat_result.available_at_place is False
        or (state.entity_dcid is None and not mat_result.has_data)
    )


def _ground_build_gates(
    state: _DefinitionState,
    mat_result: Materialised,
    spec: Spec,
    *,
    required: tuple[ResolvedQualifier, ...],
    facet_checked: bool,
) -> RegionResult | None:
    """Apply no-data gates, then check bound facet availability.

    A posted value left unapplied refuses `qualifier_not_bound`. A unit that emptied a place takes
    the facet refusal first, so data in another unit refuses as a first answer does. None goes on to
    finalisation.
    """
    if (
        (state.source_dcids and is_role_bearing(state.shape_draft)) or unit_hold_emptied()
    ) and not facet_checked:
        _raise_facet_refusal(state, mat_result)
        facet_checked = True
    settle_posted(state)
    if required:
        return _flagged_refusal(state, spec, "qualifier_not_bound", unbound_qualifiers=required)
    if mat_result.available_at_place is False:
        return _flagged_refusal(state, spec, "no_observations", gate=NO_MEMBER_HAS_DATA_AT_PLACE)
    if state.entity_dcid is None and not mat_result.has_data:
        return _flagged_refusal(
            state, spec, "no_matching_slice", gate=NO_MEMBER_ASSERTS_BOUND_PROPERTIES
        )
    if not facet_checked:
        _raise_facet_refusal(state, mat_result)
    return None


def read_whole_total_warnings(state: _DefinitionState, spec: Spec) -> list[Warning]:
    """`whole_total_available` for `spec`, over the identity the resubmit read. A composite's is its
    table identity.
    """
    read = spec.definition.identity if state.composite is None else state.inp.identity
    wholes = whole_total_warnings(
        spec, identity=read, populations=state.inp.populations, coverage=state.coverage.index
    )
    return [*newer_year_warnings(spec), *wholes]


def _flagged_refusal(
    state: _DefinitionState,
    spec: Spec,
    reason: NoDataReason,
    *,
    gate: NoDataGate | None = None,
    unbound_qualifiers: tuple[ResolvedQualifier, ...] = (),
) -> RegionResult:
    """Refuse `reason` with `spec` as the flagged match."""
    return _no_data_region(
        reason,
        warnings=(
            *state.refusal_warnings(),
            *read_whole_total_warnings(state, spec),
        ),
        flagged_match=(spec,),
        gate=gate,
        elected_stat_vars=_elected_stat_vars(state.mat_result, state.shape_draft),
        unbound_qualifiers=unbound_qualifiers,
    )


def _raise_facet_refusal(state: _DefinitionState, mat_result: Materialised) -> None:
    """Raise the refusal of a bound facet the members lack.

    Role-bearing pins are judged on role candidates, provenance over their lifetime. The subject
    path reads facets unwindowed with the unit filter lifted, so a refusal names the units present.
    """
    with unit_lifted_reads():
        _raise_unheld_facet_refusal(state, mat_result)


def _raise_unheld_facet_refusal(state: _DefinitionState, mat_result: Materialised) -> None:
    # Imported here to avoid a cycle during region package initialisation.
    from search.engine.facet_refusals import facet_refusal

    if is_role_bearing(state.shape_draft):
        raise_role_candidate_refusal(
            state,
            mat_result.sv_dcids,
            member_facts=mat_result.member_facts,
            role_bindings=state.probe_role_entities,
            years=mat_result.preview_years,
        )
    else:
        raise_if(
            facet_refusal(
                state.graph,
                list(mat_result.sv_dcids),
                state.flat_probe_entities,
                state.inp.identity.facets,
                elected_units=state.elected_units,
                datasets=elected_datasets(mat_result.member_facts),
                deadline=state.deadline,
            )
        )


def _refuse_unplaced(
    state: _DefinitionState, mat_result: Materialised, unplaced: FamilyUnplaced
) -> NoReturn:
    """Refuse a resubmit whose answer no dataset family holds, at the source pin where it has one."""
    pinned = _source_dcids_from_facets_provenance(state.inp.identity.facets)
    if not pinned:
        raise unplaced
    logger.warning("resubmit with a pinned source placed in no dataset family: %s", unplaced)
    _raise_facet_refusal(state, mat_result)
    raise EngineInputError(
        "no one dataset holds this answer under the requested facet binding(s) -- "
        f"provenance: {named_capped(pinned)}",
        code="facet_not_available",
        status=422,
        pointer="/input/facets/provenance",
    ) from unplaced


def _phase_ground_build(state: _DefinitionState) -> RegionResult | None:
    """Decide unit convertibility, narrow facets, build the Spec and apply the gates. Option probes
    and previews are left to finalisation.
    """
    mat_result = cast(Materialised, state.mat_result)
    with timed_step(state, "ground_related"):
        _start_related_read(state)

    with timed_step(state, "ground_units"):
        _decide_unit_convertibility(state, mat_result)

    with timed_step(state, "ground_facets"):
        _narrow_ground_facets(state, mat_result)
        mat_result = _over_conversion_period(state, mat_result)
    required = posted_refusal_terms(state)

    # Data only in other years answers `no_observations` before a Spec is grounded. A dropped posted
    # value ranks first.
    if (gap := mat_result.window_gap) is not None and not required:
        family = mat_result.family_total_absent
        return _no_data_region(
            "no_observations",
            warnings=(
                *state.warnings,
                *(
                    [
                        state.depart(
                            *definition_family_total_absent_departure(
                                family,
                                spec=None,
                                label_of=functools.partial(_graph_labels, state.graph),
                            )
                        )
                    ]
                    if family is not None
                    else []
                ),
            ),
            elected_stat_vars=_elected_stat_vars(state.mat_result, state.shape_draft),
            window_gap_fact=window_gap_fact(gap),
        )

    _derive_observation_entities(state, mat_result)
    # Convert only where finalisation's unit gate reads it, after the facet check, which follows
    # both no-data gates.
    with timed_step(state, "ground_convert"):
        facet_checked = _may_convert(state, mat_result, required)
        if facet_checked:
            _raise_facet_refusal(state, mat_result)
            if _unit_gate_passes(state, mat_result):
                _convert_narrowed_answer(state, mat_result)

    try:
        spec = _ground_and_build_spec(state, mat_result, state.place.roles.roles)
    except FamilyUnplaced as exc:
        _refuse_unplaced(state, mat_result, exc)
    with timed_step(state, "ground_gates"):
        return _ground_build_gates(
            state, mat_result, spec, required=required, facet_checked=facet_checked
        )


def _served_member_facts(state: _DefinitionState) -> list[ArcsMemberFacts]:
    """Flagged carriers omit `member_facts`, and `resolved_arcs` is on every path."""
    return [
        ArcsMemberFacts(arcs=state.resolved_arcs[dcid]) for dcid in state.resolved_stat_var_dcids
    ]


def _start_related_read(state: _DefinitionState) -> None:
    """Start the survivors' related-measures reads on a separate thread."""
    role_keys = entity_role_keys(
        state.place.roles.resolved_entities,
        open_axes=state.place.roles.open_axes,
    )
    state.measure_partition, state.measure_siblings = observed_measure_family(
        state.shape_draft,
        get_index(),
        get_measure_index().axes,
        shape_query(
            state.shape_draft,
            state.bindings,
            role_keys.bound,
            open_role_keys=role_keys.open,
        ),
        _served_member_facts(state),
    )
    state.related_read = submit_related_read(
        stat_vars=state.resolved_stat_var_dcids,
        measure_partition=state.measure_partition,
        places=state.place.roles.roles,
        arcs=state.resolved_arcs,
        window=_requested_window_for_id(state.date_request),
        graph=state.graph,
        request_deadline=state.deadline,
    )


def _may_convert(
    state: _DefinitionState, mat_result: Materialised, required: tuple[ResolvedQualifier, ...]
) -> bool:
    """Whether finalisation reaches its bound-unit gate."""
    plan = state.narrowed_plan
    return not (
        _no_data_gate_holds(state, mat_result, required)
        or not isinstance((state.inp.identity.facets or {}).get("unit"), IdentityFacetValueRequest)
        or plan is None
        or serves_nothing(plan)
    )


def _unit_gate_passes(state: _DefinitionState, mat_result: Materialised) -> bool:
    """Whether the unit gate passes before the conversion runs."""
    gate = unit_gate(
        mat_result,
        state.narrowed_plan,
        state.elected_unit,
        state.obs_entities,
        graph=state.materialise_graph,
        deadline=state.deadline,
    )
    state.unit_gate_plan = gate.plan
    return gate.reason is None


def _convert_narrowed_answer(state: _DefinitionState, mat_result: Materialised) -> None:
    """Run the conversion over the narrowed plan, so grounding reads it without the omitted rows."""
    plan = state.narrowed_plan
    assert plan is not None  # `_may_convert`
    filtered = FilteredAnswer(
        state.narrowed_coverage, state.narrowed_headline, plan, state.date_request
    )
    converted, state.unit_coverage = convertible_answer(
        mat_result,
        filtered,
        state.elected_unit,
        graph=state.materialise_graph,
        sdmx=state.materialise_sdmx,
        rate_cache=state.rate_cache,
        dated_facets=state.graph,
        deadline=state.deadline,
        date_request=state.date_request,
        coverage_index=state.coverage.index,
        composite=state.composite,
    )
    if converted is not filtered:
        state.unit_gate_plan = converted.plan
        _install_narrowed_answer(state, mat_result, converted)
