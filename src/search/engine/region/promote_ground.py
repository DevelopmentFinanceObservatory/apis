"""Ground the resolved answer, build its Spec, and apply no-data and facet gates."""

from __future__ import annotations

import dataclasses
import functools
import logging
from collections.abc import Collection, Mapping
from types import MappingProxyType
from typing import NoReturn, cast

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
from dfo_apis.search.models.request import ResubmitIdentityPayload
from dfo_apis.search.models.spec.spec import (
    Spec,
)
from dfo_apis.search.models.spec.spec_id import bound_facet_axes, identity_spec_id
from dfo_apis.search.models.spec.trace import (
    ResolvedQualifier,
)
from dfo_apis.search.models.terms.grammar import (
    TimeWindow,
)
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
    IdentityFacetValueNationalCurrency,
    IdentityFacetValueRequest,
    IdentityUnitRequest,
)
from dfo_apis.search.models.terms.vocab import (
    EntityRoleKey,
    NoDataGate,
    NoDataReason,
)
from dfo_apis.search.retrieval.materialise.results import Materialised
from dfo_apis.search.retrieval.plans.elected_dataset import elected_datasets, published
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
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.indexes.binding.catalogue import unit_lifted_reads
from dfo_data_tools.indexes.code_index.model.shared import get_index, get_measure_index
from dfo_data_tools.materialise.facets.candidates import role_bearing_facet_candidates_of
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
    resubmit_family_total_absent_departure,
)
from search.engine.region.observations.entities import (
    _flat_obs_entities,
    _observation_entities,
    coverage_probe_role_entities,
    scope_axis_dcids,
)
from search.engine.region.observations.party_totals import plan_party_totals
from search.engine.region.option_coverage import (
    counted_slot_options,
    measure_served_counter,
    role_axis_facts_for_materialised,
    role_served_filter,
)
from search.engine.region.phase_timing import timed_step
from search.engine.region.promote_materialise import _graph_labels
from search.engine.region.promote_results import _no_data_region
from search.engine.region.promote_state import _PromoteState
from search.engine.region.related_read import submit_related_read
from search.engine.region.requirements import posted_refusal_terms, settle_posted
from search.engine.region.resubmit_request import (
    _facet_filter_from_bindings,
    _rebind_source_slot,
    _requested_window_for_id,
    _source_dcids_from_facets_provenance,
    _unit_request_basis_from_facets,
    posted_definition_plan,
    resubmit_named_groups,
    unit_hold_emptied,
)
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


def _decide_unit_convertibility(state: _PromoteState, mat_result: Materialised) -> None:
    """Decide convertibility once per resolved `StatVar`, before facet refusal.

    Only request-form unit bindings need a decision. Validation has already rejected units
    without graph refs. Store elected facets on `state.elected_unit`, then narrow facets and
    role indexes so grounding, coverage, availability, and observations use the same choices.
    Ref/set bindings and empty role maps are no-ops. Missing materialise clients raise
    `EngineInfraError`. Input errors include `facet_not_available`, `request_invalid` (422) for
    undeclared or conflicting roles, `facet_probe_ceiling` (422) when the Set-bound
    provenance/method product exceeds `_BOUND_FACET_COMBINATIONS_MAX`, and
    `recipe_not_declared` or `rate_coverage_gap` with cause."""
    _unit_binding = (state.inp.identity.facets or {}).get("unit")
    _convertibility_request = (
        _unit_binding.request if isinstance(_unit_binding, IdentityFacetValueRequest) else None
    )
    if _convertibility_request is None:
        return
    if state.materialise_graph is None or state.materialise_sdmx is None:
        # A bound unit request always needs this decision.
        raise EngineInfraError(
            "materialise graph/sdmx client not initialised; cannot decide this "
            "bound unit request's own convertibility"
        )
    # _phase_materialise settles the place context on discovered role scope members. The
    # observations preview probes the same set.
    place = state.place
    _decision_destination_dcids, _decision_origin_dcids = scope_axis_dcids(
        mat_result, place.probe_places
    )
    _decision_role_bindings, _ = _observation_entities(
        state.shape_draft,
        destination_dcids=_decision_destination_dcids,
        destination_dcid=place.roles.obs_destination_dcid,
        origin_dcids=_decision_origin_dcids or place.roles.origin_dcids,
    )
    # Empty role bindings do not leave any entity for convertibility. Facet-refusal gates handle it.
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
            # The decision ranks the candidates the answer's plan elects from.
            probes=plan_probes(mat_result.read_plan),
            datasets=elected_datasets(mat_result.member_facts),
            deadline=state.deadline,
        )
    except NonCurrencyUnitError as exc:
        raise unit_refusal_input_error(exc) from exc
    except (RoleAxisNotDeclaredError, RoleAxisConflictError) as exc:
        # Both errors reject axes that are undeclared or shared by multiple roles.
        detail = str(exc)
        raise EngineInputError(
            detail,
            code="request_invalid",
            status=422,
            pointer="/input/facets/unit",
        ) from exc
    except BoundFacetCombinationsCeilingExceededError as exc:
        # Check the Set-bound provenance/method product against its limit before probing.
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
        # No facet a mint would elect (no candidate on some axis, or
        # no Set member had one). Raised ahead of the observations fetch,
        # same as facet_refusal's facet_not_available.
        detail = exc.detail or str(exc)
        raise EngineInputError(
            detail,
            code="facet_not_available",
            status=422,
            pointer="/input/facets/unit",
        ) from exc


def unit_refusal_input_error(exc: UnitCoverageRefusal) -> EngineInputError:
    """The input error a resubmit raises when its unit cannot be converted: the error's
    code and status at the unit pointer, with the recipe or rate cause it includes."""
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


def _narrow_ground_facets(state: _PromoteState, mat_result: Materialised) -> None:
    """Rebuild the facet filter after unit convertibility runs and apply it to the answer.

    Coverage, the headline and the preview's read plan take the full filter, provenance
    and per-`StatVar` unit choices included, once before any election (`filter_answer`).
    Grounding cites the sources that plan serves, dates each `StatVar` from it and lists its
    scope members, so a resubmit states what its first answer did. Without elected units,
    the filter matches the one cached during materialisation. A unit bound to each place's
    national currency was matched at the read (`resubmit_request.identity_unit_held_reads`),
    and refuses `facet_binding_unsupported` for an answer it cannot serve
    (`facets.national_currency_unservable`)."""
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


def keeps_every_year(inp: ResubmitIdentityPayload) -> bool:
    """Whether the answer to `inp` is minted under an id that names every year of its window,
    so it reads each one: a stored definition (`ResubmitIdentityPayload.stored`), or a posted
    one of identity version 2, a composite of which is minted as itself. A narrower read would
    state fewer years than the dataset names and its build reads. A posted `spec1` composite
    is answered over the years that convert, with a departure naming them, unless it serves a
    year outside them (`_outlived_by_composite`)."""
    if inp.stored or inp.minted_as is not None:
        return True
    return inp.composite is not None and inp.composite.identity_version == 2


def _over_conversion_period(state: _PromoteState, mat_result: Materialised) -> Materialised:
    """The answer the unit request shows when its conversion tables cover only part of the
    years the narrowed plan serves (`convertibility.unit_request_period`): the identity reads
    the period's window from here on (`_requested_window_for_id`), the plan is read over it
    and narrowed again, and the answer departs `year_unavailable` naming the table, as a
    fresh request's does. Otherwise `mat_result` as it is, as for an answer minted as a stored
    definition (`keeps_every_year`) or for a composite that serves a year outside the period
    (`_outlived_by_composite`), whose conversion refuses the year without a rate, as a build
    does. Either way an answer whose deflators leave out some entities' rows departs
    `year_unavailable` naming them: over the rows of every component for a composite
    (`convertibility.composite_omission_departure`), else over the plan's
    (`convertibility.deflator_omission_departure`)."""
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


def _outlived_by_composite(state: _PromoteState, period: ConversionPeriod) -> bool:
    """Whether a composite serves a year outside `period`: the one the answer is minted as,
    which keeps the posted window (`CompositeMint.years`), so its build reads that year and an
    answer over the period alone would state fewer years than the dataset has, or, where only
    deflators limit the period, the one the answer previews a component of
    (`_PromoteState.preview_years`), since a missing deflator leaves out single rows."""
    first, last = period.years
    if state.composite is not None:
        years = state.composite.years
    elif period.limited_by == "deflators":
        years = sorted(state.preview_years or ())
    else:
        years = []
    return bool(years) and (years[0] < first or years[-1] > last)


def _narrowed_to_period(
    state: _PromoteState, mat_result: Materialised, period: ConversionPeriod
) -> Materialised:
    """The answer read over `period`'s window, departing `year_unavailable` naming the
    table that leaves the other years out (`_over_conversion_period`)."""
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
    state: _PromoteState, mat_result: Materialised, filtered: FilteredAnswer
) -> None:
    """Record the resubmit's coverage, headline, read plan and the request it settled
    (`facets.plan_answer`), whose window's opt-in the identity states, and restate the
    discovered-scope warning to count the members that plan serves, as the scope list and
    coverage do. A Spec minted as a composite counts its components' members instead
    (`_ground_and_build_spec`)."""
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


def _ground_answer_and_models(
    state: _PromoteState, mat_result: Materialised, roles: list[tuple[str, EntityRoleKey]]
) -> int:
    """Ground the answer, rebuild slot states from confirmed arcs, and assemble response models.

    Return the start time so the caller can time the full answer step, including scope and
    Spec assembly. The observation and probe entities are derived before it
    (`_derive_observation_entities`)."""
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
    state.slots = slots
    state.source_refs = source_refs
    state.labels = labels
    state.slot_options = slot_options
    state.ground_warnings = list(_ground_warnings)
    # Stamp grounding warnings with spec_id only on definite results.

    # Derive inapplicable and unresolved slot states from confirmed arcs. The wire's unbound
    # state represents both widening and prior inapplicability, so draft kinds are ambiguous.
    # Reuse arcs already read for the resolved members.
    state.inapplicable_slots = inapplicable_slots_from_arcs(
        slots=slots,
        sv_dcids=state.resolved_stat_var_dcids,
        arcs_by_sv=state.resolved_arcs,
    )
    # `unresolved_slots` uses the same confirmed arcs.
    state.unresolved_slots = unresolved_slots_from_arcs(
        slots=slots,
        sv_dcids=state.resolved_stat_var_dcids,
        arcs_by_sv=state.resolved_arcs,
    )

    # Use the admitted population, which can exceed the final winner count. `build_spec`
    # restates the count as the family's where it states the mint's family digest. The
    # flagged-unavailable carrier has no population record, so use its sole grounded member.
    state.shape_model = build_shape_model(
        state.shape_draft,
        slot_key_models,
        five_tuple_refs,
        member_count=(
            mat_result.population.admitted if mat_result.population is not None else len(sv_refs)
        ),
        members=mat_result.served_members,
    )
    state.stat_vars = build_stat_vars(
        sv_refs,
        state.shape_draft.shape_id,
        slots,
        plan=state.narrowed_plan,
        destination_confirmed=mat_result.destination_confirmed,
        arcs_by_sv=state.resolved_arcs,
    )
    state.entities = [_build_entity(rd, er, etr, role_refs) for rd, er, etr in entity_data]
    slots = state.slots = bind_when_slot(slots, window=state.narrowed_coverage.window)
    # state.source_dcids/facet_filter are already computed above, ahead of
    # grounding. Only the actual source-slot rebind (labels read from the
    # graph) waits until slots exists.
    slots = state.slots = _rebind_source_slot(
        slots, state.source_dcids, state.graph, deadline=state.deadline
    )
    return t0


def _derive_observation_entities(state: _PromoteState, mat_result: Materialised) -> None:
    """Derive the observation and coverage-probe entities, before grounding, since the facet
    check, the conversion and the slot-options relaunch read them. Discovered members use
    destination by default, or origin when the shape declares only that role and the request
    has no provider ref."""
    place = state.place
    _scope_destination_dcids, _scope_origin_dcids = scope_axis_dcids(mat_result, place.probe_places)
    _obs_entities, _obs_entities_warn = _observation_entities(
        state.shape_draft,
        destination_dcids=_scope_destination_dcids,
        destination_dcid=place.roles.obs_destination_dcid,
        origin_dcids=_scope_origin_dcids or place.roles.origin_dcids,
    )
    state.obs_entities = _obs_entities
    state.obs_entities_warning = _obs_entities_warn
    # Coverage probes do not fan out across recipients. Observations use every discovered
    # provider or recipient.
    state.probe_role_entities = coverage_probe_role_entities(
        state.shape_draft,
        mat_result,
        destination_dcids=place.probe_places,
        destination_dcid=place.roles.obs_destination_dcid,
        origin_dcids=place.roles.origin_dcids,
    )
    state.flat_probe_entities = _flat_obs_entities(state.probe_role_entities)


def _converted_by(state: _PromoteState) -> IdentityUnitRequest | None:
    """The unit request the preview converts by: the identity's request-form unit once
    units are elected per `StatVar` (`state.elected_unit`), as the preview dispatch reads it."""
    unit = (state.inp.identity.facets or {}).get("unit")
    if state.elected_unit is None or not isinstance(unit, IdentityFacetValueRequest):
        return None
    return unit.request


def _member_query(definition: BaseIdentity) -> dict:
    """The spec1 member query `definition` reads (its definition plan's `query`), in the identity
    core's normal form, with no empty facet map or open-role list."""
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
    """`minted_as` as the engine reads it for `answer`. A version 1 definition takes the
    canonical form of an answer at version 1 (`canonicalise_identity`), and is imported for
    one at version 2, as the answer's own query is (`import_search_query`), under the family
    the answer states. An open slot whose value the named dataset fixes then states it, and
    one the family lacks is left out. Anything else the two differ in stays different, and a
    definition that family cannot hold is left as it is, so it differs too."""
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
    """`definition` with the `unread` values, by property, left out of the sets it binds."""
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
    """`answer` minted as `minted_as`, the posted identity the promote read the member query
    of (`ResubmitIdentityPayload.minted_as`), under its spec_id.

    The answer's sources must be ones the definition plan of `minted_as` admits
    (`stores.specs.definition_plan.DefinitionPlan.admits_facet`), the sources a build of it may read
    (`dfo_apis.datasets.serving.builds.engine_query.scope_to_family`). The `unread` values of
    its slots have no member, so an answer without them reads the same rows.

    Raises:
        EngineInputError: `requested_option_unavailable` (422), the refusal a build of
            `minted_as` gives, for an answer naming a source its definition plan does not admit.
        MintedQueryMismatch: the member query the answer ends with differs from that of
            `minted_as`, so the answer reads another dataset than the one it would name.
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
    state: _PromoteState, mat_result: Materialised, roles: list[tuple[str, EntityRoleKey]]
) -> Spec:
    """Ground the answer, derive scope and axis facts, and build the Spec, minted as the
    composite `state.composite` names where it names one, whose `role_scope_defaulted`
    warning then counts the composite's parties (`CompositeMint.role_scope_warnings`), and
    as the posted identity the payload is minted as where it names one (`minted_answer`).

    Option-coverage probes wait until finalisation confirms a definite result."""
    t0 = _ground_answer_and_models(state, mat_result, roles)
    slots = state.slots
    inapplicable_slots = state.inapplicable_slots
    unresolved_slots = state.unresolved_slots
    shape_model = state.shape_model
    stat_vars = state.stat_vars
    entities = state.entities
    source_refs = state.source_refs
    slot_options = state.slot_options
    state.timing["answer"] = now_ms() - t0
    # Defer option-coverage probes until finalisation confirms a definite result.
    facet_options: list = []
    # Flagged-unavailable Specs use `available_at_place=False` and low confidence. Keep
    # confidence unset for no-place non-matches. Entity-less definite answers use the
    # representative score.
    _available_at_place, _confidence = _place_confidence(
        destination_dcid=state.entity_dcid,
        available_at_place=mat_result.available_at_place,
        representative_score=state.shape_draft.representative_score,
        has_data=mat_result.has_data,
        retrieved=state.shape_draft.retrieved,
    )
    # A defaulted or discovered scope lists the members the filtered plan serves, the ones
    # coverage counts.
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
    slots = state.slots = apply_slot_expansions(slots, slot_expansions(state.bindings))
    # Grounding starts with the measure family (`_start_related_read`).
    _served_members = _served_member_facts(state)
    _survivor_facts = dict(zip(state.resolved_stat_var_dcids, _served_members, strict=True))
    # Open constraint axes are stated over the survivors the read serves, as the first
    # answer states them.
    _open_axis_facts = served_open_axes(
        state.bindings,
        mat_result.sv_dcids,
        _survivor_facts,
        value_labels=state.shape_draft.value_labels or {},
    )
    state.open_axis_facts = _open_axis_facts
    # Count the menus before the Spec takes them, so the finalisation probe and the
    # trailing events start from the counted menus.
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
        # Counted under the definition's party-totals cut, as its preview is read and its
        # build cuts its frame (`party_totals.plan_party_totals`).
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
    slot_options = state.slot_options = _counted.options
    state.option_axis_facts = _counted.facts
    state.served_filter = _served_filter
    state.served_members = tuple(_served_members)
    # Share role-axis facts between the Spec and entity-option builder.
    _role_axis_facts = role_axis_facts_for_materialised(
        mat_result, shape=state.shape_draft, plan=state.narrowed_plan
    )
    state.role_axis_facts = tuple(_role_axis_facts)
    state.bound_facet_axes = dict.fromkeys(
        bound_facet_axes(slots, state.inp.identity.facets), "bound"
    )
    state.unit_request_basis = _unit_request_basis_from_facets(state.inp.identity.facets)
    named_groups = resubmit_named_groups(state.inp, graph=state.graph, deadline=state.deadline)
    facets = answer_facets(
        state.narrowed_plan,
        state.labels,
        bound_axes=state.bound_facet_axes,
        request_basis=state.unit_request_basis,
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
                shape_model,
                slots,
                stat_vars,
                entities,
                identity_version=state.identity_version,
                identity_entities=None,
                open_roles=mat_result.open_axes,
                requested_window=requested_window,
                facet_bindings=state.inp.identity.facets,
                facets=facets,
                resolved_sources=source_refs,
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
        shape=shape_model,
        slots=slots,
        stat_vars=stat_vars,
        entities=entities,
        coverage=state.narrowed_coverage,
        plan=state.narrowed_plan,
        preview_years=state.preview_years,
        headline=state.narrowed_headline,
        coverage_index=state.coverage.index,
        coverage_stamp=mat_result.coverage_stamp,
        scope=_scope,
        resolved_sources=source_refs,
        facets=facets,
        slot_options=slot_options,
        facet_options=facet_options,
        available_at_place=_available_at_place,
        confidence=_confidence,
        requested_window=requested_window,
        open_roles=mat_result.open_axes,
        inapplicable_slots=inapplicable_slots,
        unresolved_slots=unresolved_slots,
        # Same population record's confirmed half. See the member_count
        # comment on shape_model above. exact includes that record's
        # exact flag, False when population was measured over a capped
        # recall sample.
        stat_vars_member_count=(
            mat_result.population.confirmed if mat_result.population is not None else None
        ),
        stat_vars_member_count_exact=(
            mat_result.population.member_count_exact if mat_result.population is not None else True
        ),
        facet_bindings=state.inp.identity.facets,
        # No text is re-parsed during resubmit, so posted and arc-derived bindings retain
        # binder provenance. Named-family elections supply measure-election provenance.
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
    # The resubmit states the `family_total_absent` fact its member read states. The slots
    # its posted identity leaves open count as named, so every signature of the family it
    # admits lies inside them and no lone breakdown is stated (`lone_breakdown_absent`).
    if (family_total_absent := mat_result.family_total_absent) is not None:
        state.ground_warnings.append(
            state.depart(
                *resubmit_family_total_absent_departure(
                    family_total_absent,
                    spec=spec,
                    label_of=functools.partial(_graph_labels, state.graph),
                )
            )
        )
    return spec


def _no_data_gate_holds(
    state: _PromoteState, mat_result: Materialised, required: tuple[ResolvedQualifier, ...]
) -> bool:
    """Whether a no-data gate answers the resubmit with a flagged Spec (`_ground_build_gates`),
    `required` being the terms its refusal on the posted values names
    (`requirements.posted_refusal_terms`)."""
    return (
        bool(required)
        or mat_result.available_at_place is False
        or (state.entity_dcid is None and not mat_result.has_data)
    )


def _ground_build_gates(
    state: _PromoteState,
    mat_result: Materialised,
    spec: Spec,
    *,
    required: tuple[ResolvedQualifier, ...],
    facet_checked: bool,
) -> RegionResult | None:
    """Apply no-data gates, then check bound facet availability.

    Return `qualifier_not_bound` with a flagged Spec when the answer leaves a posted value
    unapplied on a property the shape includes (`required`, `requirements.settle_posted`),
    naming each such value once, as a term it could not bind, in place of its departure. Return
    `no_observations` with a flagged Spec when no asserting member has data at the
    place. Return `no_matching_slice` with a flagged Spec when no place is bound and no member
    asserts every bound property. Both omit observations, after a bound source pin is checked
    against globally admissible role candidates, and after the facet refusal of a unit filter
    that emptied a place (`resubmit_request.unit_hold_emptied`), so a place with data in
    another unit refuses as a first answer does. Otherwise raise any facet refusal
    (`_raise_facet_refusal`), unless it ran before the conversion (`facet_checked`), or
    return `None` for finalisation."""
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


def read_whole_total_warnings(state: _PromoteState, spec: Spec) -> list[Warning]:
    """`whole_total_available` for `spec` over the identity the resubmit read and the
    populations its roles were read within (`ResubmitIdentityPayload.populations`). For a
    Spec minted as a composite that identity is the table identity the resubmit read
    (`state.inp.identity`), whose members `spec` lists and whose places (a population's total
    among them) it binds, as a fresh answer minted as the composite reads
    (`state.whole_totals_as_read`). Any other Spec reads its identity, within the
    populations a composite's component is posted with. The warning of a newer year that some of the
    named places lack comes first (`whole_totals.newer_year_warnings`)."""
    read = spec.definition.identity if state.composite is None else state.inp.identity
    wholes = whole_total_warnings(
        spec, identity=read, populations=state.inp.populations, coverage=state.coverage.index
    )
    return [*newer_year_warnings(spec), *wholes]


def _flagged_refusal(
    state: _PromoteState,
    spec: Spec,
    reason: NoDataReason,
    *,
    gate: NoDataGate | None = None,
    unbound_qualifiers: tuple[ResolvedQualifier, ...] = (),
) -> RegionResult:
    """Refuse `reason` with `spec` as the flagged match. The part has `spec`, so it states
    `whole_total_available` for it (`whole_totals.whole_total_warnings`), as a fresh
    request's refusal does for its flagged match (`ResolveState.no_data`)."""
    return _no_data_region(
        state.variable_text,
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


def _role_candidate_facets(
    state: _PromoteState, mat_result: Materialised
) -> tuple[dict[str, list[Facet]], dict[str, list[Facet]]]:
    """Return the windowed and lifetime role candidates for each materialised member.

    Only a method or unit pin is judged on the windowed candidates
    (`facet_refusals.candidate_facet_refusal`), so an identity pinning neither, such as a
    source pin alone, reads the index once and passes its lifetime candidates as both."""
    datasets = elected_datasets(mat_result.member_facts)
    years = mat_result.preview_years
    bounds = (years.start_year, years.end_year) if isinstance(years, TimeWindow) else None
    members = list(mat_result.sv_dcids)
    lifetime = {
        sv: published(datasets, sv, candidates)
        for sv, candidates in role_bearing_facet_candidates_of(
            stat_vars=members,
            role_bindings=state.probe_role_entities,
            coverage=state.coverage.index,
        ).items()
    }
    windowed_pins = {"measurementMethod", "unit"} & (state.inp.identity.facets or {}).keys()
    if bounds is None or not windowed_pins:
        return dict(lifetime), lifetime
    in_years = role_bearing_facet_candidates_of(
        stat_vars=list(lifetime),
        role_bindings=state.probe_role_entities,
        coverage=state.coverage.index,
        first_year=bounds[0],
        last_year=bounds[1],
    )
    windowed = {sv: published(datasets, sv, in_years[sv]) for sv in lifetime}
    return windowed, lifetime


def _raise_facet_refusal(state: _PromoteState, mat_result: Materialised) -> None:
    """Raise the refusal of a bound facet that lacks the resubmit's members.

    A source pin, and a unit have that emptied a place, call this before the scoped
    no-data gate. Role-bearing method and unit pins use globally admitted candidates in the
    requested window. Provenance uses their lifetime candidates. The subject path reads
    entity-keyed facets unwindowed, with the unit filter lifted
    (`dfo_data_tools.indexes.binding.catalogue.unit_lifted_reads`), so a refusal identifies the units present there.
    """
    with unit_lifted_reads():
        _raise_unheld_facet_refusal(state, mat_result)


def _raise_unheld_facet_refusal(state: _PromoteState, mat_result: Materialised) -> None:
    """`_raise_facet_refusal`'s judgement, read without a unit filter."""
    # Import locally to avoid a cycle during region package initialisation.
    from search.engine.facet_refusals import (
        candidate_facet_refusal,
        facet_refusal,
    )

    if is_role_bearing(state.shape_draft):
        candidate_facets_by_sv, lifetime_facets_by_sv = _role_candidate_facets(state, mat_result)
        raise_if(
            candidate_facet_refusal(
                state.graph,
                candidate_facets_by_sv,
                state.inp.identity.facets,
                provenance_facets_by_sv=lifetime_facets_by_sv,
                elected_units=state.elected_units,
                deadline=state.deadline,
            )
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
    state: _PromoteState, mat_result: Materialised, unplaced: FamilyUnplaced
) -> NoReturn:
    """Refuse a resubmit whose answer no dataset family holds. One that pins a source gets the
    refusal of a pin its members lack (`_raise_facet_refusal`), else `facet_not_available` at
    the pin, which it names. One that pins none raises `unplaced`, whose detail asks for a
    source."""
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


def _phase_ground_build(state: _PromoteState) -> RegionResult | None:
    """Decide unit convertibility, narrow facets, build the Spec, and apply gates.

    Return `no_observations` for a window containing no point before any Spec is grounded, and
    for `no_observations` at the place or `no_matching_slice` after. Facet and convertibility
    failures raise. A clean pass leaves option probing and observation previews to finalisation."""
    mat_result = cast(Materialised, state.mat_result)
    with timed_step(state, "ground_related"):
        _start_related_read(state)

    with timed_step(state, "ground_units"):
        _decide_unit_convertibility(state, mat_result)

    with timed_step(state, "ground_facets"):
        _narrow_ground_facets(state, mat_result)
        mat_result = _over_conversion_period(state, mat_result)
    required = posted_refusal_terms(state)

    # Data at the place in other years only: `no_observations` for the window, with the
    # `year_unavailable` fact the carrier's gap gives, naming the years read and the span the
    # indicator runs. The answer has no Spec, so it returns before one is grounded. The
    # answer reads the selected member, so one that is not its family's total warns as an answer
    # showing it does. A dropped posted value ranks first, and its refusal flags the grounded
    # Spec (`_ground_build_gates`).
    if (gap := mat_result.window_gap) is not None and not required:
        family = mat_result.family_total_absent
        return _no_data_region(
            state.variable_text,
            "no_observations",
            warnings=(
                *state.warnings,
                *(
                    [
                        state.depart(
                            *resubmit_family_total_absent_departure(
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
    # The conversion runs only where finalisation's bound-unit gate reads it, and after the
    # facet check, which follows both no-data gates; the gates then skip that check.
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


def _served_member_facts(state: _PromoteState) -> list[ArcsMemberFacts]:
    """The final survivors' facts. Flagged-unavailable carriers omit member_facts, while
    resolved_arcs is populated on every path."""
    return [
        ArcsMemberFacts(arcs=state.resolved_arcs[dcid]) for dcid in state.resolved_stat_var_dcids
    ]


def _start_related_read(state: _PromoteState) -> None:
    """Read the survivors' measure partition and siblings, then start their related-measures
    reads on a separate thread (`related_read.submit_related_read`), which run beside
    grounding and finalisation."""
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
    state: _PromoteState, mat_result: Materialised, required: tuple[ResolvedQualifier, ...]
) -> bool:
    """Whether finalisation reaches its bound-unit gate: no no-data gate applies
    (`_no_data_gate_holds`, `required` the terms a refusal on the posted values names), the unit is
    request-form, and the narrowed plan serves a point."""
    plan = state.narrowed_plan
    return not (
        _no_data_gate_holds(state, mat_result, required)
        or not isinstance((state.inp.identity.facets or {}).get("unit"), IdentityFacetValueRequest)
        or plan is None
        or serves_nothing(plan)
    )


def _unit_gate_passes(state: _PromoteState, mat_result: Materialised) -> bool:
    """Whether the bound-unit gate passes before the conversion runs: the narrowed plan
    serves a `StatVar` the unit decision serves under its elected unit (`convertibility.unit_gate`). The plan the
    gate read is recorded for finalisation's gate (`_PromoteState.unit_gate_plan`)."""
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


def _convert_narrowed_answer(state: _PromoteState, mat_result: Materialised) -> None:
    """Run the elected conversion over the narrowed plan (`_unit_gate_passes`), so
    coverage, the headline and the plan leave out the rows it omits before grounding reads
    them (`convertible_answer`), as a fresh request's do; finalisation's bound-unit gate
    reports its outcome (`_PromoteState.unit_coverage`)."""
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
