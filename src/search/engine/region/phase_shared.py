"""Terminal results shared by the region pipeline's materialise and answer phases."""

from __future__ import annotations

import asyncio
import dataclasses
from collections.abc import Collection, Mapping, Sequence
from typing import TYPE_CHECKING

from dfo_apis.search.families.shape import ShapeDraft, identity_shape_for
from dfo_apis.search.families.values.bound_values import (
    on_ratio_class,
    read_held_families,
    shape_population_arcs,
)
from dfo_apis.search.families.values.measure_election import (
    slot_expansions,
)
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.families.values.walked_members import (
    apply_declaration_version,
    apply_slot_expansions,
    shape_ratio_twins,
    spans_ratio_twins,
)
from dfo_apis.search.models.parts.envelope import (
    Warning,
)
from dfo_apis.search.models.parts.warning_codes import QUERY_QUALIFIER_DROPPED, ROLE_SCOPE_DEFAULTED
from dfo_apis.search.models.response import (
    Unsupported,
)
from dfo_apis.search.models.spec.coverage import (
    CoverageBare,
)
from dfo_apis.search.models.spec.spec import (
    Spec,
)
from dfo_apis.search.models.terms.grammar import (
    GraphRef,
)
from dfo_apis.search.models.terms.identity import (
    IdentityFacetBinding,
    IdentityFacetValueNationalCurrency,
    IdentityFacetValueRequest,
    IdentityUnitRequest,
)
from dfo_apis.search.models.terms.vocab import (
    elect_no_data_reason,
)
from dfo_apis.search.reading.matches.qualifier_match import match_qualifiers
from dfo_apis.search.reading.words.unit_text import BoundUnitRequest, with_base_year
from dfo_apis.search.retrieval.materialise.results import Materialised
from dfo_apis.search.retrieval.units.conversion import settled_base_year
from dfo_apis.search.retrieval.units.departures import measure_not_applied, price_basis_not_applied
from dfo_apis.search.retrieval.units.unit_refs import satisfies as unit_satisfies
from dfo_apis.search.runtime import answer_profile
from dfo_apis.search.runtime.degraded_reads import carry, recording_degraded_reads
from dfo_data_tools.indexes.code_index.model.shared import get_index, get_measure_index
from dfo_data_tools.indexes.code_index.views.labels import PRICE_BASIS_AXIS
from dfo_data_tools.indexes.origin_catalogue.tables.series_prices import (
    declared_amount,
    declared_unit,
)
from dfo_data_tools.indexes.unit_words.unit_class import classify_unit
from dfo_data_tools.materialise.facets.other_amounts import OtherAmounts, other_amounts
from dfo_data_tools.materialise.facets.selection import FacetSelection
from dfo_data_tools.materialise.rates.recipes import (
    NonCurrencyUnitError,
    RateCoverageGapError,
    RecipeNotDeclaredError,
    cause_from_recipe_error,
)
from dfo_data_tools.materialise.vocabulary.errors import (
    FacetBindingUnsupportedError,
    FacetNotAvailableError,
)
from dfo_data_tools.platform.wire.problem import Cause
from search.engine.region.convertibility import (
    accepted_base_years,
    rate_gap,
    served_units,
    unit_request_for_materialise,
)
from search.engine.region.facets import national_currency_unservable
from search.engine.region.grounding import (
    _build_entity,
    _ground_answer,
    build_identity_entities,
    requested_window_from_date_request,
    role_bindings,
)
from search.engine.region.phase_election import judge_coverage
from search.engine.region.place_roles import (
    direction_readings,
    request_named_groups,
    untold_direction_groups,
    untold_direction_labels,
    untold_direction_names,
)
from search.engine.region.qualifier_readings import shape_carries_measure_match
from search.engine.region.reading import (
    ElectionFacts,
    ReadingDecision,
    ReadScope,
    decide_read_scope,
    elect_at_read,
)
from search.engine.region.requirements import refusal_terms, settle_answer, settle_flagged
from search.engine.region.result import FacetAxisFilter, RegionResult
from search.engine.region.state import MintedComposite, ResolveState
from search.engine.spec_build import (
    AnswerIdentity,
    answer_identity,
    build_shape_model,
    build_slot,
    build_spec,
    build_stat_vars,
    build_unsupported_definition,
    pair_slot_drafts,
)

if TYPE_CHECKING:
    from dfo_apis.search.retrieval.plans.plan_kinds import ReadPlan
    from dfo_data_tools.platform.vocabulary.roles import RoleAxis
    from search.engine.region.candidates import _Candidate


def _grounded_values(binding: SlotBindingDraft | None) -> list[GraphRef]:
    """Dcids serve as labels, since identity hashes read only `.ref`."""
    if binding is None or binding.kind not in ("value", "set"):
        return []
    return [GraphRef(ref=d, label=d) for d in binding.value_dcids]


def _unsupported_definition(
    state: ResolveState,
    facets: dict[str, IdentityFacetBinding] | None = None,
    *,
    candidate: _Candidate | None = None,
) -> dict[str, object]:
    """The unsupported definition for `candidate`, else the elected shape.

    Open axes stay as the part leaves them, as on the resubmit door. `facets` is kept so an
    unsupported pointer can resolve against it.
    """
    if candidate is None:
        shape, bindings, place_roles = state.shape_draft, state.bindings, state.place.roles
    else:
        shape, bindings, place_roles = candidate.shape, candidate.bindings, candidate.place.roles
    id_slots = [
        build_slot(
            slot_draft,
            binding,
            _grounded_values(binding),
            property_ref=(
                GraphRef(ref=slot_draft.property_dcid, label=slot_draft.property_dcid)
                if slot_draft.property_dcid
                else None
            ),
        )
        for slot_draft, binding in pair_slot_drafts(shape.slot_keys, bindings)
    ]
    id_entities = [
        _build_entity(role, GraphRef(ref=dcid, label=dcid), None, {})
        for dcid, role in role_bindings(place_roles.roles)
    ]
    return build_unsupported_definition(
        identity_shape_for(
            pop_type_dcid=shape.pop_type_dcid,
            meas_prop_dcid=shape.meas_prop_dcid,
            stat_type_dcid=shape.stat_type_dcid,
            meas_qual_dcid=shape.meas_qual_dcid,
            meas_denom_dcid=shape.meas_denom_dcid,
            meas_denom_unresolved=shape.meas_denom_unresolved,
        ),
        id_slots,
        identity_version=state.identity_version,
        entities=id_entities,
        open_roles=place_roles.open_axes,
        requested_window=requested_window_from_date_request(state.date_request),
        explicit_facets=facets,
    )


def _unsupported(
    state: ResolveState,
    code: str,
    *,
    pointer: str,
    detail: str,
    llm_usage: dict | None = None,
    facets: dict[str, IdentityFacetBinding] | None = None,
    cause: Cause | None = None,
    candidate: _Candidate | None = None,
) -> RegionResult:
    return RegionResult(
        variable_text=state.variable,
        status="unsupported",
        specs=(),
        no_data_reason=None,
        warnings=tuple(state.warnings),
        departure_facts=dict(state.departure_facts),
        timing_by_step=dict(state.timing),
        llm_usage=llm_usage,
        unsupported=Unsupported(
            code=code,
            pointer=pointer,
            detail=detail,
            cause=cause,
            definition=_unsupported_definition(state, facets, candidate=candidate),
        ),
        refused_answer=(
            None
            if candidate is None
            else (candidate.shape, tuple(candidate.bindings), candidate.uncovered)
        ),
    )


def code_unit_unservable(
    state: ResolveState, plan: ReadPlan | None
) -> FacetBindingUnsupportedError | None:
    """The refusal of a part whose publisher code pins each place's currency and whose read plan
    that cannot serve.
    """
    if not isinstance(state.code_unit, IdentityFacetValueNationalCurrency):
        return None
    return national_currency_unservable(plan)


def national_currency_refusal(
    state: ResolveState,
    exc: FacetNotAvailableError | FacetBindingUnsupportedError,
    *,
    candidate: _Candidate | None = None,
) -> RegionResult:
    if isinstance(exc, FacetNotAvailableError):
        return state.no_data("facet_not_available", llm_usage=state.var_usage, candidate=candidate)
    return _unsupported(
        state,
        "facet_binding_unsupported",
        pointer="/identity/facets/unit",
        detail=exc.detail or str(exc),
        llm_usage=state.var_usage,
        facets={"unit": state.code_unit} if state.code_unit is not None else None,
        candidate=candidate,
    )


# Unit elections refused because the data cannot be converted to the requested unit.
UNIT_CONVERSION_REFUSALS = (NonCurrencyUnitError, RateCoverageGapError, RecipeNotDeclaredError)
type UnitConversionRefusal = NonCurrencyUnitError | RateCoverageGapError | RecipeNotDeclaredError


def unit_request_of(outcome: BoundUnitRequest) -> IdentityUnitRequest:
    return IdentityUnitRequest(
        currency=outcome.currency, prices=outcome.prices, base_year=outcome.base_year
    )


def bind_unit_request(state: ResolveState, outcome: BoundUnitRequest) -> None:
    request = unit_request_of(outcome)
    state.unit_request = request
    state.bound_unit_outcome = outcome
    state.unit_request_basis = outcome.request_basis
    # Observation fetches use the request-aware election, so converted native facets stay eligible.
    # The predicate must not hold the state, which holds the predicate.
    graph, deadline = state.graph, state.deadline
    state.unit_facet_filter = {
        "unit": FacetAxisFilter(
            predicate=lambda f: (
                f.unit is not None and unit_satisfies(graph, request, f.unit, deadline=deadline)
            )
        )
    }


def own_base_year(
    state: ResolveState,
    mat: Materialised,
    elected: Mapping[str, tuple[Mapping[str, FacetSelection], ...]] | None,
) -> BoundUnitRequest | None:
    """The constant-price request at the base year `mat` converts at, where the words name none.

    `None` when the request stays as it is. The caller elects units again under the result.
    """
    outcome = state.bound_unit_outcome
    if (
        outcome is None
        or outcome.base_year is None
        or outcome.request_basis.get("base_year") != "declared_default"
        or not answer_profile.current().base_years_settled
    ):
        return None
    accepted = accepted_base_years(mat, state.unit_request, elected)
    if not accepted or (year := settled_base_year(accepted, outcome.base_year)) is None:
        return None
    return None if year == outcome.base_year else with_base_year(outcome, year)


def candidate_unit(state: ResolveState, cand: _Candidate) -> IdentityUnitRequest | None:
    """The unit request `cand` is served under; `None` for one declared in the unit asked for."""
    if cand.as_declared:
        return None
    return state.unit_request if cand.unit is None else unit_request_of(cand.unit)


def candidate_unit_bound(state: ResolveState, cand: _Candidate) -> BoundUnitRequest | None:
    return None if cand.as_declared else state.bound_unit_outcome


def unit_conversion_refusal(
    state: ResolveState,
    exc: UnitConversionRefusal,
    *,
    unit_request: IdentityUnitRequest,
    candidate: _Candidate | None = None,
) -> RegionResult:
    """Answer a unit election refused for conversion.

    Shape-derived fields describe the refusing shape, and an unsupported definition includes the
    unit request, so a resubmit meets the same refusal.
    """
    if isinstance(exc, RateCoverageGapError):
        mat = candidate.mat if candidate is not None else state.mat_result
        return state.no_data(
            "rate_coverage_gap",
            cause=cause_from_recipe_error(exc),
            rate_gap=rate_gap(
                mat, unit_request, state.unit_elected_selections if candidate is None else None
            )
            if isinstance(mat, Materialised)
            else None,
            llm_usage=state.var_usage,
            candidate=candidate,
        )
    facets: dict[str, IdentityFacetBinding] = {
        "unit": IdentityFacetValueRequest(request=unit_request)
    }
    if isinstance(exc, RecipeNotDeclaredError):
        return _unsupported(
            state,
            "recipe_not_declared",
            pointer="/identity/facets/unit",
            detail=str(exc),
            llm_usage=state.var_usage,
            cause=cause_from_recipe_error(exc),
            facets=facets,
            candidate=candidate,
        )
    return _unsupported(
        state,
        "facet_binding_unsupported",
        pointer="/identity/facets/unit",
        detail=(
            "the requested unit's currency/prices/base_year combination is "
            "not expressed by any unit this deployment's data carries."
        ),
        llm_usage=state.var_usage,
        facets=facets,
        candidate=candidate,
    )


def asks_for_declared_unit(state: ResolveState, shape: ShapeDraft) -> bool:
    """Whether the leg asks for the series' declared unit, so it answers as it is. Route 4 of `/v2`
    only.
    """
    unit = state.unit_request
    if unit is None or not answer_profile.current().base_years_settled:
        return False
    declared = declared_unit((shape.pop_type_dcid, shape.meas_prop_dcid))
    if declared is None:
        return False
    asked = unit.model_dump(exclude_none=True)
    if (state.unit_request_basis or {}).get("base_year") == "declared_default":
        asked["base_year"] = declared["base_year"]
    return asked == declared


def renamed_by_unit(
    state: ResolveState, shape: ShapeDraft, stat_vars: Sequence[str]
) -> OtherAmounts | None:
    """What the figures are in where the leg's unit would only rename them, else `None`.

    The graph unit of GDP at purchasing-power parity is the US dollar, so a request for current US
    dollars is refused.
    """
    if state.unit_request is None or not answer_profile.current().base_years_settled:
        return None
    if asks_for_declared_unit(state, shape):
        return None
    unit = unit_request_for_materialise(state.unit_request)
    found = other_amounts(
        ((stat_var, shape.pop_type_dcid, shape.meas_prop_dcid), unit) for stat_var in stat_vars
    )
    return None if found is None or found.met else found


def drop_unit_request(state: ResolveState) -> None:
    state.unit_request = None
    state.bound_unit_outcome = None
    state.unit_facet_filter = None
    state.bound_facet_axes = {}
    state.unit_request_basis = None
    state.unit_elected_selections = None


def withdraw_typed_unit(
    state: ResolveState, exc: UnitConversionRefusal, *, shown: str | None = None
) -> bool:
    """Whether the leg drops its unit request instead of refusing, for a conversion refusal.

    Only the raw-text door's typed phrase is best effort; an explicit request refuses. Currency data
    states its unit on the byline, which clears the departure; data in no currency has no such
    token.
    """
    if not state.unit_text_best_effort or state.unit_text is None:
        return False
    stated = _answer_states_unit_text(state)
    drop_unit_request(state)
    if stated:
        return True
    warning = Warning(
        code=QUERY_QUALIFIER_DROPPED,
        severity="degraded",
        message=f'The requested qualifier "{state.unit_text}" was not applied.',
    )
    state.depart(
        warning,
        measure_not_applied(asked=state.unit_text, property_dcid=None)
        if isinstance(exc, NonCurrencyUnitError)
        else price_basis_not_applied(asked=state.unit_text, shown=shown),
    )
    return True


def _answer_states_unit_text(state: ResolveState) -> bool:
    """Whether the answer already has every member the typed unit phrase names. A named base year
    cannot be checked, so it counts as dropped.
    """
    basis, request, shape = state.unit_request_basis, state.unit_request, state.shape_draft
    if basis is None or request is None or shape is None:
        return False
    if basis.get("base_year") == "bound":
        return False
    if basis.get("prices") == "bound":
        bases = [
            match
            for match in match_qualifiers(state.unit_text or "", get_index(), get_measure_index())
            if match.code_system == PRICE_BASIS_AXIS
        ]
        if not bases or not all(shape_carries_measure_match(shape, match) for match in bases):
            return False
    if basis.get("currency") == "bound":
        declared = declared_amount((shape.pop_type_dcid, shape.meas_prop_dcid))
        if (
            answer_profile.current().base_years_settled
            and declared is not None
            and declared.currency == "international"
        ):
            # The graph serves purchasing-power dollars in the unit of US dollars.
            return False
        plan = state.mat_result.read_plan if isinstance(state.mat_result, Materialised) else None
        units = served_units(plan) if plan is not None else frozenset()
        return bool(units) and all(_unit_currency(unit) == request.currency for unit in units)
    return True


def _unit_currency(unit: str | None) -> str | None:
    """The ISO 4217 code of facet unit `unit`, including untyped US-dollar units."""
    return classify_unit(unit=unit, denominator=None, currency_units={}).currency


@dataclasses.dataclass(frozen=True)
class FlaggedMatch:
    """A flagged match, its Spec and the composite it is minted as. Pass that composite to
    `ResolveState.no_data` as `matched`.
    """

    spec: Spec
    minted: MintedComposite | None

    @property
    def matched(self) -> tuple[MintedComposite, ...]:
        return () if self.minted is None else (self.minted,)


async def _elected_flagged_match(
    state: ResolveState,
    *,
    members: Sequence[str] | None = None,
    open_roles: Collection[RoleAxis] = (),
) -> FlaggedMatch | RegionResult:
    """Build the elected shape's flagged identity without probing availability.

    A match whose part read rows within a composite that cannot be minted fails closed: the
    `RegionResult` returned replaces the caller's refusal. A refusal before the role election flags
    a ratio family on its base class, so the identity names one denominator.
    """
    if spans_ratio_twins(state.shape_draft):
        ratio = shape_ratio_twins(state.shape_draft)
        state.shape_draft = on_ratio_class(state.shape_draft, ratio.base)
    await read_held_families((state.shape_draft,))
    await judge_coverage(state)
    mark = state.mark_answer()
    sv_dcids = list(members) if members else list(state.shape_draft.sv_arc_facts or ())
    (
        five_tuple_refs,
        role_refs,
        slots,
        slot_key_models,
        labelled_sv_refs,
        entity_objects_data,
        _,
        _,
        _,
        grounding_warnings,
        _,
    ) = await asyncio.to_thread(
        _ground_answer,
        state.shape_draft,
        state.bindings,
        sv_dcids,
        state.place.roles.roles,
        state.graph,
        query_entity_text_by_dcid=state.entity_label_text_by_dcid,
        open_axes=state.place.roles.open_axes,
    )
    state.warnings.extend(grounding_warnings)

    # Keep every confirmed member even if its display label is missing.
    labels_by_dcid = {ref.ref: ref for ref in labelled_sv_refs}
    sv_refs = [labels_by_dcid.get(dcid, GraphRef(ref=dcid, label=dcid)) for dcid in sv_dcids]
    shape = build_shape_model(
        state.shape_draft,
        slot_key_models,
        five_tuple_refs,
        member_count=len(sv_refs),
        members=sv_dcids,
    )
    stat_vars = build_stat_vars(
        sv_refs,
        state.shape_draft.shape_id,
        slots,
        arcs_by_sv=shape_population_arcs(state.shape_draft),
    )
    entities = [
        _build_entity(role, entity_ref, entity_type_ref, role_refs)
        for role, entity_ref, entity_type_ref in entity_objects_data
    ]
    identity_entities = build_identity_entities(entity_objects_data, role_refs)
    requested_window = requested_window_from_date_request(state.date_request)
    slots = apply_slot_expansions(slots, slot_expansions(state.bindings))
    named_groups = request_named_groups(state, state.place.roles)
    answer = answer_identity(
        shape,
        slots,
        stat_vars,
        entities,
        identity_version=state.identity_version,
        identity_entities=identity_entities,
        open_roles=open_roles,
        requested_window=requested_window,
        facet_bindings=None,
        facets=None,
        resolved_sources=[],
        plan=None,
        pin_scope=None,
        named_groups=named_groups,
    )
    scoped = await asyncio.to_thread(_flagged_scope, state, answer)
    if scoped.decision is None and state.reading is not None:
        from search.engine.region.phase_answer import failed_closed

        return failed_closed(state, mark)
    minted = scoped.minted
    spec = build_spec(
        identity_version=state.identity_version,
        composite=None if minted is None else minted.mint,
        answer=answer,
        shape=shape,
        slots=slots,
        stat_vars=stat_vars,
        entities=entities,
        coverage=CoverageBare(
            has_data=False,
            window=state.date_request.window if state.date_request is not None else None,
        ),
        default_reading=state.default_reading,
        stated_form=state.stated_form,
        resolved_sources=[],
        slot_options=[],
        entity_options=[],
        facet_options=[],
        available_at_place=None,
        confidence="low",
        requested_window=requested_window,
        identity_entities=identity_entities,
        open_roles=open_roles,
        # Every caller runs after `_phase_settle`, so the forced set is final.
        text_recognized_properties=state.text_recognized_properties,
        grouped_properties=state.grouped_properties,
        # Every caller also runs after the measure-election splice, so forced pairs are included.
        measure_elected_properties=state.measure_elected_properties,
        defaulted_properties=state.defaulted_properties,
        named_groups=named_groups,
        walked=state.walked,
        query_qualifiers=settle_flagged(state, state.shape_draft, state.bindings),
    )
    spec = apply_declaration_version(spec, state.bindings)
    _key_reading_warnings(state, scoped, spec, minted=minted)
    return FlaggedMatch(spec=spec, minted=minted)


def _flagged_scope(state: ResolveState, answer: AnswerIdentity) -> ReadScope:
    """The read scope of a flagged match.

    When the part read nothing, the reading is elected for the match alone, and a composite that
    cannot be minted is minted as none with its degraded-read note dropped.
    """

    def decide(reading: ReadingDecision | None) -> ReadScope:
        return decide_read_scope(
            answer,
            reading,
            identity_version=state.identity_version,
            selection=state.scope_selection,
            operations=state.operations,
            excluded=state.excluded_sources,
            coverage=state.coverage,
            catalogue=state.request_catalogue,
        )

    if state.reading is not None:
        return decide(state.reading)
    with recording_degraded_reads(detached=True) as record:
        scoped = decide(_flagged_reading(state))
    if scoped.decision is not None:
        carry(record)
    return scoped


def _key_reading_warnings(
    state: ResolveState, scoped: ReadScope, spec: Spec, *, minted: MintedComposite | None
) -> None:
    """A minted composite takes the part's `role_scope_defaulted` warnings over its parties, so they
    leave the unkeyed list.
    """
    own = [
        warning
        for warning in state.warnings
        if warning.code == ROLE_SCOPE_DEFAULTED and warning.spec_id is None
    ]
    if minted is not None and own:
        state.warnings[:] = [warning for warning in state.warnings if warning not in own]
    for warning in scoped.warnings(spec, own):
        if warning not in state.warnings:
            state.warnings.append(warning)


def _flagged_reading(state: ResolveState) -> ReadingDecision | None:
    if state.reading is not None:
        return state.reading
    return elect_at_read(
        state.shape_draft,
        state.bindings,
        state.place,
        date_request=state.date_request,
        selection=state.scope_selection,
        facts=ElectionFacts(
            identity_version=state.identity_version,
            coverage=state.coverage,
            operations=state.operations,
            excluded=state.excluded_sources,
        ),
    )


async def settle_unjudged_refusal(state: ResolveState, result: RegionResult) -> RegionResult:
    """Settle a terminal that judged no answer on the answer it is about.

    Where the elected answer leaves terms unmet, the part may refuse `qualifier_not_bound` instead,
    keeping `nearest_real`. Every requirement ends up named, departed or met, exactly once.
    """
    if result.refused_answer is not None:
        shape, bindings, uncovered = result.refused_answer
        settle_flagged(state, shape, bindings, uncovered=uncovered)
        return result
    reason = result.no_data_reason
    if (
        result.status == "no_data"
        and reason is not None
        and refusal_terms(state, state.shape_draft, state.bindings)
        and elect_no_data_reason((reason, "qualifier_not_bound")) != reason
    ):
        mat_result = state.mat_result
        members = mat_result.sv_dcids if isinstance(mat_result, Materialised) else None
        flagged = await _elected_flagged_match(state, members=members)
        if isinstance(flagged, RegionResult):
            return flagged
        return state.no_data(
            "qualifier_not_bound",
            flagged_match=(flagged.spec,),
            matched=flagged.matched,
            nearest_real=result.nearest_real,
            unbound_qualifiers=settle_answer(state, state.shape_draft, state.bindings),
            llm_usage=result.llm_usage,
        )
    settle_flagged(state, state.shape_draft, state.bindings)
    return result


async def _role_incompatible_no_data(state: ResolveState) -> RegionResult:
    flagged = await _elected_flagged_match(state)
    if isinstance(flagged, RegionResult):
        return flagged
    return state.no_data(
        "role_incompatible",
        flagged_match=(flagged.spec,),
        matched=flagged.matched,
        llm_usage=state.var_usage,
    )


async def _role_not_resolved_no_data(state: ResolveState, *, offer: bool = True) -> RegionResult:
    """Return `role_not_resolved` when place roles cannot be mapped, with no `flagged_match` since
    there is no role map.

    Direction readings are offered only when `offer` is true, which is false once every reading was
    found empty.
    """
    return state.no_data(
        "role_not_resolved",
        llm_usage=state.var_usage,
        unresolved_entity_names=untold_direction_names(state),
        untold_groups=untold_direction_groups(state),
        untold_labels=untold_direction_labels(state),
        role_assignments=direction_readings(state) if offer else (),
    )
