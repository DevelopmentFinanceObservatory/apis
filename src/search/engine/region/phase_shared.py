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
    """Use dcids as labels. Identity hashes read only `.ref`."""
    if binding is None or binding.kind not in ("value", "set"):
        return []
    return [GraphRef(ref=d, label=d) for d in binding.value_dcids]


def _unsupported_definition(
    state: ResolveState,
    facets: dict[str, IdentityFacetBinding] | None = None,
    *,
    candidate: _Candidate | None = None,
) -> dict[str, object]:
    """Build the unsupported definition with the identity's shape, bindings, roles, and window.

    The shape, bindings and roles are `candidate`'s when given, else the elected shape's.
    No election confirms an open axis, so the definition keeps the axes the part leaves
    open (`PlaceRoles.open_axes`), as the resubmit door's keeps the posted `open_roles`.
    Graph reads add display labels, which identity hashing ignores. Preserve `facets` so an
    unsupported pointer can resolve against a completed facet request."""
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
    """`cause` passes through to `Unsupported.cause` unchanged (populated
    only for code=="recipe_not_declared"). The definition describes `candidate` when given,
    else the elected shape."""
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
    """The refusal of a part whose publisher code pins each place's currency
    (`ResolveState.code_unit`) and whose read plan that binding cannot serve
    (`facets.national_currency_unservable`). None for any other part or plan. The reads
    already bind each place to its currency (`pipeline._unit_hold`)."""
    if not isinstance(state.code_unit, IdentityFacetValueNationalCurrency):
        return None
    return national_currency_unservable(plan)


def national_currency_refusal(
    state: ResolveState,
    exc: FacetNotAvailableError | FacetBindingUnsupportedError,
    *,
    candidate: _Candidate | None = None,
) -> RegionResult:
    """The answer of a part whose facet filtering refused (`facets.filter_answer`,
    `code_unit_unservable`): `facet_not_available` when no facet serves,
    `facet_binding_unsupported` for an answer a national-currency binding cannot serve
    place by place."""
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


# Unit elections refused because the data cannot be converted to the requested unit. Each maps
# to its answer code in `unit_conversion_refusal`.
UNIT_CONVERSION_REFUSALS = (NonCurrencyUnitError, RateCoverageGapError, RecipeNotDeclaredError)
type UnitConversionRefusal = NonCurrencyUnitError | RateCoverageGapError | RecipeNotDeclaredError


def unit_request_of(outcome: BoundUnitRequest) -> IdentityUnitRequest:
    """The identity's unit request `outcome` completes."""
    return IdentityUnitRequest(
        currency=outcome.currency, prices=outcome.prices, base_year=outcome.base_year
    )


def bind_unit_request(state: ResolveState, outcome: BoundUnitRequest) -> None:
    """Bind the part's unit facet to the completed request `outcome`: the identity's request,
    the filter its display facets and coverage read, and the basis of each member."""
    request = unit_request_of(outcome)
    state.unit_request = request
    state.bound_unit_outcome = outcome
    state.unit_request_basis = outcome.request_basis
    # The literal predicate serves display facets and coverage. Observation fetches use the
    # request-aware election so converted native facets remain eligible. The predicate holds
    # the graph client and the deadline and not the state, which holds the predicate.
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
    """The part's constant-price request at the base year `mat`, read under its `elected`
    units, converts at (`conversion.settled_base_year`), where the part's words name none and
    `mat` does not convert at the year the request completed to.

    None where the request stays as it is: without `AnswerProfile.base_years_settled`, where that year
    converts or the source publishes the rows so, and where no base year does, which
    refuses. The caller elects units again under the request returned, since a unit the
    source publishes at that base year serves it unconverted."""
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
    """The unit request `cand` is served under: its own where it takes another base year than
    the part's (`own_base_year`), else the part's. None for one declared in the unit asked for,
    which answers as it is (`asks_for_declared_unit`)."""
    if cand.as_declared:
        return None
    return state.unit_request if cand.unit is None else unit_request_of(cand.unit)


def candidate_unit_bound(state: ResolveState, cand: _Candidate) -> BoundUnitRequest | None:
    """The part's bound unit, `None` for a candidate that answers without it
    (`_Candidate.as_declared`)."""
    return None if cand.as_declared else state.bound_unit_outcome


def unit_conversion_refusal(
    state: ResolveState,
    exc: UnitConversionRefusal,
    *,
    unit_request: IdentityUnitRequest,
    candidate: _Candidate | None = None,
) -> RegionResult:
    """Answer a unit election refused for conversion, on the single-shape and candidates doors.

    `RecipeNotDeclaredError` answers `recipe_not_declared` with its cause,
    `RateCoverageGapError` answers no-data `rate_coverage_gap` with its cause, and
    `NonCurrencyUnitError` answers `facet_binding_unsupported`. Every shape-derived field
    describes the shape that refused: `candidate` when the candidates door answers with a
    candidate's refusal, else the elected shape. An unsupported definition includes the unit
    request on that shape's identity, so resubmitting it meets the same refusal.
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
    """Whether the leg asks for the unit that the series of `shape` is declared in
    (`declared_unit`), so that the series answers as it is. Where the words name no base year, any
    declared one is what they ask for. On route 4 of `/v2` alone, as `own_base_year` is."""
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
    """What the figures of `stat_vars`, the members of `shape`, are in where the leg's unit would
    only rename them (`other_amounts`): GDP at purchasing-power parity in current US dollars, whose
    graph unit is the US dollar. A definition that asks for it is refused, so no answer has it. None where the
    unit renames nothing or is the one the series is declared in (`asks_for_declared_unit`), and on
    every door but route 4 of `/v2`."""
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
    """Have the leg read as if no unit were asked."""
    state.unit_request = None
    state.bound_unit_outcome = None
    state.unit_facet_filter = None
    state.bound_facet_axes = {}
    state.unit_request_basis = None
    state.unit_elected_selections = None


def withdraw_typed_unit(
    state: ResolveState, exc: UnitConversionRefusal, *, shown: str | None = None
) -> bool:
    """Whether the leg answers without its unit request instead of refusing it, for a unit
    election refused for conversion (`UNIT_CONVERSION_REFUSALS`).

    The raw-text door's typed unit phrase is best effort (`ResolveState.unit_text_best_effort`):
    the leg drops the request, reads as if no unit were asked, and departs
    `measure_not_applied` for the phrase, unless the answer already is what the phrase asks
    (`_answer_states_unit_text`). Currency data that cannot convert states its unit on
    the byline, whose token clears the departure (`price_basis_not_applied`); data in no
    currency (`NonCurrencyUnitError`) has no unit token, so no one slot clears it. Any other
    unit request (the parsed door's, a resubmit's) is explicit, returns False, and refuses
    through `unit_conversion_refusal`. `shown` is what the figures are in where the graph's own
    unit does not say it (`renamed_by_unit`)."""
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
    """Whether the elected answer already has every member its typed unit phrase names
    (`ResolveState.unit_request_basis`), so the conversion it was refused is not needed: a
    price basis its shape includes (`qualifier_readings.shape_carries_measure_match`, which
    reads a UN indicator's declared basis, so UNIDO's GDP at constant 2015 prices in US dollars
    is "in constant US dollars"), and a currency every facet it serves is denominated
    in. A named base year is not checked against the shape, so a phrase naming one always
    reports dropped."""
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
    """The ISO 4217 code facet unit `unit` is denominated in, as the unit registry reads it
    (`unit_class.classify_unit`): a currency node's, or a US-dollar unit no graph node types,
    such as the UN System Data Commons' `undata/UNIT_MEASURE-CR_USD_K`."""
    return classify_unit(unit=unit, denominator=None, currency_units={}).currency


@dataclasses.dataclass(frozen=True)
class FlaggedMatch:
    """A flagged match built by `_elected_flagged_match`, with its Spec and the composite
    it is minted as (`MintedComposite`), None where it is minted as none. A refusal passes that
    composite to `ResolveState.no_data` as `matched`, so `ResolveState.minted` has the
    part's answer's composite alone."""

    spec: Spec
    minted: MintedComposite | None

    @property
    def matched(self) -> tuple[MintedComposite, ...]:
        """The composite the match is minted as, as `ResolveState.no_data` takes it."""
        return () if self.minted is None else (self.minted,)


async def _elected_flagged_match(
    state: ResolveState,
    *,
    members: Sequence[str] | None = None,
    open_roles: Collection[RoleAxis] = (),
) -> FlaggedMatch | RegionResult:
    """Build the elected shape's flagged identity without probing availability, for a
    refusal that judges the shape itself: role incompatibility, or a quantity form or
    denominator the shape does not serve. The identity names `members`, the statistical variables
    materialise elected, else every confirmed member of the shape, and states `open_roles`
    as its open axes: those materialise confirmed the elected members declare
    (`Materialised.open_axes`) on a quantity refusal, none on a role refusal, where no
    member serving the bound roles is elected (`phase_election._query_role_keys`). The
    refusal's departures and its trace derive from one judgement of the elected answer
    (`requirements.settle_flagged`): the trace records the query terms it leaves unmet,
    which the refusal does not name, and each of them departs.

    The judgement reads stated-word coverage, judged first where the pass has not judged
    it (`phase_election.judge_coverage`), on the members the read served or, on a refusal
    before the read, on the shape's names.

    Preserve an established entity mapping on materialise-stage refusals so the where slot,
    entities, trace, and identity agree. Early refusals have no mapping to retain.

    A match whose part read rows within a composite's population (`ResolveState.reading`)
    that no scope minting the composite states has no label for those rows to stand under,
    so it fails closed as the definite answer does (`reading.ReadScope`): the result
    returned is no_data `facet_not_available` (`phase_answer.failed_closed`), which the
    caller returns in place of its refusal, with what the match raised dropped. A match
    whose part read nothing labels no rows, so where its composite cannot be minted it is
    minted as none and the caller's refusal stands (`_flagged_scope`).

    A refusal before the role-class election, which resolves a shape spanning the classes of
    a ratio family (`walked_members.spans_ratio_twins`), flags the shape on the family's base
    class (`bound_values.on_ratio_class`), the aggregate, so its identity names one
    denominator."""
    if spans_ratio_twins(state.shape_draft):
        ratio = shape_ratio_twins(state.shape_draft)
        state.shape_draft = on_ratio_class(state.shape_draft, ratio.base)
    await read_held_families((state.shape_draft,))
    await judge_coverage(state)
    # Everything the match raises from here belongs to it (`ResolveState.mark_answer`).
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

    # A ShapeDraft's members were confirmed before bind. Preserve every one
    # even if its display label is missing, matching the _elected_stat_vars result
    # dcid-label fallback for no-data outcomes.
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
    # The election and the scope read coverage and scan families, so they run off the
    # event loop.
    scoped = await asyncio.to_thread(_flagged_scope, state, answer)
    if scoped.decision is None and state.reading is not None:
        # Deferred: the answer phase imports this module.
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
        # state.bindings (fed to slots above via slot_expansions) is the same
        # bindings list _phase_settle may have forced a qualifier-match
        # value onto. Every caller runs after that phase, so the forced set is final.
        text_recognized_properties=state.text_recognized_properties,
        grouped_properties=state.grouped_properties,
        # Every caller runs from _phase_place_bindings or later (the role refusals and
        # the materialise quantity gate), and all of those phases run after
        # _phase_settle's measure-election splice, so
        # state.measure_elected_properties already includes any forced
        # pairs, as on the definite path below.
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
    """The scope of a flagged match of the elected shape whose identity is `answer`
    (`reading.decide_read_scope`), under the reading its read elected (`_flagged_reading`).
    A composite that refused its table read elected an undecided reading's choice
    (`ReadingDecision.refused`), so the match is the table's Spec and says it reads total
    ODA.

    Where the part read nothing (`ResolveState.reading` is None), the reading is elected for
    the match alone and labels no rows. A composite it names that cannot be minted leaves
    the scope without a decision, as for rows read within the population, but the match is
    then minted as none and its scope's degraded-read note is dropped: no rows went
    unlabelled and no answer stands on the lost mint."""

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
    """Add the warnings of `spec`, a flagged match decided as `scoped`, to the part's, each
    keyed to its spec_id (`ReadScope.warnings`). A match minted as a composite counts the
    part's `role_scope_defaulted` warnings, those of the read it was elected at, over
    the composite's parties, so those warnings speak for it alone and leave the part's
    unkeyed list."""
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
    """The provider reading a flagged match of the elected shape is minted under. That is the
    one its read elected (`ResolveState.reading`), else the one electing at the part's place
    (`reading.elect_at_read`) where no read has been made."""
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
    """Settle `result`, a no-data or unsupported terminal returned once the part's bindings
    are final that judged no answer, on the answer it is about: the candidate it was
    raised for (`RegionResult.refused_answer`), else the elected answer, `state.shape_draft`
    read under `state.bindings`.

    When the elected answer leaves terms unmet, `qualifier_not_bound` is a reason the part
    could also give, and the part reports the one `elect_no_data_reason` elects from the
    two. Where that is `qualifier_not_bound`, the part refuses naming the terms, with the
    elected answer as its flagged match (`_elected_flagged_match`), whose trace records
    them, as `_declined_refusal` refuses on a declined reading. The refusal keeps the
    nearest readings with data the original found (`nearest_real`). `state.no_data`
    states the open role axis an empty discovery leaves (`no_data_role_axis`) from the
    materialised result whatever the reason, and the years fact (`window_gap_fact`)
    belongs to `no_observations` alone. Otherwise `result` stands, names no term, and each
    requirement its answer does not meet departs (`settle_flagged`). No refusal raised
    for a candidate gives a reason ranked after `qualifier_not_bound`, so a candidate's
    refusal always stands. Either way every requirement is named, departs or is met,
    once."""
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
    """Return the common role-incompatibility outcome without a new probe."""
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
    """Return `role_not_resolved` when place roles cannot be mapped.

    This covers multiple places without resolvable axes, a solitary place without an axis, or
    wording that contradicts a supplied axis. A `flagged_match` requires a resolved role map,
    which this refusal lacks. The names whose direction it could not tell
    (`untold_direction_names`) ride as the result's `unresolved_entity_names`, grouped by
    place (`untold_direction_groups`) as its `untold_groups` with each place's graph label
    (`untold_direction_labels`) as its `untold_labels`, and the readings of their
    directions (`direction_readings`) as its `role_assignments`. The readings are left out
    when `offer` is false, because every reading was read and none contains data."""
    return state.no_data(
        "role_not_resolved",
        llm_usage=state.var_usage,
        unresolved_entity_names=untold_direction_names(state),
        untold_groups=untold_direction_groups(state),
        untold_labels=untold_direction_labels(state),
        role_assignments=direction_readings(state) if offer else (),
    )
