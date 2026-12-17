from __future__ import annotations

from typing import TYPE_CHECKING

from dfo_apis.search.families.shape import identity_shape_for
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.models.doors.response import Unsupported
from dfo_apis.search.models.terms.grammar import GraphRef
from dfo_apis.search.models.terms.identity import IdentityFacetBinding
from dfo_apis.search.resolve.grounding.ground import (
    _build_entity,
    requested_window_from_date_request,
    role_bindings,
)
from dfo_apis.search.resolve.grounding.state import ResolveState
from dfo_apis.search.resolve.records.result import RegionResult
from dfo_apis.search.resolve.records.spec.spec_build import (
    build_unsupported_definition,
)
from dfo_apis.search.resolve.records.spec.spec_parts import (
    build_slot,
    pair_slot_drafts,
)
from dfo_data_tools.materialise.vocabulary.errors import (
    FacetBindingUnsupportedError,
    FacetNotAvailableError,
)
from dfo_data_tools.platform.wire.problem import Cause

if TYPE_CHECKING:
    from dfo_apis.search.resolve.answer.candidates.build.alternates import _Candidate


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
