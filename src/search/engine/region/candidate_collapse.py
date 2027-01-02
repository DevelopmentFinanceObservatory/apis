"""Collapse grounded alternates into a `RegionResult`."""

from __future__ import annotations

import asyncio
import dataclasses
from collections.abc import Sequence
from typing import cast

from dfo_apis.search.binding.binders.election import mentioned_drafts
from dfo_apis.search.families.series.equivalent_series import shared_cluster
from dfo_apis.search.families.series.reading_coverage import covers
from dfo_apis.search.families.shape import ShapeDraft
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.models.parts.envelope import (
    Warning,
)
from dfo_apis.search.models.parts.warning_codes import (
    NO_MEMBER_HAS_DATA_AT_PLACE,
    ONLY_ALTERNATE_HAS_DATA,
    elect_candidate_no_data_reason,
)
from dfo_apis.search.models.spec.spec import (
    Spec,
)
from dfo_apis.search.models.spec.trace import (
    ResolvedQualifier,
)
from dfo_apis.search.models.terms.grammar import (
    GraphRef,
)
from dfo_apis.search.models.terms.identity import (
    IdentityUnitRequest,
)
from dfo_apis.search.models.terms.vocab import (
    CandidateBasis,
)
from dfo_apis.search.reading.words.unit_text import with_unit_lexicon_version
from dfo_apis.search.retrieval.materialise.results import Materialised, NoDataDraft
from dfo_apis.search.retrieval.materialise.standard_members import Narrow
from dfo_apis.search.retrieval.plans.coverage import served_rows
from dfo_apis.search.retrieval.plans.plan_kinds import (
    BulkPlan,
    ReadPlan,
)
from dfo_apis.search.retrieval.plans.read_plan import (
    plan_coverage,
    serves_nothing,
)
from dfo_apis.search.retrieval.units.conversion import served_prices
from dfo_apis.search.retrieval.units.conversion_catalogue import current_conversion_catalogue
from dfo_apis.search.runtime import answer_profile
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.materialise.facets.candidates import nominal_currency
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from search.engine.envelope import now_ms
from search.engine.region.candidate_admission import _AlternatesAdmission
from search.engine.region.candidate_grounding import (
    _GroundedCandidates,
    ground_candidates,
    restate_scope_warning,
)
from search.engine.region.candidate_measure_fold import (
    _facet_provenance_ids,
    _fold_measure_sibling_candidates,
)
from search.engine.region.candidate_options import (
    _attach_candidate_entity_options,
    _attach_candidate_facet_options,
    _attach_candidate_slot_options,
    _candidate_facet_probe,
    _elected_no_data_twin_substituted_warning,
    _elected_no_data_warning,
    _elected_sibling_warning,
)

# This module-level import is safe because `region.candidates` imports this one only inside
# `resolve_candidates`.
from search.engine.region.candidates import (
    _Candidate,
)
from search.engine.region.composite_answer import CompositePreview
from search.engine.region.currency_pair import keys_by_currency_pair
from search.engine.region.materialise_step import lone_breakdown_absent
from search.engine.region.observations.dispatch import (
    PreviewRead,
    PreviewReader,
    _attach_observations,
)
from search.engine.region.phase_answer import component_reads, failed_closed, finished_scope
from search.engine.region.phase_election import judge_answer_coverage, require_narrowed_out
from search.engine.region.phase_place_materialise import (
    note_denominator_unverified,
    refuse_unserved_quantity,
    serves_leg_quantity,
)
from search.engine.region.phase_rank_bind import judge_value_requirements
from search.engine.region.phase_shared import (
    UNIT_CONVERSION_REFUSALS,
    UnitConversionRefusal,
    candidate_unit,
    candidate_unit_bound,
    unit_conversion_refusal,
)
from search.engine.region.place_context import (
    install_place_warnings,
    stamp_offered_place_warnings,
)
from search.engine.region.related_read import (
    related_read_for,
    start_answer_related_read,
    with_related,
)
from search.engine.region.requirements import (
    meets_stray_values,
    settle_answer,
    settle_candidate_set,
    settle_flagged,
)
from search.engine.region.result import RegionResult, places_give
from search.engine.region.state import (
    AnswerMark,
    MintedComposite,
    Requirement,
    ResolveState,
    ValueRule,
    raised_facts,
    unapplied_departure,
    whole_totals_as_read,
    with_requirement,
)
from search.engine.region.unshown_reads import shows_preview
from search.engine.region.value_labels import draft_value_labels, named_values


def _offer_place_warnings(
    state: ResolveState, grounded: _GroundedCandidates, offered: list[Spec]
) -> None:
    stamp_offered_place_warnings(
        state.warnings,
        [(spec.spec_id, grounded[spec.spec_id].candidate.place) for spec in offered],
        departure_facts=state.departure_facts,
    )


def _apply_bound_unit_filter(
    state: ResolveState, unique_specs: list[Spec], grounded: _GroundedCandidates
) -> list[Spec] | RegionResult:
    """Filter candidates against a bound currency, price basis or base year.

    It runs after deduplication and before measure folding, so a compatible sibling stays available.
    A flagged-unavailable carrier passes unchecked, for its no-member refusal. Empty input falls
    through to the elected shape's no-data reason.
    """
    if state.bound_unit_outcome is None or not unique_specs:
        return unique_specs
    matched = [
        s
        for s in unique_specs
        if s.resolved.available_at_place is False or grounded[s.spec_id].serves_bound_unit
    ]
    if matched:
        return matched
    _refusal = _first_conversion_refusal(unique_specs, grounded)
    if _refusal is not None:
        _refusing, _exc = _refusal
        return unit_conversion_refusal(
            state,
            _exc,
            unit_request=cast(IdentityUnitRequest, candidate_unit(state, _refusing)),
            candidate=_refusing,
        )
    return state.no_data("facet_not_available", llm_usage=state.var_usage)


def _first_conversion_refusal(
    unique_specs: list[Spec], grounded: _GroundedCandidates
) -> tuple[_Candidate, UnitConversionRefusal] | None:
    """The conversion refusal that answers when no candidate serves the bound unit, and its
    candidate.

    The first candidate in order supplies it. A conversion refusal outranks `facet_not_available`,
    and the answer describes that candidate, so a resubmit meets the same refusal.
    """
    for s in unique_specs:
        entry = grounded[s.spec_id]
        for exc in entry.unit_refusals.values():
            if isinstance(exc, UNIT_CONVERSION_REFUSALS):
                return entry.candidate, exc
    return None


def _unit_omitted_warning(grounded: _GroundedCandidates, spec_id: str) -> Warning | None:
    return grounded[spec_id].unit_coverage.omitted_warning(
        catalogue=current_conversion_catalogue(), spec_id=spec_id
    )


def _stand_in_warning(state: ResolveState, stand_in: Spec) -> Warning:
    return _elected_sibling_warning(
        no_data=[state.shape_draft.label], elected=[stand_in.resolved.shape.label]
    )


def _handle_sparse_survivors(
    state: ResolveState,
    unique_specs: list[Spec],
    grounded: _GroundedCandidates,
    served_twin: Spec | None,
) -> list[Spec] | RegionResult:
    """Settle status rule 1 when the elected shape has no data, and handle zero survivors and a
    flagged-unavailable lone one.

    A served registry twin answers first, then the re-election stand-ins. Else the part refuses with
    the elected shape's reason, carrying the first nominated reading with data.
    """
    if len(unique_specs) == 0:
        # Prefer the elected shape's earlier-ranked failure over the `no_observations` fallback.
        _elected_reason = elect_candidate_no_data_reason(
            state.mat_result.reason if isinstance(state.mat_result, NoDataDraft) else None,
            fallback="no_observations",
        )
        return state.no_data(_elected_reason, llm_usage=state.var_usage)
    if len(unique_specs) == 1 and unique_specs[0].resolved.available_at_place is False:
        _offer_place_warnings(state, grounded, unique_specs)
        _settle_lone_survivor(state, grounded, unique_specs[0])
        matched = _shown(state, grounded, unique_specs[0])
        return state.no_data(
            "no_observations",
            flagged_match=(unique_specs[0],),
            matched=matched,
            gate=NO_MEMBER_HAS_DATA_AT_PLACE,
            llm_usage=state.var_usage,
        )
    if state.elected_has_data:
        return unique_specs
    if served_twin is not None:
        substituted = _elected_no_data_twin_substituted_warning(
            state, served_twin.resolved.shape.label
        )
        state.warnings.append(substituted)
        return [served_twin]
    # A family with no total elects one breakdown, so the others with data answer in its place.
    breakdowns = [
        spec for spec in unique_specs if grounded[spec.spec_id].candidate.basis == "breakdown"
    ]
    if breakdowns:
        if len(breakdowns) == 1 and grounded.left_out:
            # Another reading had data and fell in no dataset family, so this is not the only
            # breakdown with data.
            state.warnings.append(_stand_in_warning(state, breakdowns[0]))
        return breakdowns
    # Only re-election's siblings stand in. An unserved twin or a nominated rider does not.
    stand_ins = [
        spec for spec in unique_specs if grounded[spec.spec_id].candidate.basis == "structural"
    ]
    if len(stand_ins) == 1:
        state.warnings.append(_stand_in_warning(state, stand_ins[0]))
        return stand_ins
    if stand_ins:
        return stand_ins
    _elected_reason = elect_candidate_no_data_reason(
        state.mat_result.reason if isinstance(state.mat_result, NoDataDraft) else None,
        fallback="no_observations",
        grounded_near_match=True,
    )
    _offer_place_warnings(state, grounded, unique_specs[:1])
    _settle_lone_survivor(state, grounded, unique_specs[0])
    matched = _shown(state, grounded, unique_specs[0])
    return state.no_data(
        _elected_reason,
        alternate_match=unique_specs[0],
        matched=matched,
        gate=ONLY_ALTERNATE_HAS_DATA,
        llm_usage=state.var_usage,
    )


def _served_series(plan: ReadPlan | None) -> tuple[frozenset[object], object, object] | None:
    """What `plan` serves: variables, places, facets, years and roles. None if unknown or empty."""
    if plan is None or serves_nothing(plan):
        return None
    if isinstance(plan, BulkPlan):
        rows: frozenset[object] = frozenset(served_rows(plan))
    else:
        rows = frozenset((s.key, s.group_ids) for s in plan.served)
    return rows, plan.years, plan.roles


def _one_reading_per_series(specs: list[Spec], grounded: _GroundedCandidates) -> list[Spec]:
    """`specs` without each breakdown copy whose served observations another copy also serves.

    Copies of one shape differ only by the breakdown signature they leave open, and which members
    have data depends on the places, so they cannot fold before the read. The first-ranked of equal
    copies stays. Different shapes, or different unit requests, stay apart whatever they serve.
    """
    if not any(grounded[spec.spec_id].candidate.basis == "breakdown" for spec in specs):
        return specs
    copies = [
        (i, served)
        for i, spec in enumerate(specs)
        if (
            spec.spec_id == grounded.elected_spec_id
            or grounded[spec.spec_id].candidate.basis == "breakdown"
        )
        and (served := _served_series(grounded[spec.spec_id].plan)) is not None
    ]
    dropped = {
        i
        for i, served in copies
        if any(
            _serves_within(served, other) and (served != other or j < i)
            for j, other in copies
            if j != i
        )
    }
    return [spec for i, spec in enumerate(specs) if i not in dropped]


def _serves_within(
    served: tuple[frozenset[object], object, object],
    other: tuple[frozenset[object], object, object],
) -> bool:
    rows, years, roles = served
    other_rows, other_years, other_roles = other
    return years == other_years and roles == other_roles and rows <= other_rows


def _note_lone_breakdown(state: ResolveState, grounded: _GroundedCandidates, spec: Spec) -> None:
    """Record that a family with no total answers by one breakdown, narrower than asked."""
    survivor = grounded[spec.spec_id].candidate
    if spec.spec_id != grounded.elected_spec_id and survivor.basis != "breakdown":
        return
    if keys_by_currency_pair(survivor.shape) and state.breakdown_rivals:
        # Its rivals are other currencies the question names, and it leaves no slot open.
        return
    if state.breakdown_rivals:
        state.breakdown = Narrow(
            frozenset(
                slot.property_dcid
                for slot in survivor.shape.slot_keys
                if slot.axis in ("what", "how") and slot.property_dcid is not None
            ),
            lone_signature=True,
        )
    fact = lone_breakdown_absent(
        state.breakdown,
        shape=survivor.shape,
        bindings=survivor.bindings,
        served=survivor.mat.sv_dcids,
    )
    if fact is not None:
        state.family_total_absent.setdefault(spec.spec_id, fact)


def _settle_lone_survivor(state: ResolveState, grounded: _GroundedCandidates, spec: Spec) -> None:
    candidate = grounded[spec.spec_id].candidate
    settle_flagged(state, candidate.shape, candidate.bindings, uncovered=candidate.uncovered)


def _in_currency(facets: Sequence[Facet], currency: str | None) -> bool:
    """Whether no facet reports a unit other than `currency`. A facet stating no unit passes, and so
    does every facet for a cluster with no currency.
    """
    return currency is None or all(
        f.unit is None or nominal_currency(f.unit) == currency for f in facets
    )


def _covers(preferred: ReadPlan | None, elected: ReadPlan | None) -> bool:
    """Whether `preferred` serves a point in every requested year `elected` may, at every place it
    serves. Unknown or empty plans cover nothing.
    """
    if preferred is None or elected is None or serves_nothing(preferred):
        return False
    return covers(plan_coverage(preferred), plan_coverage(elected), elected.years)


def _preferred_twin(
    grounded: _GroundedCandidates, elected_spec_id: str, twins: list[Spec]
) -> Spec | None:
    """The registry's preferred twin when it covers the elected spec, else None."""
    elected = grounded[elected_spec_id]
    for twin in twins:
        twin_dcids = grounded[twin.spec_id].sv_dcids
        cluster = shared_cluster(elected.sv_dcids, twin_dcids)
        if (
            cluster is not None
            and cluster.preferred in twin_dcids
            and cluster.preferred not in elected.sv_dcids
            and _covers(grounded[twin.spec_id].plan, elected.plan)
        ):
            return twin
    return None


def _meeting_stray_values(
    state: ResolveState, unique_specs: list[Spec], grounded: _GroundedCandidates
) -> list[Spec]:
    """`unique_specs` without the answers that leave a stray value unmet. When none meets them, the
    first alone, which the definite path refuses `qualifier_not_bound`.
    """
    meeting = [
        spec
        for spec in unique_specs
        if meets_stray_values(
            state.requirements,
            grounded[spec.spec_id].candidate.shape,
            grounded[spec.spec_id].candidate.bindings,
        )
    ]
    return meeting or unique_specs[:1]


def answers_for_the_elected_reading(basis: CandidateBasis | None) -> bool:
    """Whether a lone survivor on `basis` answers when the elected reading, which has data, leaves
    for a stray value. Only a `structural` or `twin` reading does, as the others read another
    measure or direction.
    """
    return basis in ("structural", "twin")


def _apply_twin_diversion(
    state: ResolveState, unique_specs: list[Spec], grounded: _GroundedCandidates
) -> tuple[list[Spec], Spec | None]:
    """Move registry-confirmed encodings of the elected indicator into `equivalent_readings`.

    Returns the remaining specs and the twin that answers for an elected shape with no data, if any.
    A twin with a unit outside the cluster's currency is dropped, since it does not read the concept
    in the served unit.
    """
    _elected_spec = next((s for s in unique_specs if s.spec_id == grounded.elected_spec_id), None)
    if _elected_spec is not None:
        _elected_sv_dcids = grounded[_elected_spec.spec_id].sv_dcids
        _elected_facets = grounded[_elected_spec.spec_id].confirmed_facets
    elif not state.elected_has_data and isinstance(state.mat_result, Materialised | NoDataDraft):
        _elected_sv_dcids = state.mat_result.sv_dcids or []
        _elected_facets = ()
    else:
        return unique_specs, None
    _elected_provenance_ids = _facet_provenance_ids(list(_elected_facets))
    _twins: list[Spec] = []
    _preferred_members: set[str] = set()
    _dropped_ids: set[str] = set()
    for s in unique_specs:
        if s is _elected_spec or s.resolved.available_at_place is False:
            continue
        _candidate_sv_dcids = grounded[s.spec_id].sv_dcids
        cluster = shared_cluster(_elected_sv_dcids, _candidate_sv_dcids)
        if cluster is None:
            continue
        _candidate_facets = grounded[s.spec_id].confirmed_facets
        if not all(
            _in_currency(facets, cluster.currency)
            for facets in (_elected_facets, _candidate_facets)
        ):
            _dropped_ids.add(s.spec_id)
            continue
        # With data on both sides, require known, disjoint provenance, so same-source twins split
        # across tables are not merged. An elected shape with no data has no reading to duplicate.
        _candidate_provenance_ids = _facet_provenance_ids(list(_candidate_facets))
        if _elected_spec is None or (
            _elected_provenance_ids
            and _candidate_provenance_ids
            and _elected_provenance_ids.isdisjoint(_candidate_provenance_ids)
        ):
            _twins.append(s)
            if cluster.preferred in _candidate_sv_dcids:
                _preferred_members.add(s.spec_id)
    if not _twins and not _dropped_ids:
        return unique_specs, None
    # Only non-elected survivors become twins, which keeps the elected spec's real bind result.
    _twin_ids = {t.spec_id for t in _twins}
    _served_twin: Spec | None = None
    _listed: list[Spec] = []
    if _elected_spec is not None or _twins:
        if _elected_spec is not None:
            _readings = [_elected_spec, *_twins]
            _primary = _preferred_twin(grounded, _elected_spec.spec_id, _twins) or _elected_spec
        else:
            _readings = _twins
            _primary = next((t for t in _twins if t.spec_id in _preferred_members), _twins[0])
        _listed = [r for r in _readings if r is not _primary]
        if _listed:
            _primary = _primary.model_copy(
                update={
                    "resolved": _primary.resolved.model_copy(
                        update={"equivalent_readings": _listed}
                    )
                }
            )
        if _elected_spec is None:
            _served_twin = _primary
        _anchor_id = _readings[0].spec_id
        unique_specs = [
            _primary if s.spec_id == _anchor_id else s
            for s in unique_specs
            if s.spec_id == _anchor_id or s.spec_id not in _twin_ids | _dropped_ids
        ]
    else:
        # Every twin of an elected shape with no data read another currency.
        unique_specs = [s for s in unique_specs if s.spec_id not in _dropped_ids]
    return unique_specs, _served_twin


async def _assemble_definite(
    state: ResolveState,
    unique_specs: list[Spec],
    grounded: _GroundedCandidates,
    rate_cache: RateTableCache | None,
    *,
    mark: AnswerMark,
) -> RegionResult:
    """Build the definite response for one surviving candidate.

    The survivor is judged on every requirement, since a stand-in or alternate binds values from its
    representative, which the elected shape may have dropped. A composite survivor that no scope
    states answers no_data, with what was raised after `mark` restored and the related read
    cancelled.
    """
    _entry = grounded[unique_specs[0].spec_id]
    _survivor = _entry.candidate
    if not _entry.is_elected:
        install_place_warnings(
            state.warnings, _survivor.place, departure_facts=state.departure_facts
        )
    _survivor_unbound_qualifiers = settle_answer(
        state,
        _survivor.shape,
        _survivor.bindings,
        served=served_prices(unique_specs[0]),
        uncovered=_survivor.uncovered,
    )
    if _survivor_unbound_qualifiers:
        matched = _shown(state, grounded, unique_specs[0])
        return state.no_data(
            "qualifier_not_bound",
            flagged_match=(unique_specs[0],),
            matched=matched,
            gate=None,
            llm_usage=state.var_usage,
            unbound_qualifiers=_survivor_unbound_qualifiers,
        )
    # A `has_data` result with no `StatVar`s signals missing data.
    if not unique_specs[0].resolved.members:
        return state.no_data("no_observations", llm_usage=state.var_usage)
    _survivor_spec = unique_specs[0]
    # The scope was decided when the Spec was minted. Judge the survivor by it once, before its
    # related read, options or preview launch.
    _decision = await finished_scope(
        state,
        _survivor_spec,
        decision=_entry.decision,
        minted=_entry.minted,
        reading=_survivor.reading,
    )
    if _decision is None:
        return failed_closed(state, mark, candidate=_survivor)
    _minted = _entry.minted if _decision.composite else None
    note_denominator_unverified(state, _survivor.shape, spec_id=_survivor_spec.spec_id)
    if (omitted := _unit_omitted_warning(grounded, _survivor_spec.spec_id)) is not None:
        state.warnings.append(omitted)
    _preview = PreviewRead(
        sv_dcids=tuple(_entry.sv_dcids),
        obs_entities=_entry.obs_entities,
        plan=_entry.plan,
        # A ref-form unit filters by literal value. A request converts.
        facet_filter=None if state.unit_request is not None else state.unit_facet_filter,
        bulk_places=_entry.bulk_scope.places if _entry.bulk_scope is not None else None,
        member_facts=_survivor.mat.member_facts,
        unit_request=candidate_unit(state, _survivor),
        elected=_entry.elected,
        years=None,
        party_totals=_entry.party_totals,
    )
    _reader = PreviewReader(
        read=_preview,
        graph=state.graph,
        sdmx=state.sdmx,
        materialise_graph=state.materialise_graph,
        materialise_sdmx=state.materialise_sdmx,
        rate_cache=rate_cache,
        deadline=state.deadline,
        coverage=state.coverage,
    )
    _related_read = related_read_for(
        state,
        stat_vars=_entry.sv_dcids,
        measure_partition=_entry.measure_partition,
        places=_survivor.place.roles.roles,
        arcs=_survivor.shape.sv_arc_facts,
        date_request=_survivor.date_request,
    )
    if (_bound_unit := candidate_unit_bound(state, _survivor)) is not None:
        _survivor_spec = with_unit_lexicon_version(_survivor_spec, _bound_unit)
    # Keep this timing key the same as on the single-shape path.
    _options_t0 = now_ms()
    _survivor_spec = await _attach_candidate_slot_options(state, grounded, _survivor_spec)
    (_survivor_spec,) = await _attach_candidate_facet_options(state, grounded, [_survivor_spec])
    _survivor_spec = await _attach_candidate_entity_options(state, grounded, _survivor_spec)
    state.timing["options"] = now_ms() - _options_t0
    _family = [
        *state.family_total_absent_departures((_survivor_spec,)),
        *grounded.stale_trailing_departures((_survivor_spec,)),
    ]
    _survivor_spec = await with_related(_survivor_spec, _related_read)
    _pending: CompositePreview | None = None
    if _minted is not None:
        _pending = CompositePreview(
            spec=_survivor_spec, reads=component_reads(state), served=_minted.mint.served
        )
    elif state.include_observations and shows_preview(_preview, _survivor_spec):
        _survivor_spec = _attach_observations(
            _survivor_spec, await asyncio.to_thread(_reader.observations), state.warnings
        )
    # A `/v2` merge elects one latest year over its parts' places, so it rebuilds their plan.
    _shares_year = (
        state.identity_version == 2
        and _survivor.date_request is not None
        and _survivor.date_request.latest
    )
    return RegionResult(
        variable_text=state.variable,
        status="definite",
        specs=(_survivor_spec,),
        no_data_reason=None,
        warnings=(
            *state.warnings,
            *(warning for warning, _fact in _family),
            *whole_totals_as_read(_survivor_spec, _minted, coverage=state.coverage.index),
        ),
        departure_facts={**state.departure_facts, **raised_facts(_family)},
        timing_by_step=dict(state.timing),
        llm_usage=state.var_usage,
        facet_probe=_candidate_facet_probe(state, grounded, unique_specs[0]),
        pending_preview=_pending,
        preview_read=_preview,
        member_population=_entry.population,
        answered_roles=_entry.answered_roles,
        measure_partition=_entry.measure_partition,
        measure_siblings=_entry.measure_siblings,
        open_axis_facts=_entry.open_axis_facts,
        role_axis_facts=_entry.role_axis_facts,
        served_members=_entry.served_members,
        served_plans=_entry.served_plans,
        coverage_form=_survivor.mat.coverage_form if _shares_year else None,
        units_elected=candidate_unit(state, _survivor) is not None,
        scope_decision=_decision,
    )


def _record_narrowed_out(
    state: ResolveState, answers: Sequence[tuple[ShapeDraft, Sequence[SlotBindingDraft]]]
) -> None:
    """Record each value narrowed out of a drafted set as a requirement that does not refuse, so an
    alternate states what it leaves out.
    """
    for shape, bindings in answers:
        for binding in bindings:
            if binding.property_dcid is not None and binding.narrowed_out:
                require_narrowed_out(state, binding.property_dcid, binding.narrowed_out, shape)


async def _record_unheld_values(
    state: ResolveState, answers: Sequence[tuple[ShapeDraft, Sequence[SlotBindingDraft]]]
) -> None:
    """Record each value the request's words name that one of `answers` leaves unmet, once per
    (property, value).

    A value the question does not name is the bind model's reading of the measure and records
    nothing. The requirement refuses nothing.
    """
    drafted_sets: dict[tuple[str, str], frozenset[tuple[str, str]]] = {}
    for draft in mentioned_drafts(state.bindings):
        if (prop := draft.property_dcid) is None:
            continue
        members = frozenset((prop, value) for value in draft.value_dcids)
        for value in draft.value_dcids:
            drafted_sets.setdefault((prop, value), members if draft.kind == "set" else frozenset())
    drafted = list(drafted_sets)
    bound = [
        {
            (binding.property_dcid, value)
            for binding in bindings
            if binding.kind in ("value", "set")
            for value in binding.value_dcids
        }
        for _shape, bindings in answers
    ]
    pending = [pair for pair in drafted if not all(pair in held for held in bound)]
    # Judged by the value rules first, so labels are read only for values some answer leaves unmet.
    by_value = [
        _unheld_requirement(prop, value, value, drafted_sets[prop, value])
        for prop, value in pending
    ]
    unmet_by_value = _unmet_on_some(by_value, answers, state, read_words=False)
    pending = [
        pair
        for pair, requirement in zip(pending, by_value, strict=True)
        if requirement in unmet_by_value
    ]
    if not pending:
        return
    labels = await draft_value_labels(state, [value for _prop, value in pending])
    requirements: list[Requirement] = []
    for prop in dict.fromkeys(prop for prop, _value in pending):
        values = [value for on, value in pending if on == prop]
        named = named_values(state, prop, values, labels, settled=state)
        model = tuple(value for value in values if value not in named)
        requirements += [
            _unheld_requirement(prop, value, labels[value], drafted_sets[prop, value])
            for value in values
            if value not in model
        ]
    unmet = _unmet_on_some(requirements, answers, state)
    for requirement in requirements:
        if requirement in unmet:
            state.requirements = with_requirement(state.requirements, requirement)


def _unmet_on_some(
    requirements: Sequence[Requirement],
    answers: Sequence[tuple[ShapeDraft, Sequence[SlotBindingDraft]]],
    state: ResolveState,
    *,
    read_words: bool = True,
) -> list[Requirement]:
    unmet = {
        id(requirement)
        for shape, bindings in answers
        for requirement in judge_value_requirements(
            requirements, shape, bindings, state, read_words=read_words
        )
    }
    return [requirement for requirement in requirements if id(requirement) in unmet]


def _unheld_requirement(
    prop: str, value: str, label: str, drafted_set: frozenset[tuple[str, str]]
) -> Requirement:
    return Requirement(
        term=ResolvedQualifier(
            text=label,
            named=[GraphRef(ref=value, label=label)],
            slot=None,
            disposition="unbound",
            evidence="model",
        ),
        origin="unheld",
        rule=ValueRule(values=frozenset({(prop, value)}), drafted_set=drafted_set),
        departure=unapplied_departure(label, asked=label, property_dcid=prop),
        refuses=False,
    )


async def _assemble_candidate_set(
    state: ResolveState,
    unique_specs: list[Spec],
    grounded: _GroundedCandidates,
    candidate_budget_truncated: bool,
) -> RegionResult:
    """Build a candidate response from two or more distinct survivors, each but the elected one
    stating why it is offered.
    """
    unique_specs = [
        spec.model_copy(
            update={
                "resolved": spec.resolved.model_copy(
                    update={"basis": grounded[spec.spec_id].candidate.basis}
                )
            }
        )
        for spec in unique_specs
    ]
    _offer_place_warnings(state, grounded, unique_specs)
    if not state.elected_has_data:
        elected_no_data = _elected_no_data_warning(state, unique_specs)
        state.warnings.append(elected_no_data)
    answers = [
        (grounded[spec.spec_id].candidate.shape, grounded[spec.spec_id].candidate.bindings)
        for spec in unique_specs
    ]
    _record_narrowed_out(state, answers)
    await _record_unheld_values(state, answers)
    # A requirement departs unless every survivor meets it.
    settle_candidate_set(
        state,
        [
            (grounded[spec.spec_id].candidate.shape, grounded[spec.spec_id].candidate.bindings)
            for spec in unique_specs
        ],
        served=[served_prices(spec) for spec in unique_specs],
        uncovered=[grounded[spec.spec_id].candidate.uncovered for spec in unique_specs],
    )
    # The identity already includes the unit binding, and the warnings were merged earlier.
    unique_specs = [
        s if bound is None else with_unit_lexicon_version(s, bound)
        for s in unique_specs
        for bound in [candidate_unit_bound(state, grounded[s.spec_id].candidate)]
    ]
    # Deduplicate before option probes, so only survivors incur those reads.
    unique_specs = list(
        await asyncio.gather(
            *(_attach_candidate_slot_options(state, grounded, s) for s in unique_specs)
        )
    )
    _candidate_specs = (
        unique_specs
        if answer_profile.current().unshown_left_out
        else await _attach_candidate_facet_options(state, grounded, unique_specs)
    )
    for spec in _candidate_specs:
        note_denominator_unverified(
            state, grounded[spec.spec_id].candidate.shape, spec_id=spec.spec_id
        )
    state.warnings.extend(
        omitted
        for spec in _candidate_specs
        if (omitted := _unit_omitted_warning(grounded, spec.spec_id)) is not None
    )
    _family = [
        *state.family_total_absent_departures(_candidate_specs),
        *grounded.stale_trailing_departures(_candidate_specs),
    ]
    return RegionResult(
        variable_text=state.variable,
        status="candidates",
        specs=tuple(_candidate_specs),
        no_data_reason=None,
        warnings=(
            *state.warnings,
            *(warning for warning, _fact in _family),
            *_decision_warnings(state.warnings, grounded, _candidate_specs),
            *(
                warning
                for spec in _candidate_specs
                for warning in whole_totals_as_read(
                    spec, grounded[spec.spec_id].minted, coverage=state.coverage.index
                )
            ),
        ),
        departure_facts={**state.departure_facts, **raised_facts(_family)},
        timing_by_step=dict(state.timing),
        llm_usage=state.var_usage,
        candidate_budget_truncated=candidate_budget_truncated,
        answered_roles=grounded[_candidate_specs[0].spec_id].answered_roles,
        candidate_answered_roles=tuple(
            grounded[spec.spec_id].answered_roles for spec in _candidate_specs
        ),
    )


def _shown(
    state: ResolveState, grounded: _GroundedCandidates, spec: Spec
) -> tuple[MintedComposite, ...]:
    """Record `spec`, a refusal's flagged or alternate match, as the reading its read elected.
    Returns the composite it is minted as, for `ResolveState.no_data`'s `matched`.
    """
    state.warnings.extend(_decision_warnings(state.warnings, grounded, [spec]))
    minted = grounded[spec.spec_id].minted
    return () if minted is None else (minted,)


def _decision_warnings(
    stated: Sequence[Warning], grounded: _GroundedCandidates, specs: Sequence[Spec]
) -> list[Warning]:
    found: list[Warning] = []
    for spec in specs:
        for warning in grounded[spec.spec_id].decision.warnings:
            if warning not in stated and warning not in found:
                found.append(warning)
    return found


def _about_givers(
    state: ResolveState, specs: list[Spec], grounded: _GroundedCandidates
) -> list[Spec]:
    """`specs` read at the donors alone where one reads the elected measure and no candidate
    declares a flow role, else all, since DAC1's GNI is no answer to "GDP by donor".
    """
    role = state.givers_alone
    if role is None or any(
        spec.definition.identity.entities
        or grounded[spec.spec_id].answered_roles != ("observationAbout",)
        for spec in specs
    ):
        return specs
    giving = [spec for spec in specs if places_give(spec, role) == "all"]
    reads_the_measure = any(
        grounded[spec.spec_id].is_elected
        or answers_for_the_elected_reading(grounded[spec.spec_id].candidate.basis)
        for spec in giving
    )
    return giving if reads_the_measure else specs


async def assemble_candidates(
    state: ResolveState,
    admission: _AlternatesAdmission,
    *,
    rate_cache: RateTableCache | None,
) -> RegionResult | None:
    """Ground admitted candidates into a definite or multi-candidate result.

    Returns None when no candidate survives beside an elected shape whose data lies only outside the
    years read, which the single-shape gates answer.
    """
    candidates: list[_Candidate] = []
    if state.elected_has_data:
        candidates.append(
            _Candidate(
                state.shape_draft,
                state.bindings,
                cast(Materialised, state.mat_result),
                state.place,
                state.walked,
                state.date_request,
                reading=state.reading,
            )
        )
    uncovered = await judge_answer_coverage(
        state, [(cand.shape, cand.bindings, cand.mat) for cand in admission.admitted]
    )
    candidates.extend(
        dataclasses.replace(cand, uncovered=own)
        for cand, own in zip(admission.admitted, uncovered, strict=True)
    )
    trailing = state.date_request is not None and state.date_request.trailing is not None
    if state.elected_has_data and not trailing:
        # The elected shape most often survives, so its related measures are read alongside.
        start_answer_related_read(state, cast(Materialised, state.mat_result))
    if not candidates and (
        isinstance(state.mat_result, Materialised) and state.mat_result.available_at_place is False
    ):
        # Keep the elected shape's flagged-unavailable carrier so sparse handling returns its
        # no-data response.
        candidates.append(
            _Candidate(
                state.shape_draft,
                state.bindings,
                state.mat_result,
                state.place,
                state.walked,
                state.date_request,
                reading=state.reading,
            )
        )

    # Everything raised from here belongs to the lone survivor, which failing closed restores. The
    # requirements ledger is outside the mark and stands.
    mark = state.mark_answer()
    # Grounding reads the graph synchronously, so it runs off the event loop.
    grounded = await asyncio.to_thread(ground_candidates, state, candidates)
    if grounded.failed is not None:
        return failed_closed(
            state, mark, candidate=grounded.failed, refusal=grounded.failed_refusal
        )
    unique_specs = grounded.specs
    for spec in unique_specs:
        if spec.spec_id == grounded.elected_spec_id:
            state.state_reelected_reading(spec)

    _filtered = _apply_bound_unit_filter(state, unique_specs, grounded)
    if isinstance(_filtered, RegionResult):
        return _filtered
    unique_specs = _filtered

    # Filter before the fold, so a sibling that applies the value is not folded into one that
    # leaves.
    _met = _meeting_stray_values(state, unique_specs, grounded)
    _elected_left = next(
        (s for s in unique_specs if s.spec_id == grounded.elected_spec_id and s not in _met),
        None,
    )
    unique_specs = _met

    unique_specs = _fold_measure_sibling_candidates(
        unique_specs,
        {spec_id: entry.candidate.shape for spec_id, entry in grounded.entries.items()},
        {spec_id: entry.measure_partition for spec_id, entry in grounded.entries.items()},
    )
    unique_specs = _one_reading_per_series(unique_specs, grounded)

    if (
        not unique_specs
        and isinstance(state.mat_result, Materialised)
        and state.mat_result.window_gap is not None
    ):
        return None

    state.timing["answer"] = now_ms() - grounded.answer_t0

    if state.quantity_refusal is not None:
        # Filter before the twin diversion, so a twin that misses the quantity is neither served nor
        # listed.
        unique_specs = [
            s
            for s in unique_specs
            if serves_leg_quantity(state, grounded[s.spec_id].candidate.shape)
        ]
        if not unique_specs:
            return await refuse_unserved_quantity(state)
    unique_specs = _about_givers(state, unique_specs, grounded)
    unique_specs, _served_twin = _apply_twin_diversion(state, unique_specs, grounded)
    _settled = _handle_sparse_survivors(state, unique_specs, grounded, _served_twin)
    if isinstance(_settled, RegionResult):
        return _settled
    unique_specs = _settled
    if (
        len(unique_specs) == 1
        and _elected_left is not None
        and not answers_for_the_elected_reading(grounded[unique_specs[0].spec_id].candidate.basis)
    ):
        # A lone survivor reading another measure or direction does not answer by elimination, so
        # the elected reading stands and is refused on the stray value.
        unique_specs = [_elected_left]

    restate_scope_warning(state, [grounded[s.spec_id] for s in unique_specs])
    if len(unique_specs) == 1:
        _note_lone_breakdown(state, grounded, unique_specs[0])
        # A lone reading discloses each typed value absent from its shape, as a candidate set does.
        lone = grounded[unique_specs[0].spec_id].candidate
        _record_narrowed_out(state, [(lone.shape, lone.bindings)])
        await _record_unheld_values(state, [(lone.shape, lone.bindings)])
        return await _assemble_definite(state, unique_specs, grounded, rate_cache, mark=mark)
    return await _assemble_candidate_set(
        state,
        unique_specs,
        grounded,
        admission.candidate_budget_truncated or state.breakdown_truncated,
    )
