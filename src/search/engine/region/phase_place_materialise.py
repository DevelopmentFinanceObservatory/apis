"""Assign the elected shape's place sets to roles, settle them and materialise the shape."""

from __future__ import annotations

import asyncio
import dataclasses
import functools
import itertools
import logging
import threading
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Final, Literal, cast

from dfo_apis.search.binding.bind import (
    grounded_drafts,
    left_to_the_engine,
    narrows_at,
    sole_option_properties,
)
from dfo_apis.search.binding.source_code import pin_binding, unit_refusal
from dfo_apis.search.families.places.place import (
    ConsultedPresence,
    earth_countries,
    read_default_presence,
)
from dfo_apis.search.families.series.equivalent_series import CLUSTER_BY_MEMBER
from dfo_apis.search.families.series.facts import (
    read_constraints,
    read_declared_roles,
)
from dfo_apis.search.families.series.reading_coverage import ReadingCoverage, holds_in
from dfo_apis.search.families.shape import (
    ShapeDraft,
    is_role_bearing,
)
from dfo_apis.search.families.values.bound_values import (
    elected_role_class_shape,
    on_elected_ratio_class,
    shape_population_arcs,
)
from dfo_apis.search.families.values.measure_election import (
    RoleKeys,
    applies_value,
    bound_values_from_bindings,
    entity_role_keys,
    shape_part_datasets,
    shape_query,
    without_values,
)
from dfo_apis.search.families.values.slot_drafts import (
    SlotBindingDraft,
)
from dfo_apis.search.families.values.walked_members import (
    WalkedMembers,
    canonical_pin_bindings,
    sole_shared_value,
    spans_ratio_twins,
)
from dfo_apis.search.models.outcomes import (
    NoDataDenominator,
    UnitAlternative,
)
from dfo_apis.search.models.parts.envelope import (
    Warning,
)
from dfo_apis.search.models.parts.warning_codes import (
    DENOMINATOR_UNVERIFIED,
    MEMBERSHIP_UNVERIFIED,
    OBSERVATIONS_PROBE_FAILED,
    OBSERVATIONS_TIMED_OUT,
    SEAM_OFF_INFO_CODE,
    elect_candidate_no_data_reason,
)
from dfo_apis.search.models.spec.observations import (
    SpecObservations,
    omitted_observations,
)
from dfo_apis.search.models.spec.spec import (
    NearestRealSpec,
    Relaxation,
)
from dfo_apis.search.models.terms.grammar import (
    TimeWindow,
)
from dfo_apis.search.models.terms.identity import (
    IdentityCurrencyRole,
)
from dfo_apis.search.models.terms.vocab import (
    CandidateBasis,
    FacetBasis,
)
from dfo_apis.search.reading.matches.quantity import (
    NamedDenominator,
    check_denominator,
    schema_denominator_kind,
    serves_quantity,
    stated_denominator,
)
from dfo_apis.search.reading.words.unit_text import (
    BoundUnitRequest,
    UnitDefaultPolicy,
    UnitNotResolved,
    bind_unit_text,
)
from dfo_apis.search.render.facts.departure_fact import UndirectedReading
from dfo_apis.search.retrieval.clients.graph import (
    EngineGraphClient,
    force_full_facets,
    force_full_facets_var,
)
from dfo_apis.search.retrieval.clients.sdmx import EngineSdmxClient
from dfo_apis.search.retrieval.graph_reads.interpret import PinnedResolved, Recall
from dfo_apis.search.retrieval.materialise.results import (
    BoundValuesUnrealisable,
    Materialised,
    MaterialisedCandidates,
    NoDataDraft,
    UnsupportedDraft,
)
from dfo_apis.search.retrieval.materialise.role_resolve import unrealisable_bound_values
from dfo_apis.search.retrieval.materialise.standard import FacetBatch
from dfo_apis.search.retrieval.materialise.standard_members import Candidates, Narrow
from dfo_apis.search.retrieval.units.base_year import declared_base_year
from dfo_apis.search.retrieval.units.conversion_catalogue import current_conversion_catalogue
from dfo_apis.search.retrieval.units.departures import direction_inferred
from dfo_apis.search.runtime import answer_profile
from dfo_apis.search.runtime.config import SEARCH_MAX_UNIT_ALTERNATIVES, settings
from dfo_apis.search.runtime.degraded_reads import (
    LOST_READ_ERRORS,
    DegradedReads,
    attach,
    carry,
    fail_open_reads,
    note_lost_read,
    recording_degraded_reads,
)
from dfo_apis.search.runtime.errors import (
    RATE_TABLE_REFUSALS,
    READ_DEADLINE_ERRORS,
    DefaultScopeIndexSourcedError,
    EngineInfraError,
    FamilyNotResolvableError,
    GraphInfraError,
    RoleSignatureError,
    may_answer_later,
)
from dfo_apis.search.scope.sources import SourceScope
from dfo_data_tools.datacommons.graph import errors
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.indexes.binding.catalogue import unit_held_reads
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.model.types import NationalCurrency, UnitPin
from dfo_data_tools.indexes.code_index.views.members import FamilyQuery
from dfo_data_tools.materialise.facets.candidates import nominal_currency
from dfo_data_tools.platform.runtime.executor import submit_with_context
from dfo_data_tools.platform.telemetry.trace import get_trace_id
from dfo_data_tools.platform.vocabulary.roles import RoleAxis, axis_for_role
from search.engine.envelope import now_ms
from search.engine.region.alternate_guard import AlternateJudge, DerivedReading, query_pins
from search.engine.region.arcs import standard_bindings_from_arcs
from search.engine.region.availability import (
    has_data_where_asked,
    read_coverage,
    reading_key,
    series_at_places,
)
from search.engine.region.candidate_options import _elected_sibling_warning
from search.engine.region.candidates import (
    _Alternate,
    _AlternatesRead,
    _Candidate,
    _materialise_alt_shapes,
    _served_alternate,
    alternate_representative,
    walk_alternate,
)
from search.engine.region.coverage_series import requested_window
from search.engine.region.currency_pair import keys_by_currency_pair
from search.engine.region.decisions import (
    PlaceSetNotAdmittedError,
    PlaceSetRefusedError,
    PlaceSetTooLargeError,
)
from search.engine.region.facets import CurrencyHold, cluster_currency
from search.engine.region.grounding import (
    SuggestionRead,
    _suggest_nearest_real,
    membership_unverified_warning,
    memoised_labels,
)
from search.engine.region.materialise_step import (
    NoDataMaterialise,
    UnsupportedMaterialise,
    interpret_materialised,
    run_materialise,
)
from search.engine.region.observations.dispatch import _attach_observations
from search.engine.region.observations.entities import _observation_entities
from search.engine.region.observations.fetch import _build_observations
from search.engine.region.observations.party_totals import suggestion_party_totals
from search.engine.region.phase_election import (
    NAMED_PROVENANCE,
    BindingProvenance,
    SettledShape,
    _phase_settle,
    _settle_served_dataset,
    binding_provenance,
    narrowed_to_breakdown,
    require_narrowed_out,
    sampled_claims,
    settle_shape,
    without_sampled_claims,
)
from search.engine.region.phase_intake import not_admitted_entity
from search.engine.region.phase_rank_bind import _query_records, elect_reply
from search.engine.region.phase_shared import (
    _elected_flagged_match,
    _role_incompatible_no_data,
    _role_not_resolved_no_data,
    _unsupported,
    bind_unit_request,
)
from search.engine.region.place_context import (
    PlaceContext,
    UnsettledPlace,
    cannot_take_default_scope,
    default_scope_stat_vars,
    install_place_warnings,
    settle_place,
    settle_sets,
    settled_shape,
    stamp_offered_place_warnings,
    subject_as_destination,
    takes_default_scope,
    with_where,
)
from search.engine.region.place_roles import (
    PlaceAssignment,
    PlacedRoles,
    PlaceRoleRefusal,
    bind_alternate_place_roles,
    bind_place_roles,
    bound_after_election,
    direction_assignments,
    first_spellings,
    holds_whole_total,
    names_a_place,
    placed_roles,
    request_named_groups,
    undirected_place_name,
    whole_total_candidates,
)
from search.engine.region.reading import ElectedReads, ElectionFacts, ReadBinding, ReadingDecision
from search.engine.region.refs import provenance_labels
from search.engine.region.related_read import cancel_related_reads
from search.engine.region.requirements import record_reading, settle_answer, stray_values
from search.engine.region.result import (
    RegionResult,
    source_code_refusal_result,
)
from search.engine.region.state import (
    AlternateUnevaluatedReason,
    CountriesListings,
    ResolveState,
    for_shape,
    named_members,
    presence_covering,
    taker_stat_vars,
)
from search.engine.region.status_rule import (
    Alternative,
    MenuReading,
    OpenAxes,
    StatusPlan,
    open_axes,
    plan_status,
    shares_role_class,
)
from search.engine.region.unrealisable import unbind_unrealisable
from search.engine.region.value_labels import held_value_labels, named_values

logger = logging.getLogger(__name__)

_ALTERNATES_WORKERS: Final[int] = 8
"""A read that finds every thread busy is not made, so none queues or takes a default executor
worker.
"""

_ALTERNATES_POOL: Final = ThreadPoolExecutor(
    max_workers=_ALTERNATES_WORKERS, thread_name_prefix="alternates-reads"
)
_ALTERNATES_SLOTS: Final = threading.BoundedSemaphore(_ALTERNATES_WORKERS)

# Sized for about 14 query parts walking at once with none queued.
_WALK_WORKERS: Final[int] = 16
"""Threads for the member walks of alternates and siblings. Admission waits for a queued walk."""

_WALK_POOL: Final = ThreadPoolExecutor(
    max_workers=_WALK_WORKERS, thread_name_prefix="alternate-walks"
)


def _note_named_places(state: ResolveState) -> None:
    rcl = cast(Recall, state.rcl)

    # Role-bearing shapes bind destinations in `where` and include origins in `identity.entities`.
    if not state.pac:
        state.warnings.append(
            Warning(
                code=SEAM_OFF_INFO_CODE,
                severity="info",
                message="place_as_constraint is OFF; all entities treated as subjects.",
            )
        )

    # Pins prove existence. Graph labels supply the display text, and a place takes the text of its
    # first spelling in the query.
    state.pinned_entity_dcids = frozenset(
        dcid
        for dcid, name in first_spellings(state.entities, state.place_sets).items()
        if isinstance(rcl.resolutions.get(name), PinnedResolved)
    )


async def _phase_place_bindings(state: ResolveState) -> RegionResult | None:
    """Assign the elected shape's places to its roles and install it before it is read.

    Alternates and re-election siblings are assigned, and the candidate budget applied, before any
    read. A default-scope presence read is the only one on this path, so it covers every shape the
    request may go on to probe.

    A role-bearing family with no member under the bindings loses a minimal set of bound values and
    is settled again, so the place context matches the bindings the answer states.
    """
    _note_named_places(state)

    bound = state.query_place_roles
    assert bound is not None, "binding repair binds the query's places"
    if bound == "role_not_resolved":
        bound = _settle_direction(state)
    elif isinstance(bound, PlaceAssignment):
        await _state_read_direction(state, bound)
    if bound == "role_incompatible":
        return await _role_incompatible_no_data(state)
    if bound == "role_not_resolved":
        return await _role_not_resolved_no_data(state)
    if bound == "no_direction_holds":
        return await _role_not_resolved_no_data(state, offer=False)
    state.elected_place_roles = bound
    await _settle_breakdown(state)
    # The role election reads the full assigned family, so it runs off the event loop. Members the
    # walk does not settle still answer, under a warning.
    role_keys = bound.role_keys

    def query_of(shape: ShapeDraft) -> FamilyQuery:
        return shape_query(
            shape,
            without_sampled_claims(state.bindings),
            role_keys.bound,
            open_role_keys=role_keys.open,
        )

    role_query = query_of(state.shape_draft)
    recalled = state.shape_draft
    try:
        resolution = await asyncio.to_thread(
            elected_role_class_shape, state.shape_draft, role_query
        )
    except (RoleSignatureError, FamilyNotResolvableError) as exc:
        return _election_refusal(state, exc)
    state.shape_draft = resolution.value
    # A shape spanning a ratio's denominator twins leaves the election on one denominator.
    role_query = query_of(state.shape_draft)
    # A walk that changes the elected shape makes the plan again.
    planned, plan = state.shape_draft, await _plan_alternates(state)
    if not names_a_place(state):
        _start_countries_listing(state, plan)
    if state.role_class_walks is not None and not resolution.authority.settled:
        try:
            resolution = await asyncio.to_thread(
                elected_role_class_shape,
                state.shape_draft,
                role_query,
                walks=state.role_class_walks,
                arcs_graph=state.graph,
                deadline=state.deadline,
            )
        except (RoleSignatureError, FamilyNotResolvableError) as exc:
            return _election_refusal(state, exc)
        state.shape_draft = resolution.value
    # Bound values that match no member together are not a failed read: one set is dropped so later
    # steps read the family of the bindings the answer states.
    relaxed = False
    while (
        resolution.no_member
        and is_role_bearing(state.shape_draft)
        and (
            unrealisable := await asyncio.to_thread(
                unrealisable_bound_values, state.shape_draft, role_query, state.bindings
            )
        )
        is not None
    ):
        state.shape_draft = recalled
        if (refused := await _unbind(state, unrealisable, role_keys)) is not None:
            return refused
        recalled = state.shape_draft
        relaxed = True
        try:
            resolution = await asyncio.to_thread(
                elected_role_class_shape,
                recalled,
                query_of(recalled),
                walks=state.role_class_walks,
                arcs_graph=state.graph,
                deadline=state.deadline,
            )
        except (RoleSignatureError, FamilyNotResolvableError) as exc:
            return _election_refusal(state, exc)
        state.shape_draft = resolution.value
        role_query = query_of(state.shape_draft)
    state.walked = resolution.walked
    _narrow_to_walked(state, role_keys)
    if refuted := _judge_sampled_claims(state, role_keys):
        if (refused := await _unbind_refuted_claims(state, refuted, role_keys)) is not None:
            return refused
        relaxed = True
    if not resolution.authority.settled:
        state.warnings.append(membership_unverified_warning())
    bound = bound_after_election(state, recalled, bound, state.shape_draft)
    if bound == "role_incompatible":
        return await _role_incompatible_no_data(state)
    if bound == "role_not_resolved":
        return await _role_not_resolved_no_data(state)
    if relaxed or state.shape_draft is not planned:
        plan = await _plan_alternates(state)
    (unsettled,) = await _place_contexts(
        state,
        [(state.shape_draft, state.bindings, bound)],
        group=[*plan.alt_indices, *state.reelection_siblings],
    )
    try:
        place = unsettled.unread()
    except PlaceSetTooLargeError as exc:
        return _too_many_places(state, exc)
    except PlaceSetNotAdmittedError as exc:
        return _not_admitted_places(state, exc)
    _install_shape(
        state, state.shape_draft, state.bindings, place, unsettled, index=state.elected_index
    )
    if place.default_scope is None:
        state.alternates_presence = _start_alternates_presence_read(state, plan)
    return None


def _election_refusal(
    state: ResolveState, exc: RoleSignatureError | FamilyNotResolvableError
) -> RegionResult:
    if isinstance(exc, RoleSignatureError):
        return state.no_data("role_signature_incompatible", llm_usage=state.var_usage)
    return state.no_data("variable_not_resolved", llm_usage=state.var_usage)


async def _state_read_direction(state: ResolveState, bound: PlaceAssignment) -> None:
    name = undirected_place_name(state)
    if state.undirected is None or name is None:
        return
    reading = state.undirected
    if any(
        state.words_of(place_set.name) == name for place_set in bound.sets.get(reading.axis, ())
    ):
        listed_by = await _listing_source(state, reading)
        state.inferred_facts.append(
            direction_inferred(name, reading.axis, read_by=reading.rule, listed_by=listed_by)
        )


async def _listing_source(state: ResolveState, reading: UndirectedReading) -> str | None:
    if not reading.listed_by:
        return None
    own = set(shape_part_datasets(state.shape_draft, get_index())).intersection(reading.listed_by)
    dataset = min(own) if own else reading.listed_by[0]
    labels = await asyncio.to_thread(
        provenance_labels, [dataset], state.graph, deadline=state.deadline
    )
    return labels.get(dataset, dataset)


def _settle_direction(
    state: ResolveState,
) -> PlaceAssignment | PlaceRoleRefusal | Literal["no_direction_holds"]:
    """The elected shape's places when one is named without a direction no rule places.

    One direction with data is served and stated; with several, the others are offered as
    `direction` candidates. All reads empty refuses `no_direction_holds`. An unknown read is not
    empty.
    """
    shape = state.shape_draft
    series = series_at_places(state)
    reads = [
        (axis, assignment, series(shape, assignment))
        for axis, assignment in direction_assignments(state, shape)
    ]
    if reads and all(read is False for *_, read in reads):
        return "no_direction_holds"
    held = [(axis, assignment) for axis, assignment, read in reads if read]
    name = undirected_place_name(state)
    if not held or name is None:
        return "role_not_resolved"
    (axis, served), *others = held
    if not others:
        state.inferred_facts.append(direction_inferred(name, axis, read_by="coverage"))
    for _axis, assignment in others:
        state.direction_rivals[len(state.capped_shapes)] = assignment
        state.capped_shapes.append(shape)
    # A claim selects no statistical variables until the walk confirms it, so the total is judged on
    # the claim-free bindings.
    held_bindings = without_sampled_claims(state.bindings)
    return next(
        (
            whole
            for whole in whole_total_candidates(state, shape, served)
            if holds_whole_total(state, shape, whole, held_bindings)
        ),
        served,
    )


async def _settle_breakdown(state: ResolveState) -> None:
    """Offer a copy of the elected shape per breakdown when its family has no total and the question
    names none, or per currency when an exchange-rate question names several.
    """
    _offer_currencies(state)
    decision = state.breakdown
    if not isinstance(decision, Candidates):
        return
    if _breakdown_unread(state.shape_draft, decision):
        copies = await asyncio.to_thread(
            elect_breakdown, state, state.shape_draft, state.bindings, decision
        )
    else:
        copies = elect_breakdown(state, state.shape_draft, state.bindings, decision)
    state.breakdown_truncated = len(copies) < len(decision.signatures)
    (elected, bindings, signature), *others = copies
    state.shape_draft = state.capped_shapes[state.elected_index] = elected
    state.bindings = bindings
    if not others:
        state.breakdown = Narrow(decision.bound | signature, lone_signature=True)
    for copy, copy_bindings, _signature in others:
        state.breakdown_rivals[len(state.capped_shapes)] = copy_bindings
        state.capped_shapes.append(copy)


def _offer_currencies(state: ResolveState) -> None:
    reading = state.currency_reading
    if reading is None or not keys_by_currency_pair(state.shape_draft):
        return
    rivals = reading.rivals(state.bindings)
    kept = rivals[: settings().max_candidates - 1]
    state.breakdown_truncated = len(kept) < len(rivals)
    for bindings in kept:
        state.breakdown_rivals[len(state.capped_shapes)] = bindings
        state.capped_shapes.append(state.shape_draft)


def elect_breakdown(
    state: ResolveState,
    shape: ShapeDraft,
    bindings: Sequence[SlotBindingDraft],
    decision: Candidates,
) -> list[tuple[ShapeDraft, list[SlotBindingDraft], frozenset[str]]]:
    """The copies of `shape` a breakdown offers, in rank order.

    Runs off the event loop when `_breakdown_unread` is non-empty, since ranking then reads
    coverage.
    """
    coverage = _breakdown_coverage(state, shape, decision)
    return breakdown_copies(
        decision, shape, bindings, coverage, requested_window(state.date_request)
    )


def breakdown_copies(
    decision: Candidates,
    shape: ShapeDraft,
    bindings: Sequence[SlotBindingDraft],
    coverage: Mapping[str, ReadingCoverage],
    window: TimeWindow | None,
) -> list[tuple[ShapeDraft, list[SlotBindingDraft], frozenset[str]]]:
    rank = _breakdown_rank(decision, shape, coverage, window)
    signatures = sorted(decision.signatures, key=rank)[: settings().max_candidates]
    return [
        (
            narrowed_to_breakdown(shape, decision.bound | signature),
            _breakdown_bindings(bindings, shape, signature),
            signature,
        )
        for signature in signatures
    ]


def _breakdown_unread(shape: ShapeDraft, decision: Candidates) -> list[str]:
    """Members whose coverage must be read to rank a cut.

    At most `region_max_members`, taken one per breakdown in turn, so a large family samples every
    breakdown.
    """
    coverage = shape.named_place_coverage or shape.member_coverage
    if (
        coverage is None
        or len(decision.members) <= settings().max_candidates
        or not shape.availability_places
    ):
        return []
    by_breakdown = [
        [sv for sv in members if sv not in coverage] for members in decision.members.values()
    ]
    return [sv for turn in itertools.zip_longest(*by_breakdown) for sv in turn if sv is not None][
        : settings().region_max_members
    ]


def _breakdown_coverage(
    state: ResolveState, shape: ShapeDraft, decision: Candidates
) -> Mapping[str, ReadingCoverage]:
    coverage = shape.named_place_coverage or shape.member_coverage
    if coverage is None:
        return {}
    unread = _breakdown_unread(shape, decision)
    if not unread:
        return coverage
    read = read_coverage(
        unread,
        graph=state.graph,
        places=sorted(shape.availability_places or ()),
        deadline=state.deadline,
        read="breakdown availability",
    )
    return {**coverage, **(read or {})}


def _breakdown_rank(
    decision: Candidates,
    shape: ShapeDraft,
    coverage: Mapping[str, ReadingCoverage],
    window: TimeWindow | None,
) -> Callable[[frozenset[str]], tuple[int, int]]:
    def rank(signature: frozenset[str]) -> tuple[int, int]:
        members = decision.members[signature]
        with_data = sum(holds_in(coverage.get(sv) or {}, window) for sv in members)
        recalled = sum(sv in shape.scored_members for sv in members)
        return -with_data, -recalled

    return rank


def _breakdown_bindings(
    bindings: Sequence[SlotBindingDraft], shape: ShapeDraft, signature: frozenset[str]
) -> list[SlotBindingDraft]:
    by_property = {b.property_dcid: b for b in bindings if b.property_dcid is not None}
    kept = [
        b
        for b in bindings
        if b.axis not in ("what", "how")
        or b.property_dcid is None
        or (b.kind == "unbound" if b.property_dcid in signature else b.kind in ("value", "set"))
    ]
    opened = [
        SlotBindingDraft(axis=slot.axis, property_dcid=slot.property_dcid, kind="unbound")
        for slot in shape.slot_keys
        if slot.property_dcid in signature
        and (
            slot.property_dcid not in by_property
            or by_property[slot.property_dcid].kind != "unbound"
        )
    ]
    return [*kept, *opened]


async def _plan_alternates(state: ResolveState) -> _AdmissionPlan:
    """Plan every alternate and start its walk. No request budget applies to the walk."""
    state.alternate_place_roles, state.unbindable_alternates = _bind_alternates(
        state,
        [
            (i, shape)
            for i, shape in enumerate(state.capped_shapes)
            if i != state.elected_index
            and i not in state.direction_rivals
            and i not in state.breakdown_rivals
        ],
    )
    state.alternate_place_roles.update(state.direction_rivals)
    if state.elected_place_roles is not None:
        state.alternate_place_roles.update(
            dict.fromkeys(state.breakdown_rivals, state.elected_place_roles)
        )
    await ready_alternate_plans(state)
    state.status_plan = await _plan_status(state)
    state.reelection_siblings = _stand_in_indices(state)
    plan = _plan_admission(state)
    _start_alternate_walks(
        state, {i: state.capped_shapes[i] for i in plan.alt_indices}, elected_has_data=True
    )
    _start_alternate_walks(state, _sibling_shapes_of(state), elected_has_data=False)
    return plan


def _open_axes(state: ResolveState) -> OpenAxes:
    frame = state.frame
    measure = frame.measure if frame is not None else None
    return open_axes(
        state.shape_draft,
        stat_type_named=measure is not None and measure.stat_type.stated_by != "default",
        form_named=bool(state.quantity_requirement.named) or state.named_denominator is not None,
        price_basis_named=state.unread_price_basis
        or (frame is not None and frame.price_basis.stated_by != "default"),
    )


async def _plan_status(state: ResolveState) -> StatusPlan:
    """Run the status rule over the alternates the guard admits, and set `state.open_measure_axes`.

    The guard runs first, so `sole` means the elected shape is the only admissible reading with
    data.
    """
    if state.declined is not None:
        return StatusPlan()
    state.open_measure_axes = _open_axes(state)
    judge = _guard_judge(state, elected_has_data=state.elected_has_data)
    bindable = sorted(
        (i, state.capped_shapes[i])
        for i in state.alternate_place_roles
        if i != state.elected_index
        and i not in state.direction_rivals
        and i not in state.breakdown_rivals
    )
    refused = judge.shape_inadmissible(bindable)
    bindable = [(i, shape) for i, shape in bindable if i not in refused]
    twins = set(judge.twin_alternates(bindable))
    nominated = set(state.bind_result.also_plausible or ())
    menu = _status_menu(state, bindable, twins, nominated) if bindable else []
    base_unmatched = state.named_denominator is not None and state.named_denominator.ref is None
    menu = _members_admitted(
        judge,
        menu,
        plan_status(
            state.shape_draft, menu, axes=state.open_measure_axes, base_unmatched=base_unmatched
        ),
    )
    plan = plan_status(
        state.shape_draft, menu, axes=state.open_measure_axes, base_unmatched=base_unmatched
    )
    if not state.direction_rivals and not state.breakdown_rivals:
        return plan
    # Other directions and breakdowns come first, since the question asks which it means.
    asked = (
        *(Alternative(index=i, basis="direction") for i in state.direction_rivals),
        *(Alternative(index=i, basis="breakdown") for i in state.breakdown_rivals),
    )
    return dataclasses.replace(plan, rivals=(*asked, *plan.rivals), sole=False)


def _status_menu(
    state: ResolveState,
    bindable: Sequence[tuple[int, ShapeDraft]],
    twins: set[int],
    nominated: set[int],
) -> list[MenuReading]:
    series = series_at_places(state)
    return [
        MenuReading(
            index=i,
            shape=shape,
            has_data=i not in state.read_empty
            and has_data_where_asked(
                state, shape, series=series, assignment=state.alternate_place_roles[i]
            ),
            nominated=i in nominated,
            registry_twin=i in twins,
        )
        for i, shape in bindable
    ]


def _members_admitted(
    judge: AlternateJudge, menu: Sequence[MenuReading], plan: StatusPlan
) -> list[MenuReading]:
    """Judge members only for readings the status plan names, and the rest only until one passes
    `StatusPlan.sole`.
    """
    named = {
        *(alternative.index for alternative in plan.rivals),
        *plan.twins,
        *plan.equivalents,
        *plan.stand_ins,
        *plan.riders,
    }
    refused = set(judge.inadmissible([(r.index, r.shape) for r in menu if r.index in named]))
    if not any(r.has_data is not False for r in menu if r.index in named - refused):
        for reading in menu:
            if reading.index in named or reading.has_data is False:
                continue
            if judge.inadmissible([(reading.index, reading.shape)]):
                refused.add(reading.index)
            else:
                break
    return [reading for reading in menu if reading.index not in refused]


def _too_many_places(state: ResolveState, exc: PlaceSetTooLargeError) -> RegionResult:
    logger.info(
        "shape %r binds %d places, over the bound of %d",
        state.shape_draft.shape_id,
        exc.count,
        exc.bound,
    )
    return state.no_data("entity_set_too_large", llm_usage=state.var_usage)


def _not_admitted_places(state: ResolveState, exc: PlaceSetNotAdmittedError) -> RegionResult:
    logger.info(
        "shape %r admits no reading of %s",
        state.shape_draft.shape_id,
        [place_set.name for place_set in exc.place_sets],
    )
    return state.no_data(
        "entity_role_not_admitted",
        role_not_admitted_entities=tuple(not_admitted_entity(s) for s in exc.place_sets),
        llm_usage=state.var_usage,
    )


def _install_shape(
    state: ResolveState,
    shape: ShapeDraft,
    bindings: list[SlotBindingDraft],
    place: PlaceContext,
    unsettled: UnsettledPlace | None = None,
    *,
    index: int,
) -> None:
    """Make `shape` the shape in play, so shape, roles, places and warnings describe one shape.

    Call before any spec is offered, since the place warnings are unstamped.
    """
    state.shape_draft = shape
    state.elected_index = index
    state.bindings = with_where(bindings, place)
    state.place = place
    state.places_bound = True
    state.unsettled_place = unsettled
    install_place_warnings(state.warnings, place, departure_facts=state.departure_facts)


def _start_countries_listing(state: ResolveState, plan: _AdmissionPlan) -> None:
    """Start listing Earth's countries beside the elected walk when a default-scope read may follow.

    A listing that serves alternates alone runs on their pool. An unused one is cancelled by
    `pipeline._cancel_queued_reads`.
    """
    started = state.countries_listings
    if not is_role_bearing(state.shape_draft):
        if started.on_loop is None:
            started.on_loop = _watched(
                asyncio.ensure_future(
                    asyncio.to_thread(earth_countries, graph=state.graph, deadline=state.deadline)
                )
            )
    elif any(
        takes_default_scope(state.capped_shapes[i], state.alternate_place_roles[i])
        for i in plan.alt_indices
    ):
        if started.on_alternates_pool is None:
            started.on_alternates_pool = _submit_alternates_read(
                earth_countries, graph=state.graph, deadline=state.deadline
            )
            if started.on_alternates_pool is None:
                return
            started.on_loop = _watched(asyncio.wrap_future(started.on_alternates_pool))
        state.alternates_listing = started.on_alternates_pool
    else:
        return
    state.countries_listing = started.on_loop


def _watched[T](listing: asyncio.Future[T]) -> asyncio.Future[T]:
    """`listing`, with its error or cancellation retrieved so an untaken listing logs nothing."""
    listing.add_done_callback(lambda task: task.cancelled() or task.exception())
    return listing


type _Taker = tuple[ShapeDraft, Sequence[SlotBindingDraft], PlaceAssignment]


def _group_stat_vars(
    state: ResolveState, group: Sequence[int], takers: Sequence[_Taker] = ()
) -> list[str]:
    return list(
        dict.fromkeys(
            [
                *(sv for taker in takers for sv in _stat_vars_of(state, taker)),
                *default_scope_stat_vars(
                    [
                        state.capped_shapes[i]
                        for i in dict.fromkeys(group)
                        if 0 <= i < len(state.capped_shapes)
                    ]
                ),
            ]
        )
    )


def _taker_key(taker: _Taker) -> tuple[int, tuple[str, ...], RoleKeys]:
    shape, bindings, roles = taker
    return id(shape), tuple(b.model_dump_json() for b in bindings), roles.role_keys


async def _read_taker_stat_vars(state: ResolveState, takers: Iterable[_Taker]) -> None:
    """Elect each taker's statistical variables off the event loop and record them.

    A large family takes about 90 ms, so readers on the event loop read `state.taker_stat_vars`.
    """
    unread = {
        _taker_key(taker): taker
        for taker in takers
        if takes_default_scope(taker[0], taker[2])
        and _taker_key(taker) not in state.taker_stat_vars
    }
    if unread:
        state.taker_stat_vars.update(
            await asyncio.to_thread(
                lambda: {
                    key: (shape, taker_stat_vars(shape, bindings, roles.role_keys))
                    for key, (shape, bindings, roles) in unread.items()
                }
            )
        )


def _stat_vars_of(state: ResolveState, taker: _Taker) -> tuple[str, ...]:
    key = _taker_key(taker)
    if key not in state.taker_stat_vars:
        shape, bindings, roles = taker
        state.taker_stat_vars[key] = (shape, taker_stat_vars(shape, bindings, roles.role_keys))
    return state.taker_stat_vars[key][1]


def _lacks_presence(
    state: ResolveState, group: Sequence[int], takers: Sequence[_Taker] = ()
) -> bool:
    known = state.default_presence
    return known is None or any(known.lacks(sv) for sv in _group_stat_vars(state, group, takers))


async def _unsettled_places(
    state: ResolveState,
    shapes: Sequence[tuple[ShapeDraft, list[SlotBindingDraft], PlaceAssignment]],
    presence: ConsultedPresence | None,
) -> list[UnsettledPlace]:
    """The places of each shape before its place sets settle, in order, asking role admission once
    per pass.
    """
    await _read_taker_stat_vars(state, shapes)
    index = get_index()
    places = [
        UnsettledPlace(
            shape,
            roles,
            index,
            stat_vars=_stat_vars_of(state, (shape, bindings, roles))
            if takes_default_scope(shape, roles)
            else (),
            presence=presence,
        )
        for shape, bindings, roles in shapes
    ]
    unasked = sorted(
        {question for place in places for question in place.admission_questions}
        - state.node_admissions.keys()
    )
    answers = await asyncio.gather(
        *[state.admission.admits(role, graph_type) for role, graph_type in unasked]
    )
    state.node_admissions.update(zip(unasked, answers, strict=True))
    admitted = frozenset(asked for asked, admits in state.node_admissions.items() if admits)
    return [dataclasses.replace(place, admitted=admitted) for place in places]


async def _place_contexts(
    state: ResolveState,
    shapes: Sequence[tuple[ShapeDraft, list[SlotBindingDraft], PlaceAssignment]],
    *,
    group: Sequence[int],
) -> list[UnsettledPlace]:
    """The places of each shape before its place sets settle, over the request's presence read.

    `group` is every capped shape that read must cover from here on.
    """
    takers = [taker for taker in shapes if takes_default_scope(taker[0], taker[2])]
    await _read_taker_stat_vars(state, takers)
    if takers and _lacks_presence(state, group, takers):
        listing, state.countries_listing = state.countries_listing, None
        if state.default_presence is None and listing is not None:
            state.default_presence = await listing
        stat_vars = _group_stat_vars(state, group, takers)
        state.default_presence = await asyncio.to_thread(
            read_default_presence,
            graph=state.graph,
            sdmx=state.sdmx,
            stat_vars=stat_vars,
            consulted=stat_vars,
            known=state.default_presence,
            deadline=state.deadline,
        )
    return await _unsettled_places(state, shapes, state.default_presence)


def _lacks_default_scope(state: ResolveState, shape: ShapeDraft) -> bool:
    return not names_a_place(state) and cannot_take_default_scope(shape)


def _bind_alternates(
    state: ResolveState, alternates: Iterable[tuple[int, ShapeDraft]]
) -> tuple[dict[int, PlaceAssignment], dict[int, str]]:
    """Assign each alternate's places, returning assignments and refusal reasons by index.

    An alternate that cannot take the default scope refuses here and leaves the offer. The same
    shape elected refuses the request.
    """
    shapes = dict(alternates)
    bound, refused = bind_alternate_place_roles(state, shapes.items())
    for index in [i for i in bound if _lacks_default_scope(state, shapes[i])]:
        del bound[index]
        refused[index] = (
            "places: the query names no place and this shape is index-sourced, so it takes "
            "no default scope"
        )
        logger.info(
            "shape %r is index-sourced and takes no default scope; dropped from the offer",
            shapes[index].shape_id,
        )
    return bound, refused


def _guard_judge(state: ResolveState, *, elected_has_data: bool) -> AlternateJudge:
    """The alternate guard's judge under this leg's pins, stored without this state to avoid a
    reference cycle.
    """
    pins = query_pins(
        state.variable,
        bindings=state.bindings,
        stray_values=stray_values(state.requirements),
        engine_authored=state.measure_elected_properties | state.defaulted_properties,
        qualifier_matches=for_shape(state.query_qualifier_matches, state.shape_draft),
        qualifier_readings=state.query_qualifier_readings,
        unread_price_basis=state.unread_price_basis,
        elected_has_data=elected_has_data,
        denominator_kinds=state.denominator_kinds,
        named_denominator=state.named_denominator,
        quantity=state.quantity_requirement,
        open_axes=state.open_measure_axes,
    )
    judge = next(
        (
            built
            for built in state.alternate_judges
            if built.elected is state.shape_draft and built.pins == pins
        ),
        None,
    )
    if judge is None:
        judge = AlternateJudge(pins, state.shape_draft, role_keys=_place_role_keys(state))
        state.alternate_judges.append(judge)
    return judge.deriving(lambda shape: _derived_reading(state, shape))


def _derived_reading(state: ResolveState, shape: ShapeDraft) -> DerivedReading | str | None:
    """The reading of a menu shape as a question electing it gives; a `str` is why its plan drops
    it.
    """
    index = next((i for i, menu in enumerate(state.capped_shapes) if menu is shape), None)
    if index is None or index == state.elected_index or index in state.breakdown_rivals:
        return None
    plan = alternate_plan(state, index)
    if isinstance(plan, Drop):
        return f"dropped: {plan.reason}"
    return DerivedReading(
        shape=plan.shape,
        bindings=tuple(plan.bindings),
        role_keys=plan.roles.role_keys,
        named=_named_properties(state.scope, plan.shape, plan.provenance),
    )


def _stray_properties(state: ResolveState) -> frozenset[str]:
    return frozenset(d.property_dcid for d in state.stray_drafts if d.property_dcid)


def _named_properties(
    scope: SourceScope | None, shape: ShapeDraft, provenance: Mapping[str, BindingProvenance]
) -> frozenset[str]:
    """Properties the question names on `shape`, plus declared defaults where the source scope names
    its dataset.
    """
    scope_named = _scope_names_dataset(scope, shape)
    return frozenset(
        prop
        for prop, source in provenance.items()
        if source in NAMED_PROVENANCE or (source == "when_open" and scope_named)
    )


def _scope_names_dataset(scope: SourceScope | None, shape: ShapeDraft) -> bool:
    if scope is None or not scope.named:
        return False
    datasets = (shape.named_dataset,) if shape.named_dataset else shape.datasets or ()
    return bool(datasets) and all(dataset in scope.allowed for dataset in datasets)


def _place_role_keys(state: ResolveState) -> Callable[[ShapeDraft], RoleKeys]:
    bound = [
        (state.capped_shapes[index], roles) for index, roles in state.alternate_place_roles.items()
    ]
    if state.elected_place_roles is not None:
        bound.append((state.shape_draft, state.elected_place_roles))
    keys = {shape.shape_id: roles.role_keys for shape, roles in bound}
    return lambda shape: keys.get(shape.shape_id, RoleKeys())


def _offered_shapes(state: ResolveState, shapes: Mapping[int, ShapeDraft]) -> dict[int, ShapeDraft]:
    """Each alternate as offered: a registry twin narrowed to its twin members, best matches first."""
    judge = _guard_judge(state, elected_has_data=False)
    return {index: judge.offered(shape) for index, shape in shapes.items()}


@dataclass(frozen=True)
class _AdmissionPlan:
    """The alternates materialised beside the shape in play, decided before any read for them."""

    inadmissible: dict[int, str]
    eligible: list[int]
    alt_indices: list[int]


def _offered(state: ResolveState) -> dict[int, CandidateBasis | None]:
    """The alternates offered beside the shape in play, in materialisation order, with each basis.

    Breakdown rivals come first, then registry twins, since the preferred twin may be served in the
    elected one's place.
    """
    plan = state.status_plan
    offered: dict[int, CandidateBasis | None] = dict.fromkeys(state.breakdown_rivals, "breakdown")
    offered.update(dict.fromkeys(plan.twins, "twin"))
    read = state.mat_result is not None
    if not read or state.elected_has_data:
        offered.update((alternative.index, alternative.basis) for alternative in plan.rivals)
    if read and not state.elected_has_data and state.sibling_candidates:
        offered.update(dict.fromkeys(state.sibling_candidates, "structural"))
    elif not read or not state.elected_has_data:
        offered.update((i, offered.get(i)) for i in plan.riders)
    return offered


def _plan_admission(state: ResolveState) -> _AdmissionPlan:
    """Apply the admission guards and candidate budget to the offered alternates, making no request."""
    chosen = state.elected_index
    budget = max(0, settings().max_candidates - 1)
    offered = _offered(state)
    bindable = [(i, state.capped_shapes[i]) for i in offered if i in state.alternate_place_roles]
    judge = _guard_judge(state, elected_has_data=state.elected_has_data)
    inadmissible = {**state.unbindable_alternates, **judge.inadmissible(bindable)}
    eligible = [
        i
        for i in offered
        if 0 <= i < len(state.capped_shapes) and i != chosen and i not in inadmissible
    ]
    alt_indices = [] if state.force_single_shape_path else eligible[:budget]
    state.offer_bases = {i: basis for i in alt_indices if (basis := offered[i]) is not None}
    return _AdmissionPlan(inadmissible=inadmissible, eligible=eligible, alt_indices=alt_indices)


@dataclass(frozen=True)
class _WalkedAlternate:
    alternate: _Alternate
    roles: PlaceAssignment

    @property
    def shape(self) -> ShapeDraft:
        return self.alternate.shape


@dataclass(frozen=True)
class _WalkPlan:
    shape: ShapeDraft
    bindings: list[SlotBindingDraft]
    roles: PlaceAssignment
    text_recognized: frozenset[str] = frozenset()
    grouped: frozenset[str] = frozenset()
    measure_elected: frozenset[str] = frozenset()
    defaulted: frozenset[str] = frozenset()
    provenance: Mapping[str, BindingProvenance] = dataclasses.field(default_factory=dict)


@dataclass(frozen=True)
class Drop:
    """Why an alternate's plan drops it. Nothing walks or counts a dropped alternate."""

    reason: str


type AlternatePlan = _WalkPlan | Drop

_WalkKey = tuple[object, ...]


def _walk_key(index: int, plan: _WalkPlan) -> _WalkKey:
    """The memo key of a walk: every request input of `walk_alternate` and every plan field its
    result includes.
    """
    role_keys = plan.roles.role_keys
    bindings = tuple(
        (
            b.axis,
            b.property_dcid,
            b.kind,
            tuple(b.value_dcids),
            b.evidence,
            b.sampled,
            tuple(b.narrowed_out),
        )
        for b in plan.bindings
    )
    return (
        index,
        tuple(plan.shape.sv_arc_facts or {}),
        plan.shape.named_dataset,
        tuple((key.axis, key.property_dcid) for key in plan.shape.slot_keys),
        tuple(sorted(role_keys.bound)),
        tuple(sorted(role_keys.open)),
        bindings,
        tuple(sorted(plan.text_recognized)),
        tuple(sorted(plan.grouped)),
        tuple(sorted(plan.measure_elected)),
        tuple(sorted(plan.defaulted)),
    )


def _alternate_settled(state: ResolveState, index: int) -> SettledShape:
    """The settled bindings of the alternate at `index`, from the election's entry state, writing
    nothing to `state`.
    """
    _settles_beside(state, index)
    memo = state.alternate_settles.get(index)
    if memo is not None:
        return memo[1]
    shape = state.capped_shapes[index]
    settled = settle_shape(
        _election_entry(state),
        shape,
        _alternate_drafts(state, shape),
        _alternate_binder(state, index),
    )
    state.alternate_settles[index] = (state.alternate_place_roles.get(index), settled)
    return settled


def _settles_beside(state: ResolveState, index: int | None = None) -> None:
    """Drop settle and plan memos made on another election's entry or under another place
    assignment.

    Neither reads the elected shape, so installing a copy of it keeps both.
    """
    if state.alternate_settles_entry is not state.pre_election:
        state.alternate_settles.clear()
        state.alternate_plans.clear()
        state.alternate_settles_entry = state.pre_election
    if index is None:
        return
    memo = state.alternate_settles.get(index)
    if memo is not None and memo[0] != state.alternate_place_roles.get(index):
        del state.alternate_settles[index]
        state.alternate_plans.pop(index, None)


def alternate_plan(state: ResolveState, index: int) -> AlternatePlan:
    """The plan of the alternate at `index`: what its walk reads, or why it drops.

    Readers are synchronous and read the plan `ready_alternate_plans` made.
    """
    _settles_beside(state, index)
    plan = state.alternate_plans.get(index)
    assert plan is not None, f"no plan made for alternate {index} (`ready_alternate_plans`)"
    return plan


async def ready_alternate_plans(state: ResolveState) -> None:
    """Make the plan of every alternate a reader can ask for, off the event loop.

    One alternate's exception drops that alternate only, so it cannot fail the part, and a lost read
    is noted.
    """
    _settles_beside(state)
    indices = [
        index
        for index in sorted(state.alternate_place_roles)
        if index != state.elected_index and index not in state.breakdown_rivals
    ]
    for index in indices:
        _settles_beside(state, index)
    indices = [index for index in indices if index not in state.alternate_plans]
    if not indices:
        return
    settled = await asyncio.to_thread(_settle_each, state, indices)
    reading: list[int] = []
    for index in indices:
        match settled[index]:
            case Drop() as dropped:
                state.alternate_plans[index] = dropped
            case True:
                reading.append(index)
            case False:
                state.alternate_plans[index] = _guarded_plan(state, index)
    plans = await asyncio.gather(
        *(asyncio.to_thread(_guarded_plan, state, index) for index in reading)
    )
    state.alternate_plans.update(zip(reading, plans, strict=True))


def _settle_each(state: ResolveState, indices: Sequence[int]) -> dict[int, bool | Drop]:
    settled: dict[int, bool | Drop] = {}
    for index in indices:
        try:
            settled[index] = _plan_reads(state, index)
        except Exception as exc:
            settled[index] = _dropped_for(state, index, exc)
    return settled


def _guarded_plan(state: ResolveState, index: int) -> AlternatePlan:
    try:
        return _alternate_plan(state, index)
    except Exception as exc:
        return _dropped_for(state, index, exc)


def _dropped_for(state: ResolveState, index: int, exc: Exception) -> Drop:
    _failed_optional_read(
        exc,
        read="alternate settle",
        failure=f"part {state.variable_index}: the alternate at menu index {index} drops: "
        "its settling or plan",
    )
    return Drop(f"its settling or plan raised {type(exc).__name__}")


def _failed_optional_read(exc: Exception, *, read: str, failure: str) -> bool:
    """Record an exception from an optional reading and return whether it lost a read.

    A lost read is noted so no cache stores an answer missing that reading. Anything else is a code
    fault, logged as an error. Cancellation does not reach here.
    """
    if isinstance(exc, LOST_READ_ERRORS):
        note_lost_read(read, exc)
        logger.warning("%s lost a read: %s: %s", failure, type(exc).__name__, exc)
        return True
    logger.error("%s raised %s", failure, type(exc).__name__, exc_info=exc)
    return False


def _plan_reads(state: ResolveState, index: int) -> bool:
    settled = _alternate_settled(state, index)
    repair = settled.repair
    if settled.refusal is not None or repair is None or repair.settled is None:
        return False
    decision = repair.settled.breakdown
    return isinstance(decision, Candidates) and bool(
        _breakdown_unread(repair.settled.shape, decision)
    )


def _alternate_plan(state: ResolveState, index: int) -> AlternatePlan:
    """`alternate_plan` from the kept settling. Blocks when a cut breakdown reads coverage."""
    settled = _alternate_settled(state, index)
    if (refusal := settled.refusal) is not None:
        return Drop(f"its settled bindings refuse ({refusal})")
    if named := _named_unheld(state, state.capped_shapes[index], settled):
        return Drop(f"it holds no value of {named} the question names")
    repair = settled.repair
    assert repair is not None and repair.settled is not None  # set wherever none refuses
    if not isinstance(repair.place_roles, PlaceAssignment):
        return Drop(f"its places do not bind ({repair.place_roles})")
    shape, bindings = repair.settled.shape, repair.settled.bindings
    if isinstance(decision := repair.settled.breakdown, Candidates):
        shape, bindings, _signature = elect_breakdown(state, shape, bindings, decision)[0]
    return _WalkPlan(
        shape,
        bindings,
        repair.place_roles,
        text_recognized=settled.reply.text_recognized_properties,
        grouped=settled.reply.grouped_properties,
        measure_elected=repair.settled.measure_forced,
        defaulted=frozenset(
            prop
            for fired in repair.fired_defaults
            if (prop := fired.entry.property_dcid) is not None
        )
        | repair.settled.shape_defaulted,
        provenance=binding_provenance(settled, stray_properties=_stray_properties(state)),
    )


def _election_entry(state: ResolveState) -> ResolveState:
    snapshot = state.pre_election
    assert snapshot is not None  # taken on entry to `phase_election._phase_settle`
    return snapshot


def _alternate_drafts(state: ResolveState, shape: ShapeDraft) -> list[SlotBindingDraft]:
    """The reply's drafts grounded on `shape`, taken before grounding on the elected shape."""
    return [draft for draft, _unheld in _held_drafts(state, shape)]


def _named_unheld(
    state: ResolveState, shape: ShapeDraft, settled: SettledShape
) -> tuple[tuple[str, str], ...]:
    """Drafted values `shape` lacks that the question names.

    Leaving such a slot open would serve every value where the elected answer refuses, so the
    alternate is dropped.
    """
    named: list[tuple[str, str]] = []
    for draft, unheld in _held_drafts(state, shape):
        prop = draft.property_dcid
        if prop is None or not unheld or draft.value_dcids:
            continue
        labels = held_value_labels(state, unheld)
        named.extend(
            (prop, value)
            for value in named_values(state, prop, unheld, labels, settled=settled.reply)
        )
    return tuple(named)


def _held_drafts(
    state: ResolveState, shape: ShapeDraft
) -> list[tuple[SlotBindingDraft, tuple[str, ...]]]:
    """Values are excluded only where sets narrow at grounding; elsewhere a missing value disproves
    nothing.
    """
    declared = {slot.property_dcid for slot in shape.slot_keys if slot.property_dcid}
    drafted = {draft.property_dcid for draft in state.reply_drafts}
    taxonomy = (shape.slot_taxonomy or {}) if narrows_at(shape) == "grounding" else {}
    held: list[tuple[SlotBindingDraft, tuple[str, ...]]] = []
    for draft in grounded_drafts(
        [
            draft
            for draft in (
                *state.reply_drafts,
                *(d for d in state.stray_drafts if d.property_dcid not in drafted),
            )
            if draft.property_dcid in declared
        ],
        shape,
    ):
        options = taxonomy.get(f"{draft.axis}:{draft.property_dcid}")
        if (
            draft.kind in ("value", "set")
            and draft.value_dcids
            and options
            and not any(applies_value(v, o) for v in draft.value_dcids for o in options)
        ):
            held.append((left_to_the_engine(draft), tuple(draft.value_dcids)))
        else:
            held.append((draft, draft.narrowed_out))
    return held


def _alternate_binder(state: ResolveState, index: int) -> Callable[[ShapeDraft], PlacedRoles]:
    """The alternate's walk, Spec and status plan must read one assignment,
    `state.alternate_place_roles`.
    """
    rival = state.direction_rivals.get(index)
    if rival is not None:
        return lambda _shape: PlacedRoles(rival)
    snapshot = _election_entry(state)
    assignment = state.alternate_place_roles.get(index)
    if assignment is None:
        return lambda shape: placed_roles(snapshot, shape)
    return lambda shape: PlacedRoles(assignment, placed_roles(snapshot, shape).region_record)


def _walk_plan(
    state: ResolveState, index: int, shape: ShapeDraft, *, elected_has_data: bool
) -> _WalkPlan | None:
    """What the walk of the alternate at `index` reads, or `None` when it has no bindings."""
    if index in state.breakdown_rivals:
        bindings = list(state.breakdown_rivals[index])
        return _WalkPlan(shape, bindings, _judged_assignment(state, index, shape, bindings))
    if _guard_judge(state, elected_has_data=False).is_twin(state.capped_shapes[index]):
        rep_sv = alternate_representative(
            shape, elected_bindings=state.bindings, elected_has_data=elected_has_data
        )
        if rep_sv is None:
            return None
        bindings = standard_bindings_from_arcs(shape=shape, rep_sv_dcid=rep_sv)
        return _WalkPlan(shape, bindings, _judged_assignment(state, index, shape, bindings))
    plan = alternate_plan(state, index)
    if isinstance(plan, Drop):
        logger.info("alternate %r dropped: %s", shape.shape_id, plan.reason)
        return None
    return plan


def _judged_assignment(
    state: ResolveState, index: int, shape: ShapeDraft, bindings: Sequence[SlotBindingDraft]
) -> PlaceAssignment:
    placed = state.alternate_place_roles[index]
    for whole in whole_total_candidates(state, state.capped_shapes[index], placed):
        served = _served_alternate(shape, whole.role_keys, bindings, scope=state.scope)
        if served is None:
            continue
        served_shape, served_bindings = served
        pinned = canonical_pin_bindings(served_shape, served_bindings, whole.role_keys)
        if holds_whole_total(state, served_shape, whole, without_sampled_claims(pinned)):
            return whole
    return placed


def _start_alternate_walks(
    state: ResolveState, shapes: Mapping[int, ShapeDraft], *, elected_has_data: bool
) -> None:
    """Queue the alternates' walks not already started. Nothing is started when
    `state.role_class_walks` is `None`.
    """
    if state.role_class_walks is None:
        return
    for index, shape in _offered_shapes(state, shapes).items():
        plan = _walk_plan(state, index, shape, elected_has_data=elected_has_data)
        if plan is None:
            continue
        key = _walk_key(index, plan)
        if key in state.alternate_walks:
            continue
        state.alternate_walks[key] = _submit_walk(state, plan)


def _walk_args(state: ResolveState, plan: _WalkPlan) -> dict:
    return {
        "shape": plan.shape,
        "role_keys": plan.roles.role_keys,
        "bindings": plan.bindings,
        "graph": state.graph,
        "deadline": state.deadline,
        "role_class_walks": state.role_class_walks,
        "scope": state.scope,
        "text_recognized": plan.text_recognized,
        "grouped": plan.grouped,
        "measure_elected": plan.measure_elected,
        "defaulted": plan.defaulted,
    }


def _submit_walk(state: ResolveState, plan: _WalkPlan) -> Future:
    return submit_with_context(_WALK_POOL, walk_alternate, **_walk_args(state, plan))


async def _walk(
    state: ResolveState, index: int, shape: ShapeDraft, *, elected_has_data: bool
) -> tuple[_Alternate, PlaceAssignment] | None:
    """Await the started walk of the alternate, or queue one, and return it with its places. `None`
    if dropped.
    """
    plan = _walk_plan(state, index, shape, elected_has_data=elected_has_data)
    if plan is None:
        return None
    if state.role_class_walks is None:
        alternate = walk_alternate(**_walk_args(state, plan))
    else:
        key = _walk_key(index, plan)
        started = state.alternate_walks.get(key)
        if started is None:
            started = state.alternate_walks[key] = _submit_walk(state, plan)
        alternate = await asyncio.wrap_future(started)
    if alternate is None:
        return None
    return _alternate_on_walked(state, index, alternate, plan), plan.roles


def _alternate_on_walked(
    state: ResolveState, index: int, alternate: _Alternate, plan: _WalkPlan
) -> _Alternate:
    recalled = state.capped_shapes[index]
    if (
        alternate.walked is None
        or index in state.breakdown_rivals
        or narrows_at(recalled) == "grounding"
    ):
        return alternate
    bindings, walked, narrowed = _narrowed_on_walked(
        recalled, alternate.shape, alternate.bindings, alternate.walked, plan.roles.role_keys
    )
    if not narrowed:
        return alternate
    return dataclasses.replace(alternate, bindings=bindings, walked=walked)


async def _walked_alternates(
    state: ResolveState, shapes: Mapping[int, ShapeDraft], *, elected_has_data: bool
) -> dict[int, _WalkedAlternate]:
    """Elect each alternate's role class, then bind the places to the shape returned, by index.

    The walk can turn a role-bearing shape subject-only or the reverse, so presence, place context
    and probe places belong to the returned shape.
    """
    await ready_alternate_plans(state)
    shapes = _offered_shapes(state, shapes)
    elected = await asyncio.gather(
        *[_walk(state, i, shape, elected_has_data=elected_has_data) for i, shape in shapes.items()]
    )
    walked: dict[int, _WalkedAlternate] = {}
    for (i, shape), placed in zip(shapes.items(), elected, strict=True):
        if placed is None:
            continue
        alternate, assignment = placed
        roles = bound_after_election(state, shape, assignment, alternate.shape)
        if isinstance(roles, PlaceAssignment) and not _lacks_default_scope(state, alternate.shape):
            walked[i] = _WalkedAlternate(alternate, roles)
    return walked


def _start_alternates_presence_read(
    state: ResolveState, plan: _AdmissionPlan
) -> Future[ConsultedPresence] | None:
    """Start the presence read a role-bearing elected shape's subject-only alternates need, else
    `None`.

    If the elected result ends the request the read is left to finish. With the pool busy, admission
    tries again.
    """
    if not any(
        takes_default_scope(state.capped_shapes[i], state.alternate_place_roles[i])
        for i in plan.alt_indices
    ):
        return None
    return _submit_alternates_presence_read(state, plan.alt_indices)


def _submit_alternates_read[T](read: Callable[..., T], /, **kwargs: object) -> Future[T] | None:
    """Submit `read(**kwargs)` to `_ALTERNATES_POOL`, or `None` when every worker is busy."""
    if not _ALTERNATES_SLOTS.acquire(blocking=False):
        return None
    try:
        future = submit_with_context(_ALTERNATES_POOL, read, **kwargs)
    except BaseException:
        _ALTERNATES_SLOTS.release()
        raise
    future.add_done_callback(lambda _: _ALTERNATES_SLOTS.release())
    return future


def _presence_after_listing(
    *,
    listing: Future[ConsultedPresence] | None,
    graph: EngineGraphClient,
    sdmx: EngineSdmxClient,
    stat_vars: list[str],
    known: ConsultedPresence | None,
    deadline: float | None,
) -> ConsultedPresence:
    """`listing` runs on another worker of the pool, so waiting for it cannot deadlock."""
    if known is None and listing is not None:
        known = listing.result()
    return read_default_presence(
        graph=graph,
        sdmx=sdmx,
        stat_vars=stat_vars,
        consulted=stat_vars,
        known=known,
        deadline=deadline,
    )


def _submit_alternates_presence_read(
    state: ResolveState, group: Sequence[int], takers: Sequence[_Taker] = ()
) -> Future[ConsultedPresence] | None:
    """Submit the presence read for `takers` and `group` on the alternates' pool, or `None` when it
    is busy.
    """
    return _submit_alternates_read(
        _presence_after_listing,
        listing=state.alternates_listing,
        graph=state.graph,
        sdmx=state.sdmx,
        stat_vars=_group_stat_vars(state, group, takers),
        known=state.default_presence,
        deadline=state.deadline,
    )


def merge_presence(state: ResolveState, presence: ConsultedPresence | None) -> None:
    """Merge into the current presence, so a read made since keeps what it added."""
    if presence is None:
        return
    known = state.default_presence
    state.default_presence = presence if known is None else known.merged(presence)


async def _await_alternates_presence(
    state: ResolveState, read: Future[ConsultedPresence]
) -> AlternateUnevaluatedReason | None:
    """Merge `read` into the request's presence, or return why it did not complete. A failure leaves
    the elected answer standing.
    """
    try:
        merge_presence(state, await asyncio.wrap_future(read))
    except READ_DEADLINE_ERRORS:
        state.alternates_may_answer_later = True
        return "timed_out"
    except (
        GraphInfraError,
        errors.GraphReadError,
        errors.GraphCapExceededError,
    ) as exc:
        state.alternates_may_answer_later = may_answer_later(exc)
        return "upstream_error"
    return None


async def _read_alternates_presence(
    state: ResolveState,
    shapes: Mapping[int, _Taker],
    *,
    group: Sequence[int],
) -> dict[int, AlternateUnevaluatedReason]:
    """Read the presence the alternates need, returning those left without it and why.

    The read is optional, and one failure stops further optional presence reads in the pass.
    """
    takers = {i: taker for i, taker in shapes.items() if takes_default_scope(taker[0], taker[2])}
    if not takers:
        return {}
    await _read_taker_stat_vars(state, takers.values())
    others = [i for i in group if i not in shapes]
    reason = state.alternates_presence_failure
    started, state.alternates_presence = state.alternates_presence, None
    if reason is None and started is not None:
        reason = await _await_alternates_presence(state, started)
    if reason is None:
        if not _lacks_presence(state, others, list(takers.values())):
            return {}
        read = _submit_alternates_presence_read(state, others, list(takers.values()))
        if read is None:
            reason = "no_capacity"
            state.alternates_may_answer_later = True
        else:
            reason = await _await_alternates_presence(state, read)
            if reason is None:
                return {}
    state.alternates_presence_failure = reason
    unread = dict.fromkeys(
        (i for i, taker in takers.items() if _lacks_presence(state, [], [taker])), reason
    )
    if unread:
        state.unevaluated_alternates.update(unread)
        logger.warning(
            "the alternates presence read did not complete (%s); shapes %r are left "
            "unevaluated; trace_id=%s",
            reason,
            [state.capped_shapes[i].shape_id for i in unread],
            get_trace_id(),
        )
    return unread


def unit_alternatives(refusal: UnitNotResolved) -> tuple[UnitAlternative, ...]:
    return tuple(
        UnitAlternative(currency=a.currency, label=a.label)
        for a in refusal.alternatives[:SEARCH_MAX_UNIT_ALTERNATIVES]
    )


# Completes a constant-price phrase under a code pin without reading the conversion tables. The
# result is refused anyway.
_PINNED_PART_BASE_YEAR = 2000


async def _phase_facet_requests(state: ResolveState) -> RegionResult | None:
    """Bind parsed-door unit text, or return its refusal. Text naming a unit other than a code pin's
    refuses.
    """
    pin = state.source_code.unit if state.source_code is not None else None
    # Off the event loop because a process's first base-year read goes to the graph.
    if state.unit_text is not None:
        graph, deadline = state.graph, state.deadline
        policy = UnitDefaultPolicy(
            currency=settings().unit_default_currency,
            base_year=(
                (lambda: _PINNED_PART_BASE_YEAR)
                if pin is not None
                else (lambda: declared_base_year(graph, deadline=deadline))
            ),
        )
        bound_roles = frozenset(role for _, role in state.place.roles.roles)
        unit_outcome = await asyncio.to_thread(
            bind_unit_text, state.unit_text, policy=policy, bound_roles=bound_roles
        )
        if unit_outcome.code == "unit_not_resolved":
            return state.no_data(
                "unit_not_resolved",
                llm_usage=state.var_usage,
                unit_alternatives=unit_alternatives(unit_outcome),
            )
        if unit_outcome.code == "unit_request_unsupported":
            return _unsupported(
                state,
                unit_outcome.code,
                pointer="/identity/facets/unit",
                detail=unit_outcome.message,
                llm_usage=state.var_usage,
            )
        if state.source_code is not None and pin is not None:
            if not _states_pin(unit_outcome, pin, places=state.place.roles.where_dcids):
                return source_code_refusal_result(
                    state.variable,
                    unit_refusal(state.source_code, index=get_index()),
                    timing_by_step=state.timing,
                    warnings=tuple(state.warnings),
                    llm_usage=state.var_usage,
                )
        else:
            bind_unit_request(state, unit_outcome)
    if pin is not None:
        _bind_code_unit(state, pin)

    _bound_unit_outcome = state.bound_unit_outcome

    _bound_facet_axes: dict[str, FacetBasis] = (
        {"unit": "bound"} if _bound_unit_outcome is not None or state.code_unit is not None else {}
    )
    state.bound_facet_axes = _bound_facet_axes
    return None


def _states_pin(outcome: BoundUnitRequest, pin: UnitPin, *, places: Sequence[str]) -> bool:
    """Whether the unit text names only what the code pin names. Units filled by default conflict
    with no pin.

    Raises a retryable `EngineInfraError` with no conversion catalogue loaded.
    """
    if outcome.prices != "current":
        return False
    if outcome.request_basis.get("currency") != "bound":
        return True
    currency = outcome.currency
    if isinstance(pin, NationalCurrency):
        if isinstance(currency, IdentityCurrencyRole):
            return currency.role == pin.role
        return _national_currency_of_each(currency, places)
    if isinstance(currency, IdentityCurrencyRole):
        return _national_currency_of_each(nominal_currency(pin), places)
    return currency == nominal_currency(pin)


def _national_currency_of_each(currency: str | None, places: Sequence[str]) -> bool:
    """Raises a retryable `EngineInfraError` with no catalogue loaded."""
    if currency is None or not places:
        return False
    catalogue = current_conversion_catalogue()
    if catalogue is None:
        raise EngineInfraError(
            "no conversion catalogue is loaded, so each place's national currency is unread"
        )
    own = catalogue.national_currencies
    return all(own.get(place) == currency for place in places)


def _bind_code_unit(state: ResolveState, pin: UnitPin) -> None:
    state.code_unit = pin_binding(pin)


type _MaterialiseOutcome = Materialised | NoDataDraft | MaterialisedCandidates | UnsupportedDraft


@dataclass(frozen=True)
class _ElectedRead:
    """The elected shape's read: its place context, its outcome and any provider reading."""

    place: PlaceContext
    outcome: _MaterialiseOutcome
    reading: ReadingDecision | None
    cluster_currency: str | None = None


def _cluster_hold(
    state: ResolveState, shape: ShapeDraft, target: PlaceContext | UnsettledPlace
) -> CurrencyHold | None:
    """Hold every read to one currency when a twin cluster is reported in several."""
    if (
        state.unit_request is not None
        or state.unit_facet_filter is not None
        or state.code_unit is not None
        or is_role_bearing(shape)
        or not shape.sv_arc_facts
        or not isinstance(target, PlaceContext)
        or target.mode != "bound"
        or not target.roles.where_dcids
    ):
        return None
    stat_vars = list(shape.sv_arc_facts)
    clusters = {CLUSTER_BY_MEMBER.get(dcid) for dcid in stat_vars}
    cluster = clusters.pop() if len(clusters) == 1 else None
    if cluster is None or cluster.currency is None:
        return None
    probe = state.graph.observation_facets_batch(
        stat_vars, list(target.roles.where_dcids), deadline=state.deadline
    )
    facets_by_sv = {
        sv: [facet for facets in by_place.values() for facet in facets]
        for sv, by_place in probe.items()
    }
    currency = cluster_currency(stat_vars, facets_by_sv)
    return None if currency is None else CurrencyHold(currency, frozenset(cluster.members))


def _materialise_task(state: ResolveState) -> asyncio.Task[_ElectedRead]:
    """Start the elected shape's read off-thread."""
    unsettled = state.unsettled_place
    target = unsettled if unsettled is not None and not unsettled.decided else state.place
    read = functools.partial(
        _elected_read,
        state,
        state.shape_draft,
        list(state.bindings),
        target,
        presence=state.default_presence,
    )
    # Match the observation fetch's `needs_dates=True` cache key when a preview is on. The scope
    # applies to this task only.
    with force_full_facets(state.include_observations):
        return asyncio.create_task(asyncio.to_thread(read))


def _elected_read(
    state: ResolveState,
    shape: ShapeDraft,
    bindings: Sequence[SlotBindingDraft],
    target: PlaceContext | UnsettledPlace,
    *,
    presence: ConsultedPresence | None,
) -> _ElectedRead:
    """The elected shape's read, on a worker thread. The provider reading is elected first, so a
    composite is read once.
    """

    def read(
        read_at: PlaceContext, facet_batch: FacetBatch | None, read_binding: ReadBinding
    ) -> _MaterialiseOutcome:
        return run_materialise(
            shape,
            with_where(bindings, read_at),
            read_binding.entities(shape, read_at),
            identity_version=state.identity_version,
            graph=state.graph,
            sdmx=state.sdmx,
            date_request=state.date_request,
            deadline=state.deadline,
            place_dcids=read_at.probe_places,
            default_presence=read_at.presence_for(presence),
            open_axes=read_at.roles.open_axes,
            coverage=state.coverage,
            facet_batch=facet_batch,
            within=read_binding.within,
        )

    reads = ElectedReads(
        shape,
        bindings,
        date_request=state.date_request,
        selection=state.scope_selection,
        facts=ElectionFacts(
            identity_version=state.identity_version,
            coverage=state.coverage,
            operations=state.operations,
            excluded=state.excluded_sources,
        ),
        read=read,
    )
    hold = _cluster_hold(state, shape, target)
    with unit_held_reads(hold):
        place, outcome = settle_sets(target, reads)
    return _ElectedRead(
        place=place,
        outcome=outcome,
        reading=reads.settled(place),
        cluster_currency=None if hold is None else hold.currency,
    )


class _RelaxedPartRefused(Exception):
    """No table serves the part under the bindings an unbinding leaves. `result` is the refusal."""

    def __init__(self, result: RegionResult) -> None:
        super().__init__(result.no_data_reason)
        self.result = result


async def _unbind(
    state: ResolveState, unrealisable: BoundValuesUnrealisable, role_keys: RoleKeys
) -> RegionResult | None:
    """Unbind unrealisable values and settle the served dataset again, returning a refusal if no
    table serves it.
    """
    unbind_unrealisable(state, unrealisable)
    return await _resettle_unbound_part(state, role_keys)


def _narrow_to_walked(state: ResolveState, role_keys: RoleKeys) -> None:
    """Narrow the elected bindings on the walked family, recording removed values as requirements
    that do not refuse.
    """
    recalled = state.capped_shapes[state.elected_index]
    if state.walked is None or narrows_at(recalled) == "grounding":
        return
    bindings, walked, narrowed = _narrowed_on_walked(
        recalled, state.shape_draft, state.bindings, state.walked, role_keys
    )
    state.bindings, state.walked = bindings, walked
    for prop, values in narrowed.items():
        require_narrowed_out(state, prop, values, recalled)


def _narrowed_on_walked(
    recalled: ShapeDraft,
    walked_shape: ShapeDraft,
    bindings: Sequence[SlotBindingDraft],
    walked: WalkedMembers,
    role_keys: RoleKeys,
) -> tuple[list[SlotBindingDraft], WalkedMembers, dict[str, tuple[str, ...]]]:
    """Narrow multi-value sets to the walked family on shapes that narrow on the walk."""
    taxonomy = recalled.slot_taxonomy or {}
    constraints = [read_constraints(arcs) for arcs in (walked_shape.sv_arc_facts or {}).values()]
    narrowed: dict[str, tuple[str, ...]] = {}
    kept: list[SlotBindingDraft] = []
    for binding in bindings:
        prop = binding.property_dcid
        if (
            binding.kind in ("value", "set")
            and len(binding.value_dcids) > 1
            and prop is not None
            and taxonomy.get(f"{binding.axis}:{prop}")
        ):
            held_values = {c[prop] for c in constraints if prop in c}
            held = [v for v in binding.value_dcids if any(applies_value(v, h) for h in held_values)]
            if held and len(held) < len(binding.value_dcids):
                narrowed[prop] = tuple(v for v in binding.value_dcids if v not in held)
                binding = binding.model_copy(
                    update={
                        "kind": "set" if len(held) > 1 else "value",
                        "value_dcids": held,
                        "narrowed_out": narrowed[prop],
                    }
                )
        kept.append(binding)
    if not narrowed:
        return list(bindings), walked, narrowed
    bound_query = shape_query(
        walked_shape, without_sampled_claims(kept), role_keys.bound, open_role_keys=role_keys.open
    )
    for prop in narrowed:
        walked = walked.binding(prop, bound_query.slots[prop])
    return kept, walked, narrowed


def _judge_sampled_claims(state: ResolveState, role_keys: RoleKeys) -> frozenset[str]:
    """Sampled claims the walked family refutes. A claim is confirmed only when every member asserts
    its value.
    """
    claims = sampled_claims(state.bindings)
    if not claims or state.walked is None:
        return frozenset()
    constraints = [
        read_constraints(arcs) for arcs in (state.shape_draft.sv_arc_facts or {}).values()
    ]
    confirmed = {
        prop for prop, value in claims.items() if sole_shared_value(constraints, prop) == value
    }
    refuted = frozenset(claims.keys() - confirmed)
    if not confirmed:
        return refuted
    state.bindings = [
        b.model_copy(update={"sampled": False}) if b.property_dcid in confirmed else b
        for b in state.bindings
    ]
    bound_query = shape_query(
        state.shape_draft,
        without_values(state.bindings, refuted),
        role_keys.bound,
        open_role_keys=role_keys.open,
    )
    for prop in confirmed:
        state.walked = state.walked.binding(prop, bound_query.slots[prop])
    return refuted


async def _unbind_refuted_claims(
    state: ResolveState, refuted: frozenset[str], role_keys: RoleKeys
) -> RegionResult | None:
    """Unbind refuted sampled claims. The question never named them, so no departure is recorded."""
    state.bindings = without_values(state.bindings, refuted)
    state.forget_bound(refuted)
    return await _resettle_unbound_part(state, role_keys)


async def _resettle_unbound_part(state: ResolveState, role_keys: RoleKeys) -> RegionResult | None:
    """Settle the served dataset after an unbinding, returning the refusal when no table serves the
    part.
    """
    if (refused := await _settle_served_dataset(state, role_keys)) is not None:
        return refused
    record_reading(state, _query_records(state))
    return None


async def _run_materialise_task(state: ResolveState) -> _MaterialiseOutcome:
    """Run materialisation off-thread and install the settled place context.

    Values that together match no member are unbound until the bindings can be read. Raises
    `PlaceSetTooLargeError` or `_RelaxedPartRefused`.
    """
    t0 = now_ms()
    materialise_task = _materialise_task(state)
    try:
        elected = await materialise_task
        place, mat_result = elected.place, elected.outcome
        while isinstance(mat_result, BoundValuesUnrealisable):
            refused = await _unbind(
                state,
                mat_result,
                entity_role_keys(
                    state.place.roles.resolved_entities, open_axes=state.place.roles.open_axes
                ),
            )
            if refused is not None:
                raise _RelaxedPartRefused(refused)
            await _cover_unbound(state)
            materialise_task = _materialise_task(state)
            elected = await materialise_task
            place, mat_result = elected.place, elected.outcome
        if place != state.place:
            _install_shape(
                state,
                state.shape_draft,
                state.bindings,
                place,
                state.unsettled_place,
                index=state.elected_index,
            )
        state.mat_result = mat_result
        state.reading = elected.reading
        state.cluster_currency = elected.cluster_currency
    finally:
        if not materialise_task.done():
            materialise_task.cancel()
            await asyncio.gather(materialise_task, return_exceptions=True)
    state.timing["materialise"] = now_ms() - t0
    return mat_result


async def _cover_unbound(state: ResolveState) -> None:
    """Extend the presence read off-thread, since unbinding can widen a catalogue family past what
    it covered.
    """
    presence = state.default_presence
    if presence is None or state.place.default_scope is None:
        return
    role_keys = entity_role_keys(
        state.place.roles.resolved_entities, open_axes=state.place.roles.open_axes
    )
    state.default_presence = await asyncio.to_thread(
        presence_covering,
        presence,
        state.shape_draft,
        state.bindings,
        role_keys,
        graph=state.graph,
        sdmx=state.sdmx,
        deadline=state.deadline,
    )


def _members_holding_bound_values(
    shape: ShapeDraft, bound_values: Mapping[str, list[str]]
) -> dict[str, dict]:
    """Members of `shape` asserting every bound property at a bound value. No bound value admits
    all.
    """
    return {
        sv: arcs
        for sv, arcs in shape_population_arcs(shape).items()
        if all(read_constraints(arcs).get(prop) in values for prop, values in bound_values.items())
    }


def _stand_in_members(shape: ShapeDraft, bindings: Sequence[SlotBindingDraft]) -> dict[str, dict]:
    """Stand-in members keeping the named bindings and no other value of an unnamed one.

    An unnamed binding only describes the elected family, so a member silent on its property still
    counts.
    """
    unnamed = sole_option_properties(bindings)
    asked = bound_values_from_bindings([b for b in bindings if b.property_dcid not in unnamed])
    sole = bound_values_from_bindings([b for b in bindings if b.property_dcid in unnamed])
    return {
        sv: arcs
        for sv, arcs in _members_holding_bound_values(shape, asked).items()
        if all(read_constraints(arcs).get(prop) in (None, *values) for prop, values in sole.items())
    }


def _stand_in_indices(state: ResolveState) -> list[int]:
    """Capped-shape indices of the stand-ins for an elected shape with no data, in the order tried.

    None when the elected shape has a registry twin, since the twin diversion answers. Known before
    any read.
    """
    plan = state.status_plan
    if plan.twins:
        return []
    indices = [
        *plan.equivalents,
        *(i for i in plan.stand_ins if _stand_in_members(state.capped_shapes[i], state.bindings)),
    ]
    if indices:
        inadmissible = _guard_judge(state, elected_has_data=False).inadmissible(
            [(i, state.capped_shapes[i]) for i in indices]
        )
        indices = [i for i in indices if i not in inadmissible]
    return indices[: max(0, settings().max_candidates - 1)]


def _sibling_shapes_of(state: ResolveState) -> dict[int, ShapeDraft]:
    """Each re-election sibling whole as recalled, on the ratio class its query elects.

    One whose roles cannot choose between a ratio and its twin is left out, as its walk would drop
    it.
    """
    bindings = without_sampled_claims(state.bindings)
    siblings: dict[int, ShapeDraft] = {}
    for i in state.reelection_siblings:
        shape = state.capped_shapes[i]
        if spans_ratio_twins(shape):
            role_keys = state.alternate_place_roles[i].role_keys
            query = shape_query(shape, bindings, role_keys.bound, open_role_keys=role_keys.open)
            try:
                shape = on_elected_ratio_class(shape, query)
            except RoleSignatureError:
                continue
        siblings[i] = shape
    return siblings


async def _reelect_zero_observation_sibling(
    state: ResolveState, mat_result: Materialised
) -> _MaterialiseOutcome:
    """Try the stand-ins when the elected shape has no observations at its places.

    The first equivalent reading with data wins. A winner is elected afresh on a fork, and a failed
    replay leaves the no-data result standing.
    """
    _sibling_shapes = _sibling_shapes_of(state)
    _walked = await _walked_alternates(state, _sibling_shapes, elected_has_data=False)
    equivalents = frozenset(state.status_plan.equivalents)
    _walked = {
        i: walked
        for i, walked in _walked.items()
        if i in equivalents or shares_role_class(state.shape_draft, walked.shape)
    }
    places = await _place_contexts(
        state,
        [(walked.shape, walked.alternate.bindings, walked.roles) for walked in _walked.values()],
        group=[],
    )
    # Siblings sharing probe places share one call, so one facet prewarm covers them.
    by_scope: dict[tuple[str, ...] | None, list[tuple[int, _Alternate, UnsettledPlace]]] = {}
    for (i, walked), place in zip(_walked.items(), places, strict=True):
        try:
            # Grouping decides nothing, and the stand-in's own read consults these scopes again.
            with recording_degraded_reads(detached=True):
                scope = place.unread().probe_dcids
        except PlaceSetRefusedError:
            continue
        by_scope.setdefault(scope, []).append((i, walked.alternate, place))
    facet_reads = _FacetReads(state.graph)
    # Read facets with the date need of the elected shape's read, so the replay is served what the
    # probe read.
    with force_full_facets(state.include_observations):
        probes = [
            asyncio.ensure_future(
                asyncio.to_thread(
                    _materialise_alt_shapes,
                    [alternate for _, alternate, _ in members],
                    identity_version=state.identity_version,
                    places=[place for _, _, place in members],
                    presence=state.default_presence,
                    named_place_dcids=state.standard_place_dcids,
                    graph=cast(EngineGraphClient, facet_reads),
                    sdmx=state.sdmx,
                    date_request=state.date_request,
                    deadline=state.deadline,
                    coverage=state.coverage,
                    selection=state.scope_selection,
                    operations=state.operations,
                    excluded=state.excluded_sources,
                )
            )
            for members in by_scope.values()
        ]
    _scope_results: list[_AlternatesRead] = await asyncio.gather(*probes)
    readings = dict(
        sorted(
            (i, record)
            for members, _scope_read in zip(by_scope.values(), _scope_results, strict=True)
            for (i, _, _), record in zip(members, _scope_read.consulted, strict=True)
        )
    )
    # The role election can replace a sibling's shape, so results map back by group key.
    _index_by_group = {
        reading_key(walked.shape, walked.alternate.bindings): i for i, walked in _walked.items()
    }
    # An over-cap sibling is unevaluated, not disproven, so the elected no-data result stands and no
    # cap refusal surfaces.
    if any(_scope_read.blocking is not None for _scope_read in _scope_results):
        _carry_readings(readings, compared=())
        return mat_result
    _with_data = {
        _index_by_group[reading_key(cand.shape, cand.bindings)]: cand
        for _scope_read in _scope_results
        for cand in _scope_read.candidates
    }
    # The first equivalent with data answers, in menu order; else a lone qualifier sibling answers
    # and several are offered.
    _winner: _Candidate | None = None
    compared: list[int] = []
    for i in readings:
        if i in equivalents:
            compared.append(i)
            if (_winner := _with_data.get(i)) is not None:
                break
    if _winner is None:
        compared = list(readings)
        if len(_with_data) == 1:
            [_winner] = _with_data.values()
    _carry_readings(readings, compared=compared)
    if not _with_data:
        return mat_result
    if _winner is not None:
        no_data_label = state.shape_draft.label
        index = _index_by_group[reading_key(_winner.shape, _winner.bindings)]
        replayed = await _replayed_election(
            state,
            index,
            facet_reads=facet_reads.served(),
            read_empty=_read_empty(state, readings, with_data=_with_data.keys()),
        )
        if isinstance(replayed, _ReplayLostRead):
            return mat_result
        if isinstance(replayed, str):
            logger.error(
                "part %d: the stand-in at menu index %d read data on its probe, but its "
                "election %s; the elected shape's no-data result stands",
                state.variable_index,
                index,
                replayed,
            )
            return mat_result
        state.adopt(replayed)
        state.reelection_warning = _elected_sibling_warning(
            no_data=[no_data_label], elected=[state.shape_draft.label]
        )
        state.warnings.append(state.reelection_warning)
        assert state.mat_result is not None  # `_replayed_election` returns a fork that read
        return state.mat_result
    state.sibling_candidates = dict(sorted(_with_data.items()))
    return mat_result


def _read_empty(
    state: ResolveState, readings: Mapping[int, DegradedReads], *, with_data: Iterable[int]
) -> frozenset[int]:
    """The elected shape and each stand-in whose probe completed with no data. A lost or cut read
    confirms no absence.
    """
    with_data = frozenset(with_data)
    return frozenset(
        {
            state.elected_index,
            *(
                i
                for i, record in readings.items()
                if i not in with_data and not (record.reads or record.cut)
            ),
        }
    )


_REPLAY_REFUSALS: Final = (
    DefaultScopeIndexSourcedError,
    *RATE_TABLE_REFUSALS,
    PlaceSetTooLargeError,
    PlaceSetNotAdmittedError,
    _RelaxedPartRefused,
)


class _FacetReads:
    """A graph view that keeps facet batch reads and, when it `serves`, answers cached ones.

    A probe only keeps, so its prewarm still warms the live client's cache.
    """

    def __init__(
        self,
        graph: EngineGraphClient,
        *,
        held: dict[tuple[bool, str, str], list[Facet]] | None = None,
        lock: threading.Lock | None = None,
        serves: bool = False,
    ) -> None:
        self._graph = graph
        self._held = {} if held is None else held
        self._lock = threading.Lock() if lock is None else lock
        self._serves = serves

    def __getattr__(self, name: str) -> object:
        return getattr(self._graph, name)

    def served(self) -> _FacetReads:
        return _FacetReads(self._graph, held=self._held, lock=self._lock, serves=True)

    def observation_facets_batch(
        self, stat_vars: list[str], entities: list[str], *args: Any, **kwargs: Any
    ) -> dict[str, dict[str, list[Facet]]]:
        """The cache key includes whether the read needs dates, as in the live client."""
        needs_dates = bool(args[0] if args else kwargs.get("needs_dates", False))
        needs_dates = needs_dates or force_full_facets_var.get()
        pairs = [(needs_dates, sv, entity) for sv in stat_vars for entity in entities]
        with self._lock:
            if self._serves and pairs and all(pair in self._held for pair in pairs):
                served: dict[str, dict[str, list[Facet]]] = {sv: {} for sv in stat_vars}
                for pair in pairs:
                    served[pair[1]][pair[2]] = self._held[pair]
                return served
        read = self._graph.observation_facets_batch(stat_vars, entities, *args, **kwargs)
        with self._lock:
            for pair in pairs:
                self._held[pair] = read.get(pair[1], {}).get(pair[2], [])
        return read


@dataclass(frozen=True)
class _ReplayLostRead:
    error: str


async def _replayed_election(
    state: ResolveState,
    index: int,
    *,
    facet_reads: _FacetReads | None = None,
    read_empty: frozenset[int] | None = None,
) -> ResolveState | str | _ReplayLostRead:
    """Elect the stand-in at `index` on a fork of the part as it stood at election entry.

    Returns the fork when its read has data, else why it does not answer. No fork error escapes, and
    a lost read is noted so no cache stores the no-data answer.

    The fork elects `index` outright, since menu rank could pick a shape the probe read empty.
    """
    snapshot = state.pre_election
    assert snapshot is not None  # `_phase_settle` takes it before any read
    fork = snapshot.fork()
    fork.replayed_index = index
    fork.read_empty = read_empty if read_empty is not None else frozenset({state.elected_index})
    listings = state.countries_listings
    held_listings = CountriesListings(listings.on_loop, listings.on_alternates_pool)
    record = DegradedReads()
    adopted = False
    try:
        with recording_degraded_reads(into=record):
            try:
                refused: str | _ReplayLostRead | None = await _replayed_phases(
                    fork, index, facet_reads=facet_reads
                )
            except Exception as exc:
                refused = f"raises {type(exc).__name__}"
                if not isinstance(exc, _REPLAY_REFUSALS) or isinstance(exc, LOST_READ_ERRORS):
                    lost = _failed_optional_read(
                        exc,
                        read="stand-in replayed election",
                        failure=f"part {state.variable_index}: the replayed election of the "
                        f"stand-in at menu index {index}",
                    )
                    if lost:
                        refused = _ReplayLostRead(type(exc).__name__)
        if refused is not None:
            carry(record, consulted=False)
            return refused
        attach(record)
        adopted = True
        return fork
    finally:
        if not adopted:
            _cancel_fork_reads(fork, state, held_listings=held_listings)


async def _replayed_phases(
    fork: ResolveState, index: int, *, facet_reads: _FacetReads | None
) -> str | None:
    """Run the fork's election and return why it does not answer, or `None`. The fork's graph is
    restored on return.
    """
    await elect_reply(fork, index)
    for phase in (_phase_settle, _phase_place_bindings, _phase_facet_requests):
        if (refused := await phase(fork)) is not None:
            return f"refuses {refused.status} at {phase.__name__}"
        if fork.elected_index != index:
            return f"settles on menu index {fork.elected_index}"
    graph = fork.graph
    if facet_reads is not None:
        fork.graph = cast(EngineGraphClient, facet_reads)
    try:
        outcome = await _run_materialise_task(fork)
    finally:
        fork.graph = graph
    if not isinstance(outcome, Materialised) or not outcome.has_data:
        return "reads no data"
    return None


def _cancel_fork_reads(
    fork: ResolveState, state: ResolveState, *, held_listings: CountriesListings
) -> None:
    """Cancel every read the fork started that the part does not keep."""
    held_walks = {id(walk) for walk in state.alternate_walks.values()}
    for walk in fork.alternate_walks.values():
        if id(walk) not in held_walks:
            walk.cancel()
    if fork.alternates_presence is not None and (
        fork.alternates_presence is not state.alternates_presence
    ):
        fork.alternates_presence.cancel()
    held_related = {id(read) for read in state.related_reads}
    cancel_related_reads([read for read in fork.related_reads if id(read) not in held_related])
    listings = state.countries_listings
    if listings.on_loop is not held_listings.on_loop and listings.on_loop is not None:
        listings.on_loop.cancel()
    if (
        listings.on_alternates_pool is not held_listings.on_alternates_pool
        and listings.on_alternates_pool is not None
    ):
        listings.on_alternates_pool.cancel()
    listings.on_loop = held_listings.on_loop
    listings.on_alternates_pool = held_listings.on_alternates_pool


def _carry_readings(readings: Mapping[int, DegradedReads], *, compared: Iterable[int]) -> None:
    """Carry every lost read, and the scopes of the `compared` readings only, since no other shaped
    the reply.
    """
    compared = frozenset(compared)
    for i, record in readings.items():
        carry(record, consulted=i in compared)


async def _phase_materialise(state: ResolveState) -> RegionResult | None:
    """Materialise the elected shape, try stand-ins if it has no data, and apply per-capita
    denominator precedence.

    A part whose model declined every reading refuses before any read.
    """
    if state.declined is not None:
        return await _declined_refusal(state)
    try:
        mat_result = await _run_materialise_task(state)
    except PlaceSetTooLargeError as exc:
        return _too_many_places(state, exc)
    except PlaceSetNotAdmittedError as exc:
        return _not_admitted_places(state, exc)
    except _RelaxedPartRefused as exc:
        return exc.result

    if (
        state.reelection_siblings
        and isinstance(mat_result, Materialised)
        and not mat_result.has_data
        and mat_result.available_at_place is False
    ):
        mat_result = await _reelect_zero_observation_sibling(state, mat_result)

    state.opposite_labels = memoised_labels(state.label_reader())
    outcome = interpret_materialised(
        mat_result,
        boundary_roles=state.place.roles.roles,
        label_of=state.opposite_labels,
        warnings=state.warnings,
        unnamed_wholes=state.place.roles.unnamed_wholes,
    )
    # A discovered scope over its year limit is unsupported; handle it before data checks.
    if isinstance(outcome, UnsupportedMaterialise):
        return _unsupported(
            state,
            outcome.code,
            pointer=outcome.pointer,
            detail=outcome.detail,
            llm_usage=state.var_usage,
        )

    # Role-index mismatches return bare no-data; attach the identity so it survives downstream.
    if isinstance(outcome, NoDataMaterialise) and outcome.reason == "role_incompatible":
        return await _role_incompatible_no_data(state)

    # Later probes and the preview bind the members of the scope the result settles, on the axis it
    # reports.
    if isinstance(mat_result, Materialised):
        state.place = settle_place(state.place, mat_result, state.warnings)
        state.shape_draft = settled_shape(state.shape_draft, mat_result)

    # `no_matching_slice` and `variable_not_resolved` take precedence. Otherwise a shape not serving
    # the leg's quantity outranks `no_observations` and the base measure's data.
    if not serves_leg_quantity(state, state.shape_draft):
        # A missing slice with no place has no availability verdict, so defer it for the pipeline to
        # mint `no_matching_slice`.
        _slice_mint_pending = (
            state.destination_dcid is None
            and isinstance(mat_result, Materialised)
            and not mat_result.has_data
            and mat_result.available_at_place is None
        )
        _elected = elect_candidate_no_data_reason(
            mat_result.reason if isinstance(mat_result, NoDataDraft) else None,
            "no_matching_slice" if _slice_mint_pending else None,
            fallback="denominator_not_available",
        )
        if _elected == "denominator_not_available":
            await ready_alternate_plans(state)
        if _elected == "denominator_not_available" and any(
            serves_leg_quantity(state, state.capped_shapes[i])
            for i in _plan_admission(state).alt_indices
        ):
            # An admitted alternate may serve the quantity, so the refusal waits until none
            # survives.
            state.quantity_refusal = mat_result
            return None
        if _slice_mint_pending and _elected == "no_matching_slice":
            state.force_single_shape_path = True
        elif _elected == "denominator_not_available":
            return await _denominator_refusal(state, mat_result)
        else:
            return state.no_data(_elected, llm_usage=state.var_usage)

    return None


def serves_leg_quantity(state: ResolveState, shape: ShapeDraft) -> bool:
    return serves_quantity(
        state.quantity_requirement, state.named_denominator, shape, state.denominator_kinds
    )


async def refuse_unserved_quantity(state: ResolveState) -> RegionResult | None:
    """The deferred `denominator_not_available` refusal, once no surviving reading serves the
    quantity.
    """
    if state.quantity_refusal is None:
        return None
    return await _denominator_refusal(state, state.quantity_refusal)


def note_denominator_unverified(
    state: ResolveState, shape: ShapeDraft, *, spec_id: str | None
) -> None:
    """Warn `denominator_unverified` when a served shape is not checked against the denominator the
    question names.
    """
    named = state.named_denominator
    if named is not None and check_denominator(shape, named) == "unverified":
        arc = stated_denominator(shape)
        warning = denominator_unverified_warning(
            named,
            divides=arc is not None,
            arc_name=_denominator_name(state, arc) if arc is not None else None,
            spec_id=spec_id,
        )
        state.warnings.append(warning)


_SCHEMA_BASE_WORDS = {"person": "people", "area": "land area"}


def _denominator_name(state: ResolveState, arc: str) -> str | None:
    if (kind := schema_denominator_kind(arc)) is not None:
        return _SCHEMA_BASE_WORDS.get(kind)
    read = state.denominator_reads.get(arc)
    return read.name if read is not None else None


def denominator_unverified_warning(
    named: NamedDenominator, *, divides: bool, arc_name: str | None, spec_id: str | None
) -> Warning:
    if divides:
        found = f'"{arc_name}"' if arc_name else "a base the graph does not name"
        message = (
            f'the question names "{named.base_words}" as the base; this series divides '
            f"by {found}, which the search could not match to it."
        )
    else:
        message = (
            f"this series states no base the search could check, so only its name says "
            f'whether it divides by "{named.base_words}".'
        )
    return Warning(code=DENOMINATOR_UNVERIFIED, severity="warn", message=message, spec_id=spec_id)


async def _declined_refusal(state: ResolveState) -> RegionResult:
    """Refuse with the reading the bind model named as nearest when it declined every admissible
    one.

    A form mismatch refuses `denominator_not_available`; a code it cannot bind refuses
    `qualifier_not_bound`.
    """
    declined = state.declined
    assert declined is not None
    members, open_roles = _unread_answer_members(state)
    if declined.pinned_failure != "pinned_code":
        return await _denominator_refusal(state, None, members=members, open_roles=open_roles)
    flagged = await _elected_flagged_match(state, members=members, open_roles=open_roles)
    if isinstance(flagged, RegionResult):
        return flagged
    return state.no_data(
        "qualifier_not_bound",
        flagged_match=(flagged.spec,),
        matched=flagged.matched,
        nearest_real=await _nearest_real_for(state, level=_level_relaxation(state)),
        unbound_qualifiers=settle_answer(state, state.shape_draft, state.bindings),
        llm_usage=state.var_usage,
    )


async def refuse_unread_answer(state: ResolveState) -> RegionResult:
    """Refuse `qualifier_not_bound` on the elected answer when a read refused the whole request
    before it was served.
    """
    members, open_roles = _unread_answer_members(state)
    flagged = await _elected_flagged_match(state, members=members, open_roles=open_roles)
    if isinstance(flagged, RegionResult):
        return flagged
    refusal = state.no_data(
        "qualifier_not_bound",
        flagged_match=(flagged.spec,),
        matched=flagged.matched,
        unbound_qualifiers=settle_answer(state, state.shape_draft, state.bindings),
        llm_usage=state.var_usage,
    )
    # Naming the elected members tells this refusal from one that elected nothing.
    return dataclasses.replace(
        refusal,
        elected_stat_vars=refusal.elected_stat_vars or named_members(state.shape_draft, members),
    )


def _unread_answer_members(state: ResolveState) -> tuple[list[str], tuple[RoleAxis, ...]]:
    holding = _members_holding_bound_values(
        state.shape_draft, bound_values_from_bindings(state.bindings)
    )
    return list(holding), _declined_open_roles(state, holding)


def _declined_open_roles(state: ResolveState, members: Mapping[str, dict]) -> tuple[RoleAxis, ...]:
    """The flow axes the frame asks every member of that some member declares a role on."""
    arcs = members or shape_population_arcs(state.shape_draft)
    declared = {
        axis_for_role(role) for facts in arcs.values() for role in read_declared_roles(facts)
    }
    return tuple(axis for axis in state.frame.open_roles.value if axis in declared)


async def _denominator_refusal(
    state: ResolveState,
    mat_result: _MaterialiseOutcome | None,
    *,
    members: Sequence[str] | None = None,
    open_roles: Collection[RoleAxis] = (),
) -> RegionResult:
    """Refuse `denominator_not_available` with the elected shape as the flagged match and its level
    reading as `nearest_real`.

    A shape with no level relaxation has no `nearest_real`, since relaxing a binding would offer the
    refused reading.
    """
    if isinstance(mat_result, (Materialised, NoDataDraft)):
        members = mat_result.sv_dcids
        open_roles = mat_result.open_axes
    flagged = await _elected_flagged_match(state, members=members, open_roles=open_roles)
    if isinstance(flagged, RegionResult):
        return flagged
    named = state.named_denominator
    level = _level_relaxation(state)
    return state.no_data(
        "denominator_not_available",
        flagged_match=(flagged.spec,),
        matched=flagged.matched,
        nearest_real=None if level is None else await _nearest_real_for(state, level=level),
        denominator=NoDataDenominator(
            asked=named.ref if named is not None else None,
            found=flagged.spec.resolved.shape.measurement_denominator,
        ),
        llm_usage=state.var_usage,
    )


def _level_relaxation(state: ResolveState) -> tuple[ShapeDraft, Relaxation] | None:
    """The elected shape's level reading and the relaxation dropping its denominator, or `None`.

    A ratio with no qualifier reads the only level qualifier, since its denominator can include the
    price basis.
    """
    elected = state.shape_draft
    denominator = elected.meas_denom_dcid
    if denominator is None or elected.meas_denom_unresolved:
        return None
    properties = _constraint_properties(elected)
    levels = [
        shape
        for shape in state.shapes_found
        if shape.meas_denom_dcid is None
        and not shape.meas_denom_unresolved
        and shape.pop_type_dcid == elected.pop_type_dcid
        and shape.meas_prop_dcid == elected.meas_prop_dcid
        and shape.stat_type_dcid == elected.stat_type_dcid
        and _constraint_properties(shape) == properties
    ]
    level = next((s for s in levels if s.meas_qual_dcid == elected.meas_qual_dcid), None)
    if level is None and elected.meas_qual_dcid is None:
        qualifiers = {s.meas_qual_dcid for s in levels}
        level = levels[0] if len(qualifiers) == 1 else None
    if level is None:
        return None
    return level, Relaxation(
        axis="what", property_dcid="measurementDenominator", dropped_value_dcids=[denominator]
    )


def _constraint_properties(shape: ShapeDraft) -> frozenset[str]:
    return frozenset(key.property_dcid for key in shape.slot_keys if key.property_dcid)


@dataclass(frozen=True, slots=True)
class _NearestRealProbe:
    specs: list[NearestRealSpec]
    warnings: list[Warning]
    reads: dict[str, SuggestionRead]
    presence: ConsultedPresence | None


@dataclass(frozen=True, slots=True)
class _RelaxedFrom:
    shape: ShapeDraft
    bindings: list[SlotBindingDraft]
    place: PlaceContext
    unsettled: UnsettledPlace | None


async def _relaxed_from(state: ResolveState, level: ShapeDraft | None) -> _RelaxedFrom | None:
    """The reading the nearest-real probe relaxes.

    A level with flow roles is bound to the question's places itself, and `None` when it cannot be.
    """
    if level is None or not is_role_bearing(level) or not state.place.roles.discarded_directions:
        place = state.place if level is None else subject_as_destination(level, state.place)
        return _RelaxedFrom(state.shape_draft, state.bindings, place, state.unsettled_place)
    assignment = bind_place_roles(state, level)
    if not isinstance(assignment, PlaceAssignment):
        return None
    (unsettled,) = await _unsettled_places(
        state, [(level, state.bindings, assignment)], state.default_presence
    )
    try:
        place = unsettled.unread()
    except PlaceSetRefusedError:
        return None
    return _RelaxedFrom(level, with_where(state.bindings, place), place, unsettled)


async def _nearest_real_for(
    state: ResolveState, *, level: tuple[ShapeDraft, Relaxation] | None = None
) -> tuple[NearestRealSpec, ...] | None:
    """Probe one-binding relaxations, or the `level` reading, for suggestions with data. `None` when
    none has any.

    The probe runs under `nearest_real_budget_s` and answers without lost reads. Previews have a
    separate budget.
    """
    source: _RelaxedFrom | None = None
    probe: _NearestRealProbe | None = None
    with fail_open_reads(
        "nearest-real suggestions", budget_s=settings().nearest_real_budget_s, beside=True
    ):
        source = await _relaxed_from(state, None if level is None else level[0])
        if source is not None:
            probe = await _probe_nearest_real(state, source, level=level)
    if source is None or probe is None:
        return None
    if probe.presence is not None:
        known = state.default_presence
        state.default_presence = probe.presence if known is None else known.merged(probe.presence)
    state.warnings.extend(
        warning
        for warning in probe.warnings
        if warning.code != MEMBERSHIP_UNVERIFIED
        or all(held.code != MEMBERSHIP_UNVERIFIED for held in state.warnings)
    )
    if not probe.specs:
        return None
    near_specs = probe.specs
    stamp_offered_place_warnings(
        state.warnings,
        [(spec.spec_id, probe.reads[spec.spec_id].place) for spec in near_specs],
        departure_facts=state.departure_facts,
    )
    entity_warnings, previews = await _suggestion_previews(state, source, near_specs, probe.reads)
    for warning in entity_warnings:
        if warning not in state.warnings:
            state.warnings.append(warning)
    for index, result in previews.items():
        near_specs[index] = cast(
            NearestRealSpec, _attach_observations(near_specs[index], result, state.warnings)
        )
    return tuple(near_specs)


async def _probe_nearest_real(
    state: ResolveState, source: _RelaxedFrom, *, level: tuple[ShapeDraft, Relaxation] | None
) -> _NearestRealProbe:
    near_specs, near_warnings, near_reads, near_presence = await asyncio.to_thread(
        _suggest_nearest_real,
        identity_version=state.identity_version,
        graph=state.graph,
        sdmx=state.sdmx,
        shape_draft=source.shape,
        bindings=source.bindings,
        place=source.place,
        presence=state.default_presence,
        date_request=state.date_request,
        deadline=state.deadline,
        include_option_coverage=state.include_option_coverage,
        materialise_graph=state.materialise_graph,
        role_class_walks=state.role_class_walks,
        query_entity_text_by_dcid=state.entity_label_text_by_dcid,
        # Preserve provenance on untouched bindings.
        text_recognized_properties=state.text_recognized_properties,
        grouped_properties=state.grouped_properties,
        measure_elected_properties=state.measure_elected_properties,
        defaulted_properties=state.defaulted_properties,
        named_groups=request_named_groups(state, source.place.roles),
        coverage=state.coverage,
        unsettled=source.unsettled,
        pin_scope=state.pin_scope,
        level=level,
        scope_selection=state.scope_selection,
        operations=state.operations,
        excluded=state.excluded_sources,
        request_catalogue=state.request_catalogue,
    )
    return _NearestRealProbe(
        specs=near_specs, warnings=near_warnings, reads=near_reads, presence=near_presence
    )


async def _suggestion_previews(
    state: ResolveState,
    source: _RelaxedFrom,
    near_specs: Sequence[NearestRealSpec],
    near_reads: Mapping[str, SuggestionRead],
) -> tuple[list[Warning], dict[int, tuple[SpecObservations, Warning | None]]]:
    """The preview warnings and observations per suggestion.

    A composite suggestion has no preview, since the rows read belong to the table.
    """
    if not state.include_observations or answer_profile.current().unshown_left_out:
        return [], {}
    entity_warnings: list[Warning] = []
    jobs: list[tuple[int, dict[str, list[str]]]] = []
    for index, near_spec in enumerate(near_specs):
        if near_reads[near_spec.spec_id].composite:
            continue
        near_read = near_reads[near_spec.spec_id]
        place = near_read.place
        obs_entities, obs_entities_warn = _observation_entities(
            near_read.shape,
            destination_dcids=place.probe_places,
            destination_dcid=place.roles.obs_destination_dcid,
            origin_dcids=place.roles.origin_dcids,
        )
        if obs_entities_warn is not None:
            entity_warnings.append(obs_entities_warn)
        if obs_entities:
            jobs.append((index, obs_entities))
    results = await asyncio.gather(
        *[
            _read_preview(
                state, source, near_specs[index], near_reads[near_specs[index].spec_id], entities
            )
            for index, entities in jobs
        ]
    )
    return entity_warnings, {
        index: result for (index, _), result in zip(jobs, results, strict=True)
    }


_PREVIEW_TIMED_OUT = omitted_observations(
    OBSERVATIONS_TIMED_OUT,
    "the observation fetch for this suggestion did not finish in time; its coverage stands, "
    "series were not populated.",
)
_PREVIEW_READ_FAILED = omitted_observations(
    OBSERVATIONS_PROBE_FAILED,
    "the observation fetch for this suggestion failed; its coverage stands, series were not "
    "populated.",
)


async def _read_preview(
    state: ResolveState,
    source: _RelaxedFrom,
    near_spec: NearestRealSpec,
    near_read: SuggestionRead,
    obs_entities: dict[str, list[str]],
) -> tuple[SpecObservations, Warning | None]:
    """A suggestion's preview under a fail-open budget.

    A lost read keeps the suggestion, states why observations are missing and is noted, so no cache
    stores the answer.
    """
    preview: tuple[SpecObservations, Warning | None] = (_PREVIEW_READ_FAILED, None)
    with fail_open_reads(
        "nearest-real preview",
        budget_s=settings().fail_open_read_budget_s,
        about={"spec_id": near_spec.spec_id, "entities": obs_entities},
        beside=True,
    ):
        try:
            read = await asyncio.to_thread(
                _build_observations,
                near_read.plan,
                [sv.ref.ref for sv in near_spec.resolved.members],
                obs_entities,
                graph=state.graph,
                materialise_graph=state.materialise_graph,
                materialise_sdmx=state.materialise_sdmx,
                sdmx=state.sdmx,
                rate_cache=state.rate_cache,
                coverage=state.coverage,
                member_facts=near_read.member_facts,
                party_totals=suggestion_party_totals(source.place.roles.open_axes),
            )
        except READ_DEADLINE_ERRORS:
            preview = _PREVIEW_TIMED_OUT, None
            raise
        omitted = read[0].omitted
        if omitted is not None and omitted.reason == OBSERVATIONS_TIMED_OUT:
            preview = _PREVIEW_TIMED_OUT, None
            raise TimeoutError(f"the preview of {near_spec.spec_id} timed out: {omitted.message}")
        preview = read
    return preview
