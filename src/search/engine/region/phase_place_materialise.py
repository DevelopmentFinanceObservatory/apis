"""Assign place sets to roles, settle them, and materialise the elected shape.

Handle no-data results after earlier phases fall through.
"""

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
from dfo_apis.search.models.doors.outcomes import (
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
    IdentityUnitRequest,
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
from dfo_apis.search.retrieval.units.unit_refs import satisfies as _unit_satisfies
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
from search.engine.envelope import _emit_step, now_ms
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
from search.engine.region.index_reads import read_index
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
    FacetAxisFilter,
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
from search.engine.region.unshown_reads import leaves_unshown_out
from search.engine.region.value_labels import held_value_labels, named_values

logger = logging.getLogger(__name__)

_ALTERNATES_WORKERS: Final[int] = 8
"""Threads that make, process-wide, the optional reads candidate admission's alternates need
ahead of it, beside the shape in play's own reads (`_submit_alternates_read`): the listing
of Earth's countries and the presence read a query naming no place needs beyond the shape
in play's. No member walk runs here (`_WALK_POOL`), so these reads keep every worker. A
read holds one while its source answers, up to `SEARCH_GRAPH_TIMEOUT_S` per attempt. A read
that finds all of them busy is not made, so none waits in a queue or holds a worker of the
default executor: a presence read not made leaves its alternates unevaluated
(`_read_alternates_presence`). A read still running when the request ends finishes on its
worker, and nothing waits for it."""

_ALTERNATES_POOL: Final = ThreadPoolExecutor(
    max_workers=_ALTERNATES_WORKERS, thread_name_prefix="alternates-reads"
)
_ALTERNATES_SLOTS: Final = threading.BoundedSemaphore(_ALTERNATES_WORKERS)

# Sized from the walks a query part starts: the 73 first-answer scenarios
# (`tests/apis/search/test_first_answer_place_scenarios.py`) start at most 3 and 1.1 on average,
# and a request runs at most `SEARCH_MAX_VARIABLE_CONCURRENCY` (8) parts at once, so 16
# workers run every walk of about 14 parts (16 / 1.1) with none queued, which is less than
# two requests at their full fan-out. A walk has its worker for its three or so graph
# reads.
_WALK_WORKERS: Final[int] = 16
"""Threads that run, process-wide, the member walks of the alternates and re-election
siblings a request may offer (`_start_alternate_walks`). Every walk is queued here and none
is refused: admission waits for a walk still queued, so a busy pool delays a request's
alternates and leaves none unevaluated. A walk still queued when its pass ends is
cancelled, and a running one finishes with its result dropped
(`pipeline._cancel_queued_reads`). No walk runs on the default executor or on the presence
reads' pool (`_ALTERNATES_POOL`)."""

_WALK_POOL: Final = ThreadPoolExecutor(
    max_workers=_WALK_WORKERS, thread_name_prefix="alternate-walks"
)


def _note_named_places(state: ResolveState) -> None:
    """Record which named places the caller pinned, and warn when the place seam is off."""
    # The type checker cannot narrow ``state.rcl`` from an earlier phase.
    rcl = cast(Recall, state.rcl)

    # Subject shapes bind all places in ``where``. Role-bearing shapes bind destinations
    # there and include origins in ``identity.entities``. Arc-derived bindings describe only
    # alternate shapes, which have no bind call.
    if not state.pac:
        state.warnings.append(
            Warning(
                code=SEAM_OFF_INFO_CODE,
                severity="info",
                message="place_as_constraint is OFF; all entities treated as subjects.",
            )
        )

    # Pins prove existence. Graph labels supply their display text. A place takes the
    # text of its first spelling in the query (`place_roles.place_texts`), so it is pinned
    # when that spelling is a pin.
    state.pinned_entity_dcids = frozenset(
        dcid
        for dcid, name in first_spellings(state.entities, state.place_sets).items()
        if isinstance(rcl.resolutions.get(name), PinnedResolved)
    )


async def _phase_place_bindings(state: ResolveState) -> RegionResult | None:
    """Assign the elected shape's place sets to its roles and install it with the place
    context it has before it is read.

    Role refusals return their terminal result. Every alternate's places are assigned here
    too, once (`_bind_alternates`), the siblings zero-observation re-election would try are
    chosen (`_reelection_siblings`), and the admission guards and candidate budget are
    applied (`_plan_admission`), all before any read.

    A place set that has a node and members settles on the shape's read
    (`_run_materialise_task`), and until then the context has its members
    (`UnsettledPlace.unread`). When no read decides a set, the context is the settled one,
    and places over the bound on the places a Spec binds answer `entity_set_too_large`.

    A subject-only shape the query names no place for takes the default scope of its
    statistical variables. The presence read that scope comes from is the request's one read on this
    path: it also covers every shape the request may go on to probe over a default scope,
    the alternates admission would materialise, the re-election siblings and the shapes a
    widened search would add, so each derives its scope from it and no read is started for
    a shape the answer may not reach. A role-bearing elected shape does not make any presence read.
    the read its subject-only alternates need starts here and runs beside its
    materialisation (`_start_alternates_presence_read`). An elected shape that cannot take
    a default scope refuses the request (`DefaultScopeIndexSourcedError`).

    A role-bearing family the walk or the catalogue's tables read whole and did not find any member
    of under the bindings (`MembershipResolution.no_member`) has no member that shares all its bound values (`role_resolve.unrealisable_bound_values`). They lose a minimal set here, by
    the rule the read applies (`unrealisable.unbind_unrealisable`), and the family is
    settled again, so the place context is built once, on the family of the bindings the
    answer states. `membership_unverified` then says only that a family could not be read.

    The walk reads each slot a recall sample alone claimed open
    (`phase_election.without_sampled_claims`), so the family it settles has the members
    the claim would exclude, and the claim is confirmed or refuted on that family
    (`_judge_sampled_claims`). A family no walk settles leaves the claim standing on the
    sample, under `membership_unverified`. A set the reply drafted on a recall sample,
    which grounding leaves as written (`bind.narrows_at`), is narrowed on the
    family the walk settles the same way (`_narrow_to_walked`).
    """
    _note_named_places(state)

    # Binding repair bound the elected shape's places (`ResolveState.query_place_roles`).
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
    # The bound roles elect one role class among the shape's members, and every later
    # step reads the shape narrowed to it. The election reads the full assigned family, so it
    # runs off the event loop. The mint's walk then settles the members, off the event loop
    # too, for any shape the index or the catalogue's tables leave unsettled and with a
    # member graph to walk. Members it does not settle still answer, under a warning.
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
    # A shape spanning a ratio's denominator twins leaves the election on one denominator,
    # so the query is read on the elected shape's five-tuple from here on.
    role_query = query_of(state.shape_draft)
    # The alternates and siblings start their walks now, beside the elected shape, under
    # the plan the recalled election gives. A walk that changes the elected shape makes the
    # plan again, and a walk the new plan needs and this one did not starts then.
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
    # A role-bearing family read whole that has no member under the bindings is not one
    # the walk failed to read: bound values that match no member together lose a set
    # (`unbind_unrealisable`) and the family is settled again under what remains, so the
    # members every later step reads are the family of the bindings the answer states. The
    # conflicts are the mint's (`role_resolve._mint_conflicts`), which the role path reads
    # by. A standard part relaxes at its read (`standard_members.admit_standard_members`).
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
    # The place context below is built for the shape the election returned.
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
    """The refusal of an elected shape whose members the mint refuses: role sets its walk
    cannot order (`RoleSignatureError`), or a member at fault, so its members are not
    resolved (`FamilyNotResolvableError`)."""
    if isinstance(exc, RoleSignatureError):
        return state.no_data("role_signature_incompatible", llm_usage=state.var_usage)
    return state.no_data("variable_not_resolved", llm_usage=state.var_usage)


async def _state_read_direction(state: ResolveState, bound: PlaceAssignment) -> None:
    """State the direction a place named without one is read on where a rule settled it
    before election (`ResolveState.undirected_axis`) and the elected shape binds the place
    on that axis as named, as DAC1 binds "ODA in Germany" to the provider. The answer states
    it, with the rule that settled it, as `_settle_direction` states a direction it settles
    (`departures.direction_inferred`)."""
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
    """The name of the dataset a declaration reading cites, of those declaring every place
    of the set a provider (`UndirectedReading.listed_by`): the first by dcid the elected
    shape answers from (`shape_part_datasets`), else the first. `None` for another rule.
    The name read (`refs.provenance_labels`) runs off the event loop."""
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
    """The elected shape's places when one is named without a direction no rule places
    (`place_roles.direction_assignments`): the availability read runs once per role
    assignment (`availability.series_at_places`). Exactly one with data is served, and the
    answer states the direction it reads the place on (`departures.direction_inferred`).
    When several contain data the first is served and each other is offered beside it as a
    `direction` candidate: a copy of the elected shape on the menu, bound independently
    assignment (`ResolveState.direction_rivals`). When readings exist and every read says
    empty (`False`) the places refuse ``no_direction_holds``, a ``role_not_resolved`` that
    does not offer any reading, since each is known empty. A read the coverage index cannot answer
    (`None`) is unknown. Otherwise they refuse ``role_not_resolved``, as a question
    whose direction no rule settles. The served assignment binds the first whole total a
    side it leaves unnamed offers where the bindings select its indicators
    (`place_roles.holds_whole_total`). Each rival evaluates total availability when it is walked
    (`_walked_alternates`)."""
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
    # Binding repair settled the bindings under no role keys, so each whole total the
    # served direction offers is judged under them, in the order offered
    # (`place_roles.whole_total_candidates`). A claim selects no statistical variables until the walk
    # confirms it, so the total is judged on the claim-free bindings.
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
    """The elected shape's breakdown when its family has no total and the question names
    none that serves a member (`standard_members.Candidates`): one copy of the shape per breakdown
    signature, each narrowed to the bound properties and that signature
    (`phase_election.narrowed_to_breakdown`) and bound with the signature's slots open
    (`_breakdown_bindings`). The copies are ordered by `_breakdown_rank` and capped at
    `max_candidates`, a cut the candidate set states (`ResolveState.breakdown_truncated`,
    `CandidateSet.truncated`). The first is installed as the elected shape. Each other is
    offered beside it as a `breakdown` candidate (`ResolveState.breakdown_rivals`). A lone
    copy answers alone, narrower than asked (`standard_members.Narrow.lone_signature`).

    An exchange rate whose question names several currencies offers a copy per currency in
    the same way (`_offer_currencies`)."""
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
    """Offer beside an elected exchange rate a copy of its shape bound to each other currency
    the question names (`CurrencyReading.rivals`), capped at `max_candidates` with the
    elected one. An answer states one unit, and each currency's rate has its own."""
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
    """The copies of `shape`, bound as `bindings`, its `Candidates` breakdown `decision`
    offers, in rank order (`breakdown_copies`), ranked on the coverage of its members at the
    part's places (`_breakdown_coverage`) inside the years the part asks for. The elected
    shape installs the first (`_settle_breakdown`), and an alternate's plan walks it
    (`alternate_plan`), so both take the copy a question electing the shape takes. Reads
    coverage when `max_candidates` cuts a signature (`_breakdown_unread`), so a caller on
    the event loop runs it off the loop then."""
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
    """The copies of `shape` a `Candidates` breakdown `decision` offers, in rank order
    (`_breakdown_rank` on `coverage` and `window`) and capped at `max_candidates`: each
    narrowed to the bound properties and its signature
    (`phase_election.narrowed_to_breakdown`), bound as `bindings` with the signature's
    slots open (`_breakdown_bindings`), with the signature (`elect_breakdown`)."""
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
    """The members of `decision` whose coverage `_breakdown_coverage` reads. None unless
    `max_candidates` cuts a signature and `shape` includes coverage at places it can read
    more at (`ShapeDraft.availability_places`). Then those `shape`'s coverage lacks, at most
    `region_max_members` of them, the limit the facet prewarm applies, one from each breakdown
    in turn, so a family of thousands reads a sample of each breakdown."""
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
    """The coverage `_breakdown_rank` reads for the members of `decision`: `shape`'s at the
    places the part names (`ShapeDraft.named_place_coverage`, else
    `ShapeDraft.member_coverage`). When `max_candidates` cuts a signature, the members
    recall did not return, which the catalogue's tables or the code index include in the
    family, are read at the same places (`ShapeDraft.availability_places`) in batched facet
    reads (`availability.read_coverage`), so a breakdown with data only among them is
    ranked as one recalled would be (`_breakdown_unread`). A failed read leaves them without
    data. A part naming no place has no coverage at places and does not make any read, so its cut
    ranks on the members recall returned. The read blocks."""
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
    """The sort key of a breakdown signature of `decision` over `shape`: its members with
    data in `coverage` inside `window`, the years the part asks for
    (`reading_coverage.holds_in`), then its recalled members (`ShapeDraft.scored_members`),
    most first."""

    def rank(signature: frozenset[str]) -> tuple[int, int]:
        members = decision.members[signature]
        with_data = sum(holds_in(coverage.get(sv) or {}, window) for sv in members)
        recalled = sum(sv in shape.scored_members for sv in members)
        return -with_data, -recalled

    return rank


def _breakdown_bindings(
    bindings: Sequence[SlotBindingDraft], shape: ShapeDraft, signature: frozenset[str]
) -> list[SlotBindingDraft]:
    """`bindings` for the copy of `shape` narrowed to `signature`: each slot of the
    signature open, as a binding already open or ``unbound``, and every other what or how
    slot bound to a value or left out."""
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
    """Bind every alternate's places (`_bind_alternates`), make each one's plan
    (`ready_alternate_plans`), apply the admission guards and the status rule to them
    (`_plan_status`), choose the readings rule 1 tries when the elected shape has no data
    (`_stand_in_indices`), apply the candidate budget (`_plan_admission`), and start the
    walk of each alternate and stand-in the plan names (`_start_alternate_walks`). No request
    budget applies to this walk.

    A registry twin is walked at the `StatVar` it is offered as beside an elected shape with
    data, the case in which admission offers it. A stand-in twin is walked at the one it is
    offered as beside an elected shape without data, the only case in which rule 1 runs
    (`_walk_plan`)."""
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
    """The axes the part leaves open for the elected shape (`status_rule.open_axes`). The
    frame names a stat type when a measure word states one, a form when a reader or the
    part's posted quantity states one or names a denominator, and a price basis when the words
    match a measurement qualifier or leave a price-basis phrase unread."""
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
    """The status rule over the elected shape's admissible alternates
    (`status_rule.plan_status`): every capped shape beside it whose roles the query's places
    bind (`state.alternate_place_roles`, which has no `state.unbindable_alternates`) and
    that the alternate guard admits (`AlternateJudge.inadmissible`, as `_plan_admission`
    judges it), each with D read on its assignment
    (`availability.has_data_where_asked`), whether bind nominated it, and whether the
    registry pairs it with the elected shape. The guard runs first, so `sole` means P is
    the only admissible reading with data. Its shape-level checks judge every reading, and
    its member checks, which settle the reply on the alternate, judge only the readings a
    plan over the shape-level menu names (`_members_admitted`). The measure axes the
    question leaves open for the elected shape are read here
    (`_open_axes`) and kept as `state.open_measure_axes`, which the rule and the guard both
    read. A base the question states that the quantity read
    matched to no listed denominator (`NamedDenominator.ref` `None`) is the rule's
    `base_unmatched`. A reading the model declined in favour of a refused one has no
    alternatives: the part refuses with it."""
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
    menu = await read_index(_status_menu, state, bindable, twins, nominated) if bindable else []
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
    # The other directions of a place named without one, and the other breakdowns of a
    # family with no total, come first beside the elected reading: the question asks which
    # it means.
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
    """`menu`, the readings the shape-level checks admit, less those the alternate guard
    refuses on their members (`AlternateJudge.inadmissible`), judging only the readings
    the status rule's `plan` over `menu` names, so no other alternate is settled
    (`_derived_reading`). Each list of the plan filters readings one by one, so the plan
    over the result names what a plan over the fully judged menu names. `StatusPlan.sole`
    reads every present reading, so where none the plan names passes, the other present
    readings are judged until one does."""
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
    """The answer of an elected shape that binds more places than a Spec permits. No other
    shape is elected in its place."""
    logger.info(
        "shape %r binds %d places, over the bound of %d",
        state.shape_draft.shape_id,
        exc.count,
        exc.bound,
    )
    return state.no_data("entity_set_too_large", llm_usage=state.var_usage)


def _not_admitted_places(state: ResolveState, exc: PlaceSetNotAdmittedError) -> RegionResult:
    """The answer of an elected shape a set of which has no reading its roles admit
    (`place_roles.set_choices`): `entity_role_not_admitted` naming those sets. No other
    shape is elected in its place."""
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
    """Make `shape`, the capped shape at `index`, the shape in play
    (`ResolveState.elected_index`), with its property bindings and its place context.

    Election, the settling of the elected shape's place sets and the adoption of a
    zero-observation sibling all call this, so the shape, its where binding, its roles and
    probe places, and the place warnings always describe one shape. `unsettled` has the
    shape's places before its sets settle, for the reads that settle them again; a shape
    installed with a settled context alone has none. A model-emitted where binding without
    a property gives way to the shape's bound places (`with_where`). The place warnings of
    the shape in play sit together where it was installed: every place warning is removed
    and `place.warnings` appended, directions in place order, then the scope warning. No
    spec has been offered yet, so none of them is stamped.
    """
    state.shape_draft = shape
    state.elected_index = index
    state.bindings = with_where(bindings, place)
    state.place = place
    state.places_bound = True
    state.unsettled_place = unsettled
    install_place_warnings(state.warnings, place, departure_facts=state.departure_facts)


def _start_countries_listing(state: ResolveState, plan: _AdmissionPlan) -> None:
    """Start listing Earth's countries (`place.earth_countries`) beside the elected shape's
    walk, on a query naming no place, when a default-scope presence read may follow.

    For a subject-only recalled elected shape the listing is required work, run on the
    default executor. The elected shape's presence read awaits it (`_place_contexts`). For a
    role-bearing one whose alternates the plan admits take a default scope
    (`takes_default_scope`), it serves those alternates alone, so it runs on the alternates'
    pool (`_submit_alternates_read`) and is not started while that pool is busy. Their
    presence read waits for it (`state.alternates_listing`). Either way the listing does not add any
    further step. A listing no read takes, because the walk made the shape role-bearing
    and no alternate needs it, is cancelled when the pass ends
    (`pipeline._cancel_queued_reads`): still queued, it never runs, and running, it
    finishes with its outcome discarded.

    A listing the pass or a fork of it already started (`state.countries_listings`) is
    taken in place of a new one, so a stand-in's replayed election lists Earth no
    second time."""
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
    """`listing`, with its error or cancellation retrieved when it ends, so a listing no
    read takes logs nothing when it is collected."""
    listing.add_done_callback(lambda task: task.cancelled() or task.exception())
    return listing


type _Taker = tuple[ShapeDraft, Sequence[SlotBindingDraft], PlaceAssignment]
"""A shape taking a default scope, as the role-class election returned it, with the
bindings and places it is answered under."""


def _group_stat_vars(
    state: ResolveState, group: Sequence[int], takers: Sequence[_Taker] = ()
) -> list[str]:
    """The statistical variables a default-scope presence read covers for `takers` and the capped
    shapes at `group`'s indices, in order. Each has a scope a decision of the request can read:
    the members a mint serves for each taker under its bindings (`taker_stat_vars`, as
    `_read_taker_stat_vars` elected them), which its place context and resolve take, then the
    group's recalled members (`default_scope_stat_vars`), whose bindings are not yet known,
    which the status rule reads D over (`_plan_status`, `availability.has_data_where_asked`)
    and which become a shape's once it is answered. `takers` contains shapes returned by the
    role-class election, which the capped menu does not."""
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
    """The key `state.taker_stat_vars` has `taker` under: its shape, bindings and role
    keys."""
    shape, bindings, roles = taker
    return id(shape), tuple(b.model_dump_json() for b in bindings), roles.role_keys


async def _read_taker_stat_vars(state: ResolveState, takers: Iterable[_Taker]) -> None:
    """Elect, off the event loop, the statistical variables (`taker_stat_vars`) of
    each of `takers` that takes a default scope and that `state.taker_stat_vars` has not
    recorded it yet. For `shape` representing a catalogue family beyond its recalled members,
    the election reads the whole population, about 90 ms for a family of 9,641, so every reader on the event loop
    (`_group_stat_vars`, `_lacks_presence`, `_unsettled_places`) reads it from here."""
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
    """`taker`'s statistical variables as `_read_taker_stat_vars` elected them. A taker
    it has not read is elected here."""
    key = _taker_key(taker)
    if key not in state.taker_stat_vars:
        shape, bindings, roles = taker
        state.taker_stat_vars[key] = (shape, taker_stat_vars(shape, bindings, roles.role_keys))
    return state.taker_stat_vars[key][1]


def _lacks_presence(
    state: ResolveState, group: Sequence[int], takers: Sequence[_Taker] = ()
) -> bool:
    """Whether `state.default_presence` lacks a `StatVar` the presence read covers for
    `takers` or the capped shapes at `group`'s indices (`_group_stat_vars`), or has one
    unsettled (`ConsultedPresence.lacks`)."""
    known = state.default_presence
    return known is None or any(known.lacks(sv) for sv in _group_stat_vars(state, group, takers))


async def _unsettled_places(
    state: ResolveState,
    shapes: Sequence[tuple[ShapeDraft, list[SlotBindingDraft], PlaceAssignment]],
    presence: ConsultedPresence | None,
) -> list[UnsettledPlace]:
    """The places of each of `shapes` before its place sets settle, each with its bindings
    and its assignment, in order, over `presence`. A shape that takes a default scope takes
    the scopes of the statistical variables a Datasets mint serves for it (`served_stat_vars`).

    Settling uses a set's reading only on roles that admit its type, so role admission is
    asked here, once per pass for each role and the types of each set's node and members
    (`UnsettledPlace.admission_questions`, `state.node_admissions`), and every question it
    has not answered is asked at once.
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
    """The places of each of `shapes` before its place sets settle, in order
    (`_unsettled_places`), over the request's presence read.

    Election and re-election call this. Candidate admission reads its alternates' presence
    on their pool (`_read_alternates_presence`). `group` has the capped-shape indices
    of every shape whose default scope the request's presence read must cover from here
    on: at election every shape the request may probe over a default scope, at re-election
    the siblings. `shapes` are the shapes as the role-class election returned them, so the
    read covers each of them that takes a default scope whatever the capped menu has at
    its index. When one does and `state.default_presence` still lacks one of their
    statistical variables or of the group's, one presence read off-thread adds those it lacks
    (`read_default_presence`), and the result becomes `state.default_presence`. Graph errors
    propagate as retryable failures.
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
    """Whether `shape` would take a default scope it cannot take: the query names no place
    and the shape is subject-only and index-sourced (`cannot_take_default_scope`)."""
    return not names_a_place(state) and cannot_take_default_scope(shape)


def _bind_alternates(
    state: ResolveState, alternates: Iterable[tuple[int, ShapeDraft]]
) -> tuple[dict[int, PlaceAssignment], dict[int, str]]:
    """Assign each alternate's places (`bind_alternate_place_roles`), returning assignments
    and refusal reasons by index.

    An alternate that binds its places and cannot take the default scope the query gives it
    (`_lacks_default_scope`) refuses here too and is logged. The answer does not rest on it,
    so it stays out of every presence read and out of the offer, and the request proceeds;
    the same shape elected refuses the request (`default_scope_stat_vars`).
    `_phase_place_bindings` binds every alternate once and keeps the result as
    `state.alternate_place_roles` and `state.unbindable_alternates`. A shape the role-class
    election returns with other roles is bound here again (`_walked_alternates`).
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
    """The alternate guard's judge of the elected shape under this leg's pins: its phrase,
    its bindings, the properties the engine authored, its qualifier matches, whether a
    price-basis phrase went unread, whether the elected shape has data, the leg's quantity
    requirement (`state.quantity_requirement`, which the materialise check also reads), the
    kinds of the denominators read before bind (`state.denominator_kinds`), the
    denominator the quantity read chose (`state.named_denominator`) and the measure axes
    the status rule reads as open (`state.open_measure_axes`). It judges each alternate's
    members on the reading a question electing it gives (`_derived_reading`). A judge this
    pass built for the same elected shape under equal pins is reused
    (`state.alternate_judges`)."""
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
    for judge in state.alternate_judges:
        if judge.elected is state.shape_draft and judge.pins == pins:
            return judge
    judge = AlternateJudge(
        pins,
        state.shape_draft,
        role_keys=_place_role_keys(state),
        derive=lambda shape: _derived_reading(state, shape),
    )
    state.alternate_judges.append(judge)
    return judge


def _derived_reading(state: ResolveState, shape: ShapeDraft) -> DerivedReading | str | None:
    """The reading of `shape`, a menu shape beside the elected one (`state.capped_shapes`),
    as a question electing it gives: the shape and bindings its walk reads
    (`alternate_plan`), the breakdown copy it walks included, the role keys its places bind
    under, and the properties those bindings name (`_named_properties`). Where its plan
    drops it, the reason the guard refuses it on, so nothing counts or admits an alternate
    the walk drops. `None` for a shape off the menu, as a sibling narrowed to its stand-in
    members is, and for a breakdown of the elected shape, which keeps its bindings."""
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
    """The properties the reply drafted stray values on (`ResolveState.stray_drafts`)."""
    return frozenset(d.property_dcid for d in state.stray_drafts if d.property_dcid)


def _named_properties(
    scope: SourceScope | None, shape: ShapeDraft, provenance: Mapping[str, BindingProvenance]
) -> frozenset[str]:
    """The properties the question names on `shape` under bindings from `provenance`
    (`phase_election.NAMED_PROVENANCE`), and those a declared default fired on as open slots
    where the part's source scope names the dataset `shape` is served from
    (`_scope_names_dataset`)."""
    scope_named = _scope_names_dataset(scope, shape)
    return frozenset(
        prop
        for prop, source in provenance.items()
        if source in NAMED_PROVENANCE or (source == "when_open" and scope_named)
    )


def _scope_names_dataset(scope: SourceScope | None, shape: ShapeDraft) -> bool:
    """Whether the part's sources (`scope`) name the dataset `shape` is served from. True
    when the part includes a source (`SourceScope.named`) and the scope allows every dataset
    `shape` may answer from, the one it names, else those candidacy stamped
    (`ShapeDraft.datasets`)."""
    if scope is None or not scope.named:
        return False
    datasets = (shape.named_dataset,) if shape.named_dataset else shape.datasets or ()
    return bool(datasets) and all(dataset in scope.allowed for dataset in datasets)


def _place_role_keys(state: ResolveState) -> Callable[[ShapeDraft], RoleKeys]:
    """The role keys each shape's identity binds the query's places under and the axes they
    leave open (`entity_role_keys`), by shape id: the elected shape's as admitted and each
    bound alternate's (`state.alternate_place_roles`). A shape with no binding reads none.
    The guard elects the dataset that serves each shape under them."""
    bound = [
        (state.capped_shapes[index], roles) for index, roles in state.alternate_place_roles.items()
    ]
    if state.elected_place_roles is not None:
        bound.append((state.shape_draft, state.elected_place_roles))
    keys = {shape.shape_id: roles.role_keys for shape, roles in bound}
    return lambda shape: keys.get(shape.shape_id, RoleKeys())


def _offered_shapes(state: ResolveState, shapes: Mapping[int, ShapeDraft]) -> dict[int, ShapeDraft]:
    """Each alternate or sibling as the guard offers it (`AlternateJudge.offered`): a
    registry twin narrowed to its twin members, those matching the elected reading first,
    so it is offered as one of them (`_walk_plan`), and any other whole."""
    judge = _guard_judge(state, elected_has_data=False)
    return {index: judge.offered(shape) for index, shape in shapes.items()}


@dataclass(frozen=True)
class _AdmissionPlan:
    """The alternates candidate admission materialises beside the shape in play, decided by
    the status rule and the admission guards alone, before any read is made for them."""

    # Why each alternate the guards reject is left out, by capped-shape index: its roles
    # cannot bind the query's places, it cannot take the default scope the query gives it,
    # or it contradicts the query's wording.
    inadmissible: dict[int, str]
    # The offered alternates that pass the guards, and those within the candidate budget.
    eligible: list[int]
    alt_indices: list[int]


def _offered(state: ResolveState) -> dict[int, CandidateBasis | None]:
    """The alternates the status rule offers beside the shape in play, by capped-shape
    index in the order admission materialises them, each with its basis (`None` for one
    that rides on a refusal).

    The registry twins come first, whether or not P has data: the equivalent-indicator
    diversion serves the preferred one in P's place or lists them on P. Beside an elected
    shape with data, R follows (rule 2). Beside one without, rule 1's stand-ins re-election
    found with data follow, else the nominated readings that ride on the refusal. Before the
    elected shape is read, both cases are planned, so the walks either needs start beside
    its read. The other breakdowns of a family with no total come first, whether or not P
    has data: P is one breakdown among them."""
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
    """Apply the admission guards and the candidate budget to the alternates the status
    rule offers beside the shape in play (`_offered`), making no request.

    A shape that is not a reading of the shape in play (`alternate_guard`) is rejected
    before budget or materialisation. Registry twins pass for equivalent-indicator handling.
    A shape whose roles the query's places cannot bind, or that cannot take the default
    scope a query naming no place gives it (`state.unbindable_alternates`), is rejected the
    same way, twins included. The status rule plans over the guarded menu
    (`_plan_status`), so the guards reject here only readings a plan under other pins
    offered. The plan is made twice: before any read, and once the shape in play's data is
    known (`admit_alternates`), when a lower-ranked price basis of the same family is
    refused too on a closed price-basis axis. The budget applies once, to the eligible
    alternates in offer order, so `eligible` longer than `alt_indices` is the evidence that
    it dropped one (`CandidateSet.truncated`). Each planned alternate's basis is kept on
    the state (`ResolveState.offer_bases`).
    """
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
    """An alternate as the role-class election returned it (`walk_alternate`), with the
    query's places assigned to that shape (`place_roles.bound_after_election`)."""

    alternate: _Alternate
    roles: PlaceAssignment

    @property
    def shape(self) -> ShapeDraft:
        return self.alternate.shape


@dataclass(frozen=True)
class _WalkPlan:
    """What the walk of an alternate reads (`_walk_plan`): the shape it walks, its
    bindings, the assignment of the query's places it is walked under, where each binding
    came from (`phase_election.binding_provenance`), and what rides on the alternate the
    walk returns (`candidates._Alternate`): the properties its settling binds as the query's
    text reads them, those that bound a grouping, those its measure election forced and
    those its declared and slot defaults bound. A breakdown or a registry twin includes
    none."""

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
    """Why an alternate's plan drops it (`alternate_plan`): no walk reads it, the guard
    refuses it on this reason (`_derived_reading`), and neither the status rule nor the
    candidate budget counts it."""

    reason: str


type AlternatePlan = _WalkPlan | Drop
"""An alternate's plan: what its walk reads, or why it drops (`alternate_plan`)."""


_WalkKey = tuple[object, ...]


def _walk_key(index: int, plan: _WalkPlan) -> _WalkKey:
    """The memo key of a walk: everything `walk_alternate` reads from the request and every
    field of the plan its result includes (`candidates._Alternate`). That is the alternate,
    by capped-shape index, the members it is walked through, the dataset its shape names
    and its slots, the role keys its places bind under, its bindings with the values
    grounding narrowed out of each (`_walk_plan`), and the properties its settling binds as
    the text reads them, by a grouping, by its measure election and by a default. The
    scope is the leg's, fixed once vetting runs."""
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
    """The bindings of the alternate at `index` as the election's pipeline settles the
    reply on its shape (`phase_election.settle_shape`), writing nothing to `state`. The
    settling reads the part as it stood on entry to the election
    (`ResolveState.pre_election`), as the elected shape's does, so no install of the
    elected reading reaches it and no rule of that reading reads as engine-authored. The
    shape is the menu's as recalled (`state.capped_shapes`), so its sole options, partition
    values and breakdown read the whole population a question electing it reads. The
    drafts are the reply's as the binder wrote them (`ResolveState.reply_drafts`) and its
    stray drafts (`ResolveState.stray_drafts`), on the properties the shape declares
    (`_alternate_drafts`). The places are those assigned to the alternate (`_alternate_binder`).
    Settled once per election entry and assignment of the alternate's places
    (`ResolveState.alternate_settles`). A direction rival's places are the elected shape's
    (`ResolveState.direction_rivals`), fixed for its index within one election."""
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
    """Empty the settle and plan memos when another election has taken the place of the one
    they were made on, whose entry (`ResolveState.pre_election`) they read as
    `ResolveState.alternate_settles_entry`, and forget the alternate at `index`'s settling
    and plan when they were made under another assignment of its places than
    `state.alternate_place_roles` records: the part binds its alternates' places again each
    time it plans them (`_plan_alternates`), within one election too.

    A settling and a plan read the election's entry, the alternate's places and the reply's
    drafts, and nothing of the elected shape (`_alternate_settled`, `_alternate_plan`), so a
    copy of the elected shape installed in its place, a breakdown's among them, keeps
    both."""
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
    """The plan of the alternate at `index`, a capped shape settled on its reading:
    what its walk reads, or why it drops. The guard derives its reading from the plan
    (`_derived_reading`), and through the guard the status rule (`_plan_status`) and the
    candidate budget (`_plan_admission`) count only what the walk (`_walk_plan`) reads.
    Made once per election and assignment of its places, as its settling is
    (`ResolveState.alternate_plans`).

    The walk reads the bindings the election's pipeline settles the reply on its shape
    (`_alternate_settled`), under the places that settling binds, with the shape the
    settling leaves, naming the dataset the part is served from and narrowed to the slots
    its identity includes. A family with no total the settling offers as a breakdown walks as
    the copy a question electing the shape installs (`elect_breakdown`). A settling that
    refuses (`SettledShape.refusal`), a drafted value the question names that its shape does
    not appear in its taxonomy (`_named_unheld`), or places that refuse to bind drop the alternate. The plan
    includes the settling's records, so the alternate's Spec states the slots its measure
    election forced and its defaults bound as the same shape elected states them.

    Every reader is synchronous and reads the plan `ready_alternate_plans` made beside the
    elected shape in play, so no reader makes a plan or the read one can need."""
    _settles_beside(state, index)
    plan = state.alternate_plans.get(index)
    assert plan is not None, f"no plan made for alternate {index} (`ready_alternate_plans`)"
    return plan


async def ready_alternate_plans(state: ResolveState) -> None:
    """Make the plan of every alternate a reader can ask for (`alternate_plan`) beside the
    elected shape in play: each capped shape whose roles the query's places bind
    (`state.alternate_place_roles`) other than the elected shape and its breakdowns, whose
    readings the guard derives from no plan (`_derived_reading`). A plan already made
    under the alternate's places is kept. The settlings run off the event loop, one
    thread for the batch, and a plan whose breakdown election reads coverage
    (`_plan_reads`) is made off it too, as the elected shape's is (`_settle_breakdown`),
    the reads side by side. An alternate whose settling or plan raises drops
    (`_guarded_plan`, `_failed_optional_read`), so one alternate cannot fail the part, and
    one that lost a read on the way notes it."""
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
    """Settle each alternate at `indices` (`_alternate_settled`), by index: whether its plan
    reads coverage (`_plan_reads`), or the `Drop` of one whose settling raised
    (`_dropped_for`)."""
    settled: dict[int, bool | Drop] = {}
    for index in indices:
        try:
            settled[index] = _plan_reads(state, index)
        except Exception as exc:
            settled[index] = _dropped_for(state, index, exc)
    return settled


def _guarded_plan(state: ResolveState, index: int) -> AlternatePlan:
    """`_alternate_plan`, or the `Drop` of an alternate whose plan raised
    (`_dropped_for`)."""
    try:
        return _alternate_plan(state, index)
    except Exception as exc:
        return _dropped_for(state, index, exc)


def _dropped_for(state: ResolveState, index: int, exc: Exception) -> Drop:
    """The `Drop` of the alternate at `index`, whose settling or plan raised `exc`
    (`_failed_optional_read`)."""
    _failed_optional_read(
        exc,
        read="alternate settle",
        failure=f"part {state.variable_index}: the alternate at menu index {index} drops: "
        "its settling or plan",
    )
    return Drop(f"its settling or plan raised {type(exc).__name__}")


def _failed_optional_read(exc: Exception, *, read: str, failure: str) -> bool:
    """Record `exc`, which an optional reading beside the elected one raised, and return
    whether it lost a read. The reading drops and the elected result stands: an alternate's
    settling (`_settle_each`) or plan (`_guarded_plan`), or a stand-in's replayed election
    (`_replayed_election`). A read it lost (`degraded_reads.LOST_READ_ERRORS`) is noted as
    `read` (`note_lost_read`), so no cache stores an answer the reading is missing from only
    because a read failed, and logged at warning. Any other exception is a fault in the code,
    logged at error with its traceback. `failure` names the reading in the log line.
    Cancellation is no exception of the reading's, so it never reaches here."""
    if isinstance(exc, LOST_READ_ERRORS):
        note_lost_read(read, exc)
        logger.warning("%s lost a read: %s: %s", failure, type(exc).__name__, exc)
        return True
    logger.error("%s raised %s", failure, type(exc).__name__, exc_info=exc)
    return False


def _plan_reads(state: ResolveState, index: int) -> bool:
    """Whether the plan of the alternate at `index` reads coverage: its settling offers a
    `Candidates` breakdown whose election reads members recall missed
    (`_breakdown_unread`)."""
    settled = _alternate_settled(state, index)
    repair = settled.repair
    if settled.refusal is not None or repair is None or repair.settled is None:
        return False
    decision = repair.settled.breakdown
    return isinstance(decision, Candidates) and bool(
        _breakdown_unread(repair.settled.shape, decision)
    )


def _alternate_plan(state: ResolveState, index: int) -> AlternatePlan:
    """`alternate_plan`, made from the alternate's settling (`_alternate_settled`), which
    `ready_alternate_plans` has kept. Where `max_candidates` cuts the signatures of a
    breakdown the settling offers, `elect_breakdown` reads coverage, so this blocks then."""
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
    """The part as it stood on entry to the election (`ResolveState.pre_election`), which
    every settling reads."""
    snapshot = state.pre_election
    assert snapshot is not None  # taken on entry to `phase_election._phase_settle`
    return snapshot


def _alternate_drafts(state: ResolveState, shape: ShapeDraft) -> list[SlotBindingDraft]:
    """The reply's drafts as the binder answered, then its stray drafts, on the properties
    `shape` declares, grounded on `shape` as a reply electing it is (`bind.grounded_drafts`):
    what a reply electing `shape` would leave it. The drafts are taken before any grounding
    on the elected shape, so no rule of that grounding reaches `shape`. A stray draft on a
    property already has the same draft.

    A drafted value absent from `shape`'s taxonomy was written for the elected `shape` and does
    not transfer. A draft with no matching taxonomy value leaves its slot to the engine. A
    set retains only values present in the taxonomy. One the question's words name drops the alternate
    (`_named_unheld`)."""
    return [draft for draft, _unheld in _held_drafts(state, shape)]


def _named_unheld(
    state: ResolveState, shape: ShapeDraft, settled: SettledShape
) -> tuple[tuple[str, str], ...]:
    """The values of each draft on a property `shape` declares that no taxonomy value of
    `shape` has at all, which the question names for `shape`
    (`value_labels.named_values`), by property. A value is named when a qualifier match or
    menu choice of the alternate's settling (`settled`) covers it, or when the
    question's words spell a name of it, under the labels available to the part without a graph read
    (`value_labels.held_value_labels`). Such a draft leaves its slot to the engine
    (`_held_drafts`), so the alternate would serve every value of the slot where the elected
    answer refuses on the named one (`region.unrealisable`). The alternate is dropped
    (`_walk_plan`). A set the shape has a value of binds that value, by membership, as on
    the elected shape."""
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
    """Each reply or stray draft on a property `shape` declares, grounded on `shape`
    (`bind.grounded_drafts`), paired with values its taxonomy excludes: values grounding
    narrowed out of a set (`SlotBindingDraft.narrowed_out`), or all values of a draft that
    no taxonomy value can apply to (`measure_election.applies_value`), leaving the slot to the
    engine. These cases occur only where sets narrow during grounding (`bind.narrows_at`).
    Elsewhere, a population may lack a value without disproving it, so drafts stay as written
    and the alternate's walk decides."""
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
    """The assignment of the query's places to the alternate at `index` is the one the status
    rule reads its data on (`state.alternate_place_roles`), so its walk, its Spec and the
    status plan (`_plan_status`) read one assignment. That assignment is made after the
    election (`_plan_alternates`), with the elected shape's axis and settled direction, a
    deliberate read of the elected reading, as a direction rival's places are the elected
    shape's. A debt total's recipient stays the recipient of a by-creditor alternate. A
    stand-in's replayed election makes a separate assignment, as a fresh election does. The region record
    is the one the part as it stood on entry to the election settles for the shape asked
    for (`ResolveState.pre_election`, `place_roles.placed_roles`), so nothing is written."""
    rival = state.direction_rivals.get(index)
    if rival is not None:
        return lambda _shape: PlacedRoles(rival)
    snapshot = _election_entry(state)
    assignment = state.alternate_place_roles.get(index)
    if assignment is None:
        # A reader outside the pass's phases settles before the part assigns its alternates'
        # places, since every plan is made after `_plan_alternates`.
        return lambda shape: placed_roles(snapshot, shape)
    return lambda shape: PlacedRoles(assignment, placed_roles(snapshot, shape).region_record)


def _walk_plan(
    state: ResolveState, index: int, shape: ShapeDraft, *, elected_has_data: bool
) -> _WalkPlan | None:
    """What the walk of the alternate at `index`, offered as `shape`, reads, or `None` when
    it has no bindings to walk under.

    A breakdown of the elected shape walks under its bindings
    (`ResolveState.breakdown_rivals`), and a registry twin of the elected reading, by the
    predicate that offers it through its twin members (`AlternateJudge.is_twin`,
    `_offered_shapes`), under those of the `StatVar` it is offered as, its identity
    (`alternate_representative`, under `elected_has_data`). Each judges the whole totals
    its places offer under those bindings (`_judged_assignment`).

    Any other alternate walks as its plan says (`alternate_plan`), which is offered whole
    (`AlternateJudge.offered`), and is dropped where its plan drops it."""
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
    """The assignment the alternate at `index`, offered as `shape` and walked under
    its `bindings`, is walked under: its places with the first whole total its shape
    offers on a side they leave unnamed (`place_roles.whole_total_candidates`) whose indicators
    those bindings, named and in canonical form under that total's role keys, stand
    (`candidates._served_alternate`, `place_roles.holds_whole_total`), else its places as
    bound (`state.alternate_place_roles`). A breakdown copy's bindings keep the elected
    shape's sampled claims, which select no statistical variables until the walk confirms them."""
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
    """Start the walk of each of `shapes`, by capped-shape index and narrowed to the members
    it is offered through (`_offered_shapes`), under the bindings and the assignment it is
    walked under (`_walk_plan`), on `_WALK_POOL`, and keep each in `state.alternate_walks`
    under its `_walk_key`. A walk already kept is not started again. With no walks to run
    (`state.role_class_walks` is `None`) the election does not make any request, so nothing is
    started and `_walk` elects in place."""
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
    """Queue the walk `plan` names on `_WALK_POOL` (`walk_alternate`)."""
    return submit_with_context(_WALK_POOL, walk_alternate, **_walk_args(state, plan))


async def _walk(
    state: ResolveState, index: int, shape: ShapeDraft, *, elected_has_data: bool
) -> tuple[_Alternate, PlaceAssignment] | None:
    """The walk of the alternate at `index`, offered as `shape`, with the assignment of the
    query's places it answers under (`_walk_plan`), or `None` when it has no bindings to
    walk under or the walk drops it. The walk is the one `_start_alternate_walks` started,
    awaited however long it waits in `_WALK_POOL`'s queue, else one queued there now. With
    no walks to run the election does not make any request and runs in place."""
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
    """`alternate`, the alternate at `index` as its walk returned it, with its bindings
    narrowed on the family the walk settled (`_narrowed_on_walked`) where its menu shape's
    sets narrow on the walk (`bind.narrows_at`), which grounding left a set on as written
    (`_held_drafts`). The removed values ride on its bindings
    (`SlotBindingDraft.narrowed_out`), as a question electing the shape narrows them
    (`_narrow_to_walked`). A walk that settled nothing, a breakdown and a registry twin
    keep theirs."""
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
    """Elect each alternate's role class before anything is read for its places, and bind
    the query's places to the shape the election returns. Keyed by capped-shape index, in
    `shapes` order, without the alternates the election or the binding drops. Each shape is
    walked through the members it is offered through (`_offered_shapes`), under the
    assignment of the query's places it answers under (`_walk`).

    The mint's walk can replace a role-bearing shape with a subject-only family, or the
    reverse, so the presence read, the place context and the probe places all belong to the
    shape this returns. Every alternate is walked, whether or not it declares a flow role,
    so an offered shape lists the members its resubmit serves. The walks run beside one
    another off the event loop. A shape keeps that assignment unless the election turns it
    from role-bearing to subject-only or the reverse (`place_roles.bound_after_election`). A
    shape whose new binding refuses is dropped.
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
    """Start the presence read a role-bearing elected shape's alternates need, to run beside
    the elected shape's materialisation, and return it; `None` when none is needed or none
    was started.

    A role-bearing elected shape on a query naming no place does not make any presence read, so a
    subject-only alternate that passed the admission guards and the candidate budget
    (`plan`) has no read to ride. Every answer that reaches candidate admission needs this
    one, so it starts here, and admission awaits it (`_read_alternates_presence`). When the
    elected result ends
    the request, the read is left to finish on its pool and nothing waits for it. With
    every worker of the pool busy it is not started, and admission tries it again.
    """
    if not any(
        takes_default_scope(state.capped_shapes[i], state.alternate_place_roles[i])
        for i in plan.alt_indices
    ):
        return None
    return _submit_alternates_presence_read(state, plan.alt_indices)


def _submit_alternates_read[T](read: Callable[..., T], /, **kwargs: object) -> Future[T] | None:
    """Submit `read(**kwargs)` to `_ALTERNATES_POOL` and return it, or return `None` when
    every worker of the pool is busy. A read that stalls has one of the pool's workers
    until its source answers, and none of the default executor's, which required work runs
    on."""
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
    """`read_default_presence`, taking Earth's countries from `listing` when the read knows
    no presence yet. The listing runs on another worker of the alternates' pool, so waiting
    for it has no worker it needs, and its failure is the read's."""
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
    """Submit the presence read of `takers` and the capped shapes at `group`'s indices
    (`_presence_after_listing`, over `_group_stat_vars`) on `_ALTERNATES_POOL`
    (`_submit_alternates_read`), or return `None` when none is free. The listing of Earth's countries started on that pool beside
    the elected shape's walk (`state.alternates_listing`) gives its countries."""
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
    """Merge `presence`, a read made over the request's presence when it started, into
    `state.default_presence`, so a read made since keeps what it added."""
    if presence is None:
        return
    known = state.default_presence
    state.default_presence = presence if known is None else known.merged(presence)


async def _await_alternates_presence(
    state: ResolveState, read: Future[ConsultedPresence]
) -> AlternateUnevaluatedReason | None:
    """Await `read` and merge its presence into the request's, or return why it did not
    complete. The read was made over the presence known when it was submitted, so a read
    made since (a re-election's) keeps what it added. The read serves alternates only, so its
    failure leaves them unevaluated and the elected answer stands."""
    try:
        merge_presence(state, await asyncio.wrap_future(read))
    except READ_DEADLINE_ERRORS:
        return "timed_out"
    except (
        GraphInfraError,
        errors.GraphReadError,
        errors.GraphCapExceededError,
    ):
        return "upstream_error"
    return None


async def _read_alternates_presence(
    state: ResolveState,
    shapes: Mapping[int, _Taker],
    *,
    group: Sequence[int],
) -> dict[int, AlternateUnevaluatedReason]:
    """Read the presence the alternates in `shapes` need for their default scopes, and
    return the indices left without it, in order, each with the reason.

    `shapes` has each alternate by capped-shape index as the role-class election returned
    it, with its bindings and the places bound to that shape (`_walked_alternates`), so the
    read covers the statistical variables the alternate is probed through (`_group_stat_vars`). The read started beside a role-bearing
    elected shape's materialisation (`state.alternates_presence`) is awaited first. Presence
    the request still lacks is read over those shapes and the rest of `group`, the shapes a
    widened search may add, on `_ALTERNATES_POOL`
    (`_submit_alternates_presence_read`), and the answer waits for it as for a read in
    like any other read.

    The read is optional: it serves alternates only. One rule covers every way it can fail
    to complete. With every worker of the pool busy it is not made (`no_capacity`). A
    presence source that fails gives `upstream_error`, and one that times out `timed_out`.
    The failure is recorded on the pass (`state.alternates_presence_failure`), and the
    pass tries no other optional presence read after it, whichever alternates it would have
    served; the UN System pass starts from a fresh state and reads its upstream, so it
    reads independently. Each alternate whose default scope the read would give is returned and
    recorded in `state.unevaluated_alternates`. The pass's result states them
    (`alternates_unevaluated`) and stays out of the response cache.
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
    """The currencies a `unit_not_resolved` refusal offers for `refusal`, the unit text's
    unresolved reading, the first `SEARCH_MAX_UNIT_ALTERNATIVES` of them."""
    return tuple(
        UnitAlternative(currency=a.currency, label=a.label)
        for a in refusal.alternatives[:SEARCH_MAX_UNIT_ALTERNATIVES]
    )


# Completes a constant-price phrase under a `series`-code pin without reading the
# conversion tables. The completed request is refused.
_PINNED_PART_BASE_YEAR = 2000


async def _phase_facet_requests(state: ResolveState) -> RegionResult | None:
    """Bind parsed-door unit text or return its terminal refusal.

    Resubmit calls have no unit text. Expressible unit requests continue with narrowed
    facets. Parse errors and unsupported units terminate here.

    A part whose `series` code pins a unit (`SeriesCodeMembers.unit`) binds the unit facet to
    the pin (`_bind_code_unit`). Unit text whose stated members agree with the pin adds
    nothing (`_states_pin`), and unit text stating another currency or constant prices
    refuses `source_code_not_held` with cause `unit`, since the code identifies its `StatVar` in
    one unit and serves it as published.
    """
    pin = state.source_code.unit if state.source_code is not None else None
    # Unit parse failures return ``unit_not_resolved`` or ``unit_request_unsupported``. The
    # binder emits only ISO codes and role shapes, every one expressible, and a bound unit
    # narrows later reads. Completion reads the conversion tables' base year only
    # for a constant-price phrase that names no year, off the event loop because the first
    # such read in a process goes to the graph.
    if state.unit_text is not None:
        graph, deadline = state.graph, state.deadline
        # A pinned part completes with a stand-in base year, since `_states_pin` refuses
        # stated constant prices whatever year completes them.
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
            refused = state.no_data(
                "unit_not_resolved",
                llm_usage=state.var_usage,
                unit_alternatives=unit_alternatives(unit_outcome),
            )
            # A stored code's part refuses `source_code_not_held` instead, which reads no unit.
            if refused.no_data_reason != "unit_not_resolved":
                return refused
            return dataclasses.replace(refused, unit_bound_roles=bound_roles)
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
            _unit_request = state.unit_request = IdentityUnitRequest(
                currency=unit_outcome.currency,
                prices=unit_outcome.prices,
                base_year=unit_outcome.base_year,
            )
            state.bound_unit_outcome = unit_outcome
            # Use the literal predicate for display facets and coverage. Observation fetches
            # use the request-aware election so converted native facets remain eligible.
            state.unit_facet_filter = {
                "unit": FacetAxisFilter(
                    predicate=lambda f: (
                        f.unit is not None
                        and _unit_satisfies(
                            state.graph, _unit_request, f.unit, deadline=state.deadline
                        )
                    )
                )
            }
    if pin is not None:
        _bind_code_unit(state, pin)

    # Read the optional outcome from state after the unit-text branch.
    _bound_unit_outcome = state.bound_unit_outcome

    # Share bound axes and request basis across candidate and single-shape observation fetches.
    _bound_facet_axes: dict[str, FacetBasis] = (
        {"unit": "bound"} if _bound_unit_outcome is not None or state.code_unit is not None else {}
    )
    state.bound_facet_axes = _bound_facet_axes
    _unit_request_basis = state.unit_request_basis = (
        _bound_unit_outcome.request_basis if _bound_unit_outcome is not None else None
    )

    return None


def _states_pin(outcome: BoundUnitRequest, pin: UnitPin, *, places: Sequence[str]) -> bool:
    """Whether the bound unit text `outcome` names what the code pin `pin` names, judged on
    the members the text states (`BoundUnitRequest.request_basis`): a currency or price
    basis `UnitDefaultPolicy` filled is unstated and conflicts with no pin. Stated
    constant prices never match, since a pin names its currency at current prices.

    A stated currency matches a unit dcid when it is the pin's (`nominal_currency`: "in US
    dollars" states `CurrencyUSD`), and a role-shaped currency ("in local currency") matches
    it when the loaded conversion catalogue identifies the pin's currency the national currency
    of every place in `places`, the places the part names (NGDPD for the United States). A
    stated currency matches a national-currency pin as the role-shaped currency of the pin's
    role, or as an ISO code the catalogue identifies the national currency of every place in
    `places` ("in Kenyan shillings" for Kenya). Reading the catalogue with none loaded raises
    a retryable `EngineInfraError`."""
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
    """Whether the loaded conversion catalogue identifies the ISO code `currency` the national
    currency of each of `places`, false for no places or no currency. With no catalogue
    loaded, raises a retryable `EngineInfraError`."""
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
    """Bind the part's unit facet to its `series` code's pin, served unconverted
    (`source_code.pin_binding`). Every read of the part already has the pin's facets
    (`pipeline._unit_hold`)."""
    state.code_unit = pin_binding(pin)


type _MaterialiseOutcome = Materialised | NoDataDraft | MaterialisedCandidates | UnsupportedDraft


@dataclass(frozen=True)
class _ElectedRead:
    """The elected shape's read (`_materialise_task`): the place context it was read in, its
    outcome, and the provider reading elected before it (`reading.elect_reading`), None
    where the part's identity counts no total with a bilateral source."""

    place: PlaceContext
    outcome: _MaterialiseOutcome
    reading: ReadingDecision | None
    cluster_currency: str | None = None


def _cluster_hold(
    state: ResolveState, shape: ShapeDraft, target: PlaceContext | UnsettledPlace
) -> CurrencyHold | None:
    """The facets selected by the elected read when its statistical variables form one twin cluster naming a
    currency and the facets they have at the part's places report it beside others
    (`facets.cluster_currency`), read before the answer is: every read of the answer then
    sees only facets in that currency, so its window gap, year span and coverage are that
    currency's. None when the request binds a unit or its `series` code pins one, for a
    role-bearing shape, or places not yet bound. The read restricts cluster members to
    the currency and leaves any other `StatVar` the read reaches whole (`CurrencyHold`)."""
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
    """Start materialising the elected shape over `state.bindings` off-thread
    (`_elected_read`), and return its read. A shape whose place sets are not decided
    settles them on this read. Any other shape is read in the context it was installed
    with."""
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
    # Match the observation fetch's ``needs_dates=True`` cache key when a preview is enabled,
    # including dateless queries. The context scope applies only to this task.
    with force_full_facets(state.include_observations or state.stream_observations):
        return asyncio.create_task(asyncio.to_thread(read))


def _elected_read(
    state: ResolveState,
    shape: ShapeDraft,
    bindings: Sequence[SlotBindingDraft],
    target: PlaceContext | UnsettledPlace,
    *,
    presence: ConsultedPresence | None,
) -> _ElectedRead:
    """`shape`'s read under `bindings` at `target` (`_ElectedRead`), on a worker thread.

    A target whose place sets are unsettled settles them on this read
    (`place_context.settle_sets`): it is materialised at a set's node and, where the node
    has no data in the years asked for, at the set's members, from one facet read.

    Each read elects its provider reading first, at the place it tries, and reads the
    composite the reading names within its population (`reading.ElectedReads`), so a part
    that settles on a composite is read once, as a resubmit of the composite reads it. The
    read the sets settle on includes its election, and the place it was read at stays as
    the request named it: a total the composite binds on an axis the part leaves out enters
    the read's entities alone (`reading.ReadBinding`). A twin cluster's currency has the
    read's facets (`_cluster_hold`).
    """

    def read(
        read_at: PlaceContext, facet_batch: FacetBatch | None, read_binding: ReadBinding
    ) -> _MaterialiseOutcome:
        return run_materialise(
            shape,
            with_where(bindings, read_at),
            read_binding.entities(shape, read_at),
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
    """No table serves the part under the bindings an unbinding leaves. `result` is its
    refusal (`phase_election._settle_served_dataset`)."""

    def __init__(self, result: RegionResult) -> None:
        super().__init__(result.no_data_reason)
        self.result = result


async def _unbind(
    state: ResolveState, unrealisable: BoundValuesUnrealisable, role_keys: RoleKeys
) -> RegionResult | None:
    """Unbind values of `unrealisable` (`unbind_unrealisable`) and settle the dataset the
    part is served from again under what remains, returning the refusal of a part no table
    then serves. The dataset is named from the bindings wherever the index decides the
    part's membership (`measure_election.part_source`), and a query the index did not decide
    can be one it decides once a value on a property no index row declares is unbound.
    On a part a table serves, the query records no rating reads are read again over the
    bindings so settled (`_resettle_unbound_part`), as binding repair keeps them: "female"
    in "female aged X" reads no bound code once Sex=Female is unbound."""
    unbind_unrealisable(state, unrealisable)
    return await _resettle_unbound_part(state, role_keys)


def _narrow_to_walked(state: ResolveState, role_keys: RoleKeys) -> None:
    """Narrow the elected shape's bindings on the family the walk settled
    (`_narrowed_on_walked`), and record each value removed as a requirement that does not
    refuse (`phase_election.require_narrowed_out`). With no family settled
    (`ResolveState.walked` is None), or on a shape whose sets narrow at grounding
    (`bind.narrows_at`), the bindings stay."""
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
    """`bindings` with each set of two or more values on a slot of `recalled`'s taxonomy
    narrowed to values present in the family settled by the walk
    (`walked_shape.sv_arc_facts`, `measure_election.applies_value`), where one is and not all
    are, the walk keyed to the query binding those (`WalkedMembers.binding`), and the
    values removed by property. This is grounding's narrowing (`bind.narrowed_to_held`),
    which on a shape whose sets narrow on the walk (`bind.narrows_at`) leaves a set
    as written, since a member the taxonomy lacks may have the value. The walk read the set
    as bound, so every member it settled has a value left. The removed values ride on the
    binding (`SlotBindingDraft.narrowed_out`)."""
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
    """The properties of the claims a recall sample alone backs
    (`phase_election.sampled_claims`) that the family the walk settled refutes, once each
    claim it confirms is not marked sampled.

    The walk read each claimed slot open (`phase_election.without_sampled_claims`), and its
    family (`ShapeDraft.sv_arc_facts` of the shape it settled) confirms a claim when every
    member asserts the claimed value (`sole_shared_value`), the rule a claim on a complete
    population meets at settle. A confirmed claim keys the walk (`ResolveState.walked`) to
    the query binding its value (`WalkedMembers.binding`): every walked member asserts it,
    so the walk of that query settles the same members, and the identity minted under the
    bindings reads them (`stated_members`). With no family settled (`ResolveState.walked`
    is None), every claim stands on its sample."""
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
    """Unbind each slot of `refuted`, claims a recall sample backed and the walked family
    refutes (`_judge_sampled_claims`), and settle the part again as an unbinding does
    (`_resettle_unbound_part`). The request's words never named the value, so the answer
    records no requirement and names no departure for it."""
    state.bindings = without_values(state.bindings, refuted)
    state.forget_bound(refuted)
    return await _resettle_unbound_part(state, role_keys)


async def _resettle_unbound_part(state: ResolveState, role_keys: RoleKeys) -> RegionResult | None:
    """Settle the dataset the part is served from under the bindings an unbinding leaves,
    returning the refusal of a part no table then serves. On a part a table serves, the
    query records no rating reads are read again over the bindings so settled
    (`phase_rank_bind._query_records`). Coverage is judged once, on what the read then
    serves (`phase_election.judge_coverage`), or before the refusal of a part no table
    serves."""
    if (refused := await _settle_served_dataset(state, role_keys)) is not None:
        return refused
    record_reading(state, _query_records(state))
    return None


async def _run_materialise_task(state: ResolveState) -> _MaterialiseOutcome:
    """Run materialisation off-thread and time it, and install the place context the
    elected shape's place sets settle to (`_materialise_task`). Bound values that together
    match no member lose a minimal set and the shape is resolved again
    (`unrealisable.unbind_unrealisable`) until its bindings can be read, over a presence
    read that covers what the resolve under the new bindings reads (`_cover_unbound`).

    Raises `PlaceSetTooLargeError` when the places the sets settle to exceed the bound on
    the places a Spec binds, and `_RelaxedPartRefused` when no table serves the part under
    the bindings an unbinding leaves (`_unbind`)."""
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
        # Cancel and await unfinished materialisation so cancellation cannot detach it.
        if not materialise_task.done():
            materialise_task.cancel()
            await asyncio.gather(materialise_task, return_exceptions=True)
    state.timing["materialise"] = now_ms() - t0
    await _emit_step(
        state.emit,
        state.variable_index,
        "materialise",
        ms=state.timing["materialise"],
    )
    return mat_result


async def _cover_unbound(state: ResolveState) -> None:
    """Top `state.default_presence` up, off-thread, with the scopes the elected shape's
    resolve under `state.bindings` reads and the read made under its earlier bindings lacks
    (`presence_covering`). Unbinding can widen the served members of a catalogue-family shape past the ones
    that read covered. Nothing is read off a default scope."""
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
    """Return the members `shape` stands for (`shape_population_arcs`) that assert every
    property `bound_values` binds, at a bound value, with their arcs.

    A qualifier variant measures the elected quantity only when it keeps the elected
    bindings: nominal GDP beside inflation-adjusted GDP both include
    ``activitySource=GrossDomesticProduction``, and GNI at purchasing power parity includes
    another value. No bound value admits every member.
    """
    return {
        sv: arcs
        for sv, arcs in shape_population_arcs(shape).items()
        if all(read_constraints(arcs).get(prop) in values for prop, values in bound_values.items())
    }


def _stand_in_members(shape: ShapeDraft, bindings: Sequence[SlotBindingDraft]) -> dict[str, dict]:
    """The members of the stand-in `shape` that keep the elected `bindings`, with their arcs:
    those asserting every property a binding the request named binds at a bound value
    (`_members_holding_bound_values`), and no value other than the one a value the request
    did not name binds (`sole_option_properties`). Such a value is the elected family's
    description of itself, so a member stating nothing on its property reads the same
    quantity another way: the IDS gross national income states its income as
    ``economicActivityType`` beside the Atlas method's ``activitySource=GrossNationalIncome``."""
    unnamed = sole_option_properties(bindings)
    asked = bound_values_from_bindings([b for b in bindings if b.property_dcid not in unnamed])
    sole = bound_values_from_bindings([b for b in bindings if b.property_dcid in unnamed])
    return {
        sv: arcs
        for sv, arcs in _members_holding_bound_values(shape, asked).items()
        if all(read_constraints(arcs).get(prop) in (None, *values) for prop, values in sole.items())
    }


def _stand_in_indices(state: ResolveState) -> list[int]:
    """The capped-shape indices of the readings status rule 1 tries in the elected shape's
    place when it has no observations at its places, in the order the rule takes them: its
    equivalent readings, then its measurement-qualifier siblings that keep the elected
    bindings (`_stand_in_members`). Each passes the alternate guard
    (`AlternateJudge.inadmissible`) judged beside an elected shape without data, so no
    default price basis is imposed, within the candidate budget. A part with a registry twin
    of the elected shape takes none: the equivalent-indicator diversion answers with the twin
    (`candidate_collapse._apply_twin_diversion`). They depend on the elected shape and the
    bind step alone, so they are known before any read."""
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
    """Each re-election sibling (`state.reelection_siblings`) by capped-shape index, whole as
    the menu recalled it, so its walk selects the members its settled bindings select
    (`_walk_plan`), as a question electing it would, and none the elected bindings alone
    keep.

    A sibling spanning a ratio family's classes is first put on the class its query elects
    (`on_elected_ratio_class`), the query of its five-tuple under the elected bindings and
    the role keys of its place assignment (`state.alternate_place_roles`), so the class
    follows from the query and the index alone. A sibling whose roles cannot choose between
    the ratio and its twin is left out, as its walk would drop it
    (`candidates.walk_alternate`). Its walk elects the class again under its settled
    bindings (`alternate_plan`)."""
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
    """Status rule 1's stand-ins (`state.reelection_siblings`) when the elected shape has no
    observations at its places (``has_data=False``, ``available_at_place=False``): its
    equivalent readings, then its measurement-qualifier siblings.

    Each stand-in's members are settled first by the mint's walk (`_walked_alternates`), so
    one that answers lists the members its resubmit serves, and
    ``_materialise_alt_shapes`` then prewarms facets and resolves them. Each settles independently
    place sets on its read, for the shape the election returned (`_place_contexts`,
    `place_context.settle_sets`), or takes the default scopes of its statistical variables when it is
    subject-only and the query names no place. The elected shape's presence read covers
    the scopes of the stand-ins' recalled members (`_phase_place_bindings`), so a read is
    made here only for a stand-in whose walk replaced its members, or for the members a mint
    serves (`_group_stat_vars`) of one narrowed from catalogue-family members past its
    recalled ones. Stand-ins with separate probe places are read concurrently, so their
    facet reads take one serial step between them.

    The first equivalent reading with data answers. Otherwise a qualifier sibling whose walk
    elects a shape of the elected shape's role class (`status_rule.shares_role_class`)
    stands in: one with data answers, and several are offered as candidates without the
    elected shape, kept as `state.sibling_candidates`, which candidate admission takes in
    place of materialising them (`admit_alternates`). An answering stand-in is elected
    afresh in place of the elected shape (`_replayed_election`). A fork of the part at
    election entry elects it from the same reply and runs the election's phases and read,
    and the part adopts the fork (`ResolveState.adopt`), so it states what a question
    electing the stand-in states, and warns `elected_shape_no_data` after its place
    warnings. A fork that refuses, raises a refusal, settles elsewhere or reads no data is
    logged as an error, one that loses a read is noted and logged at warning
    (`_ReplayLostRead`), and either way the elected shape's no-data result stands. The fork
    elects the stand-in outright (`ResolveState.replayed_index`), and its status rule takes
    the shapes this request read empty (`ResolveState.read_empty`) as confirmed absences:
    the elected shape, and each stand-in whose probe read completed without data. A
    stand-in the probe did not read, or whose probe lost or cut a read, confirms no
    absence (`_read_empty`).
    Its `elected` starts as the stand-in's draft label and becomes the shape label of the
    Spec built for the stand-in, on the definite path and among candidates alike
    (`ResolveState.state_reelected_reading`). A part refused before any such Spec is built
    keeps the draft label.
    A winner whose members the walk left unsettled states it once its result is read
    (`interpret_materialised`). Blocked or empty probes leave the result and the place
    context unchanged.
    """
    _sibling_shapes = _sibling_shapes_of(state)
    # A sibling's members are settled before its places, presence and context, which belong
    # to the shape it is answered through.
    _walked = await _walked_alternates(state, _sibling_shapes, elected_has_data=False)
    # A qualifier sibling stands in only as a reading of the elected shape's role class, as
    # its walk elects it. An equivalent reading of the five-tuple stands in whatever its
    # role class.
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
    # Siblings sharing probe places share one materialise call, so its facet prewarm covers
    # them in one read, and the calls of separate probe places run side by side.
    by_scope: dict[tuple[str, ...] | None, list[tuple[int, _Alternate, UnsettledPlace]]] = {}
    for (i, walked), place in zip(_walked.items(), places, strict=True):
        try:
            # Grouping decides nothing. The stand-in's reading consults these scopes again.
            with recording_degraded_reads(detached=True):
                scope = place.unread().probe_dcids
        except PlaceSetRefusedError:
            # A sibling that cannot bind its places is not probed or offered.
            continue
        by_scope.setdefault(scope, []).append((i, walked.alternate, place))
    facet_reads = _FacetReads(state.graph)
    # The probes read facets with the date need the elected shape's read has
    # (`_materialise_task`), so a stand-in's replayed election is served what its probe read
    # (`_FacetReads`). Each task takes the block's context as it is created.
    with force_full_facets(state.include_observations or state.stream_observations):
        probes = [
            asyncio.ensure_future(
                asyncio.to_thread(
                    _materialise_alt_shapes,
                    [alternate for _, alternate, _ in members],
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
    # Each stand-in's reading, its record, by menu index.
    readings = dict(
        sorted(
            (i, record)
            for members, _scope_read in zip(by_scope.values(), _scope_results, strict=True)
            for (i, _, _), record in zip(members, _scope_read.consulted, strict=True)
        )
    )
    # The role-class election can replace a sibling's shape, so its group key, which the
    # election leaves unchanged, maps a result back to its menu index.
    _index_by_group = {
        reading_key(walked.shape, walked.alternate.bindings): i for i, walked in _walked.items()
    }
    # An over-cap sibling is unevaluated. Keep the elected no-observations result rather
    # than treating that sibling as disproven or surfacing a cap refusal. It stands whatever
    # the stand-ins read.
    if any(_scope_read.blocking is not None for _scope_read in _scope_results):
        _carry_readings(readings, compared=())
        return mat_result
    _with_data = {
        _index_by_group[reading_key(cand.shape, cand.bindings)]: cand
        for _scope_read in _scope_results
        for cand in _scope_read.candidates
    }
    # The first equivalent reading with data answers, compared in menu order, so the
    # equivalents ahead of it, which showed none, decided the choice with it. Failing one, a
    # lone qualifier sibling with data answers, and several are offered; either outcome
    # compared every stand-in, as does keeping the elected result when none has data.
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
            # The probe read data that the stand-in's election does not. The two
            # disagree about one shape, so the elected shape's no-data result stands.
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
    """The menu indices this request read empty, for a stand-in's replayed election
    (`ResolveState.read_empty`): the elected shape, and each stand-in whose probe read
    (`readings`) completed with no data. A probe that lost or cut a read (`DegradedReads.reads`,
    `DegradedReads.cut`) did not find any data on a partial read, which confirms no absence."""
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


# The refusals a replayed election of a stand-in can raise that leave the elected shape's
# no-data result standing (`_replayed_election`): a refusal of the whole request, a place
# set the stand-in cannot read, and a relaxed part refused. A read the fork loses, past the
# deadline among them, is a lost read (`degraded_reads.LOST_READ_ERRORS`).
_REPLAY_REFUSALS: Final = (
    DefaultScopeIndexSourcedError,
    *RATE_TABLE_REFUSALS,
    PlaceSetTooLargeError,
    PlaceSetNotAdmittedError,
    _RelaxedPartRefused,
)


class _FacetReads:
    """The part's graph, keeping the facets each `observation_facets_batch` read returns for
    each `StatVar`, place and date need, and passing every other call through. A view that
    `serves` answers a read of pairs all cached from its earlier reads, with no request, as the
    live client's observation cache does (`dfo_data_tools.datacommons.graph.client.GraphClient.observation_facets_batch`),
    and reads any other through the graph.

    A stand-in's probe reads through a view that keeps without serving: its first read is
    the facet prewarm, which warms the live cache for the read that follows. Its replayed
    election reads through the serving view (`served`), so its materialise read of the
    stand-in's members at the places the probe read them does not make any request."""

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
        """A view of the same graph and cached facets that serves cached reads."""
        return _FacetReads(self._graph, held=self._held, lock=self._lock, serves=True)

    def observation_facets_batch(
        self, stat_vars: list[str], entities: list[str], *args: Any, **kwargs: Any
    ) -> dict[str, dict[str, list[Facet]]]:
        """This `_FacetReads` view implements `EngineGraphClient.observation_facets_batch`.
        Serve cached facets only when the view serves and every pair is cached.
        Otherwise read through the graph, cache the returned facets, and return them.
        Cache keys include whether the graph read needs dates, including when a block forces
        full facets (`force_full_facets`), as in the live client's cache."""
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
    """A replayed election that lost a read (`degraded_reads.LOST_READ_ERRORS`), noted as a
    lost read where it was caught (`_replayed_election`, `_failed_optional_read`)."""

    error: str


async def _replayed_election(
    state: ResolveState,
    index: int,
    *,
    facet_reads: _FacetReads | None = None,
    read_empty: frozenset[int] | None = None,
) -> ResolveState | str | _ReplayLostRead:
    """The part electing the stand-in at capped-shape `index` in place of the elected
    shape, as a question electing it would, made as a fork of the part as it stood at election entry
    (`ResolveState.pre_election`) whose kept reply elects `index` (`elect_reply`), run through
    settlement, place binding, facet requests and the materialise read. The fork tries no stand-in
    as a separate replay. `_phase_materialise` does not run on the part and the replay emits no
    progress events. Returns
    the fork when its read has data, else why it does not answer: a phase refused, the election
    settled on another index, the read has no data, or the fork raised. Any error the fork raises
    leaves the elected shape's no-data result standing. A refusal a replay expects
    (`_REPLAY_REFUSALS`) notes nothing. Any other error is recorded as a failed optional reading
    (`_failed_optional_read`). A read the fork loses, a graph read the probe did not make failing or
    a deadline crossed inside the fork, is noted and returns `_ReplayLostRead`, so no cache stores
    the no-data answer a later request may answer with the stand-in's data.

    The fork skips a recursive materialise phase and emits no progress events. Its
    materialise read uses facets from the stand-in's probe (`facet_reads`). Other phases
    keep their deadline handling, so the clock alone does not discard a stand-in whose
    probe found data.

    The fork starts and cleans up its reads: its member walks, its alternates' presence read
    and a listing of Earth's countries it started in the pass's `countries_listings`.
    Every exit that does not return any fork, cancellation included, cancels them
    (`_cancel_fork_reads`). The fork records its lost reads and consulted scopes in a
    separate record: a fork that answers hands both to the part (`attach`), and one
    that does not its lost reads alone, as a reading the outcome passed over does
    (`degraded_reads.carry`).

    `elect_reply` grounds the reply's drafts on the stand-in as the binder wrote them, with
    no house policy's move. This is the same grounding `bind.ground_bind_output` gives a
    reply electing it, which is what the replay harness takes as a fresh election of it.

    `_replayed_phases` temporarily swaps in `facet_reads` only for
    `_run_materialise_task`, then restores `fork.graph` in a `finally` block. Other reads
    use the fork's graph.

    The fork elects `index` outright (`ResolveState.replayed_index`,
    `phase_election._elected_index`), with no menu rank tie-break. The probe chose the
    stand-in on its read, and the rank would send the fork to the first shape stating
    the same reading, which the probe read empty or never read.

    `read_empty` has the menu indices this request read empty (`ResolveState.read_empty`),
    the elected index alone by default, which the fork's status rule takes as confirmed
    absences (`_plan_status`)."""
    snapshot = state.pre_election
    assert snapshot is not None  # `_phase_settle` takes it before any read
    fork = snapshot.fork()
    fork.emit = None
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
    """Run `fork`'s election of `index` (`_replayed_election`) and return why it does not
    answer, or `None` when its read has data. Only the materialise read goes through
    `facet_reads`, and the fork's graph is back in place when this returns."""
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
    """Cancel every read `fork` started that the part `state` does not retain, as the pass
    does for reads started by the pass when it ends (`pipeline._cancel_queued_reads`): member walks and
    alternates' presence read, its related-measures reads and a listing of Earth's countries
    it started in the pass's `countries_listings`, which goes back to the listings
    the listing references saved in `held_listings` when the fork began. A read still queued never runs,
    and a running one finishes on its worker with its result dropped."""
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
    """Include each stand-in reading's record into the part's (`degraded_reads.carry`): every
    lost read, and the scopes consulted by the readings at `compared`, those the outcome's
    rule compared. A reading the rule never reached did not shape the final reply."""
    compared = frozenset(compared)
    for i, record in readings.items():
        carry(record, consulted=i in compared)


async def _phase_materialise(state: ResolveState) -> RegionResult | None:
    """Materialise the elected shape, settling its place sets on that read, try status
    rule 1's stand-ins when it has no observations at its places
    (`_reelect_zero_observation_sibling`), and apply per-capita denominator precedence. A part whose
    model declined every admissible reading refuses with the one it named instead, before
    any read (`_declined_refusal`)."""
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

    # Classify terminal outcomes and append the answering result's warnings, after any
    # re-election, so they describe the shape in ``state.shape_draft``.
    state.opposite_labels = memoised_labels(state.label_dcids)
    outcome = interpret_materialised(
        mat_result,
        boundary_roles=state.place.roles.roles,
        label_of=state.opposite_labels,
        warnings=state.warnings,
        unnamed_wholes=state.place.roles.unnamed_wholes,
    )
    # A discovered scope exceeding its year limit is unsupported. Handle it before data checks.
    if isinstance(outcome, UnsupportedMaterialise):
        return _unsupported(
            state,
            outcome.code,
            pointer=outcome.pointer,
            detail=outcome.detail,
            llm_usage=state.var_usage,
        )

    # Role-index declaration mismatches return bare no-data. Attach the elected identity
    # through the shared role-incompatible result to preserve it downstream.
    if isinstance(outcome, NoDataMaterialise) and outcome.reason == "role_incompatible":
        return await _role_incompatible_no_data(state)

    # Read the answer over the context its result settles: every later probe and the preview
    # bind a discovered scope's members, on the axis the scope reports, including origin-only
    # scopes, or the default scope of the statistical variables the answer serves.
    # The open axes narrow to those the elected members serve, and the shape declares their
    # roles.
    if isinstance(mat_result, Materialised):
        state.place = settle_place(state.place, mat_result, state.warnings)
        state.shape_draft = settled_shape(state.shape_draft, mat_result)

    # Preserve no-data precedence. ``no_matching_slice`` and ``variable_not_resolved`` win.
    # Otherwise an elected shape that does not serve the leg's quantity
    # (`quantity.serves_quantity`: an amount, or a share of GNI, for "aid per capita"; a
    # dollar level for "debt to GDP ratio". A share of GNI for "debt to GDP") outranks
    # ``no_observations`` or base-measure data.
    if not serves_leg_quantity(state, state.shape_draft):
        # Defer a place-less missing slice (no member asserts every bound value, so no
        # availability verdict exists) so the pipeline can mint ``no_matching_slice`` with
        # its flagged match. A bound member without data is no missing slice.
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
            # An alternate the fan-out admits serves the quantity, so the fan-out runs, and
            # the refusal waits for an outcome in which no reading that serves it survives
            # (`refuse_unserved_quantity`).
            state.quantity_refusal = mat_result
            return None
        if _slice_mint_pending and _elected == "no_matching_slice":
            # The single-shape path attaches the flagged match after Spec assembly.
            state.force_single_shape_path = True
        elif _elected == "denominator_not_available":
            return await _denominator_refusal(state, mat_result)
        else:
            return state.no_data(_elected, llm_usage=state.var_usage)

    return None


def serves_leg_quantity(state: ResolveState, shape: ShapeDraft) -> bool:
    """Whether `shape` serves the leg's quantity: every form it names and the denominator
    the quantity read chose (`quantity.serves_quantity`)."""
    return serves_quantity(
        state.quantity_requirement, state.named_denominator, shape, state.denominator_kinds
    )


async def refuse_unserved_quantity(state: ResolveState) -> RegionResult | None:
    """The `denominator_not_available` refusal the materialise gate deferred to the
    fan-out (`state.quantity_refusal`), once no reading that serves the quantity survived
    it (`serves_leg_quantity`). `None` when the gate deferred nothing."""
    if state.quantity_refusal is None:
        return None
    return await _denominator_refusal(state, state.quantity_refusal)


def note_denominator_unverified(
    state: ResolveState, shape: ShapeDraft, *, spec_id: str | None
) -> None:
    """Warn `denominator_unverified` when `shape`, a shape the answer serves, is not
    checked against the denominator the question names (`quantity.check_denominator`):
    it states its base only in its name, or it divides by a base the quantity read
    matched to none of the listed ones. The warning includes the `spec_id` of the spec
    `shape` answers through, definite or candidate."""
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


# The words for the base a schema-term denominator names (`quantity.schema_denominator_kind`).
_SCHEMA_BASE_WORDS = {"person": "people", "area": "land area"}


def _denominator_name(state: ResolveState, arc: str) -> str | None:
    """The name of the base `arc` divides by: words for a schema term, else the graph's
    name for the `StatVar` (`state.denominator_reads`), `None` when the graph gives none."""
    if (kind := schema_denominator_kind(arc)) is not None:
        return _SCHEMA_BASE_WORDS.get(kind)
    read = state.denominator_reads.get(arc)
    return read.name if read is not None else None


def denominator_unverified_warning(
    named: NamedDenominator, *, divides: bool, arc_name: str | None, spec_id: str | None
) -> Warning:
    """Describe an answer the search could not check against the denominator the question
    names, `named`, quoting the question's words for it. An indicator that `divides` by a
    stated base, `arc_name` when known, names that base beside it; any other indicator
    states no base, so only its name says whether it divides by the named one."""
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
    """Refuse with the reading the bind model named as nearest when it declined every
    admissible one (`ResolveState.declined`), standing in as the elected shape with its
    bindings and places settled. A reading that fails the form the question names refuses
    ``denominator_not_available`` (`_denominator_refusal`), and one that cannot bind a code
    the question names refuses ``qualifier_not_bound``, naming the terms its flagged
    match's trace leaves unmet (`requirements.settle_answer`), those codes among them
    (election vetting records them). Either flags the reading, with its level reading as
    nearest_real, and states as open the axes the frame asks every member of that its
    members declare a role on (`_declined_open_roles`), as its definite answer would."""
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
    """Refuse ``qualifier_not_bound`` on the elected answer, `state.shape_draft` read under
    `state.bindings`, when a read raised a refusal of the whole request before the answer
    was served (`pipeline._run_phases`). The elected answer leaves terms unmet, so the
    part answers nothing on that indicator and the indicator refuses no request. The refusal
    stands in for definite assembly's (`phase_answer._assemble_carve_outs`): it flags the
    elected answer with its bindings and places settled, as `_declined_refusal` does, and
    names the terms its trace leaves unmet (`requirements.settle_answer`)."""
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
    # No materialise result names the elected members, which tell this refusal from one that
    # elected nothing and flags the nearest reading (`_declined_refusal`).
    return dataclasses.replace(
        refusal,
        elected_stat_vars=refusal.elected_stat_vars or named_members(state.shape_draft, members),
    )


def _unread_answer_members(state: ResolveState) -> tuple[list[str], tuple[RoleAxis, ...]]:
    """The members a flagged match of the elected answer names when no read served it: those
    the settled bindings select, not the family (`_members_holding_bound_values`), with the
    open axes they declare a role on (`_declined_open_roles`)."""
    holding = _members_holding_bound_values(
        state.shape_draft, bound_values_from_bindings(state.bindings)
    )
    return list(holding), _declined_open_roles(state, holding)


def _declined_open_roles(state: ResolveState, members: Mapping[str, dict]) -> tuple[RoleAxis, ...]:
    """The flow axes the frame asks every member of (`Frame.open_roles`) on which some of
    `members` (each with its arcs), else some member the declined shape stands for
    (`shape_population_arcs`), declares a role. No read settles them, so a recipient-only
    reading states no open creditor."""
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
    """Refuse ``denominator_not_available`` with the elected shape as the flagged match,
    naming the statistical variables materialise elected (`mat_result`), else `members`, else every
    confirmed member of the shape, its level reading as nearest_real (`_level_relaxation`),
    and the denominator the question named beside the one the flagged match divides by. The
    flagged match keeps the open axes materialise confirmed the elected members declare
    (`Materialised.open_axes`, `NoDataDraft.open_axes`), else `open_roles`, so "external debt per capita by
    every creditor in Kenya" flags a by-creditor reading. A shape with no level relaxation,
    such as one that is already a level, has no nearest_real: relaxing one of its
    bindings would offer the reading the gate refused."""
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
    """The level reading of the elected shape, the relaxation that drops its denominator: a
    recalled shape with the same population type, measured property, stat type and
    constraint properties, no denominator arc, and the same qualifier. A ratio states no
    qualifier where its denominator includes the price basis (IDS's outstanding external
    debt as a share of GNI, beside the stock in current US dollars), so a ratio with no
    qualifier reads the one level whose qualifier is the only one available in its levels. `None`
    when the elected shape divides by nothing, or no recalled shape is its level."""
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
    """What one nearest-real probe found (`_suggest_nearest_real`)."""

    specs: list[NearestRealSpec]
    warnings: list[Warning]
    reads: dict[str, SuggestionRead]
    presence: ConsultedPresence | None


@dataclass(frozen=True, slots=True)
class _RelaxedFrom:
    """What the nearest-real probe relaxes: a shape with its bindings and its places, settled
    and before its place sets settle."""

    shape: ShapeDraft
    bindings: list[SlotBindingDraft]
    place: PlaceContext
    unsettled: UnsettledPlace | None


async def _relaxed_from(state: ResolveState, level: ShapeDraft | None) -> _RelaxedFrom | None:
    """The reading the probe relaxes, the elected shape's as the state has it.

    An elected shape with no flow role reads each place as its subject and drops the side the
    question states for it. A `level` with flow roles has that side, so the question's places
    are assigned to the level itself (`bind_place_roles`), as an alternate's are. `None` when
    the level cannot bind them there. Where the question states no side the level reads each
    place as its destination, and names it there (`subject_as_destination`)."""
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
    """Probe one-binding relaxations, with a limit of 2 suggestions, or, with `level`, the
    one level reading of the elected shape (`_level_relaxation`).

    Each relaxation is probed in the original answer's place context, or a level's own
    (`_relaxed_from`), and each suggestion is read over that place (`SuggestionRead.place`):
    the preview binds the places the suggestion's statistical variables settle on. If the shape in play lacks the
    suggestion's scope warning, include that warning stamped with the suggestion's
    `spec_id`. Fetch observations for survivors
    only on the buffered path. Return ``None`` when no relaxation finds data.

    The probe runs under `nearest_real_budget_s` from here
    (`degraded_reads.fail_open_reads`), so a slow or stalled graph has the no-data answer
    for the budget at most. The probe notes each read it loses and answers without it.
    When the budget runs out first, the answer has no suggestions. Each suggestion's
    preview runs after the probe, under a separate budget (`_read_preview`), and a suggestion
    whose preview is lost states the reason in its observations.
    """
    source: _RelaxedFrom | None = None
    probe: _NearestRealProbe | None = None
    with fail_open_reads("nearest-real suggestions", budget_s=settings().nearest_real_budget_s):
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
    """`_nearest_real_for`'s probe of `source`: the relaxed specs, each reconfirmed
    against the graph, with their warnings and the reads that found them."""
    near_specs, near_warnings, near_reads, near_presence = await asyncio.to_thread(
        _suggest_nearest_real,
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
        # Preserve qualifier, measure, and default provenance on untouched bindings.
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
    """The warnings choosing each suggestion's preview entities raised, in suggestion order,
    and the observations each previewed suggestion reads, by index in `near_specs`. Only a
    buffered request previews: nearest-real suggestions have no SSE observation event. A
    suggestion minted as a composite has none (`SuggestionRead.composite`), since the rows
    read belong to the table, not the composite. An answer that leaves the unshown out
    previews none (`unshown_reads.leaves_unshown_out`)."""
    if not state.include_observations or state.stream_observations or leaves_unshown_out():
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
"""What a nearest-real suggestion states in place of the preview it lost (`_read_preview`)."""


async def _read_preview(
    state: ResolveState,
    source: _RelaxedFrom,
    near_spec: NearestRealSpec,
    near_read: SuggestionRead,
    obs_entities: dict[str, list[str]],
) -> tuple[SpecObservations, Warning | None]:
    """`near_spec`'s observations at `obs_entities`, read under their fail-open budget
    (`fail_open_reads`, `fail_open_read_budget_s`). When the read is lost the suggestion stands
    and its observations state why they are missing: `observations_timed_out` for a read that
    crossed a deadline, `observations_probe_failed` for one that failed. A preview
    `_build_observations` omits as `observations_timed_out` is lost the same way, with its
    warning. A lost read is noted, as cut when the budget ran out first
    (`degraded_reads.scope_budget_ran_out`), so no cache stores the answer."""
    preview: tuple[SpecObservations, Warning | None] = (_PREVIEW_READ_FAILED, None)
    with fail_open_reads(
        "nearest-real preview",
        budget_s=settings().fail_open_read_budget_s,
        about={"spec_id": near_spec.spec_id, "entities": obs_entities},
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
