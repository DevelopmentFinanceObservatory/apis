from __future__ import annotations

import asyncio
import dataclasses
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import Future
from dataclasses import dataclass

from dfo_apis.search.binding.bind import narrows_at
from dfo_apis.search.binding.source_code import pin_binding, unit_refusal
from dfo_apis.search.families.places.place import (
    ConsultedPresence,
    earth_countries,
    read_default_presence,
)
from dfo_apis.search.families.series.facts import read_constraints
from dfo_apis.search.families.shape import ShapeDraft, is_role_bearing
from dfo_apis.search.families.values.bound_values import (
    elected_role_class_shape,
    on_elected_ratio_class,
)
from dfo_apis.search.families.values.measure_election import (
    RoleKeys,
    applies_value,
    shape_query,
    without_values,
)
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.families.values.walked_members import (
    WalkedMembers,
    sole_shared_value,
    spans_ratio_twins,
)
from dfo_apis.search.models.doors.outcomes import UnitAlternative
from dfo_apis.search.models.terms.identity import IdentityCurrencyRole, IdentityUnitRequest
from dfo_apis.search.models.terms.vocab import FacetBasis
from dfo_apis.search.reading.words.unit_text import (
    BoundUnitRequest,
    UnitDefaultPolicy,
    UnitNotResolved,
    bind_unit_text,
)
from dfo_apis.search.resolve.answer.candidates.alternate_plans import (
    _ALTERNATES_POOL,
    _ALTERNATES_SLOTS,
    _AdmissionPlan,
    _bind_alternates,
    _election_refusal,
    _guard_judge,
    _lacks_default_scope,
    _note_named_places,
    _offered_shapes,
    _plan_admission,
    _plan_status,
    _settle_breakdown,
    _settle_direction,
    _stand_in_members,
    _start_alternate_walks,
    _state_read_direction,
    _submit_walk,
    _walk_args,
    _walk_key,
    _walk_plan,
    _WalkPlan,
    logger,
    ready_alternate_plans,
)
from dfo_apis.search.resolve.answer.candidates.build.alternates import _Alternate, walk_alternate
from dfo_apis.search.resolve.answer.phase_shared import (
    _role_incompatible_no_data,
    _role_not_resolved_no_data,
)
from dfo_apis.search.resolve.answer.refusals import _unsupported
from dfo_apis.search.resolve.election.phase_election import (
    _settle_served_dataset,
    require_narrowed_out,
)
from dfo_apis.search.resolve.election.phase_intake import not_admitted_entity
from dfo_apis.search.resolve.election.rank_bind.query_records import _query_records
from dfo_apis.search.resolve.election.requirements import record_reading
from dfo_apis.search.resolve.election.sampled_claims import sampled_claims, without_sampled_claims
from dfo_apis.search.resolve.grounding.ground import membership_unverified_warning
from dfo_apis.search.resolve.grounding.state import (
    ResolveState,
    taker_stat_vars,
)
from dfo_apis.search.resolve.grounding.state_records import (
    AlternateUnevaluatedReason,
    TakerStatVars,
)
from dfo_apis.search.resolve.places.decisions import PlaceSetNotAdmittedError, PlaceSetTooLargeError
from dfo_apis.search.resolve.places.place_assignment import (
    PlaceAssignment,
)
from dfo_apis.search.resolve.places.place_context import (
    PlaceContext,
    UnsettledPlace,
    default_scope_stat_vars,
    install_place_warnings,
    takes_default_scope,
    with_where,
)
from dfo_apis.search.resolve.places.place_roles import (
    bound_after_election,
    names_a_place,
)
from dfo_apis.search.resolve.records.result import (
    FacetAxisFilter,
    RegionResult,
    source_code_refusal_result,
)
from dfo_apis.search.resolve.resubmit.steps.unrealisable import unbind_unrealisable
from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
from dfo_apis.search.retrieval.clients.sdmx import EngineSdmxClient
from dfo_apis.search.retrieval.materialise.results import (
    BoundValuesUnrealisable,
    Materialised,
    MaterialisedCandidates,
    NoDataDraft,
    UnsupportedDraft,
)
from dfo_apis.search.retrieval.materialise.role_resolve import unrealisable_bound_values
from dfo_apis.search.retrieval.units.base_year import declared_base_year
from dfo_apis.search.retrieval.units.conversion_catalogue import current_conversion_catalogue
from dfo_apis.search.retrieval.units.unit_refs import satisfies as _unit_satisfies
from dfo_apis.search.runtime.config import SEARCH_MAX_UNIT_ALTERNATIVES, settings
from dfo_apis.search.runtime.errors import (
    EngineInfraError,
    FamilyNotResolvableError,
    GraphInfraError,
    RoleSignatureError,
)
from dfo_data_tools.datacommons.graph import errors
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.model.types import NationalCurrency, UnitPin
from dfo_data_tools.indexes.code_index.views.members import FamilyQuery
from dfo_data_tools.materialise.facets.candidates import nominal_currency
from dfo_data_tools.platform.runtime.executor import submit_with_context
from dfo_data_tools.platform.telemetry.trace import get_trace_id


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
    (`sampled_claims.without_sampled_claims`), so the family it settles has the members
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
    state.status_plan = _plan_status(state)
    state.reelection_siblings = _stand_in_indices(state)
    plan = _plan_admission(state)
    _start_alternate_walks(
        state, {i: state.capped_shapes[i] for i in plan.alt_indices}, elected_has_data=True
    )
    _start_alternate_walks(state, _sibling_shapes_of(state), elected_has_data=False)
    return plan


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
    (`place_assignment.set_choices`): `entity_role_not_admitted` naming those sets. No other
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
    (`pipeline_phases._cancel_queued_reads`): still queued, it never runs, and running, it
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
    """The statistical variables a default-scope presence read covers for `takers`, each answered under
    its bindings (`presence_stat_vars`, as `_read_taker_stat_vars` elected it), then for
    the capped shapes at `group`'s indices, whose bindings are not yet known
    (`default_scope_stat_vars`). For a taker assigned a catalogue family beyond recall, use
    the members a mint would serve under its bindings. The full family would cost
    one availability read per member. `takers` contains shapes returned by the role-class election, which the capped
    menu does not."""
    return list(
        dict.fromkeys(
            [
                *(sv for taker in takers for sv in _stat_vars_of(state, taker).covered),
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


def _consulted_stat_vars(
    state: ResolveState, group: Sequence[int], takers: Sequence[_Taker] = ()
) -> list[str]:
    """The statistical variables of a presence read for `takers` and the capped shapes at `group`'s
    indices (`_group_stat_vars`) whose scopes a decision of the request can read, in order:
    the members a mint serves for each taker (`TakerStatVars.served`), which its place context
    and resolve take, then the group's recalled members (`default_scope_stat_vars`), which
    the status rule reads D over (`_plan_status`, `availability.has_data_where_asked`) and
    which become a shape's once it is answered. A taker's recalled members it does not
    serve are read by no decision, so the read probes them."""
    return list(
        dict.fromkeys(
            [
                *(sv for taker in takers for sv in _stat_vars_of(state, taker).served),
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
    """Elect, off the event loop, the served and covered statistical variables (`taker_stat_vars`) of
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


def _stat_vars_of(state: ResolveState, taker: _Taker) -> TakerStatVars:
    """`taker`'s served and covered statistical variables as `_read_taker_stat_vars` elected them. A taker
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
    `takers` or the capped shapes at `group`'s indices (`_group_stat_vars`), or has one it
    consults (`_consulted_stat_vars`) unsettled (`ConsultedPresence.lacks`)."""
    known = state.default_presence
    if known is None:
        return True
    consulted = _consulted_stat_vars(state, group, takers)
    deciding = frozenset(consulted)
    return any(
        known.lacks(sv, consulted=sv in deciding)
        for sv in dict.fromkeys([*consulted, *_group_stat_vars(state, group, takers)])
    )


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
            stat_vars=_stat_vars_of(state, (shape, bindings, roles)).served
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
    (`read_default_presence`), and the result becomes `state.default_presence`. The read
    consults the statistical variables a decision can read (`_consulted_stat_vars`) and probes the rest
    of `_group_stat_vars`. Graph errors propagate as
    retryable failures.
    """
    takers = [taker for taker in shapes if takes_default_scope(taker[0], taker[2])]
    await _read_taker_stat_vars(state, takers)
    if takers and _lacks_presence(state, group, takers):
        listing, state.countries_listing = state.countries_listing, None
        if state.default_presence is None and listing is not None:
            state.default_presence = await listing
        state.default_presence = await asyncio.to_thread(
            read_default_presence,
            graph=state.graph,
            sdmx=state.sdmx,
            stat_vars=_group_stat_vars(state, group, takers),
            consulted=_consulted_stat_vars(state, group, takers),
            known=state.default_presence,
            deadline=state.deadline,
        )
    return await _unsettled_places(state, shapes, state.default_presence)


@dataclass(frozen=True)
class _WalkedAlternate:
    """An alternate as the role-class election returned it (`walk_alternate`), with the
    query's places assigned to that shape (`place_roles.bound_after_election`)."""

    alternate: _Alternate
    roles: PlaceAssignment

    @property
    def shape(self) -> ShapeDraft:
        return self.alternate.shape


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
    consulted: list[str],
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
        consulted=consulted,
        known=known,
        deadline=deadline,
    )


def _submit_alternates_presence_read(
    state: ResolveState, group: Sequence[int], takers: Sequence[_Taker] = ()
) -> Future[ConsultedPresence] | None:
    """Submit the presence read of `takers` and the capped shapes at `group`'s indices
    (`_presence_after_listing`, over `_group_stat_vars` and consulting
    `_consulted_stat_vars`) on `_ALTERNATES_POOL` (`_submit_alternates_read`), or return
    `None` when none is free. The listing of Earth's countries started on that pool beside
    the elected shape's walk (`state.alternates_listing`) gives its countries."""
    return _submit_alternates_read(
        _presence_after_listing,
        listing=state.alternates_listing,
        graph=state.graph,
        sdmx=state.sdmx,
        stat_vars=_group_stat_vars(state, group, takers),
        consulted=_consulted_stat_vars(state, group, takers),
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
    except (TimeoutError, errors.GraphDeadlineExceededError):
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
    (`pipeline_phases._unit_hold`)."""
    state.code_unit = pin_binding(pin)


type _MaterialiseOutcome = Materialised | NoDataDraft | MaterialisedCandidates | UnsupportedDraft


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
    (`sampled_claims.sampled_claims`) that the family the walk settled refutes, once each
    claim it confirms is not marked sampled.

    The walk read each claimed slot open (`sampled_claims.without_sampled_claims`), and its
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
    (`query_records._query_records`). Coverage is judged once, on what the read then
    serves (`phase_election.judge_coverage`), or before the refusal of a part no table
    serves."""
    if (refused := await _settle_served_dataset(state, role_keys)) is not None:
        return refused
    record_reading(state, _query_records(state))
    return None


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
