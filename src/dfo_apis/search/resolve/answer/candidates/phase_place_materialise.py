"""Assign place sets to roles, settle them, and materialise the elected shape.

Handle no-data results after earlier phases fall through.
"""

from __future__ import annotations

import asyncio
import functools
import threading
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, cast

from dfo_apis.search.families.places.place import (
    ConsultedPresence,
)
from dfo_apis.search.families.series.equivalent_series import CLUSTER_BY_MEMBER
from dfo_apis.search.families.series.facts import (
    read_declared_roles,
)
from dfo_apis.search.families.shape import (
    ShapeDraft,
    is_role_bearing,
)
from dfo_apis.search.families.values.bound_values import (
    shape_population_arcs,
)
from dfo_apis.search.families.values.measure_election import (
    bound_values_from_bindings,
    entity_role_keys,
)
from dfo_apis.search.families.values.slot_drafts import (
    SlotBindingDraft,
)
from dfo_apis.search.models.doors.outcomes import (
    NoDataDenominator,
)
from dfo_apis.search.models.parts.envelope import (
    Warning,
)
from dfo_apis.search.models.parts.warning_codes import (
    DENOMINATOR_UNVERIFIED,
    MEMBERSHIP_UNVERIFIED,
    OBSERVATIONS_TIMED_OUT,
    elect_candidate_no_data_reason,
)
from dfo_apis.search.models.spec.observations import (
    SpecObservations,
)
from dfo_apis.search.models.spec.spec import (
    NearestRealSpec,
    Relaxation,
)
from dfo_apis.search.reading.matches.quantity import (
    NamedDenominator,
    check_denominator,
    schema_denominator_kind,
    serves_quantity,
    stated_denominator,
)
from dfo_apis.search.resolve.answer.candidates.alternate_plans import (
    _failed_optional_read,
    _members_holding_bound_values,
    _plan_admission,
    logger,
    ready_alternate_plans,
)
from dfo_apis.search.resolve.answer.candidates.build.alternates import (
    _Alternate,
    _AlternatesRead,
    _Candidate,
    _materialise_alt_shapes,
)
from dfo_apis.search.resolve.answer.candidates.build.nearest_real import (
    SuggestionRead,
    _suggest_nearest_real,
)
from dfo_apis.search.resolve.answer.candidates.build.options import _elected_sibling_warning
from dfo_apis.search.resolve.answer.candidates.place_bindings import (
    _install_shape,
    _MaterialiseOutcome,
    _not_admitted_places,
    _phase_facet_requests,
    _phase_place_bindings,
    _place_contexts,
    _sibling_shapes_of,
    _too_many_places,
    _unbind,
    _walked_alternates,
)
from dfo_apis.search.resolve.answer.phase_shared import (
    _elected_flagged_match,
    _role_incompatible_no_data,
)
from dfo_apis.search.resolve.answer.reading import (
    ElectedReads,
    ElectionFacts,
    ReadBinding,
    ReadingDecision,
)
from dfo_apis.search.resolve.answer.refusals import (
    _unsupported,
)
from dfo_apis.search.resolve.election.phase_election import (
    _phase_settle,
)
from dfo_apis.search.resolve.election.rank_bind.house_moves import elect_reply
from dfo_apis.search.resolve.election.requirements import (
    settle_answer,
)
from dfo_apis.search.resolve.facets.filters import CurrencyHold, cluster_currency
from dfo_apis.search.resolve.grounding.availability import (
    _shape_group_key,
)
from dfo_apis.search.resolve.grounding.ground import (
    memoised_labels,
)
from dfo_apis.search.resolve.grounding.materialise_step import (
    NoDataMaterialise,
    UnsupportedMaterialise,
    interpret_materialised,
    run_materialise,
)
from dfo_apis.search.resolve.grounding.observations.dispatch import _attach_observations
from dfo_apis.search.resolve.grounding.observations.entities import _observation_entities
from dfo_apis.search.resolve.grounding.observations.fetch import _build_observations
from dfo_apis.search.resolve.grounding.related_read import cancel_related_reads
from dfo_apis.search.resolve.grounding.state import (
    ResolveState,
    presence_covering,
)
from dfo_apis.search.resolve.grounding.state_records import (
    CountriesListings,
)
from dfo_apis.search.resolve.places.decisions import (
    PlaceSetNotAdmittedError,
    PlaceSetRefusedError,
    PlaceSetTooLargeError,
)
from dfo_apis.search.resolve.places.place_context import (
    PlaceContext,
    UnsettledPlace,
    settle_place,
    settle_sets,
    settled_shape,
    stamp_offered_place_warnings,
    with_where,
)
from dfo_apis.search.resolve.places.place_roles import (
    request_named_groups,
)
from dfo_apis.search.resolve.readings.status_rule import (
    shares_role_class,
)
from dfo_apis.search.resolve.records.envelope import _emit_step, now_ms
from dfo_apis.search.resolve.records.result import (
    RegionResult,
)
from dfo_apis.search.retrieval.clients.graph import (
    EngineGraphClient,
    force_full_facets,
    force_full_facets_var,
)
from dfo_apis.search.retrieval.materialise.results import (
    BoundValuesUnrealisable,
    Materialised,
    NoDataDraft,
)
from dfo_apis.search.retrieval.materialise.standard import FacetBatch
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.degraded_reads import (
    LOST_READ_ERRORS,
    DegradedReads,
    attach,
    carry,
    fail_open_reads,
    recording_degraded_reads,
)
from dfo_apis.search.runtime.errors import (
    RATE_TABLE_REFUSALS,
    DefaultScopeIndexSourcedError,
)
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.indexes.binding.catalogue import unit_held_reads
from dfo_data_tools.platform.vocabulary.roles import RoleAxis, axis_for_role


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
    _index_by_group = {_shape_group_key(_walked[i].shape): i for i in _walked}
    # An over-cap sibling is unevaluated. Keep the elected no-observations result rather
    # than treating that sibling as disproven or surfacing a cap refusal. It stands whatever
    # the stand-ins read.
    if any(_scope_read.blocking is not None for _scope_read in _scope_results):
        _carry_readings(readings, compared=())
        return mat_result
    _with_data = {
        _index_by_group[_shape_group_key(cand.shape)]: cand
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
        index = _index_by_group[_shape_group_key(_winner.shape)]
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
    does for reads started by the pass when it ends (`pipeline_phases._cancel_queued_reads`): member walks and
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
    was served (`pipeline_phases._run_phases`). The elected answer leaves terms unmet, so the
    part answers nothing on that indicator and the indicator refuses no request. The refusal
    stands in for definite assembly's (`phase_answer._assemble_carve_outs`): it flags the
    elected answer with its bindings and places settled, as `_declined_refusal` does, and
    names the terms its trace leaves unmet (`requirements.settle_answer`)."""
    members, open_roles = _unread_answer_members(state)
    flagged = await _elected_flagged_match(state, members=members, open_roles=open_roles)
    if isinstance(flagged, RegionResult):
        return flagged
    return state.no_data(
        "qualifier_not_bound",
        flagged_match=(flagged.spec,),
        matched=flagged.matched,
        unbound_qualifiers=settle_answer(state, state.shape_draft, state.bindings),
        llm_usage=state.var_usage,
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


async def _nearest_real_for(
    state: ResolveState, *, level: tuple[ShapeDraft, Relaxation] | None = None
) -> tuple[NearestRealSpec, ...] | None:
    """Probe one-binding relaxations, with a limit of 2 suggestions, or, with `level`, the
    one level reading of the elected shape (`_level_relaxation`).

    Each relaxation is probed in the original answer's place context and each suggestion is
    read over that place (`SuggestionRead.place`): the preview binds the places the
    suggestion's statistical variables settle on. If the shape in play lacks the
    suggestion's scope warning, include that warning stamped with the suggestion's
    `spec_id`. Fetch observations for survivors
    only on the buffered path. Return ``None`` when no relaxation finds data.

    The probe runs under `nearest_real_budget_s` from here
    (`degraded_reads.fail_open_reads`), so a slow or stalled graph has the no-data answer
    for the budget at most. The probe notes each read it loses and answers without it.
    When the budget runs out first, the answer has no suggestions. Each suggestion's
    preview runs after the probe, under a separate budget (`_read_preview`), and a lost
    preview leaves its suggestion without observations.
    """
    probe: _NearestRealProbe | None = None
    with fail_open_reads("nearest-real suggestions", budget_s=settings().nearest_real_budget_s):
        probe = await _probe_nearest_real(state, level=level)
    if probe is None:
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
    entity_warnings, previews = await _suggestion_previews(state, near_specs, probe.reads)
    for warning in entity_warnings:
        if warning not in state.warnings:
            state.warnings.append(warning)
    for index, result in previews.items():
        near_specs[index] = cast(
            NearestRealSpec, _attach_observations(near_specs[index], result, state.warnings)
        )
    return tuple(near_specs)


async def _probe_nearest_real(
    state: ResolveState, *, level: tuple[ShapeDraft, Relaxation] | None
) -> _NearestRealProbe:
    """`_nearest_real_for`'s probe: the relaxed specs, each reconfirmed against the graph,
    with their warnings and the reads that found them."""
    near_specs, near_warnings, near_reads, near_presence = await asyncio.to_thread(
        _suggest_nearest_real,
        graph=state.graph,
        sdmx=state.sdmx,
        shape_draft=state.shape_draft,
        bindings=state.bindings,
        place=state.place,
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
        named_groups=request_named_groups(state, state.place.roles),
        coverage=state.coverage,
        unsettled=state.unsettled_place,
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
    near_specs: Sequence[NearestRealSpec],
    near_reads: Mapping[str, SuggestionRead],
) -> tuple[list[Warning], dict[int, tuple[SpecObservations, Warning | None]]]:
    """The warnings choosing each suggestion's preview entities raised, in suggestion order,
    and the observations each previewed suggestion reads, by index in `near_specs`. Only a
    buffered request previews: nearest-real suggestions have no SSE observation event. A
    suggestion minted as a composite has none (`SuggestionRead.composite`), since the rows
    read belong to the table, not the composite."""
    if not state.include_observations or state.stream_observations:
        return [], {}
    entity_warnings: list[Warning] = []
    jobs: list[tuple[int, dict[str, list[str]]]] = []
    for index, near_spec in enumerate(near_specs):
        if near_reads[near_spec.spec_id].composite:
            continue
        place = near_reads[near_spec.spec_id].place
        obs_entities, obs_entities_warn = _observation_entities(
            state.shape_draft,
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
            _read_preview(state, near_specs[index], near_reads[near_specs[index].spec_id], entities)
            for index, entities in jobs
        ]
    )
    return entity_warnings, {
        index: result
        for (index, _), result in zip(jobs, results, strict=True)
        if result is not None
    }


async def _read_preview(
    state: ResolveState,
    near_spec: NearestRealSpec,
    near_read: SuggestionRead,
    obs_entities: dict[str, list[str]],
) -> tuple[SpecObservations, Warning | None] | None:
    """`near_spec`'s observations at `obs_entities`, read under their fail-open budget
    (`fail_open_reads`, `fail_open_read_budget_s`), or `None` when the read is lost: the
    suggestion stands without its preview. A preview `_build_observations` omits as
    `observations_timed_out` is lost the same way, with its warning. Its read crossed a
    deadline, so it is noted as a lost read, or as cut when the budget ran out first
    (`degraded_reads.scope_budget_ran_out`)."""
    preview: tuple[SpecObservations, Warning | None] | None = None
    with fail_open_reads(
        "nearest-real preview",
        budget_s=settings().fail_open_read_budget_s,
        about={"spec_id": near_spec.spec_id, "entities": obs_entities},
    ):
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
        )
        omitted = read[0].omitted
        if omitted is not None and omitted.reason == OBSERVATIONS_TIMED_OUT:
            raise TimeoutError(f"the preview of {near_spec.spec_id} timed out: {omitted.message}")
        preview = read
    return preview
