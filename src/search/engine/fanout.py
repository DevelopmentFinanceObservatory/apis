"""Fan-out: the N-variable streaming fan-out engine. Queues each variable
leg's region events under a semaphore and a soft deadline, interleaving them
as they arrive across the pipeline's queue, plus the deadline-bounded entity
pre-resolution that runs ahead of the per-variable fan-out.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import time
from collections.abc import AsyncGenerator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from dfo_apis.search.binding.binders.base import Binder
from dfo_apis.search.binding.source_code import (
    PartCode,
    SeriesCodeMembers,
    SourceCodeRefusal,
    without_code_words,
)
from dfo_apis.search.models.request import (
    Operation,
    asked_open_axes,
)
from dfo_apis.search.models.terms.vocab import (
    NoDataReason,
)
from dfo_apis.search.reading.matches.qualifier_match import CodedQualifier, recall_text
from dfo_apis.search.reading.matches.stated_scope import without_scope_phrases
from dfo_apis.search.reading.matches.surface_resolution import resolve_names
from dfo_apis.search.reading.words.role_text import DoorRole
from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
from dfo_apis.search.retrieval.clients.sdmx import EngineSdmxClient
from dfo_apis.search.runtime.budgets.concurrency import bounded_semaphore
from dfo_apis.search.runtime.budgets.deadline import (
    await_bounded,
    cancel_trailing_tasks,
    gather_cancelling_siblings,
)
from dfo_apis.search.runtime.budgets.leg_phase import LegPhase, enter_phase, track_leg_phase
from dfo_apis.search.runtime.clients.llm_clients import SupportsLLM, sum_usage
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.degraded_reads import note_lost_read
from dfo_apis.search.runtime.errors import (
    RATE_TABLE_REFUSALS,
    EngineInfraError,
    GraphDeadlineFailure,
    graph_read_cut,
)
from dfo_apis.search.scope.sources import SourceRefusal, SourceScope, without_source_words
from dfo_apis.stores.specs.issued import IdentityVersion
from dfo_data_tools.datacommons.sdmx.client import SdmxClient as MaterialiseSdmxClient
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.entity_resolution.admission import Admission
from dfo_data_tools.indexes.entity_resolution.resolver import EntityResolver
from dfo_data_tools.indexes.entity_resolution.types import Resolution
from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from dfo_data_tools.materialise.reads.graph import GraphReader
from search.engine.entry.interpreted import (
    InterpretedPart,
    InterpretedRequest,
    finished_region,
)
from search.engine.entry.operations import with_forecast
from search.engine.envelope import now_ms
from search.engine.events import Event, EventSink, HeldEvents
from search.engine.options.population_memo import OptionsPopulationMemo
from search.engine.region.pipeline import resolve_variable
from search.engine.region.place_options import PlaceOptionsPool
from search.engine.region.result import (
    NO_DATA_REASONS,
    RegionResult,
    empty_scope_result,
    source_code_refusal_result,
    source_refusal_result,
    with_dropped_open_roles,
    with_runnable_operations,
)
from search.engine.region.state import EngineOptions

if TYPE_CHECKING:
    pass


logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class LegReading:
    """What a leg reads the question's names as: its entities, the roles of each
    (`DoorRole`), those asked for as their members, those the door states are read whole
    (`ResolveState.whole_entities`), its compiled source scope, and its
    publisher code compiled within that scope (`source_code.compile_part_code`)."""

    entities: list[str]
    entity_roles: dict[str, list[DoorRole]]
    member_entities: frozenset[str]
    whole_entities: frozenset[str]
    source_scope: SourceScope | SourceRefusal | None
    source_code: PartCode | None = None


@dataclass(frozen=True, slots=True)
class _RegionDone:
    """Terminal marker: one variable leg finished with a RegionResult."""

    index: int
    region: RegionResult


@dataclass(frozen=True, slots=True)
class _TaskFailed:
    """Terminal marker: one variable leg raised (infra error, or any error on N=1)."""

    index: int
    exc: BaseException


@dataclass
class _FanOutResult:
    """Out-parameter for the async generator's final state.

    The generator assigns these fields only on normal completion. `regions`
    contains one result per input leg, including deadline backfills, which `timed_out`
    reports. The generator cancels trailing tasks if it exits abnormally.
    """

    regions: list[RegionResult] = field(default_factory=list)
    timed_out: bool = False
    # Unreleased events (`HeldEvents.withheld`) from completed or cancelled legs, in leg
    # order and then event order. The door sends all of them for a resolution and only
    # `step` events for a catalogue answer.
    withheld: list[Event] = field(default_factory=list)


def _bind_phrases(
    dropped_qualifier_phrases: list[str] | None, operations: Sequence[Operation]
) -> list[str] | None:
    """Return the leg's dropped phrases followed by its operation phrases, each once.

    Bind renders, matches and validates the two alike. A lone phrase that extract
    records as an operation rather than a dropped qualifier therefore sends bind the
    same prompt, and a `requested_all` claim on it opens the slot it names.
    """
    if not operations:
        return dropped_qualifier_phrases
    return list(
        dict.fromkeys([*(dropped_qualifier_phrases or ()), *(o.phrase for o in operations)])
    )


@dataclass(frozen=True, slots=True)
class FanOutDeps:
    """The clients and caches every leg of a request reads through: the graph, entity
    resolver and admission, the model client and binder, the SDMX client, the request's
    coverage snapshot, and the optional materialisation readers, rate tables, population
    memo and place-options pool (`EngineOptions`)."""

    identity_version: IdentityVersion
    graph: EngineGraphClient
    resolver: EntityResolver
    admission: Admission
    llm: SupportsLLM
    binder: Binder
    sdmx: EngineSdmxClient
    coverage: CoverageSnapshot
    materialise_graph: GraphReader | None = None
    materialise_sdmx: MaterialiseSdmxClient | None = None
    rate_cache: RateTableCache | None = None
    population_memo: OptionsPopulationMemo | None = None
    place_options_pool: PlaceOptionsPool | None = None


@dataclass(frozen=True, slots=True)
class RunPolicy:
    """How a request's legs run. `deadline` is the request's soft deadline. Under
    `degrade_on_error` a leg's application error becomes a `no_data` part, and without it any
    error fails the response. `use_semaphore` makes the legs draw on the request's shared
    semaphore (`concurrency.bounded_semaphore`). Under `resolve_entities_first` the names
    every part leaves unpinned resolve in one batch before any leg starts
    (`_pre_resolved`). Without it each leg resolves its names. `max_candidates` is how many
    readings of a candidates part are shown, the setting's when None
    (`interpreted.finished_region`). `pac` enables place-as-constraint, and the remaining
    flags are the response's options (`EngineOptions`)."""

    deadline: float
    degrade_on_error: bool
    use_semaphore: bool
    resolve_entities_first: bool = False
    max_candidates: int | None = None
    pac: bool = False
    include_option_coverage: bool = False
    stream_slot_options: bool = False
    include_observations: bool = False
    stream_observations: bool = False


def _leg_reading(part: InterpretedPart) -> LegReading:
    """What `part`'s leg reads its names as."""
    return LegReading(
        entities=list(part.entities),
        entity_roles=dict(part.entity_roles),
        member_entities=part.member_entities,
        whole_entities=part.whole_entities,
        source_scope=part.source_scope,
        source_code=part.source_code,
    )


def _leg_recall_text(part: InterpretedPart) -> str:
    """`part`'s measure less the words its sources and code state, then every coded
    qualifier's phrase, verbatim (`recall_text`), which every user-visible surface of its
    leg reads."""
    return recall_text(
        _measure_words(part.variable_text, part.source_scope, part.source_code),
        part.coded_qualifiers,
    )


def _unanswered_leg(
    part: InterpretedPart, index: int, *, reason: NoDataReason, degraded: bool = False
) -> RegionResult:
    """The `no_data` result of `part`'s leg when it has no answer: `timed_out`
    for one the soft deadline cut short, `variable_not_resolved` for one whose error was
    swallowed, which `degraded` marks, since it reads as a real miss. It has the part's
    recall text and operations. Its restatement is the part's (`finished_region`)."""
    return RegionResult(
        variable_text=_leg_recall_text(part),
        status="no_data",
        specs=(),
        no_data_reason=reason,
        warnings=(),
        timing_by_step={},
        earliest_index=index,
        operations=part.operations,
        separate=part.separate,
        degraded=degraded,
    )


async def _stream_one_variable(
    part: InterpretedPart,
    i: int,
    *,
    request: InterpretedRequest,
    deps: FanOutDeps,
    policy: RunPolicy,
    pre_resolved: dict[str, Resolution] | None,
    queue: asyncio.Queue[Event | _RegionDone | _TaskFailed],
    landed: list[RegionResult],
    sem: asyncio.Semaphore | None,
    phase: LegPhase,
    hold: HeldEvents | None = None,
) -> None:
    """Run the leg of `part`, the request's part `i`, queue its events, then send one
    terminal marker.

    Under `policy.degrade_on_error` a non-infrastructure error becomes `no_data`,
    and without it any error fails the response. `EngineInfraError` and the conversion-table
    failures in `RATE_TABLE_REFUSALS` always fail the response. The part's coded
    qualifiers join its measure as its restatement text, each by its phrase or, for a posted
    code the question does not write, by its name (`recall_text`). The recall searches a
    posted code by its name. The measure stays bare for structured resolution. A source
    scope is what the leg answers
    under, and its source words leave the measure (`_measure_words`). Resolution reads the
    measure, its recall text, its role query and the request's `query_text` without the
    provider-scope phrases of the part's scope intake (`stated_scope.without_scope_phrases`).
    The restatement keeps them. A source refusal, or a scope allowing nothing, makes the
    leg answer no_data and run no step (`source_refusal_result`, `empty_scope_result`). The
    part's publisher code supplies the statistical variables for recall, its words leave
    the measure, and its refusal yields `no_data` after the source refusals
    (`source_code_refusal_result`).

    A part that asks for a year after today's reads that year first, and falls back to the years
    with data where no source projects it (`_answer`).

    The part's operations ride on the final region and its restatement, and their phrases
    join its bind phrases for this leg's bind alone (`_bind_phrases`). Its open axes and
    the flow axes its operations run over are the axes resolution leaves open
    (`asked_open_axes`); place binding drops an axis a place binds, and the part warns for
    each axis the answer drops, including each a whole population asked member by member
    opens (`RegionResult.listed_axes`, `with_dropped_open_roles`). A part that asks for donors
    or creditors alone of a series that marks none refuses there, before any leg's sentence is
    sent (`sentence_events.answer_events`). `pre_resolved` are the
    leg's resolved entities, pins included. The final region is appended to `landed`
    before its terminal marker is queued. `phase` records the step the leg is in
    (`dfo_apis.search.runtime.budgets.leg_phase`). `hold` buffers the leg's first `frame`
    or `shape` event and all events that follow (`HeldEvents`), released before the
    completion marker if the final region has a matching measure and an elected measure
    appears in its wording (`RegionResult.no_measure_matched`,
    `RegionResult.elected_measure_unnamed`); otherwise the fan-out collects the unreleased
    events by leg index, including from legs cancelled at the deadline.
    """
    track_leg_phase(phase)
    v = part.variable_text
    scope_intake = part.scope_intake
    open_axes = part.open_axes
    separate = part.separate
    own = _leg_reading(part)

    def texts(reading: LegReading) -> tuple[str, str]:
        """The leg's variable less the words its reading's sources and its code state, and
        that variable plus every sidecar CodedQualifier's phrase, verbatim, which every
        user-visible surface below reads."""
        words = _measure_words(v, reading.source_scope, reading.source_code)
        return words, recall_text(words, part.coded_qualifiers)

    def measure_text(text: str, reading: LegReading) -> str:
        """`text` less the words `reading`'s sources and code state (`_measure_words`) and
        the words a scope phrase states, or those words whole where the phrases fill them."""
        words = _measure_words(text, reading.source_scope, reading.source_code)
        return without_scope_phrases(words, scope_intake) or words

    def detect_text(reading: LegReading) -> str:
        """The text the pass of `reading` recalls on: its recall text less the words a
        scope phrase states, or the whole text where the phrases fill it. It has a code
        posted by its number by its label, since no name of a series has the number."""
        coded = tuple(
            CodedQualifier(phrase=posted.label, spans=(), matches=())
            if (posted := qualifier.posted)
            else qualifier
            for qualifier in _served_qualifiers(part, reading.source_scope)
        )
        variable_text = recall_text(texts(reading)[0], coded)
        return without_scope_phrases(variable_text, scope_intake) or variable_text

    async def to_queue(event: Event) -> None:
        await queue.put(event)

    emit = hold.emit if hold is not None else to_queue

    async def _run(reading: LegReading, part: InterpretedPart, emit: EventSink) -> RegionResult:
        scope = reading.source_scope
        part_code = reading.source_code
        words = texts(reading)[0]
        if isinstance(scope, SourceRefusal):
            return source_refusal_result(words, scope, timing_by_step=request.timing)
        if scope is not None and not scope.allowed:
            return empty_scope_result(words, scope, timing_by_step=request.timing)
        if isinstance(part_code, SourceCodeRefusal):
            return source_code_refusal_result(words, part_code, timing_by_step=request.timing)
        # The words a scope phrase states are the scope entry's alone, so the leg's
        # binders and qualifier matching read the texts without them. Its restatement
        # keeps them, so posting it states the same scope. A text the phrases fill whole
        # is read as it is.
        query_text = request.query_text
        return await resolve_variable(
            measure_text(v, reading),
            entities=reading.entities,
            date_request=part.date_request,
            detect_query=detect_text(reading),
            role_query=without_scope_phrases(part.role_query, scope_intake) or part.role_query,
            entity_roles=reading.entity_roles,
            member_entities=reading.member_entities,
            whole_entities=reading.whole_entities,
            unit_text=part.unit_text,
            unit_text_best_effort=part.unit_best_effort,
            source_scope=scope,
            source_code=part_code if isinstance(part_code, SeriesCodeMembers) else None,
            dropped_qualifier_phrases=_bind_phrases(list(part.bind_phrases), part.operations),
            exclusions=part.exclusions,
            operations=part.operations,
            measure_words=lambda text: measure_text(text, reading),
            open_axes=asked_open_axes(open_axes, part.operations),
            bind_query=without_scope_phrases(part.bind_query, scope_intake) or part.bind_query,
            query_text=query_text and (without_scope_phrases(query_text, scope_intake) or None),
            unclaimed=request.unclaimed,
            qualifiers=_served_qualifiers(part, scope),
            pac=policy.pac,
            graph=deps.graph,
            resolver=deps.resolver,
            identity_version=deps.identity_version,
            admission=deps.admission,
            llm=deps.llm,
            binder=deps.binder,
            sdmx=deps.sdmx,
            base_timing=request.timing,
            pre_resolved=pre_resolved,
            entity_surfaces=dict(part.entity_surfaces),
            entity_words=dict(part.entity_words),
            variable_index=i,
            emit=emit,
            coverage=deps.coverage,
            door=request.door,
            scope_intake=scope_intake,
            sources_alone=part.table_words,
            posted_quantity=part.quantity,
            givers_alone=part.givers_alone,
            options=EngineOptions(
                deadline=policy.deadline,
                include_option_coverage=policy.include_option_coverage,
                stream_slot_options=policy.stream_slot_options,
                include_observations=policy.include_observations,
                stream_observations=policy.stream_observations,
                materialise_graph=deps.materialise_graph,
                materialise_sdmx=deps.materialise_sdmx,
                rate_cache=deps.rate_cache,
                population_memo=deps.population_memo,
                place_options_pool=deps.place_options_pool,
            ),
        )

    async def _answer() -> tuple[InterpretedPart, RegionResult]:
        """The part as it was answered, and its region. A part dated after today's year asks for
        those years first, which a source may project, and for a forecast over the years with
        data only where none does. Only the attempt that answers sends its reading."""
        if part.unprojected is None:
            return part, await _run(own, part, emit)
        attempt = HeldEvents(emit)
        region = await _run(own, part, attempt.emit)
        # Another refusal is none that other years would lift.
        reasons = NO_DATA_REASONS | {"rate_coverage_gap"}
        if region.status != "no_data" or region.no_data_reason not in reasons:
            await attempt.release()
            return part, region
        await cancel_trailing_tasks([region])
        forecast = with_forecast(part)
        answer = await _run(own, forecast, emit)
        # A read lost in the first attempt may have been of the projection.
        return forecast, dataclasses.replace(
            answer,
            degraded=answer.degraded or region.degraded,
            llm_usage=sum_usage(region.llm_usage, answer.llm_usage),
        )

    try:
        if sem is not None:
            enter_phase("variable_slot")
            async with sem:
                part, region = await _answer()
        else:
            part, region = await _answer()
    except Exception as exc:
        # Shared graph readers can raise the data-tools deadline directly.
        # A required read has no truthful fallback, even in a multi-part answer.
        if graph_read_cut(exc):
            note_lost_read("required graph read", exc)
            await queue.put(_TaskFailed(index=i, exc=GraphDeadlineFailure.from_cut(exc)))
            return
        # Infrastructure and conversion-table failures refuse the request. A placeholder
        # no_data would read as real missing data.
        if isinstance(exc, (EngineInfraError, *RATE_TABLE_REFUSALS)) or not policy.degrade_on_error:
            await queue.put(_TaskFailed(index=i, exc=exc))
            return
        region = _unanswered_leg(part, i, reason="variable_not_resolved", degraded=True)
    else:
        answered = dataclasses.replace(region, variable_text=texts(own)[1], separate=separate)
        region = with_dropped_open_roles(
            with_runnable_operations(answered, part.operations),
            open_axes | answered.listed_axes,
            giving_role=part.giving_role,
            every_place=part.every_place,
            each_giver=part.each_giver,
            by_giver=part.by_giver,
            by_receiver=part.by_receiver,
        )
        if region.unmarked_givers is not None:
            await cancel_trailing_tasks([answered])
    region = finished_region(region, part, request=request, max_candidates=policy.max_candidates)
    # Release the buffered events ahead of the marker when the final region's words name
    # what it elected, so the request cannot answer as a catalogue on this part's account.
    if hold is not None and not (region.no_measure_matched or region.elected_measure_unnamed):
        await hold.release()
    # Ownership attaches the instant `region` is final, ahead of the marker.
    landed.append(region)
    await queue.put(_RegionDone(index=i, region=region))


def _served_qualifiers(
    part: InterpretedPart, scope: SourceScope | SourceRefusal | None
) -> tuple[CodedQualifier, ...]:
    """The coded qualifiers of `part` less each code posted by its number that no dataset the
    part may answer from has rows for (`CodeIndex.datasets_with_code`): the datasets of the
    sources `scope` names or, where it leaves a house default out, allows, else the house
    defaults. Such a code changes no part of the
    answer, and warns as unapplied (`interpreted._unapplied_phrases`)."""
    if not any(qualifier.posted for qualifier in part.coded_qualifiers):
        return part.coded_qualifiers
    index = get_index()
    datasets = frozenset(index.house_defaults().values())
    if isinstance(scope, SourceScope) and (scope.named or not datasets <= scope.allowed):
        datasets = scope.allowed
    return tuple(
        qualifier
        for qualifier in part.coded_qualifiers
        if (posted := qualifier.posted) is None
        or not datasets.isdisjoint(index.datasets_with_code(posted.code_system, posted.code_dcid))
    )


def _measure_words(
    variable: str, scope: SourceScope | SourceRefusal | None, code: PartCode | None
) -> str:
    """`variable` less the words of the sources its leg's `scope` resolved
    (`source_scope.without_source_words`) and of its publisher `code`
    (`source_code.without_code_words`), so one span has one reading on every door."""
    if isinstance(scope, SourceScope):
        variable = without_source_words(variable, scope)
    return variable if code is None else without_code_words(variable, code.code)


@dataclass(slots=True)
class _FanOutProgress:
    """Mutable fold state `run_parts`'s queue-draining loop
    threads through `_handle_fanout_item`: which leg indices have landed so
    far and the first hard failure any leg raised.
    """

    results: dict[int, RegionResult]
    n_pending: int
    first_failure: BaseException | None = None


def _handle_fanout_item(
    progress: _FanOutProgress, item: Event | _RegionDone | _TaskFailed
) -> Event | None:
    """Fold one queue item into `progress`, or pass an Event through
    unchanged. `_stream_one_variable` has already appended a `_RegionDone`'s
    region to `landed`, so this fold feeds only the terminal
    `out.regions` assembly at the end of `run_parts`.
    """
    if isinstance(item, _RegionDone):
        progress.results[item.index] = item.region
        progress.n_pending -= 1
        return None
    if isinstance(item, _TaskFailed):
        if progress.first_failure is None:
            progress.first_failure = item.exc
        progress.n_pending -= 1
        return None
    return item


async def run_parts(
    request: InterpretedRequest,
    *,
    deps: FanOutDeps,
    policy: RunPolicy,
    out: _FanOutResult,
) -> AsyncGenerator[Event]:
    """Run one leg per part of `request` and yield each leg's events as they arrive.

    The deadline and caller-initiated close cancel unfinished legs. Any
    abnormal exit also cancels and awaits every trailing task owned by landed
    regions. Cancellation runs in two passes so a pending cancellation during
    the awaits cannot leave later handles running. Normal completion, including
    a soft timeout, returns live handles through `out.regions`, one per part in posted
    order, a part the deadline cut answering `timed_out`.

    Each leg reads its part whole (`InterpretedPart`) and the request's door, query text
    and unclaimed stretches, and its region is finished with its part before it lands
    (`interpreted.finished_region`): its warnings, entity words and restatement. Under
    `policy.resolve_entities_first` the names every part leaves unpinned resolve in one
    batch first, timed in `request.timing` as ``resolve_entities``, and each leg starts
    from its part's resolutions and pins. Otherwise each leg starts from its pins only.
    When a part has table words,
    the request's text names sources and nothing else, and each leg withholds its `frame` and
    `shape` events until its final region shows those words name its elected measure. Once
    every leg has finished or been cancelled at the deadline, the unreleased events go into
    `out.withheld` (`_stream_one_variable`).
    """
    parts = request.parts
    queue: asyncio.Queue = asyncio.Queue()
    landed: list[RegionResult] = []
    # The request's single shared semaphore (dfo_apis.search.runtime.budgets.concurrency),
    # not one built here: dataset_resubmit.handle's identity/candidate
    # promotes draw from the SAME instance, so a mixed request's two tracks
    # share one ceiling instead of each reaching SEARCH_MAX_VARIABLE_CONCURRENCY
    # independently. Fail-closed -- bounded_semaphore() raises when called
    # outside core.resolve_events' scope, rather than silently running
    # this fan-out unbounded.
    sem = bounded_semaphore() if policy.use_semaphore else None
    phases = [LegPhase() for _ in parts]
    # Keep each leg's buffered events by index so they can be collected after cancellation.
    holds = (
        {i: HeldEvents(queue.put) for i in range(len(parts))}
        if any(part.table_words is not None for part in parts)
        else {}
    )
    resolved: list[dict[str, Resolution] | None]
    if policy.resolve_entities_first:
        t0 = now_ms()
        resolved = list(
            await _pre_resolved(parts, resolver=deps.resolver, deadline=policy.deadline)
        )
        request.timing["resolve_entities"] = now_ms() - t0
    else:
        resolved = [dict(part.pins) or None for part in parts]
    tasks = [
        asyncio.create_task(
            _stream_one_variable(
                part,
                i,
                request=request,
                deps=deps,
                policy=policy,
                pre_resolved=resolved[i],
                queue=queue,
                landed=landed,
                sem=sem,
                phase=phases[i],
                hold=holds.get(i),
            )
        )
        for i, part in enumerate(parts)
    ]

    progress = _FanOutProgress(results={}, n_pending=len(tasks))
    timed_out = False
    deadline = policy.deadline

    try:
        try:
            while progress.n_pending > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    timed_out = True
                    break
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=remaining)
                except TimeoutError:
                    timed_out = True
                    break
                ev = _handle_fanout_item(progress, item)
                if ev is not None:
                    yield ev

            # The deadline fired with legs still pending: any leg that finished
            # and enqueued its terminal marker in the instant the deadline fired
            # must not be discarded because this generator was briefly slow
            # (backpressure), so drain the queue before giving up.
            while progress.n_pending > 0 and not queue.empty():
                ev = _handle_fanout_item(progress, queue.get_nowait())
                if ev is not None:
                    yield ev
            if timed_out:
                _log_unfinished_legs(tasks, phases)
        finally:
            for t in tasks:
                if not t.done():
                    t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

        if progress.first_failure is not None:
            # Every leg finishes (or is cancelled above) before this fails loud,
            # matching `asyncio.gather(return_exceptions=True)`.
            try:
                raise progress.first_failure
            finally:
                # The failure's traceback refers to this frame, which would keep the legs'
                # states until a garbage collection.
                progress.first_failure = item = None
    except BaseException:
        # `out.regions` is never assigned on this path, so these handles
        # reach no caller. Cancelling every task and awaiting them stay two
        # loops: this exception can be, or be shadowed by, this generator's
        # pending cancellation, and an interleaved cancel-then-await per
        # region gives that cancellation its first landing point inside
        # region 0's await, leaking every later region. `task.cancel()`
        # awaits nothing, so every task is cancelled whatever happens to the
        # awaits.
        await cancel_trailing_tasks(landed)
        raise

    for i, part in enumerate(parts):
        if i not in progress.results:
            progress.results[i] = finished_region(
                _unanswered_leg(part, i, reason="timed_out"),
                part,
                request=request,
                max_candidates=policy.max_candidates,
            )
    out.regions = [progress.results[i] for i in range(len(parts))]
    out.withheld = [event for i in sorted(holds) for event in holds[i].withheld]
    out.timed_out = timed_out


def _log_unfinished_legs(tasks: Sequence[asyncio.Task], phases: Sequence[LegPhase]) -> None:
    """Log one line per leg still running when the soft deadline fired, naming its step."""
    for i, (task, phase) in enumerate(zip(tasks, phases, strict=True)):
        if not task.done():
            logger.warning(
                "soft deadline: leg %d of %d unfinished in phase %s", i, len(tasks), phase.name
            )


async def _pre_resolved(
    parts: Sequence[InterpretedPart], *, resolver: EntityResolver, deadline: float
) -> list[dict[str, Resolution]]:
    """Batch-resolve the entities unpinned in any part, then give each part its
    entities' resolutions with its pins.

    Each map keys by identity (`ParsedEntity.identity`). An entity resolves through its
    part's surface for it (`InterpretedPart.entity_surfaces`,
    `surface_resolution.resolve_names`), so an identity two parts post under two surfaces
    resolves once per surface, each in its resolver call; every other request makes one.
    An entity pinned everywhere is excluded, and so is an entity a part leaves out.
    """
    unpinned = list(
        dict.fromkeys(
            (identity, part.entity_surfaces.get(identity))
            for part in parts
            for identity in part.entities
            if identity not in part.pins
        )
    )
    # Each batch has an identity once.
    batches: list[dict[str, str | None]] = []
    for identity, surface in unpinned:
        batch = next((b for b in batches if identity not in b), None)
        if batch is None:
            batch = {}
            batches.append(batch)
        batch[identity] = surface
    # One batch per surface an identity is posted under, so up to one per part; the
    # request's variable-leg limit bounds how many run at once.
    permits = asyncio.Semaphore(settings().max_variable_concurrency)

    async def _resolve_batch(batch: dict[str, str | None]) -> dict[str, Resolution]:
        async with permits:
            return await _resolve_entities_bounded(
                list(batch),
                resolver=resolver,
                deadline=deadline,
                surfaces={
                    identity: surface for identity, surface in batch.items() if surface is not None
                },
            )

    resolutions = await gather_cancelling_siblings(_resolve_batch(batch) for batch in batches)
    by_pair = {
        (identity, batch[identity]): resolution
        for batch, batch_resolutions in zip(batches, resolutions, strict=True)
        for identity, resolution in batch_resolutions.items()
    }
    return [
        {
            **{
                identity: by_pair[identity, part.entity_surfaces.get(identity)]
                for identity in part.entities
                if identity not in part.pins
            },
            **part.pins,
        }
        for part in parts
    ]


async def _resolve_entities_bounded(
    unique_entities: list[str],
    *,
    resolver: EntityResolver,
    deadline: float,
    surfaces: Mapping[str, str] | None = None,
) -> dict[str, Resolution]:
    """Resolve the deduplicated names in one resolver call before fan-out.

    Caller-side limits cap the names at `SEARCH_MAX_ENTITIES` on every door
    (`entity_checks.check_entity_count`). `surfaces` maps a
    name to the query words it resolves through (`surface_resolution.resolve_names`).
    `await_bounded` bounds the wait by the shared monotonic deadline.
    """
    if not unique_entities:
        return {}

    resolutions = await await_bounded(
        resolve_names(unique_entities, resolver=resolver, surfaces=surfaces or {}),
        deadline=deadline,
    )
    return dict(zip(unique_entities, resolutions, strict=True))
