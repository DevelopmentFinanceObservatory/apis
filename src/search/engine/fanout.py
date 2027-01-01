"""Run one leg per part of a request under a semaphore and a soft deadline, after batch entity
pre-resolution.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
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
from dfo_apis.search.reading.matches.qualifier_match import CodedQualifier, recall_text
from dfo_apis.search.reading.matches.stated_scope import without_scope_phrases
from dfo_apis.search.reading.matches.surface_resolution import resolve_names
from dfo_apis.search.reading.words.role_text import DoorRole
from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
from dfo_apis.search.retrieval.clients.sdmx import EngineSdmxClient
from dfo_apis.search.runtime.budgets.concurrency import bounded_semaphore
from dfo_apis.search.runtime.budgets.deadline import (
    await_bounded,
    gather_cancelling_siblings,
)
from dfo_apis.search.runtime.budgets.leg_phase import LegPhase, enter_phase, track_leg_phase
from dfo_apis.search.runtime.clients.llm_clients import SupportsLLM, sum_usage
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.errors import (
    RATE_TABLE_REFUSALS,
    EngineInfraError,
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
from search.engine.region.pipeline import resolve_variable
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
    entities: list[str]
    entity_roles: dict[str, list[DoorRole]]
    member_entities: frozenset[str]
    whole_entities: frozenset[str]
    source_scope: SourceScope | SourceRefusal | None
    source_code: PartCode | None = None


@dataclass(frozen=True, slots=True)
class FanOutResult:
    """One region per part in posted order. A part the soft deadline cut answers `timed_out`."""

    regions: list[RegionResult]
    timed_out: bool


def _bind_phrases(
    dropped_qualifier_phrases: list[str] | None, operations: Sequence[Operation]
) -> list[str] | None:
    """The leg's dropped phrases then its operation phrases, each once.

    Bind treats the two alike, so a phrase extract records as an operation still opens the slot it
    names.
    """
    if not operations:
        return dropped_qualifier_phrases
    return list(
        dict.fromkeys([*(dropped_qualifier_phrases or ()), *(o.phrase for o in operations)])
    )


@dataclass(frozen=True, slots=True)
class FanOutDeps:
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


@dataclass(frozen=True, slots=True)
class RunPolicy:
    """How a request's legs run.

    Under `degrade_on_error` a leg's application error becomes a `no_data` part, otherwise any error
    fails the response. `max_candidates` None means the setting's.
    """

    deadline: float
    degrade_on_error: bool
    use_semaphore: bool
    resolve_entities_first: bool = False
    max_candidates: int | None = None
    pac: bool = False
    include_option_coverage: bool = False
    include_observations: bool = False


def _leg_reading(part: InterpretedPart) -> LegReading:
    return LegReading(
        entities=list(part.entities),
        entity_roles=dict(part.entity_roles),
        member_entities=part.member_entities,
        whole_entities=part.whole_entities,
        source_scope=part.source_scope,
        source_code=part.source_code,
    )


def _leg_recall_text(part: InterpretedPart) -> str:
    """`part`'s measure less its source and code words, then every coded qualifier's phrase
    verbatim.
    """
    return recall_text(
        _measure_words(part.variable_text, part.source_scope, part.source_code),
        part.coded_qualifiers,
    )


def _unanswered_leg(part: InterpretedPart, index: int, *, failed: bool = False) -> RegionResult:
    """The `timed_out` result of a leg with no answer: cut by the soft deadline, or `failed` with a
    swallowed error, which marks it `degraded`.
    """
    return RegionResult(
        variable_text=_leg_recall_text(part),
        status="no_data",
        specs=(),
        no_data_reason="timed_out",
        warnings=(),
        timing_by_step={},
        earliest_index=index,
        operations=part.operations,
        separate=part.separate,
        source_unanswered=failed,
        degraded=failed,
    )


async def _run_one_variable(
    part: InterpretedPart,
    i: int,
    *,
    request: InterpretedRequest,
    deps: FanOutDeps,
    policy: RunPolicy,
    pre_resolved: dict[str, Resolution] | None,
    sem: asyncio.Semaphore | None,
    phase: LegPhase,
) -> RegionResult:
    """Run the leg of `part`, the request's part `i`, to its final region.

    Under `policy.degrade_on_error` a non-infrastructure error becomes `no_data`. `EngineInfraError`
    and `RATE_TABLE_REFUSALS` always fail the response. Source and publisher-code words leave the
    measure, and a source or code refusal answers `no_data` without running any step. A part asking
    for a year after today's reads that year first and falls back to the years with data.
    """
    track_leg_phase(phase)
    v = part.variable_text
    scope_intake = part.scope_intake
    open_axes = part.open_axes
    separate = part.separate
    own = _leg_reading(part)

    def texts(reading: LegReading) -> tuple[str, str]:
        words = _measure_words(v, reading.source_scope, reading.source_code)
        return words, recall_text(words, part.coded_qualifiers)

    def measure_text(text: str, reading: LegReading) -> str:
        words = _measure_words(text, reading.source_scope, reading.source_code)
        return without_scope_phrases(words, scope_intake) or words

    def detect_text(reading: LegReading) -> str:
        """The text the pass of `reading` recalls on, without scope-phrase words unless they fill
        it. A code posted by number appears by its label, since no series name has the number.
        """
        coded = tuple(
            CodedQualifier(phrase=posted.label, spans=(), matches=())
            if (posted := qualifier.posted)
            else qualifier
            for qualifier in _served_qualifiers(part, reading.source_scope)
        )
        variable_text = recall_text(texts(reading)[0], coded)
        return without_scope_phrases(variable_text, scope_intake) or variable_text

    async def _run(reading: LegReading, part: InterpretedPart) -> RegionResult:
        scope = reading.source_scope
        part_code = reading.source_code
        words = texts(reading)[0]
        if isinstance(scope, SourceRefusal):
            return source_refusal_result(words, scope, timing_by_step=request.timing)
        if scope is not None and not scope.allowed:
            return empty_scope_result(words, scope, timing_by_step=request.timing)
        if isinstance(part_code, SourceCodeRefusal):
            return source_code_refusal_result(words, part_code, timing_by_step=request.timing)
        # Scope-phrase words belong to the scope entry alone, so binders and qualifier matching read
        # the texts without them. The restatement keeps them, so posting it states the same scope.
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
            coverage=deps.coverage,
            door=request.door,
            scope_intake=scope_intake,
            sources_alone=part.table_words,
            posted_quantity=part.quantity,
            givers_alone=part.givers_alone,
            options=EngineOptions(
                deadline=policy.deadline,
                include_option_coverage=policy.include_option_coverage,
                include_observations=policy.include_observations,
                materialise_graph=deps.materialise_graph,
                materialise_sdmx=deps.materialise_sdmx,
                rate_cache=deps.rate_cache,
            ),
        )

    async def _answer() -> tuple[InterpretedPart, RegionResult]:
        """The part as answered, and its region. A part dated after this year asks for those years
        first, which a source may project, and only then for a forecast over the years with data.
        """
        if part.unprojected is None:
            return part, await _run(own, part)
        region = await _run(own, part)
        # Other years would lift no other refusal.
        reasons = NO_DATA_REASONS | {"rate_coverage_gap"}
        if region.status != "no_data" or region.no_data_reason not in reasons:
            return part, region
        forecast = with_forecast(part)
        answer = await _run(own, forecast)
        # A read lost in the first attempt may have been of the projection.
        return forecast, dataclasses.replace(
            answer,
            degraded=answer.degraded or region.degraded,
            search_unfinished=answer.search_unfinished or region.search_unfinished,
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
        # Infrastructure and conversion-table failures refuse the request, since a placeholder
        # `no_data` would read as missing data.
        if isinstance(exc, (EngineInfraError, *RATE_TABLE_REFUSALS)) or not policy.degrade_on_error:
            raise
        region = _unanswered_leg(part, i, failed=True)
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
    return finished_region(region, part, request=request, max_candidates=policy.max_candidates)


def _served_qualifiers(
    part: InterpretedPart, scope: SourceScope | SourceRefusal | None
) -> tuple[CodedQualifier, ...]:
    """The coded qualifiers of `part` less each posted-by-number code that no dataset the part may
    answer from has rows for. Such a code warns as unapplied.
    """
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
    """`variable` without the words of its resolved sources and publisher code, so one span has one
    reading on every door.
    """
    if isinstance(scope, SourceScope):
        variable = without_source_words(variable, scope)
    return variable if code is None else without_code_words(variable, code.code)


async def run_parts(
    request: InterpretedRequest, *, deps: FanOutDeps, policy: RunPolicy
) -> FanOutResult:
    """Run one leg per part of `request` side by side and return their regions.

    The deadline and a cancelled caller cancel unfinished legs and await them. When a leg fails, the
    others finish first and the earliest failure is raised.
    """
    parts = request.parts
    # One semaphore shared by every leg and read of the request. `bounded_semaphore()` raises
    # outside `core.resolve_events`' scope rather than run unbounded.
    sem = bounded_semaphore() if policy.use_semaphore else None
    phases = [LegPhase() for _ in parts]
    resolved: list[dict[str, Resolution] | None]
    if policy.resolve_entities_first:
        t0 = now_ms()
        resolved = list(
            await _pre_resolved(parts, resolver=deps.resolver, deadline=policy.deadline)
        )
        request.timing["resolve_entities"] = now_ms() - t0
    else:
        resolved = [dict(part.pins) or None for part in parts]
    failures: list[Exception] = []

    async def leg(i: int, part: InterpretedPart) -> RegionResult:
        try:
            return await _run_one_variable(
                part,
                i,
                request=request,
                deps=deps,
                policy=policy,
                pre_resolved=resolved[i],
                sem=sem,
                phase=phases[i],
            )
        except Exception as exc:
            failures.append(exc)
            raise

    tasks = [asyncio.create_task(leg(i, part)) for i, part in enumerate(parts)]
    timed_out = True
    try:
        if (remaining := policy.deadline - time.monotonic()) > 0:
            await asyncio.wait(tasks, timeout=remaining)
            # A blocked loop can find every leg finished past the deadline, and the answer is still
            # timed out.
            timed_out = (
                not all(task.done() for task in tasks) or time.monotonic() >= policy.deadline
            )
        if timed_out:
            _log_unfinished_legs(tasks, phases)
        # What a leg does while being cancelled changes nothing: it was cut.
        in_time = [task.done() for task in tasks]
        raised = failures[:1]
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        answered = await asyncio.gather(*tasks, return_exceptions=True)
        # A failed task's traceback refers to the leg's states, so drop the references.
        task = None
        tasks.clear()

    if raised:
        try:
            raise raised[0]
        finally:
            # The traceback refers to this frame, which would keep the legs' states until garbage
            # collection.
            raised.clear()
            failures.clear()
            answered.clear()
    failures.clear()
    answered = [region if done else None for region, done in zip(answered, in_time, strict=True)]

    # A leg cancelled from inside answers as one the deadline cut.
    timed_out = timed_out or not all(isinstance(region, RegionResult) for region in answered)
    regions = [
        region
        if isinstance(region, RegionResult)
        else finished_region(
            _unanswered_leg(part, i),
            part,
            request=request,
            max_candidates=policy.max_candidates,
        )
        for i, (part, region) in enumerate(zip(parts, answered, strict=True))
    ]
    return FanOutResult(regions=regions, timed_out=timed_out)


def _log_unfinished_legs(tasks: Sequence[asyncio.Task], phases: Sequence[LegPhase]) -> None:
    for i, (task, phase) in enumerate(zip(tasks, phases, strict=True)):
        if not task.done():
            logger.warning(
                "soft deadline: leg %d of %d unfinished in phase %s", i, len(tasks), phase.name
            )


async def _pre_resolved(
    parts: Sequence[InterpretedPart], *, resolver: EntityResolver, deadline: float
) -> list[dict[str, Resolution]]:
    """Batch-resolve the unpinned entities, then give each part its resolutions and pins.

    An identity that two parts post under two surfaces resolves once per surface.
    """
    unpinned = list(
        dict.fromkeys(
            (identity, part.entity_surfaces.get(identity))
            for part in parts
            for identity in part.entities
            if identity not in part.pins
        )
    )
    batches: list[dict[str, str | None]] = []
    for identity, surface in unpinned:
        batch = next((b for b in batches if identity not in b), None)
        if batch is None:
            batch = {}
            batches.append(batch)
        batch[identity] = surface
    # One batch per surface, so up to one per part.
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
    """Resolve the names in one resolver call, bounded by the monotonic `deadline`. Callers cap the
    names at `SEARCH_MAX_ENTITIES`.
    """
    if not unique_entities:
        return {}

    resolutions = await await_bounded(
        resolve_names(unique_entities, resolver=resolver, surfaces=surfaces or {}),
        deadline=deadline,
    )
    return dict(zip(unique_entities, resolutions, strict=True))
