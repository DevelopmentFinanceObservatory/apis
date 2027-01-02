"""Async Search pipeline orchestration. `resolve_events` yields typed events and `resolve_async`
reads the one response from them.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import time
from collections.abc import AsyncGenerator, Callable, Generator, Iterable
from contextlib import aclosing, asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import date
from functools import partial
from typing import Protocol

import dfo_apis.search.runtime.config as config  # module-attribute access: SEARCH_ENGINE_MODEL/SEARCH_LLM_SEED are runtime-resolved
from dfo_apis.search.binding.binder_choice import configured_binder
from dfo_apis.search.binding.binders.base import Binder
from dfo_apis.search.binding.binders.fallback import Fallbacks, recording_fallbacks
from dfo_apis.search.families.values.walked_members import held_family_memo
from dfo_apis.search.models.parts.envelope import (
    QueryEcho,
    Warning,
)
from dfo_apis.search.models.parts.warning_codes import ORIGIN_CATALOGUE_STALE
from dfo_apis.search.models.request import (
    ParsedInput,
    RawTextInput,
    ResolveInput,
    ResolveRequest,
)
from dfo_apis.search.models.response import (
    NoDataPart,
    Resolution,
    ResolveResponse,
    UnsupportedPart,
)
from dfo_apis.search.models.terms.vocab import (
    NoDataReason,
)
from dfo_apis.search.reading.words.normalise import normalise_query
from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
from dfo_apis.search.retrieval.clients.graph_client import LiveGraphClient
from dfo_apis.search.retrieval.clients.sdmx import EngineSdmxClient, LiveSdmxClient
from dfo_apis.search.runtime.budgets.concurrency import scoped_concurrency
from dfo_apis.search.runtime.clients.llm import (
    LLM,
)
from dfo_apis.search.runtime.clients.llm_clients import SupportsLLM
from dfo_apis.search.runtime.degraded_reads import DegradedReads, recording_degraded_reads
from dfo_apis.search.runtime.request_clock import request_day, today
from dfo_apis.search.runtime.response_cache import ResponseCache
from dfo_apis.stores.specs.issued import IdentityVersion, validate_identity_version
from dfo_data_tools.datacommons.graph.read_tally import ReadTally, tallying_reads
from dfo_data_tools.datacommons.graph.request_facets import keeping_request_facets
from dfo_data_tools.datacommons.sdmx.client import SdmxClient as MaterialiseSdmxClient
from dfo_data_tools.datacommons.sdmx.request_tally import RequestTally, tallying_requests
from dfo_data_tools.indexes.binding.catalogue import current_catalogue
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.entity_resolution.admission import Admission
from dfo_data_tools.indexes.entity_resolution.resolver import EntityResolver
from dfo_data_tools.indexes.entity_resolution.shared import acquire_shared, release_shared
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import STALE_AFTER
from dfo_data_tools.indexes.origin_catalogue.serving.service import CatalogueSettings
from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot, get_coverage_service
from dfo_data_tools.indexes.skills_index.types import SkillsIndex
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from dfo_data_tools.materialise.reads import place_scope
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.platform.generation.protocol import GenerationProvider
from dfo_data_tools.platform.generation.provider import UNKNOWN_GENERATION
from dfo_data_tools.platform.runtime.build import build_commit
from dfo_data_tools.platform.telemetry.request_metrics import INSTANCE_ID, current_metrics
from dfo_data_tools.platform.telemetry.trace import (
    get_cloud_trace_id,
    get_trace_id,
    reset_cloud_trace_id,
    reset_trace_id,
    set_cloud_trace_id,
    set_trace_id,
)
from dfo_data_tools.platform.web import refusal
from dfo_data_tools.platform.wire.caller import DeliveryIdentity, current_delivery_identity
from search.engine.artifact_checks import index_drift_warning, pair_stale_warning, with_warning
from search.engine.assemble import (
    build_no_data_part,
    skills_index_unavailable_warning,
)
from search.engine.entry import described_dataset, parsed, raw_text
from search.engine.entry.correction_tally import tallying_corrections
from search.engine.entry.describe import DescribeInput, DescribeRequest
from search.engine.entry.params import EntryParams
from search.engine.entry.parser_read import ReaderNote, expected_reader
from search.engine.entry.studio_routing import RouteRecord, asks_for_routing, routes
from search.engine.envelope import (
    _terminal_events,
    make_diagnostics,
    make_response,
    now_ms,
    with_step_timing,
)
from search.engine.events import (
    DoneEvent,
    Event,
    InterpretationEvent,
    ResponseEvent,
    RouteEvent,
)
from search.engine.process_use import ProcessUse, measuring_process_use
from search.engine.resolve_trace import (
    TraceOutcome,
    await_resolve_trace,
    part_specs,
    queue_resolve_trace,
)
from search.engine.response_cache_flow import CacheScope

logger = logging.getLogger(__name__)


class SkillsIndexSource(Protocol):
    """`index` is None while no build has succeeded."""

    @property
    def index(self) -> SkillsIndex | None: ...


# Main pipeline.


_measured: ContextVar[bool] = ContextVar("resolve_measured", default=False)


@dataclass
class ResolveRecord:
    """What one resolve's log line reports, filled in as its events pass.

    `cache` is `inactive`, `miss`, `hit layer1` or `hit layer2`. `pre_ms` and `refresh_ms` stay None
    when the route does not set them.
    """

    cache: str = "inactive"
    not_stored: str | None = None
    response: ResolveResponse | None = None
    done: DoneEvent | None = None
    error_code: str | None = None
    spend_refused_by: str | None = None
    pre_ms: int | None = None
    refresh_ms: int | None = None
    studio_route: RouteRecord | None = None
    graph_reads: ReadTally | None = None
    sdmx_reads: RequestTally | None = None
    process_use: ProcessUse | None = None
    corrections: set[str] | None = None
    reader: ReaderNote | None = None
    started: float = field(default_factory=time.monotonic)
    stages: list[tuple[str, int]] = field(default_factory=list)
    metrics_noted: bool = False

    def mark(self, stage: str) -> None:
        self.stages.append((stage, round((time.monotonic() - self.started) * 1000)))

    def reading_fields(self) -> dict[str, object]:
        """No field contains a word of the question."""
        note = self.reader
        return {
            "reader": note.reader if note is not None else None,
            "fallback_reason": note.fallback_reason if note is not None else None,
            "corrections": sorted(self.corrections) if self.corrections is not None else None,
        }

    @contextmanager
    def measuring(self) -> Generator[None]:
        """Count the block's graph and SDMX requests, process use and corrections on this record.

        The outermost block measures and inner pipeline runs add to it, so a route that runs the
        pipeline several times for one answer counts one search.
        """
        if _measured.get():
            yield
            return
        token = _measured.set(True)
        try:
            with (
                tallying_reads() as self.graph_reads,
                tallying_requests() as self.sdmx_reads,
                measuring_process_use() as self.process_use,
                tallying_corrections() as self.corrections,
            ):
                yield
        finally:
            _measured.reset(token)


@asynccontextmanager
async def resolve_line(
    request: ResolveRequest,
    record: ResolveRecord,
    *,
    caller: str | None,
    transport: str,
    served_code: Callable[[Exception], str],
) -> AsyncGenerator[None]:
    """Write `request`'s `resolve` log line when the block ends.

    A route keeps the block outside the hard cap, and a logging failure never reaches it. The trace
    ids and delivery identity are read on entry, because a block abandoned at a `yield` closes later
    in a task outside the request's context. A cancelled block queues its trace without waiting, and
    the line is still written.
    """
    trace_id = get_trace_id()
    cloud_trace_id = get_cloud_trace_id()
    identity = current_delivery_identity()
    may_wait = True
    try:
        yield
    except BaseException as exc:
        record.error_code = served_code(exc) if isinstance(exc, Exception) else "cancelled"
        may_wait = isinstance(exc, Exception)
        raise
    finally:
        trace, pending = queue_resolve_trace(
            trace_id=trace_id,
            inp=request.input,
            response=record.response,
            error_code=record.error_code,
            surface=identity.surface.value,
        )
        task = asyncio.current_task()
        try:
            if pending is not None and may_wait and task is not None and not task.cancelling():
                trace = await await_resolve_trace(pending)
        finally:
            trace_token = set_trace_id(trace_id)
            cloud_trace_token = set_cloud_trace_id(cloud_trace_id)
            try:
                _log_resolve(
                    request,
                    record,
                    caller=caller,
                    transport=transport,
                    identity=identity,
                    trace=trace,
                )
            except Exception:
                logger.exception("resolve log line failed")
            finally:
                reset_cloud_trace_id(cloud_trace_token)
                reset_trace_id(trace_token)


def _close_each(closers: Iterable[Callable[[], object]]) -> None:
    """One failing closer must not skip the rest or replace the request's outcome."""
    for close in closers:
        try:
            close()
        except Exception:
            logger.exception("closing a request's client failed")


def _query_hmac(inp: ResolveInput) -> str | None:
    key = config.settings().query_hmac_key.get_secret_value()
    if not key or not isinstance(inp, RawTextInput):
        return None
    text = normalise_query(inp.query).casefold()
    return hmac.new(key.encode(), text.encode(), hashlib.sha256).hexdigest()


def _log_resolve(
    request: ResolveRequest,
    record: ResolveRecord,
    *,
    caller: str | None,
    transport: str,
    identity: DeliveryIdentity,
    trace: TraceOutcome,
) -> None:
    """Log one INFO line, `resolve ` then a JSON object, for a resolve a route ran.

    The line must contain no query text and no address: `query_hmac` is a keyed digest and
    `caller_key` a keyed digest of the caller. Request counts and process fields cover every
    pipeline run the answer took, and every other engine field is the first run's. `process_cpu_ms`
    is the whole process's, other requests included. `llm_usage` leaves out tokens of cut or aborted
    legs. A leg with a swallowed error is backfilled like a cut one, so only `degraded_leg` tells
    them apart.
    """
    options = request.response_options
    posted = options.model_dump(exclude_none=True) if options is not None else {}
    response = record.response
    timing = response.diagnostics.timing_ms if response is not None else None
    parts = response.parts if isinstance(response, Resolution) else []
    if response is None:
        outcome = None
    elif isinstance(response, Resolution):
        outcome = response.status
    else:
        outcome = response.kind
    inp = request.input
    done = record.done
    timed_out = _timed_out(record)
    note_metrics(request, record)
    graph_by_phase = (
        {
            phase: {"requests": reads.requests, "request_ms": round(reads.ms)}
            for phase, reads in record.graph_reads.by_phase().items()
        }
        if record.graph_reads is not None
        else None
    )
    sdmx_requests, sdmx_ms = (
        record.sdmx_reads.totals() if record.sdmx_reads is not None else (None, None)
    )
    use = record.process_use
    logger.info(
        "resolve %s",
        json.dumps(
            {
                "trace_id": get_trace_id(),
                "instance_id": INSTANCE_ID,
                "kind": inp.kind,
                "caller": caller,
                "surface": identity.surface.value,
                "caller_key": identity.caller,
                "mcp_client": identity.mcp_client,
                "turn_id": identity.turn_id,
                **{name: value for name, value in posted.items() if name.startswith("include_")},
                "skip_cache": options is not None and options.skip_cache,
                "transport": transport,
                "cache": record.cache,
                "not_stored": record.not_stored,
                "pre_ms": record.pre_ms,
                "refresh_ms": record.refresh_ms,
                "total_ms": timing.total if timing is not None else None,
                "by_step": timing.by_step if timing is not None else None,
                "parts_by_step": [
                    part.timing_ms.by_step if part.timing_ms is not None else None for part in parts
                ],
                "graph_requests": (
                    sum(reads["requests"] for reads in graph_by_phase.values())
                    if graph_by_phase is not None
                    else None
                ),
                "graph_request_ms": (
                    round(sum(reads.ms for reads in record.graph_reads.by_phase().values()))
                    if record.graph_reads is not None
                    else None
                ),
                "graph_by_phase": graph_by_phase,
                "sdmx_requests": sdmx_requests,
                "sdmx_request_ms": round(sdmx_ms) if sdmx_ms is not None else None,
                "process_cpu_ms": (
                    round(use.cpu_ms) if use is not None and use.cpu_ms is not None else None
                ),
                "other_searches": use.other_searches if use is not None else None,
                "outcome": outcome,
                "part_statuses": [part.status for part in parts],
                "parts": [
                    {
                        "status": part.status,
                        "spec_ids": [spec.spec_id for spec in part_specs(part)],
                    }
                    for part in parts
                ],
                "no_data_reasons": [
                    part.no_data.reason for part in parts if isinstance(part, NoDataPart)
                ],
                "unsupported_codes": [
                    part.unsupported.code for part in parts if isinstance(part, UnsupportedPart)
                ],
                "llm_usage": response.diagnostics.llm_usage if response is not None else None,
                "studio_route": (
                    record.studio_route.log_fields() if record.studio_route is not None else None
                ),
                **record.reading_fields(),
                "error_code": record.error_code,
                "spend_refused_by": record.spend_refused_by,
                "timed_out": timed_out,
                "degraded_leg": done.degraded_leg if done is not None else None,
                "query_hmac": _query_hmac(inp),
                "stages": [{"stage": stage, "ms": ms} for stage, ms in record.stages],
                "trace": trace,
            }
        ),
    )


def _timed_out(record: ResolveRecord) -> bool | None:
    if record.error_code == refusal.TIMEOUT_DEFAULT.code:
        return True
    return record.done.timed_out if record.done is not None else None


def note_metrics(request: ResolveRequest, record: ResolveRecord) -> None:
    """Put the resolve's fields on the request's metrics once.

    A route whose line follows the response notes them before the response leaves, since the metrics
    middleware logs when it ends.
    """
    metrics = current_metrics.get()
    if metrics is None or record.metrics_noted:
        return
    record.metrics_noted = True
    response = record.response
    done = record.done
    metrics.fields.update(
        cache_result=record.cache,
        problem_code=record.error_code,
        answered=response is not None and done is not None,
        timed_out=_timed_out(record),
        degraded=done.degraded_leg if done is not None else None,
        query_hmac=_query_hmac(request.input),
        model_usage=response.diagnostics.llm_usage if response is not None else None,
    )


@dataclass(frozen=True, slots=True)
class RequestBudget:
    """One resolve request's deadlines, as `time.monotonic()` values.

    At `soft` the fan-out answers with what it has. `hard` caps the request and bounds its graph and
    SDMX reads. `day` is read once, so a request that crosses midnight reads one day.
    """

    start_ms: int
    soft: float
    hard: float
    day: date


def request_budget(*, kind: str) -> RequestBudget:
    """A `dataset_resubmit` member walk may run past the soft deadline, so its grace starts at the
    full read's deadline.
    """
    start_ms = now_ms()
    settings = config.settings()
    origin = start_ms / 1000.0
    soft = origin + settings.request_timeout_s
    last_read = soft
    if kind == "dataset_resubmit":
        last_read = origin + settings.resubmit_full_read_timeout_s
    return RequestBudget(
        start_ms=start_ms,
        soft=soft,
        hard=last_read + settings.finalise_grace_s,
        day=today(),
    )


def _build_live_graph_client() -> LiveGraphClient:
    """Only for a script or test outside `search_surface()`'s lifespan, which injects a shared
    client.
    """
    return LiveGraphClient.from_search_settings(config.settings())


async def resolve_events(
    request: ResolveRequest | DescribeRequest,
    *,
    identity_version: IdentityVersion,
    graph: EngineGraphClient | None = None,
    resolver: EntityResolver | None = None,
    admission: Admission | None = None,
    llm: SupportsLLM | None = None,
    sdmx: EngineSdmxClient | None = None,
    materialise_graph: GraphReader | None = None,
    materialise_sdmx: MaterialiseSdmxClient | None = None,
    rate_cache: RateTableCache | None = None,
    shared_skills_index: SkillsIndexSource | None = None,
    response_cache: ResponseCache | None = None,
    generation: GenerationProvider = UNKNOWN_GENERATION,
    budget: RequestBudget | None = None,
    record: ResolveRecord | None = None,
    binder: Binder | None = None,
) -> AsyncGenerator[Event]:
    """Yield typed events for one resolve request, ending with one `ResponseEvent` and a
    `DoneEvent`. Failures propagate to the route.

    Missing graph, LLM or SDMX clients are built here and closed on exit. The response still states
    the figures of withdrawn datasets. `response_cache=None` disables caching. Without `budget` the
    request starts here, and the route, not a direct caller, writes the log line.
    """
    validate_identity_version(identity_version)
    if budget is None:
        budget = request_budget(kind=request.input.kind)
    start_ms = budget.start_ms
    record = record if record is not None else ResolveRecord()
    owns_graph = graph is None
    _graph = graph
    owns_sdmx = sdmx is None
    _sdmx = sdmx
    _shared_resolvekit = None
    try:
        request_rate_cache = rate_cache.for_request() if rate_cache is not None else None
        _graph = graph if graph is not None else _build_live_graph_client()
        _llm = llm or LLM()
        _sdmx = sdmx if sdmx is not None else LiveSdmxClient()
        if resolver is not None:
            _resolver = resolver
        else:
            _shared_resolvekit = acquire_shared()
            _resolver = EntityResolver(
                graph=_graph, shared=_shared_resolvekit, generation=generation, code_index=get_index
            )
        _admission = (
            admission if admission is not None else Admission(graph=_graph, generation=generation)
        )

        # The request binds one artefact set: catalogue, coverage snapshot, code index and one
        # generation stamp per cache scope. Separate coverage reads could straddle a swap. Both
        # reads sit inside the `try`, so the clients are released whatever raises.
        coverage_t0 = now_ms()
        coverage = get_coverage_service().snapshot()
        coverage_ms = now_ms() - coverage_t0
        checks = CatalogueSettings()
        async with scoped_concurrency():
            with (
                held_family_memo(),
                place_scope.waiting_once(),
                keeping_request_facets(),
                recording_fallbacks() as fallbacks,
                recording_degraded_reads() as request_reads,
                record.measuring(),
            ):
                pipeline = _resolve_pipeline_events(
                    request,
                    identity_version=identity_version,
                    graph=_graph,
                    resolver=_resolver,
                    admission=_admission,
                    llm=_llm,
                    sdmx=_sdmx,
                    binder=binder,
                    start_ms=start_ms,
                    deadline=budget.soft,
                    day=budget.day,
                    materialise_graph=materialise_graph,
                    materialise_sdmx=materialise_sdmx,
                    rate_cache=request_rate_cache,
                    shared_skills_index=shared_skills_index,
                    response_cache=response_cache,
                    generation=generation,
                    coverage_snapshot=coverage,
                    warn_index_drift=checks.warn_index_drift,
                    record=record,
                    fallbacks=fallbacks,
                    request_reads=request_reads,
                )
                async with aclosing(pipeline):
                    async for event in pipeline:
                        event = _with_request_step(
                            _with_stale_catalogue_warning(event), step="coverage", ms=coverage_ms
                        )
                        if isinstance(event, ResponseEvent):
                            event = _with_response_warning(
                                event,
                                pair_stale_warning(
                                    current_catalogue(),
                                    coverage.manifest,
                                    warn=checks.warn_pair_stale,
                                ),
                            )
                            record.response = event.response
                        elif isinstance(event, DoneEvent):
                            record.done = event
                        yield event
    finally:
        closers: list[Callable[[], object]] = []
        if owns_graph and hasattr(_graph, "close"):
            closers.append(_graph.close)  # ty: ignore[invalid-argument-type]  # hasattr
        if owns_sdmx and hasattr(_sdmx, "close"):
            closers.append(_sdmx.close)  # ty: ignore[invalid-argument-type]  # hasattr
        if _shared_resolvekit is not None:
            closers.append(partial(release_shared, _shared_resolvekit))
        _close_each(closers)


def _with_request_step(event: Event, *, step: str, ms: int) -> Event:
    """Runs after the response cache, so a cached answer reports this request's time."""
    if not isinstance(event, ResponseEvent):
        return event
    diagnostics = event.response.diagnostics
    timing = diagnostics.timing_ms
    if timing is None:
        return event
    stepped = timing.model_copy(update={"by_step": {step: ms, **(timing.by_step or {})}})
    return ResponseEvent(
        response=event.response.model_copy(
            update={"diagnostics": diagnostics.model_copy(update={"timing_ms": stepped})}
        )
    )


def _routing_text(inp: ResolveInput | DescribeInput) -> str:
    """The text a request is routed to its binder on, without `raw_query`, which is for echo only."""
    if isinstance(inp, RawTextInput):
        return inp.query
    if isinstance(inp, DescribeInput):
        return inp.entry.dataset_id
    return json.dumps(
        inp.model_dump(mode="json", exclude={"raw_query"}),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )


def _with_response_warning(event: ResponseEvent, warning: Warning | None) -> ResponseEvent:
    if warning is None:
        return event
    return ResponseEvent(response=with_warning(event.response, warning))


def _with_index_drift_warning(event: Event, *, warn: bool) -> Event:
    """Runs before the response cache stores the answer, since a cached answer's Specs state no
    members to check. The cache key pins the catalogue build and code index, so the warning stays
    true.
    """
    if not isinstance(event, ResponseEvent):
        return event
    return _with_response_warning(
        event,
        index_drift_warning(
            event.response, catalogue=current_catalogue(), index=get_index(), warn=warn
        ),
    )


def _with_stale_catalogue_warning(event: Event) -> Event:
    """Runs after the response cache, so a cached answer reports the catalogue's age when served."""
    if not isinstance(event, ResponseEvent):
        return event
    catalogue = current_catalogue()
    if not catalogue.is_stale():
        return event
    warning = Warning(
        code=ORIGIN_CATALOGUE_STALE,
        severity="warn",
        message=(
            f"The origin catalogue is more than {STALE_AFTER.days} days old: this answer "
            f"admits data by build {catalogue.build_id!r}, built "
            f"{catalogue.built_at.date().isoformat()}."
        ),
    )
    return _with_response_warning(event, warning)


async def _resolve_pipeline_events(
    request: ResolveRequest | DescribeRequest,
    *,
    identity_version: IdentityVersion,
    graph: EngineGraphClient,
    resolver: EntityResolver,
    admission: Admission,
    llm: SupportsLLM,
    sdmx: EngineSdmxClient,
    binder: Binder | None,
    start_ms: int,
    deadline: float,
    day: date,
    materialise_graph: GraphReader | None = None,
    materialise_sdmx: MaterialiseSdmxClient | None = None,
    rate_cache: RateTableCache | None = None,
    shared_skills_index: SkillsIndexSource | None = None,
    response_cache: ResponseCache | None,
    generation: GenerationProvider = UNKNOWN_GENERATION,
    coverage_snapshot: CoverageSnapshot,
    warn_index_drift: bool,
    record: ResolveRecord,
    fallbacks: Fallbacks,
    request_reads: DegradedReads,
) -> AsyncGenerator[Event]:
    """Compute shared request settings, then dispatch by input kind.

    `shared_skills_index` is read once so every stage uses one snapshot. The response cache keys on
    the binder. A call served from its fallback binder, or any cut read in `request_reads`, keeps
    the response out of the cache.
    """
    inp = request.input

    include_option_coverage = bool(
        request.response_options and request.response_options.include_option_coverage
    )

    include_observations = bool(
        request.response_options and request.response_options.include_observations
    )

    # Read one index snapshot for the whole request. None when disabled, uninjected or unbuilt.
    include_skills = bool(request.response_options and request.response_options.include_skills)
    skills_index: SkillsIndex | None = (
        shared_skills_index.index if shared_skills_index is not None else None
    )

    # A candidates part has at least two.
    _max_cand = max(2, config.settings().max_candidates)

    pac: bool = config.settings().seam_default

    today = day.isoformat()

    binder = binder if binder is not None else configured_binder(_routing_text(inp))

    # Routing joins the cache key, so routed and unrouted answers never serve each other.
    studio_routing = not isinstance(inp, DescribeInput) and routes(inp)
    if studio_routing:
        record.studio_route = RouteRecord()
    elif not isinstance(inp, DescribeInput) and asks_for_routing(inp):
        record.studio_route = RouteRecord.router_off()

    params = EntryParams(
        identity_version=identity_version,
        deadline=deadline,
        max_candidates=_max_cand,
        pac=pac,
        include_option_coverage=include_option_coverage,
        include_observations=include_observations,
        include_skills=include_skills,
        skills_index=skills_index,
        coverage=coverage_snapshot,
        binder=binder,
        studio_routing=studio_routing,
    )

    if isinstance(inp, DescribeInput):
        described = described_dataset.handle(
            inp,
            graph=graph,
            sdmx=sdmx,
            materialise_graph=materialise_graph,
            materialise_sdmx=materialise_sdmx,
            start_ms=start_ms,
            params=params,
            rate_cache=rate_cache,
        )
        day_token = request_day.set(day)
        try:
            async with aclosing(described):
                async for ev in described:
                    yield _with_index_drift_warning(ev, warn=warn_index_drift)
        finally:
            request_day.reset(day_token)
        return

    assert isinstance(request, ResolveRequest)
    scope = CacheScope(
        response_cache,
        identity_version=identity_version,
        request=request,
        start_ms=start_ms,
        deadline=deadline,
        build_commit=build_commit(),
        binder=binder,
        fallbacks=fallbacks,
        request_reads=request_reads,
        seed=config.settings().llm_seed,
        today=today,
        max_candidates=_max_cand,
        seam_default=pac,
        generation=generation,
        coverage=coverage_snapshot,
        skills_index_incomplete=(
            include_skills and skills_index is not None and skills_index.may_omit_published_skills
        ),
        studio_routing=studio_routing,
    )

    if inp.kind not in ("raw_text", "parsed"):
        # Defensive fallback for an unknown input kind.
        response = _quick_no_data(
            reason="variable_not_resolved",
            query="",
            engine_build=build_commit(),
            start_ms=start_ms,
            include_skills=include_skills,
            skills_index=skills_index,
        )
        for ev in _terminal_events(response, degraded_leg=False):
            yield ev
        return

    # `finally` releases any unpublished lease if the request raises.
    lookup_ms: int | None = None
    day_token = request_day.set(day)
    try:
        if isinstance(inp, RawTextInput):
            # Key the first lookup by raw query and expected reader. A hit skips the read and
            # binding.
            reader, fallback_reason = expected_reader()
            record.reader = ReaderNote()
            lookup_t0 = now_ms()
            cached = await scope.lookup_raw(inp.query, reader=reader)
            lookup_ms = now_ms() - lookup_t0
            if cached is not None:
                record.reader.reader, record.reader.fallback_reason = reader, fallback_reason
                if record.studio_route is not None:
                    record.studio_route.note_cached(cached.route, shared=scope.served_unstored)
                for ev in scope.hit_events(cached, offers_route=True):
                    yield ev
                return
            events = raw_text.handle(
                inp,
                graph=graph,
                resolver=resolver,
                admission=admission,
                llm=llm,
                sdmx=sdmx,
                materialise_graph=materialise_graph,
                materialise_sdmx=materialise_sdmx,
                start_ms=start_ms,
                params=params,
                rate_cache=rate_cache,
                scope=scope,
                route_record=record.studio_route,
                reader_note=record.reader,
            )
        else:
            assert isinstance(inp, ParsedInput)
            events = parsed.handle(
                inp,
                graph=graph,
                resolver=resolver,
                admission=admission,
                llm=llm,
                sdmx=sdmx,
                materialise_graph=materialise_graph,
                materialise_sdmx=materialise_sdmx,
                start_ms=start_ms,
                params=params,
                rate_cache=rate_cache,
                scope=scope,
            )
        async with aclosing(events):
            async for ev in events:
                ev = _with_index_drift_warning(ev, warn=warn_index_drift)
                await scope.observe(ev)
                if isinstance(ev, ResponseEvent) and scope.active and lookup_ms is not None:
                    ev = ResponseEvent(
                        response=with_step_timing(ev.response, "cache_lookup", lookup_ms)
                    )
                yield ev
    finally:
        request_day.reset(day_token)
        record.cache = scope.outcome
        record.not_stored = scope.not_stored
        await scope.release()


async def resolve_async(
    request: ResolveRequest | DescribeRequest,
    *,
    identity_version: IdentityVersion,
    graph: EngineGraphClient | None = None,
    resolver: EntityResolver | None = None,
    admission: Admission | None = None,
    llm: SupportsLLM | None = None,
    sdmx: EngineSdmxClient | None = None,
    materialise_graph: GraphReader | None = None,
    materialise_sdmx: MaterialiseSdmxClient | None = None,
    rate_cache: RateTableCache | None = None,
    shared_skills_index: SkillsIndexSource | None = None,
    response_cache: ResponseCache | None = None,
    generation: GenerationProvider = UNKNOWN_GENERATION,
    budget: RequestBudget | None = None,
    record: ResolveRecord | None = None,
    binder: Binder | None = None,
    on_interpretation: Callable[[InterpretationEvent, RouteEvent | None], None] | None = None,
) -> ResolveResponse:
    """The response of `resolve_events`.

    It still states the figures of withdrawn datasets, so a caller that shows it must withhold them
    (`withheld_figures.withhold`). `on_interpretation` is not called where the run has no
    interpretation to send, such as a layer-1 cache hit.
    """
    response: ResolveResponse | None = None
    timed_out: bool = False
    events = resolve_events(
        request,
        identity_version=identity_version,
        graph=graph,
        resolver=resolver,
        admission=admission,
        llm=llm,
        sdmx=sdmx,
        materialise_graph=materialise_graph,
        materialise_sdmx=materialise_sdmx,
        rate_cache=rate_cache,
        shared_skills_index=shared_skills_index,
        response_cache=response_cache,
        generation=generation,
        binder=binder,
        budget=budget,
        record=record,
    )
    offer: RouteEvent | None = None
    interpreted = False
    async for event in events:
        if isinstance(event, ResponseEvent):
            response = event.response
        elif isinstance(event, DoneEvent):
            timed_out = event.timed_out
        elif isinstance(event, RouteEvent):
            offer = event
        elif isinstance(event, InterpretationEvent) and not interpreted:
            interpreted = True
            if on_interpretation is not None:
                on_interpretation(event, offer)
    assert response is not None, "resolve_events must yield exactly one response event"
    diagnostics = response.diagnostics.model_copy(update={"timed_out": timed_out})
    return response.model_copy(update={"diagnostics": diagnostics})


def _quick_no_data(
    *,
    reason: NoDataReason,
    query: str,
    engine_build: str,
    start_ms: int,
    include_skills: bool = False,
    skills_index: SkillsIndex | None = None,
) -> Resolution:
    total_ms = now_ms() - start_ms
    echo = QueryEcho(
        entry_path="raw_text",
        raw_query=query or None,
        normalized_query=None,
        extract_skipped=True,
    )
    skills_warnings = [
        w
        for w in (
            skills_index_unavailable_warning(
                include_skills=include_skills, skills_index=skills_index
            ),
        )
        if w is not None
    ]
    diag = make_diagnostics(engine_build, skills_warnings, {}, total_ms)
    part = build_no_data_part(
        reason,
        variable_text=query.strip() or None,
        warnings=[],
        include_skills=include_skills,
        skills_index=skills_index,
    )
    return make_response(
        echo, diag, [part], include_skills=include_skills, skills_index=skills_index
    )
