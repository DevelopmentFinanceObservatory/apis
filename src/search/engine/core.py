"""Async Search pipeline orchestration.

``resolve_events`` streams typed events. ``resolve_async`` buffers them into
one response. Per-variable work from recall through assembly is in
``region.resolve_variable``.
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
from datetime import UTC, date, datetime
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
    DatasetResubmitInput,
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
from dfo_apis.search.runtime.durable_memo import active_request, request_day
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
from dfo_data_tools.platform.memo import membership_day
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
from search.engine.asked import noting_left_out_once
from search.engine.assemble import (
    build_no_data_part,
    skills_index_unavailable_warning,
)
from search.engine.definition_rows import DefinitionWriter, definitions_first
from search.engine.entry import dataset_resubmit, parsed, raw_text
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
from search.engine.options.population_memo import OptionsPopulationMemo
from search.engine.process_use import ProcessUse, measuring_process_use
from search.engine.region.index_reads import scheduling_index_reads
from search.engine.region.place_options import PlaceOptionsPool, replayed_place_options
from search.engine.resolve_trace import (
    TraceOutcome,
    await_resolve_trace,
    part_specs,
    queue_resolve_trace,
)
from search.engine.response_cache_flow import CacheScope, PartMemoScope, mixer_verified
from search.engine.response_cache_memo import PartMemo
from search.engine.sources.wire import with_entry
from search.engine.withheld_figures import WithdrawnReader, withholding

logger = logging.getLogger(__name__)


class SkillsIndexSource(Protocol):
    """Anything exposing the current skills index, such as ``SharedSkillsIndex``.

    ``index`` is ``None`` while no build has succeeded.
    """

    @property
    def index(self) -> SkillsIndex | None: ...


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------


_measured: ContextVar[bool] = ContextVar("resolve_measured", default=False)
"""Whether the current context's work is inside a `ResolveRecord.measuring` block."""


@dataclass
class ResolveRecord:
    """What one resolve's log line reports, filled in as its events pass.

    `cache` is the response cache outcome: `inactive`, `miss`, `hit layer1` or `hit layer2`.
    `not_stored` is why the response cache did not store a miss's answer
    (`CacheScope.not_stored`), None when it did or had none to store.
    `memo_hits` and `memo_misses` count a `dataset_resubmit` request's part memo lookups, and
    stay None on every other request and when the memo is off. `response` and `done` are what
    the pipeline produced, None when it ended before them. `error_code` is how a request that
    did not run to its end ended (`resolve_line`), None for one that did. `spend_refused_by` is
    the limit on model spend that refused it: `caller`, its own, or `share`, everyone's. `delivered` says
    the SSE route's last frame has left, so nothing after it can end the request.
    `pre_ms` is the time from the platform middleware receiving the
    request to the route body having passed its input checks, and `refresh_ms` is the part of
    it spent in the generation refresh. Both stay None when the route does not set them.
    `studio_route` records a routed request's decision
    (`studio_routing.RouteRecord`), None for a request that is not routed. `graph_reads`
    tallies the graph requests the pipeline sent, by the leg phase that sent them
    (`dfo_data_tools.datacommons.graph.read_tally`), and `sdmx_reads` its SDMX requests
    (`dfo_data_tools.datacommons.sdmx.request_tally`). `process_use` measures the process while
    the pipeline runs (`process_use.ProcessUse`). All three are None until `measuring` binds
    them.
    `stages` lists every stage a route marks after the pipeline (`mark`), in order, with the
    milliseconds from `started`, the record's creation. `metrics_noted` says the request's
    metrics already have the line's fields (`note_metrics`).
    `reader` is a raw_text request's reader and the reason the fallback read it
    (`parser_read.ReaderNote`), None for every other input kind.
    """

    cache: str = "inactive"
    not_stored: str | None = None
    memo_hits: int | None = None
    memo_misses: int | None = None
    response: ResolveResponse | None = None
    done: DoneEvent | None = None
    error_code: str | None = None
    spend_refused_by: str | None = None
    delivered: bool = False
    pre_ms: int | None = None
    refresh_ms: int | None = None
    studio_route: RouteRecord | None = None
    graph_reads: ReadTally | None = None
    sdmx_reads: RequestTally | None = None
    process_use: ProcessUse | None = None
    reader: ReaderNote | None = None
    started: float = field(default_factory=time.monotonic)
    stages: list[tuple[str, int]] = field(default_factory=list)
    metrics_noted: bool = False

    def mark(self, stage: str) -> None:
        """Record that `stage` ended now."""
        self.stages.append((stage, round((time.monotonic() - self.started) * 1000)))

    @contextmanager
    def measuring(self) -> Generator[None]:
        """Count on this record the graph and SDMX requests the block sends, and measure the
        process while it runs.

        The outermost block measures. A pipeline run inside one adds to it, whatever record
        that run has, so a route that runs the pipeline several times for one answer
        (`dfo_apis.v2.answer.route`) reports them all by opening the block around them, and they
        count as one search."""
        if _measured.get():
            yield
            return
        token = _measured.set(True)
        try:
            with (
                tallying_reads() as self.graph_reads,
                tallying_requests() as self.sdmx_reads,
                measuring_process_use() as self.process_use,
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

    A route has the block outside the hard cap. A failure reaching it reads the code
    `served_code` names, the one the route serves for it, and any other ending is a
    cancellation, since `asyncio.timeout` has turned the cap's into a `TimeoutError`. A
    logging failure neither replaces the response nor reaches the route.

    The SSE route sets `record.delivered` when its last frame has left, and reads delivery:
    a client that stalls delays the line, and one that leaves before taking the last frame
    reads `cancelled` even when the pipeline finished, since it never took the answer. The
    buffered route ends the block once the response is built, before it is sent, so its line
    cannot tell whether the client received the answer.

    The trace ids and the delivery identity are read on entry, and the trace ids bound for the
    line, which `JsonFormatter` stamps at format time, because an SSE body abandoned at a
    `yield` closes later in a separate task, outside the request's context, where the
    identity reads `UNRESOLVED_IDENTITY`.

    Before the line, the block queues the resolve's Langfuse trace (`queue_resolve_trace`) and
    waits up to `resolve_trace.EXPORT_WAIT_S` for export and records the outcome
    in `trace`. A block ended by cancellation or a closed body, or run in a task
    being cancelled, queues the trace without waiting, and a cancellation during the wait still
    writes the line before it propagates.
    """
    trace_id = get_trace_id()
    cloud_trace_id = get_cloud_trace_id()
    identity = current_delivery_identity()
    may_wait = True
    try:
        yield
    except BaseException as exc:
        if not record.delivered:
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
    """Run every closer, logging a failure, so one cannot skip the rest or replace the
    request's outcome."""
    for close in closers:
        try:
            close()
        except Exception:
            logger.exception("closing a request's client failed")


def _query_hmac(inp: ResolveInput) -> str | None:
    """The keyed digest of a raw_text query's cache text with case folded, None for other input
    kinds and when `SEARCH_QUERY_HMAC_KEY` is unset."""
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
    """Log one INFO line for a resolve a route ran (`resolve_line`), `resolve ` followed by a
    JSON object. A refusal at the route ahead of the pipeline logs none, and neither does a
    direct caller of `resolve_events`, `resolve_async` or `resolve`.

    The object includes the request's `trace_id`, the input kind, the caller's User-Agent, the
    posted `include_*` flags (an unposted flag is absent), `skip_cache`, the transport (`sse` or
    `buffered`), the response cache outcome and why a miss was not stored
    (`CacheScope.not_stored`), the part memo's hits and misses, the envelope's
    `timing_ms` total and `by_step`, and each part's `by_step`.

    The request counts and the process fields cover every pipeline run the answer took
    (`ResolveRecord.measuring`): route 4 of `/v2` runs it again for a restored search's edits
    and for each reading of an ambiguous name. Every other field read from the engine is the
    first run's: the cache and memo fields, the timing, `outcome`, the part lists,
    `llm_usage` and `degraded_leg`.

    `graph_requests` counts the graph requests the pipeline sent, retries included, and
    `graph_request_ms` sums each one's milliseconds from sending to its response headers.
    `graph_by_phase` splits both by the leg phase that sent the request
    (`leg_phase.enter_phase`), `{phase: {"requests": n, "request_ms": ms}}`, with
    `unphased` for reads outside a leg's phases. Request time is
    summed across concurrent reads, so a phase's `request_ms` can exceed its wall time.

    `sdmx_requests` counts the SDMX requests the pipeline sent, retries and hedge duplicates
    included, and `sdmx_request_ms` sums each one's milliseconds from sending to its response
    headers, so concurrent requests each add their time. The sum leaves out the wait for a
    request slot, reading and parsing the body, and a request that failed in transport or was
    still unanswered when the line was written. A read another search's request answered, or a
    cache, counts nothing here (`dfo_data_tools.datacommons.sdmx.request_tally`).

    `process_cpu_ms` is the processor time the whole process used while the pipeline ran, and
    `other_searches` how many other searches ran in the process during any part of that. The
    first includes every other request's work, background jobs and garbage collection, since
    searches share the event loop and its thread pools, and leaves out a thread of this search
    that goes on after a cut or a disconnect. At 0 `other_searches`, no other search is in it,
    though other work may be. Both leave out the route's work before and after the engine's
    (`process_use.ProcessUse`).

    The graph, SDMX and process fields are null when the pipeline never started, except on route 4 of
    `/v2`, whose measurement opens before the engine's set-up: a failure there logs the counts
    as 0.

    `instance_id` names the server process, a random id drawn when it starts, the same as on
    its `request_metrics` lines (`request_metrics.INSTANCE_ID`).

    `studio_route` is null on every request but a raw_text one routed to Studio
    (`studio_routing.routes`), which logs its decision, the reading's kind, and whether a
    fresh reading or a layer-1 hit served the route (`studio_routing.RouteRecord.log_fields`).
    A raw_text request that set `studio_routing` while the router is off logs `decision`
    ``none`` and `served` ``off``.

    `reader` names the reader of a raw_text query (`parser:<model>` or
    `fallback:<model>@<prompt digest>`, `entry.parser_read`), the one its layer-1 key names
    on a layer-1 hit, and `fallback_reason` why the fallback read it (a parser failure kind,
    `no_url` or `refused`), both null on other input kinds and before the read.

    `outcome` is the response's `status` for a resolution and its `kind` otherwise.
    `part_statuses` lists each part's status in order, `no_data_reasons` each no_data part's
    `reason` and `unsupported_codes` each unsupported part's `code`. `llm_usage` is
    `diagnostics.llm_usage`, so it leaves out tokens spent by cut or aborted legs.

    `error_code` says how a request that did not run to its end ended (`resolve_line`): the
    problem code the route served, or `cancelled`. `timeout` covers the hard cap and any
    `TimeoutError` that fails the request, such as a soft deadline the query's read or a
    `dataset_resubmit` parsed entry crossed. `timed_out` is true for a `timeout`, else the
    `done` event's flag, null before `done`. `degraded_leg` is the `done` event's flag, null
    before `done`. A leg cut at the soft deadline is backfilled as `no_data`/`timed_out`. A leg
    whose error was swallowed is backfilled the same way, so only `degraded_leg` tells it from a cut one.

    `stages` lists `{stage, ms}` for every stage the route marked after the pipeline
    (`ResolveRecord.mark`), in order, empty when it marks none.

    `query_hmac` is the HMAC-SHA-256 hex of `normalise_query(query).casefold()` for a raw_text
    query, the text the response cache keys on with case folded, under `SEARCH_QUERY_HMAC_KEY`.
    It is null for other input kinds and when the key is unset. It counts
    repeats within a deployment: digests do not compare across deployments, guessing a query
    offline needs the key, and rotating the key breaks repeat counts across the rotation. The
    line has no query text.

    Every response-derived field is null, and every list empty, when the request ended before
    its response event.

    `surface`, `caller_key`, `mcp_client` and `turn_id` come from the request's delivery
    identity (`dfo_data_tools.platform.wire.caller.delivery_identity`), read on entry to `resolve_line`.
    `surface` is `website`, `api` or `mcp` as a vouched upstream names it in `x-dfo-surface`,
    `studio` for a vouched `conversation:` caller, `direct` with no vouching principal and
    `unknown` for a vouched request naming none. `caller_key` is the identity's caller, an
    `ip:`, `user:` or `conversation:` key followed by 32 hex digits of a keyed digest,
    never an address, null when none resolves. `mcp_client` is the end client's MCP `initialize` name on an
    `mcp` request, `turn_id` the Studio turn on a `conversation:` caller's request, each null
    otherwise. `parts` lists one `{status, spec_ids}` per part in order, `spec_ids` the specs
    the part answers with in rank order, at most ten (`resolve_trace.part_specs`). `trace` is
    what became of the request's Langfuse trace (`resolve_trace.TraceOutcome`).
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
                "memo_hits": record.memo_hits,
                "memo_misses": record.memo_misses,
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
                "reader": record.reader.reader if record.reader is not None else None,
                "fallback_reason": (
                    record.reader.fallback_reason if record.reader is not None else None
                ),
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
    """True for a request the hard cap or another timeout failed, else the `done` event's
    flag, None before `done`."""
    if record.error_code == refusal.TIMEOUT_DEFAULT.code:
        return True
    return record.done.timed_out if record.done is not None else None


def note_metrics(request: ResolveRequest, record: ResolveRecord) -> None:
    """Put the resolve's fields on the request's metrics (`current_metrics`) once.

    `resolve_line` notes them when it writes the line. A route whose line follows the
    response, which the metrics middleware logs when it ends, notes them before the response
    leaves.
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
    """One resolve request's deadlines, measured from one clock origin.

    ``soft`` is the pipeline's deadline: the fan-out stops waiting for unfinished variables
    and answers with what it has. ``hard`` caps the whole request on both transports and
    bounds every graph and SDMX read it makes (``dfo_data_tools.platform.runtime.request_deadline``), so the
    partial answer has ``finalise_grace_s`` to land before it. Both are absolute
    ``time.monotonic()`` values. ``day`` is the UTC day the request reads as today, read
    once when the request starts, so every stage of a request that crosses midnight reads
    the same day.
    """

    start_ms: int
    soft: float
    hard: float
    day: date


def request_budget(*, kind: str) -> RequestBudget:
    """The budget of a resolve request of input ``kind`` that starts now.

    A ``dataset_resubmit`` whose member walk runs its full read reads until
    ``resubmit_full_read_timeout_s`` from the start (``dataset_resubmit.full_read_deadline_for``), so
    its grace runs from then.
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
        day=datetime.now(UTC).date(),
    )


def _build_live_graph_client() -> LiveGraphClient:
    """Build a LiveGraphClient from the process's SearchSettings.

    Used only when resolve_events/resolve_async is called with no injected
    graph client (a script or test running outside search_surface()'s
    lifespan, which builds and injects its shared instance instead).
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
    stream_slot_options: bool = False,
    materialise_graph: GraphReader | None = None,
    materialise_sdmx: MaterialiseSdmxClient | None = None,
    rate_cache: RateTableCache | None = None,
    population_memo: OptionsPopulationMemo | None = None,
    place_options_pool: PlaceOptionsPool | None = None,
    shared_skills_index: SkillsIndexSource | None = None,
    shared_memo_loop: bool = False,
    response_cache: ResponseCache | None = None,
    part_memo: PartMemo | None = None,
    generation: GenerationProvider = UNKNOWN_GENERATION,
    budget: RequestBudget | None = None,
    record: ResolveRecord | None = None,
    binder: Binder | None = None,
) -> AsyncGenerator[Event]:
    """Stream typed events for one resolve request.

    Success ends with exactly one ``response`` event followed by ``done``.
    Failures propagate to route-level sanitisation. ``resolve_async`` drains the
    stream and returns the same response.

    Missing graph, LLM, or SDMX clients are built here and closed on exit.
    Default resolvers and admissions are request-scoped. Production injects
    shared instances from the app lifespan. A default resolver acquires and
    releases shared resolvekit. A default admission owns its per-instance cache.
    One ``RequestScope`` spans the pipeline, sharing the concurrency limit
    and cancelling and awaiting trailing tasks on exit.

    ``stream_slot_options`` enables trailing ``slot_options`` and
    ``entity_options`` events after the response for raw-text SSE requests.
    The buffered ``resolve_async`` path leaves it off.

    The app lifespan supplies ``materialise_graph``, ``materialise_sdmx``,
    ``rate_cache``, ``population_memo``, ``place_options_pool``, and
    ``shared_skills_index``. Missing materialise clients reach the preview's
    fail-open guard. A missing rate cache uses handler defaults. A missing
    population memo bypasses memo lookup. A missing place-options pool skips
    those tasks. A missing skills snapshot emits ``skills_index_unavailable``
    when requested.

    ``response_cache=None`` disables caching. Raw-text and parsed requests use its
    per-request ``CacheScope``, built after ``max_candidates`` and PAC are resolved. It
    stores the event bundle of a request that streams trailing events and the response
    of any other. ``part_memo=None`` disables the part memo a ``dataset_resubmit``
    request's identity entries read through ``PartMemoScope``. ``generation`` supplies
    each scope's one graph stamp. The default stamp has key ``unknown`` and a short
    lifetime.

    The facets the request's reads return are kept until it ends
    (``keeping_request_facets``), so its steps share them without a second request.

    The request reads rate tables through one ``RateTableCache.for_request``
    view, so every spec it converts cites one version of each table.

    ``record`` collects what the request's ``resolve`` log line reports. The route writes the
    line (``resolve_line``), since only it sees how the request ended. A direct caller logs
    none.

    ``budget`` is the route's ``request_budget``, so the pipeline's soft deadline and the
    route's hard cap share one start. Without one the request starts here.

    ``binder`` reads the quantity and binds every part. ``None`` takes the one the request
    routes to (``binder_choice.configured_binder``). The cache key reads it.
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

        # The request binds one artefact set: the catalogue bound at entry, this coverage
        # snapshot, the process's code index and each cache scope's one generation stamp.
        # Separate coverage reads could straddle an artefact swap and mismatch its index and
        # stamp. Both reads sit inside the `try`, so the clients are released whatever raises.
        # The snapshot's time is a once-per-request step on the envelope's timing.
        coverage_t0 = now_ms()
        coverage = get_coverage_service().snapshot()
        coverage_ms = now_ms() - coverage_t0
        checks = CatalogueSettings()
        async with scoped_concurrency():
            with (
                scheduling_index_reads(shared_loop=shared_memo_loop),
                held_family_memo(),
                noting_left_out_once(),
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
                    stream_slot_options=stream_slot_options,
                    materialise_graph=materialise_graph,
                    materialise_sdmx=materialise_sdmx,
                    rate_cache=request_rate_cache,
                    population_memo=population_memo,
                    place_options_pool=place_options_pool,
                    shared_skills_index=shared_skills_index,
                    response_cache=response_cache,
                    part_memo=part_memo,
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
    """A response event whose envelope `timing_ms.by_step` starts with `step` at `ms`, for a
    step that runs once per request before the pipeline. It runs after the response cache, so
    a cached answer reports this request's time. Any other event passes through unchanged."""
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
    """The text a request is routed to its binder on, which is what resolution reads: a
    raw-text request's query, a described dataset's id, else the canonical JSON of a parsed
    or resubmitted request's input less `raw_query`, which is for echo only. A resubmitted
    request's identities are validated first (`dataset_resubmit.validate_posted_identities`),
    since the JSON writes each version 2 identity as its public definition."""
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
    """`event` with `warning` appended to its response's diagnostics, or `event` itself
    when `warning` is `None`."""
    if warning is None:
        return event
    return ResponseEvent(response=with_warning(event.response, warning))


def _with_index_drift_warning(event: Event, *, warn: bool) -> Event:
    """A response event including `catalogue_index_drift` when the bound catalogue's arcs
    and the code index disagree on a `StatVar` it serves (`index_drift_warning`). It runs
    before the response cache stores the answer: the cache key has the catalogue build
    and the build commit that packages the code index, so the warning applies to every answer under that key. A cached answer's Specs state no members, so it is
    checked once, when computed."""
    if not isinstance(event, ResponseEvent):
        return event
    return _with_response_warning(
        event,
        index_drift_warning(
            event.response, catalogue=current_catalogue(), index=get_index(), warn=warn
        ),
    )


def _with_stale_catalogue_warning(event: Event) -> Event:
    """A response event including `origin_catalogue_stale` in its diagnostics when the bound
    catalogue is stale. Any other event passes through unchanged. It runs after the response
    cache, so a cached answer reports the catalogue's age when it is served."""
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
    stream_slot_options: bool = False,
    materialise_graph: GraphReader | None = None,
    materialise_sdmx: MaterialiseSdmxClient | None = None,
    rate_cache: RateTableCache | None = None,
    population_memo: OptionsPopulationMemo | None = None,
    place_options_pool: PlaceOptionsPool | None = None,
    shared_skills_index: SkillsIndexSource | None = None,
    response_cache: ResponseCache | None,
    part_memo: PartMemo | None = None,
    generation: GenerationProvider = UNKNOWN_GENERATION,
    coverage_snapshot: CoverageSnapshot,
    warn_index_drift: bool,
    record: ResolveRecord,
    fallbacks: Fallbacks,
    request_reads: DegradedReads,
) -> AsyncGenerator[Event]:
    """Compute shared request settings, then dispatch by input kind.

    SDMX, materialise clients, and the rate cache reach entry handlers and
    variable fan-out. Resolvers and admissions handle named entities.
    Resubmitted identities use posted dcids and bypass recall. A ``DescribeRequest``'s
    stored dataset runs through the resubmit door (``entry.describe``).

    The response ``CacheScope`` is built after ``max_candidates`` and PAC are
    resolved. The raw-text and parsed branches use it, and the resubmit branch, a describe
    request's included, reads the part memo through a ``PartMemoScope``. Their outcomes are
    request-local, while ``stats()`` reports cumulative cache counters. Every scope reads one
    generation stamp at construction. Both key on the UTC day.

    Read ``shared_skills_index`` once. Every stage uses that request snapshot.

    ``deadline``, the request's soft deadline, governs every pipeline stage and thread hop.
    ``day`` is the request's UTC day (``RequestBudget.day``), which both scopes key on.
    ``coverage_snapshot`` is the request's one coverage snapshot, shared by the cache key and every
    reader. ``warn_index_drift`` is `CatalogueSettings.warn_index_drift`.

    The request takes one binder here: ``binder`` when the caller injects one, else the one
    it routes to on what resolution reads of it (`_routing_text`, `binder_choice.configured_binder`).
    Every door's parts read their quantity and bind through it. The response cache keys on
    it, and ``fallbacks`` records each call it served from its fallback, which keeps the
    response out of the cache. ``request_reads`` is the request's record of the reads it lost
    or cut (`degraded_reads`), which every record not detached passes its notes to. A cut
    read in it keeps the response, its bundle and its parts out of every cache.
    """
    inp = request.input

    # Per-option coverage probes and entity-option labels are opt-in, for example,
    # "Kenya, 205 obs". Facet options are built either way. Over SSE with this flag set they
    # arrive in trailing events with the slot coverage.
    include_option_coverage = bool(
        request.response_options and request.response_options.include_option_coverage
    )
    _trailing = stream_slot_options and include_option_coverage
    _include_option_coverage = include_option_coverage and not _trailing

    # Previews are opt-in. include_observations records request intent for warnings.
    # True puts previews in trailing SSE events. False embeds them inline.
    include_observations = bool(
        request.response_options and request.response_options.include_observations
    )
    _obs_trailing = stream_slot_options and include_observations

    # Skills matching is opt-in and stays in the response for both transports.
    # Read one index snapshot for the whole request.
    # It is None when disabled, uninjected, or unbuilt.
    include_skills = bool(request.response_options and request.response_options.include_skills)
    skills_index: SkillsIndex | None = (
        shared_skills_index.index if shared_skills_index is not None else None
    )

    # Every door shares the server's candidate cap. A candidates part has at least two.
    _max_cand = max(2, config.settings().max_candidates)

    # Parsed and raw-text doors use the same server-side PAC setting.
    pac: bool = config.settings().seam_default

    today = day.isoformat()

    # The request's binder: the caller's when it injects one, else the one the request
    # routes to. The cache key reads it and every part binds with it (`EntryParams.binder`).
    if isinstance(inp, DatasetResubmitInput):
        dataset_resubmit.validate_posted_identities(inp)
    injected_binder = binder is not None
    binder = binder if binder is not None else configured_binder(_routing_text(inp))

    # A raw_text request that asked for Studio routing, while the router is on. Its routing
    # joins the cache key, so routed and unrouted answers never serve each other.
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
        stream_option_coverage=_trailing,
        include_option_coverage=_include_option_coverage,
        stream_observations=_obs_trailing,
        include_observations=include_observations,
        include_skills=include_skills,
        skills_index=skills_index,
        coverage=coverage_snapshot,
        binder=binder,
        studio_routing=studio_routing,
    )

    if isinstance(inp, DatasetResubmitInput | DescribeInput):
        memo = PartMemoScope(
            part_memo,
            identity_version=identity_version,
            request_reads=request_reads,
            build_commit=build_commit(),
            today=today,
            coverage=coverage_snapshot,
            generation=generation,
        )
        resubmitted = dataset_resubmit.handle(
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
            population_memo=population_memo,
            place_options_pool=place_options_pool,
            memo=memo,
        )
        day_token = request_day.set(day)
        try:
            async with aclosing(resubmitted):
                async for ev in resubmitted:
                    yield _with_index_drift_warning(ev, warn=warn_index_drift)
        finally:
            request_day.reset(day_token)
            if memo.active:
                record.memo_hits, record.memo_misses = memo.hits, memo.misses
        return

    # A describe request answers through the resubmit door above, so this is a resolve one.
    assert isinstance(request, ResolveRequest)
    # The cache key includes the resolved candidate cap and PAC setting. A transport that
    # streams trailing events stores the events from `response` to `done`, since the
    # response event lacks the trailing ones.
    scope = CacheScope(
        response_cache,
        identity_version=identity_version,
        injected_binder=injected_binder,
        llm=llm,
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
        trailing=_trailing or _obs_trailing,
        skills_index_incomplete=(
            include_skills and skills_index is not None and skills_index.may_omit_published_skills
        ),
        studio_routing=studio_routing,
        # Only a durable memo reads the check, which may await a mixer poll.
        mixer_verified=(
            response_cache is not None
            and response_cache.durable is not None
            and inp.kind == "raw_text"
            and await mixer_verified(generation)
        ),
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
        for ev in _terminal_events(response, start_ms=start_ms, degraded_leg=False):
            yield ev
        return

    # CacheScope.observe stores the answer and decides whether it is storable.
    # finally releases any unpublished lease if the request raises.
    lookup_ms: int | None = None
    if scope.durable is not None:
        scope.durable.scope["warn_index_drift"] = warn_index_drift
        if include_skills:
            scope.durable.scope["skills"] = scope.durable.memo.skills_digest(skills_index)
    token = active_request.set(scope.durable)
    day_token = request_day.set(day)
    clock_token = membership_day.set(scope.durable.clock_day if scope.durable else None)
    try:
        if isinstance(inp, RawTextInput):
            # Key the first lookup by raw query string and the reader expected to read it. A
            # hit skips the read and binding.
            reader, fallback_reason = expected_reader()
            record.reader = ReaderNote()
            lookup_t0 = now_ms()
            cached = await scope.lookup_raw(inp.query, reader=reader)
            lookup_ms = now_ms() - lookup_t0
            if cached is not None:
                record.reader.reader, record.reader.fallback_reason = reader, fallback_reason
                if record.studio_route is not None:
                    record.studio_route.note_cached(cached.route, shared=scope.served_unstored)
                async with aclosing(
                    scope.hit_events(
                        cached,
                        start_ms=start_ms,
                        place_options=replayed_place_options(
                            stream=params.stream_option_coverage,
                            graph=graph,
                            sdmx=sdmx,
                            materialise_graph=materialise_graph,
                            materialise_sdmx=materialise_sdmx,
                            pool=place_options_pool,
                            coverage=coverage_snapshot,
                            population_memo=population_memo,
                        ),
                        route_frame=True,
                    )
                ) as hit:
                    async for ev in hit:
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
                population_memo=population_memo,
                place_options_pool=place_options_pool,
                scope=scope,
                route_record=record.studio_route,
                reader_note=record.reader,
            )
        else:
            # A parsed request looks up layer 2 by its input (`parsed_key`) before any work.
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
                population_memo=population_memo,
                place_options_pool=place_options_pool,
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
        membership_day.reset(clock_token)
        request_day.reset(day_token)
        active_request.reset(token)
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
    population_memo: OptionsPopulationMemo | None = None,
    place_options_pool: PlaceOptionsPool | None = None,
    shared_skills_index: SkillsIndexSource | None = None,
    shared_memo_loop: bool = False,
    response_cache: ResponseCache | None = None,
    part_memo: PartMemo | None = None,
    generation: GenerationProvider = UNKNOWN_GENERATION,
    budget: RequestBudget | None = None,
    record: ResolveRecord | None = None,
    binder: Binder | None = None,
    definition_rows: DefinitionWriter | None = None,
    withdrawn_datasets: WithdrawnReader | None = None,
    on_interpretation: Callable[[InterpretationEvent, RouteEvent | None], None] | None = None,
) -> ResolveResponse:
    """Drain ``resolve_events`` into one buffered response.

    The ``response`` event precedes ``done``. Copy ``done.timed_out`` into
    diagnostics so buffered callers can detect a partial result. Client
    injection and lifetimes match ``resolve_events``. The buffered path emits
    no trailing SSE events, so ``place_options_pool`` launches no tasks.
    ``budget``, ``record`` and ``binder`` reach ``resolve_events``.
    ``definition_rows`` stores the definition rows of the ids each event names before the
    event is read (``definition_rows.definitions_first``), so before the response returns.
    ``withdrawn_datasets`` leaves the figures of withdrawn datasets out of the response
    (``withheld_figures.withholding``). A caller that shows the response without it withholds
    them itself (``withheld_figures.withhold``).
    ``on_interpretation`` is called once with the run's interpretation, sent before the
    fan-out, and the Studio offer (``RouteEvent``) that precedes it on a raw-text request, or
    ``None``. A caller can act on both while the run goes on. A run with no
    interpretation to send, a layer-1 cache hit's included, skips it.

    Returns a ``ResolveResponse``: a ``Resolution`` includes one part per requested
    variable.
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
        population_memo=population_memo,
        place_options_pool=place_options_pool,
        shared_skills_index=shared_skills_index,
        shared_memo_loop=shared_memo_loop,
        response_cache=response_cache,
        part_memo=part_memo,
        generation=generation,
        binder=binder,
        budget=budget,
        record=record,
    )
    if definition_rows is not None:
        events = definitions_first(events, definition_rows)
    if withdrawn_datasets is not None:
        events = withholding(events, withdrawn_datasets)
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
    """Build a no_data response without any LLM or graph calls."""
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
    part = with_entry(
        build_no_data_part(
            reason,
            variable_text=query.strip() or None,
            warnings=[],
            include_skills=include_skills,
            skills_index=skills_index,
        ),
        None,
    )
    return make_response(
        echo, diag, [part], include_skills=include_skills, skills_index=skills_index
    )
