"""Build Search's `Surface` or a standalone FastAPI app. The lifespan publishes `SearchDeps`.
Requests before startup receive `service_unavailable` (503).

Resolve supports opt-in SSE. Other requests receive buffered JSON. Options requests resolve
identity and role checks before cache lookup.

The surface returns RFC 9457 refusals. Infrastructure details stay server-side. Code-less
routing failures use generic details to prevent ID probing. Query length is checked before LLM
or graph calls, and unsupported doors return 501.

Resolve has one budget per request (`request_budget`): a soft deadline `request_timeout_s` from
its start, where the fan-out answers with what it has, and a hard cap `finalise_grace_s` later
(at least `resubmit_full_read_timeout_s` for a dataset_resubmit, whose member walk may run past
the soft deadline). The hard cap ends buffered JSON with a 504 and SSE with a terminal `error`,
and bounds every graph and SDMX read the request makes. SSE ends with a partial `done` after a
soft timeout or a terminal `error` for pipeline failures.
Options shares one deadline across two worker-thread hops. Cancellation
detaches a running thread, which keeps its executor slot until it finishes.
Upstream timeouts bound stalled calls.
"""

from __future__ import annotations

import asyncio
import contextvars
import dataclasses
import functools
import json
import logging
import sys
import threading
import time
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Iterator, Mapping
from concurrent.futures import Future
from contextlib import (
    AbstractAsyncContextManager,
    AsyncExitStack,
    ExitStack,
    aclosing,
    asynccontextmanager,
    contextmanager,
)
from typing import Annotated, NamedTuple, NotRequired, TypedDict

from fastapi import APIRouter, FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import ValidationError

import graph_generation.config as generation_config
import search.engine.clients.llm as _llm_mod
from code_index.query import CodeIndex
from code_index.shared import get_index, per_index_read
from dc_sdmx import SdmxClient as MaterialiseSdmxClient
from dfo_platform import Envelope, HealthResponse, ProblemSpec, health_response, refusal
from dfo_platform.app import Surface
from dfo_platform.app import create_app as platform_create_app
from dfo_platform.build import build_commit
from dfo_platform.cloud_logging import log_event, suppress_replay_logs
from dfo_platform.config import parse_cors_origins
from dfo_platform.doors import path_registry_endpoints
from dfo_platform.named import cut
from dfo_platform.problem import log_problem
from dfo_platform.request_deadline import request_deadline
from dfo_platform.static_response import FrozenJSON, freeze_public_json
from dfo_platform.trace import get_trace_id
from entity_resolution import (
    Admission,
    EntityResolver,
    SharedResolver,
    acquire_shared,
    follow_swaps,
    release_shared,
)
from graph_generation import GenerationProvider
from graph_generation import acquire_shared as acquire_shared_generation
from graph_generation import release_shared as release_shared_generation
from graph_release.context import bound_release, bound_served_release
from graph_release.service import (
    Release,
    ReleaseService,
    get_release_service,
    release_release_service,
)
from materialise import GraphReader, place_scope
from materialise.errors import UpstreamVersionChangedError
from materialise.facets import VariableBreadthReader, bound_variable_breadth
from materialise.rate_tables import RateTableCache, RateTableInvalidError
from materialise.shared_profiles import (
    ProfileSource,
    acquire_shared_profiles,
    release_shared_profiles,
)
from origin_catalogue import bound_catalogue, current_catalogue
from origin_catalogue.read_identity import reader_identity
from origin_catalogue.service import (
    CatalogueService,
    get_catalogue_service,
    release_catalogue_service,
)
from search.catalogue.response import (
    CatalogueResponse,
    catalogue_response,
    place_catalogue_response,
)
from search.catalogue.service import search_catalogue_service
from search.engine.capabilities import Capabilities, build_capabilities
from search.engine.clients.graph import EngineGraphClient
from search.engine.clients.graph_client import LiveGraphClient
from search.engine.clients.llm import LLM, SupportsLLM, build_memo
from search.engine.clients.materialise_bridge import build_materialise_sdmx_client
from search.engine.clients.sdmx import EngineSdmxClient, LiveSdmxClient
from search.engine.clients.sdmx_cache import CachingSdmxClient
from search.engine.codes import CODE_CATALOG, SEARCH_CODE_CATALOGUE
from search.engine.config import SEARCH_UNIMPLEMENTED_DOORS, settings
from search.engine.core import (
    ResolveRecord,
    request_budget,
    resolve_async,
    resolve_events,
    resolve_line,
)
from search.engine.deadline import _await_bounded
from search.engine.degraded_reads import note_degraded_read
from search.engine.deps import (
    SEARCH_DEPS_SLOT,
    SearchDeps,
    SearchDepsDep,
    SearchDocuments,
    search_deps,
)
from search.engine.envelope import make_diagnostics, now_ms
from search.engine.errors import (
    EngineInfraError,
    EngineInputError,
    GraphInfraError,
    LLMInfraError,
    classify_refusal,
    served_problem,
)
from search.engine.events import DoneEvent, ErrorEvent, Event, serialize_sse
from search.engine.extraction_store import build_extraction_store
from search.engine.options.options_response_cache import (
    ComputedOptions,
    OptionsResponseCache,
    options_response_cache_key,
)
from search.engine.options.population_memo import OptionsPopulationMemo
from search.engine.options.resolve import resolve_options_target
from search.engine.options.surface import compute_options
from search.engine.parser_replay import (
    PARSER_ARM_HEADER,
    ReplayRecord,
    parser_replay,
    replay_extraction_llm,
)
from search.engine.region.place_options import PlaceOptionsPool
from search.engine.resolve_trace import drain_resolve_traces
from search.engine.response_cache import ResponseCache
from search.engine.response_cache_keys import normalise_query
from search.engine.response_cache_memo import PartMemo
from search.engine.retrieval.bound_values import prepare_index_views
from search.engine.schema import schema_payload
from search.engine.sources.mint import warm_target_rows
from search.engine.stated_scope import read_stated_scope
from search.engine.unit.conversion_catalogue import (
    ConversionCatalogue,
    ConversionCatalogueService,
    bound_conversion_catalogue,
    load_conversion_catalogue,
)
from search.models import (
    OptionsRequest,
    OptionsResponse,
    RawTextInput,
    ResolveRequest,
    ResolveResponse,
    StatedScopeEntry,
    StatedScopeReading,
    StatedScopeRequest,
    StatedScopeResponse,
    TextOrigin,
)
from series_coverage.shared import get_coverage_service
from skills_index import SharedSkillsIndex, acquire_shared_index, release_shared_index

logger = logging.getLogger(__name__)

# The SSE path uses this envelope for the same catalogue and capability version as JSON.
_ENVELOPE = Envelope(catalogue=CODE_CATALOG, capability_version=settings().capability_version)

# Set to "1" on a buffered resolve whose answer stands on less than a later request may read
# (`DoneEvent.degraded_leg`): a lost read, an unsettled scope, an unevaluated alternate, a
# swallowed leg error, or the reads an abandoned reading carried.
DEGRADED_LEG_HEADER = "X-Search-Degraded-Leg"

# Static fallback used when refusal classification or envelope rendering fails.
_FALLBACK_ERROR_TITLE = "Internal Server Error"
_FALLBACK_ERROR_DETAIL = "An unexpected error occurred."


def _accepts_sse(request: Request) -> bool:
    """Return true only for an explicit `text/event-stream` token with `q>0`. Wildcards,
    missing headers, and `q=0` select buffered JSON.
    """
    raw = request.headers.get("accept")
    if not raw:
        return False
    for part in raw.split(","):
        token, _, params = part.strip().partition(";")
        media = token.strip().lower()
        if media != "text/event-stream":
            continue
        q = 1.0
        for p in params.split(";"):
            k, _, val = p.strip().partition("=")
            if k.strip().lower() == "q":
                try:
                    q = float(val)
                except ValueError:
                    q = 0.0
        if q > 0:
            return True
    return False


def classify_search_exception(exc: BaseException) -> ProblemSpec | None:
    """Return a Search `ProblemSpec`, naming the line it logs, or defer to platform
    classification. It logs nothing: the platform logs the line on the JSON route and
    `_logged_classification` on the stream. Platform classification handles routing 404/405
    errors.
    """
    return classify_refusal(exc)


def _logged_classification(exc: BaseException) -> ProblemSpec:
    """`exc`'s refusal, its line logged once as the JSON route logs it."""
    spec = classify_search_exception(exc) or refusal.classify_default(exc)
    log_problem(spec, exc, logger=logger, context=None)
    return spec


def _catch_all_problem() -> dict[str, object]:
    """The catch-all problem body, from constants, with no catalogue lookup to fail."""
    return {
        "type": f"/codes/{refusal.UNHANDLED_DEFAULT.code}",
        "title": _FALLBACK_ERROR_TITLE,
        "status": refusal.UNHANDLED_DEFAULT.status,
        "detail": _FALLBACK_ERROR_DETAIL,
        "code": refusal.UNHANDLED_DEFAULT.code,
        "trace_id": get_trace_id(),
        "capability_version": _ENVELOPE.capability_version,
        "retryable": refusal.UNHANDLED_DEFAULT.retryable,
    }


def _error_event(
    exc: BaseException, *, classify: Callable[[BaseException], ProblemSpec]
) -> ErrorEvent:
    """The problem the route serves for `exc`, on either transport, and the only reading of
    it: the envelope validates its code against the registry, and a code it refuses or a
    classification that fails serves the catch-all, as the platform's exception handler does.
    The event carries only the client detail."""
    try:
        return ErrorEvent(**_ENVELOPE.problem(classify(exc)).model_dump())
    except Exception as classify_exc:
        logger.error(
            "classifying %s for its problem body failed: %s",
            type(exc).__name__,
            classify_exc,
            exc_info=classify_exc,
        )
        return ErrorEvent.model_validate(_catch_all_problem())


def _served_code(exc: BaseException) -> str:
    """The code the route serves for `exc`. The platform's handler logs the failure itself."""
    return _error_event(exc, classify=served_problem).code


class _Frame(NamedTuple):
    """One frame of the SSE merge queue, and whether it ends the stream."""

    text: str
    last: bool = False


_PING = _Frame(": ping\n\n")


async def _event_source(
    stream: AsyncGenerator[Event],
    *,
    hard_deadline: float,
    record: ResolveRecord,
    line: AbstractAsyncContextManager[None],
) -> AsyncIterator[str]:
    """Merge events with 10-second heartbeat comments. Stop at the terminal frame and cancel
    both helper tasks on completion or disconnect. `resolve_events` owns the soft deadline.

    `hard_deadline`, an absolute `time.monotonic()` value, caps the stream. The producer
    cancels the pipeline then and ends the stream with the 504 `timeout` error event. It also
    bounds every read the pipeline makes (`request_deadline`). The cap wraps the producer's
    loop, so it never fires inside a `yield` the consumer resumes.

    The producer serialises each event, so a frame that cannot serialise fails as the pipeline
    does, and queues exactly one last frame unless the consumer cancelled it. `done` is that
    frame, else the error event, else, when the pipeline ended with neither or the error
    event cannot serialise, the catch-all built from constants. It stops the heartbeat when it
    ends, since no later ping would be sent.

    `line` writes the request's `resolve` log line (`resolve_line`). It wraps the consumer,
    which resumes only once the server took its frame, so `record.delivered` is set when the
    last frame has left. A terminal error is `record.error_code`. The line's wait for the
    resolve's trace export follows the last frame, so the client holds its answer first.
    """
    queue: asyncio.Queue[_Frame] = asyncio.Queue()

    async def enqueue_frames() -> None:
        last_queued = False
        try:
            with request_deadline(hard_deadline):
                async with asyncio.timeout(hard_deadline - time.monotonic()), aclosing(stream):
                    async for ev in stream:
                        is_done = isinstance(ev, DoneEvent)
                        queue.put_nowait(_Frame(serialize_sse(ev), last=is_done))
                        last_queued = last_queued or is_done
        except Exception as exc:
            # This is the sole conversion of a pipeline failure into a terminal ErrorEvent. A
            # failure after `done` is logged and sends nothing: the stream has ended.
            error_event = _error_event(exc, classify=_logged_classification)
            if not last_queued:
                record.error_code = error_event.code
                queue.put_nowait(_Frame(serialize_sse(error_event), last=True))
                last_queued = True
        finally:
            hb_task.cancel()
            if not last_queued and not prod_task.cancelling():
                logger.error(
                    "the SSE stream ended with no terminal event", exc_info=sys.exception()
                )
                problem = _catch_all_problem()
                record.error_code = refusal.UNHANDLED_DEFAULT.code
                frame = f"event: error\ndata: {json.dumps({**problem, 'kind': 'error'})}\n\n"
                queue.put_nowait(_Frame(frame, last=True))

    async def produce() -> None:
        # A replay's pipeline and the classification of its terminal error log nothing,
        # since either can quote the query (`ReplayLogFilter`).
        with suppress_replay_logs(enabled=record.parser_replay is not None):
            await enqueue_frames()

    async def heartbeat() -> None:
        while True:
            await asyncio.sleep(10)
            queue.put_nowait(_PING)

    prod_task = asyncio.create_task(produce())
    hb_task = asyncio.create_task(heartbeat())
    async with line:
        try:
            while True:
                frame = await queue.get()
                yield frame.text
                if frame.last:
                    record.delivered = True
                    return
        finally:
            # Cancel and await both helpers so neither outlives the response. Producer
            # cancellation unwinds the pipeline's in-flight variable fan-out.
            for t in (prod_task, hb_task):
                t.cancel()
            await asyncio.gather(prod_task, hb_task, return_exceptions=True)


_SCHEMA_PAYLOAD_FIELDS: dict[str, str] = {
    "schema_version": "the version of the request and response contract",
    "request": "the JSON Schema of the resolve request body",
    "response": "the JSON Schema of the resolve response body",
    "capabilities": "the path of the capabilities route",
}


def _schema_payload_response_schema() -> dict:
    """Derive the OpenAPI body schema from `schema_payload`, keeping property types aligned
    with the returned document.
    """
    document = schema_payload()
    properties: dict[str, object] = {}
    for key, value in document.items():
        description = _SCHEMA_PAYLOAD_FIELDS[key]
        if isinstance(value, dict):
            properties[key] = {"type": "object", "description": description}
        elif isinstance(value, bool):
            properties[key] = {"type": "boolean", "const": value, "description": description}
        elif isinstance(value, int):
            properties[key] = {"type": "integer", "const": value, "description": description}
        elif isinstance(value, str):
            properties[key] = {"type": "string", "description": description}
        else:
            raise TypeError(
                f"schema document key {key!r} holds an unsupported value kind for the "
                f"OpenAPI response schema: {type(value)!r}"
            )
    return {
        "type": "object",
        "required": list(document),
        "properties": properties,
    }


def search_documents() -> SearchDocuments:
    """Freeze the public schema, and the capability document of the index `get_index()` returns. Build
    errors propagate."""

    @per_index_read
    def capabilities(index: CodeIndex) -> FrozenJSON:
        return freeze_public_json(build_capabilities(index).model_dump(mode="json"), max_age=300)

    capabilities(get_index())
    return SearchDocuments(
        schema=freeze_public_json(schema_payload(), max_age=300), capabilities=capabilities
    )


_RESOLVE_RESPONSES: dict[int | str, dict[str, object]] = {
    200: {
        "description": (
            "The answer as one JSON document or, when the request sends "
            "`Accept: text/event-stream`, as Server-Sent Events. A successful stream "
            "emits a `response` event holding the complete answer and ends with `done`. "
            "A failed stream ends with `error` and emits neither."
        ),
        "content": {
            "text/event-stream": {
                "schema": {
                    "type": "string",
                    "format": "event-stream",
                    "description": (
                        "Server-Sent Events frames. On a successful stream, the `response` "
                        "event holds the complete answer."
                    ),
                }
            }
        },
    }
}


class _PipelineDeps(TypedDict):
    """The keywords `resolve` passes `resolve_events` and `resolve_async` from the
    app's dependencies and the request. The binder is left to `Settings.binder`."""

    graph: EngineGraphClient
    resolver: EntityResolver
    admission: Admission | None
    llm: SupportsLLM
    # Present only on a parser replay, so an ordinary request calls the pipeline as before.
    extract_llm: NotRequired[SupportsLLM]
    sdmx: EngineSdmxClient
    materialise_graph: GraphReader | None
    materialise_sdmx: MaterialiseSdmxClient | None
    rate_cache: RateTableCache | None
    population_memo: OptionsPopulationMemo | None
    place_options_pool: PlaceOptionsPool | None
    shared_skills_index: SharedSkillsIndex | None
    response_cache: ResponseCache | None
    part_memo: PartMemo | None
    generation: GenerationProvider


_RESOLVE_DESCRIPTION = """\
Turn a data question into one or more dataset definitions. A definition names the measure, the entities, the dates and the source, with a sentence in plain words that confirms what it covers and a `spec_id` that identifies it. The Datasets routes under `/api/datasets` take a definition to serve its data.

The request names its `input` by `kind`. `raw_text` carries the question as written. `parsed` carries a question the client has already split into parts. `dataset_resubmit` carries a definition from an earlier answer, with the edits to apply. `GET /api/search/capabilities` lists which kinds a deployment serves.

The answer has a `kind`: a `resolution` holds one `parts` entry for each variable in the question, a `catalogue` answer describes what DFO holds, and a `declined` answer says why the question is outside the data. Each part has a `status`: `definite` for one reading, `candidates` for several, `no_data` and `unsupported`. All four answer `200`. Set `response_options.include_observations` to add a preview of the values to each definite part. Use `GET /api/search/catalogue` to see what can be asked, and `POST /api/search/options` to list the alternatives for one role of a definition.

Send `Accept: text/event-stream` to receive the answer as Server-Sent Events: a `response` event, trailing events for the options, coverage and observations a request asked for, and a closing `done` event that carries the trace identifier. A buffered answer that skipped part of its work carries the response header `X-Search-Degraded-Leg: 1`.

A request has a time budget of 45 s by default, and at the deadline the answer returns the parts finished so far. A `raw_text` or `parsed` request that runs 2 s past the budget answers `504` with code `timeout`. A `dataset_resubmit` request has until 92 s. On a stream the same failure arrives as a closing `error` event with code `timeout`, since the status is already `200`. A query longer than the deployment limit (`max_query_chars` in the capabilities, 2,000 by default) answers `422` with code `query_too_long`. A kind the deployment does not serve answers `501` with code `door_not_implemented`.
"""

_OPTIONS_DESCRIPTION = """\
Return the candidate entities for one role of a definition: the `origin`, `destination` or `observationAbout` entities the definition could name in place of the ones it holds. Send the definition's `identity` and the role in `for`. Use this route to fill an editor when a person opens a role. `POST /api/search/resolve` returns the same options in a definition's `slot_options` and `entity_options` when its `response_options` ask for them.

Set `include_coverage` to count the observations each option holds. It adds work, so leave it out when the counts are not shown.

A role the identity does not expose answers `422` with code `option_target_invalid`. A request that runs past its time limit answers `504` with code `timeout`. When the catalogue or the graph reads that the route needs are not loaded, it answers `503` with code `service_unavailable`.
"""

_STATED_SCOPE_DESCRIPTION = """\
Return the scope each posted text states: the options it names, whether it asks for a total, the providers it mentions and the years it names. A client uses the reading to confirm, before it asks `POST /api/search/resolve`, which options a person has already chosen in their words.

The request holds at most 64 texts, each at most the deployment's `max_query_chars` characters (2,000 by default, as `GET /api/search/capabilities` reports). Offsets in each reading's `origin` index the text after its whitespace is collapsed. A text over the limit answers `400` with code `request_invalid` and a pointer to the text.
"""

_HEALTH_DESCRIPTION = """\
Return `ok` while the Search service runs. Use it as a liveness check. It reads no data. `GET /api/search/capabilities` describes what the deployment serves.
"""

_JSON_SCHEMA_DESCRIPTION = """\
Return the JSON Schema of the `POST /api/search/resolve` request and response, with the contract's `schema_version`. A client can validate against it or generate types from it. Its `capabilities` member gives the path of `GET /api/search/capabilities`, which lists the deployment's limits. A client may cache the document for 5 minutes, and it honours `If-None-Match` with a `304` answer.
"""

_CAPABILITIES_DESCRIPTION = """\
Return what this deployment of Search serves: the input kinds that are live, the limits on query length and on the number of variables, entities and options, the default policies, and a `capability_version` token that changes when the contract changes. Read it before sending large requests, because limits differ between deployments. A client may cache the document for 5 minutes, and it honours `If-None-Match` with a `304` answer.
"""

_CATALOGUE_DESCRIPTION = """\
Return counts of what DFO holds (indicators, datasets, publishers, countries and aid coverage) and example questions to ask of it. Use it to show a person what can be asked. `POST /api/search/resolve` answers a question.

Pass `place` as a country id such as `country/NGA` to scope the counts to that country and keep the examples whose data exist there, with the country's name filled in. A place the catalogue holds no data for answers `400` with code `request_invalid`. The body can be cached for 5 minutes (`Cache-Control: public, max-age=300`). The catalogue is published by a job, so a deployment whose catalogue is not loaded answers `503` with code `service_unavailable`.
"""


async def resolve(body: ResolveRequest, request: Request, deps: SearchDepsDep) -> Response:
    replay = parser_replay(request)
    replay_record: ReplayRecord | None = None
    if replay is not None:
        if not isinstance(body.input, RawTextInput):
            raise EngineInputError("Parser replay accepts raw_text searches only.", status=422)
        if not _accepts_sse(request):
            raise EngineInputError("Parser replay requires an SSE request.", status=422)
        replay_record = ReplayRecord(replay, query=body.input.query)

    # Share the unimplemented-door set with capabilities so liveness and refusals agree.
    if body.input.kind in SEARCH_UNIMPLEMENTED_DOORS:
        raise EngineInputError(
            f"This deployment does not serve the {body.input.kind!r} input door; consult "
            "GET /api/search/capabilities for per-door liveness.",
            code="door_not_implemented",
            status=501,
            pointer="/input/kind",
        )

    if body.input.kind == "raw_text":
        q = body.input.query  # type: ignore[union-attr]
        if len(q) > settings().max_query_chars:
            raise EngineInputError(
                "The query exceeds this deployment's "
                f"{settings().max_query_chars}-character limit.",
                code="query_too_long",
                status=422,
                pointer="/input/query",
            )

    # Refresh before every generation-keyed cache lookup.
    refresh_t0 = time.monotonic()
    await deps.generation.refresh_if_stale()
    refresh_ms = round((time.monotonic() - refresh_t0) * 1000)

    pipeline_deps: _PipelineDeps = {
        "graph": deps.graph,
        "resolver": deps.resolver,
        "admission": deps.admission,
        # A replay compares live calls, so no stage reads the LLM memo, the extraction store
        # or a cached response, and its arm's client parses the query.
        "llm": _llm_mod.uncached(deps.llm) if replay_record is not None else deps.llm,
        "sdmx": deps.sdmx,
        "materialise_graph": deps.materialise_graph,
        "materialise_sdmx": deps.materialise_sdmx,
        "rate_cache": deps.rate_cache,
        "population_memo": deps.population_memo,
        "place_options_pool": deps.place_options_pool,
        "shared_skills_index": deps.skills_index,
        "response_cache": None if replay_record is not None else deps.response_cache,
        "part_memo": None if replay_record is not None else deps.part_memo,
        "generation": deps.generation,
    }
    if replay_record is not None:
        pipeline_deps["extract_llm"] = replay_extraction_llm(replay_record)

    # The soft deadline and the hard cap share this start.
    budget = request_budget(kind=body.input.kind)
    # The skills index builds after the service starts serving. A request asking for skills
    # before its first build finishes waits for it, for at most half the soft deadline so the
    # pipeline keeps the rest; past that the answer carries `skills_index_unavailable`.
    if (
        body.response_options is not None
        and body.response_options.include_skills
        and deps.skills_index is not None
    ):
        await deps.skills_index.ready(timeout_s=(budget.soft - time.monotonic()) / 2)
    record = ResolveRecord(parser_replay=replay_record)
    record.refresh_ms = refresh_ms
    received = getattr(request.state, "received", None)
    if received is not None:
        record.pre_ms = round((time.monotonic() - received) * 1000)
    caller = request.headers.get("user-agent")

    # JSON and SSE share the ResolveResponse body. SSE adds trailing slot-option coverage events.
    if _accepts_sse(request):
        headers = {
            # `no-transform` prevents intermediaries such as the Next dev proxy from
            # gzip-buffering progressive frames into one burst.
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        }
        if replay is not None:
            headers[PARSER_ARM_HEADER] = replay.arm
        return StreamingResponse(
            _event_source(
                resolve_events(
                    body, stream_slot_options=True, budget=budget, record=record, **pipeline_deps
                ),
                hard_deadline=budget.hard,
                record=record,
                line=resolve_line(
                    body, record, caller=caller, transport="sse", served_code=_served_code
                ),
            ),
            media_type="text/event-stream",
            headers=headers,
        )

    # The soft deadline returns a partial response first. The hard cap, finalise_grace_s
    # later, ends a request whose unfinished work does not unwind in time.
    async with resolve_line(
        body, record, caller=caller, transport="buffered", served_code=_served_code
    ):
        with request_deadline(budget.hard):
            async with asyncio.timeout(budget.hard - time.monotonic()):
                result: ResolveResponse = await resolve_async(
                    body, budget=budget, record=record, **pipeline_deps
                )
            # The degraded-leg flag rides in a header so the body contract stays unchanged.
            degraded = record.done is not None and record.done.degraded_leg
            headers = {DEGRADED_LEG_HEADER: "1"} if degraded else None
            return JSONResponse(result.model_dump(mode="json", exclude_none=True), headers=headers)


async def list_options(body: OptionsRequest, deps: SearchDepsDep) -> Response:
    """The options door: on-demand candidate enumeration for one resolved
    entity role (origin, destination, or observationAbout) of a posted
    identity, queried independently of the /resolve pipeline and fetched
    lazily when a user opens an editor.

    Composes engine.options.resolve.resolve_options_target (derive the
    posted identity's own StatVar population, typed anchors and
    role-target validity, server-side, with no resubmit or materialise
    pipeline) with engine.options.surface.compute_options (compute the
    per-role option surface), then assembles the envelope here --
    see those two modules' own docstrings for the full design, including
    the option_target_invalid (422) role check that runs inside
    resolution. Every EngineInputError either half raises propagates
    uncaught to classify_search_exception above, the same RFC 9457
    problem body every other door's refusal returns -- no bespoke
    handling here.

    resolve_options_target always runs, hit or miss on the response
    cache below: it is what runs validate_edited_identity and the role/
    anchor refusals, and none of those may be skipped just because an
    identical target was already answered once. Only build_options_
    response's own compute -- the graph/SDMX work -- is what a cache hit
    skips; see options.options_response_cache's own module docstring for
    the key and the warning-free-result caching rule.
    """
    # The options population is derived through the materialise `GraphReader`.
    materialise_graph = deps.materialise_graph
    if materialise_graph is None:
        raise EngineInfraError("materialise graph client not initialised")
    # Refresh before the generation-keyed memo lookup. Request timing excludes this wait.
    await deps.generation.refresh_if_stale()
    # Start request timing before resolution. The deadline tracks elapsed time separately.
    start_ms = now_ms()
    # Share one coverage snapshot and one origin catalogue (the request's bound build, which
    # compute_options reads too) between response computation and the cache key.
    coverage_snapshot = get_coverage_service().snapshot()
    catalogue = current_catalogue()
    # Separate worker hops provide a cancellation boundary. An elapsed deadline maps to 504.
    deadline = time.monotonic() + settings().request_timeout_s
    target = await _await_bounded(
        asyncio.to_thread(
            resolve_options_target,
            body,
            graph=deps.graph,
            materialise_graph=materialise_graph,
            population_memo=deps.population_memo,
            deadline=deadline,
            coverage=coverage_snapshot,
        ),
        deadline=deadline,
    )

    def _compute(compute_deadline: float) -> ComputedOptions:
        return compute_options(
            body,
            target,
            graph=deps.graph,
            deadline=compute_deadline,
            materialise_graph=materialise_graph,
            materialise_sdmx=deps.materialise_sdmx,
            coverage=coverage_snapshot,
        )

    engine_build = build_commit()
    options_response_cache = deps.options_response_cache
    if options_response_cache is not None:
        key = options_response_cache_key(
            body,
            target,
            build_commit=engine_build,
            coverage=coverage_snapshot,
            catalogue=catalogue,
            read=reader_identity(materialise_graph),
        )
        # A shared compute reads by its flight's deadline, so this request's deadline never
        # cuts a result others reuse. get_or_compute bounds this request's wait.
        computed = await options_response_cache.get_or_compute(key, _compute, deadline=deadline)
    else:
        computed = await _await_bounded(asyncio.to_thread(_compute, deadline), deadline=deadline)

    # Rebuild diagnostics per request so trace ID and timing describe this call.
    diagnostics = make_diagnostics(engine_build, list(computed.warnings), {}, now_ms() - start_ms)
    result = OptionsResponse(diagnostics=diagnostics, for_=body.for_, options=computed.options)
    # Keep the `for` alias and meaningful `coverage=null` for unconfirmed SSE coverage.
    return JSONResponse(result.model_dump(mode="json", by_alias=True, exclude_none=True))


def read_stated_scopes(body: StatedScopeRequest) -> StatedScopeResponse:
    """The scope each posted text states, in order: the entries the raw-text door would read
    from it, whether it asks for a total, and every provider option it names
    (`stated_scope.read_stated_scope`). A client confirms which provider options a text
    states, as a user message or as a requirement's measure. Each text is read normalised, as
    a part's scope is (`part_scope_intakes`), and origin offsets index the normalised text.
    A plain `def`, so the regex reads run in FastAPI's threadpool, off the event loop."""
    limit = settings().max_query_chars
    for i, text in enumerate(body.texts):
        if len(text) > limit:
            raise EngineInputError(
                f"A text exceeds this deployment's {limit}-character limit.",
                code="request_invalid",
                pointer=f"/texts/{i}",
            )
    readings = []
    for i, text in enumerate(body.texts):
        try:
            stated = read_stated_scope(normalise_query(text))
        except ValidationError as error:
            # A scope phrase longer than an origin can quote (one unbroken word beside a cue).
            raise EngineInputError(
                "A text names a scope phrase too long to quote.",
                code="request_invalid",
                pointer=f"/texts/{i}",
            ) from error
        readings.append(
            StatedScopeReading(
                entries=[
                    StatedScopeEntry(axis=e.axis, option_id=e.option_id, origin=e.origin)
                    for e in stated.entries
                    if isinstance(e.origin, TextOrigin)
                ],
                total=stated.total,
                mentions=list(stated.mentions),
                sums_providers=stated.sums_providers,
                named_years=list(stated.named_years),
                projection=stated.projection,
            )
        )
    return StatedScopeResponse(readings=readings)


async def get_health() -> HealthResponse:
    return health_response(capability_version=settings().capability_version)


async def get_json_schema(request: Request, deps: SearchDepsDep) -> Response:
    return deps.documents.schema.respond(request)


async def get_capabilities(request: Request, deps: SearchDepsDep) -> Response:
    # Deployment configuration can change capabilities without changing the contract schema.
    return deps.documents.capabilities(get_index()).respond(request)


class SearchCatalogueUnavailable(EngineInfraError):
    """Retryable 503 `service_unavailable` when no search catalogue build is loaded."""


# The job publishes at most every 15 minutes, so a client may reuse a body for five.
_CATALOGUE_CACHE_CONTROL = "public, max-age=300"


async def get_catalogue(
    deps: SearchDepsDep,
    place: Annotated[
        str | None,
        Query(
            pattern=r"^country/\S+$",
            description="a country dcid; scopes the counts and examples to that country",
        ),
    ] = None,
) -> Response:
    """What DFO holds and example sentences to ask of it, from the published
    search catalogue. `place` scopes the counts to one country and offers the
    examples whose StatVar has data there, filled with its name."""
    service = deps.search_catalogue
    artifact = service.current() if service is not None else None
    if artifact is None:
        raise SearchCatalogueUnavailable(
            "search catalogue unavailable: "
            + ("SEARCH_CATALOGUE_URI is not set" if service is None else "no build is loaded")
        )
    if place is None:
        body = catalogue_response(artifact)
    else:
        scoped = place_catalogue_response(artifact, place)
        if scoped is None:
            raise EngineInputError(
                f"The catalogue holds no data for place {cut(place)!r}.",
                code="request_invalid",
            )
        body = scoped
    return JSONResponse(
        body.model_dump(mode="json"), headers={"Cache-Control": _CATALOGUE_CACHE_CONTROL}
    )


def _logged(message: str, release: Callable[..., object], *args: object) -> None:
    release(*args)
    logger.info(message)


def _register(
    registrations: ExitStack,
    generation: GenerationProvider,
    name: str,
    *,
    stats: Callable[[], Mapping[str, int]],
    clear: Callable[[], None],
) -> None:
    registrations.callback(generation.register(name, stats=stats, clear=clear).close)


def _build_response_cache(
    registrations: ExitStack, generation: GenerationProvider
) -> ResponseCache:
    cache = ResponseCache()
    logger.info(
        "ResponseCache built (enabled=%s max_bytes=%d max_entry_bytes=%d "
        "known_max_age_s=%.0f unknown_max_age_s=%.0f)",
        settings().response_cache_enabled,
        settings().response_cache_max_bytes,
        settings().response_cache_max_entry_bytes,
        generation_config.GRAPH_CACHE_MAX_AGE_SECONDS,
        generation_config.GRAPH_CACHE_UNKNOWN_GENERATION_MAX_AGE_SECONDS,
    )
    # Refresh invokes clear from a worker thread. Schedule clear on this loop because the cache
    # lock is loop-bound.
    loop = asyncio.get_running_loop()

    def _stats() -> Mapping[str, int]:
        return dataclasses.asdict(cache.stats())

    def _clear() -> None:
        loop.call_soon_threadsafe(cache.clear_sync)

    _register(registrations, generation, "search.response_cache", stats=_stats, clear=_clear)
    return cache


def _build_part_memo(registrations: ExitStack, generation: GenerationProvider) -> PartMemo:
    memo = PartMemo()
    logger.info(
        "PartMemo built (enabled=%s max_bytes=%d max_entry_bytes=%d)",
        settings().response_cache_enabled,
        settings().response_cache_memo_max_bytes,
        settings().response_cache_memo_max_entry_bytes,
    )
    # Refresh calls stats and clear from its own thread. `stats` takes the memo's lock; clear
    # runs on this loop.
    loop = asyncio.get_running_loop()

    def _clear() -> None:
        loop.call_soon_threadsafe(memo.clear)

    _register(
        registrations, generation, "search.response_cache_memo", stats=memo.stats, clear=_clear
    )
    return memo


async def _open_search_deps(
    owned: AsyncExitStack,
    registrations: ExitStack,
    *,
    documents: SearchDocuments,
    graph: EngineGraphClient | None,
    resolver: EntityResolver | None,
    admission: Admission | None,
    llm: SupportsLLM | None,
    sdmx: EngineSdmxClient | None,
    materialise_graph: GraphReader | None,
    materialise_sdmx: MaterialiseSdmxClient | None,
    rate_cache: RateTableCache | None,
    skills_index: SharedSkillsIndex | None,
    response_cache: ResponseCache | None,
    part_memo: PartMemo | None,
    options_response_cache: OptionsResponseCache | None,
    population_memo: OptionsPopulationMemo | None,
    place_options_pool: PlaceOptionsPool | None,
    generation: GenerationProvider | None,
    catalogue: CatalogueService,
    release: ReleaseService,
    conversion_catalogue: ConversionCatalogueService | None,
) -> SearchDeps:
    """Build missing dependencies and return the bundle. The `owned` stack closes clients in
    reverse registration order. Exit generation registrations first so refresh callbacks cannot
    reach closed caches. Injected instances are neither registered nor released.
    """
    # The Gemini key check runs beside the rest of startup and is awaited before the app
    # serves. A startup step that fails first cancels it; the done callback reads its outcome
    # so that a failed check left unawaited logs nothing.
    key_check: asyncio.Task[None] | None = None
    if llm is None:
        key_check = asyncio.create_task(_llm_mod.warm())
        key_check.add_done_callback(lambda task: task.cancelled() or task.exception())
        owned.callback(key_check.cancel)

    # Acquire the provider before its caches. The source read can block.
    if generation is None:
        generation = await asyncio.to_thread(
            functools.partial(
                acquire_shared_generation,
                catalogue=catalogue,
                expected_graph_base=settings().graph_base,
            )
        )
        owned.callback(
            _logged, "graph generation provider released", release_shared_generation, generation
        )
        logger.info("graph generation provider acquired (service base: %s)", settings().graph_base)

    # The code index's views are built on first read, so build them before serving, from the
    # index a request would read. `to_thread` carries the binding into the worker thread.
    # Each release the service swaps in builds the rows its sources mint from before it
    # serves (`_warm_sources`).
    with bound_served_release(release) as served:
        await asyncio.to_thread(prepare_index_views)
        await asyncio.to_thread(_warm_sources, served)
    owned.callback(release.before_serve(_warm_sources))

    shared_resolvekit: SharedResolver | None = None
    if resolver is None:
        # The resolver's entity pack holds the served release's records, and follows each swap
        # that brings other records.
        with bound_served_release(release):
            shared_resolvekit = acquire_shared()
        owned.callback(_logged, "EntityResolver released", release_shared, shared_resolvekit)
        owned.callback(follow_swaps(shared_resolvekit, release))

    if materialise_sdmx is None:
        caching_materialise_sdmx = build_materialise_sdmx_client(generation=generation)
        owned.callback(_logged, "materialise SdmxClient closed", caching_materialise_sdmx.close)
        logger.info("materialise SdmxClient started (graph: %s)", settings().graph_base)
        _register(
            registrations,
            generation,
            "search.materialise_sdmx",
            stats=caching_materialise_sdmx.stats,
            clear=caching_materialise_sdmx.clear,
        )
        materialise_sdmx = caching_materialise_sdmx

    if sdmx is None:
        # Share one process-wide SDMX cache across resolve, options, and resubmit.
        caching_sdmx = CachingSdmxClient(LiveSdmxClient(), generation=generation)
        owned.callback(_logged, "LiveSdmxClient closed", caching_sdmx.close)
        logger.info("LiveSdmxClient started (graph: %s)", settings().graph_base)
        _register(
            registrations,
            generation,
            "search.sdmx",
            stats=caching_sdmx.stats,
            clear=caching_sdmx.clear,
        )
        sdmx = caching_sdmx

    live_graph: LiveGraphClient | None = None
    if graph is None:
        live_graph = LiveGraphClient.from_search_settings(settings(), generation=generation)
        owned.callback(_logged, "LiveGraphClient closed", live_graph.close)
        # Naming the graph target at boot makes a wrong graph_base visible
        # before it surfaces as opaque 503s mid-request.
        logger.info("LiveGraphClient started (graph: %s)", settings().graph_base)
        _register(
            registrations,
            generation,
            "search.graph_client",
            stats=live_graph.stats,
            clear=live_graph.clear,
        )
        graph = live_graph

    if rate_cache is None:
        rate_cache = RateTableCache()
        logger.info("RateTableCache built")

    # Runs beside the rest of startup; waited for, within a bound, before the app serves.
    conversion_loading = _start_conversion_catalogue_load(
        owned,
        registrations,
        conversion_catalogue,
        generation=generation,
        catalogue=catalogue,
        release=release,
        graph=graph,
        reader=materialise_graph if materialise_graph is not None else live_graph,
        sdmx=materialise_sdmx,
        rate_cache=rate_cache,
    )

    # The default place scope's memo is process-wide and keys on the generation stamp, so a
    # clear only frees its entries.
    _register(
        registrations,
        generation,
        "search.default_place_scope",
        stats=place_scope.memo_stats,
        clear=place_scope.clear_memo,
    )

    if response_cache is None:
        response_cache = _build_response_cache(registrations, generation)

    if part_memo is None:
        part_memo = _build_part_memo(registrations, generation)

    if options_response_cache is None:
        options_response_cache = OptionsResponseCache(generation=generation)
        logger.info(
            "OptionsResponseCache built (enabled=%s max_entries=%d "
            "known_max_age_s=%.0f unknown_max_age_s=%.0f)",
            settings().options_response_cache_enabled,
            settings().options_response_cache_max_entries,
            generation_config.GRAPH_CACHE_MAX_AGE_SECONDS,
            generation_config.GRAPH_CACHE_UNKNOWN_GENERATION_MAX_AGE_SECONDS,
        )
        _register(
            registrations,
            generation,
            "search.options_response_cache",
            stats=options_response_cache.stats,
            clear=options_response_cache.clear,
        )

    if population_memo is None:
        population_memo = OptionsPopulationMemo(generation=generation)
        logger.info(
            "OptionsPopulationMemo built (enabled=%s max_entries=%d "
            "known_max_age_s=%.0f unknown_max_age_s=%.0f)",
            settings().options_population_cache_enabled,
            settings().options_population_cache_max_entries,
            generation_config.GRAPH_CACHE_MAX_AGE_SECONDS,
            generation_config.GRAPH_CACHE_UNKNOWN_GENERATION_MAX_AGE_SECONDS,
        )
        _register(
            registrations,
            generation,
            "search.options_population_memo",
            stats=population_memo.stats,
            clear=population_memo.clear,
        )

    if place_options_pool is None:
        place_options_pool = PlaceOptionsPool.build(
            max_workers=settings().place_options_workers,
            options_cache=options_response_cache,
        )
        # Running jobs can outlive `shutdown()`. Release the pool before their clients.
        owned.callback(_logged, "PlaceOptionsPool shut down", place_options_pool.shutdown)
        logger.info("PlaceOptionsPool built (max_workers=%d)", settings().place_options_workers)

    # A missing or unreadable catalogue leaves the service empty, so startup never waits on it.
    search_catalogue = await asyncio.to_thread(search_catalogue_service)
    if search_catalogue is not None:
        owned.callback(_logged, "SearchCatalogueService closed", search_catalogue.close)

    if resolver is None:
        assert shared_resolvekit is not None
        resolver = EntityResolver(
            graph=graph, shared=shared_resolvekit, generation=generation, code_index=get_index
        )
        logger.info("EntityResolver started")
        _register(
            registrations,
            generation,
            "search.entity_resolver",
            stats=resolver.stats,
            clear=resolver.clear,
        )

    if admission is None:
        admission = Admission(graph=graph, generation=generation)
        logger.info("Admission started")
        _register(
            registrations,
            generation,
            "search.admission",
            stats=admission.stats,
            clear=admission.clear,
        )

    if skills_index is None:
        # EngineGraphClient satisfies SkillsGraph structurally, but the two
        # Protocols name separately defined SubjectsPage classes.
        skills_index = await acquire_shared_index(
            graph=graph,  # ty: ignore[invalid-argument-type]
            catalogue=catalogue.snapshot,
            release=release,
            # The first build runs beside serving, so the Datasets and Graph surfaces answer
            # without waiting for it. A resolve that asks for skills waits for it (`resolve`).
            wait_for_first_build=False,
        )
        # Stop the index refresh task before closing the graph it reads.
        owned.push_async_callback(_release_skills_index, skills_index)
        logger.info("SharedSkillsIndex started")

    variable_breadth: VariableBreadthReader | None = None
    if live_graph is not None and materialise_graph is None:
        # An answer naming one place breaks a facet tie on each facet's places across the
        # whole variable, read from these profiles as a Datasets mint reads them.
        # The process's shared profile cache, shared with Graph and Datasets when they name
        # the same roots, reads Search's graph root for both graph and SDMX availability, as
        # `materialise_sdmx` does.
        api_root = f"{settings().graph_base.rstrip('/')}/core/api"
        profiles = acquire_shared_profiles(
            source=ProfileSource(
                graph_base_url=api_root,
                sdmx_base_url=api_root,
                un_base_url=settings().un_graph_base_url,
                token=settings().graph_token or None,
            ),
            generation=generation,
        )
        owned.push_async_callback(
            asyncio.to_thread,
            _logged,
            "facet profile cache released",
            release_shared_profiles,
            profiles,
        )
        variable_breadth = profiles.breadth(get_coverage_service().snapshot)

    if llm is None:
        assert key_check is not None
        # A missing key, or one Gemini rejects, fails startup, so Cloud Run keeps serving the
        # previous revision. Any other failure of the check logs a WARNING and the app serves,
        # its searches answering 503 until Gemini answers (`llm.warm`).
        try:
            await key_check
        except LLMInfraError:
            logger.critical("LLM warm-up failed; check GEMINI_API_KEY", exc_info=True)
            raise
        # A zero memo limit disables the memo, and `SEARCH_EXTRACT_STORE=off` the extraction
        # store.
        llm = LLM(
            memo=build_memo(),
            extraction_store=build_extraction_store(settings().extract_store),
        )
        logger.info(
            "LLM memo built (max_bytes=%d max_entry_bytes=%d ttl_s=%.0f), extraction store %s",
            settings().llm_memo_max_bytes,
            settings().llm_memo_max_entry_bytes,
            settings().llm_memo_ttl_s,
            settings().extract_store,
        )

    if conversion_loading is not None:
        await _wait_for_conversion_catalogue(conversion_loading)

    return search_deps(
        graph=graph,
        resolver=resolver,
        llm=llm,
        sdmx=sdmx,
        documents=documents,
        live_graph=live_graph,
        generation=generation,
        admission=admission,
        materialise_graph=materialise_graph,
        materialise_sdmx=materialise_sdmx,
        rate_cache=rate_cache,
        skills_index=skills_index,
        response_cache=response_cache,
        part_memo=part_memo,
        options_response_cache=options_response_cache,
        population_memo=population_memo,
        place_options_pool=place_options_pool,
        search_catalogue=search_catalogue,
        variable_breadth=variable_breadth,
    )


def _note_breadth_fallback() -> None:
    """Note a tie the whole-variable breadth would have decided, left to the unit's name
    because the breadth was not read, so the resolution's region is marked degraded and its
    answer is not cached (`materialise.facets.bound_variable_breadth`'s `on_fallback`)."""
    note_degraded_read("whole-variable breadth")


_CONVERSION_CATALOGUE_LOAD_S = 120.0
"""The bound on one conversion catalogue load's graph and SDMX reads."""

_CONVERSION_CATALOGUE_STARTUP_WAIT_S = 15.0
"""How long startup waits for the first conversion catalogue load to end: about eight times
a cold load's 1.9 s, so a slow upstream delays boot by 15 s at most. When the load fails or
outlasts the wait, the app serves, its currency answers warn `unit_conversion_unavailable`,
and the load goes on, retried, in the background."""


def _start_conversion_catalogue_load(
    owned: AsyncExitStack,
    registrations: ExitStack,
    service: ConversionCatalogueService | None,
    *,
    generation: GenerationProvider,
    catalogue: CatalogueService,
    release: ReleaseService,
    graph: EngineGraphClient,
    reader: GraphReader | None,
    sdmx: MaterialiseSdmxClient,
    rate_cache: RateTableCache,
) -> ConversionCatalogueService | None:
    """Start loading the conversion catalogue on the service's thread, register a reload on
    graph generation changes, and stop the thread when `owned` closes. Return the service,
    or None when there is no service to load, or no graph reader to load it with, which
    logs an ERROR: answers then state no unit_conversion."""
    if service is None:
        return None
    if reader is None:
        logger.error("no materialise graph reader; answers state no unit_conversion")
        return None

    def load() -> ConversionCatalogue:
        with bound_catalogue(catalogue.snapshot()), bound_served_release(release):
            return load_conversion_catalogue(
                graph=graph,
                reader=reader,
                sdmx=sdmx,
                cache=rate_cache,
                deadline=time.monotonic() + _CONVERSION_CATALOGUE_LOAD_S,
            )

    owned.callback(_logged, "conversion catalogue loading stopped", service.close)
    _register(
        registrations,
        generation,
        "search.conversion_catalogue",
        stats=service.stats,
        clear=service.reload_in_background,
    )
    service.start(load)
    return service


async def _wait_for_conversion_catalogue(service: ConversionCatalogueService) -> None:
    """Wait at most `_CONVERSION_CATALOGUE_STARTUP_WAIT_S` for the first catalogue load to
    end, and log a WARNING when the app starts serving without a catalogue."""
    if not await asyncio.to_thread(service.wait_first_load, _CONVERSION_CATALOGUE_STARTUP_WAIT_S):
        logger.warning(
            "conversion catalogue not loaded at startup (bound %.0f s); serving without it "
            "while it loads in the background",
            _CONVERSION_CATALOGUE_STARTUP_WAIT_S,
        )


@contextmanager
def _request_scope(
    catalogue: CatalogueService,
    release: ReleaseService,
    conversion_catalogue: ConversionCatalogueService | None,
    variable_breadth: VariableBreadthReader | None,
) -> Iterator[None]:
    """Bind the origin catalogue's and the conversion catalogue's loaded snapshots, the
    served graph release, and the process's whole-variable breadth reader, for one request."""
    conversion = conversion_catalogue.snapshot() if conversion_catalogue is not None else None
    with (
        bound_catalogue(catalogue.snapshot()),
        bound_served_release(release),
        bound_conversion_catalogue(conversion),
        # Search stores no election, so a tie an unread breadth would have decided falls
        # back to the unit's name and marks the answer degraded.
        bound_variable_breadth(
            variable_breadth, refuse_unread=False, on_fallback=_note_breadth_fallback
        ),
    ):
        yield


async def _release_skills_index(skills_index: SharedSkillsIndex) -> None:
    await release_shared_index(skills_index)
    logger.info("SharedSkillsIndex released")


def _warm_sources(release: Release) -> None:
    """Build the rows `release`'s sources mint from (`sources.mint.warm_target_rows`) before
    the release serves, so its first request mints from memory. A failure is logged and the
    release still serves: each mint then builds the rows it reads."""
    try:
        with bound_release(release):
            warm_target_rows(release.views.code_index)
    except Exception:
        logger.exception("the sources of release %s were not warmed", release.release_id)


def _require_jev_key() -> None:
    """Refuse to serve when `Settings.binder` is ``jev`` or ``shadow`` and no TypeSafe key
    is set, since every call routed to Jev would then fall back to Gemini."""
    config = settings()
    if config.binder in ("jev", "shadow") and not config.jev_api_key.get_secret_value():
        raise RuntimeError(f"SEARCH_BINDER={config.binder} needs TYPESAFE_API_KEY; it is unset")


def _load_catalogue_and_release() -> tuple[CatalogueService, ReleaseService]:
    """The origin catalogue and graph release services, the release loading on a daemon thread
    under the caller's context while the catalogue loads on this one, since each first load
    downloads its artifact.

    A failing or interrupted catalogue load raises at once and abandons the release load, which process
    exit does not wait for. When an abandoned load finishes, it gives back the release service
    it acquired, or logs its own error as `search_startup_stage_failed`. A failing release
    load raises its error once the catalogue has loaded and gives back the catalogue service."""
    release: Future[ReleaseService] = Future()
    context = contextvars.copy_context()

    def load_release() -> None:
        release.set_running_or_notify_cancel()
        try:
            loaded = context.run(lambda: _timed_load("graph_release", get_release_service))
            release.set_result(loaded)
        except BaseException as exc:
            release.set_exception(exc)

    threading.Thread(target=load_release, name="graph-release-load", daemon=True).start()
    try:
        catalogue = _timed_load("origin_catalogue", get_catalogue_service)
    except BaseException:
        # An interrupt abandons the load too, so a process that retries startup holds no
        # second release lease.
        release.add_done_callback(_abandon_release_load)
        raise
    try:
        return catalogue, release.result()
    except BaseException:
        release_catalogue_service(catalogue)
        raise


def _abandon_release_load(release: Future[ReleaseService]) -> None:
    """Gives back the service an abandoned release load acquired, or logs its error."""
    if (error := release.exception()) is None:
        release_release_service(release.result())
        return
    log_event(
        logger,
        logging.ERROR,
        "search_startup_stage_failed",
        exc_info=error,
        stage="graph_release",
        error=type(error).__name__,
    )


def _timed_load[T](stage: str, load: Callable[[], T]) -> T:
    """`load()`, logged as one `search_startup_stage` line with its duration."""
    started = time.monotonic()
    result = load()
    log_event(
        logger,
        logging.INFO,
        "search_startup_stage",
        stage=stage,
        duration_ms=round((time.monotonic() - started) * 1000),
    )
    return result


def search_surface(
    *,
    graph: EngineGraphClient | None = None,
    resolver: EntityResolver | None = None,
    admission: Admission | None = None,
    llm: SupportsLLM | None = None,
    sdmx: EngineSdmxClient | None = None,
    materialise_graph: GraphReader | None = None,
    materialise_sdmx: MaterialiseSdmxClient | None = None,
    rate_cache: RateTableCache | None = None,
    skills_index: SharedSkillsIndex | None = None,
    response_cache: ResponseCache | None = None,
    part_memo: PartMemo | None = None,
    options_response_cache: OptionsResponseCache | None = None,
    population_memo: OptionsPopulationMemo | None = None,
    place_options_pool: PlaceOptionsPool | None = None,
    generation: GenerationProvider | None = None,
    conversion_catalogue: ConversionCatalogueService | None = None,
) -> Surface:
    """Build Search's `Surface` and a lifespan that publishes `SearchDeps`.

    Arguments inject dependencies. The lifespan builds and releases missing dependencies.
    Injected instances remain caller-owned. `materialise_graph` defaults to the live graph
    client. The process-wide generation provider rejects duplicate cache registrations, so
    concurrent apps need separate injected generation providers. Each request binds the origin
    catalogue's and the conversion catalogue's loaded snapshots for its whole run, and the
    release service's served release. An injected `conversion_catalogue` is served as loaded;
    without one the lifespan loads a new one.

    Raises:
        RuntimeError: `Settings.binder` sends calls to Jev and ``TYPESAFE_API_KEY`` is
            unset (`_require_jev_key`).
    """
    _require_jev_key()
    # Fail during construction when an artifact or the graph release is missing or unreadable.
    catalogue, release = _load_catalogue_and_release()
    # The documents read the code index as they are built, so they are built under the
    # release a request would bind.
    with bound_served_release(release):
        documents = search_documents()
    owns_conversion = conversion_catalogue is None
    conversions = conversion_catalogue or ConversionCatalogueService()
    # The lifespan sets the reader it builds, so each request binds it (`_request_scope`).
    variable_breadth: VariableBreadthReader | None = None

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        nonlocal variable_breadth
        # `registrations` exits before `owned`, on startup failure and on
        # shutdown alike.
        async with AsyncExitStack() as owned:
            with ExitStack() as registrations:
                deps = await _open_search_deps(
                    owned,
                    registrations,
                    documents=documents,
                    graph=graph,
                    resolver=resolver,
                    admission=admission,
                    llm=llm,
                    sdmx=sdmx,
                    materialise_graph=materialise_graph,
                    materialise_sdmx=materialise_sdmx,
                    rate_cache=rate_cache,
                    skills_index=skills_index,
                    response_cache=response_cache,
                    part_memo=part_memo,
                    options_response_cache=options_response_cache,
                    population_memo=population_memo,
                    place_options_pool=place_options_pool,
                    generation=generation,
                    catalogue=catalogue,
                    release=release,
                    conversion_catalogue=conversions if owns_conversion else None,
                )
                SEARCH_DEPS_SLOT.set(app, deps)
                variable_breadth = deps.variable_breadth
                try:
                    yield
                finally:
                    variable_breadth = None
                    SEARCH_DEPS_SLOT.clear(app)
                    await drain_resolve_traces()

    router = APIRouter()
    # The handler returns a pre-built Response, so response_model only
    # documents the body in /openapi.json.
    router.post(
        "/api/search/resolve",
        response_model=ResolveResponse,
        responses=_RESOLVE_RESPONSES,
        summary="Resolve a question into dataset definitions",
        description=_RESOLVE_DESCRIPTION,
    )(resolve)
    router.post(
        "/api/search/options",
        response_model=OptionsResponse,
        summary="List the options for one role of a definition",
        description=_OPTIONS_DESCRIPTION,
        response_description="The candidate entities for the requested role.",
    )(list_options)
    router.post(
        "/api/search/stated-scope",
        response_model=StatedScopeResponse,
        summary="Read the scope a text states",
        description=_STATED_SCOPE_DESCRIPTION,
        response_description="One reading for each posted text, in order.",
    )(read_stated_scopes)
    router.get(
        "/api/search/healthz",
        response_model=HealthResponse,
        summary="Check that Search is running",
        description=_HEALTH_DESCRIPTION,
        response_description="The service status, build and capability version.",
    )(get_health)
    router.get(
        "/api/search/json-schema",
        responses={
            200: {"content": {"application/json": {"schema": _schema_payload_response_schema()}}}
        },
        summary="Get the JSON Schema of the resolve request and response",
        description=_JSON_SCHEMA_DESCRIPTION,
        response_description="The request and response schemas of the resolve operation.",
    )(get_json_schema)
    router.get(
        "/api/search/capabilities",
        response_model=Capabilities,
        summary="Get what this deployment of Search serves",
        description=_CAPABILITIES_DESCRIPTION,
        response_description="The input kinds this deployment serves (`doors`), its limits and its capability version.",
    )(get_capabilities)
    router.get(
        "/api/search/catalogue",
        response_model=CatalogueResponse,
        summary="Get what DFO holds and example questions",
        description=_CATALOGUE_DESCRIPTION,
        response_description="Counts of what DFO holds and example questions to ask.",
    )(get_catalogue)

    return Surface(
        name="search",
        description=(
            "Turn a plain-language data question into dataset definitions, each with a "
            "confirmation sentence and a preview of its observations. Also lists what DFO "
            "holds and the entity options a definition leaves open."
        ),
        prefix="/api/search",
        router=router,
        capability_version=settings().capability_version,
        codes=SEARCH_CODE_CATALOGUE,
        classify=classify_search_exception,
        exception_types=(
            EngineInfraError,
            EngineInputError,
            RequestValidationError,
            asyncio.TimeoutError,
            RateTableInvalidError,
            UpstreamVersionChangedError,
        ),
        exception_exemplars=(
            EngineInputError(
                "posted shape does not match the five-tuple of its members",
                code="shape_mismatch",
                status=422,
            ),
            GraphInfraError("simulated upstream failure", upstream_status=404),
            RequestValidationError(
                errors=[
                    {
                        "type": "string_type",
                        "loc": ("body", "exemplar_field"),
                        "msg": "Input should be a valid string",
                        "input": None,
                    }
                ],
                body={"exemplar_field": None},
            ),
            TimeoutError(),
            RateTableInvalidError("exemplar rate table has no lastDataRefreshDate"),
            UpstreamVersionChangedError("exemplar rate table changed version during its load"),
        ),
        lifespan=lifespan,
        registry_endpoints=path_registry_endpoints(
            router,
            {
                "/api/search/resolve": "search.resolve",
                "/api/search/options": "search.options",
                "/api/search/catalogue": "search.catalogue",
            },
        ),
        request_scope=lambda: _request_scope(catalogue, release, conversions, variable_breadth),
    )


def create_app(
    *,
    graph: EngineGraphClient | None = None,
    resolver: EntityResolver | None = None,
    admission: Admission | None = None,
    llm: SupportsLLM | None = None,
    sdmx: EngineSdmxClient | None = None,
    materialise_graph: GraphReader | None = None,
    materialise_sdmx: MaterialiseSdmxClient | None = None,
    rate_cache: RateTableCache | None = None,
    skills_index: SharedSkillsIndex | None = None,
    generation: GenerationProvider | None = None,
) -> FastAPI:
    """Build a standalone Search app for tests and local runs. Deployed services compose
    `search_surface()` with the other API surfaces.
    """
    return platform_create_app(
        [
            search_surface(
                graph=graph,
                resolver=resolver,
                admission=admission,
                llm=llm,
                sdmx=sdmx,
                materialise_graph=materialise_graph,
                materialise_sdmx=materialise_sdmx,
                rate_cache=rate_cache,
                skills_index=skills_index,
                generation=generation,
            )
        ],
        cors_origins=parse_cors_origins(),
        title="Search Engine",
        version="1.0",
    )
