"""Version 1 Search HTTP doors and their execution."""

from __future__ import annotations

import asyncio
import json
import logging
import sys
import time
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Coroutine
from contextlib import (
    AbstractAsyncContextManager,
    aclosing,
)
from typing import TYPE_CHECKING, Annotated, Any, NamedTuple

from fastapi import APIRouter, Body, Query, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from fastapi.routing import APIRoute
from starlette.types import Receive, Scope, Send

from dfo_apis.search.models.capability_schema import schema_payload
from dfo_apis.search.models.doors import openapi_examples
from dfo_apis.search.models.options import (
    OptionsRequest,
    OptionsResponse,
)
from dfo_apis.search.models.request import (
    ResolveRequest,
)
from dfo_apis.search.models.response import (
    Resolution,
    ResolveResponse,
)
from dfo_apis.search.models.stated_scope import (
    StatedScopeRequest,
    StatedScopeResponse,
)
from dfo_apis.search.runtime.config import SEARCH_UNIMPLEMENTED_DOORS, settings
from dfo_apis.search.runtime.errors import (
    EngineInfraError,
    EngineInputError,
    served_problem,
)
from dfo_apis.v2.problems import problem_response
from dfo_data_tools.indexes.binding.release import (
    bound_release_or_none,
)
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.platform.runtime.build import build_commit
from dfo_data_tools.platform.runtime.executor import holding_threads
from dfo_data_tools.platform.runtime.request_deadline import request_deadline
from dfo_data_tools.platform.telemetry.request_metrics import current_metrics
from dfo_data_tools.platform.telemetry.trace import get_trace_id
from dfo_data_tools.platform.web import refusal
from dfo_data_tools.platform.wire.caller import USER_KEY_PREFIX, current_delivery_identity
from dfo_data_tools.platform.wire.health import HealthResponse, health_response
from dfo_data_tools.platform.wire.named import cut
from dfo_data_tools.platform.wire.problem import Envelope, ProblemSpec, log_problem
from search.catalogue.response import (
    CatalogueResponse,
    catalogue_response,
    place_catalogue_response,
)
from search.engine.app import _SearchCapacity, classify_search_exception
from search.engine.capabilities import SearchCapabilities
from search.engine.codes import CODE_CATALOG
from search.engine.core import (
    ResolveRecord,
    request_budget,
    resolve_async,
    resolve_events,
    resolve_line,
)
from search.engine.definition_rows import (
    definitions_first,
)
from search.engine.deps import (
    SearchDeps,
    SearchDepsDep,
    pipeline_deps,
    refresh_generation,
)
from search.engine.envelope import make_diagnostics, now_ms
from search.engine.events import (
    DoneEvent,
    ErrorEvent,
    Event,
    ObservationsEvent,
    ResponseEvent,
    serialize_sse,
)
from search.engine.role_options import role_options
from search.engine.stated_scopes import read_scopes
from search.engine.withheld_figures import Content, withhold_options, withholding

if TYPE_CHECKING:
    from dfo_apis.datasets.admission.class_executor import Seat
    from dfo_apis.datasets.admission.classes import WorkClaims

logger = logging.getLogger("search.engine.app")


def _schema_payload_response_schema() -> dict:
    """Derive the OpenAPI body schema from `schema_payload`, keeping property types aligned
    with the returned document.
    """
    document = schema_payload()
    properties: dict[str, object] = {}
    for key, value in document.items():
        if isinstance(value, dict):
            properties[key] = {"type": "object", "description": f"JSON Schema for {key}"}
        elif isinstance(value, bool):
            properties[key] = {"type": "boolean", "const": value}
        elif isinstance(value, int):
            properties[key] = {"type": "integer", "const": value}
        elif isinstance(value, str):
            properties[key] = {"type": "string"}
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


_RESOLVE_RESPONSES: dict[int | str, dict[str, object]] = {
    200: {
        "description": (
            "A buffered ResolveResponse JSON document or, with "
            "Accept: text/event-stream, progressive Server-Sent Events. "
            "Successful streams emit a complete response event and end with "
            "done; pipeline failures end with error and emit neither response "
            "nor done."
        ),
        "content": {
            "text/event-stream": {
                "schema": {
                    "type": "string",
                    "format": "event-stream",
                    "description": (
                        "Progressive Server-Sent Events frames. On successful streams, "
                        "the response event contains the complete ResolveResponse body."
                    ),
                }
            }
        },
    }
}


# The SSE path uses the same catalogue and capability version as JSON.
_ENVELOPE = Envelope(catalogue=CODE_CATALOG, capability_version=settings().capability_version)

# Marks a buffered response resolved with a degraded read.
DEGRADED_LEG_HEADER = "X-Search-Degraded-Leg"

# Static fallback when refusal classification or envelope rendering fails.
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


def _api_key_caller() -> bool:
    """Whether the request in flight was made with an API key, that is by a vouched `user:`
    caller. The website names the account key only after it has checked the key
    (`dfo_data_tools.platform.wire.caller`)."""
    identity = current_delivery_identity()
    return (
        identity.caller_source == "vouched"
        and identity.caller is not None
        and identity.caller.startswith(USER_KEY_PREFIX)
    )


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
    The event includes only the client detail."""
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


def _has_preview_data(event: ObservationsEvent) -> bool:
    preview = event.observations
    return preview.omitted is None and any(
        point.value is not None for series in preview.series for point in series.points
    )


async def _event_source(
    stream: AsyncGenerator[Event],
    *,
    hard_deadline: float,
    record: ResolveRecord,
    line: AbstractAsyncContextManager[None],
    accepted: bool = False,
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
    resolve's trace export follows the last frame, so the client has its answer first.
    """
    metrics = current_metrics.get()
    queue: asyncio.Queue[_Frame] = asyncio.Queue()

    async def enqueue_frames() -> None:
        last_queued = False
        try:
            with request_deadline(hard_deadline):
                async with asyncio.timeout(hard_deadline - time.monotonic()), aclosing(stream):
                    async for ev in stream:
                        if metrics is not None and ev.kind in {
                            "interpretation",
                            "response",
                            "done",
                        }:
                            metrics.mark(f"{ev.kind}_ms")
                        if (
                            metrics is not None
                            and isinstance(ev, ResponseEvent)
                            and isinstance(ev.response, Resolution)
                            and any(part.status == "definite" for part in ev.response.parts)
                        ):
                            metrics.mark("first_definite_ms")
                        if metrics is not None and isinstance(ev, ObservationsEvent):
                            metrics.mark("observations_ms")
                            if _has_preview_data(ev):
                                metrics.mark("preview_data_ms")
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
        await enqueue_frames()

    async def heartbeat() -> None:
        while True:
            await asyncio.sleep(10)
            queue.put_nowait(_PING)

    async with line:
        # A disconnect at the first frame still closes the resolve line as cancelled.
        if accepted:
            release = bound_release_or_none()
            payload = {
                "kind": "accepted",
                "trace_id": get_trace_id(),
                "release": release.release_id if release else None,
            }
            if metrics is not None:
                metrics.mark("accepted_ms")
            yield f"event: accepted\ndata: {json.dumps(payload)}\n\n"

        prod_task = asyncio.create_task(produce())
        hb_task = asyncio.create_task(heartbeat())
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


async def resolve(
    body: Annotated[ResolveRequest, Body(openapi_examples=openapi_examples.RESOLVE_BODY)],
    request: Request,
    deps: SearchDepsDep,
) -> Response:
    if getattr(request.app.state, "class_admission", None) is None:
        return await _resolve(body, request, deps)

    from dfo_apis.datasets.admission.classes import WorkClaims, WorkClass, current_classes
    from dfo_apis.datasets.admission.ledger import admitting_as

    classes = current_classes()
    assert classes is not None
    answer = classes.take(WorkClass.answer)
    if answer is None:
        raise _SearchCapacity
    permit = WorkClaims(answer.release)
    stream: Seat | None = None
    transferred = False
    try:
        if _accepts_sse(request):
            stream = classes.take(WorkClass.stream)
            if stream is None:
                raise _SearchCapacity
        with admitting_as(answer.caller), holding_threads(permit.hold):
            response = await _resolve(body, request, deps)
        if stream is not None and isinstance(response, StreamingResponse):
            transferred = True
            return _AdmittedResolveStream(response, permit, answer, stream)
        return response
    finally:
        if not transferred:
            permit.drop()
            if stream is not None:
                stream.release()


class _AdmittedResolveStream(StreamingResponse):
    """Keep class seats while a v1 resolve streams or its worker futures unwind."""

    def __init__(
        self, response: StreamingResponse, permit: WorkClaims, answer: Seat, stream: Seat
    ) -> None:
        super().__init__(response.body_iterator, background=response.background)
        self.raw_headers = response.raw_headers
        self._permit = permit
        self._answer = answer
        self._stream = stream

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        from dfo_apis.datasets.admission.ledger import admitting_as

        try:
            with admitting_as(self._answer.caller), holding_threads(self._permit.hold):
                await super().__call__(scope, receive, send)
        finally:
            self._permit.drop()
            self._stream.release()


async def _resolve(body: ResolveRequest, request: Request, deps: SearchDeps) -> Response:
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

    skip_cache = body.response_options is not None and body.response_options.skip_cache
    if skip_cache and not _api_key_caller():
        raise EngineInputError(
            "response_options.skip_cache is open only to requests made with an API key.",
            code="request_invalid",
            status=400,
            pointer="/response_options/skip_cache",
        )

    if (metrics := current_metrics.get()) is not None:
        release = bound_release_or_none()
        metrics.fields["release_id"] = release.release_id if release else None
    early = _accepts_sse(request) and settings().stream_accepted
    record = ResolveRecord()

    async def refresh() -> None:
        record.refresh_ms = await refresh_generation(deps)

    if not early:
        await refresh()

    bound = pipeline_deps(deps, uncached=skip_cache)

    # The soft deadline and the hard cap share this start.
    budget = request_budget(kind=body.input.kind)

    async def wait_for_skills() -> None:
        # The skills index builds after the service starts serving. A request asking for skills
        # before its first build finishes waits for it, for at most half the soft deadline so the
        # pipeline keeps the rest. Past that the answer includes `skills_index_unavailable`.
        if (
            body.response_options is not None
            and body.response_options.include_skills
            and deps.skills_index is not None
        ):
            await deps.skills_index.ready(timeout_s=(budget.soft - time.monotonic()) / 2)

    if not early:
        await wait_for_skills()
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

        # Constructing the async generator binds this request's clients. No work
        # starts until the producer advances it after the optional first frame.
        stream = resolve_events(
            body,
            identity_version="spec1",
            stream_slot_options=True,
            budget=budget,
            record=record,
            **bound,
        )
        if deps.definition_rows is not None:
            stream = definitions_first(stream, deps.definition_rows)
        if deps.withdrawn_datasets is not None:
            options = body.response_options
            stream = withholding(
                stream,
                deps.withdrawn_datasets,
                previews_follow=options is not None and bool(options.include_observations),
            )

        async def after_accepted() -> AsyncGenerator[Event]:
            async with aclosing(stream):
                await refresh()
                await wait_for_skills()
                async for event in stream:
                    yield event

        return StreamingResponse(
            _event_source(
                after_accepted() if early else stream,
                accepted=early,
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
                    body,
                    identity_version="spec1",
                    budget=budget,
                    record=record,
                    definition_rows=deps.definition_rows,
                    withdrawn_datasets=deps.withdrawn_datasets,
                    **bound,
                )
            # The degraded-leg flag rides in a header so the body contract stays unchanged.
            degraded = record.done is not None and record.done.degraded_leg
            # An HTTP cache would keep figures past a takedown, or their absence past a failed check.
            headers = {"Cache-Control": "no-store"}
            if degraded:
                headers[DEGRADED_LEG_HEADER] = "1"
            return JSONResponse(result.model_dump(mode="json", exclude_none=True), headers=headers)


async def list_options(
    body: Annotated[OptionsRequest, Body(openapi_examples=openapi_examples.OPTIONS_BODY)],
    deps: SearchDepsDep,
) -> Response:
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
    # The generation stamp keys the memos `role_options` reads. `timing_ms.total` leaves the
    # wait for it out.
    await deps.generation.refresh_if_stale()
    start_ms = now_ms()
    # Options state years only when the caller asks for coverage. An option loses them, after the
    # response cache, while the dataset its pick reads is withdrawn.
    datasets = deps.withdrawn_datasets if body.include_coverage else None
    if datasets is not None:
        datasets.begin()
    computed = await role_options(body, deps)
    options, warnings = computed.options, list(computed.warnings)
    if datasets is not None:
        held = await asyncio.to_thread(
            withhold_options,
            options.items,
            ("side", body.for_.role),
            content=Content(body.identity),
            withdrawn=await datasets.current(),
        )
        options = options.model_copy(update={"items": held.options})
        warnings += held.warnings
    # Rebuild diagnostics per request so trace ID and timing describe this call.
    diagnostics = make_diagnostics(build_commit(), warnings, {}, now_ms() - start_ms)
    result = OptionsResponse(diagnostics=diagnostics, for_=body.for_, options=options)
    # Keep the `for` alias and meaningful `coverage=null` for unconfirmed SSE coverage.
    return JSONResponse(
        result.model_dump(mode="json", by_alias=True, exclude_none=True),
        # An HTTP cache would keep years past a takedown.
        headers={"Cache-Control": "no-store"},
    )


def read_stated_scopes(
    body: Annotated[StatedScopeRequest, Body(openapi_examples=openapi_examples.STATED_SCOPE_BODY)],
) -> StatedScopeResponse:
    """The scope each posted text states, in order: the entries the raw-text door would read
    from it, whether it asks for a total, and every provider option it names
    (`stated_scope.read_stated_scope`). A client confirms which provider options a text
    states, as a user message or as a requirement's measure. Each text is read normalised, as
    a part's scope is (`part_scope_intakes`), and origin offsets index the normalised text.
    A plain `def`, so the regex reads run in FastAPI's threadpool, off the event loop."""
    return read_scopes(body)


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
            openapi_examples=openapi_examples.CATALOGUE_PLACE,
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


STATED_SCOPE_FIRST_PARTY_PATH = "/api/search/stated-scope-read"


def _stated_scope_route_class(admits: Callable[[Request], bool]) -> type[APIRoute]:
    """A route class that answers a caller `admits` refuses with the `/v2` `forbidden`
    problem, before FastAPI reads the body."""

    class _FirstPartyRoute(APIRoute):
        def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
            handler = super().get_route_handler()

            async def check_then_handle(request: Request) -> Response:
                if not admits(request):
                    return problem_response(
                        "forbidden", detail="This caller may not use this operation."
                    )
                return await handler(request)

            return check_then_handle

    return _FirstPartyRoute


def read_stated_scopes_first_party(
    body: StatedScopeRequest,
) -> JSONResponse:
    """`read_stated_scopes` for a first-party caller, with the same readings
    answered `no-store`. The route admits only the callers `search_surface`'s `stated_scope_admits` accepts."""
    return JSONResponse(
        read_scopes(body).model_dump(mode="json"),
        headers={"Cache-Control": "no-store"},
    )


def add_routes(
    router: APIRouter, *, stated_scope_admits: Callable[[Request], bool] | None = None
) -> None:
    """Register the v1 HTTP doors on the Search surface."""
    router.post(
        "/api/search/resolve", response_model=ResolveResponse, responses=_RESOLVE_RESPONSES
    )(resolve)
    router.post("/api/search/options", response_model=OptionsResponse)(list_options)
    router.post("/api/search/stated-scope", response_model=StatedScopeResponse)(read_stated_scopes)
    router.get("/api/search/healthz", response_model=HealthResponse)(get_health)
    router.get(
        "/api/search/json-schema",
        responses={
            200: {"content": {"application/json": {"schema": _schema_payload_response_schema()}}}
        },
    )(get_json_schema)
    router.get("/api/search/capabilities", response_model=SearchCapabilities)(get_capabilities)
    router.get("/api/search/catalogue", response_model=CatalogueResponse)(get_catalogue)
    if stated_scope_admits is not None:
        router.add_api_route(
            STATED_SCOPE_FIRST_PARTY_PATH,
            read_stated_scopes_first_party,
            methods=["POST"],
            response_model=StatedScopeResponse,
            include_in_schema=False,
            route_class_override=_stated_scope_route_class(stated_scope_admits),
        )
