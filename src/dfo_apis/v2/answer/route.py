"""Route 4, `POST /v2/search/resolve`: the answer, buffered or as the five-event stream.

`answer_events` is the one sequence both transports drain. It maps the body, sends `accepted`,
runs the engine buffered with its observations under the request budget and the caller's spend
scope, reads each ambiguous name's readings (`expand.expand_candidates`), projects the answer
once (`projection.project_named`), and sends `interpretation`. For each part in order it writes
the definition rows of every dataset id the part names, then sends the part, the same object
as `result.parts[i]`. Last it sends `result`, the answer. The engine writes the durable answer
memo itself when its run completes, before projection: a timed-out run is never memoised, and
the memo stores the answer before its names are read, so a partial reading is never memoised
either.

The stream sends each event as `event: <kind>` and one line of JSON, and a comment every
`KEEPALIVE_S` seconds. A failure after `accepted` that would have made the buffered response
a non-2xx status is the `error` event, a problem, and ends the stream; a failure before it is
a problem response on either transport. A refusal of the question or a part stays inside the
answer. The buffered body is the `result` event's data, or the problem with its status.

The run is a task outside the request, so it writes its definition rows and the memo
after a client disconnects. Each instance counts its open streams (`OpenStreams`), apart from
v1's streams and from the version request's open waits.

Before any work the route takes one token from the caller's per-minute bucket of the request's
metered class (`answer`, or `read-heavy` for a base with no text), counts the request's parts
in the caller's daily `answer` count, and refuses `skip_cache` from a caller without the
Datasets publish principal with `403 forbidden`. A question's parts past its first are
counted when the answer has them. Every response has the bucket's `X-RateLimit-*` headers.
"""

from __future__ import annotations

import asyncio
import functools
import json
import logging
import threading
import time
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Mapping
from contextlib import aclosing
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from typing import Any

import jsonschema
from fastapi import APIRouter, Depends, Request, Response
from starlette.responses import StreamingResponse

from dfo_apis.datasets.admission.principals import Grant, Principals
from dfo_apis.search.models.doors.request import ParsedInput, ResolveRequest
from dfo_apis.search.models.doors.response import ResolveResponse
from dfo_apis.search.models.terms.definition import SCHEMA_VERSION
from dfo_apis.search.runtime.errors import EngineInfraError, EngineInputError
from dfo_apis.stores.database.provider import shared_pool
from dfo_apis.stores.database.store import DatasetStore, LiveDatasetStore
from dfo_apis.stores.specs.registry import DefinitionNamer, LiveSpecRegistry, NamedDefinition
from dfo_apis.v2.answer.base import base_answer
from dfo_apis.v2.answer.expand import expand_candidates
from dfo_apis.v2.answer.projection import Projected, project_named, projection_context
from dfo_apis.v2.answer.request_map import (
    BaseRequest,
    RequestInvalid,
    question_text,
    to_resolve_request,
)
from dfo_apis.v2.caching import CacheClass
from dfo_apis.v2.callers import V2Caller, v2_caller
from dfo_apis.v2.checks import json_body
from dfo_apis.v2.contract import code_rules, document
from dfo_apis.v2.limits.ledger import ANSWER_CLASS, SpendLedger
from dfo_apis.v2.limits.minute import MinuteBuckets
from dfo_apis.v2.limits.spend import RequestSpend, live_ledger, spending
from dfo_apis.v2.naming import name_definitions
from dfo_apis.v2.problems import ProblemError, problem_body, problem_response
from dfo_apis.v2.search import bound_search_deps
from dfo_data_tools.indexes.binding.release import bound_release_or_none
from dfo_data_tools.platform.runtime.config import CallerSettings
from dfo_data_tools.platform.runtime.request_deadline import request_deadline
from dfo_data_tools.platform.telemetry.trace import get_trace_id
from search.engine.core import ResolveRecord, request_budget, resolve_async, resolve_line
from search.engine.deps import SearchDeps, SearchDepsCell, pipeline_deps

logger = logging.getLogger(__name__)

PATH = "/v2/search/resolve"
READ_HEAVY_CLASS = "read-heavy"
KEEPALIVE_S = 15.0
OPEN_STREAMS_PER_INSTANCE = 50
"""Open streams an instance serves at once, the version request's figure for open waits
(`runtime.OPEN_WAITS_PER_INSTANCE`) until the concurrency sweep sets one."""
RATE_LIMIT_HEADERS = ("X-RateLimit-Limit", "X-RateLimit-Remaining", "X-RateLimit-Reset")
_ROUTE_CODES = frozenset(
    document()["paths"][PATH]["post"]["x-problem-codes"],
)


@dataclass(frozen=True, slots=True)
class AnswerEvent:
    """One event of the answer sequence: `kind` is `accepted`, `interpretation`, `part` or
    `result`, and `data` its contract object."""

    kind: str
    data: Mapping[str, Any]


def dumps(data: object) -> str:
    """The one JSON text of an event's data and of the buffered body."""
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


# ---------------------------------------------------------------- the sequence


async def answer_events(
    body: Mapping[str, Any],
    *,
    caller: V2Caller,
    deps: SearchDeps,
    namer: DefinitionNamer,
    ledger: SpendLedger,
    release: str,
    store: Callable[[], DatasetStore],
    user_agent: str | None = None,
) -> AsyncGenerator[AnswerEvent]:
    """The answer to `body`, a route 4 body that passed the contract's `AnswerRequest`
    schema, as its events (module docstring). A `base` body reads its stored definition
    from the dataset store `store` returns.

    Raises:
        ProblemError: the failure the buffered response answers with, and the stream's
            `error` event after `accepted`.
        Exception: an unexpected failure, which the route answers `internal_error`.
    """
    try:
        request = to_resolve_request(body)
    except RequestInvalid as exc:
        raise ProblemError("request_invalid", detail=str(exc), pointer=exc.pointer) from exc
    as_of = datetime.now(UTC).date()
    yield AnswerEvent("accepted", {"release": release, "trace_id": get_trace_id()})
    spend = RequestSpend(ledger=ledger, caller=caller)
    if isinstance(request, BaseRequest):
        with spending(spend):
            projected = await base_answer(
                request, deps=deps, store=store(), release=release, as_of=as_of, spend=spend
            )
    else:
        question = body["question"] if "question" in body else question_text(body["parts"])
        projected = await _engine_answer(
            request,
            deps=deps,
            spend=spend,
            release=release,
            as_of=as_of,
            question=question,
            user_agent=user_agent,
        )
        if "question" in body and len(projected.answer["parts"]) > 1:
            # The route counted a question's first part before the run.
            more = len(projected.answer["parts"]) - 1
            await asyncio.to_thread(ledger.count_parts, caller, more)
    answer = projected.answer
    interpretation: dict[str, Any] = {
        "parts": [
            {"index": part["index"], "question": part.get("question", answer["question"])}
            for part in answer["parts"]
        ]
    }
    if "route" in answer:
        interpretation["route"] = answer["route"]
    yield AnswerEvent("interpretation", interpretation)
    for part, rows in zip(answer["parts"], projected.parts, strict=True):
        await _write_rows(namer, rows)
        yield AnswerEvent("part", part)
    await _write_rows(namer, projected.outside)
    yield AnswerEvent("result", answer)


async def _engine_answer(
    request: ResolveRequest,
    *,
    deps: SearchDeps,
    spend: RequestSpend,
    release: str,
    as_of: date,
    question: str,
    user_agent: str | None,
) -> Projected:
    """Run the engine buffered with observations, read the ambiguous names, and project.

    A refusal of the ledger raises here even where code between this call and the model
    caught it, since a model call never runs without its reservation.
    """
    options = request.response_options
    skip_cache = options is not None and options.skip_cache
    bound = pipeline_deps(deps, uncached=skip_cache)
    budget = request_budget(kind=request.input.kind)
    record = ResolveRecord()

    async def run(parsed: ParsedInput) -> ResolveResponse:
        return await resolve_async(ResolveRequest(input=parsed, response_options=options), **bound)

    with spending(spend):
        async with resolve_line(
            request, record, caller=user_agent, transport="v2", served_code=_served_code
        ):
            with request_deadline(budget.hard):
                async with asyncio.timeout(budget.hard - time.monotonic()):
                    response = await resolve_async(request, budget=budget, record=record, **bound)
                    if spend.refusal is not None:
                        raise spend.refusal
                    expanded = await expand_candidates(response, run=run, deadline=budget.soft)
                    if spend.refusal is not None:
                        raise spend.refusal
    context = projection_context(release=release, as_of=as_of, question=question)
    return project_named(expanded, context=context)


async def _write_rows(namer: DefinitionNamer, rows: tuple[NamedDefinition, ...]) -> None:
    """Write `rows`, every id or none, before any event names one."""
    if rows:
        await asyncio.to_thread(
            name_definitions, namer, rows, schema_version=SCHEMA_VERSION, trace_id=get_trace_id()
        )


def problem_of(exc: BaseException) -> ProblemError:
    """The `/v2` problem route 4 answers for `exc`."""
    if isinstance(exc, ProblemError):
        return exc
    if isinstance(exc, EngineInputError):
        code = exc.code if exc.code in _ROUTE_CODES and exc.code in code_rules() else None
        if code is not None:
            return ProblemError(code, detail=str(exc), pointer=exc.pointer)
        return ProblemError("request_invalid", pointer=exc.pointer)
    if isinstance(exc, EngineInfraError | TimeoutError):
        return ProblemError("service_unavailable", detail="The answer could not be completed.")
    return ProblemError("internal_error")


def _served_code(exc: Exception) -> str:
    return problem_of(exc).code


# ---------------------------------------------------------------- the run


@dataclass(frozen=True, slots=True)
class _Failed:
    problem: ProblemError


type _Item = AnswerEvent | _Failed

_RUNS: set[asyncio.Task[None]] = set()
"""Runs in flight, held so a run whose request has gone is not collected."""


class _Run:
    """One answer's events, produced by a task outside the request."""

    def __init__(self, events: AsyncGenerator[AnswerEvent]) -> None:
        self._queue: asyncio.Queue[_Item] = asyncio.Queue()
        task = asyncio.create_task(self._produce(events))
        _RUNS.add(task)
        task.add_done_callback(_RUNS.discard)
        self.task = task

    async def _produce(self, events: AsyncGenerator[AnswerEvent]) -> None:
        try:
            async with aclosing(events):
                async for event in events:
                    self._queue.put_nowait(event)
        except Exception as exc:
            problem = problem_of(exc)
            if problem.code == "internal_error":
                logger.exception("route 4's answer failed")
            self._queue.put_nowait(_Failed(problem))

    async def next(self, timeout: float | None = None) -> _Item:
        """The next event or the failure, or `TimeoutError` after `timeout` seconds."""
        async with asyncio.timeout(timeout):
            return await self._queue.get()


# ---------------------------------------------------------------- the route


class OpenStreams:
    """The answer streams open in this process, at most `instance_limit`."""

    def __init__(self, instance_limit: int = OPEN_STREAMS_PER_INSTANCE) -> None:
        self.instance_limit = instance_limit
        self.open = 0
        self._lock = threading.Lock()

    def try_open(self) -> bool:
        with self._lock:
            if self.open >= self.instance_limit:
                return False
            self.open += 1
            return True

    def close(self) -> None:
        with self._lock:
            self.open -= 1


@dataclass(frozen=True, slots=True)
class AnswerCallers:
    """How route 4 knows its caller: the Datasets principals and the caller settings."""

    principals: Principals
    caller: CallerSettings

    @classmethod
    def from_env(cls) -> AnswerCallers:
        from dfo_apis.datasets.runtime.config import DatasetsBuildSettings

        settings = DatasetsBuildSettings.from_env()
        return cls(principals=Principals.resolve(settings=settings), caller=settings.caller)

    def caller_of(self, request: Request) -> V2Caller:
        return v2_caller(request, principals=self.principals, caller=self.caller)

    def first_party(self, request: Request) -> bool:
        """Whether `request` has the Datasets principal that grants `publish`, the one `ai`
        sends."""
        return Grant.publish in self.principals.parse(request).grants


def live_namer() -> DefinitionNamer:
    """The definition-row writer over the process's shared pool."""
    return LiveSpecRegistry(store=LiveDatasetStore(connections=shared_pool()))


def _bound_release_id() -> str | None:
    release = bound_release_or_none()
    return release.release_id if release is not None else None


@dataclass(frozen=True, kw_only=True)
class AnswerServices:
    """What route 4 reads besides Search's dependencies. Each instance keeps one."""

    callers: AnswerCallers
    ledger: Callable[[], SpendLedger] = live_ledger
    namer: Callable[[], DefinitionNamer] = live_namer
    release_id: Callable[[], str | None] = _bound_release_id
    buckets: MinuteBuckets = field(default_factory=MinuteBuckets)
    streams: OpenStreams = field(default_factory=OpenStreams)


def _accepts_sse(request: Request) -> bool:
    """Whether `Accept` names `text/event-stream` with a nonzero `q`."""
    for item in request.headers.get("accept", "").split(","):
        media, *params = (piece.strip() for piece in item.split(";"))
        if media.lower() != "text/event-stream":
            continue
        q = next((p.partition("=")[2] for p in params if p.lower().startswith("q=")), "1")
        try:
            if float(q) > 0:
                return True
        except ValueError:
            continue
    return False


@functools.cache
def _request_validator() -> jsonschema.protocols.Validator:
    root = {
        "$ref": "#/components/schemas/AnswerRequest",
        "components": document()["components"],
    }
    return jsonschema.Draft202012Validator(root)


def _check_schema(body: object) -> Mapping[str, Any]:
    """`body` when it passes the contract's `AnswerRequest` schema.

    Raises:
        ProblemError: `request_invalid`, with the pointer of the member that fails.
    """
    error = jsonschema.exceptions.best_match(_request_validator().iter_errors(body))
    if error is not None:
        pointer = "".join(f"/{step}" for step in error.absolute_path)
        raise ProblemError("request_invalid", detail=error.message, pointer=pointer)
    assert isinstance(body, Mapping)
    return body


def _headers(window_headers: Mapping[str, str]) -> dict[str, str]:
    """The headers of every route 4 response: `no-store` and the rate-limit headers, exposed
    to browser scripts."""
    return {
        "Cache-Control": CacheClass.NO_STORE.cache_control,
        **window_headers,
        "Access-Control-Expose-Headers": ", ".join(RATE_LIMIT_HEADERS),
    }


def _problem(problem: ProblemError, headers: Mapping[str, str]) -> Response:
    """The problem response for `problem`, with `headers` overridden by the problem's headers."""
    merged = dict(headers) | dict(problem.headers or {})
    return problem_response(
        problem.code,
        detail=problem.detail,
        retry_after=problem.retry_after,
        pointer=problem.pointer,
        cause=problem.cause,
        next_requests=problem.next_requests,
        headers=merged,
    )


def _error_frame(problem: ProblemError) -> str:
    body = problem_body(
        problem.code,
        detail=problem.detail,
        retry_after=problem.retry_after,
        pointer=problem.pointer,
        cause=problem.cause,
        next_requests=problem.next_requests,
    )
    return f"event: error\ndata: {dumps(body)}\n\n"


def _frame(event: AnswerEvent) -> str:
    return f"event: {event.kind}\ndata: {dumps(event.data)}\n\n"


async def _frames(first: AnswerEvent, run: _Run, streams: OpenStreams) -> AsyncIterator[str]:
    """The stream's frames, from `first` to `result` or `error`, with a comment every
    `KEEPALIVE_S` seconds. Leaving early closes the stream and leaves the run going."""
    try:
        yield _frame(first)
        while True:
            try:
                item = await run.next(timeout=KEEPALIVE_S)
            except TimeoutError:
                yield ": keepalive\n\n"
                continue
            if isinstance(item, _Failed):
                yield _error_frame(item.problem)
                return
            yield _frame(item)
            if item.kind == "result":
                return
    finally:
        streams.close()


def answer_router(
    cell: SearchDepsCell,
    services: AnswerServices,
    *,
    store: Callable[[], DatasetStore],
    allowed_origins: frozenset[str],
) -> APIRouter:
    """Route 4 over the Search dependencies in `cell`, reading the stored definition a
    `base` body names from the dataset store `store` returns."""
    router = APIRouter()
    checked_body = json_body(allowed_origins=allowed_origins)

    async def bound_events(
        body: Mapping[str, Any], caller: V2Caller, ledger: SpendLedger, user_agent: str | None
    ) -> AsyncGenerator[AnswerEvent]:
        async with bound_search_deps(cell) as deps:
            release = services.release_id()
            if release is None:
                raise ProblemError("service_unavailable", detail="No graph release is bound.")
            events = answer_events(
                body,
                caller=caller,
                deps=deps,
                namer=services.namer(),
                ledger=ledger,
                release=release,
                store=store,
                user_agent=user_agent,
            )
            async with aclosing(events):
                async for event in events:
                    yield event

    @router.post(PATH)
    async def post_answer(
        request: Request,
        # A default, not `Annotated`: the module's postponed annotations cannot name this
        # function's local `checked_body`.
        body: object = Depends(checked_body),
    ) -> Response:
        caller = services.callers.caller_of(request)
        metered = (
            READ_HEAVY_CLASS
            if isinstance(body, Mapping) and "base" in body and "text" not in body
            else ANSWER_CLASS
        )
        try:
            window = services.buckets.take(caller, metered)
        except ProblemError as refused:
            return _problem(refused, _headers({}))
        headers = _headers(window.headers())
        try:
            checked = _check_schema(body)
            if checked.get("skip_cache") and not services.callers.first_party(request):
                raise ProblemError(
                    "forbidden",
                    detail="skip_cache is open to first-party callers only.",
                    pointer="/skip_cache",
                )
            ledger = services.ledger()
            if metered == ANSWER_CLASS:
                parts = len(checked["parts"]) if "parts" in checked else 1
                await asyncio.to_thread(ledger.count_parts, caller, parts)
        except ProblemError as refused:
            return _problem(refused, headers)
        sse = _accepts_sse(request)
        if sse and not services.streams.try_open():
            return _problem(
                ProblemError("capacity_exhausted", detail="Too many answers are streaming."),
                headers,
            )
        run = _Run(bound_events(checked, caller, ledger, request.headers.get("user-agent")))
        first = await run.next()
        if isinstance(first, _Failed):
            if sse:
                services.streams.close()
            return _problem(first.problem, headers)
        if sse:
            return StreamingResponse(
                _frames(first, run, services.streams),
                media_type="text/event-stream",
                headers=headers | {"X-Accel-Buffering": "no"},
            )
        while True:
            item = await run.next()
            if isinstance(item, _Failed):
                return _problem(item.problem, headers)
            if item.kind == "result":
                return Response(
                    dumps(item.data).encode(),
                    media_type="application/json",
                    headers=headers,
                )

    return router
