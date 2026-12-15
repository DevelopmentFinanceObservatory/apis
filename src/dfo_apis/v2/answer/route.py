"""Route 4, `POST /v2/search/resolve`: the answer, buffered or as the five-event stream.

`answer_events` is the one sequence both transports drain. It maps the body, sends `accepted`,
runs the engine buffered with its observations under the request budget and the caller's spend
scope, reads each ambiguous name's readings (`expand.expand_candidates`), projects the answer
once (`projection.project_named`), and sends `interpretation`. Then it sends each part in
order, the same object as `result.parts[i]`, and last `result`, the answer and the buffered
body.

Every event leaves through `emitted`, the one emit function. It walks the event's data for
every dataset id it names (part datasets, candidates, alternatives, edit bases, refusal and
base links), takes each one's definition row from the request's `naming.Named` map, which the
projection and the described base fill, and writes the rows the request has not yet written
before the event leaves. An id missing from the map is logged and fails the answer, `503
upstream_unavailable` in service and `500 internal_error` under `AnswerServices.strict_names`,
which tests set; no event naming it is sent. The engine writes the durable answer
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
metered class (`answer`, or `read-heavy` for a base), counts the request's parts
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
from starlette.types import Receive, Scope, Send

from dfo_apis.datasets.admission.principals import Grant, Principals
from dfo_apis.search.models.doors.request import ParsedInput, ResolveRequest
from dfo_apis.search.models.doors.response import ResolveResponse
from dfo_apis.search.runtime.errors import EngineInfraError, EngineInputError
from dfo_apis.stores.database.store import DatasetStore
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
from dfo_apis.v2.naming import Named, UnnamedDataset, write_named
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
(`runtime.OPEN_WAITS_PER_INSTANCE`)."""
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
    definitions: DatasetStore,
    ledger: SpendLedger,
    release: str,
    store: Callable[[], DatasetStore],
    user_agent: str | None = None,
    strict_names: bool = False,
) -> AsyncGenerator[AnswerEvent]:
    """The answer to `body`, a route 4 body that passed the contract's `AnswerRequest`
    schema, as its events (module docstring). A `base` body reads its stored definition
    from the dataset store `store` returns. The definition rows go to `definitions`, and
    `strict_names` makes an id missing from the request's map an `internal_error`.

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
    named = Named()
    emit = functools.partial(
        emitted, named=named, definitions=definitions, strict_names=strict_names
    )
    yield await emit("accepted", {"release": release, "trace_id": get_trace_id()})
    spend = RequestSpend(ledger=ledger, caller=caller)
    if isinstance(request, BaseRequest):
        with spending(spend):
            projected = await base_answer(
                request, deps=deps, store=store(), release=release, as_of=as_of, named=named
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
            named=named,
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
    yield await emit("interpretation", interpretation)
    for part in answer["parts"]:
        yield await emit("part", part)
    yield await emit("result", answer)


async def emitted(
    kind: str,
    data: Mapping[str, Any],
    *,
    named: Named,
    definitions: DatasetStore,
    strict_names: bool,
) -> AnswerEvent:
    """The event `kind` with `data`, once the definition row of every dataset id `data` names
    is stored: the rows `named` has not yet written go to `definitions` in one statement.

    Raises:
        ProblemError: `upstream_unavailable` when the rows cannot be written or, without
            `strict_names`, when `data` names an id missing from `named`, which is
            `internal_error` with it.
    """
    try:
        rows = named.unwritten(data)
    except UnnamedDataset as exc:
        logger.error(
            "route 4's %s event names %s with no definition", kind, sorted(exc.dataset_ids)
        )
        code = "internal_error" if strict_names else "upstream_unavailable"
        raise ProblemError(code, detail="The answer names a dataset it cannot store.") from exc
    if rows:
        await asyncio.to_thread(write_named, definitions, rows)
        named.wrote(rows)
    return AnswerEvent(kind, data)


async def _engine_answer(
    request: ResolveRequest,
    *,
    deps: SearchDeps,
    spend: RequestSpend,
    release: str,
    as_of: date,
    question: str,
    user_agent: str | None,
    named: Named,
) -> Projected:
    """Run the engine buffered with observations, read the ambiguous names, and project,
    putting every id the projection mints into `named`.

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
    return project_named(expanded, context=context, named=named)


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
    """The answer streams open in this process, at most `instance_limit`. A stream holds its
    slot from `try_open` until `close`; route 4 closes through `_Slot`, which closes once."""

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


class _Slot:
    """One open stream's slot in `streams`, given back by the first `release`."""

    def __init__(self, streams: OpenStreams) -> None:
        self._streams = streams
        self._held = True

    def release(self) -> None:
        if self._held:
            self._held = False
            self._streams.close()


class _AnswerStream(StreamingResponse):
    """The answer stream, which gives its slot back however the response ends: its frames
    finished, the client gone before the first frame, or the send cancelled."""

    def __init__(self, frames: AsyncIterator[str], *, slot: _Slot, headers: Mapping[str, str]):
        super().__init__(frames, media_type="text/event-stream", headers=headers)
        self._slot = slot

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            self._slot.release()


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


def _bound_release_id() -> str | None:
    release = bound_release_or_none()
    return release.release_id if release is not None else None


@dataclass(frozen=True, kw_only=True)
class AnswerServices:
    """What route 4 reads besides Search's dependencies. Each instance keeps one.

    `definitions` returns the store the definition rows go to. Omitted, the rows go to the
    dataset store the route reads a `base` body from, the Datasets runtime's store, which the
    `/v2` app's lifespan builds once over a borrow of the shared pool and releases.
    `strict_names` answers an event naming an id missing from the request's definitions with
    `500 internal_error`, as tests run, where the service answers `503 upstream_unavailable`.
    """

    callers: AnswerCallers
    ledger: Callable[[], SpendLedger] = live_ledger
    definitions: Callable[[], DatasetStore] | None = None
    release_id: Callable[[], str | None] = _bound_release_id
    buckets: MinuteBuckets = field(default_factory=MinuteBuckets)
    streams: OpenStreams = field(default_factory=OpenStreams)
    strict_names: bool = False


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
        error = _branch_error(error)
        raise ProblemError("request_invalid", detail=error.message, pointer=_pointer(error))
    assert isinstance(body, Mapping)
    return body


def _branch_error(error: jsonschema.ValidationError) -> jsonschema.ValidationError:
    """The error inside the one `oneOf` branch whose required members the object has, such
    as the `base` branch for a body with `base`, so the pointer names the member that fails
    there. An object that has the required members of no branch or of several keeps the
    `oneOf` error."""
    if error.validator != "oneOf" or not isinstance(error.instance, Mapping):
        return error
    branches = [
        index
        for index, branch in enumerate(error.validator_value)
        if branch.get("required") and error.instance.keys() >= set(branch["required"])
    ]
    if len(branches) != 1:
        return error
    inside = [e for e in error.context or () if e.relative_schema_path[0] == branches[0]]
    if not inside:
        return error
    best = jsonschema.exceptions.best_match(inside)
    return error if best is None else _branch_error(best)


def _pointer(error: jsonschema.ValidationError) -> str:
    """The JSON pointer of the member `error` refuses: a missing required member or an
    unexpected one by name, any other by the path to it."""
    path = [str(step) for step in error.absolute_path]
    if isinstance(error.instance, Mapping):
        if error.validator == "required":
            path += [k for k in error.validator_value if k not in error.instance][:1]
        elif error.validator == "additionalProperties" and isinstance(error.schema, Mapping):
            known = error.schema.get("properties", {})
            path += sorted(k for k in error.instance if k not in known)[:1]
    return "".join(f"/{step}" for step in path)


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


async def _frames(first: AnswerEvent, run: _Run) -> AsyncIterator[str]:
    """The stream's frames, from `first` to `result` or `error`, with a comment every
    `KEEPALIVE_S` seconds. Leaving early closes the stream and leaves the run going."""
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


async def _buffered(run: _Run, headers: Mapping[str, str]) -> Response:
    """The buffered response: the `result` event's data, or the failure's problem."""
    while True:
        item = await run.next()
        if isinstance(item, _Failed):
            return _problem(item.problem, headers)
        if item.kind == "result":
            return Response(
                dumps(item.data).encode(), media_type="application/json", headers=headers
            )


def answer_router(
    cell: SearchDepsCell,
    services: AnswerServices,
    *,
    store: Callable[[], DatasetStore],
    allowed_origins: frozenset[str],
) -> APIRouter:
    """Route 4 over the Search dependencies in `cell`, reading the stored definition a
    `base` body names from the dataset store `store` returns. The definition rows go to
    `services.definitions`, or to `store` when it is omitted; a store that is not available
    answers its problem before any work."""
    router = APIRouter()
    checked_body = json_body(allowed_origins=allowed_origins)
    definitions_store = services.definitions or store

    async def bound_events(
        body: Mapping[str, Any],
        caller: V2Caller,
        ledger: SpendLedger,
        definitions: DatasetStore,
        user_agent: str | None,
    ) -> AsyncGenerator[AnswerEvent]:
        async with bound_search_deps(cell) as deps:
            release = services.release_id()
            if release is None:
                raise ProblemError("service_unavailable", detail="No graph release is bound.")
            events = answer_events(
                body,
                caller=caller,
                deps=deps,
                definitions=definitions,
                ledger=ledger,
                release=release,
                store=store,
                user_agent=user_agent,
                strict_names=services.strict_names,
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
        metered = READ_HEAVY_CLASS if isinstance(body, Mapping) and "base" in body else ANSWER_CLASS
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
            definitions = definitions_store()
            ledger = services.ledger()
            if metered == ANSWER_CLASS:
                parts = len(checked["parts"]) if "parts" in checked else 1
                await asyncio.to_thread(ledger.count_parts, caller, parts)
        except ProblemError as refused:
            return _problem(refused, headers)
        user_agent = request.headers.get("user-agent")
        if not _accepts_sse(request):
            run = _Run(bound_events(checked, caller, ledger, definitions, user_agent))
            return await _buffered(run, headers)
        if not services.streams.try_open():
            return _problem(
                ProblemError("capacity_exhausted", detail="Too many answers are streaming."),
                headers,
            )
        slot: _Slot | None = _Slot(services.streams)
        try:
            run = _Run(bound_events(checked, caller, ledger, definitions, user_agent))
            first = await run.next()
            if isinstance(first, _Failed):
                return _problem(first.problem, headers)
            stream = _AnswerStream(
                _frames(first, run),
                slot=slot,
                headers=headers | {"X-Accel-Buffering": "no"},
            )
            slot = None  # the response gives it back
            return stream
        finally:
            if slot is not None:
                slot.release()

    return router
