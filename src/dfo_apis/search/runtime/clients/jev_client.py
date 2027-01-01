"""The engine's one call to Jev, TypeSafe's System One model: `ask`.

One ceiling bounds the whole call, and every failure leaves as `JevError`. A process-wide circuit
breaker counts only failures that show Jev is unhealthy (`_HEALTH_KINDS`). Failures caused by this
process's queue or the caller's shorter deadline move it neither way.
"""

from __future__ import annotations

import asyncio
import threading
import time
from collections import deque
from collections.abc import AsyncIterator, Callable, Mapping
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import httpx2
from typesafe_sdk import (
    AsyncTypeSafeClient,
    ChoiceModel,
    JSONContent,
    NoulModel,
    RetryPolicy,
    SystemOneResponse,
    TypeSafeAPIConnectionError,
    TypeSafeAPIError,
    TypeSafeAPIResponseValidationError,
    TypeSafeAPITimeoutError,
    TypeSafeError,
)

from dfo_apis.search.runtime.clients import spend
from dfo_apis.search.runtime.clients.jev_split import JEV_REQUEST_TOKENS, split_questions
from dfo_apis.search.runtime.clients.loop_local import LoopLocal
from dfo_apis.search.runtime.clients.sent import SentRequests
from dfo_apis.search.runtime.config import JEV_POOL_CONNECTIONS
from dfo_data_tools.platform.telemetry.request_metrics import timed_read
from dfo_data_tools.platform.telemetry.trace import outbound_trace_headers

if TYPE_CHECKING:
    from dfo_apis.search.runtime.config import SearchSettings

type JevQuestion = NoulModel | ChoiceModel

type JevErrorKind = Literal[
    "breaker_open",
    "no_key",
    "slot_wait",
    "queued_timeout",
    "deadline_cut",
    "timeout",
    "connection",
    "rate_limited",
    "server",
    "payment_required",
    "request_timeout",
    "auth",
    "rejected",
    "invalid_request",
    "invalid_response",
    "unanswered",
]

BREAKER_FAILURES = 5
BREAKER_WINDOW_S = 10.0
BREAKER_OPEN_S = 30.0

# A rejected key and exhausted credit fail every call on the account, so they count too.
_HEALTH_KINDS: frozenset[JevErrorKind] = frozenset(
    {
        "timeout",
        "request_timeout",
        "connection",
        "rate_limited",
        "server",
        "auth",
        "payment_required",
    }
)

# Retried once: a rate limit, a server error, or a connection that failed fast. A timed-out attempt
# is not, since a second would spend what is left of the ceiling.
_RETRY_STATUSES = frozenset({429, *range(500, 600)})

_BROKEN_CONNECTION = (httpx2.NetworkError, httpx2.RemoteProtocolError)

# The SDK applies its pool limits only to a client it builds the transport for.
_LIMITS = httpx2.Limits(
    max_connections=JEV_POOL_CONNECTIONS,
    max_keepalive_connections=JEV_POOL_CONNECTIONS,
    keepalive_expiry=30.0,
)


class JevError(Exception):
    """A Jev call that returned no usable answer. `status` is None when no response came back."""

    def __init__(self, status: int | None, kind: JevErrorKind) -> None:
        super().__init__(f"jev {kind}" if status is None else f"jev {kind} ({status})")
        self.status = status
        self.kind: JevErrorKind = kind


@dataclass(frozen=True, slots=True, kw_only=True)
class JevUsage:
    input_tokens: int
    output_tokens: int


@dataclass(frozen=True, slots=True, kw_only=True)
class JevResponse:
    """Jev's answers by question id. `seconds` is the whole call, chunks and retry included."""

    nouls: dict[str, float]
    choices: dict[str, dict[str, float]]
    model: str
    usage: JevUsage
    seconds: float
    chunks: int


class CircuitBreaker:
    """Consecutive-failure breaker over whole calls, thread-safe.

    `leave` takes None for a failure unrelated to Jev's health, which counts neither way.
    """

    def __init__(self, *, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._failures: deque[float] = deque()
        self._open_until: float | None = None
        self._probing = False

    def enter(self) -> bool:
        with self._lock:
            if self._open_until is None:
                return False
            if self._probing or self._clock() < self._open_until:
                raise JevError(None, "breaker_open")
            self._probing = True
            return True

    def leave(self, ok: bool | None, *, probe: bool) -> None:
        with self._lock:
            now = self._clock()
            if probe:
                self._probing = False
                if ok is True:
                    self._open_until = None
                elif ok is False:
                    self._open_until = now + BREAKER_OPEN_S
                return
            if self._open_until is not None or ok is None:
                return
            if ok:
                self._failures.clear()
                return
            self._failures.append(now)
            while self._failures[0] < now - BREAKER_WINDOW_S:
                self._failures.popleft()
            if len(self._failures) >= BREAKER_FAILURES:
                self._failures.clear()
                self._open_until = now + BREAKER_OPEN_S


class _LoopLocalTransport(httpx2.AsyncBaseTransport):
    """One connection pool per event loop, since a pooled connection belongs to the loop that opened
    it.
    """

    def __init__(self) -> None:
        self._ssl_context = httpx2.create_ssl_context()
        self._pools: LoopLocal[httpx2.AsyncHTTPTransport] = LoopLocal()

    def _pool(self) -> httpx2.AsyncHTTPTransport:
        return self._pools.get(
            lambda: httpx2.AsyncHTTPTransport(verify=self._ssl_context, limits=_LIMITS)
        )

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        return await self._pool().handle_async_request(request)

    async def aclose(self) -> None:
        pool = self._pools.pop()
        if pool is not None:
            await pool.aclose()


class _WatchedBody(httpx2.AsyncByteStream):
    """Calls `broke` if the connection breaks while the body is read, after the transport has
    returned.
    """

    def __init__(self, body: httpx2.AsyncByteStream, broke: Callable[[], None]) -> None:
        self._body = body
        self._broke = broke

    async def __aiter__(self) -> AsyncIterator[bytes]:
        try:
            async for chunk in self._body:
                yield chunk
        except _BROKEN_CONNECTION:
            self._broke()
            raise

    async def aclose(self) -> None:
        await self._body.aclose()


class _ModelTransport(httpx2.AsyncBaseTransport):
    """Count every request sent, SDK retries included. Under a metered scope a retry reserves before
    it is sent.
    """

    def __init__(self, transport: httpx2.AsyncBaseTransport) -> None:
        self._transport = transport

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        request.headers.update(outbound_trace_headers())
        attempt = _SENDING.get()
        if attempt is None:
            with timed_read("model"):
                return await self._transport.handle_async_request(request)
        hold: spend.SpendHold | None = None
        if attempt.requests and attempt.scope is not None:
            # A retry reserves in the UTC day it is sent; a refused reservation leaves it unsent.
            try:
                hold = await _reserve_requests(attempt.scope, model=attempt.model, requests=1)
            except Exception as refused:
                raise _RetryRefused(refused) from refused
            attempt.retries.append(hold)
        attempt.wire.attach(request.extensions)
        before = attempt.requests
        try:
            with timed_read("model"):
                response = await self._transport.handle_async_request(request)
            number = attempt.requests
            if spend.is_provider_status(response.status_code, writes_output=False):
                attempt.failed.add(number)
            assert isinstance(response.stream, httpx2.AsyncByteStream)
            response.stream = _WatchedBody(response.stream, lambda: attempt.failed.add(number))
            return response
        except _BROKEN_CONNECTION:
            if attempt.requests > before:
                attempt.failed.add(attempt.requests)
            raise
        finally:
            if hold is not None and attempt.scope is not None and attempt.requests == before:
                # Shielded, so the release runs even when a cancellation ended the retry.
                attempt.retries.remove(hold)
                await asyncio.shield(
                    attempt.scope.settle(hold, input_tokens=0, output_tokens=0, calls=0)
                )

    async def aclose(self) -> None:
        await self._transport.aclose()


def build_client(
    settings: SearchSettings, *, transport: httpx2.AsyncBaseTransport | None = None
) -> AsyncTypeSafeClient:
    """A System One client on `settings`' model and key.

    zstd is named, so a process without that extra fails here rather than sending bodies
    uncompressed.

    Raises:
        JevError: the key is empty or the SDK refuses it.
    """
    key = settings.jev_api_key.get_secret_value()
    if not key:
        raise JevError(None, "no_key")
    try:
        return AsyncTypeSafeClient(
            api_key=key,
            model=settings.jev_model,
            timeout=settings.jev_ceiling_s,
            transport=_ModelTransport(transport or _LoopLocalTransport()),
            compression="zstd",
        )
    except TypeSafeError as exc:
        raise JevError(None, "invalid_request") from exc


CLIENT: AsyncTypeSafeClient | None = None
_CLIENT_LOCK = threading.Lock()
BREAKER = CircuitBreaker()
# An asyncio semaphore serves one loop.
SEMAPHORES: LoopLocal[asyncio.Semaphore] = LoopLocal()


def _client(settings: SearchSettings) -> AsyncTypeSafeClient:
    global CLIENT
    with _CLIENT_LOCK:
        if CLIENT is None:
            CLIENT = build_client(settings)
        return CLIENT


def _jev_error(exc: TypeSafeError) -> JevError:
    """402 and 408 have no SDK class and are read off `.status`."""
    if isinstance(exc, TypeSafeAPITimeoutError):
        return JevError(None, "timeout")
    if isinstance(exc, TypeSafeAPIConnectionError):
        return JevError(None, "connection")
    if isinstance(exc, TypeSafeAPIResponseValidationError):
        return JevError(exc.status, "invalid_response")
    if not isinstance(exc, TypeSafeAPIError):
        return JevError(None, "invalid_request")
    match exc.status:
        case 402:
            kind: JevErrorKind = "payment_required"
        case 408:
            kind = "request_timeout"
        case 429:
            kind = "rate_limited"
        case 401 | 403:
            kind = "auth"
        case status if status >= 500:
            kind = "server"
        case _:
            kind = "rejected"
    return JevError(exc.status, kind)


@dataclass(slots=True)
class _Attempt:
    """One chunk's request: whether it queued, was sent, and what its retries reserved."""

    queued: bool = False
    sent: bool = False
    wire: SentRequests = field(default_factory=SentRequests)
    scope: spend.SpendScope | None = None
    model: str = ""
    retries: list[spend.SpendHold] = field(default_factory=list)
    failed: set[int] = field(default_factory=set)

    @property
    def requests(self) -> int:
        return self.wire.count

    def jev_failed(self, number: int) -> bool:
        return number in self.failed or number < self.requests


class _RetryRefused(Exception):
    """The spend scope refused a retry's reservation."""

    def __init__(self, refusal: Exception) -> None:
        super().__init__(str(refusal))
        self.refusal = refusal


_SENDING: ContextVar[_Attempt | None] = ContextVar("jev_sending", default=None)


async def _send(
    client: AsyncTypeSafeClient,
    state: JSONContent,
    questions: dict[str, JevQuestion],
    *,
    deadline: float,
    semaphore: asyncio.Semaphore,
    attempt: _Attempt,
) -> SystemOneResponse:
    """One request, retried once if the delay, `Retry-After` included, ends before `deadline` (loop
    time).
    """
    attempt.queued = semaphore.locked()
    async with semaphore:
        budget = deadline - asyncio.get_running_loop().time()
        if budget <= 0:
            raise JevError(None, "slot_wait")
        retry = RetryPolicy(
            max_retries=1,
            http_statuses=set(_RETRY_STATUSES),
            respect_retry_after=True,
            api_connection_error=True,
            api_timeout_error=False,
            timeout=budget,
        )
        attempt.sent = True
        token = _SENDING.set(attempt)
        try:
            return await client.system_one(state, questions, retry=retry)
        except TypeSafeError as exc:
            raise _jev_error(exc) from exc
        finally:
            _SENDING.reset(token)


async def _ask_chunks(
    state: JSONContent,
    chunks: list[dict[str, JevQuestion]],
    *,
    settings: SearchSettings,
    semaphores: LoopLocal[asyncio.Semaphore],
    slots: int,
    ceiling: float,
    attempts: list[_Attempt],
) -> list[SystemOneResponse]:
    """Send every chunk concurrently under one deadline; the first failure cancels the rest.

    A cut by a ceiling shorter than `Settings.jev_ceiling_s` is `deadline_cut`. Responses that all
    arrived are returned even past the deadline.
    """
    client = _client(settings)
    semaphore = semaphores.get(lambda: asyncio.Semaphore(slots))
    deadline = asyncio.get_running_loop().time() + ceiling
    tasks: list[asyncio.Task[SystemOneResponse]] = []
    try:
        async with asyncio.timeout_at(deadline):
            async with asyncio.TaskGroup() as group:
                tasks = [
                    group.create_task(
                        _send(
                            client,
                            state,
                            chunk,
                            deadline=deadline,
                            semaphore=semaphore,
                            attempt=attempt,
                        )
                    )
                    for chunk, attempt in zip(chunks, attempts, strict=True)
                ]
    except TimeoutError as exc:
        cut = [a for a, task in zip(attempts, tasks, strict=True) if not _answered(task)]
        if tasks and not cut:
            return [task.result() for task in tasks]
        kind = _cut_kind(cut)
        if kind == "timeout" and ceiling < settings.jev_ceiling_s:
            # A cut by the caller's shorter ceiling says nothing about Jev's health.
            kind = "deadline_cut"
        raise JevError(None, kind) from exc
    except ExceptionGroup as group:
        first = group.exceptions[0]
        if isinstance(first, JevError):
            raise first from group
        if isinstance(first, _RetryRefused):
            raise first.refusal from None
        raise
    return [task.result() for task in tasks]


def _answered(task: asyncio.Task[SystemOneResponse]) -> bool:
    return task.done() and not task.cancelled() and task.exception() is None


def _cut_kind(cut: list[_Attempt]) -> JevErrorKind:
    """`timeout` only if a cut request went out without waiting for a slot, so Jev alone spent the
    ceiling.
    """
    if any(a.sent and not a.queued for a in cut):
        return "timeout"
    return "queued_timeout" if any(a.sent for a in cut) else "slot_wait"


async def ask(
    state: JSONContent,
    questions: Mapping[str, JevQuestion],
    *,
    settings: SearchSettings,
    ceiling: float | None = None,
) -> JevResponse:
    """Jev's answers to `questions` over `state`, within `ceiling` where shorter than
    `Settings.jev_ceiling_s`.

    A metered call reserves the documented maximum per request and settles to reported usage; unsent
    chunks are released, sent ones with unknown cost are kept.

    Raises:
        NoSpendScope: called outside a spend scope.
        ValueError: `state` with one question exceeds the request budget.
        JevError: breaker open, failure, overrun or unanswered question.
    """
    chunks = split_questions(state, questions)
    # Read at call time, so a test's fresh breaker or slots take effect.
    breaker = BREAKER
    semaphores = SEMAPHORES
    slots = settings.jev_max_concurrency
    probe = breaker.enter()
    ok: bool | None = None
    started = time.perf_counter()
    scope = spend.active_scope()
    attempts = [_Attempt(scope=scope, model=settings.jev_model) for _ in chunks]
    hold: spend.SpendHold | None = None
    settled = False
    failure: JevError | None = None
    try:
        if scope is not None:
            hold = await _reserve_requests(scope, model=settings.jev_model, requests=len(chunks))
        responses = await _ask_chunks(
            state,
            chunks,
            settings=settings,
            semaphores=semaphores,
            slots=slots,
            ceiling=settings.jev_ceiling_s
            if ceiling is None
            else min(ceiling, settings.jev_ceiling_s),
            attempts=attempts,
        )
        response = _merge(responses, started=started)
        if scope is not None and hold is not None:
            settled = True
            await _settle(scope, hold, responses, attempts)
        if not questions.keys() <= response.nouls.keys() | response.choices.keys():
            raise JevError(None, "unanswered")
        ok = True
        return response
    except JevError as exc:
        failure = exc
        ok = False if exc.kind in _HEALTH_KINDS else None
        raise
    finally:
        breaker.leave(ok, probe=probe)
        sent = sum(1 for a in attempts if a.requests)
        if scope is not None and hold is not None:
            _note_provider_failures(scope, hold, attempts, failure)
        # The error's traceback refers to this frame.
        failure = None
        if scope is not None and hold is not None and not settled and sent < len(attempts):
            # Shielded, so unsent chunks are released even when a cancellation ended the call.
            await asyncio.shield(
                scope.settle(hold, input_tokens=0, output_tokens=0, calls=0, unmeasured=sent)
            )


def _note_provider_failures(
    scope: spend.SpendScope,
    hold: spend.SpendHold,
    attempts: list[_Attempt],
    failure: JevError | None,
) -> None:
    """Keep provider failures out of the caller's cap.

    Jev writes no output, so no question makes it time out. `deadline_cut`, malformed and cancelled
    calls do count.
    """
    if failure is None:
        excused = False
    elif failure.status is not None:
        excused = spend.is_provider_status(failure.status, writes_output=False)
    else:
        excused = failure.kind in ("timeout", "queued_timeout", "connection")
    first = sum(1 for a in attempts if a.requests and (excused or a.jev_failed(1)))
    scope.provider_failed(hold, calls=first)
    for attempt in attempts:
        for number, retry in enumerate(attempt.retries, start=2):
            if excused or attempt.jev_failed(number):
                scope.provider_failed(retry)


async def _reserve_requests(
    scope: spend.SpendScope, *, model: str, requests: int
) -> spend.SpendHold:
    return await scope.reserve(
        model=model,
        input_tokens=requests * JEV_REQUEST_TOKENS,
        outputs=0,
        calls=requests,
        capped=False,
    )


async def _settle(
    scope: spend.SpendScope,
    hold: spend.SpendHold,
    responses: list[SystemOneResponse],
    attempts: list[_Attempt],
) -> None:
    first, retries = _settlement(responses, attempts)
    if first is not None:
        await scope.settle(hold, **first)
    for retry, usage in retries:
        await scope.settle(retry, **usage)


def _settlement(
    responses: list[SystemOneResponse], attempts: list[_Attempt]
) -> tuple[dict[str, int] | None, list[tuple[spend.SpendHold, dict[str, int]]]]:
    """What the reservations settle to. A first request with no reported usage keeps its share; None
    leaves the whole reservation standing.
    """
    input_tokens = output_tokens = calls = unmeasured = 0
    reported = False
    retries: list[tuple[spend.SpendHold, dict[str, int]]] = []
    for response, attempt in zip(responses, attempts, strict=True):
        usage = response.usage
        measured = usage.input_tokens is not None and usage.output_tokens is not None
        if attempt.requests > 1 or not measured:
            unmeasured += 1
        else:
            reported = True
            input_tokens += usage.input_tokens or 0
            output_tokens += usage.output_tokens or 0
            calls += 1
        if measured and attempt.retries:
            retries.append(
                (
                    attempt.retries[-1],
                    {
                        "input_tokens": usage.input_tokens or 0,
                        "output_tokens": usage.output_tokens or 0,
                        "calls": 1,
                    },
                )
            )
    if not reported:
        return None, retries
    first = {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "calls": calls,
        "unmeasured": unmeasured,
    }
    return first, retries


def _merge(responses: list[SystemOneResponse], *, started: float) -> JevResponse:
    nouls: dict[str, float] = {}
    choices: dict[str, dict[str, float]] = {}
    for response in responses:
        nouls |= {qid: answer.noul for qid, answer in response.nouls.items()}
        choices |= {qid: dict(answer.probabilities) for qid, answer in response.choices.items()}
    return JevResponse(
        nouls=nouls,
        choices=choices,
        model=responses[0].model,
        usage=JevUsage(
            input_tokens=sum(r.usage.input_tokens or 0 for r in responses),
            output_tokens=sum(r.usage.output_tokens or 0 for r in responses),
        ),
        seconds=time.perf_counter() - started,
        chunks=len(responses),
    )
