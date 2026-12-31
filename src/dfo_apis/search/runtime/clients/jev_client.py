"""The engine's one call to Jev, TypeSafe's System One model: `ask`.

`ask` sends a state and its questions through one `AsyncTypeSafeClient`, built lazily on
first use and shared by every call in the process. A request too large to send whole goes
as concurrent chunks (`jev_split.split_questions`) whose answers merge into one response.
One `asyncio.timeout` at `Settings.jev_ceiling_s` bounds the whole call: the wait for a
concurrency slot, every chunk, and the one retry. Every failure leaves as `JevError`. A call
the ceiling cuts fails as ``timeout`` when a request it cut took its slot at once and was
sent, as ``queued_timeout`` when every cut request that was sent had waited for its slot,
and as ``slot_wait`` when no cut request was sent. A caller with less time left may pass a
shorter ceiling, and a call it cuts with a request sent without waiting for its slot fails
as ``deadline_cut``, since the caller's deadline spent the time Jev would have had; a cut of
requests that each waited for a slot keeps its kind. A ceiling that fires after every
request has answered cuts nothing outstanding, so the call returns those answers.

A circuit breaker shared by the process opens after `BREAKER_FAILURES` consecutive calls
inside `BREAKER_WINDOW_S` that failed in a way that says Jev is unhealthy (`_HEALTH_KINDS`:
a timed-out or failed connection, a 401 or 403, a 402, a 408, a 429 or a 5xx); for
`BREAKER_OPEN_S` every call then fails at once without a request. The first call after that
is the probe: its success closes the breaker, its unhealthy failure opens it again. A
failure particular to the request (a refusal, a missing key, an unanswered question), a
cut that a wait for a slot shares in (``slot_wait``, ``queued_timeout``) or a cut by a
caller's shorter ceiling (``deadline_cut``) moves the breaker neither way, since the
process's queue or the caller's deadline spent the ceiling.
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

# The failures that say Jev itself is unhealthy, the only ones the breaker counts. A
# rejected key and exhausted credit fail every call on the account, so they count too.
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

# The one retry goes to a rate limit, a server error, or a connection that failed without
# timing out (a refusal, or a reset on a pooled connection the server closed), which fails
# in milliseconds. A timed-out attempt is not retried: the second attempt would spend what
# is left of the ceiling.
_RETRY_STATUSES = frozenset({429, *range(500, 600)})

_BROKEN_CONNECTION = (httpx2.NetworkError, httpx2.RemoteProtocolError)

# The SDK's pool limits, which it applies only to a client it builds its transport for.
_LIMITS = httpx2.Limits(
    max_connections=JEV_POOL_CONNECTIONS,
    max_keepalive_connections=JEV_POOL_CONNECTIONS,
    keepalive_expiry=30.0,
)


class JevError(Exception):
    """A Jev call that did not return any usable answer.

    `status` is the HTTP status of the failed response, or None when no response came
    back (a timeout, a connection failure, an open breaker, a missing key). `kind` names
    the failure for logs and metrics.
    """

    def __init__(self, status: int | None, kind: JevErrorKind) -> None:
        super().__init__(f"jev {kind}" if status is None else f"jev {kind} ({status})")
        self.status = status
        self.kind: JevErrorKind = kind


@dataclass(frozen=True, slots=True, kw_only=True)
class JevUsage:
    """Input and output tokens over every request of one call, 0 where Jev reported none."""

    input_tokens: int
    output_tokens: int


@dataclass(frozen=True, slots=True, kw_only=True)
class JevResponse:
    """Jev's answers to one `ask`, keyed by question id.

    `nouls` has each noul question's probability of yes, `choices` each choice
    question's probability per label. `model` is the versioned id that answered,
    `seconds` the wall time of the whole call, chunks and retry included, and `chunks` the
    requests the call was split into (`jev_split.split_questions`).
    """

    nouls: dict[str, float]
    choices: dict[str, dict[str, float]]
    model: str
    usage: JevUsage
    seconds: float
    chunks: int


class CircuitBreaker:
    """Consecutive-failure breaker over whole Jev calls, safe across threads.

    `enter` admits a call or raises `JevError(None, "breaker_open")`, and returns whether
    the call is the probe; `leave` records its outcome: True for success, False for a
    failure that says Jev is unhealthy, None for any other failure or a call abandoned by
    cancellation, which counts as neither.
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
    """One connection pool per event loop (`loop_local.LoopLocal`), since a pooled
    connection belongs to the loop that opened it."""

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
    """`body`, calling `broke` when the connection breaks while it is read, which is after the
    transport has returned the response."""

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
    """Measure every chunk and SDK retry separately, and count every request a chunk sends on
    its `_Attempt` (`_SENDING`), its SDK retry included, by the shared definition of sent
    (`sent.SentRequests`). Under a metered scope a request that follows a sent one is a retry
    that reserves its request before it is sent (`_reserve_requests`), and settles
    that reservation to nothing when it was never sent."""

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
            # A retry reserves when it is sent, in the UTC day it is sent, and a refused
            # reservation leaves it unsent.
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
    """A System One client on `settings`' model and key, over `transport` when given.

    Compression is zstd by name, so a process without the `zstd` extra fails here rather
    than sending every body uncompressed.

    Raises:
        JevError: The key is empty (`no_key`) or the SDK refuses it (`invalid_request`).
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
# The running loop's Jev request semaphore. An asyncio semaphore serves one loop.
SEMAPHORES: LoopLocal[asyncio.Semaphore] = LoopLocal()


def _client(settings: SearchSettings) -> AsyncTypeSafeClient:
    global CLIENT
    with _CLIENT_LOCK:
        if CLIENT is None:
            CLIENT = build_client(settings)
        return CLIENT


def _jev_error(exc: TypeSafeError) -> JevError:
    """`exc` as a `JevError`. 402 and 408 have no SDK class and are read off
    `.status`."""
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
    """One chunk's request: whether every slot was taken when it asked for one (`queued`),
    whether it has its slot and started (`sent`), and how many HTTP requests it sent, the
    SDK's retry included (`requests`, counted on `wire`). Under a metered `scope` the
    reservations its retries took as they were sent are `retries`, for calls of `model`. `failed`
    has the number, from 1, of each sent request whose failure by Jev the transport saw."""

    queued: bool = False
    sent: bool = False
    wire: SentRequests = field(default_factory=SentRequests)
    scope: spend.SpendScope | None = None
    model: str = ""
    retries: list[spend.SpendHold] = field(default_factory=list)
    failed: set[int] = field(default_factory=set)

    @property
    def requests(self) -> int:
        """The requests that began to send their headers (`sent.SentRequests`)."""
        return self.wire.count

    def jev_failed(self, number: int) -> bool:
        """Whether Jev failed the sent request `number`: the transport saw it, or a retry, which
        follows nothing else, was sent after it."""
        return number in self.failed or number < self.requests


class _RetryRefused(Exception):
    """The spend scope refused a retry's reservation, so the retry was not sent. `ask` raises
    the scope's refusal."""

    def __init__(self, refusal: Exception) -> None:
        super().__init__(str(refusal))
        self.refusal = refusal


# The chunk whose request the running task sends, so `_ModelTransport` counts its requests.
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
    """One request, retried once on a rate limit or server error when the delay before the
    retry, a `Retry-After` included, ends before `deadline` (loop time). It records on
    `attempt` whether it queued for its slot and whether it was sent."""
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
    """Every chunk's response, sent concurrently under one deadline `ceiling` seconds
    away. The first failed chunk cancels the rest and fails the call. A passed deadline
    fails it under the kind of the requests it cut (`_cut_kind`), and a ``timeout``, a cut
    of a request sent without waiting for its slot, as ``deadline_cut`` where `ceiling` is
    shorter than `Settings.jev_ceiling_s`, unless every chunk had already answered, when
    it returns them: a loop stalled past the deadline can run a response before the
    deadline's timer, and one chunk's answer without the others' completes nothing. A
    chunk records on its entry in `attempts` whether it was sent."""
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
            # A cut by the caller's shorter ceiling says nothing of Jev's health. Binds call
            # Jev at its full ceiling, and their cuts open the breaker if Jev hangs.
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
    """Whether `task` ended with a response."""
    return task.done() and not task.cancelled() and task.exception() is None


def _cut_kind(cut: list[_Attempt]) -> JevErrorKind:
    """The kind of a call whose ceiling cut the requests `cut`: ``timeout`` when one of them
    was sent without waiting for its slot, so Jev alone spent the ceiling on it;
    ``queued_timeout`` when each one sent had waited; ``slot_wait`` when none was sent."""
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
    """Jev's answers to `questions` over `state`, from `Settings.jev_model`, within
    `ceiling` seconds where that is shorter than `Settings.jev_ceiling_s`.

    The call runs under the request's spend scope (`spend.active_scope`), and raises
    `NoSpendScope` unsent outside one. Jev bills input only, so the client puts no cap on output.
    Under a metered scope a call the breaker admits first reserves one request of every
    chunk at Jev's documented per-request maximum (`JEV_REQUEST_TOKENS`), and a retry
    `_send` makes reserves one more request as it is sent (`_ModelTransport`). The call then
    settles every chunk's first request to the usage its response reports. It keeps the share
    of a first request a retry followed, whose usage no response reports. Every retry settles
    to its response's usage (`_settlement`). A response that reports no usage keeps its
    request's share. A call that ends, by any failure or by cancellation, releases the share
    of every chunk that sent nothing and keeps the rest, since their cost is unknown. The share
    of a request that failed through no fault of the question's does not count toward the caller's
    cap, however the call ends (`_note_provider_failures`).

    Raises:
        ValueError: `state`, or `state` with one question, exceeds the request budget.
        JevError: The breaker is open, the call failed or overran its ceiling, or a
            question came back unanswered. Only a kind in `_HEALTH_KINDS` counts against
            the breaker.
    """
    chunks = split_questions(state, questions)
    # Read at call time, so a test that installs a fresh default breaker or slots reaches it.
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
            # Shielded, so the share of every chunk that sent nothing is released even when a
            # cancellation ended the call. A chunk that sent keeps its share.
            await asyncio.shield(
                scope.settle(hold, input_tokens=0, output_tokens=0, calls=0, unmeasured=sent)
            )


def _note_provider_failures(
    scope: spend.SpendScope,
    hold: spend.SpendHold,
    attempts: list[_Attempt],
    failure: JevError | None,
) -> None:
    """Keep out of the caller's cap the first requests of `hold` and the retries that failed through
    no fault of the question's (`SpendScope.provider_failed`): each one Jev failed, and every one
    of a call that `failure` ended for such a cause. Jev writes no output, so no question makes it
    time out, and a wait for one of this process's slots is not the caller's either. A call cut by
    the time its answer had left (``deadline_cut``), refused as malformed, or cancelled is.
    The breaker counts by another rule, `_HEALTH_KINDS`."""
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
    """Reserve `requests` Jev requests, at their documented maximum input
    (`JEV_REQUEST_TOKENS`). Jev bills no output, so the client puts no cap on output."""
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
    """Settle the first requests' reservation `hold` and every retry's (`_settlement`)."""
    first, retries = _settlement(responses, attempts)
    if first is not None:
        await scope.settle(hold, **first)
    for retry, usage in retries:
        await scope.settle(retry, **usage)


def _settlement(
    responses: list[SystemOneResponse], attempts: list[_Attempt]
) -> tuple[dict[str, int] | None, list[tuple[spend.SpendHold, dict[str, int]]]]:
    """What a call's reservations settle to. The first requests' reservation settles to the
    usage of every chunk answered by its first request. It keeps one request's share for every
    chunk whose first request a retry followed, or whose response reports no usage. It is `None`
    when no first request answered with usage, so the whole reservation stands. A chunk's
    last retry settles to its response's usage; a retry before it, or one whose response
    reports none, is charged its full reservation and is not listed."""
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
    """One `JevResponse` over every chunk's response, timed from `started`."""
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
