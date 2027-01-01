"""`jev_client.ask` over an injected `httpx2.MockTransport`: the retry rule per status,
`Retry-After` against the remaining budget, the ceiling, the circuit breaker, split
requests under one deadline and the concurrency semaphore, and the recorded wire contract."""

from __future__ import annotations

import asyncio
import contextvars
import json
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import UTC, date, datetime
from pathlib import Path
from typing import cast

import httpx2
import pytest
from backports import zstd
from pydantic import SecretStr

from dfo_apis.search.runtime import config
from dfo_apis.search.runtime.clients import jev_client
from dfo_apis.search.runtime.clients.jev_client import (
    BREAKER_FAILURES,
    BREAKER_OPEN_S,
    BREAKER_WINDOW_S,
    CircuitBreaker,
    JevError,
    JevResponse,
    ask,
    build_client,
)
from dfo_apis.search.runtime.clients.jev_split import JEV_REQUEST_TOKENS, split_questions
from dfo_apis.search.runtime.clients.loop_local import LoopLocal
from dfo_apis.search.runtime.clients.spend import NoSpendScope
from dfo_apis.v2.callers import Tier, V2Caller
from dfo_apis.v2.limits.ledger import Reservation, Share, SpendExhausted, SpendLedger, Window
from dfo_apis.v2.limits.prices import PRICES, cost_micros, max_cost_micros
from dfo_apis.v2.limits.spend import RequestSpend, spending

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


type Handler = Callable[[httpx2.Request], Awaitable[httpx2.Response]]

_FIXTURE = json.loads(
    (Path(__file__).parents[4] / "fixtures" / "jev" / "system_one_response.json").read_text()
)
_STATE = {"query": "life expectancy at birth in Kenya"}
_QUESTIONS = {"control": {"type": "noul", "instructions": "Does the query name a country?"}}


class _Clock:
    def __init__(self) -> None:
        self.now = 1_000.0

    def __call__(self) -> float:
        return self.now


class _FrozenLoop(asyncio.SelectorEventLoop):
    """An event loop whose clock moves only through `advance`, so a timer fires when a test
    says the loop stalled past it and never because the machine was slow. `advance` called
    from a handler is a loop that stalled for that long: nothing runs until it returns, and
    the next step finds every timer due by then. A test the clock never moves would wait
    forever, so after `_FROZEN_LOOP_CAP_S` of real time the clock jumps far ahead, every
    timer fires, and the test fails on its own assertion."""

    _FROZEN_LOOP_CAP_S = 5.0

    def __init__(self) -> None:
        super().__init__()
        self._frozen_now = 0.0
        self._started = time.monotonic()

    def time(self) -> float:
        if time.monotonic() - self._started > self._FROZEN_LOOP_CAP_S:
            return self._frozen_now + 1e6
        return self._frozen_now

    def advance(self, seconds: float) -> None:
        self._frozen_now += seconds


class _Jev:
    """The module's client, breaker and semaphores, rebuilt over a scripted handler."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._monkeypatch = monkeypatch
        self.clock = _Clock()
        self.requests: list[dict] = []
        self.settings = config.settings().model_copy(
            update={"jev_api_key": SecretStr("test-key"), "jev_ceiling_s": 2.5}
        )
        monkeypatch.setattr(jev_client, "BREAKER", CircuitBreaker(clock=self.clock))
        monkeypatch.setattr(jev_client, "SEMAPHORES", LoopLocal())

    def serve(self, handler: Handler, **settings: object) -> None:
        self.settings = self.settings.model_copy(update=settings)

        async def recording(request: httpx2.Request) -> httpx2.Response:
            """Serve `request` and report its headers sent, as httpcore traces them, unless
            the handler failed it while it connected."""
            self.requests.append(_body(request))
            connected = True
            try:
                return await handler(request)
            except (httpx2.ConnectError, httpx2.ConnectTimeout):
                connected = False
                raise
            finally:
                if connected and (trace := request.extensions.get("trace")) is not None:
                    await trace("http11.send_request_headers.started", {})

        transport = httpx2.MockTransport(recording)
        self._monkeypatch.setattr(
            jev_client, "CLIENT", build_client(self.settings, transport=transport)
        )

    def ask(
        self,
        questions: dict = _QUESTIONS,
        state: object = _STATE,
        *,
        loop_factory: Callable[[], asyncio.AbstractEventLoop] | None = None,
    ) -> JevResponse:
        return asyncio.run(ask(state, questions, settings=self.settings), loop_factory=loop_factory)


@pytest.fixture
def jev(monkeypatch: pytest.MonkeyPatch) -> _Jev:
    return _Jev(monkeypatch)


def _body(request: httpx2.Request) -> dict:
    content = request.content
    if request.headers.get("content-encoding") == "zstd":
        content = zstd.decompress(content)
    return json.loads(content)


def _answers(request: httpx2.Request) -> httpx2.Response:
    """A 200 answering every noul in the request with 0.9."""
    questions = _body(request)["questions"]
    return httpx2.Response(
        200,
        json={
            "model": "jev-1.13.0",
            "usage": {"input_tokens": 10, "output_tokens": 2},
            "answers": {qid: {"type": "noul", "noul": 0.9} for qid in questions},
        },
    )


def _script(*statuses: int, headers: dict[str, str] | None = None) -> Handler:
    """Answer the n-th request with the n-th status, then 200s."""
    remaining = list(statuses)

    async def handler(request: httpx2.Request) -> httpx2.Response:
        if remaining:
            return httpx2.Response(
                remaining.pop(0), json={"error": "scripted"}, headers=headers or {}
            )
        return _answers(request)

    return handler


# Retry-After-Ms 0 skips the backoff sleep so a retried status costs no wall time.
_NOW = {"retry-after-ms": "0"}


@pytest.mark.parametrize("status", [429, 500, 503, 529])
def test_rate_limit_and_server_errors_retry_once(jev: _Jev, status: int) -> None:
    jev.serve(_script(status, headers=_NOW))
    assert jev.ask().nouls == {"control": 0.9}
    assert len(jev.requests) == 2


@pytest.mark.parametrize(
    ("status", "kind"),
    [
        (400, "rejected"),
        (401, "auth"),
        (402, "payment_required"),
        (403, "auth"),
        (408, "request_timeout"),
        (422, "rejected"),
    ],
)
def test_other_statuses_fail_without_a_retry(jev: _Jev, status: int, kind: str) -> None:
    jev.serve(_script(status, headers=_NOW))
    with pytest.raises(JevError) as raised:
        jev.ask()
    assert (raised.value.status, raised.value.kind) == (status, kind)
    assert len(jev.requests) == 1


def test_a_second_server_error_fails_the_call(jev: _Jev) -> None:
    jev.serve(_script(503, 503, headers=_NOW))
    with pytest.raises(JevError) as raised:
        jev.ask()
    assert (raised.value.status, raised.value.kind) == (503, "server")
    assert len(jev.requests) == 2


@pytest.mark.parametrize(
    "error",
    [httpx2.ReadError("connection reset by peer"), httpx2.ConnectError("connection refused")],
)
def test_a_failed_connection_retries_once(jev: _Jev, error: Exception) -> None:
    # The retry waits the SDK's first backoff, about 0.4 s, since no Retry-After came back.
    failures = [error]

    async def handler(request: httpx2.Request) -> httpx2.Response:
        if failures:
            raise failures.pop()
        return _answers(request)

    jev.serve(handler)
    assert jev.ask().nouls == {"control": 0.9}
    assert len(jev.requests) == 2


def test_a_second_failed_connection_fails_the_call(jev: _Jev) -> None:
    async def handler(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ReadError("connection reset by peer")

    jev.serve(handler)
    with pytest.raises(JevError) as raised:
        jev.ask()
    assert (raised.value.status, raised.value.kind) == (None, "connection")
    assert len(jev.requests) == 2


def test_a_timed_out_attempt_fails_without_a_retry(jev: _Jev) -> None:
    async def handler(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ReadTimeout("slow")

    jev.serve(handler)
    with pytest.raises(JevError) as raised:
        jev.ask()
    assert (raised.value.status, raised.value.kind) == (None, "timeout")
    assert len(jev.requests) == 1


def test_retry_after_inside_the_budget_is_honoured(jev: _Jev) -> None:
    jev.serve(_script(429, headers={"retry-after-ms": "300"}))
    started = time.perf_counter()
    jev.ask()
    assert time.perf_counter() - started >= 0.3
    assert len(jev.requests) == 2


def test_retry_after_past_the_budget_fails_at_once(jev: _Jev) -> None:
    jev.serve(_script(429, headers={"retry-after": "5"}))
    started = time.perf_counter()
    with pytest.raises(JevError) as raised:
        jev.ask()
    assert time.perf_counter() - started < 1.0
    assert raised.value.kind == "rate_limited"
    assert len(jev.requests) == 1


def test_the_ceiling_cancels_an_attempt_in_flight(jev: _Jev) -> None:
    cancelled = []

    async def stall(request: httpx2.Request) -> httpx2.Response:
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            cancelled.append(True)
            raise
        return _answers(request)

    jev.serve(stall, jev_ceiling_s=0.2)
    started = time.perf_counter()
    with pytest.raises(JevError) as raised:
        jev.ask()
    assert time.perf_counter() - started < 1.0
    assert (raised.value.status, raised.value.kind) == (None, "timeout")
    assert cancelled == [True]


def test_an_unanswered_question_fails_the_call(jev: _Jev) -> None:
    async def drop_last(request: httpx2.Request) -> httpx2.Response:
        body = _answers(request).json()
        body["answers"].pop("second")
        return httpx2.Response(200, json=body)

    jev.serve(drop_last)
    with pytest.raises(JevError) as raised:
        jev.ask(_QUESTIONS | {"second": {"type": "noul", "instructions": "Is it a rate?"}})
    assert raised.value.kind == "unanswered"


def _unhealthy(calls: int) -> Handler:
    """Fail `calls` calls with a 503 and its retry, then answer."""
    return _script(*[503] * (2 * calls), headers=_NOW)


def _out_of_credit(calls: int) -> Handler:
    """Fail `calls` calls with a 402, which is not retried, then answer."""
    return _script(*[402] * calls)


def _timing_out(calls: int) -> Handler:
    """Fail `calls` calls on the request's own read timeout, which is not retried, then
    answer."""
    remaining = [calls]

    async def handler(request: httpx2.Request) -> httpx2.Response:
        if remaining[0]:
            remaining[0] -= 1
            raise httpx2.ReadTimeout("slow")
        return _answers(request)

    return handler


def _fail(jev: _Jev, times: int) -> None:
    for _ in range(times):
        with pytest.raises(JevError):
            jev.ask()


@pytest.mark.parametrize("failing", [_unhealthy, _out_of_credit, _timing_out])
def test_breaker_opens_after_consecutive_failures_and_a_probe_closes_it(
    jev: _Jev, failing: Callable[[int], Handler]
) -> None:
    jev.serve(failing(BREAKER_FAILURES))
    _fail(jev, BREAKER_FAILURES)
    sent = len(jev.requests)

    with pytest.raises(JevError) as raised:
        jev.ask()
    assert raised.value.kind == "breaker_open"
    assert len(jev.requests) == sent

    jev.clock.now += BREAKER_OPEN_S
    assert jev.ask().nouls == {"control": 0.9}
    assert jev.ask().nouls == {"control": 0.9}
    assert len(jev.requests) == sent + 2


def test_a_failed_probe_opens_the_breaker_again(jev: _Jev) -> None:
    jev.serve(_unhealthy(BREAKER_FAILURES + 1))
    _fail(jev, BREAKER_FAILURES)
    jev.clock.now += BREAKER_OPEN_S
    _fail(jev, 1)
    sent = len(jev.requests)

    jev.clock.now += BREAKER_OPEN_S - 1
    with pytest.raises(JevError) as raised:
        jev.ask()
    assert raised.value.kind == "breaker_open"
    assert len(jev.requests) == sent


def test_failures_spread_past_the_window_leave_the_breaker_closed(jev: _Jev) -> None:
    jev.serve(_unhealthy(BREAKER_FAILURES))
    _fail(jev, BREAKER_FAILURES - 1)
    jev.clock.now += BREAKER_WINDOW_S + 1
    _fail(jev, 1)
    assert jev.ask().nouls == {"control": 0.9}


def test_a_success_resets_the_consecutive_count(jev: _Jev) -> None:
    jev.serve(_unhealthy(BREAKER_FAILURES - 1))
    _fail(jev, BREAKER_FAILURES - 1)
    jev.ask()
    jev.serve(_unhealthy(BREAKER_FAILURES - 1))
    _fail(jev, BREAKER_FAILURES - 1)
    assert jev.ask().nouls == {"control": 0.9}


async def _unanswered(request: httpx2.Request) -> httpx2.Response:
    body = _answers(request).json()
    body["answers"].clear()
    return httpx2.Response(200, json=body)


async def _rejected(request: httpx2.Request) -> httpx2.Response:
    return httpx2.Response(400, json={"error": "scripted"})


@pytest.mark.parametrize(
    ("handler", "kind"), [(_rejected, "rejected"), (_unanswered, "unanswered")]
)
def test_a_failure_particular_to_the_request_leaves_the_breaker_closed(
    jev: _Jev, handler: Handler, kind: str
) -> None:
    jev.serve(handler)
    for _ in range(BREAKER_FAILURES + 1):
        with pytest.raises(JevError) as raised:
            jev.ask()
        assert raised.value.kind == kind

    jev.serve(_script())
    assert jev.ask().nouls == {"control": 0.9}


def test_a_missing_key_leaves_the_breaker_closed(
    jev: _Jev, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(jev_client, "CLIENT", None)
    keyless = jev.settings.model_copy(update={"jev_api_key": SecretStr("")})
    for _ in range(BREAKER_FAILURES + 1):
        with pytest.raises(JevError, match="no_key"):
            asyncio.run(ask(_STATE, _QUESTIONS, settings=keyless))

    jev.serve(_script())
    assert jev.ask().nouls == {"control": 0.9}


def test_a_call_that_never_took_a_slot_fails_as_slot_wait_and_leaves_the_breaker_closed(
    jev: _Jev,
) -> None:
    """Every slot is held past the ceiling, so each call times out before it sends: it fails
    under its own kind and the breaker, which counts only Jev's own failures, stays shut."""
    jev.serve(_script(), jev_max_concurrency=1, jev_ceiling_s=0.05)

    async def run() -> list[BaseException | JevResponse]:
        semaphore = jev_client.SEMAPHORES.get(lambda: asyncio.Semaphore(1))
        async with semaphore:
            waits = await asyncio.gather(
                *(ask(_STATE, _QUESTIONS, settings=jev.settings) for _ in range(BREAKER_FAILURES)),
                return_exceptions=True,
            )
        return [*waits, await ask(_STATE, _QUESTIONS, settings=jev.settings)]

    *waits, answered = asyncio.run(run())
    assert [getattr(w, "kind", w) for w in waits] == ["slot_wait"] * BREAKER_FAILURES
    assert isinstance(answered, JevResponse)
    assert len(jev.requests) == 1


def test_a_call_admitted_late_and_cut_by_the_ceiling_leaves_the_breaker_closed(
    jev: _Jev,
) -> None:
    """Each call queues for most of its ceiling, then sends a request that stalls: the
    ceiling cuts a request sent after a wait for its slot, so the call fails as
    ``queued_timeout``, the breaker stays shut and the next call answers."""
    stalls = [BREAKER_FAILURES]

    async def stall_then_answer(request: httpx2.Request) -> httpx2.Response:
        if stalls[0]:
            stalls[0] -= 1
            await asyncio.sleep(30)
        return _answers(request)

    jev.serve(stall_then_answer, jev_max_concurrency=1, jev_ceiling_s=0.2)

    async def late(semaphore: asyncio.Semaphore) -> BaseException | JevResponse:
        await semaphore.acquire()
        call = asyncio.create_task(ask(_STATE, _QUESTIONS, settings=jev.settings))
        await asyncio.sleep(0.15)
        semaphore.release()
        return (await asyncio.gather(call, return_exceptions=True))[0]

    async def run() -> list[BaseException | JevResponse]:
        semaphore = jev_client.SEMAPHORES.get(lambda: asyncio.Semaphore(1))
        waits = [await late(semaphore) for _ in range(BREAKER_FAILURES)]
        return [*waits, await ask(_STATE, _QUESTIONS, settings=jev.settings)]

    *waits, answered = asyncio.run(run())
    assert [getattr(w, "kind", w) for w in waits] == ["queued_timeout"] * BREAKER_FAILURES
    assert isinstance(answered, JevResponse)
    assert len(jev.requests) == BREAKER_FAILURES + 1


def test_an_answer_in_hand_when_the_ceiling_fires_is_returned(jev: _Jev) -> None:
    """A loop stalled past the ceiling runs the response in the step before the ceiling's
    timer, so the request has answered when the ceiling fires and nothing is left to cut."""

    async def stalled(request: httpx2.Request) -> httpx2.Response:
        time.sleep(0.3)
        return _answers(request)

    jev.serve(stalled, jev_ceiling_s=0.2)
    assert jev.ask().nouls == {"control": 0.9}
    assert len(jev.requests) == 1


def test_only_one_probe_runs_while_the_breaker_is_half_open() -> None:
    clock = _Clock()
    breaker = CircuitBreaker(clock=clock)
    for _ in range(BREAKER_FAILURES):
        breaker.leave(False, probe=breaker.enter())
    clock.now += BREAKER_OPEN_S

    assert breaker.enter() is True
    with pytest.raises(JevError, match="breaker_open"):
        breaker.enter()
    breaker.leave(None, probe=True)
    assert breaker.enter() is True


def _large_questions() -> dict[str, dict[str, str]]:
    return {f"m|{i}": {"type": "noul", "instructions": f"{i} " + "x" * 9_000} for i in range(24)}


def test_a_split_request_merges_every_chunk(jev: _Jev) -> None:
    async def answer(request: httpx2.Request) -> httpx2.Response:
        return _answers(request)

    jev.serve(answer)
    questions = _large_questions()
    response = jev.ask(questions)

    assert len(jev.requests) > 1
    assert all(r["state"] == _STATE for r in jev.requests)
    assert sorted(q for r in jev.requests for q in r["questions"]) == sorted(questions)
    assert response.nouls == dict.fromkeys(questions, 0.9)
    assert response.usage.input_tokens == 10 * len(jev.requests)


def test_one_failed_chunk_fails_the_call(jev: _Jev) -> None:
    async def fail_one(request: httpx2.Request) -> httpx2.Response:
        if "m|0" in _body(request)["questions"]:
            return httpx2.Response(400, json={"error": "scripted"})
        return _answers(request)

    jev.serve(fail_one)
    with pytest.raises(JevError) as raised:
        jev.ask(_large_questions())
    assert (raised.value.status, raised.value.kind) == (400, "rejected")


def test_chunks_share_one_deadline_and_count_against_the_semaphore(jev: _Jev) -> None:
    arrived = 0
    in_flight = 0
    peak = 0
    loop = None

    async def slow(request: httpx2.Request) -> httpx2.Response:
        nonlocal arrived, in_flight, peak, loop
        arrived += 1
        in_flight += 1
        peak = max(peak, in_flight)
        loop = cast(_FrozenLoop, asyncio.get_running_loop())
        if arrived in (2, 3):
            # The first two chunks answer at 0.6 s. The ceiling cuts the third, which sent after
            # waiting for its slot, so the call fails as a queued timeout.
            loop.call_soon(loop.advance, 0.6 if arrived == 2 else 0.4)
        try:
            await asyncio.sleep(0.6)
        finally:
            in_flight -= 1
        return _answers(request)

    jev.serve(slow, jev_max_concurrency=2, jev_ceiling_s=1.0)
    with pytest.raises(JevError) as raised:
        jev.ask(_large_questions(), loop_factory=_FrozenLoop)
    assert raised.value.kind == "queued_timeout"
    # A third chunk with a ceiling of its own would outlast the clock.
    assert loop is not None and loop.time() == 1.0
    assert peak == 2


def test_split_answers_in_hand_at_the_ceiling_are_returned_only_when_every_chunk_answered(
    jev: _Jev,
) -> None:
    """After a stall every chunk has answered, so the call returns them all. With one chunk
    still outstanding, the answered chunks complete nothing and the call fails. The loop's
    clock is frozen, and the handler that sees every chunk arrive moves it past the ceiling
    while the others are runnable, which is a loop stalled past the ceiling."""
    questions = _large_questions()
    chunks = len(split_questions(_STATE, questions))
    assert chunks > 2

    def serve(*, outstanding: bool) -> None:
        arrived = 0
        all_in = asyncio.Event()

        async def handler(request: httpx2.Request) -> httpx2.Response:
            nonlocal arrived
            arrived += 1
            if arrived == chunks:
                all_in.set()
                loop = cast(_FrozenLoop, asyncio.get_running_loop())
                loop.advance(jev.settings.jev_ceiling_s)
            await all_in.wait()
            if outstanding and "m|0" in _body(request)["questions"]:
                await asyncio.Event().wait()
            return _answers(request)

        jev.serve(handler, jev_ceiling_s=0.2, jev_max_concurrency=chunks)

    serve(outstanding=False)
    assert jev.ask(questions, loop_factory=_FrozenLoop).nouls == dict.fromkeys(questions, 0.9)
    assert len(jev.requests) == chunks

    serve(outstanding=True)
    with pytest.raises(JevError) as raised:
        jev.ask(questions, loop_factory=_FrozenLoop)
    assert raised.value.kind == "timeout"


def test_the_zstd_backport_compresses_large_bodies(jev: _Jev) -> None:
    seen = []

    async def answer(request: httpx2.Request) -> httpx2.Response:
        seen.append(request.headers.get("content-encoding"))
        return _answers(request)

    jev.serve(answer)
    jev.ask({"big": {"type": "noul", "instructions": "x" * 4_000}})
    assert seen == ["zstd"]


def test_an_empty_key_fails_before_any_request(jev: _Jev) -> None:
    settings = jev.settings.model_copy(update={"jev_api_key": SecretStr("")})
    with pytest.raises(JevError) as raised:
        build_client(settings)
    assert raised.value.kind == "no_key"


def test_recorded_response_parses(jev: _Jev) -> None:
    async def recorded(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json=_FIXTURE["response"])

    jev.serve(recorded, jev_model=_FIXTURE["model"])
    response = jev.ask(_FIXTURE["questions"], state=_FIXTURE["state"])

    # The control asks whether "life expectancy at birth in Kenya" names a country.
    assert response.nouls["control"] > 0.9
    assert response.nouls["m|3"] < 0.1
    form = response.choices["form"]
    assert form.keys() == _FIXTURE["questions"]["form"]["criteria"].keys()
    assert max(form, key=form.__getitem__) == "level"
    assert sum(form.values()) == pytest.approx(1.0, abs=0.02)
    assert response.model == "jev-1.13.0"
    assert response.usage.input_tokens > 0
    assert jev.requests == [
        {
            "model": _FIXTURE["model"],
            "state": _FIXTURE["state"],
            "questions": _FIXTURE["questions"],
        }
    ]


def test_a_call_cut_by_a_caller_s_shorter_ceiling_leaves_the_breaker_closed(jev: _Jev) -> None:
    """A caller with less time left passes a ceiling shorter than `jev_ceiling_s`
    (`JevBinder.judge`). A call that ceiling cuts fails as ``deadline_cut``, since the
    caller's deadline spent Jev's time, so the breaker stays shut and the next call
    answers."""
    stalls = [BREAKER_FAILURES]

    async def stall_then_answer(request: httpx2.Request) -> httpx2.Response:
        if stalls[0]:
            stalls[0] -= 1
            await asyncio.sleep(30)
        return _answers(request)

    jev.serve(stall_then_answer)
    for _ in range(BREAKER_FAILURES):
        with pytest.raises(JevError) as raised:
            asyncio.run(ask(_STATE, _QUESTIONS, settings=jev.settings, ceiling=0.05))
        assert raised.value.kind == "deadline_cut"

    assert jev.ask().nouls == {"control": 0.9}
    assert len(jev.requests) == BREAKER_FAILURES + 1


def test_a_call_outside_every_spend_scope_raises_before_it_is_sent(jev: _Jev) -> None:
    jev.serve(_answers_async)
    with pytest.raises(NoSpendScope):
        contextvars.Context().run(jev.ask)
    assert jev.requests == []


def _ask_spending(jev: _Jev, scope: RequestSpend) -> JevResponse:
    async def run() -> JevResponse:
        with spending(scope):
            return await ask(_STATE, _QUESTIONS, settings=jev.settings)

    return asyncio.run(run())


def _scope(events: list) -> RequestSpend:
    return RequestSpend(ledger=cast(SpendLedger, _SpendLedger(events)), caller=_SIGNED_IN)


class _SpendLedger:
    """A `SpendLedger` double: records reservations and settlements."""

    def __init__(self, events: list) -> None:
        self.events = events

    def reserve(
        self,
        caller: V2Caller,
        max_cost_micros: int,
        *,
        parts: int = 0,
        spent: bool = False,
        **_: object,
    ) -> Reservation:
        self.events.append(("reserve", max_cost_micros))
        return Reservation(
            share=Share.OTHER, day=date(2026, 12, 14), hour=None, amount_micros=max_cost_micros
        )

    def settle(self, reservation: Reservation, actual_cost_micros: int, **_: object) -> None:
        self.events.append(("settle", actual_cost_micros))


_SIGNED_IN = V2Caller(tier=Tier.SIGNED_IN, key="user:" + "b" * 32)


def _per_request() -> int:
    """The reservation of one Jev request: its documented maximum input at Jev's price."""
    return max_cost_micros(PRICES[config.settings().jev_model], input_tokens=JEV_REQUEST_TOKENS)


@pytest.mark.parametrize("statuses", [(), (503,)], ids=["first-attempt", "retried"])
def test_a_scoped_call_reserves_each_request_and_settles_every_one_sent(
    jev: _Jev, statuses: tuple[int, ...]
) -> None:
    """The call reserves its one request at Jev's documented maximum input. A retry reserves
    its own request as it is sent and settles to the reported usage, and the first request,
    whose usage no response reports, keeps its share."""
    events: list = []
    jev.serve(_script(*statuses, headers=_NOW))
    _ask_spending(jev, scope := _scope(events))

    price = PRICES[jev.settings.jev_model]
    per_request = _per_request()
    answered = cost_micros(price, input_tokens=10, output_tokens=2)
    retried = len(statuses)
    assert len(jev.requests) == 1 + retried
    if retried:
        assert events == [("reserve", per_request), ("reserve", per_request), ("settle", answered)]
        assert (scope.spent_micros, scope.open_micros) == (answered, per_request)
        assert scope.failed_micros == per_request
    else:
        assert events == [("reserve", per_request), ("settle", answered)]
        assert (scope.spent_micros, scope.open_micros) == (answered, 0)


def test_a_reply_at_the_documented_maximum_fits_its_reservation(jev: _Jev) -> None:
    """Jev bills input only, and a request bills at most its documented context, so a reply
    reporting that much input and any output settles within the reservation."""

    async def at_maximum(request: httpx2.Request) -> httpx2.Response:
        questions = _body(request)["questions"]
        return httpx2.Response(
            200,
            json={
                "model": "jev-1.13.0",
                "usage": {"input_tokens": JEV_REQUEST_TOKENS, "output_tokens": 10**6},
                "answers": {qid: {"type": "noul", "noul": 0.9} for qid in questions},
            },
        )

    events: list = []
    jev.serve(at_maximum)
    _ask_spending(jev, scope := _scope(events))

    assert [name for name, _ in events] == ["reserve", "settle"]
    assert events[1][1] <= events[0][1]
    assert scope.overshoot_micros == 0


def test_a_retry_across_utc_midnight_reserves_in_the_day_it_is_sent(jev: _Jev) -> None:
    """The first request reserves before midnight and fails; the retry reserves when it is
    sent, after midnight, so its reservation and its settlement belong to the new day."""
    clock = [datetime(2026, 12, 14, 23, 59, 59, tzinfo=UTC)]
    events: list = []

    class DayLedger:
        def reserve(
            self,
            caller: V2Caller,
            max_cost_micros: int,
            *,
            parts: int = 0,
            spent: bool = False,
            **_: object,
        ):
            day = clock[0].date()
            events.append(("reserve", day, max_cost_micros))
            return Reservation(share=Share.OTHER, day=day, hour=None, amount_micros=max_cost_micros)

        def settle(self, reservation: Reservation, actual_cost_micros: int, **_: object) -> None:
            events.append(("settle", reservation.day, actual_cost_micros))

    async def fails_before_midnight(request: httpx2.Request) -> httpx2.Response:
        events.append(("send", clock[0].date()))
        if clock[0].day == 14:
            clock[0] = datetime(2026, 12, 15, 0, 0, 1, tzinfo=UTC)
            return httpx2.Response(503, json={"error": "scripted"}, headers=_NOW)
        return _answers(request)

    jev.serve(fails_before_midnight)
    scope = RequestSpend(ledger=cast(SpendLedger, DayLedger()), caller=_SIGNED_IN)
    _ask_spending(jev, scope)

    before, after = date(2026, 12, 14), date(2026, 12, 15)
    per_request = _per_request()
    answered = cost_micros(PRICES[jev.settings.jev_model], input_tokens=10, output_tokens=2)
    assert events == [
        ("reserve", before, per_request),
        ("send", before),
        ("reserve", after, per_request),
        ("send", after),
        ("settle", after, answered),
    ]


def test_a_refused_retry_is_not_sent_and_raises_the_refusal(jev: _Jev) -> None:
    refusal = SpendExhausted(
        share=Share.OTHER, hourly=False, window=Window(limit=1, used=1, reset_seconds=60)
    )

    class RefusesRetries(_SpendLedger):
        def reserve(
            self,
            caller: V2Caller,
            max_cost_micros: int,
            *,
            parts: int = 0,
            spent: bool = False,
            **_: object,
        ):
            if self.events:
                raise refusal
            return super().reserve(caller, max_cost_micros, parts=parts)

    events: list = []
    jev.serve(_script(503, headers=_NOW))
    scope = RequestSpend(ledger=cast(SpendLedger, RefusesRetries(events)), caller=_SIGNED_IN)
    with pytest.raises(SpendExhausted) as raised:
        _ask_spending(jev, scope)

    assert raised.value is refusal
    assert len(jev.requests) == 1
    assert events == [("reserve", _per_request())]
    assert scope.failed_micros == _per_request()


@pytest.mark.parametrize("first", [None, 503], ids=["never-connected", "retry-never-connected"])
def test_a_request_that_never_connected_counts_as_unsent_and_settles_to_nothing(
    jev: _Jev, first: int | None
) -> None:
    """A request refused while it connects sent no headers. A call whose every request was
    refused there settles its reservation to nothing; a retry refused there settles its own
    reservation to nothing, and the first request, which was sent, keeps its share."""
    sent: list[int] = []

    async def refuses(request: httpx2.Request) -> httpx2.Response:
        if first is not None and not sent:
            sent.append(first)
            return httpx2.Response(first, json={"error": "scripted"}, headers=_NOW)
        raise httpx2.ConnectError("connection refused")

    events: list = []
    jev.serve(refuses)
    with pytest.raises(JevError) as raised:
        _ask_spending(jev, scope := _scope(events))

    per_request = _per_request()
    assert raised.value.kind == "connection"
    if first is None:
        assert len(jev.requests) == 2
        assert events == [("reserve", per_request), ("settle", 0)]
        assert scope.open_micros == 0
    else:
        assert events == [("reserve", per_request), ("reserve", per_request), ("settle", 0)]
        assert scope.open_micros == per_request


@pytest.mark.parametrize(
    ("statuses", "provider_failed"),
    [((400,), False), ((503, 503), True), ((), True)],
    ids=["refused", "server-error", "timeout"],
)
def test_a_scoped_call_that_fails_once_sent_keeps_its_reservation(
    jev: _Jev, statuses: tuple[int, ...], provider_failed: bool
) -> None:
    """The caller's cap leaves out every request Jev failed, a retry's included."""
    events: list = []
    if statuses:
        jev.serve(_script(*statuses, headers=_NOW))
    else:
        jev.serve(_stall, jev_ceiling_s=0.2)
    with pytest.raises(JevError):
        _ask_spending(jev, scope := _scope(events))

    assert {name for name, _ in events} == {"reserve"}
    assert scope.open_micros == scope.reserved_micros > 0
    assert scope.failed_micros == (scope.reserved_micros if provider_failed else 0)


@pytest.mark.parametrize(
    ("retry", "ending", "excused"),
    [
        ("stall", "deadline_cut", 1),
        ("stall", "cancelled", 1),
        ("stall", "queued_timeout", 2),
        ("stall", "timeout", 2),
        ("refuse", "rejected", 1),
        (None, "deadline_cut", 0),
        (None, "cancelled", 0),
        (None, "queued_timeout", 1),
    ],
)
def test_a_request_jev_failed_stays_off_the_callers_cap_however_its_call_ends(
    jev: _Jev, retry: str | None, ending: str, excused: int
) -> None:
    """With `retry`, a 503 comes first and the retry stalls or is refused. Without, the first
    request stalls. A stalled request is the caller's where the time its answer had left or a
    cancellation cut it."""
    failed: list[int] = []

    async def handler(request: httpx2.Request) -> httpx2.Response:
        if retry is not None and not failed:
            failed.append(1)
            return httpx2.Response(503, json={"error": "scripted"}, headers=_NOW)
        if retry == "refuse":
            return httpx2.Response(400, json={"error": "scripted"})
        return await _stall(request)

    jev.serve(handler, jev_max_concurrency=1, jev_ceiling_s=5.0 if ending == "cancelled" else 0.4)
    scope = _scope([])
    wanted = 1 if retry is None else 2

    async def run() -> BaseException | JevResponse:
        slots = jev_client.SEMAPHORES.get(lambda: asyncio.Semaphore(1))
        if ending == "queued_timeout":
            await slots.acquire()
        with spending(scope):
            ceiling = 0.3 if ending == "deadline_cut" else None
            call = asyncio.create_task(
                ask(_STATE, _QUESTIONS, settings=jev.settings, ceiling=ceiling)
            )
        if ending == "queued_timeout":
            await asyncio.sleep(0.05)
            slots.release()
        if ending == "cancelled":
            while len(jev.requests) < wanted:
                await asyncio.sleep(0.01)
            await asyncio.sleep(0.02)
            call.cancel()
        return (await asyncio.gather(call, return_exceptions=True))[0]

    ended = asyncio.run(run())
    assert ending == ("cancelled" if isinstance(ended, asyncio.CancelledError) else ended.kind)
    assert len(jev.requests) == wanted
    assert scope.open_micros == wanted * _per_request()
    assert scope.failed_micros == excused * _per_request()


class _BrokenBody(httpx2.AsyncByteStream):
    """A body whose connection breaks after its first bytes."""

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield b'{"model":'
        raise httpx2.ReadError("connection reset")


@pytest.mark.parametrize(
    ("then", "ending"),
    [
        ("answer", None),
        ("stall", "deadline_cut"),
        ("refuse the reservation", "refused"),
        ("break", "connection"),
    ],
)
def test_a_request_whose_body_broke_stays_off_the_callers_cap(
    jev: _Jev, then: str, ending: str | None
) -> None:
    """The first response's body breaks. A retry that breaks too is off the cap as well, and no
    request is left out twice."""
    refusal = SpendExhausted(
        share=Share.OTHER, hourly=False, window=Window(limit=1, used=1, reset_seconds=60)
    )

    class Ledger(_SpendLedger):
        def reserve(self, caller: V2Caller, max_cost_micros: int, **_: object) -> Reservation:
            if self.events and then == "refuse the reservation":
                raise refusal
            return super().reserve(caller, max_cost_micros)

    async def handler(request: httpx2.Request) -> httpx2.Response:
        if len(jev.requests) == 1 or then == "break":
            return httpx2.Response(200, stream=_BrokenBody())
        return await _stall(request) if then == "stall" else _answers(request)

    jev.serve(handler)
    scope = RequestSpend(ledger=cast(SpendLedger, Ledger([])), caller=_SIGNED_IN)

    async def run() -> object:
        with spending(scope):
            try:
                await ask(_STATE, _QUESTIONS, settings=jev.settings, ceiling=1.5)
            except JevError as error:
                return error.kind
            except SpendExhausted:
                return "refused"
        return None

    assert asyncio.run(run()) == ending
    assert len(jev.requests) == (1 if ending == "refused" else 2)
    assert scope.failed_micros == (2 if then == "break" else 1) * _per_request()


async def _stall(request: httpx2.Request) -> httpx2.Response:
    """Report the request's headers sent, then never answer."""
    await request.extensions["trace"]("http11.send_request_headers.started", {})
    request.extensions.pop("trace")
    await asyncio.Event().wait()
    raise AssertionError


@pytest.mark.parametrize("unsent", ["breaker_open", "no_key"])
def test_a_scoped_call_that_sends_nothing_holds_no_reservation(
    jev: _Jev, monkeypatch: pytest.MonkeyPatch, unsent: str
) -> None:
    events: list = []
    if unsent == "breaker_open":
        jev.serve(_answers_async)
        for _ in range(BREAKER_FAILURES):
            jev_client.BREAKER.leave(False, probe=False)
    else:
        monkeypatch.setattr(jev_client, "CLIENT", None)
        jev.settings = jev.settings.model_copy(update={"jev_api_key": SecretStr("")})
    with pytest.raises(JevError) as raised:
        _ask_spending(jev, scope := _scope(events))

    assert raised.value.kind == unsent
    assert jev.requests == []
    assert (scope.open_micros, scope.spent_micros) == (0, 0)


@pytest.mark.parametrize("ending", ["cancelled", "other_error"])
def test_a_scoped_call_ended_before_sending_by_any_failure_releases_its_reservation(
    jev: _Jev, monkeypatch: pytest.MonkeyPatch, ending: str
) -> None:
    events: list = []
    scope = _scope(events)

    async def unsent_chunks(*args, **kwargs):
        if ending == "other_error":
            raise RuntimeError("failed before sending")
        await asyncio.Event().wait()

    monkeypatch.setattr(jev_client, "_ask_chunks", unsent_chunks)

    async def run() -> None:
        with spending(scope):
            task = asyncio.create_task(ask(_STATE, _QUESTIONS, settings=jev.settings))
            if ending == "cancelled":
                for _ in range(5):
                    await asyncio.sleep(0)
                task.cancel()
            await task

    with pytest.raises(asyncio.CancelledError if ending == "cancelled" else RuntimeError):
        asyncio.run(run())

    assert [name for name, _ in events] == ["reserve", "settle"]
    assert events[1] == ("settle", 0)
    assert (scope.open_micros, scope.spent_micros) == (0, 0)


def test_a_scoped_call_whose_answer_reports_no_usage_keeps_its_reservation(jev: _Jev) -> None:
    events: list = []

    async def no_usage(request: httpx2.Request) -> httpx2.Response:
        questions = _body(request)["questions"]
        return httpx2.Response(
            200,
            json={
                "model": "jev-1.13.0",
                "usage": {},
                "answers": {qid: {"type": "noul", "noul": 0.9} for qid in questions},
            },
        )

    jev.serve(no_usage)
    _ask_spending(jev, scope := _scope(events))

    assert [name for name, _ in events] == ["reserve"]
    assert scope.open_micros == scope.reserved_micros > 0


async def _answers_async(request: httpx2.Request) -> httpx2.Response:
    return _answers(request)


def test_a_split_scoped_call_keeps_a_share_only_for_the_chunk_that_retried(jev: _Jev) -> None:
    """Each chunk counts its own requests, so the one chunk whose first request failed keeps
    one request's share, its retry settles to its own usage, and the others settle to their
    usage alone."""
    failed: list[int] = []

    async def retry_first_chunk(request: httpx2.Request) -> httpx2.Response:
        if "m|0" in _body(request)["questions"] and not failed:
            failed.append(1)
            return httpx2.Response(503, json={"error": "scripted"}, headers=_NOW)
        return _answers(request)

    events: list = []
    jev.serve(retry_first_chunk)
    questions = _large_questions()
    chunks = split_questions(_STATE, questions)

    async def run() -> JevResponse:
        with spending(_scope(events)):
            return await ask(_STATE, questions, settings=jev.settings)

    asyncio.run(run())

    price = PRICES[jev.settings.jev_model]
    answered = len(chunks) - 1
    settled = (
        cost_micros(price, input_tokens=10 * answered, output_tokens=2 * answered, calls=answered)
        + _per_request()
    )
    assert len(chunks) > 1
    assert len(jev.requests) == len(chunks) + 1
    assert events == [
        ("reserve", max_cost_micros(price, input_tokens=JEV_REQUEST_TOKENS, calls=len(chunks))),
        ("reserve", _per_request()),
        ("settle", settled),
        ("settle", cost_micros(price, input_tokens=10, output_tokens=2)),
    ]
