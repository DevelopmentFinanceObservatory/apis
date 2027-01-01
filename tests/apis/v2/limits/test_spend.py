"""The spend seam of `LLM._fetch_text` under a `/v2` spend scope (`dfo_apis.v2.limits.spend`),
over a provider double and a ledger double, `RequestSpend`'s reservations themselves, and the
process's live ledger."""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import threading
import time
from datetime import date
from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from dfo_apis.search.runtime import config as search_config
from dfo_apis.search.runtime.clients.llm import LLM, for_stage, generate_structured_async
from dfo_apis.search.runtime.clients.llm_clients import SENT_CALL, STAGE_OUTPUT_TOKENS, LLMMemo
from dfo_apis.search.runtime.clients.spend import (
    UNMETERED,
    NoSpendScope,
    SpendHold,
    Unmetered,
    service_scope,
    unmetered,
)
from dfo_apis.search.runtime.errors import LLMInfraError
from dfo_apis.stores.database import provider
from dfo_apis.v2.callers import Tier, V2Caller
from dfo_apis.v2.limits import spend as spend_module
from dfo_apis.v2.limits.ledger import (
    CountExhausted,
    LedgerUnavailable,
    Reservation,
    Settled,
    Share,
    SpendExhausted,
    SpendLedger,
    Window,
)
from dfo_apis.v2.limits.prices import (
    PRICES,
    SpendSettings,
    UnpricedModel,
    check_priced,
    cost_micros,
)
from dfo_apis.v2.limits.spend import (
    SERVICE_CALLER,
    RequestSpend,
    close_live_ledger,
    live_ledger,
    spending,
)
from dfo_apis.v2.limits.stages import answer_reserve_micros
from dfo_apis.v2.problems import ProblemError

_MODEL = "gemini-3.5-flash-lite"
_CALLER = V2Caller(tier=Tier.SIGNED_IN, key="user:" + "b" * 32)


class _Answer(BaseModel):
    value: str


class _Ledger:
    """A `SpendLedger` double: records reservations and settlements in one event list."""

    def __init__(
        self, events: list, *, refusal: Exception | None = None, delay_s: float = 0.0
    ) -> None:
        self.events = events
        self.refusal = refusal
        self.delay_s = delay_s
        self.spent: list[bool] = []
        self.releases: list[bool] = []

    def reserve(
        self,
        caller: V2Caller,
        max_cost_micros: int,
        *,
        parts: int = 0,
        spent: bool = False,
        **_: object,
    ) -> Reservation:
        time.sleep(self.delay_s)
        if self.refusal is not None:
            raise self.refusal
        self.spent.append(spent)
        self.events.append(("reserve", max_cost_micros))
        if parts:
            self.events.append(("parts", parts))
        return Reservation(
            share=Share.OTHER,
            day=date(2026, 12, 14),
            hour=None,
            amount_micros=max_cost_micros,
            spent=spent,
        )

    def settle(
        self,
        reservation: Reservation,
        actual_cost_micros: int,
        *,
        release: bool = True,
        **_: object,
    ) -> None:
        self.events.append(("settle", actual_cost_micros))
        self.releases.append(release)

    def take(self, caller: V2Caller, parts: int, **_: object) -> date:
        self.events.append(("count", parts))
        return date(2026, 12, 15)

    def give_back(self, caller: V2Caller, parts: int, *, day: date) -> None:
        self.events.append(("release", parts, day))


class _Gemini:
    """A provider double for `client.aio.models.generate_content`."""

    def __init__(
        self,
        events: list,
        *,
        finish: str = "STOP",
        error: Exception | None = None,
        usage: bool | dict[str, int | None] = True,
        sent: bool = True,
        delay_s: float = 0.0,
    ):
        self.events = events
        self.finish = finish
        self.error = error
        self.usage = usage
        self.sent = sent
        self.delay_s = delay_s
        self.configs: list = []
        self.aio = SimpleNamespace(models=self)

    async def generate_content(self, *, model: str, contents: str, config):
        """Records the call, and reports its headers sent as the transport's trace does,
        unless `sent` is False: a call that fails while it connects."""
        self.events.append(("send", model))
        self.configs.append(config)
        if self.sent:
            await _headers_sent()
        await asyncio.sleep(self.delay_s)
        if self.error is not None:
            raise self.error
        return SimpleNamespace(
            text='{"value": "x"}',
            model_version=None,
            candidates=[SimpleNamespace(finish_reason=SimpleNamespace(name=self.finish))],
            usage_metadata=SimpleNamespace(
                **{
                    "prompt_token_count": 100,
                    "candidates_token_count": 20,
                    "thoughts_token_count": 30,
                    "cached_content_token_count": 0,
                    **(self.usage if isinstance(self.usage, dict) else {}),
                }
            )
            if self.usage
            else None,
        )


async def _headers_sent() -> None:
    """Report a request's headers sent, as httpcore's trace does through the transport."""
    if (call := SENT_CALL.get()) is not None:
        await call.sent.trace("http11.send_request_headers.started", {})


def _llm(monkeypatch: pytest.MonkeyPatch, gemini: _Gemini) -> LLM:
    llm = LLM(model=_MODEL, api_key="test")
    monkeypatch.setattr(llm, "_client", lambda: gemini)
    return llm


def _ask(llm: LLM, scope: RequestSpend | Unmetered | None):
    """`llm`'s answer under `scope`, or with no scope set when it is `None`."""

    async def run():
        if scope is None:
            return await llm.generate_structured(prompt="p", system="s", schema=_Answer)
        if scope is UNMETERED:
            with unmetered():
                return await llm.generate_structured(prompt="p", system="s", schema=_Answer)
        assert isinstance(scope, RequestSpend)
        with spending(scope):
            return await llm.generate_structured(prompt="p", system="s", schema=_Answer)

    return asyncio.run(run())


def test_a_call_with_no_scope_raises_before_it_is_sent(monkeypatch):
    events: list = []
    with pytest.raises(NoSpendScope):
        _ask(_llm(monkeypatch, _Gemini(events)), None)
    assert events == []


def test_an_unmetered_request_sends_no_output_cap(monkeypatch):
    events: list = []
    gemini = _Gemini(events)
    answer, usage = _ask(_llm(monkeypatch, gemini), UNMETERED)

    assert answer == _Answer(value="x")
    assert gemini.configs[0].max_output_tokens is None
    assert events == [("send", _MODEL)]
    assert usage == {"input_tokens": 100, "output_tokens": 20, "cached_tokens": 0}


def test_a_scoped_call_reserves_before_sending_and_settles_with_thinking_tokens(monkeypatch):
    events: list = []
    gemini = _Gemini(events)
    scope = RequestSpend(ledger=_Ledger(events), caller=_CALLER)
    _ask(_llm(monkeypatch, gemini), scope)

    actual = cost_micros(PRICES[_MODEL], input_tokens=100, output_tokens=20 + 30)
    assert [name for name, _ in events] == ["reserve", "send", "settle"]
    assert events[2] == ("settle", actual)
    assert (scope.spent_micros, scope.open_micros) == (actual, 0)
    assert scope.reserved_micros == events[0][1] > actual
    assert scope.log_fields() == {
        "model_calls": 1,
        "uncounted_calls": 0,
        "input_tokens": 100,
        "output_tokens": 50,
        "model_cost_micros": actual,
    }


@pytest.mark.parametrize("model", ["gemini-3.5-flash-lite", "gemini-unlisted-row"])
def test_every_gemini_row_sends_its_limit_as_the_cap_and_reserves_it_in_full(monkeypatch, model):
    """The call is sent with its row's output-token limit, so a reply can never bill more
    output than the reservation priced, a row added later included."""
    if model not in PRICES:
        monkeypatch.setitem(PRICES, model, dataclasses.replace(PRICES[_MODEL], max_output_tokens=7))
    events: list = []
    gemini = _Gemini(events)
    scope = RequestSpend(ledger=_Ledger(events), caller=_CALLER)
    llm = LLM(model=model, api_key="test")
    monkeypatch.setattr(llm, "_client", lambda: gemini)
    _ask(llm, scope)

    price = PRICES[model]
    assert gemini.configs[0].max_output_tokens == price.max_output_tokens
    assert events[0][1] >= cost_micros(price, input_tokens=0, output_tokens=price.max_output_tokens)


@pytest.mark.parametrize(
    ("finish", "error"),
    [("MAX_TOKENS", None), ("STOP", RuntimeError("connection reset"))],
)
def test_a_cut_answer_or_a_failure_after_sending_is_charged_its_full_reservation(
    monkeypatch, finish, error
):
    """A service scope's call is reserved into the spent total, so the call no client settles
    stays charged its whole reservation."""
    events: list = []
    ledger = _Ledger(events)
    scope = RequestSpend(ledger=ledger, caller=_CALLER)
    gemini = _Gemini(events, finish=finish, error=error)
    with pytest.raises(LLMInfraError):
        _ask(_llm(monkeypatch, gemini), scope)

    assert [name for name, _ in events] == ["reserve", "send"]
    assert ledger.spent == [True]
    assert scope.open_micros == scope.reserved_micros > 0
    line = scope.log_fields()
    assert (line["model_calls"], line["uncounted_calls"]) == (1, 1)
    assert line["model_cost_micros"] == scope.reserved_micros


@pytest.mark.parametrize(
    "usage",
    [False, {"prompt_token_count": None}, {"candidates_token_count": None}],
    ids=["no-metadata", "no-prompt-count", "no-candidate-count"],
)
def test_a_reply_without_both_token_counts_settles_unmeasured_to_its_reservation(
    monkeypatch, usage
):
    events: list = []
    scope = RequestSpend(ledger=_Ledger(events), caller=_CALLER)
    _ask(_llm(monkeypatch, _Gemini(events, usage=usage)), scope)

    reserved = scope.reserved_micros
    assert events == [("reserve", reserved), ("send", _MODEL), ("settle", reserved)]
    assert (scope.spent_micros, scope.open_micros) == (reserved, 0)
    assert (scope.log_fields()["model_calls"], scope.log_fields()["uncounted_calls"]) == (1, 1)


def test_a_call_that_fails_before_its_headers_are_sent_releases_its_reservation(monkeypatch):
    events: list = []
    scope = RequestSpend(ledger=_Ledger(events), caller=_CALLER)
    gemini = _Gemini(events, error=ConnectionRefusedError("refused"), sent=False)
    with pytest.raises(LLMInfraError):
        _ask(_llm(monkeypatch, gemini), scope)

    assert events[1:] == [("send", _MODEL), ("settle", 0)]
    assert (scope.open_micros, scope.spent_micros) == (0, 0)
    assert set(scope.log_fields().values()) == {0}


def test_an_unpriced_model_refuses_with_model_unavailable_and_records_it(monkeypatch):
    events: list = []
    gemini = _Gemini(events)
    scope = RequestSpend(ledger=_Ledger(events), caller=_CALLER)
    llm = LLM(model="gemini-unpriced", api_key="test")
    monkeypatch.setattr(llm, "_client", lambda: gemini)
    with pytest.raises(ProblemError) as raised:
        _ask(llm, scope)

    assert raised.value.code == "model_unavailable"
    assert scope.refusal is raised.value
    assert events == []


def test_the_startup_check_refuses_a_configured_model_the_table_lacks():
    check_priced([_MODEL, "jev-1.13.0"])
    with pytest.raises(UnpricedModel):
        check_priced([_MODEL, "jev-0", "gemini-unpriced"])


def test_followers_of_a_leader_refused_its_spend_lead_under_their_own_scope(monkeypatch):
    """A memo leader whose scope refuses sends nothing, so a follower on the same key
    acquires it again and calls the model under its own scope."""
    refused_events: list = []
    events: list = []
    refusal = SpendExhausted(
        share=Share.ANONYMOUS, hourly=True, window=Window(limit=1, used=1, reset_seconds=60)
    )
    gemini = _Gemini(events)
    llm = LLM(model=_MODEL, api_key="test", memo=LLMMemo(max_bytes=1 << 20, ttl_s=60))
    monkeypatch.setattr(llm, "_client", lambda: gemini)
    refused = RequestSpend(
        ledger=_Ledger(refused_events, refusal=refusal, delay_s=0.2), caller=_CALLER
    )
    allowed = RequestSpend(ledger=_Ledger(events), caller=_CALLER)

    async def call(scope: RequestSpend):
        with spending(scope):
            return await generate_structured_async(llm, prompt="p", system="s", schema=_Answer)

    async def run():
        leader = asyncio.create_task(call(refused))
        await asyncio.sleep(0.05)
        follower = asyncio.create_task(call(allowed))
        return await asyncio.gather(leader, follower, return_exceptions=True)

    led, followed = asyncio.run(run())

    assert led is refusal
    assert followed.answer == _Answer(value="x")
    assert [name for name, _ in events] == ["reserve", "send", "settle"]
    assert refused_events == []
    assert refused.refusal is refusal and allowed.refusal is None


def test_the_process_builds_one_live_ledger_and_releases_its_borrow(monkeypatch):
    monkeypatch.setattr(provider, "pool", object())
    monkeypatch.setattr(provider, "borrowers", 3)
    monkeypatch.setattr(spend_module, "_live", None)

    first = live_ledger()
    assert live_ledger() is first
    assert provider.borrowers == 4
    close_live_ledger()
    close_live_ledger()
    assert provider.borrowers == 3


def test_a_ledger_refusal_stops_the_call_before_the_provider(monkeypatch):
    events: list = []
    refusal = SpendExhausted(
        share=Share.OTHER, hourly=False, window=Window(limit=1, used=1, reset_seconds=60)
    )
    scope = RequestSpend(ledger=_Ledger(events, refusal=refusal), caller=_CALLER)
    with pytest.raises(SpendExhausted) as raised:
        _ask(_llm(monkeypatch, _Gemini(events)), scope)

    assert raised.value is refusal
    assert events == []


class _Blocked(_Gemini):
    """A provider double that holds every call until it is cancelled."""

    async def generate_content(self, *, model: str, contents: str, config):
        self.events.append(("send", model))
        if self.sent:
            await _headers_sent()
        await asyncio.Event().wait()


@pytest.mark.parametrize("sent", [True, False], ids=["sent", "connecting"])
def test_a_call_cancelled_keeps_its_reservation_only_once_sent(monkeypatch, sent):
    events: list = []
    scope = RequestSpend(ledger=_Ledger(events), caller=_CALLER)
    llm = _llm(monkeypatch, _Blocked(events, sent=sent))

    async def run():
        with spending(scope):
            task = asyncio.create_task(
                llm.generate_structured(prompt="p", system="s", schema=_Answer)
            )
            while ("send", _MODEL) not in events:
                await asyncio.sleep(0.01)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

    asyncio.run(run())
    if sent:
        assert [name for name, _ in events] == ["reserve", "send"]
        assert scope.open_micros == scope.reserved_micros > 0
    else:
        assert events[1:] == [("send", _MODEL), ("settle", 0)]
        assert scope.open_micros == 0


def test_a_call_cancelled_while_reserving_settles_the_reservation_to_nothing():
    """The reservation's worker thread finishes after the cancellation; the call was never
    sent, so the reservation it wrote is settled to zero, and the parts it counted are held
    until the answer settles them."""
    events: list = []
    scope = RequestSpend(ledger=_Ledger(events, delay_s=0.2), caller=_CALLER, parts=2)

    async def run():
        task = asyncio.create_task(scope.reserve(model=_MODEL, input_tokens=10, capped=True))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())
    assert [name for name, _ in events] == ["reserve", "parts", "settle"]
    assert events[-1] == ("settle", 0)
    assert (scope.pending_parts, scope.counted_parts) == (0, 2)
    assert (scope.reserved_micros, scope.open_micros) == (0, 0)
    asyncio.run(scope.settle_parts(0))
    assert events[-1] == ("release", 2, date(2026, 12, 14))


def test_a_client_that_sends_no_cap_cannot_use_a_row_billed_per_output_token():
    events: list = []
    scope = RequestSpend(ledger=_Ledger(events), caller=_CALLER)

    async def reserve(model: str) -> SpendHold:
        return await scope.reserve(model=model, input_tokens=10, capped=False)

    with pytest.raises(ProblemError) as raised:
        asyncio.run(reserve(_MODEL))
    assert raised.value.code == "model_unavailable"
    assert scope.refusal is raised.value
    assert events == []
    # A row that bills no output admits a client without a cap.
    assert asyncio.run(reserve("gemini-decision-1")).max_output_tokens == 0
    assert asyncio.run(reserve("jev-1.14.0")).max_output_tokens == 0


def test_the_first_reservation_counts_the_answers_parts_and_a_failed_one_leaves_them():
    """The parts go with the first reservation that is written: a reservation the store
    could not write leaves them for the next, and later reservations count none."""
    events: list = []
    ledger = _Ledger(events, refusal=LedgerUnavailable())
    scope = RequestSpend(ledger=ledger, caller=_CALLER, parts=3)

    async def reserve() -> SpendHold:
        return await scope.reserve(model=_MODEL, input_tokens=10, capped=True)

    with pytest.raises(LedgerUnavailable):
        asyncio.run(reserve())
    assert (events, scope.pending_parts) == ([], 3)

    ledger.refusal = None
    asyncio.run(reserve())
    asyncio.run(reserve())
    asyncio.run(scope.count_to(3))
    assert [event for event in events if event[0] != "reserve"] == [("parts", 3)]

    asyncio.run(scope.count_to(4))
    asyncio.run(scope.count_to(6))
    assert [e for e in events if e[0] == "count"] == [("count", 1), ("count", 2)]
    assert scope.counted_parts == 6


@pytest.mark.parametrize(
    ("delivered", "released"),
    [
        (6, []),
        (4, [("release", 2, date(2026, 12, 15))]),
        (
            1,
            [("release", 3, date(2026, 12, 15)), ("release", 2, date(2026, 12, 14))],
        ),
        (
            0,
            [("release", 3, date(2026, 12, 15)), ("release", 3, date(2026, 12, 14))],
        ),
    ],
    ids=["all", "past-4", "past-1", "none"],
)
def test_settling_takes_back_each_part_counted_past_those_delivered(delivered, released):
    """Three parts counted with the reservation (14 December) and three after it (15
    December) settle to `delivered`, taken back from the latest day first."""
    events: list = []
    scope = RequestSpend(ledger=_Ledger(events), caller=_CALLER, parts=3)

    async def run() -> None:
        await scope.reserve(model=_MODEL, input_tokens=10, capped=True)
        await scope.count_to(6)
        await scope.settle_parts(delivered)

    asyncio.run(run())
    assert [e for e in events if e[0] == "release"] == released
    assert scope.counted_parts == delivered


def test_a_count_cancelled_while_it_is_written_is_still_taken_back():
    """The count's thread writes after `count_to` is cancelled; the scope records its day, so
    settling to no parts takes it back."""
    events: list = []

    class _SlowCount(_Ledger):
        def take(self, caller: V2Caller, parts: int, **_: object) -> date:
            time.sleep(0.05)
            return super().take(caller, parts)

    scope = RequestSpend(ledger=_SlowCount(events), caller=_CALLER)

    async def run() -> None:
        counting = asyncio.create_task(scope.count_to(2))
        await asyncio.sleep(0.01)
        counting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await counting
        await scope.settle_parts(0)

    asyncio.run(run())
    assert events == [("count", 2), ("release", 2, date(2026, 12, 15))]


def test_a_settlement_past_the_reservation_is_logged_as_an_overshoot(caplog):
    events: list = []
    scope = RequestSpend(ledger=_Ledger(events), caller=_CALLER)

    async def run() -> None:
        hold = await scope.reserve(model="jev-1.14.0", input_tokens=0, capped=False)
        await scope.settle(hold, input_tokens=200_000, output_tokens=50_000, calls=1)

    with caplog.at_level("ERROR"):
        asyncio.run(run())
    reserved = events[0][1]
    actual = cost_micros(PRICES["jev-1.14.0"], input_tokens=200_000, output_tokens=50_000)
    assert events[-1] == ("settle", actual)
    assert scope.overshoot_micros == actual - reserved > 0
    assert [r.spend_overshoot_micros for r in caplog.records] == [actual - reserved]


def test_a_service_call_beside_an_answer_reserves_as_first_party_with_its_own_refusal():
    granted: list[V2Caller] = []

    class Ledger(_Ledger):
        def reserve(
            self,
            caller: V2Caller,
            max_cost_micros: int,
            *,
            parts: int = 0,
            spent: bool = False,
            **_: object,
        ):
            if caller.anonymous:
                raise SpendExhausted(
                    share=Share.ANONYMOUS,
                    hourly=False,
                    window=Window(limit=1, used=1, reset_seconds=60),
                )
            granted.append(caller)
            return super().reserve(caller, max_cost_micros, parts=parts)

    anonymous = V2Caller(tier=Tier.ANONYMOUS, key="addr:x")
    request = RequestSpend(ledger=Ledger([]), caller=anonymous, parts=1)

    async def run() -> None:
        with spending(request):
            service = service_scope()
        assert isinstance(service, RequestSpend)
        await service.reserve(model="jev-1.14.0", input_tokens=0, capped=False)
        with unmetered():
            assert service_scope() is UNMETERED

    asyncio.run(run())
    assert granted == [SERVICE_CALLER]
    assert SERVICE_CALLER.tier is Tier.FIRST_PARTY
    assert request.refusal is None
    assert request.pending_parts == 1


class _HeldLedger(_Ledger):
    """A ledger double whose first reservation is held open until `release` is set, then
    refused with `refusal`."""

    def __init__(self, events: list, *, refusal: Exception) -> None:
        super().__init__(events)
        self.held_refusal = refusal
        self.release = threading.Event()
        self.writes = 0

    def reserve(
        self,
        caller: V2Caller,
        max_cost_micros: int,
        *,
        parts: int = 0,
        spent: bool = False,
        **_: object,
    ) -> Reservation:
        self.writes += 1
        if self.writes == 1:
            self.events.append(("held", parts))
            self.release.wait(timeout=5)
            raise self.held_refusal
        return super().reserve(caller, max_cost_micros, parts=parts)


def test_a_sibling_waits_for_the_admission_and_is_refused_with_it(monkeypatch):
    """The first reservation's count write is held open. A sibling call made meanwhile does
    not write or reach its send hook, and the admission's refusal refuses both."""
    events: list = []
    refusal = CountExhausted(
        metered_class="answer", window=Window(limit=6, used=6, reset_seconds=60)
    )
    ledger = _HeldLedger(events, refusal=refusal)
    scope = RequestSpend(ledger=ledger, caller=_CALLER, parts=2)
    llm = _llm(monkeypatch, _Gemini(events))

    async def call():
        return await llm.generate_structured(prompt="p", system="s", schema=_Answer)

    async def run():
        with spending(scope):
            first = asyncio.create_task(call())
            while not events:
                await asyncio.sleep(0.01)
            second = asyncio.create_task(call())
            await asyncio.sleep(0.2)
            ledger.release.set()
            return await asyncio.gather(first, second, return_exceptions=True)

    first, second = asyncio.run(run())

    assert first is refusal and second is refusal
    assert events == [("held", 2)]
    assert ledger.writes == 1
    assert (scope.refusal, scope.pending_parts) == (refusal, 2)


def test_siblings_go_on_to_their_own_reservations_once_the_request_is_admitted():
    events: list = []
    scope = RequestSpend(ledger=_Ledger(events, delay_s=0.1), caller=_CALLER, parts=2)

    async def run():
        return await asyncio.gather(
            *(scope.reserve(model=_MODEL, input_tokens=10, capped=True) for _ in range(3))
        )

    asyncio.run(run())
    assert [name for name, _ in events] == ["reserve", "parts", "reserve", "reserve"]


def test_a_metered_and_an_unmetered_flight_do_not_share_a_call(monkeypatch):
    """A v1 call, unmetered and sent with no cap, and a v2 call, metered and sent with its
    row's cap, ask the same prompt at once: each is sent with its own configuration."""
    events: list = []
    gemini = _Gemini(events, delay_s=0.1)
    llm = LLM(model=_MODEL, api_key="test", memo=LLMMemo(max_bytes=1 << 20, ttl_s=60))
    monkeypatch.setattr(llm, "_client", lambda: gemini)
    scope = RequestSpend(ledger=_Ledger(events), caller=_CALLER)

    async def v1():
        with unmetered():
            return await generate_structured_async(llm, prompt="p", system="s", schema=_Answer)

    async def v2():
        with spending(scope):
            return await generate_structured_async(llm, prompt="p", system="s", schema=_Answer)

    async def run():
        return await asyncio.gather(v1(), v2())

    asyncio.run(run())
    caps = sorted(config.max_output_tokens or 0 for config in gemini.configs)
    assert caps == [0, PRICES[_MODEL].max_output_tokens]
    assert [name for name, _ in events].count("settle") == 1


# ---------------------------------------------------------------- one reservation per answer


def _answer_scope(ledger: _Ledger, *, parts: int = 1) -> RequestSpend:
    return RequestSpend(ledger=ledger, caller=_CALLER, parts=parts, per_answer=True)


def test_an_answer_reserves_its_stages_once_and_settles_once_when_it_closes(monkeypatch):
    """Three model calls draw from one ledger reservation for the answer's stages, and the
    answer settles it once, to what the three calls cost."""
    events: list = []
    scope = _answer_scope(_Ledger(events))
    llm = _llm(monkeypatch, _Gemini(events))

    async def run():
        with spending(scope):
            for _ in range(3):
                await llm.generate_structured(prompt="p", system="s", schema=_Answer)
        await scope.close()

    asyncio.run(run())
    actual = cost_micros(PRICES[_MODEL], input_tokens=100, output_tokens=20 + 30)
    assert events == [
        ("reserve", answer_reserve_micros(search_config.settings(), parts=1)),
        ("parts", 1),
        ("send", _MODEL),
        ("send", _MODEL),
        ("send", _MODEL),
        ("settle", 3 * actual),
    ]
    assert (scope.ledger_reservations, scope.spent_micros, scope.open_micros) == (1, 3 * actual, 0)


def test_a_draw_past_what_the_answer_has_left_reserves_the_shortfall_once(caplog):
    """A call whose bound passes what the answer has left writes one more reservation, for the
    shortfall alone, and `close` settles it with the answer's first."""
    events: list = []
    scope = _answer_scope(_Ledger(events))
    whole = answer_reserve_micros(search_config.settings(), parts=1)

    async def run():
        first = await scope.reserve(model=_MODEL, input_tokens=10, capped=True)
        large = await scope.reserve(model=_MODEL, input_tokens=10_000_000, capped=True)
        await scope.settle(first, input_tokens=10, output_tokens=10, calls=1)
        await scope.settle(large, input_tokens=10, output_tokens=10, calls=1)
        await scope.close()
        return first, large

    with caplog.at_level("WARNING"):
        first, large = asyncio.run(run())
    drawn = first.reservation.amount_micros + large.reservation.amount_micros  # type: ignore[attr-defined]
    each = cost_micros(PRICES[_MODEL], input_tokens=10, output_tokens=10)
    assert events == [
        ("reserve", whole),
        ("parts", 1),
        ("reserve", drawn - whole),
        ("settle", 2 * each),
        ("settle", 0),
    ]
    assert scope.ledger_reservations == 2
    assert [r.spend_topup_micros for r in caplog.records] == [drawn - whole]


def test_a_shortfall_the_ledger_refuses_refuses_the_call_with_the_ledgers_refusal():
    events: list = []
    refusal = SpendExhausted(
        share=Share.OTHER,
        hourly=False,
        window=Window(limit=1, used=1, reset_seconds=60),
        in_flight=True,
    )

    class _OneOnly(_Ledger):
        def reserve(
            self,
            caller: V2Caller,
            max_cost_micros: int,
            *,
            parts: int = 0,
            spent: bool = False,
            **_: object,
        ):
            if any(event[0] == "reserve" for event in self.events):
                raise refusal
            return super().reserve(caller, max_cost_micros, parts=parts)

    scope = _answer_scope(_OneOnly(events))
    whole = answer_reserve_micros(search_config.settings(), parts=1)

    async def run():
        first = await scope.reserve(model=_MODEL, input_tokens=10, capped=True)
        with pytest.raises(SpendExhausted) as refused:
            await scope.reserve(model=_MODEL, input_tokens=10_000_000, capped=True)
        await scope.settle(first, input_tokens=10, output_tokens=10, calls=1)
        await scope.close()
        return refused.value

    assert asyncio.run(run()) is refusal
    assert scope.refusal is refusal
    each = cost_micros(PRICES[_MODEL], input_tokens=10, output_tokens=10)
    assert events == [("reserve", whole), ("parts", 1), ("settle", each)]


def test_a_closed_answer_charges_open_calls_in_full_and_refuses_later_ones():
    events: list = []
    scope = _answer_scope(_Ledger(events))

    async def run():
        hold = await scope.reserve(model=_MODEL, input_tokens=10, capped=True)
        await scope.close()
        await scope.close()
        with pytest.raises(ProblemError) as late:
            await scope.reserve(model=_MODEL, input_tokens=10, capped=True)
        return hold, late.value

    hold, late = asyncio.run(run())
    drawn = hold.reservation.amount_micros  # type: ignore[attr-defined]
    assert [e for e in events if e[0] == "settle"] == [("settle", drawn)]
    assert late.code == "model_unavailable"


class _RefusingSettlements(_Ledger):
    """A ledger double whose store refuses the first `refusals` settlements."""

    def __init__(self, events: list, *, refusals: int) -> None:
        super().__init__(events)
        self.refusals = refusals

    def settle(
        self,
        reservation: Reservation,
        actual_cost_micros: int,
        *,
        release: bool = True,
        **_: object,
    ) -> Settled:
        super().settle(reservation, actual_cost_micros, release=release)
        self.refusals -= 1
        return Settled.WRITTEN if self.refusals < 0 else Settled.REFUSED


def _drive_clock(monkeypatch, *, parked_after: int | None = None) -> list[float]:
    """Drive `spend`'s clock by its sleeps, with no real sleep, and return the waits it
    slept. With `parked_after`, every sleep past that many never ends."""
    clock = [0.0]
    slept: list[float] = []
    yield_once = asyncio.sleep

    async def sleep(seconds: float) -> None:
        slept.append(seconds)
        clock[0] += seconds
        if parked_after is not None and len(slept) > parked_after:
            await asyncio.get_running_loop().create_future()
        await yield_once(0)

    monkeypatch.setattr(spend_module, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(spend_module.asyncio, "sleep", sleep)
    return slept


@pytest.mark.parametrize(
    ("refusals", "waits", "logged"),
    [(2, [1, 2], []), (99, [1, 2, 4, 8, 16, 29], ["ERROR"])],
    ids=["lands", "never-lands"],
)
def test_a_refused_settlement_is_retried_with_a_backoff_and_logged_when_it_never_lands(
    monkeypatch, caplog, refusals, waits, logged
):
    """On a driven clock, waits of 1, 2, 4, 8 and 16 s leave 29 s of the 60 s window, and the
    last retry waits those 29 s, so it falls at the window's end."""
    slept = _drive_clock(monkeypatch)
    events: list = []
    scope = _answer_scope(_RefusingSettlements(events, refusals=refusals))

    async def run():
        hold = await scope.reserve(model=_MODEL, input_tokens=10, capped=True)
        await scope.settle(hold, input_tokens=10, output_tokens=10, calls=1)
        await scope.close()
        loop = asyncio.get_running_loop()
        await asyncio.gather(*(task for task in spend_module._RELEASING if task.get_loop() is loop))

    with caplog.at_level("ERROR"):
        asyncio.run(run())
    each = cost_micros(PRICES[_MODEL], input_tokens=10, output_tokens=10)
    assert slept == waits
    # The first attempt at the close, then one retry after each wait.
    assert [event for event in events if event[0] == "settle"] == [("settle", each)] * (
        len(waits) + 1
    )
    assert scope.skipped_settles == 1
    assert [record.levelname for record in caplog.records] == logged
    assert [record.getMessage() for record in caplog.records] == [
        "the store refused a settlement for 60 s, so the ledger does not record it"
    ] * len(logged)
    assert [getattr(record, "spend_unrecorded_micros", None) for record in caplog.records] == [
        each
    ] * len(logged)


class _BlockingFirstSettle(_Ledger):
    """A ledger double that holds its first settlement in its thread until `release` is set."""

    def __init__(self, events: list) -> None:
        super().__init__(events)
        self.entered = threading.Event()
        self.release = threading.Event()

    def settle(
        self,
        reservation: Reservation,
        actual_cost_micros: int,
        *,
        release: bool = True,
        **_: object,
    ) -> Settled:
        if not self.releases:
            self.entered.set()
            assert self.release.wait(10)
        super().settle(reservation, actual_cost_micros, release=release)
        return Settled.WRITTEN


def test_a_close_cancelled_in_its_first_settle_logs_each_settlement_it_leaves(caplog):
    """A shutdown cancels the answer's close while its first settlement runs in its thread:
    that one may still commit, and the second never starts, so each is logged once with
    what the ledger may not record, and the close ends."""
    events: list = []
    ledger = _BlockingFirstSettle(events)
    scope = _answer_scope(ledger)
    each = cost_micros(PRICES[_MODEL], input_tokens=10, output_tokens=10)

    async def run():
        first = await scope.reserve(model=_MODEL, input_tokens=10, capped=True)
        large = await scope.reserve(model=_MODEL, input_tokens=10_000_000, capped=True)
        await scope.settle(first, input_tokens=10, output_tokens=10, calls=1)
        await scope.settle(large, input_tokens=10, output_tokens=10, calls=1)
        closing = asyncio.ensure_future(scope.close())
        try:
            assert await asyncio.to_thread(ledger.entered.wait, 10)
            # As `asyncio.run` cancels the tasks left at shutdown.
            loop = asyncio.get_running_loop()
            for task in [t for t in spend_module._RELEASING if t.get_loop() is loop]:
                task.cancel()
            await closing
        finally:
            ledger.release.set()

    with caplog.at_level("ERROR"):
        asyncio.run(run())
    reserved = [amount for kind, amount in events if kind == "reserve"]
    cancelled = [r for r in caplog.records if getattr(r, "spend_event", None)]
    assert [
        (
            r.levelname,
            r.spend_event,
            r.spend_unrecorded_micros,
            r.spend_reserved_micros,
            r.spend_maybe_recorded,
        )
        for r in cancelled
    ] == [
        ("ERROR", "settlement_cancelled", 2 * each, reserved[0], True),
        ("ERROR", "settlement_cancelled", 0, reserved[1], False),
    ]
    # The second settlement never started.
    assert [event for event in events if event[0] == "settle"] == [("settle", 2 * each)]


class _BlockingThirdSettle(_RefusingSettlements):
    """A ledger double that refuses every settlement and holds its third in its thread until
    `release` is set."""

    def __init__(self, events: list) -> None:
        super().__init__(events, refusals=99)
        self.entered = threading.Event()
        self.release = threading.Event()

    def settle(
        self,
        reservation: Reservation,
        actual_cost_micros: int,
        *,
        release: bool = True,
        **_: object,
    ) -> Settled:
        if len(self.releases) == 2:
            self.entered.set()
            assert self.release.wait(10)
        return super().settle(reservation, actual_cost_micros, release=release)


@pytest.mark.parametrize(
    ("cancelled_in", "maybe_recorded"),
    [("wait", False), ("settle", True)],
    ids=["during-the-wait", "during-the-settle"],
)
def test_a_cancelled_settlement_retry_logs_what_the_ledger_does_not_record(
    monkeypatch, caplog, cancelled_in, maybe_recorded
):
    """A shutdown cancels the retries in their third wait, or while their third settle runs in
    its thread: the task logs the unrecorded amount and the rows it was to settle, and ends
    cancelled. A settle cancelled in flight may still commit, so it may be recorded."""
    yield_once = asyncio.sleep
    slept = _drive_clock(monkeypatch, parked_after=2 if cancelled_in == "wait" else None)
    events: list = []
    ledger = _BlockingThirdSettle(events)
    reservation = Reservation(
        share=Share.ANONYMOUS,
        day=date(2026, 12, 14),
        hour=12,
        amount_micros=40_000,
        slots=(("tier:anonymous", 12, 7), ("tier:total", None, 7)),
    )

    async def run():
        retrying = asyncio.ensure_future(
            spend_module._retry_settlement(ledger, reservation, 25_000, maybe_written=False)
        )
        while len(slept) < 3 if cancelled_in == "wait" else not ledger.entered.is_set():
            await yield_once(0)
        retrying.cancel()
        try:
            with pytest.raises(asyncio.CancelledError):
                await retrying
        finally:
            # The settle's thread ends before the loop shuts its executor down.
            ledger.release.set()

    with caplog.at_level("ERROR"):
        asyncio.run(run())
    assert slept == [1, 2, 4]
    (record,) = caplog.records
    assert record.levelname == "ERROR"
    assert (
        record.spend_event,
        record.spend_unrecorded_micros,
        record.spend_reserved_micros,
        record.spend_share,
        record.spend_day,
        record.spend_hour,
        record.spend_slots,
        record.spend_maybe_recorded,
    ) == (
        "settlement_retry_cancelled",
        25_000,
        40_000,
        "anonymous",
        "2026-12-14",
        12,
        [["tier:anonymous", 12, 7], ["tier:total", None, 7]],
        maybe_recorded,
    )


def test_a_reservation_written_after_the_answer_closed_is_settled_to_nothing_and_refused():
    """The answer closes while its first reservation is being written: the reservation is
    settled to nothing as soon as it lands, and the call is refused."""
    events: list = []
    scope = _answer_scope(_Ledger(events, delay_s=0.2))

    async def run():
        reserving = asyncio.ensure_future(scope.reserve(model=_MODEL, input_tokens=10, capped=True))
        await asyncio.sleep(0.05)
        await scope.close()
        with pytest.raises(ProblemError) as refused:
            await reserving
        return refused.value

    refused = asyncio.run(run())
    assert (refused.code, refused.detail) == ("model_unavailable", "the answer has ended")
    assert events == [
        ("reserve", answer_reserve_micros(search_config.settings(), parts=1)),
        ("parts", 1),
        ("settle", 0),
    ]


class _SettleOutcomes(_Ledger):
    """A ledger double whose settlements end as `outcomes`, then as written."""

    def __init__(self, events: list, *outcomes: Settled) -> None:
        super().__init__(events)
        self.outcomes = list(outcomes)

    def settle(
        self,
        reservation: Reservation,
        actual_cost_micros: int,
        *,
        release: bool = True,
        **_: object,
    ) -> Settled:
        super().settle(reservation, actual_cost_micros, release=release)
        return self.outcomes.pop(0) if self.outcomes else Settled.WRITTEN


def _settled_once(scope: RequestSpend, *, answer: bool) -> None:
    async def run():
        hold = await scope.reserve(model=_MODEL, input_tokens=10, capped=True)
        await scope.settle(hold, input_tokens=10, output_tokens=10, calls=1)
        if answer:
            await scope.close()
        loop = asyncio.get_running_loop()
        await asyncio.gather(*(task for task in spend_module._RELEASING if task.get_loop() is loop))

    asyncio.run(run())


@pytest.mark.parametrize(
    ("outcomes", "settles"),
    [
        ((Settled.AMBIGUOUS,), 2),
        ((Settled.AMBIGUOUS, Settled.REFUSED), 3),
        ((Settled.AMBIGUOUS, Settled.AMBIGUOUS), 2),
    ],
    ids=["retried-once-written", "retried-past-a-refusal", "stops-at-the-second-ambiguous"],
)
def test_an_ambiguous_answer_settlement_is_retried_and_recorded_at_most_twice(
    monkeypatch, caplog, outcomes, settles
):
    monkeypatch.setattr(spend_module, "SETTLE_RETRY_FIRST_S", 0.01)
    events: list = []
    ledger = _SettleOutcomes(events, *outcomes)
    scope = _answer_scope(ledger)
    with caplog.at_level("WARNING"):
        _settled_once(scope, answer=True)
    each = cost_micros(PRICES[_MODEL], input_tokens=10, output_tokens=10)
    assert [event for event in events if event[0] == "settle"] == [("settle", each)] * settles
    # Only the first attempt releases; every retry after it adds the cost alone.
    assert ledger.releases == [True] + [False] * (settles - 1)
    ambiguous = [record for record in caplog.records if hasattr(record, "spend_ambiguous_micros")]
    assert [(record.levelname, record.spend_ambiguous_micros) for record in ambiguous] == [
        ("WARNING", each)
    ] * outcomes.count(Settled.AMBIGUOUS)


@pytest.mark.parametrize("outcome", [Settled.AMBIGUOUS, Settled.REFUSED])
def test_an_unconfirmed_service_refund_is_not_retried_so_the_call_stays_charged(
    monkeypatch, caplog, outcome
):
    monkeypatch.setattr(spend_module, "SETTLE_RETRY_FIRST_S", 0.01)
    events: list = []
    scope = RequestSpend(ledger=_SettleOutcomes(events, outcome), caller=_CALLER)
    with caplog.at_level("WARNING"):
        _settled_once(scope, answer=False)
    each = cost_micros(PRICES[_MODEL], input_tokens=10, output_tokens=10)
    assert [event for event in events if event[0] == "settle"] == [("settle", each)]
    (record,) = [record for record in caplog.records if hasattr(record, "spend_unrefunded_micros")]
    assert (record.levelname, record.spend_unrefunded_micros, record.spend_outcome) == (
        "WARNING",
        scope.reserved_micros - each,
        outcome.value,
    )


class _FailingStore:
    """A `DatasetStore` double whose transactions fail at a statement or at their commit."""

    def __init__(self, *, at: str) -> None:
        self.at = at

    @contextlib.contextmanager
    def transaction(self, *, deadline: float | None = None):
        tx = SimpleNamespace(fetch_one=lambda *_: None, fetch_all=self._fetch_all)
        yield tx
        if self.at == "commit":
            raise ConnectionResetError("the connection dropped while the commit was sent")

    def _fetch_all(self, *_: object) -> list:
        if self.at == "statement":
            raise ConnectionResetError("the connection dropped before the commit")
        return []


@pytest.mark.parametrize(
    ("at", "outcome"), [("statement", Settled.REFUSED), ("commit", Settled.AMBIGUOUS)]
)
def test_a_settlement_failing_at_its_commit_is_ambiguous_and_one_failing_before_is_refused(
    at, outcome
):
    ledger = SpendLedger(store=_FailingStore(at=at), settings=SpendSettings())  # type: ignore[arg-type]
    reservation = Reservation(
        share=Share.OTHER,
        day=date(2026, 12, 14),
        hour=None,
        amount_micros=10,
        slots=(("tier:other", None, 1),),
    )
    assert ledger.settle(reservation, 5) is outcome


@pytest.mark.parametrize("stage", ["query_read", "bind", "stated_words"])
def test_each_stage_call_sends_and_reserves_its_stage_cap(monkeypatch, stage):
    events: list = []
    gemini = _Gemini(events)
    scope = RequestSpend(ledger=_Ledger(events), caller=_CALLER)
    _ask(for_stage(_llm(monkeypatch, gemini), stage), scope)  # type: ignore[arg-type]
    cap = STAGE_OUTPUT_TOKENS[stage]
    assert gemini.configs[0].max_output_tokens == cap
    hold_input = scope.reserved_micros - cost_micros(
        PRICES[_MODEL], input_tokens=0, output_tokens=cap
    )
    assert 0 < hold_input < cost_micros(PRICES[_MODEL], input_tokens=10_000, output_tokens=0)


def test_parts_the_read_finds_past_those_asked_are_reserved_once_after_the_read(caplog):
    """A question admitted for one part reads six: the next call reserves the five more parts'
    primary route in one ledger reservation, and later calls draw from it."""
    events: list = []
    scope = _answer_scope(_Ledger(events))

    async def run():
        await scope.reserve(model=_MODEL, input_tokens=10, capped=True)
        scope.found_parts(6)
        for _ in range(3):
            await scope.reserve(model=_MODEL, input_tokens=10, capped=True)
        await scope.close()

    with caplog.at_level("WARNING"):
        asyncio.run(run())
    one, six = (answer_reserve_micros(search_config.settings(), parts=n) for n in (1, 6))
    assert [event for event in events if event[0] == "reserve"] == [
        ("reserve", one),
        ("reserve", six - one),
    ]
    assert [getattr(record, "spend_found_parts", None) for record in caplog.records] == [6]


class _RefusesTopUps(_Ledger):
    """A `_Ledger` that grants the answer's first reservation and refuses every one after
    with `top_up_refusal`."""

    def __init__(self, events: list, *, top_up_refusal: Exception) -> None:
        super().__init__(events)
        self.top_up_refusal = top_up_refusal
        self.refused = 0

    def reserve(
        self,
        caller: V2Caller,
        max_cost_micros: int,
        *,
        parts: int = 0,
        spent: bool = False,
        **_: object,
    ) -> Reservation:
        if any(event[0] == "reserve" for event in self.events):
            self.refused += 1
            raise self.top_up_refusal
        return super().reserve(caller, max_cost_micros, parts=parts, spent=spent)


def test_after_a_refused_top_up_no_later_call_of_the_answer_is_sent(monkeypatch):
    """The answer's top-up is refused; its next call raises that refusal before it draws,
    writes or sends, and the answer's reservation still settles at close."""
    refusal = SpendExhausted(
        share=Share.OTHER, hourly=False, window=Window(limit=1, used=1, reset_seconds=60)
    )
    ledger_events: list = []
    sent: list = []
    ledger = _RefusesTopUps(ledger_events, top_up_refusal=refusal)
    scope = _answer_scope(ledger)
    whole = answer_reserve_micros(search_config.settings(), parts=1)

    async def run():
        held = await scope.reserve(model=_MODEL, input_tokens=10, capped=True)
        with pytest.raises(SpendExhausted) as topped:
            await scope.reserve(model=_MODEL, input_tokens=10 * whole, capped=True)
        assert topped.value is refusal
        with spending(scope), pytest.raises(SpendExhausted) as later:
            await _llm(monkeypatch, _Gemini(sent)).generate_structured(
                prompt="p", system="s", schema=_Answer
            )
        assert later.value is refusal
        await scope.settle(held, input_tokens=10, output_tokens=10, calls=1)
        await scope.close()

    asyncio.run(run())
    # The later call wrote nothing: the one refused write is the top-up's.
    assert (sent, ledger.refused) == ([], 1)
    each = cost_micros(PRICES[_MODEL], input_tokens=10, output_tokens=10)
    assert [event for event in ledger_events if event[0] in ("reserve", "settle")] == [
        ("reserve", whole),
        ("settle", each),
    ]
