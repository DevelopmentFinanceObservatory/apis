"""The spend seam of `LLM._fetch_text` under a `/v2` spend scope (`dfo_apis.v2.limits.spend`),
over a provider double and a ledger double, and the process's live ledger."""

from __future__ import annotations

import asyncio
import dataclasses
import time
from datetime import date
from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from dfo_apis.search.runtime.clients.llm import LLM, generate_structured_async
from dfo_apis.search.runtime.clients.llm_clients import LLMMemo
from dfo_apis.search.runtime.errors import LLMInfraError
from dfo_apis.stores.database import provider
from dfo_apis.v2.callers import Tier, V2Caller
from dfo_apis.v2.limits import spend as spend_module
from dfo_apis.v2.limits.ledger import Reservation, Share, SpendExhausted, Window
from dfo_apis.v2.limits.prices import (
    PRICES,
    UnpricedModel,
    check_priced,
    cost_micros,
)
from dfo_apis.v2.limits.spend import RequestSpend, close_live_ledger, live_ledger, spending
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

    def reserve(self, caller: V2Caller, max_cost_micros: int) -> Reservation:
        time.sleep(self.delay_s)
        if self.refusal is not None:
            raise self.refusal
        self.events.append(("reserve", max_cost_micros))
        return Reservation(
            share=Share.OTHER, day=date(2026, 12, 14), hour=None, amount_micros=max_cost_micros
        )

    def settle(self, reservation: Reservation, actual_cost_micros: int) -> None:
        self.events.append(("settle", actual_cost_micros))


class _Gemini:
    """A provider double for `client.aio.models.generate_content`."""

    def __init__(
        self,
        events: list,
        *,
        finish: str = "STOP",
        error: Exception | None = None,
        usage: bool = True,
    ):
        self.events = events
        self.finish = finish
        self.error = error
        self.usage = usage
        self.configs: list = []
        self.aio = SimpleNamespace(models=self)

    async def generate_content(self, *, model: str, contents: str, config):
        self.events.append(("send", model))
        self.configs.append(config)
        if self.error is not None:
            raise self.error
        return SimpleNamespace(
            text='{"value": "x"}',
            model_version=None,
            candidates=[SimpleNamespace(finish_reason=SimpleNamespace(name=self.finish))],
            usage_metadata=SimpleNamespace(
                prompt_token_count=100,
                candidates_token_count=20,
                thoughts_token_count=30,
                cached_content_token_count=0,
            )
            if self.usage
            else None,
        )


def _llm(monkeypatch: pytest.MonkeyPatch, gemini: _Gemini) -> LLM:
    llm = LLM(model=_MODEL, api_key="test")
    monkeypatch.setattr(llm, "_client", lambda: gemini)
    return llm


def _ask(llm: LLM, scope: RequestSpend | None):
    async def run():
        if scope is None:
            return await llm.generate_structured(prompt="p", system="s", schema=_Answer)
        with spending(scope):
            return await llm.generate_structured(prompt="p", system="s", schema=_Answer)

    return asyncio.run(run())


def test_a_request_without_a_scope_sends_no_output_cap(monkeypatch):
    events: list = []
    gemini = _Gemini(events)
    answer, usage = _ask(_llm(monkeypatch, gemini), None)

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
    ("finish", "error", "usage"),
    [
        ("MAX_TOKENS", None, True),
        ("STOP", RuntimeError("connection reset"), True),
        ("STOP", None, False),
    ],
)
def test_a_cut_answer_a_failure_after_sending_or_missing_usage_keeps_the_reservation(
    monkeypatch, finish, error, usage
):
    events: list = []
    scope = RequestSpend(ledger=_Ledger(events), caller=_CALLER)
    gemini = _Gemini(events, finish=finish, error=error, usage=usage)
    if error is None and usage is False:
        _ask(_llm(monkeypatch, gemini), scope)
    else:
        with pytest.raises(LLMInfraError):
            _ask(_llm(monkeypatch, gemini), scope)

    assert [name for name, _ in events] == ["reserve", "send"]
    assert scope.open_micros == scope.reserved_micros > 0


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
