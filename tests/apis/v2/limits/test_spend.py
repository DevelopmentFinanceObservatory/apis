"""The spend seam of `LLM._fetch_text` under a `/v2` spend scope (`dfo_apis.v2.limits.spend`),
over a provider double and a ledger double."""

from __future__ import annotations

import asyncio
from datetime import date
from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from dfo_apis.search.runtime.clients.llm import LLM
from dfo_apis.search.runtime.errors import LLMInfraError
from dfo_apis.v2.callers import Tier, V2Caller
from dfo_apis.v2.limits.ledger import Reservation, Share, SpendExhausted, Window
from dfo_apis.v2.limits.prices import PRICES, cost_micros
from dfo_apis.v2.limits.spend import RequestSpend, spending

_MODEL = "gemini-3.5-flash-lite"
_CALLER = V2Caller(tier=Tier.SIGNED_IN, key="user:" + "b" * 32)


class _Answer(BaseModel):
    value: str


class _Ledger:
    """A `SpendLedger` double: records reservations and settlements in one event list."""

    def __init__(self, events: list, *, refusal: Exception | None = None) -> None:
        self.events = events
        self.refusal = refusal

    def reserve(self, caller: V2Caller, max_cost_micros: int) -> Reservation:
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

    def __init__(self, events: list, *, finish: str = "STOP", error: Exception | None = None):
        self.events = events
        self.finish = finish
        self.error = error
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
            ),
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

    price = PRICES[_MODEL]
    actual = cost_micros(price, input_tokens=100, output_tokens=20 + 30)
    assert [name for name, _ in events] == ["reserve", "send", "settle"]
    assert events[2] == ("settle", actual)
    assert gemini.configs[0].max_output_tokens == price.max_output_tokens
    assert (scope.spent_micros, scope.open_micros) == (actual, 0)
    assert scope.reserved_micros == events[0][1] > actual


@pytest.mark.parametrize(
    ("finish", "error"), [("MAX_TOKENS", None), ("STOP", RuntimeError("connection reset"))]
)
def test_a_cut_answer_or_a_failure_after_sending_keeps_the_reservation(monkeypatch, finish, error):
    events: list = []
    scope = RequestSpend(ledger=_Ledger(events), caller=_CALLER)
    with pytest.raises(LLMInfraError):
        _ask(_llm(monkeypatch, _Gemini(events, finish=finish, error=error)), scope)

    assert [name for name, _ in events] == ["reserve", "send"]
    assert scope.open_micros == scope.reserved_micros > 0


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
