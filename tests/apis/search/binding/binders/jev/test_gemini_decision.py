"""The house move's questions asked of the decision model on the Gemini route, over an
injected HTTP transport that makes no network call."""

from __future__ import annotations

import asyncio
import contextvars
import json
import time
from datetime import date
from typing import cast

import httpx
import pytest

from dfo_apis.search.binding.binders.gemini import decision as gemini_decision
from dfo_apis.search.binding.binders.gemini.decision import DecisionFailure, decide
from dfo_apis.search.binding.binders.jev.request import move_questions
from dfo_apis.search.runtime.budgets import deadline as deadline_module
from dfo_apis.search.runtime.clients.spend import NoSpendScope
from dfo_apis.v2.callers import Tier, V2Caller
from dfo_apis.v2.limits.ledger import Reservation, Share, SpendExhausted, SpendLedger, Window
from dfo_apis.v2.limits.prices import PRICES, cost_micros
from dfo_apis.v2.limits.spend import RequestSpend, spending

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_CONTEXT = {
    "house_table": "'Financial flow disbursements, OECD DAC2a'",
    "house_reading": "aid type 'official development assistance'",
}
_STATE = {"variable_phrase": "aid", "query": "aid to Kenya by sector"}
_QUESTIONS = move_questions(
    (("crsPurpose", "sector"), ("crsTypeOfFlow", "flow")), field="query", context=_CONTEXT
)


def _install(
    monkeypatch: pytest.MonkeyPatch, handler, *, reached: bool = True
) -> list[httpx.Request]:
    """Serve `handler` and record each request. A `reached` request reports through httpx's
    ``trace`` extension that its headers began to go out, as the network transport does."""
    sent: list[httpx.Request] = []

    async def recording(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        if reached and (trace := request.extensions.get("trace")) is not None:
            await trace("http11.send_request_headers.started", {})
        response = handler(request)
        return await response if asyncio.iscoroutine(response) else response

    real = httpx.AsyncClient

    def client(**kwargs) -> httpx.AsyncClient:
        return real(transport=httpx.MockTransport(recording), **kwargs)

    monkeypatch.setattr(gemini_decision.httpx, "AsyncClient", client)
    monkeypatch.setattr(gemini_decision, "_CLIENTS", gemini_decision.LoopLocal())
    return sent


def _answers(answers: dict[str, float], tokens: int = 2000) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "answers": {
                qid: {"type": "noul", "noul": p, "confidence": max(p, 1 - p)}
                for qid, p in answers.items()
            },
            "usage": {"total_input_tokens": tokens, "total_output_tokens": 0},
        },
    )


def _decide(search_settings):
    settings = search_settings(move_decision_model="gemini-decision-1")
    return asyncio.run(decide(_STATE, _QUESTIONS, settings=settings))


def test_a_call_outside_every_spend_scope_raises_before_it_is_sent(
    monkeypatch: pytest.MonkeyPatch, search_settings
) -> None:
    sent = _install(monkeypatch, lambda _request: _answers(_ALL))
    with pytest.raises(NoSpendScope):
        contextvars.Context().run(_decide, search_settings)
    assert sent == []


def test_the_request_asks_each_noul_over_one_shared_input(
    monkeypatch: pytest.MonkeyPatch, search_settings
) -> None:
    """One shared input holds the state as JSON, and each ``split|P`` and ``narrow|P``
    question goes out under an id the API accepts, worded as the Jev request words it."""
    sent = _install(monkeypatch, lambda _request: httpx.Response(500))

    with pytest.raises(DecisionFailure, match="HTTPStatusError"):
        _decide(search_settings)

    (call,) = sent
    body = json.loads(call.content)
    assert body["model"] == "models/gemini-decision-1"
    assert json.loads(body["input"]) == _STATE
    assert sorted(body["questions"]) == sorted(qid.replace("|", "-") for qid in _QUESTIONS)
    assert body["questions"]["split-crsPurpose"] == {
        "type": "noul",
        "instructions": _QUESTIONS["split|crsPurpose"]["instructions"],
        "criteria": {
            "true_description": _QUESTIONS["split|crsPurpose"]["criteria"]["true"],
            "false_description": _QUESTIONS["split|crsPurpose"]["criteria"]["false"],
        },
    }


def test_the_answers_come_back_under_their_own_question_ids(
    monkeypatch: pytest.MonkeyPatch, search_settings
) -> None:
    """Each answer comes back under its ``split|P`` or ``narrow|P`` id, with the input
    tokens the API billed and their list cost at $0.10 a million."""
    answers = {
        "split-crsPurpose": 0.9,
        "narrow-crsPurpose": 0.1,
        "split-crsTypeOfFlow": 0.2,
        "narrow-crsTypeOfFlow": 0.3,
    }
    sent = _install(monkeypatch, lambda _request: _answers(answers))

    result = _decide(search_settings)

    assert result.nouls == {qid.replace("-", "|", 1): p for qid, p in answers.items()}
    assert result.input_tokens == 2000
    assert result.cost_usd == pytest.approx(0.0002)
    (request,) = sent
    assert str(request.url) == gemini_decision.DECISIONS_URL


@pytest.mark.parametrize(
    ("response", "error"),
    [
        pytest.param(httpx.Response(429, json={}), "HTTPStatusError", id="an-error-status"),
        pytest.param(
            _answers({"split-crsPurpose": 0.5}), "ValueError", id="an-unanswered-question"
        ),
        pytest.param(
            httpx.Response(
                200,
                json={
                    "answers": {
                        qid.replace("|", "-"): {"noul": None if qid == "split|crsPurpose" else 0.1}
                        for qid in _QUESTIONS
                    }
                },
            ),
            "ValueError",
            id="a-null-noul",
        ),
        pytest.param(
            httpx.Response(200, json={"answers": [{"noul": 0.1}]}),
            "ValueError",
            id="answers-as-a-list",
        ),
        pytest.param(httpx.Response(200, json=[0.1, 0.2]), "ValueError", id="a-list-reply"),
    ],
)
def test_a_call_that_does_not_answer_every_question_raises(
    monkeypatch: pytest.MonkeyPatch,
    search_settings,
    response: httpx.Response,
    error: str,
) -> None:
    """An error status or a reply missing a question raises a `DecisionFailure` naming the
    error behind it, so the part answers nothing to the move questions
    (`phase_rank_bind._judge_move`)."""
    _install(monkeypatch, lambda _request: response)

    with pytest.raises(DecisionFailure) as raised:
        _decide(search_settings)

    assert raised.value.error == error


def test_a_call_over_its_ceiling_raises_a_timeout(
    monkeypatch: pytest.MonkeyPatch, search_settings
) -> None:
    """One ceiling bounds the whole call, so a reply that trickles in under httpx's
    per-phase timeout but past `CEILING_S` in all fails on a `TimeoutError`."""

    async def slow(_request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0.2)
        return _answers(dict.fromkeys((qid.replace("|", "-") for qid in _QUESTIONS), 0.1))

    _install(monkeypatch, slow)
    monkeypatch.setattr(gemini_decision, "CEILING_S", 0.05)

    with pytest.raises(DecisionFailure) as raised:
        _decide(search_settings)

    assert raised.value.error == "TimeoutError"


@pytest.mark.parametrize(
    ("left", "error", "requests"),
    [
        pytest.param(0.05, "TimeoutError", 1, id="the-deadline-inside-the-ceiling"),
        pytest.param(-1.0, "deadline", 0, id="the-deadline-passed"),
    ],
)
def test_a_call_ends_at_the_caller_s_deadline(
    monkeypatch: pytest.MonkeyPatch, search_settings, left: float, error: str, requests: int
) -> None:
    """The caller's deadline bounds the call where it comes before `CEILING_S`: a reply
    slower than the time left fails on a `TimeoutError` though the ceiling has not passed,
    and with less than `deadline.MIN_CALL_S` left no request goes out at all."""

    async def slow(_request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0.2)
        return _answers(dict.fromkeys((qid.replace("|", "-") for qid in _QUESTIONS), 0.1))

    sent = _install(monkeypatch, slow)
    monkeypatch.setattr(deadline_module, "MIN_CALL_S", 0.01)
    settings = search_settings(move_decision_model="gemini-decision-1")

    async def ask() -> None:
        await decide(_STATE, _QUESTIONS, settings=settings, deadline=time.monotonic() + left)

    with pytest.raises(DecisionFailure) as raised:
        asyncio.run(ask())

    assert (raised.value.error, len(sent)) == (error, requests)


@pytest.mark.parametrize(
    "usage",
    [
        pytest.param({"usage": None}, id="null-usage"),
        pytest.param({}, id="no-usage"),
        pytest.param({"usage": {"total_output_tokens": 0}}, id="usage-without-input-tokens"),
    ],
)
def test_a_reply_stating_no_input_tokens_counts_none(
    monkeypatch: pytest.MonkeyPatch, search_settings, usage: dict
) -> None:
    """A reply that states no ``total_input_tokens`` answers every question and reads its
    tokens and cost as None, so the part counts the call under ``uncounted_calls``
    (`phase_rank_bind._MoveJudgement.usage`)."""
    answers = {qid.replace("|", "-"): {"noul": 0.1} for qid in _QUESTIONS}
    _install(monkeypatch, lambda _request: httpx.Response(200, json={"answers": answers, **usage}))

    result = _decide(search_settings)

    assert result.nouls == dict.fromkeys(_QUESTIONS, 0.1)
    assert result.input_tokens is None
    assert result.cost_usd is None


def test_each_call_sends_the_key_its_settings_hold(
    monkeypatch: pytest.MonkeyPatch, search_settings
) -> None:
    """The loop's one client sends each request with the key the call's settings hold, so
    a key rotated after the first call reaches the next."""
    sent = _install(
        monkeypatch,
        lambda _request: _answers(
            dict.fromkeys((qid.replace("|", "-") for qid in _QUESTIONS), 0.1)
        ),
    )
    first = search_settings(move_decision_model="gemini-decision-1", gemini_api_key="key-one")
    second = search_settings(move_decision_model="gemini-decision-1", gemini_api_key="key-two")

    async def ask_twice() -> None:
        await decide(_STATE, _QUESTIONS, settings=first)
        await decide(_STATE, _QUESTIONS, settings=second)

    asyncio.run(ask_twice())

    assert [request.headers["x-goog-api-key"] for request in sent] == ["key-one", "key-two"]


class _SpendLedger:
    """A `SpendLedger` double: records reservations and settlements, or refuses."""

    def __init__(self, events: list, *, refusal: Exception | None = None) -> None:
        self.events = events
        self.refusal = refusal

    def reserve(
        self,
        caller: V2Caller,
        max_cost_micros: int,
        *,
        parts: int = 0,
        spent: bool = False,
        **_: object,
    ) -> Reservation:
        if self.refusal is not None:
            raise self.refusal
        self.events.append(("reserve", max_cost_micros))
        return Reservation(
            share=Share.OTHER, day=date(2026, 12, 14), hour=None, amount_micros=max_cost_micros
        )

    def settle(self, reservation: Reservation, actual_cost_micros: int, **_: object) -> None:
        self.events.append(("settle", actual_cost_micros))


def _scope(events: list, *, refusal: Exception | None = None) -> RequestSpend:
    return RequestSpend(
        ledger=cast(SpendLedger, _SpendLedger(events, refusal=refusal)),
        caller=V2Caller(tier=Tier.SIGNED_IN, key="user:" + "b" * 32),
    )


def _decide_spending(search_settings, scope: RequestSpend, **kwargs):
    settings = search_settings(move_decision_model="gemini-decision-1")

    async def run():
        with spending(scope):
            return await decide(_STATE, _QUESTIONS, settings=settings, **kwargs)

    return asyncio.run(run())


_ALL = dict.fromkeys((qid.replace("|", "-") for qid in _QUESTIONS), 0.1)


def test_a_scoped_call_reserves_its_input_bound_before_sending_and_settles_to_its_bill(
    monkeypatch: pytest.MonkeyPatch, search_settings
) -> None:
    """The reservation prices the request body's length as input and no output, since the
    API bills none, and settles to the input tokens the reply bills."""
    events: list = []

    def answer(request: httpx.Request) -> httpx.Response:
        events.append(("send", len(request.content)))
        return _answers(_ALL, tokens=300)

    _install(monkeypatch, answer)
    _decide_spending(search_settings, scope := _scope(events))

    price = PRICES["gemini-decision-1"]
    assert [name for name, _ in events] == ["reserve", "send", "settle"]
    assert events[0][1] >= cost_micros(price, input_tokens=events[1][1], output_tokens=0)
    assert events[2] == ("settle", cost_micros(price, input_tokens=300, output_tokens=0))
    assert (scope.spent_micros, scope.open_micros) == (events[2][1], 0)


@pytest.mark.parametrize(
    ("response", "provider_failed"),
    [
        pytest.param(httpx.Response(500), True, id="an-error-status"),
        pytest.param(httpx.Response(504), True, id="the-providers-own-timeout"),
        pytest.param(httpx.Response(400), False, id="a-refused-request"),
        pytest.param(httpx.Response(200, json={"answers": {}}), False, id="an-unanswered-reply"),
        pytest.param(
            httpx.Response(200, json={"answers": {k: {"noul": v} for k, v in _ALL.items()}}),
            False,
            id="no-usage",
        ),
    ],
)
def test_a_sent_call_whose_bill_is_unknown_keeps_its_reservation(
    monkeypatch: pytest.MonkeyPatch,
    search_settings,
    response: httpx.Response,
    provider_failed: bool,
) -> None:
    events: list = []
    _install(monkeypatch, lambda _request: response)
    scope = _scope(events)
    try:
        _decide_spending(search_settings, scope)
    except DecisionFailure as failure:
        assert failure.sent

    assert [name for name, _ in events] == ["reserve"]
    assert scope.open_micros == scope.reserved_micros > 0
    assert scope.failed_micros == (scope.reserved_micros if provider_failed else 0)


@pytest.mark.parametrize(
    ("left", "provider_failed"), [(None, True), (0.05, False)], ids=["ceiling", "deadline"]
)
def test_only_a_timeout_of_the_whole_ceiling_is_the_providers(
    monkeypatch: pytest.MonkeyPatch, search_settings, left: float | None, provider_failed: bool
) -> None:
    async def never(_request: httpx.Request) -> httpx.Response:
        await asyncio.Event().wait()
        raise AssertionError

    _install(monkeypatch, never)
    monkeypatch.setattr(gemini_decision, "CEILING_S", 0.1)
    monkeypatch.setattr("dfo_apis.search.runtime.budgets.deadline.MIN_CALL_S", 0.0)
    scope = _scope([])
    with pytest.raises(DecisionFailure):
        _decide_spending(
            search_settings,
            scope,
            deadline=None if left is None else time.monotonic() + left,
        )
    assert scope.failed_micros == (scope.reserved_micros if provider_failed else 0)


def test_a_call_that_never_reaches_the_api_releases_its_reservation(
    monkeypatch: pytest.MonkeyPatch, search_settings
) -> None:
    events: list = []

    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    sent = _install(monkeypatch, refuse, reached=False)
    with pytest.raises(DecisionFailure) as raised:
        _decide_spending(search_settings, scope := _scope(events))

    assert len(sent) == 1
    assert not raised.value.sent
    assert events[1:] == [("settle", 0)]
    assert (scope.open_micros, scope.spent_micros) == (0, 0)


def test_a_refused_reservation_sends_nothing_and_is_recorded(
    monkeypatch: pytest.MonkeyPatch, search_settings
) -> None:
    events: list = []
    sent = _install(monkeypatch, lambda _request: _answers(_ALL))
    refusal = SpendExhausted(
        share=Share.OTHER, hourly=False, window=Window(limit=1, used=1, reset_seconds=60)
    )
    scope = _scope(events, refusal=refusal)
    with pytest.raises(SpendExhausted):
        _decide_spending(search_settings, scope)

    assert sent == []
    assert events == []
    assert scope.refusal is refusal
