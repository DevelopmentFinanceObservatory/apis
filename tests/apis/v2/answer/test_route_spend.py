"""Route 4 with the anonymous share, or an anonymous caller's part of it, spent, end to end:
the caller's tier from its headers (`callers.v2_caller`) reaches the ledger through the
request's spend scope, so an anonymous question is refused while a signed-in question and a
cache hit are answered."""

from __future__ import annotations

import asyncio
from datetime import date

import pytest
from pydantic import SecretStr

from dfo_apis.datasets.admission.principals import Grant, Principals
from dfo_apis.search.runtime.response_cache import ResponseCache
from dfo_apis.v2.answer.route import AnswerCallers, AnswerServices
from dfo_apis.v2.callers import V2Caller
from dfo_apis.v2.limits.ledger import (
    CallerSpendExhausted,
    Reservation,
    Share,
    SpendExhausted,
    Window,
)
from dfo_apis.v2.problems import ProblemError
from dfo_data_tools.platform.runtime.config import CallerSettings
from tests.apis.search.test_response_cache_e2e import QUERY_A, QUERY_B, PinnedReader
from tests.apis.v2.answer.conftest import RELEASE
from tests.apis.v2.answer.test_route import (
    PRINCIPAL_HEADER,
    PUBLISH,
    Definitions,
    Reply,
    SpendingLLM,
    _app,
    _cell,
    _drained,
    _pinned_date,
    call,
)

pytestmark = pytest.mark.usefixtures("_related_reads_inline")

_SIGNED_IN = {"x-dfo-caller-principal": "caller-secret", "x-dfo-caller": "user:" + "a" * 32}


class SpentAnonymousShare:
    """A `SpendLedger` double that refuses every anonymous caller's reservation with `refusal`
    and grants every other caller's."""

    def __init__(self, refusal: ProblemError) -> None:
        self.refusal = refusal
        self.granted: list[V2Caller] = []
        self.refused: list[V2Caller] = []

    def reserve(self, caller: V2Caller, max_cost_micros: int, **_: object) -> Reservation:
        if caller.anonymous:
            self.refused.append(caller)
            raise self.refusal
        self.granted.append(caller)
        return Reservation(
            share=Share.OTHER, day=date(2026, 12, 14), hour=None, amount_micros=max_cost_micros
        )

    def settle(self, reservation: Reservation, actual_cost_micros: int, **_: object) -> None:
        pass

    def take(self, caller: V2Caller, parts: int, **_: object) -> date:
        return date(2026, 12, 14)

    def give_back(self, caller: V2Caller, parts: int, *, day: date) -> None:
        pass


_SPENT = Window(limit=1, used=1, reset_seconds=60)


@pytest.mark.parametrize(
    ("refusal", "status", "code", "params"),
    [
        (
            SpendExhausted(share=Share.ANONYMOUS, hourly=False, window=_SPENT),
            503,
            "model_unavailable",
            None,
        ),
        (
            CallerSpendExhausted(reset_seconds=60, in_flight=False),
            429,
            "allowance_exhausted",
            {"allowance": "model_spend"},
        ),
    ],
    ids=["share", "caller"],
)
def test_spent_model_spend_refuses_anonymous_questions_that_need_the_model(
    refusal, status, code, params
):
    """A signed-in question is answered and stored in the response cache; the same question asked
    anonymously is a cache hit and is answered; another anonymous question needs the model
    and is refused, in JSON and in an event stream alike."""
    ledger = SpentAnonymousShare(refusal)
    cache = ResponseCache()
    services = AnswerServices(
        callers=AnswerCallers(
            principals=Principals(header=PRINCIPAL_HEADER, secrets=((PUBLISH, Grant.publish),)),
            caller=CallerSettings(caller_principal=SecretStr("caller-secret")),
        ),
        ledger=lambda: ledger,  # type: ignore[arg-type,return-value]
        definitions=Definitions,
        release_id=lambda: RELEASE,
    )
    llm = PinnedReader()
    app = _app(services, _cell(llm=SpendingLLM(llm), cache=cache))

    async def run() -> tuple[Reply, Reply, Reply, Reply]:
        signed_in = await call(app, {"question": QUERY_A}, headers=_SIGNED_IN)
        await _drained()
        hit = await call(app, {"question": QUERY_A})
        miss = await call(app, {"question": QUERY_B})
        streamed = await call(app, {"question": QUERY_B}, sse=True)
        await _drained()
        return signed_in, hit, miss, streamed

    with _pinned_date():
        signed_in, hit, miss, streamed = asyncio.run(run())
    assert signed_in.status == 200
    assert ledger.granted
    assert {caller.tier for caller in ledger.granted} == {"signed-in"}
    assert cache.stats().entries
    assert hit.status == 200
    assert hit.json()["parts"] == signed_in.json()["parts"]
    assert (miss.status, miss.json()["code"], miss.json()["retry_after"]) == (status, code, 60)
    assert miss.json().get("params") == params
    (error,) = [data for kind, data in streamed.events() if kind == "error"]
    assert (error["code"], error.get("params")) == (code, params)
    assert ledger.refused
    assert all(caller.anonymous for caller in ledger.refused)
