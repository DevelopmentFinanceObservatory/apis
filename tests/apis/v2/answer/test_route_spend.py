"""Route 4 with the anonymous share spent, end to end: the caller's tier from its headers
(`callers.v2_caller`) reaches the ledger through the request's spend scope, so an anonymous
question is refused while a signed-in question and a memo hit are answered."""

from __future__ import annotations

import asyncio
from datetime import date

from pydantic import SecretStr

from dfo_apis.datasets.admission.principals import Grant, Principals
from dfo_apis.search.runtime.extraction_store import MemoryExtractionStore
from dfo_apis.v2.answer.route import AnswerCallers, AnswerServices
from dfo_apis.v2.callers import V2Caller
from dfo_apis.v2.limits.ledger import Reservation, Share, SpendExhausted, Window
from dfo_data_tools.platform.runtime.config import CallerSettings
from tests.apis.search.test_durable_memo import Rows
from tests.apis.search.test_response_cache_e2e import QUERY_A, QUERY_B, _SeededLLM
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

_SIGNED_IN = {"x-dfo-caller-principal": "caller-secret", "x-dfo-caller": "user:" + "a" * 32}


class SpentAnonymousShare:
    """A `SpendLedger` double whose anonymous share is spent: it refuses every anonymous
    caller's reservation and grants every other caller's."""

    def __init__(self) -> None:
        self.granted: list[V2Caller] = []
        self.refused: list[V2Caller] = []

    def reserve(self, caller: V2Caller, max_cost_micros: int, **_: object) -> Reservation:
        if caller.anonymous:
            self.refused.append(caller)
            raise SpendExhausted(
                share=Share.ANONYMOUS,
                hourly=False,
                window=Window(limit=1, used=1, reset_seconds=60),
            )
        self.granted.append(caller)
        return Reservation(share=Share.OTHER, day=date(2026, 12, 14), hour=None, amount_micros=1)

    def settle(self, reservation: Reservation, actual_cost_micros: int) -> None:
        pass

    def count(self, caller: V2Caller, amount: int, **_: object) -> None:
        pass

    def count_parts(self, caller: V2Caller, parts: int, **_: object) -> date:
        return date(2026, 12, 14)

    def release_parts(self, caller: V2Caller, parts: int, *, day: date) -> None:
        pass


def test_a_spent_anonymous_share_refuses_anonymous_questions_alone():
    """A signed-in question is answered and stored in the memo; the same question asked
    anonymously is a memo hit and is answered; another anonymous question needs the model
    and is refused `503 model_unavailable`."""
    ledger = SpentAnonymousShare()
    rows = Rows()
    services = AnswerServices(
        callers=AnswerCallers(
            principals=Principals(header=PRINCIPAL_HEADER, secrets=((PUBLISH, Grant.publish),)),
            caller=CallerSettings(caller_principal=SecretStr("caller-secret")),
        ),
        ledger=lambda: ledger,  # type: ignore[arg-type,return-value]
        definitions=Definitions,
        release_id=lambda: RELEASE,
    )
    llm = _SeededLLM(disagreeing=None, store=MemoryExtractionStore(max_bytes=1_000_000))
    app = _app(services, _cell(llm=SpendingLLM(llm), durable=rows))

    async def run() -> tuple[Reply, Reply, Reply]:
        signed_in = await call(app, {"question": QUERY_A}, headers=_SIGNED_IN)
        await _drained()
        hit = await call(app, {"question": QUERY_A})
        miss = await call(app, {"question": QUERY_B})
        await _drained()
        return signed_in, hit, miss

    with _pinned_date():
        signed_in, hit, miss = asyncio.run(run())
    assert signed_in.status == 200
    assert ledger.granted
    assert {caller.tier for caller in ledger.granted} == {"signed-in"}
    assert any(write["kind"] == "answer" for write in rows.writes)
    assert hit.status == 200
    assert hit.json()["parts"] == signed_in.json()["parts"]
    assert miss.status == 503
    assert miss.json()["code"] == "model_unavailable"
    assert ledger.refused
    assert all(caller.anonymous for caller in ledger.refused)
