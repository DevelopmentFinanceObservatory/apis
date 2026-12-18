"""Route 4's model spend in the ledger, end to end: one answer over the recorded bank makes one
reservation and one settlement, however many model calls it makes."""

from __future__ import annotations

import asyncio

from dfo_apis.v2.limits.ledger import Reservation
from tests.apis.v2.answer.doubles import Definitions, Ledger
from tests.apis.v2.answer.recorded_questions import RECORDED_QUESTIONS
from tests.apis.v2.answer.test_route import (
    SpendingLLM,
    _app,
    _cell,
    _drained,
    _pinned_date,
    _services,
    call,
)
from tests.fixtures import FakeLLM


class _CountingLedger(Ledger):
    """The route's ledger double, counting settlements beside reservations."""

    def __init__(self) -> None:
        super().__init__()
        self.settled = 0

    def settle(self, reservation: Reservation, actual_cost_micros: int) -> None:
        self.settled += 1


class _CountingLLM(SpendingLLM):
    """The spending bank, counting the model calls it reserves for."""

    calls = 0

    async def generate_structured(self, *, prompt: str, system: str, schema):
        self.calls += 1
        return await super().generate_structured(prompt=prompt, system=system, schema=schema)


def test_one_answer_makes_one_ledger_reservation_and_one_settlement():
    ledger = _CountingLedger()
    llm = _CountingLLM(FakeLLM())
    app = _app(_services(Definitions(), ledger), _cell(llm=llm))

    async def run():
        reply = await call(app, {"question": RECORDED_QUESTIONS["agricultural-land-kenya"]})
        await _drained()
        return reply

    with _pinned_date():
        reply = asyncio.run(run())
    assert reply.status == 200
    assert llm.calls > 1
    assert (ledger.reserved, ledger.settled) == (1, 1)
    assert ledger.reserved_parts == [1]
