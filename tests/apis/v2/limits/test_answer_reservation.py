"""Route 4's model spend in the ledger, end to end: one answer over the recorded bank makes one
reservation and one settlement, however many model calls it makes, and every way an answer
ends leaves nothing reserved in a migrated Postgres clone."""

from __future__ import annotations

import asyncio

import pytest

from dfo_apis.search.runtime.clients.llm_clients import STAGE_OUTPUT_TOKENS
from dfo_apis.search.runtime.clients.spend import active_scope
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_apis.v2.answer import route
from dfo_apis.v2.callers import UNRESOLVED_CALLER
from dfo_apis.v2.limits.ledger import Reservation, SpendLedger
from dfo_apis.v2.limits.prices import SpendSettings
from dfo_apis.v2.limits.spend import RequestSpend
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    connect_live,
    live_database,  # noqa: F401 (fixture)
)
from tests.apis.v2.answer.doubles import Definitions, Ledger
from tests.apis.v2.answer.recorded_questions import RECORDED_QUESTIONS, QuestionLLM
from tests.apis.v2.answer.test_route import (
    SpendingLLM,
    _app,
    _cell,
    _drained,
    _pinned_date,
    _services,
    call,
    deadlines_on_demand,
    short_budget,
)


class _CountingLedger(Ledger):
    """The route's ledger double, counting settlements beside reservations."""

    def __init__(self) -> None:
        super().__init__()
        self.settled = 0

    def settle(self, reservation: Reservation, actual_cost_micros: int, **_: object) -> None:
        self.settled += 1


def _stage_cap(schema: type) -> int:
    """The output-token cap of the stage that asks for `schema`, as `for_stage` sets it."""
    stage = {"Target": "query_read", "StatedWordsOutput": "stated_words"}.get(
        schema.__name__, "bind"
    )
    return STAGE_OUTPUT_TOKENS[stage]


class _CountingLLM(SpendingLLM):
    """The spending bank, reserving each call at its stage's cap as `LLM._fetch_text` does,
    and counting the calls."""

    calls = 0

    async def generate_structured(self, *, prompt: str, system: str, schema):
        self.calls += 1
        scope = active_scope()
        assert scope is not None
        await scope.reserve(
            model="gemini-3.5-flash-lite",
            input_tokens=len(prompt),
            capped=True,
            output_tokens=_stage_cap(schema),
        )
        return await self.inner.generate_structured(prompt=prompt, system=system, schema=schema)


def test_one_answer_makes_one_ledger_reservation_and_one_settlement():
    ledger = _CountingLedger()
    llm = _CountingLLM(QuestionLLM())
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


class _SettlingLLM(SpendingLLM):
    """The spending bank, settling each call at 100 input and 20 output tokens. The
    `fail_on`th call reserves and then raises `failure`, or with no failure waits until its
    answer is cancelled."""

    def __init__(self, inner: object, *, fail_on: int = 0, failure: Exception | None = None):
        super().__init__(inner)
        self.fail_on = fail_on
        self.failure = failure
        self.calls = 0
        self.scope: RequestSpend | None = None
        self.waiting = asyncio.Event()

    async def generate_structured(self, *, prompt: str, system: str, schema):
        self.calls += 1
        scope = active_scope()
        assert isinstance(scope, RequestSpend)
        self.scope = scope
        hold = await scope.reserve(
            model="gemini-3.5-flash-lite",
            input_tokens=len(prompt),
            capped=True,
            output_tokens=_stage_cap(schema),
        )
        if self.calls == self.fail_on:
            if self.failure is not None:
                raise self.failure
            self.waiting.set()
            await asyncio.Event().wait()
        answer = await self.inner.generate_structured(prompt=prompt, system=system, schema=schema)
        await scope.settle(hold, input_tokens=100, output_tokens=20, calls=1)
        return answer


@pytest.mark.live
@pytest.mark.usefixtures("live_database")
@pytest.mark.skipif(not SERVER_DSN, reason="set DFO_DATASET_STORE_LIVE_DSN to run live tests")
@pytest.mark.parametrize("exit", ["success", "exception", "cancellation", "disconnect", "deadline"])
def test_every_way_an_answer_ends_settles_its_reservations_to_their_cost(exit, monkeypatch):
    """The answer's rows hold nothing reserved once it ends, and their spent totals are what
    the settled calls cost and the full draw of the call left open."""
    pool = ConnectionPool(connect=connect_live, size=4)
    store = LiveDatasetStore(connections=pool)
    failure = RuntimeError("the model failed") if exit == "exception" else None
    llm = _SettlingLLM(
        QuestionLLM(),
        fail_on=2 if exit in ("exception", "cancellation", "deadline") else 0,
        failure=failure,
    )
    app = _app(
        _services(Definitions(), SpendLedger(store=store, settings=SpendSettings())),
        _cell(llm=llm),
    )
    body = {"question": RECORDED_QUESTIONS["agricultural-land-kenya"]}
    found: list[int] = []
    noted = RequestSpend.found_parts
    monkeypatch.setattr(
        RequestSpend, "found_parts", lambda self, parts: (found.append(parts), noted(self, parts))
    )
    if exit == "deadline":
        # Deadlines no run reaches by itself: both expire while the second call waits.
        short_budget(monkeypatch, soft=30, hard=60)
        expire_deadlines = deadlines_on_demand(monkeypatch)

    async def run():
        answering = asyncio.ensure_future(call(app, body, gone=exit == "disconnect"))
        if exit == "deadline":
            await asyncio.wait_for(llm.waiting.wait(), timeout=30)
            expire_deadlines()
        if exit == "cancellation":
            # As a shutdown does: the run is cancelled mid-call, and so is the response.
            await asyncio.wait_for(llm.waiting.wait(), timeout=30)
            for task in route._RUNS:
                task.cancel()
            await asyncio.wait_for(_drained(), timeout=30)
            answering.cancel()
        await asyncio.wait_for(asyncio.gather(answering, return_exceptions=True), timeout=30)
        await _drained()

    try:
        with _pinned_date():
            asyncio.run(run())
        with store.transaction() as tx:
            rows = tx.fetch_all(
                "SELECT caller_key, spend_micros, reserved_micros + prior_reserved_micros AS held"
                " FROM datasets.daily_count WHERE class = 'spend'"
            )
    finally:
        pool.close_all()
    scope = llm.scope
    assert scope is not None
    assert scope.ledger_reservations >= 1
    charged = scope.spent_micros + scope.open_micros
    assert charged > 0
    assert (scope.open_micros > 0) is (exit in ("exception", "cancellation", "deadline"))
    assert {row["caller_key"] for row in rows} == {
        "tier:anonymous",
        "tier:total",
        UNRESOLVED_CALLER,
    }
    assert all(row["held"] == 0 for row in rows), rows
    assert all(row["spend_micros"] == charged for row in rows), rows
    # The question read's parts reach the scope, which tops up any past those asked.
    assert found == [1]
