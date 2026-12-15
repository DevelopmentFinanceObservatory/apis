"""A database outage must not fan concurrent resolves out into duplicate model calls."""

import asyncio

import pytest

from dfo_apis.search.models.doors.response import Resolution
from dfo_apis.search.reading.model_reads import studio_router
from dfo_apis.search.runtime import durable_memo
from dfo_apis.search.runtime.durable_memo import Memo, MemoRequest, active_request
from dfo_apis.search.runtime.response_cache import ResponseCache
from dfo_data_tools.platform.generation.fake import FakeGeneration
from tests.apis.search.binding.test_llm_memo import _blocking, _call, _parked
from tests.apis.search.reading.model_reads.test_studio_router import RouterAsk
from tests.apis.search.support._harness import observe_answer
from tests.apis.search.test_durable_memo import Rows
from tests.apis.search.test_response_cache_flow import (
    _base_response,
    _population_india_extraction,
    make_scope,
)

pytestmark = pytest.mark.usefixtures("_pin_extract_date", "_reset_trace_id")

_QUERY = "total population India"


class _Outage(Rows):
    def __init__(self):
        super().__init__()
        self.calls = 0

    async def candidates(self, keys):
        self.calls += 1
        raise OSError


def _scope(cache):
    return make_scope(cache, generation=FakeGeneration(token="gen-a"))


def test_outage_resolves_share_a_flight_without_retaining_unpurgeable_answers(monkeypatch):
    monkeypatch.setattr(durable_memo, "monotonic", lambda: 10.0)
    answer = _base_response()

    async def run():
        cache = ResponseCache()
        rows = _Outage()
        cache.durable = Memo(rows)
        leader = _scope(cache)
        assert await leader.lookup_raw(_QUERY) is None
        follower = _scope(cache)
        waiting = asyncio.create_task(follower.lookup_raw(_QUERY))
        await _parked(cache, misses=2)
        assert cache.stats().follower_waits == 1
        assert rows.calls == 1
        await observe_answer(leader, answer)
        hit = await waiting
        assert isinstance(hit, Resolution) and isinstance(answer, Resolution)
        assert hit.parts == answer.parts
        assert follower.served_unstored
        assert not rows.writes and cache.stats().entries == 0
        await leader.release()
        await follower.release()

    asyncio.run(run())


def test_outage_shares_llm_calls_and_router_results_only_within_the_outage(monkeypatch):
    now = 10.0
    monkeypatch.setattr(durable_memo, "monotonic", lambda: now)
    monkeypatch.setattr(studio_router, "_MEMO", studio_router._VerdictMemo())

    async def run():
        nonlocal now
        llm, client, started, release = _blocking(monkeypatch)
        router = RouterAsk(0.75)
        monkeypatch.setattr(studio_router, "ask", router)
        routing = studio_router.StudioRouting(auto=0.9, offer=0.5)

        async def sample(memo):
            request = MemoRequest(memo, {}, _QUERY, "2026-12-14")
            await request.load()
            token = active_request.set(request)
            try:
                read = studio_router.JevRead.start(_QUERY, routing=routing)
                if read._task is not None:
                    await read._task
                _, usage = await _call(llm)
                return usage["input_tokens"], read.outcome().status
            finally:
                active_request.reset(token)

        outage = Memo(_Outage())
        leader = asyncio.create_task(sample(outage))
        await asyncio.wait_for(started.wait(), timeout=5)
        follower = asyncio.create_task(sample(outage))
        await _parked(llm._memo, misses=2)
        release.set()
        assert await asyncio.gather(leader, follower) == [(11, "answered"), (0, "memo")]
        assert await sample(outage) == (0, "memo")
        assert len(client.models.calls) == len(router.calls) == 1
        # A new attempt after the backoff gets a separate namespace, even if
        # the store fails again. Recovery cannot read either outage's samples.
        now += 2
        assert await sample(outage) == (11, "answered")
        assert len(client.models.calls) == len(router.calls) == 2
        outage.store = Rows()
        now += 2
        assert await sample(outage) == (11, "answered")
        assert len(client.models.calls) == len(router.calls) == 3

    asyncio.run(run())


def test_reading_fault_cannot_publish_into_a_healthy_lease():
    answer = _base_response()

    async def run():
        cache = ResponseCache()
        cache.durable = Memo(Rows())
        scope = _scope(cache)
        assert await scope.lookup_raw(_QUERY) is None
        assert scope.durable is not None
        cache.durable.store = _Outage()
        assert await scope.durable.reading("extraction") is None
        assert scope.durable.unavailable
        assert scope.durable.can_share
        await observe_answer(scope, answer)
        await scope.release()
        assert cache.stats().entries == 0

    asyncio.run(run())


def test_write_fault_still_wakes_local_followers():
    answer = _base_response()

    class BrokenPut(Rows):
        async def put(self, key, payload, **meta):
            raise OSError

    async def run():
        cache = ResponseCache()
        cache.durable = Memo(BrokenPut())
        leader = _scope(cache)
        assert await leader.lookup_raw(_QUERY) is None
        follower = _scope(cache)
        waiting = asyncio.create_task(follower.lookup_raw(_QUERY))
        await _parked(cache, misses=2)
        assert leader.durable is not None
        leader.durable.stage_reading("extraction", b"{}")
        await observe_answer(leader, answer)
        hit = await waiting
        assert isinstance(hit, Resolution) and isinstance(answer, Resolution)
        assert hit.parts == answer.parts
        assert cache.durable.failures == 1
        await leader.release()
        await follower.release()

    asyncio.run(run())


def test_offline_bank_does_not_read_or_write_the_process_cache():
    answer = _base_response()

    async def run():
        cache = ResponseCache()
        cache.durable = Memo(Rows(), offline=True)
        for _ in range(2):
            scope = _scope(cache)
            assert scope.durable is not None
            assert await scope.lookup_raw(_QUERY) is None
            assert await scope.lookup_parsed(query=_QUERY, **_population_india_extraction()) is None
            await observe_answer(scope, answer)
            await scope.release()
        assert cache.stats().hits == cache.stats().misses == 0
        assert cache.stats().entries == 0

    asyncio.run(run())


def test_purge_during_extraction_abandons_both_leases_before_publishing():
    answer = _base_response()

    async def run():
        cache = ResponseCache()
        rows = Rows()
        cache.durable = Memo(rows)
        scope = _scope(cache)
        assert await scope.lookup_raw(_QUERY) is None
        assert await scope.lookup_parsed(query=_QUERY, **_population_india_extraction()) is None
        assert cache.stats().misses == 2
        assert scope.durable is not None
        rows.generation += 1
        assert await scope.durable.reading("next") is None
        assert scope.durable.failed
        await observe_answer(scope, answer)
        await scope.release()
        assert cache.stats().entries == 0
        assert not rows.writes

    asyncio.run(run())


def test_probe_failure_keeps_an_active_flight_until_recovery(monkeypatch):
    now = 10.0
    monkeypatch.setattr(durable_memo, "monotonic", lambda: now)

    async def run():
        nonlocal now
        rows = _Outage()
        memo = Memo(rows)

        async def sample():
            req = MemoRequest(memo, {}, _QUERY, "2026-12-14")
            await req.load()
            return req

        leader = await sample()
        now += 1.1
        follower = await sample()
        assert rows.calls == 2
        assert leader.unavailable and leader.local_generation == follower.local_generation
        now += 1.1
        memo.store = Rows()
        recovered = await sample()
        assert not recovered.unavailable
        memo.store = rows
        assert (await sample()).local_generation != leader.local_generation

    asyncio.run(run())
