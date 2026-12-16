"""A failed publication must leave purge-checked local reuse available."""

import asyncio

import pytest

from dfo_apis.search.runtime.durable_memo import Memo, MemoRequest
from dfo_apis.search.runtime.extraction_store import MemoryExtractionStore
from dfo_apis.search.runtime.response_cache import ResponseCache
from dfo_data_tools.platform.generation.fake import FakeGeneration
from dfo_data_tools.platform.memo import MemoRow
from tests.apis.search.test_durable_memo import Rows
from tests.apis.search.test_response_cache_e2e import QUERY_A, _run, _SeededLLM, make_request


class _UnavailableWriter(Rows):
    def __init__(self):
        super().__init__()
        self.batches = []
        self.probes = 0

    async def candidates(self, keys):
        self.probes += 1
        return await super().candidates(keys)

    async def put_many(self, rows, *, question, generation):
        self.batches.append((rows, question, generation))
        raise TimeoutError


@pytest.mark.usefixtures("_reset_trace_id")
@pytest.mark.parametrize("purged", [False, True])
def test_warm_resolve_after_write_timeout_still_checks_for_purge(purged, monkeypatch):
    monkeypatch.setattr("dfo_apis.search.runtime.durable_memo.monotonic", lambda: 10.0)
    store = _UnavailableWriter()
    cache = ResponseCache()
    cache.durable = Memo(store)
    graph = FakeGeneration(token="gen-a")

    def resolve():
        llm = _SeededLLM(disagreeing=None, store=MemoryExtractionStore(max_bytes=1000000))
        result = _run(make_request(QUERY_A), llm=llm, cache=cache, generation=graph)
        return result, llm.extraction_seeds

    first, seeds = resolve()
    assert len(seeds) == 2
    ((batch, question, generation),) = store.batches
    assert {row.kind for row in batch} == {"answer", "extraction"}
    assert question == QUERY_A and generation == store.generation
    assert not store.writes
    assert cache.durable.failures == 1
    assert cache.durable.outage() is None
    probes = store.probes
    if purged:
        store.generation += 1
    second, seeds = resolve()
    if purged:
        # A fresh execution has its own timings, even for the same answer.
        for before, after in zip(first.parts, second.parts, strict=True):
            assert before.model_dump(exclude={"timing_ms"}) == after.model_dump(
                exclude={"timing_ms"}
            )
        assert len(store.batches) == 2
    else:
        assert second.parts == first.parts
        assert len(store.batches) == 1
    assert store.probes > probes
    assert len(seeds) == (2 if purged else 0)


def test_batch_preserves_reading_keys_and_dataset_purge_links():
    async def run():
        store = _UnavailableWriter()
        request = MemoRequest(Memo(store), {}, "question", "2026-01-01")
        assert await request.load() is None
        request.stage_reading("one", b"one")
        request.stage_reading("two", b"two")
        spec = "spec_" + "a" * 32
        await request.publish(f'{{"dataset":"{spec}"}}'.encode())
        ((batch, _, _),) = store.batches
        assert len(batch) == 3
        assert all(isinstance(row, MemoRow) and row.datasets == (spec,) for row in batch)
        assert len({row.key for row in batch}) == 3
        assert {row.payload.split(b"\n", 1)[1] for row in batch if row.kind == "extraction"} == {
            b"one",
            b"two",
        }

    asyncio.run(run())
