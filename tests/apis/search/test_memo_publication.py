"""A failed publication must leave purge-checked local reuse available."""

import pytest

from dfo_apis.search.runtime.durable_memo import Memo
from dfo_apis.search.runtime.response_cache import ResponseCache
from dfo_data_tools.platform.generation.fake import FakeGeneration
from tests.apis.search.support._harness import wire_parts
from tests.apis.search.test_durable_memo import Rows
from tests.apis.search.test_response_cache_e2e import QUERY_A, PinnedReader, _run, make_request

pytestmark = pytest.mark.usefixtures("_related_reads_inline")


class _UnavailableWriter(Rows):
    def __init__(self):
        super().__init__()
        self.attempts = []
        self.probes = 0

    async def candidates(self, keys):
        self.probes += 1
        return await super().candidates(keys)

    async def put(self, key, payload, **meta):
        self.attempts.append(meta)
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
        llm = PinnedReader()
        result = _run(make_request(QUERY_A), llm=llm, cache=cache, generation=graph)
        return result, llm.queries

    first, read = resolve()
    assert read == [QUERY_A]
    (attempt,) = store.attempts
    assert attempt["question"] == QUERY_A and attempt["generation"] == store.generation
    assert not store.writes
    assert cache.durable.failures == 1
    assert cache.durable.outage() is None
    probes = store.probes
    if purged:
        store.generation += 1
    second, read = resolve()
    if purged:
        # A fresh execution has its own timings, even for the same answer.
        for before, after in zip(first.parts, second.parts, strict=True):
            assert before.model_dump(exclude={"timing_ms"}) == after.model_dump(
                exclude={"timing_ms"}
            )
        assert len(store.attempts) == 2
    else:
        assert wire_parts(second) == wire_parts(first)
        assert len(store.attempts) == 1
    assert store.probes > probes
    assert len(read) == (1 if purged else 0)
