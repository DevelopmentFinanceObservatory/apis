"""Resolve through separate Search caches connected to one migrated database."""

import asyncio

import pytest

from dfo_apis.search.reading.model_reads.extract import Extraction
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.durable_memo import Memo, current
from dfo_apis.search.runtime.extraction_store import MemoryExtractionStore
from dfo_apis.search.runtime.response_cache import ResponseCache
from dfo_apis.stores.database.answer_memo import AnswerMemo
from tests.apis.search.test_durable_memo import _run
from tests.apis.search.test_response_cache_e2e import (
    QUERY_A,
    QUERY_B,
    AliasedLLM,
    _SeededLLM,
    make_request,
)
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    live_database,  # noqa: F401 (fixture)
    live_params,
)

pytestmark = [
    pytest.mark.live,
    pytest.mark.usefixtures("live_database"),
    pytest.mark.skipif(not SERVER_DSN, reason="set DFO_DATASET_STORE_LIVE_DSN to run live tests"),
]


def test_cross_instance_provider_change(monkeypatch: pytest.MonkeyPatch) -> None:
    for key, value in live_params().items():
        monkeypatch.setenv(key.replace("MIGRATOR", "RUNTIME"), value)
    monkeypatch.delenv("DATASET_STORE_INSTANCE_CONNECTION_NAME", raising=False)

    def serve(query: str, revision: str):
        class Provider(_SeededLLM):
            async def generate_structured(self, *, prompt, system, schema):
                if schema is Extraction:
                    request = current()
                    assert request is not None
                    request.note_model(settings().engine_model, revision)
                return await super().generate_structured(
                    prompt=prompt, system=system, schema=schema
                )

        cache = ResponseCache()
        llm = Provider(disagreeing=None, store=MemoryExtractionStore(max_bytes=1000000))
        llm._bank = AliasedLLM(alias_query=QUERY_B, canonical_query=QUERY_A)
        adapter = AnswerMemo()
        cache.durable = Memo(adapter)
        try:
            response = _run(make_request(query), llm=llm, cache=cache)
            assert cache.durable.failures == 0
            return response, llm.extraction_seeds
        finally:
            asyncio.run(adapter.aclose())

    first, calls = serve(QUERY_A, "v1")
    assert len(calls) == 2
    hit, calls = serve(QUERY_A, "v1")
    assert not calls and hit.parts == first.parts
    assert serve(QUERY_B, "v2")[1]
    assert len(serve(QUERY_A, "v2")[1]) == 2
    assert not serve(QUERY_A, "v2")[1]
