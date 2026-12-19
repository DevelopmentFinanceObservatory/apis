"""Resolve through separate Search caches connected to one migrated database."""

import asyncio

import pytest

from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.durable_memo import Memo
from dfo_apis.search.runtime.response_cache import ResponseCache
from dfo_apis.stores.database import answer_memo
from dfo_apis.stores.database.answer_memo import AnswerMemo
from tests.apis.search.test_durable_memo import _run
from tests.apis.search.test_response_cache_e2e import (
    QUERY_A,
    QUERY_B,
    PinnedReader,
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


def test_cross_instance_model_pin_change(monkeypatch: pytest.MonkeyPatch) -> None:
    for key, value in live_params().items():
        monkeypatch.setenv(key.replace("MIGRATOR", "RUNTIME"), value)
    monkeypatch.delenv("DATASET_STORE_INSTANCE_CONNECTION_NAME", raising=False)
    # The service's 0.1 s memo budgets would race the worker thread's start and a cold dial.
    monkeypatch.setattr(answer_memo, "_REQUEST_SECONDS", 1.0)

    def serve(query: str, revision: str):
        monkeypatch.setattr(settings(), "engine_model", revision)
        cache = ResponseCache()
        # As a process that mounts `/v2` sets it: the entry keeps the source rows' identities.
        cache.row_identities = True
        llm = PinnedReader()
        adapter = AnswerMemo()
        cache.durable = Memo(adapter, timeout=1.0)
        try:
            response = _run(make_request(query), llm=llm, cache=cache)
            assert cache.durable.failures == 0
            return response, llm.queries
        finally:
            asyncio.run(adapter.aclose())

    first, calls = serve(QUERY_A, "v1")
    assert len(calls) == 1
    hit, calls = serve(QUERY_A, "v1")
    assert not calls and hit.parts == first.parts
    assert serve(QUERY_B, "v2")[1]
    assert len(serve(QUERY_A, "v2")[1]) == 1
    assert not serve(QUERY_A, "v2")[1]
    assert not serve(QUERY_A, "v1")[1]
