import asyncio
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from dfo_apis.search.binding.binders.gemini.decision import DecisionFailure, decide
from dfo_data_tools.datacommons.graph.errors import GraphDeadlineExceededError
from dfo_data_tools.datacommons.graph.read_policy import (
    UNBOUNDED,
    ReadPolicy,
    interactive_graph_reads,
)
from dfo_data_tools.datacommons.sdmx import deadline as sdmx_deadline
from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from dfo_data_tools.platform.telemetry.request_metrics import RequestMetrics, current_metrics
from tests.apis.search.binding.binders.jev.test_gemini_decision import _QUESTIONS, _STATE, _install
from tests.apis.search.binding.test_llm_transport import _memo_call, _memo_llm, _Value
from tests.apis.search.runtime.clients.test_jev_client import _NOW, _Jev, _script


@pytest.fixture
def metrics():
    record = RequestMetrics()
    token = current_metrics.set(record)
    try:
        yield record
    finally:
        current_metrics.reset(token)


def test_only_interactive_opted_in_graph_reads_size_hedges_before_rollout(metrics):
    policy = ReadPolicy(bound_reads=False)

    def read(client):
        client.for_request().run("/v2/node", None, lambda _: None, GraphDeadlineExceededError)

    read(policy)
    with interactive_graph_reads():
        read(UNBOUNDED)
        read(policy)
    assert [r["hedge_eligible"] for r in metrics.reads] == [False, False, True]


@pytest.mark.parametrize("endpoint", ["availability", "data"])
def test_sdmx_marks_expired_transport_errors_as_cuts(metrics, monkeypatch, endpoint):
    skew = [0.0]
    monkeypatch.setattr(
        sdmx_deadline, "time", SimpleNamespace(monotonic=lambda: time.monotonic() + skew[0])
    )

    def timeout(request):
        # The deadline passes on the guard's clock while the request is out, so a slow runner
        # cannot spend it before the request is sent.
        skew[0] = 3600.0
        raise httpx.ReadTimeout("late", request=request)

    with (
        SdmxClient(
            base_url="https://example.test", transport=httpx.MockTransport(timeout)
        ) as client,
        pytest.raises(TimeoutError),
    ):
        if endpoint == "availability":
            client.availability(
                variables=["Count_Person"], component="observationAbout", read_seconds=60
            )
        else:
            client.data(
                variables=["Count_Person"],
                entities={"recipient": ["country/KEN"]},
                deadline=time.monotonic() + 60,
            )
    (read,) = metrics.reads
    assert read["endpoint"] == f"sdmx/{endpoint}"
    assert read["cut"]


def test_decision_counts_one_post_and_no_skipped_calls(metrics, monkeypatch, search_settings):
    sent = _install(monkeypatch, lambda _: httpx.Response(500))
    settings = search_settings(move_decision_model="gemini-decision-1")
    for deadline in (0.0, None):
        with pytest.raises(DecisionFailure):
            asyncio.run(decide(_STATE, _QUESTIONS, settings=settings, deadline=deadline))
    assert len(sent) == 1
    assert [r["endpoint"] for r in metrics.reads] == ["model"]


def test_jev_retry_counts_each_post_once(metrics, monkeypatch):
    jev = _Jev(monkeypatch)
    jev.serve(_script(503, headers=_NOW))
    jev.ask()
    assert len(jev.requests) == 2
    assert [r["endpoint"] for r in metrics.reads] == ["model", "model"]


def test_generation_counts_direct_and_memo_leader_only(metrics, monkeypatch):
    llm = _memo_llm()
    fetch = AsyncMock(return_value=('{"value":1}', None))
    monkeypatch.setattr(llm, "_fetch_text", fetch)

    async def run():
        await llm.generate_structured(prompt="p", system="s", schema=_Value)
        await asyncio.gather(_memo_call(llm), _memo_call(llm))
        await _memo_call(llm)

    asyncio.run(run())
    assert fetch.await_count == 2
    assert [r["endpoint"] for r in metrics.reads] == ["model", "model"]
