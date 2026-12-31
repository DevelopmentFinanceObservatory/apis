import asyncio
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from dfo_apis.search.binding.binders.gemini.decision import DecisionFailure, decide
from dfo_apis.search.runtime.clients import llm_clients, parser_service
from dfo_data_tools.datacommons.graph.client import GraphClient
from dfo_data_tools.datacommons.graph.errors import GraphDeadlineExceededError
from dfo_data_tools.datacommons.sdmx import deadline as sdmx_deadline
from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from dfo_data_tools.platform.telemetry.request_metrics import RequestMetrics, current_metrics
from dfo_data_tools.platform.telemetry.trace import (
    cloud_trace_id_from_headers,
    continuing_cloud_trace,
)
from tests.apis.search.binding.binders.jev.test_gemini_decision import _QUESTIONS, _STATE, _install
from tests.apis.search.binding.test_llm_transport import _memo_call, _memo_llm, _Value
from tests.apis.search.runtime.clients.test_jev_client import _NOW, _Jev, _script
from tests.apis.search.runtime.clients.test_parser_service import _OK as PARSED
from tests.apis.search.runtime.clients.test_parser_service import _parse as parse_query


@pytest.fixture
def metrics():
    record = RequestMetrics()
    token = current_metrics.set(record)
    try:
        yield record
    finally:
        current_metrics.reset(token)


@pytest.mark.parametrize("un_system", [False, True])
def test_graph_reads_are_timed_by_origin_and_endpoint(metrics, un_system):
    transport = httpx.MockTransport(lambda _: httpx.Response(200, json={}))
    with GraphClient(
        base_url="https://example.test", transport=transport, un_system=un_system
    ) as client:
        for path in ("/v2/node", "/v2/observation", "/v2/resolve", "/v2/sparql"):
            client.post(path, {})
        client._transport.request_capped("POST", "/v2/node", payload={}, max_bytes=100)
    origin = "un" if un_system else ""
    named = [f"{origin}/v2/{each}" for each in ("node", "observation", "resolve")]
    assert [r["endpoint"] for r in metrics.reads] == [*named, "other", named[0]]
    assert all(r.keys() == {"endpoint", "latency_ms", "hedged", "cut"} for r in metrics.reads)
    assert not any(r["hedged"] or r["cut"] for r in metrics.reads)


@pytest.mark.parametrize("max_bytes", [None, 100])
def test_a_graph_read_its_deadline_ends_is_timed_as_cut(metrics, max_bytes):
    def timeout(request):
        raise httpx.ReadTimeout("late", request=request)

    with (
        GraphClient(
            base_url="https://example.test", transport=httpx.MockTransport(timeout)
        ) as client,
        pytest.raises(GraphDeadlineExceededError),
    ):
        client._transport.post_node({}, deadline=time.monotonic() + 20, max_bytes=max_bytes)
    (read,) = metrics.reads
    assert (read["endpoint"], read["cut"]) == ("/v2/node", True)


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


_TRACE = "105445aa7843bc8bf206b12000100000"


def _graph(sent, monkeypatch, search_settings):
    transport = httpx.MockTransport(lambda r: sent.append(r) or httpx.Response(200, json={}))
    with GraphClient(base_url="https://example.test", transport=transport) as client:
        client.post("/v2/node", {"nodes": ["geoId/06"]})


def _sdmx(sent, monkeypatch, search_settings):
    transport = httpx.MockTransport(lambda r: sent.append(r) or httpx.Response(400))
    with (
        SdmxClient(base_url="https://example.test", transport=transport) as client,
        pytest.raises(Exception, match="400"),
    ):
        client.availability(variables=["Count_Person"], component="observationAbout")


def _decision(sent, monkeypatch, search_settings):
    requests = _install(monkeypatch, lambda _: httpx.Response(500))
    settings = search_settings(move_decision_model="gemini-decision-1")
    with pytest.raises(DecisionFailure):
        asyncio.run(decide(_STATE, _QUESTIONS, settings=settings, deadline=None))
    sent.extend(requests)


def _gemini(sent, monkeypatch, search_settings):
    transport = httpx.MockTransport(lambda r: sent.append(r) or httpx.Response(200))
    monkeypatch.setattr(llm_clients.httpx, "AsyncHTTPTransport", lambda **_: transport)

    async def run():
        async with llm_clients.http_client(max_connections=1) as client:
            await client.post("https://example.test/generate")

    asyncio.run(run())


def _jev(sent, monkeypatch, search_settings):
    jev = _Jev(monkeypatch)
    answer = _script(503, headers=_NOW)

    async def handler(request):
        sent.append(request)
        return await answer(request)

    jev.serve(handler)
    jev.ask()


def _parser(sent, monkeypatch, search_settings):
    settings = search_settings(
        parser_service_url="https://example.test", parser_service_model=PARSED["model"]
    )
    monkeypatch.setattr(parser_service, "settings", lambda: settings)
    monkeypatch.setattr(parser_service, "_auth_headers", AsyncMock(return_value={}))
    parse_query(httpx.Response(200, json=PARSED), sent=sent)


@pytest.mark.parametrize("call", [_graph, _sdmx, _decision, _gemini, _jev, _parser])
def test_a_call_continues_its_requests_trace(monkeypatch, search_settings, call):
    sent: list[httpx.Request] = []
    with continuing_cloud_trace({"x-cloud-trace-context": f"{_TRACE}/1;o=1"}):
        call(sent, monkeypatch, search_settings)
    assert {cloud_trace_id_from_headers(request.headers) for request in sent} == {_TRACE}
