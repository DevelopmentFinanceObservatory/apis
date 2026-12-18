import asyncio
import json
import logging
from threading import Event
from time import monotonic
from unittest.mock import AsyncMock, MagicMock

import pytest
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import StreamingResponse

from dfo_apis.search.models.doors.request import ResolveRequest
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.degraded_reads import note_lost_read, recording_degraded_reads
from dfo_data_tools.datacommons.graph.errors import GraphDeadlineExceededError
from dfo_data_tools.datacommons.graph.read_policy import ReadPolicy
from dfo_data_tools.platform.telemetry.request_metrics import RequestMetrics, current_metrics
from search.engine.app import resolve
from search.engine.deps import SearchDeps
from tests.apis.search.test_app import make_client


def test_accepted_precedes_refresh_and_refresh_failure_is_terminal(monkeypatch):
    monkeypatch.setattr(settings(), "stream_accepted", True)
    request = Request(
        {"type": "http", "app": Starlette(), "headers": [(b"accept", b"text/event-stream")]}
    )
    deps = MagicMock(spec=SearchDeps)
    deps.generation.refresh_if_stale = AsyncMock(side_effect=RuntimeError("upstream"))
    body = ResolveRequest.model_validate({"input": {"kind": "raw_text", "query": "health ODA"}})

    async def run():
        response = await resolve(body, request, deps)
        assert isinstance(response, StreamingResponse)
        stream = aiter(response.body_iterator)
        first = await anext(stream)
        assert isinstance(first, str) and first.startswith("event: accepted\n")
        deps.generation.refresh_if_stale.assert_not_awaited()
        remaining = [line async for line in stream]
        assert (
            len(remaining) == 1
            and isinstance(remaining[0], str)
            and remaining[0].startswith("event: error\n")
        )
        deps.generation.refresh_if_stale.assert_awaited_once()

    asyncio.run(run())


def test_metrics_span_entire_stream_without_question(monkeypatch, caplog):
    monkeypatch.setenv("DFO_REQUEST_METRICS", "true")
    monkeypatch.setattr(settings(), "stream_accepted", True)
    query = "health ODA grants from USA to Ethiopia"
    with caplog.at_level(logging.INFO):
        response = make_client().post(
            "/api/search/resolve",
            headers={"accept": "text/event-stream"},
            json={"input": {"kind": "raw_text", "query": query}},
        )
    assert response.text.startswith("event: accepted\n")
    (line,) = [r.json_fields for r in caplog.records if r.msg == "request_metrics"]
    assert query not in json.dumps(line)
    assert line["trace_id"] == response.headers["x-dfo-trace-id"]
    assert line["route"].endswith("/search/resolve")
    assert line["status"] == 200
    assert line["first_byte_ms"] <= line["last_byte_ms"]
    assert line["search"]["accepted_ms"] <= line["search"]["done_ms"]


def test_graph_hedges_once_with_same_absolute_deadline():
    policy = ReadPolicy(bound_reads=True, hedge_p90_ms={"/v2/node": 5})
    calls = []
    release = Event()

    def read(end):
        calls.append(end)
        if len(calls) == 1:
            release.wait(1)
            return "slow"
        return "fast"

    metrics = RequestMetrics()
    token = current_metrics.set(metrics)
    try:
        assert policy.run("/v2/node", None, read, GraphDeadlineExceededError) == "fast"
    finally:
        release.set()
        current_metrics.reset(token)
    assert len(calls) == 2 and calls[0] == calls[1]
    assert metrics.reads[0]["hedged"] and not metrics.reads[0]["cut"]


def test_graph_budget_marks_cut_without_overriding_shorter_caller_deadline():
    policy = ReadPolicy(bound_reads=True)

    def timeout(end):
        assert 0 < end - monotonic() <= 2.5
        raise GraphDeadlineExceededError()

    with recording_degraded_reads() as lost:
        with pytest.raises(GraphDeadlineExceededError) as caught:
            policy.run("/v2/node", None, timeout, GraphDeadlineExceededError)
        note_lost_read("node", caught.value)
        assert lost.cut == ["node"] and not lost.reads
        with pytest.raises(GraphDeadlineExceededError) as short:
            policy.run("/v2/node", monotonic() + 1, timeout, GraphDeadlineExceededError)
        assert not short.value.read_budget_exhausted


def test_graph_default_keeps_calling_thread_and_deadline():
    policy = ReadPolicy()
    assert policy.run("/v2/node", None, lambda end: end, GraphDeadlineExceededError) is None


def test_metrics_identify_resolve_rejected_before_engine(monkeypatch, caplog):
    monkeypatch.setenv("DFO_REQUEST_METRICS", "true")
    monkeypatch.setattr(settings(), "max_query_chars", 3)
    with caplog.at_level(logging.INFO):
        response = make_client().post(
            "/api/search/resolve", json={"input": {"kind": "raw_text", "query": "health ODA"}}
        )
    assert response.status_code == 422
    (line,) = [r.json_fields for r in caplog.records if r.msg == "request_metrics"]
    assert line["route"] == "/api/search/resolve"
    assert line["status"] == 422
    assert "answered" not in line["search"]
