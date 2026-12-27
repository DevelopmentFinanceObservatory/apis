"""Pins the outcome fields of the one `resolve` log line `_log_resolve` writes per request."""

from __future__ import annotations

import asyncio
import io
import json
import logging
import time
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from dfo_apis.search.models.outcomes import (
    NoData,
)
from dfo_apis.search.models.request import (
    DatasetResubmitInput,
    ParsedInput,
    ParsedPart,
    ResolveRequest,
    ResubmitPlaceholderEntry,
)
from dfo_apis.search.models.response import (
    NoDataPart,
    Unsupported,
    UnsupportedPart,
)
from dfo_apis.search.runtime.errors import EngineInfraError, EngineInputError
from dfo_data_tools.platform.telemetry.cloud_logging import TRACE_FIELD, JsonFormatter
from dfo_data_tools.platform.telemetry.trace import (
    reset_cloud_trace_id,
    reset_trace_id,
    set_cloud_trace_id,
    set_trace_id,
)
from dfo_data_tools.platform.wire.caller import (
    UNRESOLVED_IDENTITY,
    DeliverySurface,
    reset_delivery_identity,
    set_delivery_identity,
)
from search.engine.core import ResolveRecord, resolve_line
from search.engine.events import (
    ErrorEvent,
    ResponseEvent,
    serialize_sse,
)
from search.engine.v1.routes import _event_source, _served_code
from tests.apis.search.support._harness import (
    EMPTY_SDMX,
    make_request,
    parse_sse,
    resolve_log_lines,
)
from tests.apis.search.support._search_app import search_app
from tests.apis.search.test_resolve_log import (
    _bound_trace_id as _bound_trace_id,
)
from tests.apis.search.test_resolve_log import (
    _child_cancelled,
    _collect,
    _done,
    _empty,
    _hmac,
    _raising,
    _resolution,
)
from tests.fixtures import FakeGraph, FakeLLM, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "_bound_trace_id",
)


_RAW_BODY = {"input": {"kind": "raw_text", "query": "fertility rate in Kenya"}}
_KEY = "query-key"
_TRACE_ID = "abc123"
_USAGE = {"input_tokens": 120, "output_tokens": 30, "cached_tokens": 0, "uncounted_calls": 1}
# The response echoes this word on every row, and the line must not.
_ECHOED_WORD = "fertility"
_MCP = DeliverySurface.mcp
_CALLER_KEY = "ip:" + "0" * 32
_TURN_ID = "tr_" + "0" * 16
_IDENTITY = replace(UNRESOLVED_IDENTITY, surface=_MCP, caller=_CALLER_KEY, mcp_client="claude-code")


_NO_DATA = NoDataPart(status="no_data", no_data=NoData(reason="entity_not_resolved"))
_UNSUPPORTED = UnsupportedPart(
    status="unsupported",
    unsupported=Unsupported(
        code="unit_request_unsupported", pointer="/identity", detail="per capita", definition={}
    ),
)


_RAW = make_request(f"  {_ECHOED_WORD.title()} Rate in KENYA ")
_RAW_HMAC = _hmac(f"{_ECHOED_WORD} rate in kenya")
_PARSED = ResolveRequest(input=ParsedInput(parts=[ParsedPart(variable_text=_ECHOED_WORD)]))
_RESUBMIT = ResolveRequest(
    input=DatasetResubmitInput(
        entries=[
            ResubmitPlaceholderEntry(
                variable_text=_ECHOED_WORD, status="no_data", reason="variable_not_resolved"
            )
        ]
    )
)


def test_the_resolve_line_reports_the_time_before_the_route_body_and_in_the_refresh(monkeypatch):
    async def _pipeline(*_args, **_kwargs):
        return
        yield  # pragma: no cover - makes this an async generator

    monkeypatch.setattr("search.engine.core._resolve_pipeline_events", _pipeline)

    with resolve_log_lines() as lines:
        _client().post("/api/search/resolve", json=_RAW_BODY)

    [logged] = lines
    assert isinstance(logged["pre_ms"], int)
    assert isinstance(logged["refresh_ms"], int)
    assert logged["pre_ms"] >= logged["refresh_ms"] >= 0


_BOOM = RuntimeError("boom")
_NOT_RAN = EngineInputError("no such door", code="door_not_implemented", status=501)


@pytest.mark.parametrize("transport", ["buffered", "sse"])
@pytest.mark.parametrize(
    ("raises", "error_code", "timed_out"),
    [
        pytest.param(_NOT_RAN, "door_not_implemented", None, id="refused"),
        pytest.param(EngineInfraError("down"), "service_unavailable", None, id="infra"),
        pytest.param(_BOOM, "internal_error", None, id="unhandled"),
        pytest.param(
            EngineInputError("x", code="not_a_code"), "internal_error", None, id="unknown"
        ),
        pytest.param(TimeoutError("past it"), "timeout", True, id="soft_deadline_failure"),
    ],
)
def test_the_resolve_line_names_the_code_the_route_served(
    monkeypatch, transport, raises, error_code, timed_out
):
    async def _pipeline(*_args, **_kwargs):
        raise raises
        yield  # pragma: no cover - makes this an async generator

    monkeypatch.setattr("search.engine.core._resolve_pipeline_events", _pipeline)
    headers = {"Accept": "text/event-stream"} if transport == "sse" else {}

    with resolve_log_lines() as lines:
        resp = _client().post("/api/search/resolve", json=_RAW_BODY, headers=headers)

    [logged] = lines
    assert logged["transport"] == transport
    assert logged["trace"] == "off"
    assert logged["error_code"] == error_code
    assert logged["timed_out"] is timed_out
    served = parse_sse(resp.text)[-1][1] if transport == "sse" else resp.json()
    assert served["code"] == error_code


@pytest.mark.parametrize(
    ("transport", "after_done", "status", "error_code", "timed_out"),
    [
        pytest.param("buffered", "raises", 500, "internal_error", False, id="buffered_failure"),
        pytest.param("buffered", "stalls", 504, "timeout", True, id="buffered_hard_cap"),
        pytest.param("sse", "raises", 200, None, False, id="sse_failure"),
        pytest.param("sse", "stalls", 200, None, False, id="sse_hard_cap"),
    ],
)
def test_what_follows_done_ends_the_request_only_where_the_client_lacks_its_answer(
    monkeypatch, search_settings, transport, after_done, status, error_code, timed_out
):
    """An SSE client already holds `done`. A buffered client holds nothing yet."""
    search_settings(request_timeout_s=0.05, finalise_grace_s=0.05)

    async def _pipeline(*_args, **_kwargs):
        yield ResponseEvent(response=_resolution([_NO_DATA]))
        yield _done()
        if after_done == "raises":
            raise _BOOM
        await asyncio.sleep(5)

    monkeypatch.setattr("search.engine.core._resolve_pipeline_events", _pipeline)
    headers = {"Accept": "text/event-stream"} if transport == "sse" else {}

    with resolve_log_lines() as lines:
        resp = _client().post("/api/search/resolve", json=_RAW_BODY, headers=headers)

    assert resp.status_code == status
    [logged] = lines
    assert logged["outcome"] == "no_data"
    assert logged["error_code"] == error_code
    assert logged["timed_out"] is timed_out


def test_a_failure_in_the_route_s_own_work_after_the_pipeline_reads_on_the_line(monkeypatch):
    def _failing_response(*_args, **_kwargs):
        raise _BOOM

    monkeypatch.setattr("search.engine.v1.routes.JSONResponse", _failing_response)

    with resolve_log_lines() as lines:
        resp = _client().post("/api/search/resolve", json=_RAW_BODY)

    assert resp.status_code == 500
    [logged] = lines
    assert logged["outcome"] is not None
    assert logged["error_code"] == "internal_error"


def test_a_failure_classification_cannot_finish_still_reads_as_a_failure(monkeypatch):
    def _broken(_exc):
        raise ValueError("no classification")

    async def _pipeline(*_args, **_kwargs):
        raise _BOOM
        yield  # pragma: no cover - makes this an async generator

    monkeypatch.setattr("search.engine.v1.routes.served_problem", _broken)
    monkeypatch.setattr("search.engine.core._resolve_pipeline_events", _pipeline)

    with resolve_log_lines() as lines:
        resp = _client().post("/api/search/resolve", json=_RAW_BODY)

    assert resp.status_code == 500
    [logged] = lines
    assert logged["error_code"] == "internal_error"


@pytest.mark.parametrize("transport", ["buffered", "sse"])
def test_a_log_line_that_raises_leaves_the_response_standing(monkeypatch, transport):
    def _raising_log_line(*_args, **_kwargs):
        raise ValueError("simulated log failure")

    monkeypatch.setattr("search.engine.core._log_resolve", _raising_log_line)
    headers = {"Accept": "text/event-stream"} if transport == "sse" else {}

    resp = _client().post("/api/search/resolve", json=_RAW_BODY, headers=headers)

    assert resp.status_code == 200
    if transport == "sse":
        assert parse_sse(resp.text)[-1][0] == "done"


def test_a_frame_that_cannot_serialise_ends_the_stream_with_the_error_it_logs(monkeypatch):
    def _failing_serialize(event):
        if event.kind == "interpretation":
            raise ValueError("no frame")
        return serialize_sse(event)

    monkeypatch.setattr("search.engine.v1.routes.serialize_sse", _failing_serialize)

    with resolve_log_lines() as lines:
        resp = _client().post(
            "/api/search/resolve", json=_RAW_BODY, headers={"Accept": "text/event-stream"}
        )

    assert parse_sse(resp.text)[-1][1]["code"] == "internal_error"
    [logged] = lines
    assert logged["error_code"] == "internal_error"


@pytest.mark.parametrize(
    ("stream", "unserialisable"),
    [
        pytest.param(_empty, False, id="empty"),
        pytest.param(_child_cancelled, False, id="child-cancelled"),
        pytest.param(lambda: _raising(_BOOM), True, id="error-event-unserialisable"),
    ],
)
def test_a_stream_with_no_terminal_event_ends_on_the_catch_all(
    monkeypatch, stream, unserialisable: bool
):
    def _failing_serialize(event):
        raise ValueError("no frame")

    if unserialisable:
        monkeypatch.setattr("search.engine.v1.routes.serialize_sse", _failing_serialize)
    record = ResolveRecord()

    async def _run() -> list[str]:
        body = _event_source(
            stream(),
            hard_deadline=time.monotonic() + 60,
            record=record,
            line=resolve_line(_RAW, record, caller=None, transport="sse", served_code=_served_code),
        )
        # A body that never ends would hang the run, so a missing catch-all fails here.
        return await asyncio.wait_for(_collect(body), timeout=5)

    with resolve_log_lines() as lines:
        frames = asyncio.run(_run())

    [(event, payload)] = parse_sse("".join(frames))
    assert (event, payload["code"], payload["trace_id"]) == ("error", "internal_error", _TRACE_ID)
    ErrorEvent.model_validate(payload)
    assert record.delivered is True
    [logged] = lines
    assert logged["error_code"] == "internal_error"


def test_the_heartbeat_stops_with_the_producer_while_a_client_stalls():
    record = ResolveRecord()

    async def _stream():
        yield _done()

    async def _run() -> set[str]:
        body = _event_source(
            _stream(),
            hard_deadline=time.monotonic() + 60,
            record=record,
            line=resolve_line(_RAW, record, caller=None, transport="sse", served_code=_served_code),
        )
        await anext(body)
        for _ in range(5):
            await asyncio.sleep(0)
        running = {task.get_coro().__name__ for task in asyncio.all_tasks() if not task.done()}
        await body.aclose()
        return running

    with resolve_log_lines():
        assert "heartbeat" not in asyncio.run(_run())


def test_a_client_gone_before_done_left_reads_cancelled_under_the_request_trace_id():
    """The pipeline finished, but `done` never left. The closing body runs outside the
    request's context, as an abandoned response body does."""
    record = ResolveRecord()
    formatted = io.StringIO()
    handler = logging.StreamHandler(formatted)
    handler.setFormatter(JsonFormatter(project="p"))

    async def _stream():
        record.response = _resolution([_NO_DATA])
        yield ResponseEvent(response=record.response)
        record.done = _done()
        yield record.done

    async def _run() -> None:
        body = _event_source(
            _stream(),
            hard_deadline=time.monotonic() + 60,
            record=record,
            line=resolve_line(_RAW, record, caller=None, transport="sse", served_code=_served_code),
        )
        identity_token = set_delivery_identity(
            replace(UNRESOLVED_IDENTITY, surface=DeliverySurface.studio, turn_id=_TURN_ID)
        )
        try:
            await anext(body)
        finally:
            reset_delivery_identity(identity_token)
        await anext(body)
        token = set_trace_id("another-request")
        cloud_token = set_cloud_trace_id(None)
        try:
            await body.aclose()
        finally:
            reset_cloud_trace_id(cloud_token)
            reset_trace_id(token)

    logger = logging.getLogger("search.engine.core")
    logger.addHandler(handler)
    cloud_token = set_cloud_trace_id("cloud-trace")
    try:
        with resolve_log_lines() as lines:
            asyncio.run(_run())
    finally:
        reset_cloud_trace_id(cloud_token)
        logger.removeHandler(handler)

    [logged] = lines
    assert logged["error_code"] == "cancelled"
    assert logged["trace_id"] == _TRACE_ID
    assert logged["surface"] == "studio"
    assert logged["turn_id"] == _TURN_ID
    assert json.loads(formatted.getvalue())[TRACE_FIELD] == "projects/p/traces/cloud-trace"


def test_a_client_gone_once_done_left_reads_clean_while_the_pipeline_unwinds():
    record = ResolveRecord()
    unwinding = asyncio.Event()

    async def _stream():
        record.done = _done()
        try:
            yield record.done
        finally:
            unwinding.set()
            await asyncio.sleep(60)

    async def _drain() -> None:
        body = _event_source(
            _stream(),
            hard_deadline=time.monotonic() + 60,
            record=record,
            line=resolve_line(_RAW, record, caller=None, transport="sse", served_code=_served_code),
        )
        async for _frame in body:
            pass

    async def _run() -> None:
        task = asyncio.create_task(_drain())
        await unwinding.wait()
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    with resolve_log_lines() as lines:
        asyncio.run(_run())

    [logged] = lines
    assert logged["error_code"] is None


def _client() -> TestClient:
    graph = FakeGraph()
    app = search_app(graph=graph, resolver=make_resolver(graph), llm=FakeLLM(), sdmx=EMPTY_SDMX)
    return TestClient(app, raise_server_exceptions=False)
