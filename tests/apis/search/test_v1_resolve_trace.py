"""Pins the Langfuse trace `queue_resolve_trace` queues for each resolve a route runs, and the
`trace` field of the `resolve` log line."""

from __future__ import annotations

import asyncio
import time
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from dfo_apis.search.models.outcomes import (
    NoData,
)
from dfo_apis.search.models.request import (
    DatasetResubmitInput,
    ResolveRequest,
    ResubmitPlaceholderEntry,
)
from dfo_apis.search.models.response import (
    NoDataPart,
    Resolution,
)
from dfo_data_tools.platform.telemetry.trace import reset_trace_id, set_trace_id
from dfo_data_tools.platform.wire.caller import (
    UNRESOLVED_IDENTITY,
    DeliverySurface,
    reset_delivery_identity,
    set_delivery_identity,
)
from search.engine import resolve_trace
from search.engine.core import ResolveRecord, resolve_line
from search.engine.envelope import make_diagnostics, make_query_echo
from search.engine.events import ResponseEvent
from search.engine.v1.routes import _event_source, _served_code
from tests.apis.search.support._harness import EMPTY_SDMX, make_request, resolve_log_lines
from tests.apis.search.support._search_app import search_app
from tests.apis.search.test_resolve_trace import (
    _drain,
    _never,
)
from tests.apis.search.test_resolve_trace import (
    exported as exported,
)
from tests.apis.search.test_resolve_trace import (
    held_worker as held_worker,
)
from tests.fixtures import FakeGraph, FakeLLM, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_TRACE_ID = "0123456789abcdef0123456789abcdef"
_KEYS = {"LANGFUSE_PUBLIC_KEY": "pk-test", "LANGFUSE_SECRET_KEY": "sk-test"}
_ON = {**_KEYS, "SEARCH_TRACE_ENABLED": "true"}
_ENV_VARS = (*_KEYS, "SEARCH_TRACE_ENABLED")
_RESUBMIT = ResolveRequest(
    input=DatasetResubmitInput(
        entries=[
            ResubmitPlaceholderEntry(
                variable_text="aid", status="no_data", reason="variable_not_resolved"
            )
        ]
    )
)


@pytest.mark.parametrize("cancelled", ["in_block", "in_wait", "closed_body"])
def test_a_cancelled_request_queues_its_trace_without_waiting(monkeypatch, held_worker, cancelled):
    monkeypatch.setattr(resolve_trace, "EXPORT_WAIT_S", 30.0)
    record = ResolveRecord()

    def _line():
        return resolve_line(
            make_request("aid to Kenya"),
            record,
            caller=None,
            transport="sse",
            served_code=_served_code,
        )

    async def _request() -> None:
        if cancelled == "closed_body":

            async def _stream():
                no_data = NoDataPart(status="no_data", no_data=NoData(reason="entity_not_resolved"))
                yield ResponseEvent(
                    response=Resolution(
                        query_echo=make_query_echo("aid to Kenya", extract_skipped=False),
                        diagnostics=make_diagnostics("test-build", [], {}, 5),
                        parts=[no_data],
                    )
                )
                await _never()

            body = _event_source(
                _stream(), hard_deadline=time.monotonic() + 60, record=record, line=_line()
            )
            await anext(body)
            await body.aclose()
            return
        async with _line():
            if cancelled == "in_block":
                await _never()

    async def _run() -> None:
        task = asyncio.create_task(_request())
        if cancelled != "closed_body":
            # Long enough to reach the block, or the wait past it.
            await asyncio.sleep(0.05)
            task.cancel()
        # A request that waited for the held export would hang here.
        await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), timeout=2)

    trace_token = set_trace_id(_TRACE_ID)
    identity_token = set_delivery_identity(
        replace(UNRESOLVED_IDENTITY, surface=DeliverySurface.website)
    )
    try:
        with resolve_log_lines() as lines:
            asyncio.run(_run())
    finally:
        reset_delivery_identity(identity_token)
        reset_trace_id(trace_token)

    [logged] = lines
    assert logged["trace"] == "queued"


@pytest.mark.parametrize("transport", ["buffered", "sse"])
def test_a_failing_langfuse_client_leaves_the_resolve_standing(monkeypatch, transport):
    for name, value in _ON.items():
        monkeypatch.setenv(name, value)
    calls: list[str] = []

    def _failing_client():
        calls.append("client")
        raise RuntimeError("langfuse down")

    monkeypatch.setattr(resolve_trace, "_client", _failing_client)
    # The test app vouches for no caller, so the request is named as the website's.
    website = replace(UNRESOLVED_IDENTITY, surface=DeliverySurface.website)
    monkeypatch.setattr("search.engine.core.current_delivery_identity", lambda: website)
    graph = FakeGraph()
    app = search_app(graph=graph, resolver=make_resolver(graph), llm=FakeLLM(), sdmx=EMPTY_SDMX)
    headers = {"Accept": "text/event-stream"} if transport == "sse" else {}

    with resolve_log_lines() as lines:
        resp = TestClient(app, raise_server_exceptions=False).post(
            "/api/search/resolve",
            json={"input": {"kind": "raw_text", "query": "fertility rate in Kenya"}},
            headers=headers,
        )

    _drain()
    assert resp.status_code == 200
    [logged] = lines
    assert logged["error_code"] is None
    assert logged["trace"] == "failed"
    assert calls == ["client"]
