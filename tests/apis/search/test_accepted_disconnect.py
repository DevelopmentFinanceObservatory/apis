"""A client can leave after accepted, before the first upstream read."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from functools import partial
from unittest.mock import AsyncMock, MagicMock

import pytest
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import StreamingResponse

from dfo_apis.search.models.request import ResolveRequest
from dfo_apis.search.retrieval.clients.graph import UN_REFUSED
from dfo_apis.search.retrieval.clients.graph_client import LiveGraphClient
from dfo_apis.search.runtime.errors import GraphDeadlineFailure, GraphInfraError
from search.engine.deps import SearchDeps
from search.engine.v1.routes import resolve
from tests.apis.search.support._harness import resolve_log_lines


def test_disconnect_after_accepted_logs_once_without_starting_pipeline(search_settings):
    search_settings(stream_accepted=True)
    deps = MagicMock(spec=SearchDeps)
    deps.generation.refresh_if_stale = AsyncMock()
    body = ResolveRequest.model_validate({"input": {"kind": "raw_text", "query": "education aid"}})
    request = Request(
        {"type": "http", "app": Starlette(), "headers": [(b"accept", b"text/event-stream")]}
    )

    async def disconnect() -> None:
        response = await resolve(body, request, deps)
        assert isinstance(response, StreamingResponse)
        stream = response.body_iterator
        assert isinstance(stream, AsyncGenerator)
        frame = await anext(stream)
        assert isinstance(frame, str) and frame.startswith("event: accepted\n")
        await stream.aclose()

    with resolve_log_lines() as lines:
        asyncio.run(disconnect())
    (line,) = lines
    assert line["error_code"] == "cancelled"
    deps.generation.refresh_if_stale.assert_not_awaited()


@pytest.mark.parametrize(
    ("failure", "resolved"),
    [(GraphDeadlineFailure, None), (partial(GraphInfraError, upstream_status=403), UN_REFUSED)],
    ids=["deadline", "refused"],
)
def test_a_failed_un_resolve_says_if_it_may_answer_later_and_does_not_log_the_query(
    caplog, failure, resolved
):
    client = MagicMock(spec=LiveGraphClient)
    query = "sensitive-question-marker"
    client._client = MagicMock()
    client._client.resolve_indicators.side_effect = failure(query)
    assert LiveGraphClient._resolve_un(client, query, deadline=1) is resolved
    assert "UN System Data Commons resolve failed" in caplog.text
    assert query not in caplog.text
