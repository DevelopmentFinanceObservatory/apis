"""Legacy HTTP assertions retained for rollback."""

from fastapi.testclient import TestClient

import tests.apis.search.retrieval.materialise.test_option_coverage as shared
from tests.apis.search.retrieval.materialise.test_option_coverage import (
    _parse_sse,
    fertility_kenya_materialise,
)
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._search_app import search_app
from tests.fixtures import FakeGraph, FakeLLM, PinnedDatetime, make_resolver

pytestmark = shared.pytestmark


def test_sse_streams_trailing_slot_options_after_response_before_done():
    """SSE coverage arrives in trailing `slot_options` events.

    The response payload keeps its own uncovered options."""
    from unittest.mock import patch

    materialise_graph, materialise_sdmx = fertility_kenya_materialise()
    app = search_app(
        graph=FakeGraph(),
        resolver=make_resolver(FakeGraph()),
        llm=FakeLLM(),
        sdmx=FakeSdmxClient(),
        materialise_graph=materialise_graph,
        materialise_sdmx=materialise_sdmx,
    )
    client = TestClient(app, raise_server_exceptions=False)
    with patch("dfo_apis.search.runtime.durable_memo.datetime", PinnedDatetime):
        resp = client.post(
            "/api/search/resolve",
            json={
                "input": {"kind": "raw_text", "query": "fertility rate in Kenya"},
                "response_options": {"include_option_coverage": True},
            },
            headers={"Accept": "text/event-stream"},
        )
    assert resp.status_code == 200
    frames = _parse_sse(resp.text)
    event_types = [ev for ev, _ in frames]

    assert "response" in event_types
    assert "slot_options" in event_types
    response_idx = event_types.index("response")
    done_idx = event_types.index("done")
    slot_options_idxs = [i for i, ev in enumerate(event_types) if ev == "slot_options"]
    assert slot_options_idxs, "expected at least one trailing slot_options event"
    assert all(response_idx < i < done_idx for i in slot_options_idxs), (
        f"slot_options events must fall strictly between response ({response_idx}) "
        f"and done ({done_idx}); got slot_options at {slot_options_idxs}"
    )

    # The event carries probe results.
    slot_options_payload = frames[slot_options_idxs[0]][1]
    covered = [o for o in slot_options_payload["options"] if o.get("coverage") is not None]
    assert covered, "trailing slot_options event must carry real coverage"

    # response's own Spec.resolved.slot_options stays untouched -- byte-identical
    # to the buffered JSON body regardless of the trailing enrichment.
    response_payload = frames[response_idx][1]["response"]
    spec = response_payload["parts"][0]["spec"]
    resolved = spec["resolved"]
    assert all(
        o.get("coverage") is None for so in resolved["slot_options"] for o in so["options"]
    ), "response event's Spec.resolved.slot_options must stay uncovered"


def test_sse_without_include_option_coverage_never_probes():
    """SSE coverage probes run only when `include_option_coverage` is true."""
    app = search_app(
        graph=FakeGraph(), resolver=make_resolver(FakeGraph()), llm=FakeLLM(), sdmx=FakeSdmxClient()
    )
    client = TestClient(app, raise_server_exceptions=False)
    resp = client.post(
        "/api/search/resolve",
        json={"input": {"kind": "raw_text", "query": "health ODA grants to Ethiopia"}},
        headers={"Accept": "text/event-stream"},
    )
    assert resp.status_code == 200
    event_types = [ev for ev, _ in _parse_sse(resp.text)]
    assert "response" in event_types
    assert "slot_options" not in event_types
