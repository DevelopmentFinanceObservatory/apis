"""Legacy HTTP assertions retained for rollback."""

from unittest.mock import patch

from fastapi.testclient import TestClient

import tests.apis.search.test_observations_e2e_buffered_sse as shared
from search.engine.core import resolve_async
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import parse_sse, run_pinned, with_member_arcs
from tests.apis.search.support._search_app import search_app
from tests.apis.search.test_observations_e2e_buffered_sse import (
    _IND_OBS,
    _india_materialise_double,
    _india_materialise_double_with_axes_confirmed,
    _india_request,
)
from tests.fixtures import FakeGraph, FakeLLM, PinnedDatetime, make_resolver

pytestmark = shared.pytestmark


def test_sse_streams_trailing_observations_event_and_response_stays_null():
    """SSE emits observations between `response` and `done`, while the
    serialized response omits them. Check the wire payload because
    `model_copy(update=...)` does not validate nesting.
    """
    graph = FakeGraph(obs=_IND_OBS)
    materialise_graph, materialise_sdmx = _india_materialise_double()
    app = search_app(
        graph=graph,
        resolver=make_resolver(graph),
        llm=FakeLLM(),
        sdmx=FakeSdmxClient(observations={}, availability={}),
        materialise_graph=materialise_graph,
        materialise_sdmx=materialise_sdmx,
    )
    client = TestClient(app, raise_server_exceptions=False)
    with patch("dfo_apis.search.runtime.durable_memo.datetime", PinnedDatetime):
        resp = client.post(
            "/api/search/resolve",
            json={
                "input": {"kind": "raw_text", "query": "total population India"},
                "response_options": {"include_observations": True},
            },
            headers={"Accept": "text/event-stream"},
        )
    assert resp.status_code == 200
    frames = parse_sse(resp.text)
    event_types = [ev for ev, _ in frames]

    assert "observations" in event_types
    response_idx = event_types.index("response")
    done_idx = event_types.index("done")
    obs_idxs = [i for i, ev in enumerate(event_types) if ev == "observations"]
    assert obs_idxs, "expected at least one trailing observations event"
    assert all(response_idx < i < done_idx for i in obs_idxs), (
        f"observations events must fall strictly between response ({response_idx}) "
        f"and done ({done_idx}); got observations at {obs_idxs}"
    )

    obs_payload = frames[obs_idxs[0]][1]["observations"]
    assert obs_payload["total_obs"] == 3
    assert obs_payload["truncated"] is False

    response_payload = frames[response_idx][1]["response"]
    assert "observations" not in response_payload["parts"][0]["spec"]["resolved"]


def test_sse_observations_default_off():
    graph = FakeGraph(obs=_IND_OBS)
    materialise_graph, materialise_sdmx = _india_materialise_double()
    app = search_app(
        graph=graph,
        resolver=make_resolver(graph),
        llm=FakeLLM(),
        sdmx=FakeSdmxClient(observations={}, availability={}),
        materialise_graph=materialise_graph,
        materialise_sdmx=materialise_sdmx,
    )
    client = TestClient(app, raise_server_exceptions=False)
    with patch("dfo_apis.search.runtime.durable_memo.datetime", PinnedDatetime):
        resp = client.post(
            "/api/search/resolve",
            json={"input": {"kind": "raw_text", "query": "total population India"}},
            headers={"Accept": "text/event-stream"},
        )
    assert resp.status_code == 200
    frames = parse_sse(resp.text)
    assert "observations" not in [event_type for event_type, _ in frames]


def test_resubmit_sse_streams_trailing_observations_event():
    """A resubmitted identity over SSE defers to a trailing observations event, same as raw_text."""
    graph = FakeGraph(obs=_IND_OBS)
    materialise_graph, materialise_sdmx = _india_materialise_double_with_axes_confirmed()
    base = run_pinned(
        resolve_async(
            _india_request(),
            identity_version="spec1",
            graph=graph,
            llm=FakeLLM(),
            sdmx=FakeSdmxClient(observations={}, availability={}),
            materialise_graph=materialise_graph,
            materialise_sdmx=materialise_sdmx,
        )
    ).parts[0]
    assert base.status == "definite"
    spec = base.spec

    app = search_app(
        graph=graph,
        resolver=make_resolver(graph),
        llm=FakeLLM(),
        sdmx=FakeSdmxClient(observations={}, availability={}),
        materialise_graph=with_member_arcs(materialise_graph, graph),
        materialise_sdmx=materialise_sdmx,
    )
    client = TestClient(app, raise_server_exceptions=False)
    resp = client.post(
        "/api/search/resolve",
        json={
            "input": {
                "kind": "dataset_resubmit",
                "entries": [
                    {
                        "entry_kind": "identity",
                        "variable_text": "a resubmitted identity",
                        "identity": spec.definition.identity.model_dump(mode="json"),
                    }
                ],
            },
            "response_options": {"include_observations": True},
        },
        headers={"Accept": "text/event-stream"},
    )
    assert resp.status_code == 200
    frames = parse_sse(resp.text)
    event_types = [ev for ev, _ in frames]
    assert "observations" in event_types
    response_idx = event_types.index("response")
    done_idx = event_types.index("done")
    obs_idx = event_types.index("observations")
    assert response_idx < obs_idx < done_idx
    response_payload = frames[response_idx][1]["response"]
    assert "observations" not in response_payload["parts"][0]["spec"]["resolved"]
