"""Legacy HTTP assertions retained for rollback."""

from unittest.mock import patch

from fastapi.testclient import TestClient

import tests.apis.search.test_coverage_evidence as shared
from tests.apis.search.support._harness import materialise_double_from_obs, parse_sse, sdmx_double
from tests.apis.search.support._search_app import search_app
from tests.apis.search.test_coverage_evidence import (
    _IND_OBS,
)
from tests.apis.search.test_parts_shape import ETHIOPIA_POP_OBS
from tests.apis.search.test_v1_parts_shape import mixed_obs_app, post_mixed_sse
from tests.fixtures import FakeGraph, FakeLLM, PinnedDatetime, _load_json, make_resolver

pytestmark = shared.pytestmark


def test_sse_response_carries_facet_metadata_while_trailing_event_has_series():
    """A streaming `response` event ships before any observation fetch, so its
    coverage stays `facet_metadata`; the trailing `observations` event carries
    the delivered series for the same spec."""
    graph = FakeGraph(obs=_IND_OBS)
    materialise_graph, materialise_sdmx = materialise_double_from_obs(_IND_OBS)
    app = search_app(
        graph=graph,
        resolver=make_resolver(graph),
        llm=FakeLLM(),
        sdmx=sdmx_double(),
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

    response_idx = event_types.index("response")
    obs_idxs = [i for i, ev in enumerate(event_types) if ev == "observations"]
    assert obs_idxs, "expected a trailing observations event"

    response_payload = frames[response_idx][1]["response"]
    response_coverage = response_payload["parts"][0]["spec"]["resolved"]["coverage"]
    assert response_coverage["kind"] == "exact"
    assert response_coverage["evidence"] == "facet_metadata"

    trailing = frames[obs_idxs[0]][1]["observations"]
    assert trailing["series"], "the trailing event must carry the delivered series"
    assert trailing["total_obs"] == 3


def test_sse_response_carries_no_observed_evidence_across_a_mixed_response():
    """The response event carries facet metadata, even for a definite part whose preview has data.
    A trailing observation event confirms that the series was fetched.
    """
    default_obs = _load_json("graph_obs.json")
    graph = FakeGraph(obs={**default_obs, **ETHIOPIA_POP_OBS})
    materialise_graph, materialise_sdmx = materialise_double_from_obs(ETHIOPIA_POP_OBS)
    frames = post_mixed_sse(mixed_obs_app(graph, materialise_graph, materialise_sdmx))
    event_types = [ev for ev, _ in frames]
    response_idx = event_types.index("response")
    parts = frames[response_idx][1]["response"]["parts"]
    statuses = [part["status"] for part in parts]
    assert "definite" in statuses and "candidates" in statuses, (
        f"the fixture must produce a mixed response, got {statuses}"
    )

    exact = [
        part["spec"]["resolved"]["coverage"]
        for part in parts
        if part.get("spec", {}).get("resolved", {}).get("coverage", {}).get("kind") == "exact"
    ]
    assert exact, "expected at least one exact coverage on the response event"
    assert all(cov["evidence"] == "facet_metadata" for cov in exact), (
        f"no SSE response-event coverage may read 'observed'; got {exact}"
    )

    trailing = [
        frames[i][1]["observations"] for i, (ev, _) in enumerate(frames) if ev == "observations"
    ]
    assert any(obs["series"] for obs in trailing), (
        "the definite part's preview must deliver a series, or the assertion above is vacuous"
    )
