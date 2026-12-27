"""Legacy HTTP assertions retained for rollback."""

from unittest.mock import patch

from fastapi.testclient import TestClient

import tests.apis.search.test_response_cache_sse_bundle as shared
from search.engine.app import create_app
from search.engine.deps import SEARCH_DEPS_SLOT
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.test_place_options_trailing import (
    fertility_kenya_materialise_with_population,
)
from tests.apis.search.test_response_cache_sse_bundle import (
    _QUERY,
    _SUBMIT_OPTIONS,
    _replays,
    _sse_frames,
)
from tests.fixtures import FakeGraph, FakeLLM, PinnedDatetime, make_resolver

pytestmark = shared.pytestmark
_unhurried_place_options = shared._unhurried_place_options
_one_kenya_materialise = shared._one_kenya_materialise
kenya_bundle = shared.kenya_bundle


def test_the_sse_route_serves_an_identical_request_from_the_cache() -> None:
    materialise_graph, materialise_sdmx = fertility_kenya_materialise_with_population()
    graph = FakeGraph()
    app = create_app(
        graph=graph,
        resolver=make_resolver(graph),
        llm=FakeLLM(),
        sdmx=FakeSdmxClient(),
        materialise_graph=materialise_graph,
        materialise_sdmx=materialise_sdmx,
    )
    body = {
        "schema_version": 1,
        "input": {"kind": "raw_text", "query": _QUERY},
        "response_options": _SUBMIT_OPTIONS,
    }
    with (
        TestClient(app, raise_server_exceptions=False) as client,
        patch("dfo_apis.search.runtime.durable_memo.datetime", PinnedDatetime),
    ):
        cache = getattr(app.state, SEARCH_DEPS_SLOT.name).response_cache
        runs = []
        for _ in range(2):
            resp = client.post(
                "/api/search/resolve", json=body, headers={"Accept": "text/event-stream"}
            )
            assert resp.status_code == 200
            runs.append(_sse_frames(resp.text))
    first, second = (r[[f["kind"] for f in r].index("response") :] for r in runs)
    assert "place_options" in [f["kind"] for f in first]
    assert cache.stats().hits == 1
    assert _replays(first, second)
