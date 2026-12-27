"""Legacy HTTP assertions retained for rollback."""

from fastapi.testclient import TestClient

import search.engine.app as app_module
import tests.apis.search.test_search_deps as shared
from dfo_data_tools.platform.generation.fake import FakeGeneration
from search.engine.deps import SEARCH_DEPS_SLOT
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.fixtures import FakeGraph, FakeLLM, make_resolver

pytestmark = shared.pytestmark


def test_request_before_the_lifespan_refuses_503():
    """No lifespan entered and nothing injected: the same refusal a request
    reaching the graph client's absence gets."""
    client = TestClient(app_module.create_app(), raise_server_exceptions=False)

    resp = client.post("/api/search/resolve", json={"input": {"kind": "raw_text", "query": "gdp"}})

    assert resp.status_code == 503
    body = resp.json()
    assert body["code"] == "service_unavailable"
    assert body["retryable"] is True


def test_two_sequential_lifespan_entries_each_publish_and_clear_the_bundle():
    graph = FakeGraph()
    app = app_module.create_app(
        graph=graph,
        resolver=make_resolver(graph),
        llm=FakeLLM(),
        sdmx=FakeSdmxClient(),
        skills_index=object(),  # type: ignore[arg-type]  # never read by /json-schema
        generation=FakeGeneration(),
    )
    for _ in range(2):
        with TestClient(app, raise_server_exceptions=False) as client:
            assert hasattr(app.state, SEARCH_DEPS_SLOT.name)
            assert client.get("/api/search/json-schema").status_code == 200
        assert not hasattr(app.state, SEARCH_DEPS_SLOT.name)
