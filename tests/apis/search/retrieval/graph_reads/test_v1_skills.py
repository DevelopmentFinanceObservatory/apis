"""Legacy HTTP assertions retained for rollback."""

from fastapi.testclient import TestClient

import tests.apis.search.retrieval.graph_reads.test_skills as shared
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._search_app import search_app
from tests.fixtures import FakeGraph, FakeLLM, make_resolver

pytestmark = shared.pytestmark


def test_skills_field_appears_in_the_published_response_schema():
    resp = _schema_client().get("/api/search/json-schema")
    assert resp.status_code == 200
    resolution_schema = resp.json()["response"]["$defs"]["Resolution"]
    assert "skills" in resolution_schema["properties"]


def _schema_client() -> TestClient:
    app = search_app(
        graph=FakeGraph(),
        resolver=make_resolver(FakeGraph()),
        llm=FakeLLM(),
        sdmx=FakeSdmxClient(),
    )
    return TestClient(app, raise_server_exceptions=True)
