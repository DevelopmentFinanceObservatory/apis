"""Legacy HTTP assertions retained for rollback."""


class TestIdentityVersionRefusal:
    """An unminted identity version returns `unsupported_schema_version` with status 422."""

    def _client(self):
        from fastapi.testclient import TestClient

        from tests.apis.search.support._harness import EMPTY_SDMX
        from tests.apis.search.support._search_app import search_app
        from tests.fixtures import FakeGraph, FakeLLM, make_resolver

        graph = FakeGraph()
        app = search_app(graph=graph, resolver=make_resolver(graph), llm=FakeLLM(), sdmx=EMPTY_SDMX)
        return TestClient(app, raise_server_exceptions=False)

    def test_unminted_identity_version_refuses_422(self):
        client = self._client()
        resp = client.post(
            "/api/search/resolve",
            json={
                "input": {
                    "kind": "dataset_resubmit",
                    "entries": [
                        {
                            "entry_kind": "identity",
                            "variable_text": "a resubmitted identity",
                            "identity": {
                                "identity_version": "spec2",
                                "shape": {"kind": "statvar_schema", "population_type": "sh1"},
                                "slots": [],
                                "entities": {},
                                "requested_window": {"kind": "all"},
                            },
                        }
                    ],
                }
            },
        )
        assert resp.status_code == 422
        body = resp.json()
        assert body["code"] == "unsupported_schema_version"
        assert body["pointer"] == "/input/entries/0/identity/identity_version"

    def test_schema_version_refusal_still_points_at_top_level(self):
        """Regression: the schema_version case keeps its own pointer even
        though the check also matches identity_version by loc suffix."""
        client = self._client()
        resp = client.post(
            "/api/search/resolve",
            json={"schema_version": 2, "input": {"kind": "raw_text", "query": "test"}},
        )
        assert resp.status_code == 422
        body = resp.json()
        assert body["code"] == "unsupported_schema_version"
        assert body["pointer"] == "/schema_version"


class TestSchemaPublishesResolved:
    def test_response_schema_carries_resolved_spec_and_parts(self):
        from fastapi.testclient import TestClient

        from tests.apis.search.support._harness import EMPTY_SDMX
        from tests.apis.search.support._search_app import search_app
        from tests.fixtures import FakeGraph, FakeLLM, make_resolver

        graph = FakeGraph()
        app = search_app(graph=graph, resolver=make_resolver(graph), llm=FakeLLM(), sdmx=EMPTY_SDMX)
        client = TestClient(app, raise_server_exceptions=False)

        resp = client.get("/api/search/json-schema")
        assert resp.status_code == 200
        body = resp.json()
        defs = body["response"]["$defs"]

        assert "ResolvedSpec" in defs
        assert "inapplicable_slots" in defs["ResolvedSpec"]["properties"]

        assert "parts" in defs["Resolution"]["properties"]

        definite_part = defs["DefinitePart"]
        assert "spec" in definite_part["properties"]
        assert "spec" in definite_part["required"]
