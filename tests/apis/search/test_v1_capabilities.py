"""Legacy HTTP assertions retained for rollback."""

import pytest
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

import tests.apis.search.test_capabilities as shared
from dfo_apis.search.models.capability_schema import schema_payload
from dfo_apis.search.runtime.config import settings
from search.engine.capabilities import build_capabilities
from search.engine.codes import CODE_CATALOG
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._search_app import search_app
from tests.fixtures import FakeGraph, FakeLLM, make_resolver

pytestmark = shared.pytestmark


@pytest.fixture
def capabilities_body() -> dict:
    response = make_client().get("/api/search/capabilities")
    assert response.status_code == 200
    return response.json()


class TestPerDoorLivenessMatchesEnforcement:
    """The published liveness flag for each door must match what /resolve
    actually does for that door -- not just what the document claims.
    """

    def test_parsed_door_marked_live_and_actually_resolves(self, capabilities_body):
        doors = {d["name"]: d["live"] for d in capabilities_body["doors"]}
        assert doors["parsed"] is True

        client = make_client()
        resp = client.post(
            "/api/search/resolve",
            json={"input": {"kind": "parsed", "parts": [{"variable_text": "x"}]}},
        )
        assert resp.status_code == 200

    def test_raw_text_door_marked_live_and_actually_resolves(self, capabilities_body):
        doors = {d["name"]: d["live"] for d in capabilities_body["doors"]}
        assert doors["raw_text"] is True

        client = make_client()
        resp = client.post(
            "/api/search/resolve",
            json={"input": {"kind": "raw_text", "query": "health ODA grants from USA to Ethiopia"}},
        )
        assert resp.status_code == 200

    def test_options_door_advertised_and_reachable(self, capabilities_body):
        # Callers route on liveness, so this door must be advertised and mounted.
        doors = {d["name"]: d["live"] for d in capabilities_body["doors"]}
        assert doors["options"] is True

        client = make_client()
        assert client.post("/api/search/options", json={}).status_code != 404

    def test_stated_scope_door_advertised_and_reachable(self, capabilities_body):
        doors = {d["name"]: d["live"] for d in capabilities_body["doors"]}
        assert doors["stated_scope"] is True

        client = make_client()
        assert client.post("/api/search/stated-scope", json={"texts": []}).status_code == 200


class TestCapabilityVersionAgreesEverywhere:
    """/capabilities, a problem body, and a resolved.trace must all carry the
    identical capability_version -- the same token, not merely the same shape.
    """

    def test_agrees_with_a_problem_body(self, capabilities_body):
        client = make_client()
        resp = client.post(
            "/api/search/resolve",
            json={"input": {"kind": "raw_text", "query": "x" * (settings().max_query_chars + 1)}},
        )
        assert resp.status_code == 422
        assert resp.json()["capability_version"] == capabilities_body["capability_version"]

    def test_agrees_with_a_resolved_trace(self, capabilities_body):
        client = make_client()
        resp = client.post(
            "/api/search/resolve",
            json={"input": {"kind": "raw_text", "query": "fertility rate in Kenya"}},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "definite"
        trace_version = body["parts"][0]["spec"]["resolved"]["trace"]["capability_version"]
        assert trace_version == capabilities_body["capability_version"]


def make_client() -> TestClient:
    # Bare FakeSdmxClient() loads a real Health-ODAGrants/USA/Ethiopia facet
    # (df-01's combo) -- TestCapabilityVersionAgreesEverywhere posts that exact
    # dev-finance query and needs a "definite" resolve, not just a live-network
    # non-crash.
    app = search_app(
        graph=FakeGraph(),
        resolver=make_resolver(FakeGraph()),
        llm=FakeLLM(),
        sdmx=FakeSdmxClient(),
    )
    return TestClient(app, raise_server_exceptions=False)


class TestCodesEndpoint:
    def test_known_code_dereferences(self):
        client = make_client()
        resp = client.get("/codes/query_too_long")
        assert resp.status_code == 200
        body = resp.json()
        title, detail = CODE_CATALOG["query_too_long"]
        assert body["code"] == "query_too_long"
        assert body["title"] == title
        assert body["detail"] == detail

    def test_every_problem_type_uri_dereferences(self):
        # Every code in CODE_CATALOG is a real problem `type` target
        # (ProblemDetails.type == f"/codes/{code}"); each must resolve.
        client = make_client()
        for code in CODE_CATALOG:
            resp = client.get(f"/codes/{code}")
            assert resp.status_code == 200, code

    def test_flagged_match_gate_codes_dereference(self):
        """NoData.gate values are drawn from this same served registry (see
        codes.py's SEARCH_REFUSAL_CODES docstring). Each must dereference
        here like any other code."""
        client = make_client()
        for code in (
            "only_alternate_has_data",
            "no_member_has_data_at_place",
            "no_member_asserts_bound_properties",
        ):
            resp = client.get(f"/codes/{code}")
            assert resp.status_code == 200, code
            title, detail = CODE_CATALOG[code]
            body = resp.json()
            assert body["code"] == code
            assert body["title"] == title
            assert body["detail"] == detail

    def test_unknown_code_is_404_problem_shape(self):
        client = make_client()
        resp = client.get("/codes/not_a_real_code")
        assert resp.status_code == 404
        assert resp.headers["content-type"].startswith("application/problem+json")
        body = resp.json()
        assert body["code"] == "code_not_found"
        assert body["type"] == "/codes/code_not_found"


class TestSchemaAndCapabilitiesAreFrozenDocuments:
    """`/api/search/json-schema` and `/api/search/capabilities` are each served by
    a `dfo_data_tools.platform.web.static_response.FrozenJSON` built once per surface (see
    `search.engine.app.search_surface`'s `freeze_public_json` call sites), so both
    routes carry an ETag and `Cache-Control`, honor gzip negotiation and
    `If-None-Match`, and serve exactly the same JSON a plain `JSONResponse`
    of the underlying payload would.
    """

    @pytest.mark.parametrize("path", ["/api/search/json-schema", "/api/search/capabilities"])
    def test_headers_present_on_plain_get(self, path):
        client = make_client()
        resp = client.get(path, headers={"accept-encoding": "identity"})
        assert resp.status_code == 200
        assert resp.headers["cache-control"] == "public, max-age=300"
        assert resp.headers["vary"] == "Accept-Encoding, Origin"
        assert "etag" in resp.headers
        assert "content-encoding" not in resp.headers

    @pytest.mark.parametrize("path", ["/api/search/json-schema", "/api/search/capabilities"])
    def test_gzip_round_trips_to_the_same_json(self, path):
        # httpx transparently decodes a gzip Content-Encoding, so `.content`
        # below is already the inflated body -- this exercises the server's
        # gzip representation without hand-decompressing it.
        client = make_client()
        identity = client.get(path, headers={"accept-encoding": "identity"})
        gzipped = client.get(path, headers={"accept-encoding": "gzip"})
        assert gzipped.headers["content-encoding"] == "gzip"
        assert gzipped.content == identity.content
        assert gzipped.json() == identity.json()

    @pytest.mark.parametrize("path", ["/api/search/json-schema", "/api/search/capabilities"])
    def test_304_on_if_none_match(self, path):
        client = make_client()
        first = client.get(path, headers={"accept-encoding": "identity"})
        second = client.get(
            path,
            headers={"accept-encoding": "identity", "if-none-match": first.headers["etag"]},
        )
        assert second.status_code == 304
        assert second.content == b""


class TestV1SchemaAndCapabilitiesAreFrozenDocuments(TestSchemaAndCapabilitiesAreFrozenDocuments):
    test_headers_present_on_plain_get = None
    test_gzip_round_trips_to_the_same_json = None
    test_304_on_if_none_match = None

    def test_schema_identity_body_matches_jsonresponse_of_schema_payload(self):
        client = make_client()
        resp = client.get("/api/search/json-schema", headers={"accept-encoding": "identity"})
        assert resp.content == JSONResponse(schema_payload()).body

    def test_capabilities_identity_body_matches_jsonresponse_of_build_capabilities(self):
        client = make_client()
        resp = client.get("/api/search/capabilities", headers={"accept-encoding": "identity"})
        assert resp.content == JSONResponse(build_capabilities().model_dump(mode="json")).body
