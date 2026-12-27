"""The Graph v1 route metadata, startup refusals, and response schemas."""

from __future__ import annotations

import pytest
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from pydantic import TypeAdapter

from dfo_apis.app import all_surfaces
from dfo_apis.graph.app import graph_surface
from dfo_apis.graph.capability.capabilities import DataBuilds, build_capabilities
from dfo_apis.graph.capability.version import GRAPH_CAPABILITY_VERSION
from dfo_apis.graph.nodes.node_models import NodeResponse
from dfo_apis.graph.nodes.resolve_models import ResolveResponse
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.entity_resolution.types import KINDS
from dfo_data_tools.indexes.origin_catalogue.serving.service import get_catalogue_service
from dfo_data_tools.platform.runtime.build import build_commit
from dfo_data_tools.platform.web.app import create_app
from tests.apis.graph.conftest import FakeGraphNodeReader
from tests.apis.graph.doors.support import make_client
from tests.apis.graph.test_app import _GRAPH_ENV_VARS

pytestmark = pytest.mark.usefixtures("_register_dfo_graph_pack")


def test_only_the_variables_routes_are_public():
    """Any origin may read the variables page and table, and every other graph route keeps
    the listed origins. Before the lifespan each read answers 503, which carries the CORS
    headers as a 200 would."""
    surface = graph_surface(graph=FakeGraphNodeReader())
    client = TestClient(create_app([surface]), raise_server_exceptions=False)
    origin = {"origin": "https://elsewhere.example"}

    assert surface.public_paths == {"/api/graph/variables", "/api/graph/variables/table"}
    for path in sorted(surface.public_paths):
        assert client.get(path, headers=origin).headers["access-control-allow-origin"] == "*"
    assert (
        "access-control-allow-origin"
        not in client.get("/api/graph/sources", headers=origin).headers
    )


def test_request_before_the_lifespan_refuses_503():
    """Before startup, dependency validation returns retryable 503 for every door."""
    client = TestClient(
        create_app([graph_surface(graph=FakeGraphNodeReader())]), raise_server_exceptions=False
    )

    for resp in (
        client.post("/api/graph/resolve", json={"texts": []}),
        client.post("/api/graph/resolve", json={"texts": ["Kenya"]}),
        client.get("/api/graph/node/country/KEN"),
    ):
        assert resp.status_code == 503
        body = resp.json()
        assert body["code"] == "service_unavailable"
        assert body["retryable"] is True


@pytest.mark.parametrize(
    "send",
    [
        pytest.param(lambda client: client.get("/api/graph/node/country/MOZ"), id="node"),
        # No other test resolves this text, so the resolver's first read is its graph
        # confirmation read, which the resolver submits to the executor itself.
        pytest.param(
            lambda client: client.post("/api/graph/resolve", json={"texts": ["Mozambique"]}),
            id="resolve-confirmation",
        ),
    ],
)
def test_a_read_after_the_dcp_executor_shuts_down_refuses_retryable_503(send):
    graph = FakeGraphNodeReader(nodes={"country/MOZ": {"typeOf": ("Country",)}})
    client = make_client(graph=graph)

    with client:
        client.app.state.graph_deps.dcp_executor.shutdown()
        resp = send(client)

    assert resp.status_code == 503, resp.text
    assert resp.json()["code"] == "service_unavailable"
    assert resp.json()["retryable"] is True
    assert sum(graph.calls.values()) == 0


def test_openapi_titles_the_graph_resolve_request_schema_distinctly_from_search(
    monkeypatch: pytest.MonkeyPatch,
):
    """The composed app gives graph and search request models distinct schema titles."""
    for var in _GRAPH_ENV_VARS:
        monkeypatch.delenv(var, raising=False)

    app = create_app(all_surfaces())
    spec = app.openapi()

    schemas = spec["components"]["schemas"]
    graph_schema = schemas["GraphResolveRequest"]
    search_schema = schemas["ResolveRequest"]
    assert graph_schema["title"] == "GraphResolveRequest"
    assert search_schema["title"] != graph_schema["title"]


def test_openapi_titles_the_graph_resolve_response_schema_distinctly_from_search(
    monkeypatch: pytest.MonkeyPatch,
):
    """The composed app gives graph and search response models distinct schema titles."""
    for var in _GRAPH_ENV_VARS:
        monkeypatch.delenv(var, raising=False)

    app = create_app(all_surfaces())
    spec = app.openapi()

    schemas = spec["components"]["schemas"]
    graph_schema = schemas["ResolveResponse"]
    assert graph_schema["title"] == "GraphResolveResponse"
    search_titles = {
        schemas[name]["title"] for name in ("Resolution", "CatalogueAnswer", "DeclinedAnswer")
    }
    assert graph_schema["title"] not in search_titles


class TestOpenAPIResponseModels:
    """OpenAPI lists each route's response model; wire-byte tests verify the
    served JSON matches that model's serialised form.
    """

    def test_kenya_resolve_wire_body_validates_against_resolve_response(self):
        graph = FakeGraphNodeReader(nodes={"country/KEN": {"typeOf": ("Country",)}})
        client = make_client(graph=graph)

        with client:
            resp = client.post("/api/graph/resolve", json={"texts": ["Kenya"]})

        assert resp.status_code == 200, resp.text
        ResolveResponse.model_validate(resp.json())

        spec = client.app.openapi()
        op = spec["paths"]["/api/graph/resolve"]["post"]
        assert op["responses"]["200"]["content"]["application/json"]["schema"] == {
            "$ref": "#/components/schemas/ResolveResponse"
        }

    def test_kenya_resolve_wire_bytes_match_a_resolveresponse_rebuild(self):
        graph = FakeGraphNodeReader(nodes={"country/KEN": {"typeOf": ("Country",)}})
        client = make_client(graph=graph)

        with client:
            resp = client.post(
                "/api/graph/resolve",
                json={"texts": ["Kenya"]},
                headers={"accept-encoding": "identity"},
            )

        assert resp.status_code == 200, resp.text
        rebuilt = ResolveResponse.model_validate(resp.json()).model_dump(mode="json")
        assert resp.content == JSONResponse(rebuilt).body

    def test_statvar_node_wire_body_validates_against_node_response(self):
        graph = FakeGraphNodeReader(
            nodes={
                "dc/base/BilateralFlow_Grants": {
                    "typeOf": ("StatisticalVariable",),
                    "name": ("Bilateral flow (grants)",),
                }
            }
        )
        client = make_client(graph=graph)

        with client:
            resp = client.get("/api/graph/node/dc/base/BilateralFlow_Grants")

        assert resp.status_code == 200, resp.text
        TypeAdapter(NodeResponse).validate_python(resp.json())

        spec = client.app.openapi()
        op = spec["paths"]["/api/graph/node/{dcid}"]["get"]
        body_schema = op["responses"]["200"]["content"]["application/json"]["schema"]
        assert body_schema["discriminator"]["propertyName"] == "kind"
        assert set(body_schema["discriminator"]["mapping"]) == set(KINDS)

    def test_statvar_node_wire_bytes_match_a_noderesponse_rebuild(self):
        graph = FakeGraphNodeReader(
            nodes={
                "dc/base/BilateralFlow_Grants": {
                    "typeOf": ("StatisticalVariable",),
                    "name": ("Bilateral flow (grants)",),
                }
            }
        )
        client = make_client(graph=graph)

        with client:
            resp = client.get(
                "/api/graph/node/dc/base/BilateralFlow_Grants",
                headers={"accept-encoding": "identity"},
            )

        assert resp.status_code == 200, resp.text
        adapter = TypeAdapter(NodeResponse)
        rebuilt = adapter.dump_python(adapter.validate_python(resp.json()), mode="json")
        assert resp.content == JSONResponse(rebuilt).body

    @pytest.mark.parametrize(
        ("path", "maximum"),
        [("/api/graph/variables", 5000), ("/api/graph/node/{dcid}/members", 1000)],
        ids=["variables", "members"],
    )
    def test_a_list_operation_declares_its_limit_bounds(self, path, maximum):
        spec = make_client().app.openapi()

        (limit,) = (p for p in spec["paths"][path]["get"]["parameters"] if p["name"] == "limit")
        assert limit["in"] == "query"
        assert limit["schema"]["type"] == "integer"
        assert (limit["schema"]["minimum"], limit["schema"]["maximum"]) == (1, maximum)

    def test_capabilities_operation_declares_a_non_empty_200_schema(self):
        client = make_client()
        spec = client.app.openapi()
        op = spec["paths"]["/api/graph/capabilities"]["get"]
        body_schema = op["responses"]["200"]["content"]["application/json"]["schema"]
        assert body_schema == {"$ref": "#/components/schemas/GraphCapabilities"}

    def test_capabilities_wire_bytes_match_a_fresh_build_capabilities(self):
        client = make_client()

        resp = client.get("/api/graph/capabilities", headers={"accept-encoding": "identity"})

        assert resp.status_code == 200, resp.text
        # No lifespan ran, so the generation and coverage builds serve null.
        rebuilt = build_capabilities(
            capability_version=GRAPH_CAPABILITY_VERSION,
            build=build_commit(),
            data_builds=DataBuilds(
                origin_catalogue=get_catalogue_service().snapshot().build_id,
                code_index=get_index().stamp.content_hash,
            ),
        ).model_dump(mode="json")
        assert resp.content == JSONResponse(rebuilt).body
