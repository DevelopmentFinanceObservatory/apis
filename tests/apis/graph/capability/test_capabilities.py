"""The capabilities response publishes the constants enforced by this surface."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from dfo_apis.graph.capability import version
from dfo_apis.graph.capability.capabilities import DataBuilds, GraphCapabilities, build_capabilities
from dfo_apis.graph.capability.version import GRAPH_CAPABILITY_VERSION
from dfo_apis.graph.config import (
    GRAPH_NODE_POOL_SIZE,
    GRAPH_NODE_TIMEOUT_SECONDS,
    GRAPH_RESOLVE_TIMEOUT_SECONDS,
)
from dfo_apis.graph.nodes.node_models import NODES_MAX_DCIDS
from dfo_apis.graph.reads.deps import GRAPH_DEPS_SLOT, GraphDeps
from dfo_apis.graph.schema.schema_models import (
    CHECK_MAX_CONSTRAINT_PROPERTIES,
    CHECK_MAX_OBSERVATION_PROPERTIES,
    CHECK_MAX_ROWS,
    SEARCH_QUERY_MAX_LENGTH,
)
from dfo_apis.graph.wire.routing import DCID_MAX_LENGTH
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.platform.generation.fake import FakeGeneration
from dfo_data_tools.platform.runtime.build import build_commit
from tests.apis.graph.conftest import FakeGraphNodeReader
from tests.apis.graph.doors.support import make_app, make_client
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import restrictive_catalogue

pytestmark = pytest.mark.usefixtures("_register_dfo_graph_pack")


def _capabilities() -> GraphCapabilities:
    return build_capabilities(capability_version=GRAPH_CAPABILITY_VERSION, build=build_commit())


class TestPublishedCapsEqualEnforcedValues:
    def test_caps_equal_config_constants(self):
        caps = _capabilities().caps
        assert caps.node_pool_size == GRAPH_NODE_POOL_SIZE
        assert caps.resolve_timeout_seconds == GRAPH_RESOLVE_TIMEOUT_SECONDS
        assert caps.node_timeout_seconds == GRAPH_NODE_TIMEOUT_SECONDS
        assert caps.max_dcid_chars == DCID_MAX_LENGTH

    def test_capability_version_and_build_are_the_real_computed_values(self):
        document = _capabilities()
        assert document.capability_version == GRAPH_CAPABILITY_VERSION
        assert document.build == build_commit()


class TestDoorLivenessAndOtherFields:
    def test_all_doors_are_live(self):
        doors = {d.name: d.live for d in _capabilities().doors}
        assert doors == {
            "resolve": True,
            "node": True,
            "members": True,
            "roots": True,
            "variables": True,
            "sources": True,
            "json_schema": True,
            "schema": True,
            "schema_search": True,
        }

    def test_node_shape_gaps_are_the_paths_every_carrying_node_gaps(self):
        assert _capabilities().node_shape_gaps == ["stat_var.definition.measure.definition"]

    def test_source_document_gaps_match_the_reader_s_own_unconditional_gaps(self):
        from dfo_data_tools.materialise.reads.provenance_doc import UNCONDITIONAL_GAPS

        assert _capabilities().source_document_gaps == list(UNCONDITIONAL_GAPS)

    def test_source_document_gaps_are_the_members_no_source_fills(self):
        assert _capabilities().source_document_gaps == [
            "scope_and_units.countries",
            "usage.api_access",
            "usage.python",
        ]

    def test_the_source_catalogue_is_the_curated_registry(self):
        assert _capabilities().source_catalogue_curated is True


class TestEndpoint:
    def test_returns_200_with_the_real_computed_document(self):
        client = make_client()

        resp = client.get("/api/graph/capabilities")

        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["capability_version"] == GRAPH_CAPABILITY_VERSION
        assert body["build"] == build_commit()
        assert body["caps"] == {
            "node_pool_size": GRAPH_NODE_POOL_SIZE,
            "resolve_timeout_seconds": GRAPH_RESOLVE_TIMEOUT_SECONDS,
            "node_timeout_seconds": GRAPH_NODE_TIMEOUT_SECONDS,
            "max_dcid_chars": DCID_MAX_LENGTH,
            "max_node_batch_dcids": NODES_MAX_DCIDS,
            "max_check_rows": CHECK_MAX_ROWS,
            "max_check_constraint_properties": CHECK_MAX_CONSTRAINT_PROPERTIES,
            "max_check_observation_properties": CHECK_MAX_OBSERVATION_PROPERTIES,
            "max_search_query_chars": SEARCH_QUERY_MAX_LENGTH,
        }

    def test_serves_public_with_an_etag_and_answers_304(self):
        client = _with_deps(FakeGeneration(token="rev-1"), "coverage-1")
        first = client.get("/api/graph/capabilities")

        again = client.get(
            "/api/graph/capabilities", headers={"if-none-match": first.headers["etag"]}
        )

        assert first.headers["cache-control"] == "public, max-age=300"
        assert first.headers["etag"]
        assert again.status_code == 304


def _with_deps(generation: FakeGeneration, coverage_build: str):
    """A surface whose published deps carry this generation and coverage build."""
    app = make_app()
    coverage = SimpleNamespace(manifest=SimpleNamespace(build_id=coverage_build))
    GRAPH_DEPS_SLOT.set(
        app,
        GraphDeps(
            graph=FakeGraphNodeReader(),
            resolver=None,
            dcp_executor=None,
            generation=generation,
            provenance_docs=None,
            coverage=coverage,
            schema=None,
            dataset_usage=None,
            origin_usage=None,
            check_executor=None,
        ),
    )
    return TestClient(app)


class TestDataBuilds:
    def test_publishes_each_data_build_the_process_serves(self, serve_catalogue):
        serve_catalogue(restrictive_catalogue(build_id="catalogue-1"))
        client = _with_deps(FakeGeneration(token="rev-1"), "coverage-1")

        body = client.get("/api/graph/capabilities").json()

        assert body["data_builds"] == {
            "graph_generation": "rev-1",
            "origin_catalogue": "catalogue-1",
            "coverage_index": "coverage-1",
            "code_index": get_index().stamp.content_hash,
        }

    def test_unpublished_deps_serve_null_generation_and_coverage(self, serve_catalogue):
        serve_catalogue(restrictive_catalogue(build_id="catalogue-1"))

        body = make_client().get("/api/graph/capabilities").json()

        assert body["data_builds"]["graph_generation"] is None
        assert body["data_builds"]["coverage_index"] is None
        assert body["data_builds"]["origin_catalogue"] == "catalogue-1"

    def test_a_transient_gap_in_a_build_is_not_cached(self):
        unknown_generation = _with_deps(FakeGeneration(), "coverage-1")

        responses = [
            make_client().get("/api/graph/capabilities"),
            unknown_generation.get("/api/graph/capabilities"),
        ]

        assert [r.headers["cache-control"] for r in responses] == ["no-store"] * 2
        assert all("etag" not in r.headers for r in responses)

    def test_a_build_change_moves_the_etag_and_leaves_the_token(self):
        generation = FakeGeneration(token="rev-1")
        client = _with_deps(generation, "coverage-1")
        before = client.get("/api/graph/capabilities")

        generation.advance("rev-2")
        after = client.get("/api/graph/capabilities")

        assert before.json()["data_builds"]["graph_generation"] == "rev-1"
        assert after.json()["data_builds"]["graph_generation"] == "rev-2"
        assert before.headers["etag"] != after.headers["etag"]
        assert (
            before.json()["capability_version"]
            == after.json()["capability_version"]
            == version.compute_graph_capability_version()
        )

    def test_the_token_exemplar_names_no_build(self):
        exemplar = build_capabilities(
            capability_version=version.EXEMPLAR_CAPABILITY_VERSION, build=version.EXEMPLAR_BUILD
        )

        assert exemplar.data_builds == DataBuilds()
        assert all(value is None for value in exemplar.data_builds.model_dump().values())
