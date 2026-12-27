"""The v1 source catalogue exposes its body, access, and cache over HTTP."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from dfo_apis.graph.nodes.source_models import SourceCatalogue
from dfo_apis.graph.operations import sources as sources_door
from dfo_apis.graph.operations.sources import build_source_catalogue
from dfo_data_tools.indexes.origin_catalogue.tables.registry import load_registry
from tests.apis.graph.conftest import FakeGraphNodeReader
from tests.apis.graph.doors.support import make_client
from tests.apis.graph.test_sources_catalogue import _CATALOGUE_ROWS
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import (
    restrictive_catalogue,
)

pytestmark = pytest.mark.usefixtures("_register_dfo_graph_pack")


class TestRoute:
    def test_serves_the_packaged_registry_against_the_request_catalogue(self, serve_catalogue):
        serve_catalogue(restrictive_catalogue(provenances=_CATALOGUE_ROWS))
        client = make_client()

        with client:
            resp = client.get("/api/graph/sources")

        assert resp.status_code == 200, resp.text
        body = SourceCatalogue.model_validate(resp.json())
        registry = load_registry()
        assert len(body.sources) == 1 + len(registry.base) + len(registry.un_system)
        assert body.sources[0].data_commons.id == "dfo"

    def test_makes_no_graph_reads(self):
        graph = FakeGraphNodeReader()
        client = make_client(graph=graph)

        with client:
            resp = client.get("/api/graph/sources")

        assert resp.status_code == 200, resp.text
        assert all(count == 0 for count in graph.calls.values())


class TestRouteCaching:
    @pytest.fixture(autouse=True)
    def _fresh_cache(self) -> Iterator[None]:
        sources_door.frozen_source_catalogue.cache_clear()
        yield
        sources_door.frozen_source_catalogue.cache_clear()

    @pytest.fixture
    def builds(self, monkeypatch: pytest.MonkeyPatch) -> list[str]:
        """Record the catalogue build each source index is built from."""
        built: list[str] = []

        def recording(*, registry, catalogue):
            built.append(catalogue.build_id)
            return build_source_catalogue(registry=registry, catalogue=catalogue)

        monkeypatch.setattr(sources_door, "build_source_catalogue", recording)
        return built

    def test_serves_public_gzip_with_an_etag_and_answers_304(self, serve_catalogue):
        serve_catalogue(restrictive_catalogue(provenances=_CATALOGUE_ROWS, build_id="build-a"))

        with make_client() as client:
            first = client.get("/api/graph/sources", headers={"accept-encoding": "gzip"})
            again = client.get(
                "/api/graph/sources",
                headers={"accept-encoding": "gzip", "if-none-match": first.headers["etag"]},
            )

        assert first.status_code == 200, first.text
        assert first.headers["cache-control"] == "public, max-age=300"
        assert first.headers["content-encoding"] == "gzip"
        assert first.headers["etag"]
        assert again.status_code == 304

    def test_encodes_the_index_once_per_catalogue_build(self, serve_catalogue, builds):
        serve_catalogue(restrictive_catalogue(provenances=_CATALOGUE_ROWS, build_id="build-a"))
        with make_client() as client:
            first = client.get("/api/graph/sources")
            second = client.get("/api/graph/sources")

        serve_catalogue(restrictive_catalogue(provenances=_CATALOGUE_ROWS[:1], build_id="build-b"))
        with make_client() as client:
            third = client.get("/api/graph/sources")

        assert builds == ["build-a", "build-b"]
        assert first.headers["etag"] == second.headers["etag"] != third.headers["etag"]
