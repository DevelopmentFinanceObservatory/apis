"""Prebuilt Graph documents use the same release, catalogue and generation as a live read."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from dfo_apis.graph import app as surface
from dfo_apis.graph import release_documents as documents
from dfo_apis.graph.operations import variables
from dfo_data_tools.datacommons.graph.wire.records import ArcSubject
from dfo_data_tools.indexes.binding.catalogue import bound_catalogue
from dfo_data_tools.indexes.binding.release import current_release
from dfo_data_tools.platform.generation.fake import FakeGeneration
from tests.apis.graph.conftest import GRAPH_REFRESH_HEADERS, FakeUnGraph, native_graph_app
from tests.apis.graph.schema_fixture import SimpleSchemaReader
from tests.search_catalogue.support import origin_snapshot


class _Reader(SimpleSchemaReader):
    def un_graph(self):
        return FakeUnGraph(
            {
                key: [[ArcSubject(dcid=key, names=(key,), provenances=("un",))]]
                for key in ("Class", "Property")
            }
        )

    def observation_facets_batch(self, *args, **kwargs):
        raise AssertionError("document requests ask for no observations")

    def mixer_graph(self):
        return self

    def close(self):
        pass


@pytest.fixture
def release(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    root = (tmp_path / "releases").as_uri()
    monkeypatch.setenv("GRAPH_RELEASE_URI", root)
    monkeypatch.setenv("GRAPH_DCP_BASE_URL", "https://graph.invalid")
    catalogue = origin_snapshot(tmp_path / "catalogue")
    service = SimpleNamespace(snapshot=lambda: catalogue)
    monkeypatch.setattr(documents, "get_catalogue_service", lambda: service)
    monkeypatch.setattr(documents, "release_catalogue_service", lambda _: None)
    monkeypatch.setattr(surface, "get_catalogue_service", lambda: service)
    monkeypatch.setattr(documents, "build_graph_client", lambda **kwargs: nullcontext(_Reader()))
    reader = _Reader()
    monkeypatch.setattr(surface, "build_graph_client", lambda **kwargs: reader)
    generation = FakeGeneration(token=current_release().manifest.dc_serving_revision)
    monkeypatch.setattr(surface, "acquire_shared_generation", lambda **kwargs: generation)
    monkeypatch.setattr(surface, "release_shared_generation", lambda _: None)
    monkeypatch.setattr(variables, "LATEST", variables.Latest())
    with bound_catalogue(catalogue):
        yield root, generation, reader


@pytest.mark.usefixtures("_register_dfo_graph_pack")
def test_first_request_reads_published_documents(release) -> None:
    root, _, reader = release
    documents.prepare(root, current_release().loaded)()
    expected = documents._read(root)
    with TestClient(native_graph_app(warm_before_ready=True)) as client:
        assert client.get(
            "/internal/graph/schema", headers=GRAPH_REFRESH_HEADERS
        ).json() == expected.model.document.model_dump(mode="json")
        assert client.get(
            "/internal/graph/schema/terms", headers=GRAPH_REFRESH_HEADERS
        ).json() == expected.model.terms.model_dump(mode="json")
        assert client.get(
            "/internal/graph/schema/usage", headers=GRAPH_REFRESH_HEADERS
        ).json() == expected.usage.model_dump(mode="json")
        for name, usage in expected.origins.items():
            assert client.get(
                f"/internal/graph/schema/usage/{name}", headers=GRAPH_REFRESH_HEADERS
            ).json() == usage.model_dump(mode="json")
        if expected.un_terms:
            assert client.get(
                "/internal/graph/schema/terms/un_system", headers=GRAPH_REFRESH_HEADERS
            ).json() == expected.un_terms.model_dump(mode="json")
        deps = getattr(client.app.state, surface.GRAPH_DEPS_SLOT.name)
        bound = variables.bind_variables(deps.coverage)
        prebuilt = client.portal.call(variables.variables_of, bound)
        assert prebuilt.table.identity == expected.variables
        assert sum(reader.calls.values()) == 0


@pytest.mark.usefixtures("_register_dfo_graph_pack")
def test_stale_mixer_refuses_startup(release) -> None:
    root, generation, _ = release
    documents.prepare(root, current_release().loaded)()
    generation.advance("another-revision")
    app = native_graph_app(warm_before_ready=True)
    with pytest.raises(RuntimeError, match="serving mixer"), TestClient(app):
        pytest.fail("published a stale schema")
