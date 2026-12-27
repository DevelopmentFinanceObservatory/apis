"""Warm deployments can outlive an ingestion and still serve prebuilt catalogue swaps."""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

import dfo_apis.app as api
from dfo_apis.graph import app as surface
from dfo_apis.graph import release_documents as documents
from dfo_data_tools.indexes.binding.catalogue import bound_catalogue
from dfo_data_tools.indexes.binding.release import current_release
from dfo_data_tools.indexes.origin_catalogue.serving.artifact import candidate_catalogue
from dfo_data_tools.indexes.origin_catalogue.serving.service import CatalogueService
from dfo_data_tools.platform.generation.provider import GraphGeneration
from dfo_data_tools.platform.generation.source import GenerationReadResult
from tests.apis.app.test_warm_before_ready import skills as skills
from tests.apis.graph.conftest import GRAPH_REFRESH_HEADERS, native_graph_app
from tests.apis.graph.test_release_documents import release as release
from tests.data_tools.indexes.origin_catalogue.support import publish_sample

pytestmark = pytest.mark.usefixtures("mount_native_graph", "_register_dfo_graph_pack")


@pytest.mark.parametrize("token", [None, "new-revision"])
def test_deployment_starts_cold_without_seeding_on_mixer_drift(
    release, skills, monkeypatch, caplog, token
):
    root, generation, _ = release
    documents.prepare(root, current_release().loaded)()
    if token is None:
        generation.set_unknown()
    else:
        generation.advance(token)
    monkeypatch.setenv("DFO_WARM_BEFORE_READY", "true")
    monkeypatch.setenv("DFO_GRAPH_SURFACE", "true")
    warm = AsyncMock()
    monkeypatch.setattr(surface, "_warm", warm)
    app = api.create_v2_app()
    with TestClient(app) as client:
        assert client.get("/readyz").status_code == 200
        warm.assert_awaited_once()
        deps = getattr(app.state, surface.GRAPH_DEPS_SLOT.name)
        assert deps.schema.stats()["entries"] == deps.dataset_usage.stats()["entries"] == 0
        assert deps.origin_usage.stats()["entries"] == 0
        assert deps.un_terms.served is None
        assert "starting cold" in caplog.text


def test_matching_mixer_still_requires_published_documents(release, skills, monkeypatch):
    monkeypatch.setenv("DFO_WARM_BEFORE_READY", "true")
    monkeypatch.setenv("DFO_GRAPH_SURFACE", "true")
    with pytest.raises(FileNotFoundError), TestClient(api.create_v2_app()):
        pytest.fail("Ready without the required documents")


def test_catalogue_swap_preserves_prepared_entries_and_token_change_clears_them(
    release, tmp_path, monkeypatch
):
    root, _, reader = release
    uri = (tmp_path / "catalogue").as_uri()
    catalogue = CatalogueService(artifact_uri=uri, recheck_seconds=0)
    token = current_release().manifest.dc_serving_revision

    class Source:
        def read(self) -> GenerationReadResult:
            return GenerationReadResult(token=token)

    generation = GraphGeneration(source=Source(), catalogue=catalogue)
    generation.refresh_now()
    cleared = []
    generation.register(
        "ordinary", stats=dict, clear=lambda: cleared.append(catalogue.loaded_build_id())
    )
    monkeypatch.setattr(surface, "acquire_shared_generation", lambda **kwargs: generation)
    monkeypatch.setattr(surface, "get_catalogue_service", lambda: catalogue)
    documents.prepare(root, current_release().loaded)()
    app = native_graph_app(warm_before_ready=True)
    with TestClient(app) as client:
        deps = getattr(app.state, surface.GRAPH_DEPS_SLOT.name)
        loaded = current_release()
        key = documents.UsageKey(loaded.views.code_index.stamp.content_hash, loaded.release_id)
        old_usage = deps.dataset_usage.cached_many([key])[key]
        candidate = publish_sample(uri, build_id="build-b")
        snapshot = candidate_catalogue(candidate, un_system_enabled=True)
        documents._prepare(root, current_release().loaded, snapshot)()
        assert catalogue.snapshot_current().build_id == "build-b"
        assert cleared == ["build-b"]
        # The enclosing request still binds build-a. Both generations use the same
        # logical usage key but the generation stamp isolates their cache entries.
        assert deps.dataset_usage.cached_many([key])[key] is old_usage
        with bound_catalogue(catalogue.snapshot()):
            assert deps.dataset_usage.cached_many([key])[key] is not old_usage
        for route, cache in (("schema", deps.schema), ("schema/usage", deps.dataset_usage)):
            hits = cache.stats()["hits"]
            assert (
                client.get(f"/internal/graph/{route}", headers=GRAPH_REFRESH_HEADERS).status_code
                == 200
            )
            assert cache.stats()["hits"] > hits
        assert sum(reader.calls.values()) == 0
        token = "new-revision"
        generation.refresh_now()
        assert deps.schema.stats()["entries"] == deps.dataset_usage.stats()["entries"] == 0
