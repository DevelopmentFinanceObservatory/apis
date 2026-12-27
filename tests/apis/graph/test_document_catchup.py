"""Both independent pointer rechecks can advance after a process has been idle."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import dfo_apis.app as api
from dfo_apis.graph import app as surface
from dfo_apis.graph import release_documents as documents
from dfo_data_tools.indexes.origin_catalogue.serving.artifact import candidate_catalogue
from dfo_data_tools.indexes.origin_catalogue.serving.service import CatalogueService
from dfo_data_tools.platform.generation.provider import GraphGeneration
from dfo_data_tools.platform.generation.source import GenerationReadResult
from dfo_data_tools.release.format import open_release
from dfo_data_tools.release.serving.service import ReleaseService
from tests.apis.app.test_warm_before_ready import skills as skills
from tests.apis.graph.conftest import GRAPH_REFRESH_HEADERS
from tests.apis.graph.test_release_documents import release as release
from tests.data_tools.indexes.origin_catalogue.support import publish_sample
from tests.data_tools.release.support import build_view_release

pytestmark = pytest.mark.usefixtures("mount_native_graph")


@pytest.mark.usefixtures("_register_dfo_graph_pack")
@pytest.mark.parametrize("scenario", ["mixer-moved", "missing-intermediate", "unknown"])
def test_idle_instance_follows_both_pointers(
    release, skills, tmp_path, monkeypatch, caplog, scenario
):
    root, _, reader = release
    uri = (tmp_path / "catalogue").as_uri()
    catalogue = CatalogueService(artifact_uri=uri, recheck_seconds=0)
    token = "rev-a"
    now = 0.0

    class Source:
        def read(self) -> GenerationReadResult:
            if scenario == "unknown" and now > 0:
                raise RuntimeError("Generation unavailable")
            return GenerationReadResult(token=token)

    generation = GraphGeneration(source=Source(), catalogue=catalogue, clock=lambda: now)
    generation.refresh_now()
    build_view_release(root, dc_serving_revision=token)
    releases = ReleaseService(
        uri=root, local_dir=tmp_path / "local", recheck_seconds=10, clock=lambda: now
    )
    old = releases.snapshot()
    documents.prepare(root, old.loaded)()
    monkeypatch.setattr(surface, "get_release_service", lambda: releases)
    monkeypatch.setattr(surface, "acquire_shared_generation", lambda **kwargs: generation)
    monkeypatch.setattr(surface, "get_catalogue_service", lambda: catalogue)
    monkeypatch.setenv("DFO_WARM_BEFORE_READY", "true")
    monkeypatch.setenv("DFO_GRAPH_SURFACE", "true")
    with TestClient(api.create_v2_app()) as client:
        candidate = publish_sample(uri, build_id="build-b")
        snapshot = candidate_catalogue(candidate, un_system_enabled=True)
        if scenario == "missing-intermediate":
            # A missing bundle alone is not permission to move the catalogue.
            with pytest.raises(FileNotFoundError):
                catalogue.snapshot_current()
            assert catalogue.loaded_build_id() == "build-a"
        else:
            documents._prepare(root, old.loaded, snapshot)()
            token = "rev-b"
        # A same-revision release needs a changed part hash to advance the pointer.
        build_view_release(root, dc_serving_revision=token, facet_scaling="1000")
        new = open_release(root, local_dir=tmp_path / "producer")
        assert new.manifest.release_id != old.release_id
        documents._prepare(root, new, snapshot)()
        now = 400.0
        generation.refresh_now()
        # Trigger only the release recheck. Its catalogue callback must not wait on it.
        releases.snapshot()
        releases.close()
        assert releases.snapshot().release_id == new.manifest.release_id
        assert catalogue.loaded_build_id() == "build-b"
        if scenario == "unknown":
            assert "swapping cold" in caplog.text
        else:
            assert (
                client.get("/internal/graph/schema", headers=GRAPH_REFRESH_HEADERS).json()[
                    "generation"
                ]
                == token
            )
            assert (
                client.get(
                    "/internal/graph/schema/usage", headers=GRAPH_REFRESH_HEADERS
                ).status_code
                == 200
            )
            assert sum(reader.calls.values()) == 0
