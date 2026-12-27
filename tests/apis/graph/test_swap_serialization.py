"""A catalogue change during installation must use the newly served release."""

import threading
from concurrent.futures import ThreadPoolExecutor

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


@pytest.mark.usefixtures("_register_dfo_graph_pack", "skills")
def test_concurrent_local_flips_use_the_final_pair(release, tmp_path, monkeypatch):
    root, _, reader = release
    uri = (tmp_path / "catalogue").as_uri()
    catalogue = CatalogueService(artifact_uri=uri, recheck_seconds=0)
    token = "rev-a"
    now = 0.0

    class Source:
        def read(self):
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
    for name in ("DFO_WARM_BEFORE_READY", "DFO_GRAPH_SURFACE", "DFO_GRAPH_COLD_ON_MISSING"):
        monkeypatch.setenv(name, "true")
    installing, proceed = threading.Event(), threading.Event()
    install = documents.install

    async def pause(*args, **kwargs):
        if not kwargs.get("startup", False):
            installing.set()
            assert proceed.wait(10)
        await install(*args, **kwargs)

    monkeypatch.setattr(documents, "install", pause)
    with TestClient(api.create_v2_app()) as client, ThreadPoolExecutor(1) as pool:
        token = "rev-b"
        build_view_release(root, dc_serving_revision=token, facet_scaling="1000")
        candidate = open_release(root, local_dir=tmp_path / "next")
        documents.prepare(root, candidate)()
        now = 11
        releases.snapshot()
        try:
            assert installing.wait(10)
            latest = publish_sample(uri, build_id="build-b")
            documents._prepare(
                root, candidate, candidate_catalogue(latest, un_system_enabled=True)
            )()
            with (
                pytest.raises(RuntimeError, match="reload in progress"),
                catalogue.hold_for_release_swap(),
            ):
                pytest.fail("Release install must pin the catalogue through the flip")
            refresh = pool.submit(catalogue.snapshot_current)
        finally:
            proceed.set()
        releases.close()
        assert refresh.result(timeout=10).build_id == "build-b"
        assert releases.snapshot().release_id == candidate.manifest.release_id
        assert (
            client.get("/internal/graph/schema", headers=GRAPH_REFRESH_HEADERS).json()["generation"]
            == token
        )
        assert (
            client.get("/internal/graph/schema/usage", headers=GRAPH_REFRESH_HEADERS).status_code
            == 200
        )
        assert sum(reader.calls.values()) == 0
