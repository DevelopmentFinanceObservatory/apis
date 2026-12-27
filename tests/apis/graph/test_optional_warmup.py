"""Warm deployments can recover without relying on a synchronous cache hit."""

import time
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

import dfo_apis.app as api
from dfo_apis.graph import app as surface
from dfo_apis.graph import release_documents as documents
from dfo_data_tools.indexes.binding.release import current_release
from dfo_data_tools.indexes.origin_catalogue.serving.artifact_tables import CataloguePublishDeferred
from dfo_data_tools.platform.generation.provider import GraphGeneration
from dfo_data_tools.platform.generation.source import GenerationReadResult
from tests.apis.app.test_warm_before_ready import skills as skills
from tests.apis.graph.conftest import GRAPH_REFRESH_HEADERS
from tests.apis.graph.test_release_documents import release as release
from tests.data_tools.indexes.origin_catalogue.support import encode_sample

pytestmark = pytest.mark.usefixtures("mount_native_graph")


@pytest.fixture
def deployed(monkeypatch, skills):
    monkeypatch.setenv("DFO_WARM_BEFORE_READY", "true")
    monkeypatch.setenv("DFO_GRAPH_SURFACE", "true")
    monkeypatch.setenv("DFO_WARM_COLD_FALLBACK", "true")


@pytest.mark.usefixtures("deployed", "_register_dfo_graph_pack")
def test_first_admin_read_can_take_longer_than_a_second(release, monkeypatch):
    root, _, _ = release
    active = current_release()
    documents.prepare(root, active.loaded)()
    token = active.manifest.dc_serving_revision

    class Source:
        def read(self):
            time.sleep(1.15)
            return GenerationReadResult(token=token)

    generation = GraphGeneration(source=Source(), clock=lambda: 0.0)
    monkeypatch.setattr(surface, "acquire_shared_generation", lambda **kwargs: generation)
    warm = AsyncMock()
    monkeypatch.setattr(surface, "_warm", warm)
    with TestClient(api.create_v2_app()) as client:
        assert client.get("/readyz").status_code == 200
        assert (
            client.get("/internal/graph/schema", headers=GRAPH_REFRESH_HEADERS).status_code == 200
        )
        warm.assert_not_awaited()


@pytest.mark.usefixtures("deployed", "_register_dfo_graph_pack", "release")
@pytest.mark.parametrize("failure", [None, PermissionError("storage unavailable")])
def test_unusable_optional_bundle_starts_cold_and_rebuilds(monkeypatch, failure):
    def read(_uri):
        if failure is not None:
            raise failure
        return b"invalid gzip"

    monkeypatch.setattr(documents, "read_uri_bytes", read)
    with TestClient(api.create_v2_app()) as client:
        assert client.get("/readyz").status_code == 200
        assert (
            client.get("/internal/graph/schema", headers=GRAPH_REFRESH_HEADERS).status_code == 200
        )


def test_catalogue_defers_when_no_pointer_or_lease_exists(tmp_path, monkeypatch):
    monkeypatch.setenv("GRAPH_RELEASE_URI", tmp_path.as_uri())
    monkeypatch.setenv("GRAPH_DCP_BASE_URL", "https://graph.invalid")
    monkeypatch.setenv("DATACOMMONS_SERVICE_NAME", "test")
    with (
        pytest.raises(CataloguePublishDeferred) as caught,
        documents.prepare_catalogue(
            encode_sample(), graph_base_url="https://graph.invalid", ttl_seconds=900
        ),
    ):
        pytest.fail("cannot publish before the release exists")
    assert caught.value.reason == "release_pointer_missing"


@pytest.mark.usefixtures("deployed", "_register_dfo_graph_pack", "release")
def test_stalled_document_read_cannot_exhaust_startup_probe(monkeypatch):
    import asyncio

    async def stalled(_deps):
        await asyncio.Event().wait()

    monkeypatch.setattr(documents, "load", stalled)
    monkeypatch.setattr(surface, "_DOCUMENT_STARTUP_SECONDS", 0.02)
    with TestClient(api.create_v2_app()) as client:
        assert client.get("/readyz").status_code == 200
        assert (
            client.get("/internal/graph/schema", headers=GRAPH_REFRESH_HEADERS).status_code == 200
        )


@pytest.mark.usefixtures("deployed", "_register_dfo_graph_pack", "release")
def test_slow_baseline_and_skills_use_the_same_deadline_as_graph(monkeypatch, skills):
    import asyncio
    from types import SimpleNamespace

    from search.engine import app as search

    clock = SimpleNamespace(elapsed=0.0)
    clock.monotonic = lambda: clock.elapsed
    monkeypatch.setattr(api, "time", clock)
    monkeypatch.setattr(search, "time", clock)
    monkeypatch.setattr(surface, "time", clock)
    app = api.create_v2_app()
    clock.elapsed = 135.0

    async def skills_timeout(**kwargs):
        clock.elapsed += 45.0
        return None

    skills.ready.side_effect = skills_timeout
    completed = False

    async def slow_load(_deps):
        nonlocal completed
        await asyncio.sleep(0.01)
        completed = True

    monkeypatch.setattr(documents, "load", slow_load)
    warm = AsyncMock()
    monkeypatch.setattr(surface, "_warm", warm)
    with TestClient(app) as client:
        assert client.get("/readyz").status_code == 200
        assert not completed
        warm.assert_awaited_once()
