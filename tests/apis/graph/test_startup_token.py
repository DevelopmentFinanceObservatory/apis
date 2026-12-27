"""A generation acquired by Search may no longer be current at Graph startup."""

from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

import dfo_apis.app as api
from dfo_apis.graph import app as surface
from dfo_data_tools.indexes.binding.release import current_release
from dfo_data_tools.platform.generation.provider import GraphGeneration
from dfo_data_tools.platform.generation.source import GenerationReadResult
from tests.apis.app.test_warm_before_ready import skills as skills
from tests.apis.graph.test_release_documents import release as release

pytestmark = pytest.mark.usefixtures("mount_native_graph")


@pytest.mark.usefixtures("_register_dfo_graph_pack", "skills")
def test_startup_rechecks_recently_acquired_generation(release, monkeypatch):
    token = current_release().manifest.dc_serving_revision

    class Source:
        def read(self):
            return GenerationReadResult(token=token)

    generation = GraphGeneration(source=Source(), clock=lambda: 0.0)
    generation.refresh_now()
    token = "changed-before-graph-started"
    monkeypatch.setattr(surface, "acquire_shared_generation", lambda **kwargs: generation)
    monkeypatch.setenv("DFO_WARM_BEFORE_READY", "true")
    monkeypatch.setenv("DFO_GRAPH_SURFACE", "true")
    warm = AsyncMock()
    monkeypatch.setattr(surface, "_warm", warm)
    with TestClient(api.create_v2_app()) as client:
        assert client.get("/readyz").status_code == 200
        assert generation.stamp().token == token
        warm.assert_awaited_once()
