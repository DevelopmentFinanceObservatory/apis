"""The legacy surfaces start without an implicitly bound graph release."""

import pytest
from fastapi.testclient import TestClient

from dfo_apis.datasets.doors.surface import datasets_surface
from dfo_apis.graph.app import graph_surface
from dfo_apis.presentation.app import presentation_surface
from dfo_apis.skills.app import skills_surface
from dfo_data_tools.indexes.series_coverage.shared import get_coverage_service
from dfo_data_tools.platform.generation.fake import FakeGeneration
from dfo_data_tools.platform.web.app import create_app
from dfo_data_tools.release.serving.service import ReleaseService
from search.engine.app import search_surface
from tests.apis.datasets._artifact_doubles import FakeArtifactStore
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.data_tools.release.serving.test_unbound_startup import (
    _DATASETS_LIVE_DEPENDENCIES,
)
from tests.data_tools.release.serving.test_unbound_startup import (
    service as service,
)
from tests.fixtures import FakeGraph, FakeLLM

pytestmark = pytest.mark.unbound_release


def test_the_composed_app_starts_and_reads_the_code_index_with_no_release_bound(
    service: ReleaseService,
):
    surfaces = [
        search_surface(
            graph=FakeGraph(),
            llm=FakeLLM(),
            sdmx=FakeSdmxClient(observations={}, availability={}),
            generation=FakeGeneration(),
        ),
        datasets_surface(
            artifact_store=FakeArtifactStore(),
            **{name: object() for name in _DATASETS_LIVE_DEPENDENCIES},
        ),
        # Capabilities read neither the graph nor the resolver.
        graph_surface(graph=object(), resolver=object(), coverage=get_coverage_service()),
        presentation_surface(revision_store=object(), frame_store=object()),
        skills_surface(),
    ]
    app = create_app(surfaces)

    with TestClient(app) as client:
        for prefix in ("/api/search", "/api/datasets", "/api/graph"):
            response = client.get(f"{prefix}/capabilities")
            assert response.status_code == 200, response.text
        assert client.get("/api/presentation/healthz").status_code == 200
        assert client.get("/api/skills/healthz").status_code == 200
