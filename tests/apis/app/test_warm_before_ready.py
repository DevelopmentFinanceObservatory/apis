"""Readiness covers the complete service lifespan and the first skills build."""

from __future__ import annotations

import logging
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

import dfo_apis.app as service
from dfo_apis.search.service.surface.app import search_surface
from dfo_data_tools.indexes.skills_index.shared import SharedSkillsIndex
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.fixtures import FakeGraph, FakeLLM


@pytest.fixture
def skills(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    index = AsyncMock(spec=SharedSkillsIndex)

    def search(*, warm_before_ready, **kwargs):
        return search_surface(
            graph=FakeGraph(),
            llm=FakeLLM(),
            sdmx=FakeSdmxClient(),
            skills_index=index,
            warm_before_ready=warm_before_ready,
            **kwargs,
        )

    monkeypatch.setattr(service, "search_surface", search)
    for surface in ("GRAPH", "SKILLS", "DATASETS", "PRESENTATION", "WORKER"):
        monkeypatch.delenv(f"DFO_{surface}_SURFACE", raising=False)
    monkeypatch.delenv("DFO_WARM_BEFORE_READY", raising=False)
    return index


def test_default_startup_does_not_wait_or_publish_probe(skills: AsyncMock) -> None:
    with TestClient(service.create_app()) as client:
        assert client.get("/readyz").status_code == 404
        skills.ready.assert_not_awaited()


def test_probe_is_only_ready_in_lifespan(skills, monkeypatch, caplog) -> None:
    monkeypatch.setenv("DFO_WARM_BEFORE_READY", "true")
    monkeypatch.setenv("DFO_STARTUP_TIMINGS", "true")
    caplog.set_level(logging.INFO, logger="dfo_apis.app")
    app = service.create_app()
    assert TestClient(app).get("/readyz").status_code == 503
    with TestClient(app) as client:
        skills.ready.assert_awaited_once()
        assert client.get("/readyz").status_code == 200
        assert "/readyz" not in app.openapi()["paths"]
        assert "apis_surface_started" in caplog.text
    assert TestClient(app).get("/readyz").status_code == 503


def test_failed_index_prevents_readiness(skills, monkeypatch) -> None:
    monkeypatch.setenv("DFO_WARM_BEFORE_READY", "true")
    skills.ready.return_value = None
    app = service.create_app()
    with pytest.raises(RuntimeError, match="first skills index"), TestClient(app):
        pytest.fail("startup succeeded with no index")
    assert TestClient(app).get("/readyz").status_code == 503
