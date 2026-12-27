"""A failed warm attempt leaves the same background builder serving Search."""

import asyncio
import threading

import pytest
from fastapi.testclient import TestClient

import dfo_apis.app as service
from dfo_data_tools.indexes.skills_index import shared
from dfo_data_tools.indexes.skills_index.types import SkillsIndex
from search.engine import app as search
from tests.apis.app.test_warm_before_ready import skills as skills
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.fixtures import FakeGraph, FakeLLM


@pytest.fixture(autouse=True)
def recovery(skills, monkeypatch):
    monkeypatch.setenv("DFO_WARM_BEFORE_READY", "true")
    monkeypatch.setenv("DFO_WARM_COLD_FALLBACK", "true")
    monkeypatch.setenv("DFO_V2_MOUNT_SERVICE", "true")


def test_failed_build_retries_after_readiness(monkeypatch, caplog):
    retry = threading.Event()
    attempts = 0
    ready = SkillsIndex(skills={}, node_to_skills={}, issues=(), may_omit_published_skills=False)

    def build(*, graph):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise OSError("graph unavailable")
        assert retry.wait(timeout=10)
        return ready

    def surface(**kwargs):
        return search.search_surface(
            graph=FakeGraph(), llm=FakeLLM(), sdmx=FakeSdmxClient(), **kwargs
        )

    monkeypatch.setattr(shared, "build_index", build)
    monkeypatch.setattr(shared, "SKILLS_INDEX_FIRST_BUILD_RETRY_INITIAL_SECONDS", 0.01)
    monkeypatch.setattr(service, "search_surface", surface)
    app = service.create_v2_app()
    with TestClient(app) as client:
        index = app.state.search_deps.skills_index
        assert index.index is None
        assert client.get("/readyz").status_code == 200
        assert client.get("/v2").status_code == 200
        assert "Starting Search without a skills index" in caplog.text

        async def recover():
            async with asyncio.timeout(5):
                while index.index is None:
                    await index.wait_for_build_attempt()

        retry.set()
        assert client.portal is not None
        client.portal.call(recover)
        assert index.index is ready
        assert attempts == 2


def test_warm_failure_does_not_hide_required_resolver_error(monkeypatch):
    def missing_cache():
        raise RuntimeError("RESOLVEKIT_CACHE_DIR is required")

    monkeypatch.setattr(search, "acquire_shared", missing_cache)
    with (
        pytest.raises(RuntimeError, match="RESOLVEKIT_CACHE_DIR"),
        TestClient(service.create_v2_app()),
    ):
        pytest.fail("startup succeeded without resolver configuration")


def test_unexpected_skills_wait_failure_starts_cold(skills, caplog):
    skills.ready.side_effect = TimeoutError("skills warmup timed out")
    with TestClient(service.create_v2_app()) as client:
        assert client.get("/readyz").status_code == 200
        assert "Skills index warmup failed" in caplog.text
