"""Pins the composed surface's shutdown: one pool release, the memo registration, and the shared
time budget. The app builds live dependencies over a faked database and external clients."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from dfo_apis.datasets.doors.surface import datasets_surface
from dfo_apis.datasets.execution import deps as deps_module
from dfo_apis.datasets.runtime import generation as generation_module
from dfo_apis.stores.database import provider
from dfo_data_tools.materialise.facets import facet_profile, shared_profiles
from dfo_data_tools.platform.generation.fake import FakeGeneration
from dfo_data_tools.platform.web.app import create_app
from tests.apis.datasets._artifact_doubles import RecordingArtifactStore
from tests.apis.datasets.doors.test_deps_lifecycle import (
    _RecordingGraphReader,
    _RecordingSdmxClient,
    _RecordingTaskClient,
)

_SETTINGS_ENV = {
    "DATASETS_GRAPH_BASE_URL": "https://graph.example.org",
    "DATASETS_SDMX_BASE_URL": "https://sdmx.example.org",
    "DATASETS_ARTIFACT_BUCKET_WORKING": "working-bucket",
    "DATASETS_ARTIFACT_BUCKET_PINNED": "pinned-bucket",
    "DFO_WORKER_URL": "https://worker.example.org",
    "DFO_WORKER_INVOKER_SERVICE_ACCOUNT": "worker-invoker@example.iam.gserviceaccount.com",
    "DFO_TASKS_QUEUE": "projects/example/locations/us-central1/queues/datasets-worker",
}


class _FakeConnection:
    """Minimal DB-API connection for the real pool."""

    def close(self) -> None:
        pass


@pytest.fixture(autouse=True)
def _reset_provider_singleton(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(provider, "pool", None)
    monkeypatch.setattr(provider, "connector", None)
    monkeypatch.setattr(provider, "borrowers", 0)
    yield
    monkeypatch.setattr(provider, "pool", None)
    monkeypatch.setattr(provider, "connector", None)
    monkeypatch.setattr(provider, "borrowers", 0)


def _build_fully_live_app(monkeypatch: pytest.MonkeyPatch):
    """Compose the surface with live dependencies, as `deployed_surfaces()` does."""
    monkeypatch.setenv("DATASET_STORE_RUNTIME_DB_USER", "runtime")
    monkeypatch.delenv("DATASET_STORE_INSTANCE_CONNECTION_NAME", raising=False)
    monkeypatch.setattr(
        "dfo_apis.stores.database.connection.connect", lambda **kwargs: _FakeConnection()
    )
    for var, value in _SETTINGS_ENV.items():
        monkeypatch.setenv(var, value)
    # The process's profile cache builds its own graph and SDMX clients.
    for module in (deps_module, shared_profiles):
        monkeypatch.setattr(module, "build_graph_client", _RecordingGraphReader)
        monkeypatch.setattr(module, "SdmxClient", _RecordingSdmxClient)
    monkeypatch.setattr(deps_module, "LiveArtifactStore", RecordingArtifactStore)
    # The Cloud Tasks constructor requires credentials unavailable to this offline test.
    monkeypatch.setattr(
        deps_module, "build_live_task_client", lambda **_kwargs: _RecordingTaskClient()
    )
    return create_app([datasets_surface()])


def test_the_surface_registers_the_default_scope_memo_on_the_shared_generation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The memo is registered while the surface serves and unregistered when it stops."""
    shared = FakeGeneration()
    monkeypatch.setattr(generation_module, "acquire_shared", lambda **_kwargs: shared)
    monkeypatch.setattr(generation_module, "release_shared", lambda _generation: None)
    app = _build_fully_live_app(monkeypatch)

    with TestClient(app):
        serving = shared.registered_names()

    assert serving == (generation_module.PLACE_SCOPE_MEMO_NAME,)
    assert shared.registered_names() == ()


def test_the_surface_acquires_one_facet_profile_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One Datasets process holds one profile cache, the process's shared one acquired with the
    surface's dependencies, so a mint and a definition rebuild of one spec share its reads and
    its memory bound."""
    built: list[facet_profile.FacetProfileCache] = []
    real_cache = facet_profile.FacetProfileCache

    def recording_cache(**kwargs) -> facet_profile.FacetProfileCache:
        built.append(real_cache(**kwargs))
        return built[-1]

    monkeypatch.setattr(shared_profiles, "FacetProfileCache", recording_cache)
    monkeypatch.setattr(generation_module, "acquire_shared", lambda **_kwargs: FakeGeneration())
    monkeypatch.setattr(generation_module, "release_shared", lambda _generation: None)
    app = _build_fully_live_app(monkeypatch)

    with TestClient(app):
        pass

    assert len(built) == 1
