"""Both Graph producers publish their pair before either pointer moves."""

from __future__ import annotations

import gc
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from dfo_apis.graph import app as surface
from dfo_apis.graph import release_documents as documents
from dfo_data_tools.indexes.binding.catalogue import bound_catalogue
from dfo_data_tools.indexes.binding.release import current_release
from dfo_data_tools.indexes.origin_catalogue.build import job
from dfo_data_tools.indexes.origin_catalogue.serving.artifact import candidate_catalogue
from dfo_data_tools.indexes.origin_catalogue.serving.artifact_tables import read_published_pointer
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import CatalogueSnapshot
from dfo_data_tools.indexes.origin_catalogue.serving.service import CatalogueService
from dfo_data_tools.platform.publication.jobs import acquire_lease, release_lease
from tests.apis.graph.conftest import GRAPH_REFRESH_HEADERS, native_graph_app
from tests.apis.graph.test_release_documents import release as release
from tests.data_tools.indexes.origin_catalogue.support import encode_sample, publish_sample


def _settings(tmp_path: Path) -> job.JobSettings:
    return job.JobSettings(
        ORIGIN_CATALOGUE_URI=(tmp_path / "output").as_uri(),
        ORIGIN_CATALOGUE_BQ_CONNECTION="project.region.connection",
        DATASETS_GRAPH_BASE_URL="https://graph.invalid",
    )


def test_default_does_not_load_document_provider(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("DFO_PUBLISH_DOCUMENTS", raising=False)
    monkeypatch.setattr(job, "entry_points", lambda **_: pytest.fail("unexpected discovery"))
    assert job._publish(_settings(tmp_path), encode_sample(), expected_generation=None)


@pytest.mark.parametrize("moved", [True, False])
def test_catalogue_producer_holds_release_lease(
    release, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, moved: bool
):
    root, _, _ = release
    loaded = current_release().loaded
    revision = loaded.manifest.dc_serving_revision
    tokens = iter([revision, "changed" if moved else revision])
    monkeypatch.setenv("DFO_PUBLISH_DOCUMENTS", "true")
    monkeypatch.setenv("DATACOMMONS_SERVICE_NAME", "test")
    monkeypatch.setenv("ORIGIN_CATALOGUE_UN_SYSTEM_ENABLED", "true")
    monkeypatch.setattr(documents, "open_release", lambda *args, **kwargs: loaded)
    admin = SimpleNamespace(serving=lambda: SimpleNamespace(token=next(tokens)), close=lambda: None)
    monkeypatch.setattr(documents, "CloudRunAdmin", lambda **_: admin)

    def providers(*, group, name):
        assert (group, name) == ("dfo.catalogue", "prepare")
        return [SimpleNamespace(load=lambda: documents.prepare_catalogue)]

    monkeypatch.setattr(job, "entry_points", providers)
    settings = _settings(tmp_path)
    build = encode_sample(build_id="build-b")
    publish = job.publish_build

    def checked_publish(*args, **kwargs):
        assert acquire_lease(root, build_id="other", ttl_seconds=300) is None
        with bound_catalogue(candidate_catalogue(build, un_system_enabled=True)):
            assert documents._read(root).catalogue_id == "build-b"
        return publish(*args, **kwargs)

    monkeypatch.setattr(job, "publish_build", checked_publish)
    if moved:
        with pytest.raises(RuntimeError, match="mixer changed"):
            job._publish(settings, build, expected_generation=None)
        assert read_published_pointer(settings.artifact_uri) is None
    else:
        assert job._publish(settings, build, expected_generation=None)
    lease = acquire_lease(root, build_id="other", ttl_seconds=300)
    assert lease is not None
    assert release_lease(root, lease)


def _catalogues_held() -> set[int]:
    """The ids of the catalogues in memory."""
    return {id(held) for held in gc.get_objects() if type(held) is CatalogueSnapshot}


@pytest.mark.usefixtures("_register_dfo_graph_pack")
def test_catalogue_swap_waits_for_matching_documents(
    release, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    root, _, reader = release
    uri = (tmp_path / "catalogue").as_uri()
    service = CatalogueService(artifact_uri=uri, recheck_seconds=0)
    monkeypatch.setattr(surface, "get_catalogue_service", lambda: service)
    documents.prepare(root, current_release().loaded)()
    with TestClient(native_graph_app(warm_before_ready=True)) as client:
        candidate = publish_sample(uri, build_id="build-b")
        before = _catalogues_held()
        gc.disable()
        try:
            with pytest.raises(FileNotFoundError):
                service.snapshot_current()
            # The refused build is freed with its error, before any garbage collection.
            assert _catalogues_held() <= before
        finally:
            gc.enable()
        assert service.loaded_build_id() == "build-a"
        snapshot = candidate_catalogue(candidate, un_system_enabled=True)
        documents._prepare(root, current_release().loaded, snapshot)()
        assert service.snapshot_current().build_id == "build-b"
        assert (
            client.get("/internal/graph/schema", headers=GRAPH_REFRESH_HEADERS).status_code == 200
        )
        assert sum(reader.calls.values()) == 0
    publish_sample(uri, build_id="build-c")
    assert service.snapshot_current().build_id == "build-c"


def test_catalogue_cannot_promote_during_release_publication(
    release, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    root, _, _ = release
    monkeypatch.setenv("DFO_PUBLISH_DOCUMENTS", "true")
    settings = _settings(tmp_path)
    held = acquire_lease(root, build_id="release", ttl_seconds=300)
    assert held is not None
    with pytest.raises(RuntimeError, match="publication in progress"):
        job._publish(settings, encode_sample(), expected_generation=None)
    assert read_published_pointer(settings.artifact_uri) is None
    assert release_lease(root, held)
