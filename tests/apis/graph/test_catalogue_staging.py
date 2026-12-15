"""Catalogue staging must not spend the release lease or defeat its checks."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from dfo_apis.graph.doors import release_documents as documents
from dfo_data_tools.indexes.binding.release import current_release
from dfo_data_tools.indexes.origin_catalogue.build import job
from dfo_data_tools.indexes.origin_catalogue.serving import artifact_tables as artifacts
from dfo_data_tools.platform.publication.jobs import acquire_lease, release_lease
from dfo_data_tools.release.format import Pointer
from tests.apis.graph.test_catalogue_documents import _settings
from tests.apis.graph.test_release_documents import release as release
from tests.data_tools.indexes.origin_catalogue.support import encode_sample, publish_sample


@pytest.fixture
def producer(release, tmp_path, monkeypatch):
    root, _, _ = release
    loaded = current_release().loaded
    revision = loaded.manifest.dc_serving_revision
    admin = SimpleNamespace(serving=lambda: SimpleNamespace(token=revision), close=lambda: None)
    monkeypatch.setenv("DFO_PUBLISH_DOCUMENTS", "true")
    monkeypatch.setenv("DATACOMMONS_SERVICE_NAME", "test")
    monkeypatch.setattr(documents, "CloudRunAdmin", lambda **_: admin)
    monkeypatch.setattr(documents, "open_release", lambda *args, **kwargs: loaded)
    monkeypatch.setattr(documents, "read_pointer", lambda _: Pointer(loaded.manifest.release_id))
    return root, _settings(tmp_path)


def test_slow_staging_and_retry_upload_once(producer, monkeypatch):
    root, settings = producer
    elapsed = 0
    build = encode_sample()
    files = set()
    upload = artifacts.write_uri_bytes_if_unchanged
    contender = None

    def slow_upload(uri, data, **kwargs):
        nonlocal elapsed
        if "/versions/" in uri:
            assert uri not in files
            files.add(uri)
            elapsed += 30
        return upload(uri, data, **kwargs)

    def prepare(*args):
        nonlocal elapsed, contender
        if contender is None:
            contender = acquire_lease(root, build_id="other", ttl_seconds=900)
            assert contender is not None
        else:
            elapsed += 510
        return lambda: None

    def sleep(seconds):
        nonlocal elapsed
        assert contender is not None and release_lease(root, contender)
        elapsed += seconds

    clock = SimpleNamespace(monotonic=lambda: elapsed, sleep=sleep)
    monkeypatch.setattr(documents, "time", clock)
    monkeypatch.setattr(job, "time", clock)
    monkeypatch.setattr(artifacts, "write_uri_bytes_if_unchanged", slow_upload)
    monkeypatch.setattr(documents, "_prepare", prepare)
    assert job._try_publish(settings, build, expected_generation=None, started=0)
    assert len(files) == len(build.files) + 1
    pointer = artifacts.read_published_pointer(settings.artifact_uri)
    assert pointer is not None and pointer.build_id == build.manifest.build_id


def test_release_moves_during_preparation(producer, monkeypatch):
    _, settings = producer

    def advance(*args):
        monkeypatch.setattr(documents, "read_pointer", lambda _: Pointer("new"))
        return lambda: pytest.fail("published documents for a superseded release")

    monkeypatch.setattr(documents, "_prepare", advance)
    with pytest.raises(artifacts.CataloguePublishDeferred, match="Graph release changed"):
        job._publish(settings, encode_sample(), expected_generation=None)
    assert artifacts.read_published_pointer(settings.artifact_uri) is None


def test_staged_catalogue_loses_pointer_race(producer, monkeypatch):
    _, settings = producer

    def advance(*args):
        publish_sample(settings.artifact_uri, build_id="winner")
        return lambda: None

    monkeypatch.setattr(documents, "_prepare", advance)
    assert not job._publish(settings, encode_sample(), expected_generation=None)
    pointer = artifacts.read_published_pointer(settings.artifact_uri)
    assert pointer is not None and pointer.build_id == "winner"


def test_preparation_cannot_outlive_catalogue_grace(producer, monkeypatch):
    _, settings = producer
    monkeypatch.setattr(job, "time", SimpleNamespace(monotonic=lambda: job.MAX_RUN_SECONDS))
    monkeypatch.setattr(documents, "_prepare", lambda *args: lambda: None)
    assert job._try_publish(settings, encode_sample(), expected_generation=None, started=0) is None
    assert artifacts.read_published_pointer(settings.artifact_uri) is None


def test_mixed_generation_does_not_poison_a_retry(producer, monkeypatch):
    _, settings = producer
    revisions = iter([current_release().manifest.dc_serving_revision, "changed"])
    admin = SimpleNamespace(
        serving=lambda: SimpleNamespace(token=next(revisions)), close=lambda: None
    )
    monkeypatch.setattr(documents, "CloudRunAdmin", lambda **_: admin)
    monkeypatch.setattr(
        documents, "_prepare", lambda *args: lambda: pytest.fail("wrote mixed-generation documents")
    )
    with pytest.raises(artifacts.CataloguePublishDeferred, match="mixer changed"):
        job._publish(settings, encode_sample(), expected_generation=None)
    assert artifacts.read_published_pointer(settings.artifact_uri) is None
