"""A catalogue tick can wait or defer, but must never commit outside the lease."""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

from dfo_apis.graph.doors import release_documents as documents
from dfo_data_tools.indexes.binding.release import current_release
from dfo_data_tools.indexes.origin_catalogue.build import job
from dfo_data_tools.indexes.origin_catalogue.serving.artifact_tables import (
    CataloguePublishDeferred,
    read_published_pointer,
)
from dfo_data_tools.platform.publication.jobs import acquire_lease, release_lease
from tests.apis.graph.test_catalogue_documents import _settings
from tests.apis.graph.test_release_documents import release as release
from tests.data_tools.indexes.origin_catalogue.build.test_job import Clock, logged, run
from tests.data_tools.indexes.origin_catalogue.support import encode_sample


@pytest.mark.parametrize("reason", ["release_lease_held", "serving_revision_moved"])
def test_scheduled_deferral_keeps_current_and_heartbeat(tmp_path, monkeypatch, capsys, reason):
    monkeypatch.delenv("DFO_PUBLISH_DOCUMENTS", raising=False)
    clock = Clock()
    run(tmp_path, clock=clock)
    logged(capsys)
    published = read_published_pointer(tmp_path.as_uri())
    assert published is not None
    clock.offset += 8 * 86400

    def defer(*args, **kwargs):
        raise CataloguePublishDeferred(reason, "retry")

    monkeypatch.setattr(job, "_publish", defer)
    run(tmp_path, clock=clock)
    events = logged(capsys)
    assert any(
        e["event"] == "origin_catalogue_job_skipped" and e["reason"] == reason for e in events
    )
    assert events[-1]["event"] == "origin_catalogue_job_heartbeat"
    assert events[-1]["build_id"] == published.build_id
    assert read_published_pointer(tmp_path.as_uri()) == published


@pytest.mark.parametrize("recovers", [True, False])
def test_first_publication_retries_with_a_bound(tmp_path, monkeypatch, recovers):
    elapsed = 0

    def sleep(seconds):
        nonlocal elapsed
        elapsed += seconds
        assert elapsed <= 300

    def publish(*args, **kwargs):
        if not recovers or not elapsed:
            raise CataloguePublishDeferred("release_lease_held", "busy")
        return True

    monkeypatch.setattr(job, "_publish", publish)
    monkeypatch.setattr(job, "time", SimpleNamespace(monotonic=lambda: elapsed, sleep=sleep))
    result = job._try_publish(
        _settings(tmp_path), encode_sample(), expected_generation=None, started=0
    )
    if recovers:
        assert result is True and elapsed == 30
    else:
        assert result is None and elapsed == 300


@pytest.mark.parametrize("reclaimed", [False, True])
def test_slow_catalogue_upload_cannot_outlive_lease(release, tmp_path, monkeypatch, reclaimed):
    root, _, _ = release
    loaded = current_release().loaded
    revision = loaded.manifest.dc_serving_revision
    admin = SimpleNamespace(serving=lambda: SimpleNamespace(token=revision), close=lambda: None)
    monkeypatch.setenv("DFO_PUBLISH_DOCUMENTS", "true")
    monkeypatch.setenv("DATACOMMONS_SERVICE_NAME", "test")
    monkeypatch.setattr(documents, "CloudRunAdmin", lambda **_: admin)
    monkeypatch.setattr(documents, "open_release", lambda *args, **kwargs: loaded)
    monkeypatch.setattr(documents, "_prepare", lambda *args: lambda: None)
    elapsed = 0
    monkeypatch.setattr(documents, "time", SimpleNamespace(monotonic=lambda: elapsed))
    new_owner = None
    publish = job.publish_build

    def slow(*args, **kwargs):
        nonlocal elapsed, new_owner
        if reclaimed:
            new_owner = acquire_lease(
                root, build_id="other", ttl_seconds=900, now=lambda: time.time() + 901
            )
            assert new_owner is not None
        else:
            elapsed = 481
        return publish(*args, **kwargs)

    monkeypatch.setattr(job, "publish_build", slow)
    settings = _settings(tmp_path)
    with pytest.raises(CataloguePublishDeferred, match="No safe time"):
        job._publish(settings, encode_sample(), expected_generation=None)
    assert read_published_pointer(settings.artifact_uri) is None
    if new_owner is not None:
        assert release_lease(root, new_owner)
