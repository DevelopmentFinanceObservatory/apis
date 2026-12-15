"""Recheck ingestion after Graph document preparation, including on retries."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from dfo_data_tools.indexes.origin_catalogue.build import job
from dfo_data_tools.indexes.origin_catalogue.serving.artifact_tables import (
    CataloguePublishDeferred,
    read_published_pointer,
)
from tests.data_tools.indexes.origin_catalogue.build.test_job import (
    FakeBigQuery,
    bq_responses,
    events,
    import_key_responses,
    run,
)


@pytest.mark.parametrize("retry", [False, True])
@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"lock_owner": "ingestion"}, "ingestion_lock_acquired_during_build"),
        ({"execution": "wf-99"}, "fingerprint_moved_during_build"),
        (None, None),
    ],
)
def test_ingestion_during_preparation(tmp_path, monkeypatch, capsys, retry, change, reason):
    bq = FakeBigQuery(bq_responses())
    attempts = 0

    @contextmanager
    def prepare(*args, **kwargs):
        nonlocal attempts
        attempts += 1
        if retry and attempts == 1:
            raise CataloguePublishDeferred("release_lease_held", "busy")
        if change:
            bq._responses.update(import_key_responses(**change))
        yield lambda: None

    monkeypatch.setenv("DFO_PUBLISH_DOCUMENTS", "true")
    monkeypatch.setattr(job, "entry_points", lambda **_: [SimpleNamespace(load=lambda: prepare)])
    monkeypatch.setattr(job.time, "sleep", lambda _: None)
    run(tmp_path, bq=bq)

    assert attempts == 1 + retry
    event = events(capsys)[-1]
    pointer = read_published_pointer(tmp_path.as_uri())
    if reason:
        assert event["event"] == "origin_catalogue_job_discarded"
        assert event["reason"] == reason
        assert pointer is None
    else:
        assert event["event"] == "origin_catalogue_job_published"
        assert pointer is not None
