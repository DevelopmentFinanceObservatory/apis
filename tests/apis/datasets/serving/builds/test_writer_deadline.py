"""`writer_deadline`: an object lands only when its upload completes before the deadline."""

from __future__ import annotations

from pathlib import Path

import pytest

from dfo_apis.datasets.serving.builds import writer_deadline
from dfo_apis.datasets.serving.builds.writer_deadline import DeadlineObjects
from dfo_apis.datasets.serving.reads.persisted_responses import WorkDeadlinePassed
from tests.apis.datasets.serving.builds._support import DirectoryObjects


def test_an_upload_whose_deadline_passes_while_it_writes_lands_nothing(tmp_path: Path, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(writer_deadline, "_now", lambda: clock[0])
    objects = DirectoryObjects(tmp_path)
    bounded = DeadlineObjects(objects, deadline=10.0)

    with bounded.create("cv_a/done", content_type="") as sink:
        sink.write(b"in time")
    with pytest.raises(WorkDeadlinePassed), bounded.create("cv_a/late", content_type="") as sink:
        sink.write(b"too late")
        clock[0] = 10.0

    assert objects.names() == ["cv_a/done"]
