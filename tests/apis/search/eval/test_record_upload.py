"""Copying run records to the eval runs bucket with create permission alone."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest
from dfo_evals.records import Run, write_run
from google.api_core.exceptions import PreconditionFailed

from dfo_apis.search.eval.record_upload import ObjectExistsError, upload_runs
from dfo_apis.search.eval.run.run_record import record_manifest

STARTED_AT = datetime(2026, 11, 26, 4, 17, tzinfo=UTC)


class FakeBlob:
    """An object handle that records each upload, refusing names the bucket holds."""

    def __init__(self, bucket: FakeBucket, name: str) -> None:
        self.bucket = bucket
        self.name = name

    def upload_from_filename(self, filename: str, *, if_generation_match: int) -> None:
        """Create the object, or refuse when it exists, as a generation-0 precondition does."""
        assert if_generation_match == 0
        if self.name in self.bucket.objects:
            raise PreconditionFailed("object exists")
        self.bucket.objects[self.name] = Path(filename).read_text()
        self.bucket.uploads.append(self.name)


class FakeBucket:
    """A bucket in memory that hands out ``FakeBlob`` handles without reading anything."""

    def __init__(self, objects: dict[str, str] | None = None) -> None:
        self.objects = dict(objects or {})
        self.uploads: list[str] = []

    def blob(self, blob_name: str) -> FakeBlob:
        """A handle on ``blob_name``."""
        return FakeBlob(self, blob_name)


def write_record(root: Path, run_id: str) -> None:
    """Write an empty run record ``run_id`` under ``root``."""
    manifest = record_manifest(
        run_id=run_id,
        started_at=STARTED_AT,
        finished_at=STARTED_AT,
        revision="abc",
        environment={},
        dataset_digest="sha256:d",
    )
    write_run(root=root, run=Run(manifest=manifest, results=()))


def test_each_run_goes_up_results_first_then_manifest(tmp_path):
    write_record(tmp_path, "nightly-1")
    bucket = FakeBucket()

    created = upload_runs(bucket=bucket, root=tmp_path)

    assert (
        created
        == bucket.uploads
        == [
            "apis-search/nightly-1/results.jsonl",
            "apis-search/nightly-1/manifest.json",
        ]
    )
    assert '"run_id": "nightly-1"' in bucket.objects["apis-search/nightly-1/manifest.json"]


def test_an_object_the_bucket_holds_stops_the_run_before_its_manifest(tmp_path):
    """A manifest beside another run's results would join two runs, so the upload stops."""
    write_record(tmp_path, "nightly-1")
    bucket = FakeBucket({"apis-search/nightly-1/results.jsonl": "another run"})

    with pytest.raises(
        ObjectExistsError,
        match=r"results\.jsonl already exists.*created so far: \[\]\. This upload did not "
        r"write the manifest\. Unless an earlier upload of this same record completed the "
        r"run.*dispatch the nightly again from dev, which records it under a new id\.$",
    ) as raised:
        upload_runs(bucket=bucket, root=tmp_path)
    assert "artifact" not in str(raised.value)
    assert bucket.uploads == []
    assert "apis-search/nightly-1/manifest.json" not in bucket.objects


def test_a_manifest_the_bucket_holds_after_this_upload_created_the_results_is_this_runs(
    tmp_path,
):
    """A lost response on the manifest's create leaves a complete run, and the error says so."""
    write_record(tmp_path, "nightly-1")
    bucket = FakeBucket({"apis-search/nightly-1/manifest.json": "this run, retried"})

    with pytest.raises(
        ObjectExistsError,
        match=r"manifest\.json already exists.*created so far: "
        r"\['apis-search/nightly-1/results\.jsonl'\]\. This upload created results\.jsonl.*"
        r"This run is complete and readers see it\.$",
    ):
        upload_runs(bucket=bucket, root=tmp_path)
    assert bucket.uploads == ["apis-search/nightly-1/results.jsonl"]


def test_a_collision_names_the_runs_after_it_that_were_not_attempted(tmp_path):
    """A root of several runs stops at the first collision; the error lists the rest."""
    for run_id in ("nightly-1", "nightly-2", "nightly-3"):
        write_record(tmp_path, run_id)
    bucket = FakeBucket({"apis-search/nightly-1/results.jsonl": "uploaded earlier"})

    with pytest.raises(
        ObjectExistsError,
        match=r"Unless an earlier upload.*The runs after it were not attempted: "
        r"\['nightly-2', 'nightly-3'\]\.$",
    ):
        upload_runs(bucket=bucket, root=tmp_path)
    assert bucket.uploads == []


def test_a_manifest_collision_on_a_middle_run_names_only_the_runs_after_it(tmp_path):
    """Runs before the collision are uploaded; the error lists only those after it."""
    for run_id in ("nightly-1", "nightly-2", "nightly-3"):
        write_record(tmp_path, run_id)
    bucket = FakeBucket({"apis-search/nightly-2/manifest.json": "this run, retried"})

    with pytest.raises(
        ObjectExistsError,
        match=r"nightly-2/manifest\.json already exists.*This run is complete and readers see "
        r"it\. The runs after it were not attempted: \['nightly-3'\]\.$",
    ):
        upload_runs(bucket=bucket, root=tmp_path)
    assert bucket.uploads == [
        "apis-search/nightly-1/results.jsonl",
        "apis-search/nightly-1/manifest.json",
        "apis-search/nightly-2/results.jsonl",
    ]


def test_a_root_without_records_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        upload_runs(bucket=FakeBucket(), root=tmp_path)
