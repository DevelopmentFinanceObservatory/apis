"""The v2 `cv_` (`stores.database.version_id`), the files a build attempt writes (`builds.files`) through
the GCS create-only writer (`stores.artifacts.named`), a job's progress writes
(`builds.build.JobProgress`) and the problem a refused job stores (`v2_jobs.job_problem`)."""

from __future__ import annotations

import hashlib
import io
import re
import threading
import time
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pyarrow.parquet as pq
import pytest
from dfo_frame_grammar import mint_content_version, stream_frame_sha256
from dfo_frame_grammar.grammar import ComposedUnit, StatVarPart, UnitRequest

from dfo_apis.datasets.execution.v2_jobs import (
    _fail,
    is_period_gone,
    job_problem,
    period_gone_problem,
)
from dfo_apis.datasets.render.unit_labels import composed_prices_label
from dfo_apis.datasets.serving.builds.build import (
    JobProgress,
    under_recorded_periods,
    under_recorded_window,
    version_sources,
)
from dfo_apis.datasets.serving.builds.files import CsvEnrichment, attempt_names, write_version_files
from dfo_apis.datasets.serving.operations.jobs import Job
from dfo_apis.stores.artifacts.named import (
    GcsNamedObjects,
    ObjectMissing,
    ObjectNameTaken,
    ObjectSink,
)
from dfo_apis.stores.database.version_id import base_version_id
from dfo_apis.stores.database.write_grants import WriteGrant
from dfo_apis.v2.codes import error_body, stored_problem
from dfo_apis.v2.problems import problem_response
from dfo_data_tools.indexes.binding.catalogue import bound_catalogue
from dfo_data_tools.indexes.binding.release import current_release
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.origin_catalogue.tables.origins import BASE, DFO
from dfo_data_tools.indexes.series_coverage.coverage_types import Estimate
from dfo_data_tools.materialise.run.dependencies import Dependencies
from dfo_data_tools.materialise.vocabulary.errors import PinnedPeriodGoneError
from dfo_data_tools.materialise.vocabulary.progress import MaterialisationCancelled, RowProgress
from dfo_data_tools.materialise.vocabulary.window import RecordedRead, RequestedWindow
from dfo_data_tools.platform.wire.problem import Cause, ProblemSpec
from tests.apis.datasets._frame_chunks import frame_chunks_of
from tests.apis.datasets.serving.builds._support import grant_for
from tests.apis.stores.artifacts.conftest import FakeGCSClient
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import FakeCatalogue, provenance_row

_COLUMNS = ("stat_var", "recipient", "time_period", "value", "unit", "provenance")
_ROWS = [
    ("dcid:SV_A", recipient, year, 1.0 + at, "USD", "p1")
    for at, recipient in enumerate(("country/ETH", "country/KEN"))
    for year in ("2021", "2022")
]
_DATASET = "spec_" + "d" * 32
_OTHER = "spec_" + "e" * 32


def _rows_sha256(chunks: list[list[tuple]]) -> str:
    return stream_frame_sha256(frame_chunks_of(_COLUMNS, chunks)())


class TestVersionId:
    def test_the_same_rows_of_one_dataset_have_one_id_however_they_are_chunked(self):
        whole = base_version_id(dataset_id=_DATASET, rows_sha256=_rows_sha256([_ROWS]))
        chunked = base_version_id(
            dataset_id=_DATASET, rows_sha256=_rows_sha256([_ROWS[:1], _ROWS[1:]])
        )

        assert whole == chunked
        assert whole.startswith("cv_") and len(whole) == 35

    def test_another_dataset_or_other_rows_have_another_id(self):
        digest = _rows_sha256([_ROWS])
        other_rows = _rows_sha256([[*_ROWS[:-1], (*_ROWS[-1][:3], 9.0, "USD", "p1")]])
        ids = {
            base_version_id(dataset_id=_DATASET, rows_sha256=digest),
            base_version_id(dataset_id=_OTHER, rows_sha256=digest),
            base_version_id(dataset_id=_DATASET, rows_sha256=other_rows),
        }

        assert len(ids) == 3

    def test_a_v2_id_never_equals_the_v1_content_version_of_the_same_rows(self):
        digest = _rows_sha256([_ROWS])

        assert base_version_id(dataset_id=_DATASET, rows_sha256=digest) != (
            mint_content_version(frame_sha256=digest)
        )

    @pytest.mark.parametrize(
        ("dataset", "digest"), [(_DATASET, "A" * 64), (_DATASET, "0" * 63), ("cv_x", "0" * 64)]
    )
    def test_a_malformed_input_is_refused(self, dataset, digest):
        with pytest.raises(ValueError):
            base_version_id(dataset_id=dataset, rows_sha256=digest)


class _HookedSends:
    """`GcsNamedObjects` that calls `on_send` with a file's name as its sink closes, before the
    object is stored."""

    def __init__(self, client: FakeGCSClient, on_send: Callable[[str], object]) -> None:
        self._inner = GcsNamedObjects(client=client, bucket="working", tier="working")  # ty: ignore[invalid-argument-type]
        self._on_send = on_send

    @property
    def bucket(self) -> str:
        return self._inner.bucket

    @contextmanager
    def create(
        self, object_name: str, *, grant: WriteGrant, content_type: str
    ) -> Generator[ObjectSink]:
        with self._inner.create(object_name, grant=grant, content_type=content_type) as sink:
            yield sink
            self._on_send(object_name.rsplit("/", 1)[1])


_ATTEMPT_NAMES = attempt_names(version_id="cv_" + "a" * 32, job_id="job_1", attempt=1)
_TAKEN = ObjectNameTaken(bucket="working", object_name="codes.json")


def _write_attempt(objects, chunks=None, progress=None):
    return write_version_files(
        chunks or frame_chunks_of(_COLUMNS, [_ROWS]),
        version_id="cv_" + "a" * 32,
        job_id="job_1",
        attempt=1,
        objects=objects,
        grant=grant_for(objects, *_ATTEMPT_NAMES),
        enrichment=CsvEnrichment(fields={}, code_index=get_index()),
        progress=progress,
    )


_READS_BEFORE_THE_FILES = 1
"""How often a write reads the frame before it encodes the first file: once, for what the variables
are broken down by."""


class TestSends:
    def test_the_four_files_are_sent_at_the_same_time(self):
        client = FakeGCSClient()
        # Each send waits for the other three, so sends in turn break the barrier.
        all_sending = threading.Barrier(4, timeout=5)

        files = _write_attempt(_HookedSends(client, lambda _name: all_sending.wait()))

        assert set(client.bucket("working").objects) == {f.object_name for f in files.values()}

    def test_a_file_is_sent_while_a_later_one_is_encoded(self):
        client = FakeGCSClient()
        sending = threading.Event()
        chunks = frame_chunks_of(_COLUMNS, [_ROWS])
        encoded = -_READS_BEFORE_THE_FILES

        def last_waits_for_a_send():
            nonlocal encoded
            encoded += 1
            if encoded == 4:
                assert sending.wait(1)
            return chunks()

        _write_attempt(_HookedSends(client, lambda _name: sending.set()), last_waits_for_a_send)

    @pytest.mark.parametrize(
        ("codes_error", "raised"),
        [
            pytest.param(RuntimeError("codes.json"), "data.parquet", id="first-in-file-order"),
            pytest.param(_TAKEN, "codes.json", id="a-taken-name-first"),
        ],
    )
    def test_every_failed_send_is_logged_and_one_raised_once_every_send_ended(
        self, caplog, codes_error, raised
    ):
        client = FakeGCSClient()
        codes_failed, data_failed = threading.Event(), threading.Event()

        def on_send(name: str) -> None:
            if name == "codes.json":
                codes_failed.set()
                raise codes_error
            if name == "data.parquet":
                assert codes_failed.wait(5)
                data_failed.set()
                raise RuntimeError(name)
            if name == "data.csv":
                assert data_failed.wait(5)

        with pytest.raises(RuntimeError, match=re.escape(raised)):
            _write_attempt(_HookedSends(client, on_send))

        stored = {name.rsplit("/", 1)[1] for name in client.bucket("working").objects}
        assert stored == {"canonical.parquet", "data.csv"}
        assert [name in caplog.text for name in _ATTEMPT_NAMES] == [False, True, False, True]

    @pytest.mark.parametrize(
        ("send_error", "raised"),
        [
            pytest.param(None, ValueError, id="sent"),
            pytest.param(RuntimeError("503"), ValueError, id="failed"),
            pytest.param(_TAKEN, ObjectNameTaken, id="taken"),
        ],
    )
    def test_a_failure_to_encode_waits_for_the_send_that_started(self, caplog, send_error, raised):
        client = FakeGCSClient()
        encoding_failed = threading.Event()
        chunks = frame_chunks_of(_COLUMNS, [_ROWS])
        encoded = -_READS_BEFORE_THE_FILES

        def second_fails():
            nonlocal encoded
            encoded += 1
            if encoded == 2:
                encoding_failed.set()
                raise ValueError("a row the writer refuses")
            return chunks()

        def on_send(_name: str) -> None:
            assert encoding_failed.wait(5)
            time.sleep(0.05)  # a write that does not wait raises before the object is stored
            if send_error is not None:
                raise send_error

        with pytest.raises(raised):
            _write_attempt(_HookedSends(client, on_send), second_fails)

        canonical, named, *_ = _ATTEMPT_NAMES
        assert set(client.bucket("working").objects) == ({canonical} if not send_error else set())
        assert (canonical in caplog.text, named in caplog.text) == (send_error is not None, True)

    @pytest.mark.parametrize(
        ("cancelled_in_file", "send_error", "raised"),
        [
            pytest.param(2, None, MaterialisationCancelled, id="second-file"),
            pytest.param(4, None, MaterialisationCancelled, id="last-file"),
            pytest.param(2, _TAKEN, ObjectNameTaken, id="taken"),
        ],
    )
    def test_a_cancelled_progress_sends_no_file_after_the_ones_encoded(
        self, cancelled_in_file, send_error, raised
    ):
        client = FakeGCSClient()
        progress = RowProgress()
        chunks = frame_chunks_of(_COLUMNS, [_ROWS])
        encoded = -_READS_BEFORE_THE_FILES

        def cancelling():
            nonlocal encoded
            encoded += 1
            if encoded == cancelled_in_file:
                progress.cancel()
            return chunks()

        def on_send(_name: str) -> None:
            if send_error is not None:
                raise send_error

        with pytest.raises(raised):
            _write_attempt(_HookedSends(client, on_send), cancelling, progress)

        assert encoded == cancelled_in_file
        stored = {*_ATTEMPT_NAMES[: cancelled_in_file - 1]} if send_error is None else set()
        assert set(client.bucket("working").objects) == stored


class TestFiles:
    def test_an_attempt_writes_its_files_under_its_own_names(self):
        client = FakeGCSClient()
        objects = GcsNamedObjects(client=client, bucket="working", tier="working")  # ty: ignore[invalid-argument-type]

        chunks = frame_chunks_of(_COLUMNS, [_ROWS[:2], _ROWS[2:]])
        columns = next(chunks()).columns

        files = write_version_files(
            chunks,
            version_id="cv_" + "a" * 32,
            job_id="job_1",
            attempt=2,
            objects=objects,
            grant=grant_for(
                objects, *attempt_names(version_id="cv_" + "a" * 32, job_id="job_1", attempt=2)
            ),
            enrichment=CsvEnrichment(fields={}, code_index=get_index()),
        )

        stored = client.bucket("working").objects
        prefix = "cv_" + "a" * 32 + "/job_1.2/"
        assert {f: file.object_name for f, file in files.items()} == {
            "parquet": prefix + "canonical.parquet",
            "data": prefix + "data.parquet",
            "csv": prefix + "data.csv",
            "codes": prefix + "codes.json",
        }
        for file in files.values():
            data = stored[file.object_name]
            assert (file.bytes, file.sha256) == (len(data), hashlib.sha256(data).hexdigest())
        table = pq.read_table(io.BytesIO(stored[prefix + "canonical.parquet"]))
        # One column per axis, as the frame has them, and no label column.
        assert tuple(table.column_names) == columns
        assert not any(column.endswith("_name") for column in columns)
        assert table.num_rows == len(_ROWS)
        header, *lines = stored[prefix + "data.csv"].decode().splitlines()
        enrichment = (
            "stat_var_label",
            *(
                f"recipient_{field}"
                for field in (
                    "label",
                    "code",
                    "code_system",
                    "party_kind",
                    "type",
                    "party_class",
                    "party_whole",
                )
            ),
            "unit_label",
            "measurementMethod_label",
            "provenance_label",
            "currency",
            "price_basis",
            "base_year",
        )
        assert header == ",".join((*columns, *enrichment))
        named = pq.read_table(io.BytesIO(stored[prefix + "data.parquet"]))
        assert named.column_names == header.split(",")
        assert len(lines) == len(_ROWS)

    def test_each_parquet_file_holds_row_groups_of_at_most_10_000_rows(self):
        """Route 11 decodes the row groups a JSON page reaches, so they stay small."""
        client = FakeGCSClient()
        objects = GcsNamedObjects(client=client, bucket="working", tier="working")  # ty: ignore[invalid-argument-type]
        rows = [
            ("dcid:SV_A", f"country/C{index:05d}", "2021", float(index), "USD", "p1")
            for index in range(25_001)
        ]

        files = write_version_files(
            frame_chunks_of(_COLUMNS, [rows]),
            version_id="cv_" + "a" * 32,
            job_id="job_1",
            attempt=1,
            objects=objects,
            grant=grant_for(
                objects, *attempt_names(version_id="cv_" + "a" * 32, job_id="job_1", attempt=1)
            ),
            enrichment=CsvEnrichment(fields={}, code_index=get_index()),
        )

        for stored_key in ("parquet", "data"):
            data = client.bucket("working").objects[files[stored_key].object_name]
            metadata = pq.ParquetFile(io.BytesIO(data)).metadata
            assert [
                metadata.row_group(index).num_rows for index in range(metadata.num_row_groups)
            ] == [10_000, 10_000, 5_001]

    def test_a_taken_name_raises_and_keeps_the_first_bytes(self):
        client = FakeGCSClient()
        objects = GcsNamedObjects(client=client, bucket="working", tier="working")  # ty: ignore[invalid-argument-type]
        with objects.create(
            "a/b.csv", grant=grant_for(objects, "a/b.csv"), content_type="text/csv"
        ) as sink:
            sink.write(b"first")

        with (
            pytest.raises(ObjectNameTaken),
            objects.create(
                "a/b.csv", grant=grant_for(objects, "a/b.csv"), content_type="text/csv"
            ) as sink,
        ):
            sink.write(b"second")

        assert client.bucket("working").objects == {"a/b.csv": b"first"}

    def test_a_read_by_name_returns_the_bytes_and_a_missing_name_raises_object_missing(self):
        client = FakeGCSClient()
        objects = GcsNamedObjects(client=client, bucket="working", tier="working")  # ty: ignore[invalid-argument-type]
        with objects.create(
            "a/b.csv", grant=grant_for(objects, "a/b.csv"), content_type="text/csv"
        ) as sink:
            sink.write(b"rows")

        assert objects.read("a/b.csv") == b"rows"
        with pytest.raises(ObjectMissing):
            objects.read("a/gone.csv")

    def test_a_block_that_raises_stores_nothing(self):
        client = FakeGCSClient()
        objects = GcsNamedObjects(client=client, bucket="working", tier="working")  # ty: ignore[invalid-argument-type]

        with (
            pytest.raises(RuntimeError),
            objects.create(
                "a/b.csv", grant=grant_for(objects, "a/b.csv"), content_type="text/csv"
            ) as sink,
        ):
            sink.write(b"partial")
            raise RuntimeError("the build failed mid-write")

        assert client.bucket("working").objects == {}


_T0 = datetime(2026, 12, 14, 9, tzinfo=UTC)


def _job() -> Job:
    return Job(
        id="job_1",
        kind="build",
        dataset=_DATASET,
        fingerprint="f" * 64,
        mode="latest",
        build_rule="r1",
        state="running",
        estimate=Estimate(rows=500, requests=1),
        rows_written=0,
        memory_fraction=None,
        attempt_count=3,
        oom_attempts=0,
        claimed_at=_T0,
        lease_seconds=120,
        final_delivery=False,
        submission_count=0,
        dispatched_at=None,
        submitted_at=_T0,
        priority="foreground",
        caller=None,
        inputs=None,
        problem=None,
        result_version=None,
        created_at=_T0,
        updated_at=_T0,
        deferrals=0,
        waiting_on=None,
        read_at=_T0,
    )


class _ProgressStore:
    def __init__(self, *, owns: bool) -> None:
        self.owns = owns
        self.writes: list[Mapping[str, object]] = []

    def progress(self, id: str, **written: object) -> Job | None:
        self.writes.append({"id": id, **written})
        return _job() if self.owns else None


class TestJobProgress:
    def test_a_write_records_rows_the_estimate_and_memory_under_the_attempt(self):
        store = _ProgressStore(owns=True)
        progress = JobProgress(job=_job(), job_store=store, memory=lambda: 0.5)  # ty: ignore[invalid-argument-type]
        progress.estimate(800)
        progress.add(120)

        progress.write()

        assert store.writes == [
            {
                "id": "job_1",
                "attempt": 3,
                "rows_written": 120,
                "rows_estimated": 800,
                "memory_fraction": 0.5,
            }
        ]
        assert not progress.cancelled

    def test_a_write_the_fence_refuses_cancels_the_build(self):
        progress = JobProgress(job=_job(), job_store=_ProgressStore(owns=False))  # ty: ignore[invalid-argument-type]

        progress.write()

        with pytest.raises(MaterialisationCancelled):
            progress.add(1)

    def test_the_writer_renews_the_lease_without_new_rows(self):
        store = _ProgressStore(owns=True)
        progress = JobProgress(job=_job(), job_store=store, interval=0.01, memory=lambda: 0.0)  # ty: ignore[invalid-argument-type]

        with progress.writing():
            while len(store.writes) < 3:
                time.sleep(0.005)

        assert {write["rows_written"] for write in store.writes} == {0}

    def test_a_writer_started_again_after_a_stop_renews_the_lease(self):
        store = _ProgressStore(owns=True)
        progress = JobProgress(job=_job(), job_store=store, interval=0.01, memory=lambda: 0.0)  # ty: ignore[invalid-argument-type]

        with progress.writing():
            progress.stop()
            stopped = len(store.writes)
            progress.start()
            while len(store.writes) < stopped + 3:
                time.sleep(0.005)


class TestJobProblem:
    def test_a_classified_refusal_keeps_its_status_code_and_cause(self):
        spec = ProblemSpec(
            status=503,
            code="upstream_version_changed",
            retryable=True,
            detail="The source changed.",
            cause=Cause(code="release_moved"),
        )

        assert job_problem(spec) == {
            "status": 503,
            "code": "upstream_version_changed",
            "action": "retry",
            "detail": "The source changed.",
            "cause": "release_moved",
        }

    def test_a_deterministic_refusal_asks_for_a_fix(self):
        spec = ProblemSpec(status=422, code="too_many_rows", retryable=False)

        assert job_problem(spec)["action"] == "fix"


class _RecordingJobs:
    """A job store that keeps the problem a job failed with."""

    def __init__(self) -> None:
        self.problems: list[Mapping[str, object]] = []

    def fail(self, job_id: str, *, attempt: int, problem: Mapping[str, object]) -> None:
        self.problems.append(problem)


def _gone_problem(dataset: str, *, held: bool = False) -> Mapping[str, object]:
    """The problem a rebuild of `dataset` stores when its period is gone, over a store whose
    importer set `dataset` aside where `held`."""
    jobs = _RecordingJobs()
    row = {"reason": "no_family", "taxonomy_digest": "0" * 64} if held else None
    tx = SimpleNamespace(fetch_one=lambda *_: row)
    store = SimpleNamespace(transaction=lambda: nullcontext(tx))
    job = SimpleNamespace(id="job_1", dataset=dataset, attempt_count=1)

    _fail(job, job_store=jobs, store=store, exc=PinnedPeriodGoneError("gone"))  # ty: ignore[invalid-argument-type]

    (problem,) = jobs.problems
    return problem


def test_a_rebuild_whose_recorded_period_is_gone_renders_as_a_fix_with_no_wait():
    """The stored problem answers under a code the registry renders as `fix`: no
    `Retry-After`, and a `next` that is the dataset's plain version request."""
    problem = _gone_problem("ds_1")

    answered = stored_problem(problem)
    response = problem_response(
        answered.code, detail=answered.detail, next_requests=answered.next_requests
    )

    body = error_body(answered)
    assert (body["code"], body["action"], body["status"]) == ("version_replaced", "fix", 410)
    assert "retry_after" not in body
    assert "Retry-After" not in response.headers
    assert body["next"] == [{"method": "POST", "href": "/v2/datasets/ds_1/versions", "body": {}}]


def test_a_rebuild_of_an_old_id_that_was_not_carried_over_offers_no_new_version():
    problem = _gone_problem("ds_1", held=True)

    assert is_period_gone(problem)
    assert "next" not in problem


def test_a_derived_rebuild_names_its_own_versions_request_when_an_input_period_is_gone():
    """The input's problem names the input dataset; the derived job's names the derived one,
    and a replaced-version problem of another cause keeps the `next` it has."""
    from_input = _gone_problem("ds_input")
    other = {"status": 410, "code": "version_replaced", "action": "fix", "next": [{"href": "/x"}]}

    rebased = period_gone_problem(from_input, dataset_id="ds_derived")

    assert is_period_gone(from_input) and not is_period_gone(other)
    assert [request["href"] for request in rebased["next"]] == ["/v2/datasets/ds_derived/versions"]  # ty: ignore[invalid-argument-type, not-subscriptable]


def _derived_job_over_gone_input(monkeypatch, *, inputs):
    """Runs `_derived_outcome` of a rebuild whose only input's fixed version cannot be
    reproduced, with the input read left to `_recorded_versions`, and returns the stored
    problems. A job that ends before its build has recorded its row estimate."""
    from contextlib import nullcontext

    from dfo_apis.datasets.execution import v2_jobs

    def input_gone(*_args, **_kwargs):
        raise v2_jobs.InputBuildFailed(_gone_problem("ds_input"))

    row = SimpleNamespace(dataset_id="ds_input", version_id="cv_1")
    store = SimpleNamespace(transaction=lambda **_: nullcontext(None))
    monkeypatch.setattr(
        v2_jobs,
        "_inputs_estimate",
        lambda *_args, **_kwargs: SimpleNamespace(estimate=SimpleNamespace(rows=12)),
    )
    monkeypatch.setattr(v2_jobs, "ceiling_problem", lambda _estimate: None)
    monkeypatch.setattr(v2_jobs.v2_versions, "get_version", lambda *_: row)
    monkeypatch.setattr(v2_jobs, "_check_due", lambda *_, **__: False)
    monkeypatch.setattr(v2_jobs, "_fixed_version", input_gone)
    jobs = _RecordingJobs()
    job = SimpleNamespace(
        id="job_d",
        dataset="ds_derived",
        attempt_count=1,
        waiting_on=None,
        options={},
        estimate=SimpleNamespace(rows=0),
    )
    written = _ProgressStore(owns=True)

    outcome = v2_jobs._derived_outcome(
        job,  # ty: ignore[invalid-argument-type]
        {"inputs": inputs},
        recorded=SimpleNamespace(inputs={"a": "cv_1"}),  # ty: ignore[invalid-argument-type]
        job_store=jobs,  # ty: ignore[invalid-argument-type]
        deps=None,  # ty: ignore[invalid-argument-type]
        services=SimpleNamespace(store=store),  # ty: ignore[invalid-argument-type]
        progress=JobProgress(job=job, job_store=written, memory=lambda: 0.0),  # ty: ignore[invalid-argument-type]
        inline=False,
        stop=None,
    )
    assert outcome is None
    assert [write["rows_estimated"] for write in written.writes] == [12]
    return jobs.problems


@pytest.mark.parametrize(
    "inputs",
    [
        pytest.param({"a": "ds_input"}, id="follows"),
        pytest.param({"a": {"dataset": "ds_input", "version": "cv_1"}}, id="fixes"),
    ],
)
def test_a_derived_job_ends_the_input_period_refusal_with_no_next_naming_the_input(
    monkeypatch, inputs
):
    """The derived job's problem is the 410 `version_replaced` with action `fix`, no `next`,
    and a detail naming the input by its name in the definition, which the read of the
    input's version sets."""
    (problem,) = _derived_job_over_gone_input(monkeypatch, inputs=inputs)

    assert (problem["code"], problem["action"]) == ("version_replaced", "fix")
    assert "next" not in problem
    assert "'a'" in str(problem["detail"])


@pytest.mark.parametrize("stored", ["expired", "unexpired"])
@pytest.mark.parametrize(
    ("inputs", "recorded", "mode", "named"),
    [
        pytest.param(
            {"a": "ds_other", "b": {"dataset": "ds_input", "version": "cv_1"}},
            None,
            "rebuild:cv_1",
            "b",
            id="fixed",
        ),
        pytest.param(
            {"a": {"dataset": "ds_input", "version": "cv_1"}, "b": "ds_input"},
            None,
            "latest",
            "b",
            id="follows",
        ),
        pytest.param(
            {
                "a": {"dataset": "ds_input", "version": "cv_a"},
                "b": {"dataset": "ds_input", "version": "cv_b"},
            },
            None,
            "rebuild:cv_b",
            "b",
            id="two-versions-of-one-dataset",
        ),
        pytest.param(
            {"a": "ds_input", "b": "ds_input"},
            {"a": "cv_a", "b": "cv_b"},
            "rebuild:cv_b",
            "b",
            id="rebuild-of-a-recorded-version",
        ),
    ],
)
def test_a_deferred_failure_names_the_alias_of_the_failed_version(
    monkeypatch, inputs, recorded, mode, named, stored
) -> None:
    """The input's job, which the derived job waited on, failed with the input's own problem
    (`next` naming the input dataset); the resumed derived job stores it with no `next`,
    naming the input whose version that job built, by dataset and version where two inputs
    bind one dataset. A rebuild that was to check the amounts of an unexpired version again fails
    nothing: the job goes on with that version."""
    from dfo_apis.datasets.execution import v2_jobs

    now = datetime(2026, 12, 1, tzinfo=UTC)
    expires_at = now + timedelta(days=1 if stored == "unexpired" else -1)
    row = SimpleNamespace(expires_at=expires_at)
    monkeypatch.setattr(v2_jobs.v2_versions, "get_version", lambda *_: row)
    monkeypatch.setattr(v2_jobs.v2_versions, "database_now", lambda _tx: now)
    services = SimpleNamespace(store=SimpleNamespace(transaction=lambda: nullcontext(None)))
    waited = SimpleNamespace(
        status="failed",
        claimed_at=None,
        dataset="ds_input",
        mode=mode,
        problem=_gone_problem("ds_input"),
        caller=None,
    )

    class _Store(_RecordingJobs):
        def get(self, _job_id):
            return waited

    jobs = _Store()
    job = SimpleNamespace(id="job_d", attempt_count=1, waiting_on="job_in", caller=None)

    settled = v2_jobs._waited_job_settled(
        job,  # ty: ignore[invalid-argument-type]
        definition={"inputs": inputs},
        recorded=None if recorded is None else SimpleNamespace(inputs=recorded),  # ty: ignore[invalid-argument-type]
        job_store=jobs,  # ty: ignore[invalid-argument-type]
        deps=None,  # ty: ignore[invalid-argument-type]
        services=services,  # ty: ignore[invalid-argument-type]
        stop=None,
    )

    if stored == "unexpired" and mode != "latest":
        assert (settled, jobs.problems) == (True, [])
        return
    (problem,) = jobs.problems
    assert settled is False
    assert (problem["code"], "next" in problem) == ("version_replaced", False)
    assert f"'{named}'" in str(problem["detail"])


@pytest.mark.parametrize("named", [True, False], ids=["one-name", "no-one-name"])
def test_every_fault_of_an_input_points_at_that_input_or_nowhere(named) -> None:
    from dfo_apis.datasets.execution import v2_jobs

    other = {"cause": "b", "detail": "B.", "pointer": "/derive/steps/1", "params": {"step": "t"}}
    waited = SimpleNamespace(
        status="failed",
        claimed_at=None,
        dataset="ds_input",
        mode="latest",
        problem={
            "code": "derive_step_invalid",
            "detail": "A.",
            "pointer": "/derive/steps/0",
            "params": {"step": "s", "others": [other]},
        },
        caller=None,
    )

    class _Store(_RecordingJobs):
        def get(self, _job_id):
            return waited

    jobs = _Store()
    job = SimpleNamespace(id="job_d", attempt_count=1, waiting_on="job_in", caller=None)

    v2_jobs._waited_job_settled(
        job,  # ty: ignore[invalid-argument-type]
        definition={"inputs": {"aid": "ds_input" if named else "ds_other"}},
        recorded=None,
        job_store=jobs,  # ty: ignore[invalid-argument-type]
        deps=None,  # ty: ignore[invalid-argument-type]
        services=None,  # ty: ignore[invalid-argument-type]
        stop=None,
    )

    (problem,) = jobs.problems
    [told] = problem["params"]["others"]
    at = "/derive/inputs/aid" if named else None
    assert (problem.get("pointer"), told.get("pointer")) == (at, at)
    assert problem["params"]["dataset"] == "ds_input"
    # What is wrong stands between where it is and what to send in its place.
    opening, _, advice = problem["detail"].partition(" A. ")
    assert opening.startswith("An input of this calculation")
    assert advice.startswith("Read another dataset at this input")


@pytest.mark.parametrize(
    ("derived_caller", "code"),
    [("user:" + "a" * 32, "rate_limited"), ("user:" + "b" * 32, "capacity_exhausted")],
    ids=["same-caller", "other-caller"],
)
def test_a_waited_input_failed_at_its_callers_queue_cap_fails_the_derived_job_as_its_caller_reads_it(
    derived_caller, code
) -> None:
    """The input's job failed at its own caller's queue cap. A derived job of that caller
    stores the cap's `429`; a derived job of another caller stores the retryable `503`
    (`jobs.problem_for`)."""
    from dfo_apis.datasets.execution import v2_jobs
    from dfo_apis.datasets.serving.operations.jobs import CALLER_QUEUE_FULL

    waited = SimpleNamespace(
        status="failed",
        claimed_at=None,
        dataset="ds_input",
        mode="latest",
        problem=CALLER_QUEUE_FULL,
        caller="user:" + "a" * 32,
    )

    class _Store(_RecordingJobs):
        def get(self, _job_id):
            return waited

    jobs = _Store()
    job = SimpleNamespace(id="job_d", attempt_count=1, waiting_on="job_in", caller=derived_caller)

    settled = v2_jobs._waited_job_settled(
        job,  # ty: ignore[invalid-argument-type]
        definition={"inputs": {}},
        recorded=None,
        job_store=jobs,  # ty: ignore[invalid-argument-type]
        deps=None,  # ty: ignore[invalid-argument-type]
        services=None,  # ty: ignore[invalid-argument-type]
        stop=None,
    )

    (problem,) = jobs.problems
    assert settled is False
    assert (problem["code"], problem["action"]) == (code, "retry")


@pytest.mark.parametrize(
    ("derived_caller", "code"),
    [("user:" + "a" * 32, "rate_limited"), ("user:" + "b" * 32, "capacity_exhausted")],
    ids=["same-caller", "other-caller"],
)
def test_a_joined_input_failed_at_its_callers_queue_cap_raises_the_problem_its_caller_reads(
    monkeypatch, derived_caller, code
) -> None:
    """The derived build joins its input's job, which failed at its own caller's queue cap:
    the build raises the cap's `429` for that caller and the retryable `503` for any other
    (`jobs.problem_for`)."""
    from dfo_apis.datasets.execution import v2_jobs
    from dfo_apis.datasets.serving.operations.jobs import CALLER_QUEUE_FULL

    joined = SimpleNamespace(
        status="failed",
        claimed_at=None,
        state="failed",
        dataset="ds_input",
        problem=CALLER_QUEUE_FULL,
        caller="user:" + "a" * 32,
    )

    class _Store:
        def create_or_join(self, **_):
            return joined, False

    monkeypatch.setattr(v2_jobs, "tree_estimate", lambda *_, **__: SimpleNamespace(estimate=None))
    job = SimpleNamespace(build_rule="r1", priority="foreground", caller=derived_caller, options={})

    with pytest.raises(v2_jobs.InputBuildFailed) as failed:
        v2_jobs._input_build(
            "ds_input",
            mode="latest",
            job=job,  # ty: ignore[invalid-argument-type]
            job_store=_Store(),  # ty: ignore[invalid-argument-type]
            deps=None,  # ty: ignore[invalid-argument-type]
            services=SimpleNamespace(store=None),  # ty: ignore[invalid-argument-type]
            stop=None,
        )

    assert (failed.value.problem["code"], failed.value.problem["action"]) == (code, "retry")


@dataclass(frozen=True)
class _Request:
    """The one field of a `MaterialisationRequest` `under_recorded_window` reads."""

    window: RequestedWindow


@pytest.mark.parametrize(
    ("window", "recorded", "end_year"),
    [
        (
            RequestedWindow("range", 2000, 2026, end_unstated=True),
            {"window": {"end_year": 2024}},
            2024,
        ),
        (RequestedWindow("range", 2000, 2026), {"window": {"end_year": 2024}}, 2026),
        (RequestedWindow("range", 2000, 2026, end_unstated=True), {"window": None}, 2026),
        (RequestedWindow("latest"), {"window": {"end_year": 2024}}, None),
    ],
)
def test_a_rebuild_reads_an_open_range_to_the_recorded_end(window, recorded, end_year) -> None:
    (rebuilt,) = under_recorded_window([_Request(window)], recorded)  # ty: ignore[invalid-argument-type]
    assert rebuilt.window.end_year == end_year
    assert rebuilt.window.start_year == window.start_year


@dataclass(frozen=True)
class _StatVarRequest:
    """The three fields of a `MaterialisationRequest` `under_recorded_periods` reads."""

    stat_var: str
    window: RequestedWindow
    component: str | None = None


@pytest.mark.parametrize(
    ("window", "recorded", "read"),
    [
        (
            RequestedWindow("latest"),
            {"stat_var": "dcid:A", "elected": 2025, "served": 2024},
            RecordedRead(2024),
        ),
        (
            RequestedWindow("latest"),
            {"stat_var": "dcid:A", "elected": None, "served": 2024, "served_period": "2024-01"},
            RecordedRead(2024, ("2024-01",)),
        ),
        (
            RequestedWindow("latest"),
            {"stat_var": "dcid:A", "elected": 2025, "served": None},
            RecordedRead(2025, served=False),
        ),
        (
            RequestedWindow("latest"),
            {"stat_var": "dcid:B", "elected": 2025, "served": 2025},
            None,
        ),
        (
            RequestedWindow("all"),
            {"stat_var": "dcid:A", "elected": 2025, "served": 2025},
            None,
        ),
    ],
)
def test_a_rebuild_repeats_the_latest_read_its_statvar_recorded(window, recorded, read) -> None:
    (rebuilt,) = under_recorded_periods(
        [_StatVarRequest("dcid:A", window)],  # ty: ignore[invalid-argument-type]
        {"latest_years": [recorded]},
    )
    assert rebuilt.window.recorded == read


def test_a_statvar_that_served_nothing_and_elected_no_year_expects_no_rows() -> None:
    """A read with no coverage elects no year and, serving nothing, has none to read. It
    still expects no row, so a rebuild that now reads rows for it refuses."""
    (rebuilt,) = under_recorded_periods(
        [_StatVarRequest("dcid:A", RequestedWindow("latest"))],  # ty: ignore[invalid-argument-type]
        {"latest_years": [{"stat_var": "dcid:A", "elected": None, "served": None}]},
    )

    assert rebuilt.window.recorded == RecordedRead(None, served=False)


@pytest.mark.parametrize(
    ("periods", "unserved"),
    [
        pytest.param(
            ("2017-12", "2017-12"), RecordedRead(2017, ("2017-12",), served=False), id="one"
        ),
        pytest.param(
            ("2017-11", "2017-12"),
            RecordedRead(2017, ("2017-11", "2017-12"), served=False),
            id="two",
        ),
        pytest.param(("2017-12", None), RecordedRead(2017, served=False), id="unrecorded"),
    ],
)
def test_a_statvar_that_served_nothing_reads_its_siblings_periods(periods, unserved) -> None:
    """The index elected 2018 for a member C that served no row, and its siblings served
    2017. C reads 2017 at the periods they served, so the rebuild's group year stays the
    recorded one and a row of C at those periods is read. A sibling recorded with no period
    marks a record from before periods, read by the year alone."""
    window = RequestedWindow("latest")
    recorded = [
        {"stat_var": "dcid:A", "elected": 2017, "served": 2017, "served_period": periods[0]},
        {"stat_var": "dcid:B", "elected": 2017, "served": 2017, "served_period": periods[1]},
        {"stat_var": "dcid:C", "elected": 2018, "served": None},
    ]

    rebuilt = under_recorded_periods(
        [_StatVarRequest(f"dcid:{name}", window) for name in "ABC"],  # ty: ignore[invalid-argument-type]
        {"latest_years": recorded},
    )

    assert [r.window.recorded for r in rebuilt] == [
        RecordedRead(2017, (periods[0],) if periods[0] is not None else ()),
        RecordedRead(2017, (periods[1],) if periods[1] is not None else ()),
        unserved,
    ]


_X_AT_2016 = {"dcid:A": ("bilateral", 2016, "2016-12"), "dcid:B": ("bilateral", None, None)}


@pytest.mark.parametrize(
    ("members", "expected"),
    [
        pytest.param(
            {**_X_AT_2016, "dcid:C": ("imputed", 2017, "2017-03")},
            {"dcid:B": RecordedRead(2016, ("2016-12",), served=False)},
            id="components-at-different-years",
        ),
        pytest.param(
            {
                **_X_AT_2016,
                "dcid:C": ("imputed", 2016, "2016-06"),
                "dcid:D": ("imputed", None, None),
            },
            {
                "dcid:B": RecordedRead(2016, ("2016-12",), served=False),
                "dcid:D": RecordedRead(2016, ("2016-06",), served=False),
            },
            id="components-at-one-year-and-different-periods",
        ),
        pytest.param(
            {**_X_AT_2016, "dcid:C": ("imputed", None, None)},
            {
                "dcid:B": RecordedRead(2016, ("2016-12",), served=False),
                "dcid:C": RecordedRead(2015, served=False),
            },
            id="component-with-no-served-member",
        ),
    ],
)
def test_an_unserved_member_reads_its_own_components_year_and_periods(members, expected) -> None:
    """A composite's components materialise as separate groups, each electing its own year.
    `members` maps each `StatVar` to its component and the year and period it served. An
    unserved member reads the year and periods its own component served, so a row of it at
    another component's period, which its group never read, is not read again. One in a
    component with no served member reads the year the index elected for it, 2015. Served
    members keep their own period."""
    window = RequestedWindow("latest")
    recorded = [
        {"stat_var": sv, "elected": 2015 if year is None else year, "served": year}
        | ({"served_period": period} if period is not None else {})
        for sv, (_component, year, period) in members.items()
    ]

    rebuilt = under_recorded_periods(
        [_StatVarRequest(sv, window, component) for sv, (component, _, _) in members.items()],  # ty: ignore[invalid-argument-type]
        {"latest_years": recorded},
    )

    assert {r.stat_var: r.window.recorded for r in rebuilt} == {
        sv: expected.get(sv, RecordedRead(year, (period,)))
        for sv, (_component, year, period) in members.items()
    }


@pytest.mark.parametrize(
    ("imported_data", "known_by"),
    [
        pytest.param(
            None, {"dfo/X": "release", "base/Y": "refresh_date", "base/Z": "age"}, id="mixed"
        ),
        pytest.param(
            "digest", {"dfo/X": "release", "base/Y": "release", "base/Z": "release"}, id="keyed"
        ),
    ],
)
def test_a_dfo_source_is_known_by_the_release_whatever_else_the_build_read(
    imported_data, known_by
) -> None:
    """A run that also read a base source is unkeyed, and its DFO source still moves with
    the release's import."""
    release = current_release()
    catalogue = FakeCatalogue(
        provenances={
            "dfo/X": provenance_row("dfo/X", DFO),
            "base/Y": provenance_row("base/Y", BASE),
        }
    )
    dependencies = Dependencies(
        members="m",
        sources=(("base/Y", "2026-11-01"), ("dfo/X", "2026-11-02")),
        conversion_sources=(("base/Z", None),),
        recipes=(),
        window=None,
        imported_data=imported_data,
    )

    with bound_catalogue(catalogue):
        sources = version_sources(dependencies, release=release)

    assert {source.source: source.known_by for source in sources} == known_by
    by_source = {source.source: source.revision for source in sources}
    assert by_source["dfo/X"] == release.source_revision("dfo/X")


_DONOR = UnitRequest(currency="USD", prices="constant", base_year=2024, deflation_basis="donor")


@pytest.mark.parametrize(
    ("numerator", "denominator", "native", "label"),
    [
        ("CurrencyUSD", "USDollar", "current", "In current prices"),
        ("USDollar", "USDollar", "constant", "In constant prices"),
        ("USDollar", UnitRequest(currency="USD", prices="current"), "current", "In current prices"),
        (_DONOR, _DONOR, None, "In constant 2024 donor prices"),
        # A version stored before the two had to agree.
        (_DONOR, "USDollar", "current", None),
        ("USDollar", "USDollar", None, None),
        (_DONOR, StatVarPart("dcid:Count_Person"), None, None),
        ("USDollar", "Person", "current", None),
    ],
)
def test_a_quotient_of_money_has_the_prices_of_its_sides(numerator, denominator, native, label):
    unit = ComposedUnit(numerator, denominator)

    assert composed_prices_label(unit, native_prices=native) == label
