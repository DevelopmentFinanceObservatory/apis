"""Crash recovery of v2 builds against a migrated Postgres clone. A child process
(`_crash_child`) runs an attempt and kills itself with SIGKILL after the job is created (the
`202` point), after the upload, or before the version row. Recovery then settles the lapsed
lease and re-dispatches the job (`dispatch.claim_and_dispatch_job`), and a second delivery
claims and builds it. Every case ends with one terminal job state and one version whose files
are the winning attempt's. A last case runs a writer that loses its lease mid-upload and
finishes after the winner commits."""

from __future__ import annotations

import contextvars
import os
import signal
import subprocess
import sys
import threading
from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import BinaryIO

import pytest

from dfo_apis.datasets.doors.worker.v2_jobs import run_build_job
from dfo_apis.datasets.serving.builds.build import BuildServices
from dfo_apis.datasets.serving.builds.files import (
    CODES_FILE,
    CSV_FILE,
    NAMED_FILE,
    PARQUET_FILE,
    attempt_prefix,
)
from dfo_apis.datasets.serving.operations.dispatch import claim_and_dispatch_job
from dfo_apis.datasets.serving.operations.jobs import Job, LiveJobStore
from dfo_apis.datasets.serving.operations.task_client import FakeTaskClient
from dfo_apis.stores.database import v2_versions as v2
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_apis.stores.database.write_grants import WriteGrant
from dfo_data_tools.indexes.series_coverage.coverage_types import Estimate
from tests.apis.datasets.serving.builds._support import (
    DirectoryObjects,
    build_deps,
    register_definition,
)
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    connect_live,
    connect_live_as,
    database_name,
    live_database,  # noqa: F401 (fixture)
)

pytestmark = [
    pytest.mark.live,
    pytest.mark.usefixtures("live_database"),
    pytest.mark.skipif(not SERVER_DSN, reason="set DFO_DATASET_STORE_LIVE_DSN to run live tests"),
]

_RUNTIME = os.environ.get("DATASET_STORE_RUNTIME_DB_USER")
_REPO = Path(__file__).resolve().parents[5]


@pytest.fixture
def store() -> Iterator[LiveDatasetStore]:
    pool = ConnectionPool(connect=connect_live_as(_RUNTIME) if _RUNTIME else connect_live, size=4)
    try:
        yield LiveDatasetStore(connections=pool)
    finally:
        pool.close_all()


class _Clock:
    """The database clock's instant, moved forward by `ahead`, so a lease ends at once."""

    def __init__(self) -> None:
        self.ahead = timedelta(0)

    def __call__(self) -> datetime:
        return datetime.now(UTC) + self.ahead


@pytest.fixture
def clock() -> _Clock:
    return _Clock()


@pytest.fixture
def jobs(store, clock) -> LiveJobStore:
    return LiveJobStore(store=store, now=clock, backlog_max=20, deadline_seconds=3_600)


@pytest.fixture
def objects(tmp_path: Path) -> DirectoryObjects:
    return DirectoryObjects(tmp_path / "bucket")


def _crash(objects: DirectoryObjects, point: str, dataset: str, *extra: str) -> str:
    """Run `_crash_child` to its crash point and return what it printed. It must die by
    SIGKILL."""
    child = subprocess.run(
        [
            sys.executable,
            "-m",
            "tests.apis.datasets.serving.builds._crash_child",
            database_name(),
            str(objects.root),
            point,
            dataset,
            *extra,
        ],
        cwd=_REPO,
        # Search's settings, which the worker's imports build, need a graph base. The child
        # reads no graph.
        env={"SEARCH_GRAPH_BASE": "https://graph.offline.invalid", **os.environ},
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert child.returncode == -signal.SIGKILL, child.stderr[-4_000:]
    return child.stdout


def _worker_job(jobs: LiveJobStore, dataset: str) -> Job:
    job, _ = jobs.create_or_join(
        kind="build",
        dataset=dataset,
        mode="latest",
        build_rule="r1",
        estimate=Estimate(rows=2, requests=1),
        inline=False,
    )
    return job


def _recover_and_deliver(
    job_id: str, *, jobs: LiveJobStore, clock: _Clock, store, services: BuildServices
) -> Job:
    """Lapse the lease, run the recovery a job read runs, then deliver the re-dispatched task:
    claim the job and run its build."""
    clock.ahead = timedelta(minutes=10)
    tasks = FakeTaskClient()
    found = jobs.get(job_id)
    assert found is not None and found.state == "running"
    recovered = claim_and_dispatch_job(found, job_store=jobs, task_client=tasks)
    assert recovered.state == "pending"
    ((_, submission),) = tasks.enqueued
    claimed = jobs.claim(job_id, submission_count=submission)
    assert claimed is not None and claimed.attempt_count == 2
    run_build_job(job=claimed, job_store=jobs, deps=build_deps(store), services=services)
    final = jobs.get(job_id)
    assert final is not None
    return final


def _assert_one_version_from(store, job: Job, *, attempt: int, objects: DirectoryObjects) -> None:
    assert (job.status, job.problem) == ("succeeded", None)
    assert job.result_version is not None
    connection = connect_live()
    try:
        cursor = connection.cursor()
        cursor.execute("SELECT count(*) FROM datasets.v2_version")
        assert cursor.fetchall()[0][0] == 1
        cursor.execute("SELECT count(*), max(state) FROM datasets.operation WHERE kind = 'build'")
        assert tuple(cursor.fetchall()[0]) == (1, "done")
    finally:
        connection.close()
    with store.transaction() as tx:
        version = v2.get_version(tx, job.result_version)
    assert version is not None
    prefix = attempt_prefix(version_id=job.result_version, job_id=job.id, attempt=attempt)
    assert {f.object_name for f in version.files.values()} == {
        prefix + PARQUET_FILE,
        prefix + NAMED_FILE,
        prefix + CSV_FILE,
        prefix + CODES_FILE,
    }
    for file in version.files.values():
        assert file.sha256 == objects.sha256(file.object_name)


@pytest.mark.parametrize("point", ["after_upload", "before_version_row"])
def test_a_worker_attempt_killed_mid_build_ends_as_one_version(store, jobs, clock, objects, point):
    dataset = register_definition(build_deps(store))
    job = _worker_job(jobs, dataset)

    _crash(objects, point, dataset, job.id, str(job.submission_count))

    first = jobs.get(job.id)
    assert first is not None and (first.state, first.attempt_count) == ("running", 1)
    final = _recover_and_deliver(
        job.id,
        jobs=jobs,
        clock=clock,
        store=store,
        services=BuildServices(store=store, objects=objects),
    )
    _assert_one_version_from(store, final, attempt=2, objects=objects)
    # The killed attempt wrote its files before it died, and they are orphans now.
    assert len(objects.names()) == 8


def test_an_inline_job_whose_process_died_after_its_202_ends_as_one_version(
    store, jobs, clock, objects
):
    dataset = register_definition(build_deps(store))

    job_id = _crash(objects, "after_202", dataset).strip()

    final = _recover_and_deliver(
        job_id,
        jobs=jobs,
        clock=clock,
        store=store,
        services=BuildServices(store=store, objects=objects),
    )
    _assert_one_version_from(store, final, attempt=2, objects=objects)
    assert len(objects.names()) == 4


class _PausingObjects:
    """`DirectoryObjects` that, on attempt 1's CSV, signals `paused` after writing the bytes
    and waits for `resume` before the object lands."""

    def __init__(self, inner: DirectoryObjects, *, on_pause: Callable[[], None]) -> None:
        self._inner = inner
        self._on_pause = on_pause

    @property
    def bucket(self) -> str:
        return self._inner.bucket

    @contextmanager
    def create(
        self, object_name: str, *, grant: WriteGrant, content_type: str
    ) -> Generator[BinaryIO]:
        with self._inner.create(object_name, grant=grant, content_type=content_type) as sink:
            yield sink
            if object_name.endswith(f".1/{CSV_FILE}"):
                self._on_pause()


def test_a_writer_that_lost_its_lease_mid_upload_leaves_the_winners_files(
    store, jobs, clock, objects
):
    dataset = register_definition(build_deps(store))
    job = _worker_job(jobs, dataset)
    first = jobs.claim(job.id, submission_count=job.submission_count)
    assert first is not None
    paused = threading.Event()
    resume = threading.Event()

    def pause() -> None:
        paused.set()
        assert resume.wait(120)

    # The late writer reads the database's own clock, so its progress writes renew its lease
    # to the real instant, which the recovery's clock has passed.
    slow = threading.Thread(
        # The thread runs in this test's context, which binds the release and catalogue.
        target=contextvars.copy_context().run,
        args=(run_build_job,),
        kwargs={
            "job": first,
            "job_store": LiveJobStore(store=store, backlog_max=20, deadline_seconds=3_600),
            "deps": build_deps(store),
            "services": BuildServices(
                store=store, objects=_PausingObjects(objects, on_pause=pause)
            ),
        },
    )
    slow.start()
    assert paused.wait(120)

    final = _recover_and_deliver(
        job.id,
        jobs=jobs,
        clock=clock,
        store=store,
        services=BuildServices(store=store, objects=objects),
    )
    resume.set()
    slow.join(120)

    assert not slow.is_alive()
    after = jobs.get(job.id)
    assert after == final
    _assert_one_version_from(store, final, attempt=2, objects=objects)
    # The late writer's upload landed, as an orphan no version row names.
    assert (
        attempt_prefix(version_id=final.result_version or "", job_id=job.id, attempt=1) + (CSV_FILE)
        in objects.names()
    )
