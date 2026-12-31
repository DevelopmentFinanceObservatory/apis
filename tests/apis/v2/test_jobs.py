"""`jobs.wait_for_job`: one monotonic deadline bounds the polls, which read the job's row and
recover it once when it falls due with a full enqueue timeout left before the deadline."""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import threading
import time
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from dfo_apis.datasets.admission.classes import WorkClass
from dfo_apis.datasets.serving.operations.dispatch import ENQUEUE_RECOVERY_SECONDS
from dfo_apis.datasets.serving.operations.jobs import Job
from dfo_apis.datasets.serving.operations.store import OperationState
from dfo_apis.datasets.serving.operations.task_client import FakeTaskClient
from dfo_apis.v2 import jobs
from dfo_apis.v2.api_keys import ApiKeyVerifier, IssuerUnavailable, KeyedAccount, key_hash
from dfo_apis.v2.mount import RouteGroup, build_v2_app
from dfo_data_tools.indexes.series_coverage.coverage_types import Estimate
from tests.apis.v2.support import schema_errors
from tests.apis.v2.test_api_keys import SECRET, make_key
from tests.apis.v2.test_versions_live import inline_builds_left

_STATE: dict[str, OperationState] = {
    "queued": "pending",
    "running": "running",
    "succeeded": "done",
    "failed": "failed",
}
_AT = datetime(2026, 12, 16, 12, tzinfo=UTC)


def test_v2_builds_keep_the_deployed_join_key(monkeypatch):
    import subprocess
    import sys

    from dfo_apis.v2.runtime import DatasetsRuntime

    assert DatasetsRuntime.build_rule == "dset_e9b13290142c8b50"
    monkeypatch.setenv("DATASETS_SYNC_BUDGET_ROWS", "12345")
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
from dfo_apis.v2.runtime import DatasetsRuntime
from dfo_apis.maintenance.upkeep import V2_BUILD_RULE
assert DatasetsRuntime.build_rule == V2_BUILD_RULE == 'dset_5d1e385886eaa9c1'
""",
        ],
        check=True,
    )


def _job(status: str, *, read_at: datetime = _AT, **changes: object) -> Job:
    """A build job of `status`, read at `read_at` and last updated then, with a recorded
    dispatch and no lease, so not due a recovery unless `changes` make it so."""
    job = Job(
        id="job_" + "0" * 26,
        kind="build",
        dataset="spec_" + "d" * 32,
        fingerprint="f" * 64,
        mode="latest",
        build_rule="r1",
        state=_STATE[status],
        estimate=Estimate(rows=500, requests=1),
        rows_written=0,
        memory_fraction=None,
        attempt_count=1,
        oom_attempts=0,
        claimed_at=None,
        lease_seconds=None,
        final_delivery=None,
        submission_count=1,
        dispatched_at=read_at,
        submitted_at=read_at,
        priority="foreground",
        caller=None,
        inputs=None,
        problem=None,
        result_version=None,
        created_at=read_at,
        updated_at=read_at,
        deferrals=0,
        waiting_on=None,
        read_at=read_at,
    )
    return dataclasses.replace(job, **changes)  # ty: ignore[invalid-argument-type]


def _reads(
    monkeypatch: pytest.MonkeyPatch, *, status: str, seconds: float = 0
) -> tuple[list[float], list[str]]:
    """Make every row read take `seconds` and answer a job of `status`, and record any
    recovery; return the reads' starts and the ids of the jobs a recovery was asked for."""
    started: list[float] = []
    recovered: list[str] = []

    def readable(_runtime, _job_id):
        started.append(time.monotonic())
        time.sleep(seconds)
        return _job(status)

    def claim_and_dispatch_job(job, **_kwargs):
        recovered.append(job.id)
        return job

    monkeypatch.setattr(jobs, "_readable", readable)
    monkeypatch.setattr(jobs, "claim_and_dispatch_job", claim_and_dispatch_job)
    return started, recovered


def test_a_poll_with_little_time_left_reads_the_row_and_claims_no_retry(
    monkeypatch: pytest.MonkeyPatch,
):
    started, recovered = _reads(monkeypatch, status="running")

    # The first poll starts with about 0.35 s left.
    async def wait():
        deadline = jobs.wait_deadline(0.6)
        job = await jobs.wait_for_job(None, _job("queued"), deadline=deadline)  # ty: ignore[invalid-argument-type]
        return job, deadline

    job, deadline = asyncio.run(wait())

    assert job.status == "running"
    assert started
    assert all(start < deadline for start in started)
    assert recovered == []


def test_a_spent_deadline_starts_no_read(monkeypatch: pytest.MonkeyPatch):
    started, _ = _reads(monkeypatch, status="succeeded")

    job = asyncio.run(
        jobs.wait_for_job(None, _job("queued"), deadline=jobs.wait_deadline(0))  # ty: ignore[invalid-argument-type]
    )

    assert (job.status, started) == ("queued", [])


def test_no_read_starts_past_the_deadline(monkeypatch: pytest.MonkeyPatch):
    started, _ = _reads(monkeypatch, status="running")

    async def wait():
        deadline = jobs.wait_deadline(0.6)
        await jobs.wait_for_job(None, _job("queued"), deadline=deadline)  # ty: ignore[invalid-argument-type]
        return deadline

    deadline = asyncio.run(wait())

    assert len(started) == 2
    assert all(start < deadline for start in started)


def test_a_hand_off_goes_back_to_the_poll(monkeypatch: pytest.MonkeyPatch):
    """The build has ended with its job still queued for the worker: one read at once, then one
    a poll."""
    started, _ = _reads(monkeypatch, status="queued")

    async def wait():
        ended = asyncio.Event()
        ended.set()
        return await jobs.wait_for_job(
            None,  # ty: ignore[invalid-argument-type]
            _job("running"),
            deadline=jobs.wait_deadline(0.6),
            ended=ended,
        )

    job = asyncio.run(wait())

    assert job.status == "queued"
    assert 2 <= len(started) <= 3


def test_a_sleep_to_the_deadline_that_ends_early_starts_no_read(monkeypatch: pytest.MonkeyPatch):
    """An event loop can end a sleep a fraction of a millisecond before its time. Here each does,
    so the last one ends with the deadline still ahead."""
    clock = _Clock(early=0.0004)

    _, store, _, _ = _wait(monkeypatch, _job("queued"), seconds=0.6, clock=clock)

    # The start's own read, and one after each whole poll.
    assert store.reads == 3
    assert clock.elapsed() < 0.6


def test_a_read_still_running_at_the_deadline_leaves_the_job_as_last_read(
    monkeypatch: pytest.MonkeyPatch,
):
    started, _ = _reads(monkeypatch, status="succeeded", seconds=0.5)

    async def wait():
        deadline = jobs.wait_deadline(0.3)
        job = await jobs.wait_for_job(None, _job("queued"), deadline=deadline)  # ty: ignore[invalid-argument-type]
        return job, time.monotonic() - deadline

    job, overrun = asyncio.run(wait())

    assert job.status == "queued"
    assert len(started) == 1
    # The wait answers at the deadline, not when the read ends.
    assert overrun < 0.15


def test_the_inline_build_check_counts_a_build_still_running(bound_classes):
    """The live rigs' teardown check (`inline_builds_left`) counts a build seat that is taken."""
    seat = bound_classes.take(WorkClass.build)
    try:
        assert inline_builds_left(timeout=0.1) == 1
    finally:
        seat.release()

    assert inline_builds_left(timeout=0.1) == 0


class _Clock:
    """A `time.monotonic` the test moves: a poll's sleep advances it, and the job store reads
    the wall time it stands for. Each sleep ends `early` seconds before its time."""

    def __init__(self, *, early: float = 0) -> None:
        self.early = early
        self.seconds = 1000.0
        self.start = self.seconds

    def monotonic(self) -> float:
        return self.seconds

    async def sleep(self, seconds: float) -> None:
        self.seconds += seconds - self.early
        await asyncio.sleep(0)

    def now(self) -> datetime:
        return _AT + timedelta(seconds=self.seconds - self.start)

    def elapsed(self) -> float:
        return self.seconds - self.start


class _JobStore:
    """Holds one job, read at the clock's time, and records each write a recovery makes."""

    def __init__(self, job: Job, clock: _Clock) -> None:
        self.job = job
        self.clock = clock
        self.writes: list[tuple[str, float]] = []
        self.reads = 0

    def _write(self, name: str, **changes: object) -> Job:
        self.writes.append((name, self.clock.elapsed()))
        self.job = dataclasses.replace(self.job, updated_at=self.clock.now(), **changes)  # ty: ignore[invalid-argument-type]
        return self.get(self.job.id)

    def get(self, _id: str) -> Job:
        self.reads += 1
        return dataclasses.replace(self.job, read_at=self.clock.now())

    def settle_lapsed(self, _id: str, *, attempt: int, new_submission: bool) -> Job:
        assert (attempt, new_submission) == (self.job.attempt_count, True)
        return self._write(
            "settle_lapsed",
            state="pending",
            claimed_at=None,
            lease_seconds=None,
            dispatched_at=None,
            submission_count=self.job.submission_count + 1,
        )

    def claim_dispatch_retry(self, _id: str, *, submission_count: int, retry_after) -> Job:
        assert submission_count == self.job.submission_count
        return self._write("claim_dispatch_retry")

    def mark_dispatched(self, _id: str, *, submission_count: int) -> Job:
        assert submission_count == self.job.submission_count
        return self._write("mark_dispatched", dispatched_at=self.clock.now())

    def waiters(self, _id: str) -> list[Job]:
        return []


def _wait(
    monkeypatch: pytest.MonkeyPatch, job: Job, *, seconds: float, clock: _Clock | None = None
) -> tuple[Job, _JobStore, FakeTaskClient, float]:
    """Wait `seconds` on `job` under the test's clock, with the real recovery against a job
    store holding `job` and a fake queue; return the job, the store, the queue and the seconds
    the wait took."""
    clock = clock or _Clock()
    store = _JobStore(job, clock)
    tasks = FakeTaskClient()
    monkeypatch.setattr(jobs, "time", SimpleNamespace(monotonic=clock.monotonic))
    monkeypatch.setattr(
        jobs,
        "asyncio",
        SimpleNamespace(sleep=clock.sleep, to_thread=asyncio.to_thread, wait_for=asyncio.wait_for),
    )
    runtime = SimpleNamespace(job_store=store, task_client=tasks)

    async def wait() -> Job:
        return await jobs.wait_for_job(
            runtime,  # ty: ignore[invalid-argument-type]
            store.get(job.id),
            deadline=jobs.wait_deadline(seconds),
        )

    waited = asyncio.run(wait())
    return waited, store, tasks, clock.elapsed()


def test_a_create_lost_inside_the_wait_is_dispatched_inside_it(monkeypatch: pytest.MonkeyPatch):
    """The job's first create failed as the wait started, so it falls due 30 s into a 60 s
    wait, and the same wait dispatches it."""
    lost = _job("queued", dispatched_at=None)

    _, store, tasks, waited = _wait(monkeypatch, lost, seconds=60)

    [(claimed, at), (marked, _)] = store.writes
    assert (claimed, marked) == ("claim_dispatch_retry", "mark_dispatched")
    assert ENQUEUE_RECOVERY_SECONDS < at < ENQUEUE_RECOVERY_SECONDS + 2 * jobs.POLL_SECONDS
    assert tasks.enqueued == [(lost.id, 1)]
    assert waited == pytest.approx(60)


def test_a_lease_that_lapses_inside_the_wait_is_settled_inside_it(
    monkeypatch: pytest.MonkeyPatch,
):
    leased = _job("running", dispatched_at=_AT, claimed_at=_AT, lease_seconds=20)

    job, store, tasks, _ = _wait(monkeypatch, leased, seconds=60)

    [(settled, at), (marked, _)] = store.writes
    assert (settled, marked) == ("settle_lapsed", "mark_dispatched")
    assert 20 < at < 20 + 2 * jobs.POLL_SECONDS
    assert tasks.enqueued == [(leased.id, 2)]
    assert (job.status, job.submission_count) == ("queued", 2)


def test_recovery_due_with_less_than_a_timeout_left_waits_for_the_next_read(
    monkeypatch: pytest.MonkeyPatch,
):
    """The lost create falls due 55 s into a 60 s wait, with less than one enqueue timeout
    left: the wait writes nothing and answers at its deadline."""
    lost = _job("queued", dispatched_at=None, updated_at=_AT + timedelta(seconds=25))

    job, store, tasks, waited = _wait(monkeypatch, lost, seconds=60)

    assert (store.writes, tasks.enqueued) == ([], [])
    assert job.status == "queued"
    assert waited <= 60


def test_a_healthy_poll_writes_nothing(monkeypatch: pytest.MonkeyPatch):
    running = _job("running", claimed_at=_AT, lease_seconds=600)

    job, store, tasks, waited = _wait(monkeypatch, running, seconds=60)

    assert (store.writes, tasks.enqueued, tasks.lookups) == ([], [], [])
    assert job.status == "running"
    assert waited == pytest.approx(60)


class _StallingJobStore(_JobStore):
    """A job store whose `mark_dispatched` stalls, as a statement that queues for a connection
    does: it sets `stalled`, blocks until the test sets `release`, then moves the clock on by
    `stall` seconds. The block gives up after `_GIVE_UP` real seconds, so a wait that blocks on
    the recovery fails the test instead of hanging it."""

    _GIVE_UP = 5.0

    def __init__(self, job: Job, clock: _Clock, *, stall: float) -> None:
        super().__init__(job, clock)
        self._stall = stall
        self.stalled = threading.Event()
        self.release = threading.Event()

    def mark_dispatched(self, _id: str, *, submission_count: int) -> Job:
        self.stalled.set()
        self.release.wait(self._GIVE_UP)
        self.clock.seconds += self._stall
        return super().mark_dispatched(_id, submission_count=submission_count)


def test_a_recovery_whose_store_stalls_leaves_the_wait_its_deadline(
    monkeypatch: pytest.MonkeyPatch,
):
    """A lease lapses 47 s into a 60 s wait, with an enqueue timeout and the margin left, and
    the record of the re-dispatch stalls for 20 s. The wait stops waiting for the recovery
    once the time left less the margin has passed, and answers by its deadline with the row
    as last read.

    Time is the test's clock throughout. The fake `wait_for` returns an awaitable's result
    once it finishes, and counts as a timeout only an awaitable whose store call has stalled,
    advancing the clock by the timeout given; the stalled call is released after the wait
    answers. No outcome depends on how fast a thread runs."""
    clock = _Clock()
    leased = _job("running", dispatched_at=_AT, claimed_at=_AT, lease_seconds=47)
    store = _StallingJobStore(leased, clock, stall=20)
    given: list[float] = []

    async def wait_for(awaitable, *, timeout: float):
        task = asyncio.ensure_future(awaitable)
        while not task.done() and not store.stalled.is_set():
            await asyncio.sleep(0.001)
        if task.done():
            return task.result()
        store.stalled.clear()
        given.append(timeout)
        clock.seconds += timeout
        raise TimeoutError

    monkeypatch.setattr(jobs, "time", SimpleNamespace(monotonic=clock.monotonic))
    monkeypatch.setattr(
        jobs,
        "asyncio",
        SimpleNamespace(sleep=clock.sleep, to_thread=asyncio.to_thread, wait_for=wait_for),
    )
    runtime = SimpleNamespace(job_store=store, task_client=FakeTaskClient())

    async def wait() -> tuple[Job, float]:
        job = await jobs.wait_for_job(
            runtime,  # ty: ignore[invalid-argument-type]
            store.get(leased.id),
            deadline=jobs.wait_deadline(60),
        )
        waited = clock.elapsed()
        store.release.set()
        return job, waited

    job, waited = asyncio.run(wait())

    assert waited <= 60
    assert [name for name, _ in store.writes][:1] == ["settle_lapsed"]
    assert given == [pytest.approx(60 - 47 - jobs.RECOVERY_MARGIN_SECONDS, abs=jobs.POLL_SECONDS)]
    assert job.status == "queued"


@pytest.mark.parametrize(
    ("status", "done", "set_aside"),
    [
        ("queued", False, False),
        ("running", False, True),
        ("succeeded", True, False),
        ("succeeded", True, True),
        ("failed", True, False),
        ("failed", True, True),
    ],
)
def test_a_job_states_done_its_dataset_reference_and_a_typed_result_with_files(
    monkeypatch: pytest.MonkeyPatch, status: str, done: bool, set_aside: bool
):
    """The version it is about is the one it published or, before that, the one it rebuilds."""
    version_id = "cv_" + "c" * 32
    job = _job(
        status,
        mode="latest" if status == "succeeded" else f"rebuild:{version_id}",
        result_version=version_id if status == "succeeded" else None,
        problem={"code": "version_expired", "detail": "Gone."} if status == "failed" else None,
    )
    built = SimpleNamespace(version_id=version_id, dataset_id=job.dataset, set_aside=set_aside)
    files = {"csv": {"href": "/x", "bytes": 1, "sha256": "0" * 64, "state": "stored"}}

    class _Store:
        def transaction(self, *, deadline=None):
            return contextlib.nullcontext(object())

    monkeypatch.setattr(
        jobs.v2_versions,
        "set_aside_among",
        lambda _tx, datasets: set(datasets) if set_aside else set(),
    )
    monkeypatch.setattr(jobs.v2_versions, "get_answered_version", lambda _tx, _id: built)
    monkeypatch.setattr(jobs.v2_versions, "get_withdrawal", lambda _tx, _id: None)
    monkeypatch.setattr(jobs, "later_files", lambda _tx, _version: {})
    monkeypatch.setattr(jobs, "version_files", lambda version, *, later: files)

    body = jobs.job_body(
        SimpleNamespace(store=_Store()),  # ty: ignore[invalid-argument-type]
        job,
        caller=job.caller,
    )

    assert not schema_errors("Job", body), schema_errors("Job", body)
    assert body["done"] is done
    href = f"/v2/datasets/{job.dataset}"
    if set_aside:
        href += f"/versions/{version_id}"
    assert body["dataset"] == {"id": job.dataset, "href": href}
    if status == "failed":
        assert "result" not in body
        assert (body["problem"]["code"], body["problem"]["detail"]) == ("version_expired", "Gone.")
    elif done:
        assert body["result"] == {
            "kind": "version",
            "version": version_id,
            "href": f"/v2/datasets/{job.dataset}/versions/{version_id}",
            "files": files,
        }


@pytest.mark.parametrize("prefer", [{}, {"Prefer": "wait=5"}], ids=["at-once", "with-wait"])
@pytest.mark.parametrize(
    ("sent", "parameter"),
    [
        ([("X-API-Key", "k")], "X-API-Key"),
        ([("Authorization", "Bearer a"), ("Authorization", "Bearer b")], "Authorization"),
    ],
    ids=["x-api-key", "repeated-authorization"],
)
def test_a_job_read_refuses_a_misplaced_credential_before_it_reads_the_job(
    monkeypatch: pytest.MonkeyPatch, sent: list[tuple[str, str]], parameter: str, prefer: dict
):
    async def read_job(*_args: object) -> Job:
        raise AssertionError("the job was read")

    monkeypatch.setattr(jobs, "read_job", read_job)
    app = build_v2_app([RouteGroup.JOBS], datasets=SimpleNamespace())  # type: ignore[arg-type]

    response = TestClient(app).get(f"/v2/jobs/job_{'0' * 26}", headers=[*sent, *prefer.items()])

    problem = response.json()
    assert (response.status_code, problem["code"]) == (400, "request_invalid")
    assert problem["parameter"] == parameter


@pytest.mark.parametrize("prefer", [{}, {"Prefer": "wait=5"}], ids=["at-once", "with-wait"])
@pytest.mark.parametrize("header", ["X-API-Key", "Authorization"])
@pytest.mark.parametrize(
    ("key", "status", "code"),
    [
        ("dfo_k_forged", 401, "invalid_api_key"),
        (make_key("r"), 401, "invalid_api_key"),
        (make_key("u"), 503, "upstream_unavailable"),
    ],
    ids=["forged", "revoked", "uncheckable"],
)
def test_a_job_read_refuses_a_failed_api_key_before_it_reads_the_job(
    monkeypatch: pytest.MonkeyPatch, key: str, status: int, code: str, header: str, prefer: dict
):
    class _Issuer:
        def introspect(self, digest: str) -> KeyedAccount | None:
            if digest == key_hash(make_key("u")):
                raise IssuerUnavailable
            return None

    async def read_job(*_args: object) -> Job:
        raise AssertionError("the job was read")

    monkeypatch.setattr(jobs, "read_job", read_job)
    app = build_v2_app(
        [RouteGroup.JOBS],
        datasets=SimpleNamespace(),  # type: ignore[arg-type]
        api_keys=ApiKeyVerifier((SECRET,), _Issuer()),
    )
    sent = {header: key if header == "X-API-Key" else f"Bearer {key}", **prefer}

    response = TestClient(app).get(f"/v2/jobs/job_{'0' * 26}", headers=sent)

    assert (response.status_code, response.json()["code"]) == (status, code)


def test_a_job_nobody_estimated_states_no_estimate():
    job = _job("queued")
    unknown = dataclasses.replace(job, estimate=Estimate(rows=0, requests=0))

    estimates = [
        jobs.job_body(SimpleNamespace(), each, caller=None)["progress"]["rows_estimated"]
        for each in (job, unknown)
    ]

    assert estimates == [500, None]
