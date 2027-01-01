"""v2 jobs on `datasets.operation` (`1003_v2_jobs.sql`, `operations.jobs`), their recovery
(`dispatch.claim_and_dispatch_job`) and v1's lease and abandonment rules on v2 rows, against a
migrated Postgres clone."""

from __future__ import annotations

import math
import os
import threading
import time
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta

import pytest
from google.api_core.exceptions import (
    DeadlineExceeded,
    NotFound,
    PermissionDenied,
    ServiceUnavailable,
)

from dfo_apis.datasets.doors.worker.runner import BACKGROUND_MARKERS
from dfo_apis.datasets.serving.operations.dispatch import (
    RECOVER_FILE_JOBS_SHARE,
    RECOVER_JOBS_BATCH,
    RECOVER_JOBS_BUDGET,
    RECOVER_LOOKUPS_SHARE,
    RECOVER_PERIOD,
    CallBudget,
    RecoveredJobs,
    claim_and_dispatch_job,
    dispatch_job_if_due,
    job_queue,
    recover_jobs,
)
from dfo_apis.datasets.serving.operations.jobs import (
    BACKLOG_FULL,
    BUILD_INTERRUPTED,
    CALLER_QUEUE_FULL,
    CALLER_QUEUED_MAX,
    CALLER_QUEUED_TOTAL_MAX,
    GUEST_BACKLOG_FULL,
    INTERNAL_ERROR,
    JOB_KINDS,
    JOB_LEASE_SECONDS,
    JOB_MAX_ATTEMPTS,
    JOINED_QUEUE_FULL,
    OOM_REPEAT_WINDOW,
    QUEUED_REDISPATCH_AFTER,
    TOO_MANY_ROWS,
    Job,
    LiveJobStore,
    complete_job,
    guest_options,
    insert_file_job,
    insert_pass_job,
    problem_for,
    rebuild_mode,
)
from dfo_apis.datasets.serving.operations.lease import LEASE_SECONDS
from dfo_apis.datasets.serving.operations.store import (
    _BACKLOG_LOCK_KEY,
    LiveOperationStore,
    OperationBacklogFull,
    fail_abandoned_operations,
)
from dfo_apis.datasets.serving.operations.task_client import (
    ENQUEUE_TIMEOUT_SECONDS,
    FakeTaskClient,
    LiveTaskClient,
    TaskCallTimedOut,
)
from dfo_apis.datasets.store_errors import DatasetsStoreUnavailable
from dfo_apis.maintenance import upkeep
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.database import v2_versions as v2
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_data_tools.indexes.series_coverage.coverage_types import Estimate
from tests.apis.datasets.serving.builds._support import DirectoryCopies, DirectoryObjects
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    connect_live,
    connect_live_as,
    live_database,  # noqa: F401 (fixture)
    wait_for_a_lock,
)
from tests.apis.v2.support import facts_of

pytestmark = [
    pytest.mark.live,
    pytest.mark.usefixtures("live_database"),
    pytest.mark.skipif(not SERVER_DSN, reason="set DFO_DATASET_STORE_LIVE_DSN to run live tests"),
]

_RUNTIME = os.environ.get("DATASET_STORE_RUNTIME_DB_USER")
_T0 = datetime(2026, 12, 14, 9, tzinfo=UTC)
_DATASET = "spec_" + "d" * 32
_ESTIMATE = Estimate(rows=500_000, requests=12)
_DEADLINE_SECONDS = 3_600


class _Clock:
    def __init__(self) -> None:
        self.at = _T0

    def __call__(self) -> datetime:
        return self.at

    def advance(self, seconds: float) -> None:
        self.at += timedelta(seconds=seconds)


@pytest.fixture
def clock() -> _Clock:
    return _Clock()


def _pool(size: int = 1) -> ConnectionPool:
    return ConnectionPool(
        connect=connect_live_as(_RUNTIME) if _RUNTIME else connect_live, size=size
    )


@pytest.fixture
def store() -> Iterator[LiveDatasetStore]:
    pool = _pool(size=4)
    try:
        yield LiveDatasetStore(connections=pool)
    finally:
        pool.close_all()


@pytest.fixture
def jobs(store, clock) -> LiveJobStore:
    return LiveJobStore(store=store, now=clock, backlog_max=20, deadline_seconds=_DEADLINE_SECONDS)


def _create(
    jobs: LiveJobStore,
    *,
    inline: bool,
    mode: str = "latest",
    caller: str | None = None,
    options: dict | None = None,
):
    return jobs.create_or_join(
        kind="build",
        dataset=_DATASET,
        mode=mode,
        build_rule="r1",
        estimate=_ESTIMATE,
        inline=inline,
        caller=caller,
        options=options,
    )


def _lapse(clock: _Clock, job: Job) -> None:
    """Moves the clock one second past the end of `job`'s lease."""
    assert job.claimed_at is not None and job.lease_seconds is not None
    clock.at = job.claimed_at + timedelta(seconds=job.lease_seconds + 1)


def _recover(job: Job, *, jobs: LiveJobStore, tasks: FakeTaskClient) -> Job:
    """A job read followed by its recovery, as a read or join runs it."""
    current = jobs.get(job.id)
    assert current is not None
    return claim_and_dispatch_job(current, job_store=jobs, task_client=tasks)


def test_concurrent_joins_on_one_key_get_one_job(store, clock):
    racers = 6
    barrier = threading.Barrier(racers)
    results: list[tuple[Job, bool]] = []
    errors: list[BaseException] = []
    pool = _pool(size=racers)
    racing = LiveJobStore(
        store=LiveDatasetStore(connections=pool),
        now=clock,
        backlog_max=20,
        deadline_seconds=_DEADLINE_SECONDS,
    )

    def join() -> None:
        try:
            barrier.wait(timeout=10)
            results.append(_create(racing, inline=False))
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=join) for _ in range(racers)]
    try:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)
    finally:
        pool.close_all()

    assert errors == []
    assert len({job.id for job, _created in results}) == 1
    assert sum(created for _job, created in results) == 1
    [job] = {job.id: job for job, _created in results}.values()
    assert job.id.startswith("job_") and len(job.id) == 30
    assert (job.status, job.kind, job.mode, job.dataset) == ("queued", "build", "latest", _DATASET)


def test_a_repeat_after_a_terminal_job_starts_a_new_one_and_modes_differ(jobs):
    first, created = _create(jobs, inline=True)
    assert created and (first.status, first.attempt_count, first.final_delivery) == (
        "running",
        1,
        False,
    )
    joined, created_again = _create(jobs, inline=False)
    assert (joined.id, created_again) == (first.id, False)
    rebuild, rebuild_created = _create(jobs, inline=False, mode=rebuild_mode("cv_" + "a" * 32))
    assert rebuild_created and rebuild.id != first.id

    failed = jobs.fail(first.id, attempt=1, problem=BUILD_INTERRUPTED)
    assert failed is not None and failed.status == "failed"
    second, created_second = _create(jobs, inline=False)
    assert created_second and second.id != first.id


def test_a_superseded_attempt_writes_nothing(jobs, clock):
    job, _ = _create(jobs, inline=True)
    _lapse(clock, job)
    claimed = jobs.claim(job.id, submission_count=0)
    assert claimed is not None and claimed.attempt_count == 2
    before = jobs.get(job.id)

    stale = [
        jobs.progress(job.id, attempt=1, rows_written=9, rows_estimated=9, memory_fraction=0.99),
        jobs.record_inputs(job.id, attempt=1, inputs={"u5": "cv_" + "1" * 32}),
        jobs.fail(job.id, attempt=1, problem=TOO_MANY_ROWS),
        jobs.complete(job.id, attempt=1, version_id="cv_" + "1" * 32),
        jobs.settle_lapsed(job.id, attempt=1, new_submission=True),
        jobs.defer(job.id, attempt=1, waiting_on="job_other"),
    ]

    assert stale == [None] * 6
    assert jobs.get(job.id) == before
    recorded = jobs.record_inputs(job.id, attempt=2, inputs={"u5": "cv_" + "1" * 32})
    assert recorded is not None and recorded.inputs == {"u5": "cv_" + "1" * 32}


def test_progress_renews_the_lease(jobs, clock):
    job, _ = _create(jobs, inline=True)
    assert job.lease_seconds == JOB_LEASE_SECONDS
    clock.advance(100.4)
    renewed = jobs.progress(
        job.id, attempt=1, rows_written=8_192, rows_estimated=400_000, memory_fraction=0.4
    )
    assert renewed is not None
    assert renewed.lease_seconds == 101 + JOB_LEASE_SECONDS
    assert (renewed.rows_written, renewed.estimate.rows, renewed.memory_fraction) == (
        8_192,
        400_000,
        pytest.approx(0.4),
    )

    # Past the first lease, inside the renewed one: no other delivery takes it.
    clock.advance(100)
    assert jobs.claim(job.id, submission_count=0) is None
    clock.advance(30)
    taken = jobs.claim(job.id, submission_count=0)
    assert taken is not None and taken.attempt_count == 2


def test_a_read_redispatches_a_lapsed_job_and_recover_one_whose_task_is_gone(jobs, clock):
    tasks = FakeTaskClient()
    job, _ = _create(jobs, inline=True)
    assert _recover(job, jobs=jobs, tasks=tasks).status == "running"
    assert tasks.enqueued == []

    _lapse(clock, job)
    recovered = _recover(job, jobs=jobs, tasks=tasks)
    assert tasks.enqueued == [(job.id, 1)]
    assert (recovered.status, recovered.submission_count) == ("queued", 1)
    assert recovered.dispatched_at == clock.at
    # The recovery moved the job, so the next read finds nothing to recover.
    _recover(job, jobs=jobs, tasks=tasks)
    assert tasks.enqueued == [(job.id, 1)]

    # The task left the queue without reaching a worker. A read leaves the dispatched job to
    # the queue, and `recover` finds the task gone and dispatches a new submission.
    tasks.queued.clear()
    clock.advance(QUEUED_REDISPATCH_AFTER.total_seconds() + 1)
    assert _recover(job, jobs=jobs, tasks=tasks).submission_count == 1
    assert recover_jobs(job_store=jobs, task_client=tasks).dispatched == 1
    assert tasks.lookups == [(job.id, 1, "default")]
    assert tasks.enqueued == [(job.id, 1), (job.id, 2)]
    # The superseded task's delivery claims nothing.
    assert jobs.claim(job.id, submission_count=1) is None
    claimed = jobs.claim(job.id, submission_count=2)
    assert claimed is not None and claimed.attempt_count == 2


def test_a_task_found_gone_is_redispatched_once(jobs, clock):
    """`recover` re-dispatches a job whose task left the queue on one new submission. Later
    runs find the new task queued and dispatch nothing more."""
    tasks = FakeTaskClient()
    job = dispatch_job_if_due(_background_build(jobs), job_store=jobs, task_client=tasks)
    tasks.queued.clear()

    clock.advance(QUEUED_REDISPATCH_AFTER.total_seconds() + 1)
    first = recover_jobs(job_store=jobs, task_client=tasks)
    for _ in range(3):
        clock.advance(QUEUED_REDISPATCH_AFTER.total_seconds() + 1)
        assert recover_jobs(job_store=jobs, task_client=tasks).dispatched == 0

    assert (first.dispatched, first.lookups) == (1, 1)
    assert tasks.enqueued == [(job.id, 0), (job.id, 1)]
    assert tasks.lookups == [(job.id, 0, "background")] + [(job.id, 1, "background")] * 3


class _LookupFails(FakeTaskClient):
    """A queue whose task lookup is recorded and cannot answer."""

    def exists(self, **kwargs) -> bool:
        super().exists(**kwargs)
        raise TimeoutError("the lookup timed out")


@pytest.mark.parametrize("lookup_fails", [False, True], ids=["task-queued", "lookup-fails"])
def test_a_job_behind_a_long_build_keeps_its_submission(jobs, clock, lookup_fails):
    """The background queue runs one task at a time, so a dispatched build can wait behind a
    long one. Neither a read, a join nor `recover` moves it while its task is queued, or while
    the queue cannot say. A lookup leaves the submission and dispatch as they were, and a run
    whose only lookup failed reports the queues unavailable."""
    tasks = _LookupFails() if lookup_fails else FakeTaskClient()
    job = dispatch_job_if_due(_background_build(jobs), job_store=jobs, task_client=tasks)
    assert (job.submission_count, tasks.queued) == (0, {(job.id, 0, "background")})

    clock.advance(timedelta(minutes=15).total_seconds())
    read = _recover(job, jobs=jobs, tasks=tasks)
    joined, created = jobs.create_or_join(
        kind="build",
        dataset=_DATASET,
        mode="latest",
        build_rule="r1",
        estimate=_ESTIMATE,
        inline=False,
        priority="background",
    )
    recovered = recover_jobs(job_store=jobs, task_client=tasks)

    assert (read.submission_count, joined.id, created) == (0, job.id, False)
    assert recovered == RecoveredJobs(0, 0, 0, lookups=1, failed_lookups=int(lookup_fails))
    assert (recovered.lookups_denied, recovered.lookups_unavailable) == (False, lookup_fails)
    assert tasks.enqueued == [(job.id, 0)]
    assert _row_unchanged(jobs, job)
    claimed = jobs.claim(job.id, submission_count=0)
    assert claimed is not None and claimed.attempt_count == 1


@pytest.mark.parametrize("lookup_fails", [False, True], ids=["tasks-queued", "lookups-fail"])
def test_recover_settles_a_lapsed_lease_behind_a_full_batch_of_queue_waiting_jobs(
    store, jobs, clock, monkeypatch, tmp_path, lookup_fails
):
    """More than `RECOVER_JOBS_BATCH` jobs waiting in a queue, all older than a lapsed lease,
    leave the lease to be settled in the same run. The run reports its lookups, and fails when
    every lookup fails."""
    tasks = _LookupFails() if lookup_fails else FakeTaskClient()
    _dispatched_file_jobs(store, jobs, clock, tasks, count=RECOVER_JOBS_BATCH + 1)
    clock.advance(1)
    build, _ = _create(jobs, inline=False)
    running = jobs.claim(build.id, submission_count=0)
    assert running is not None
    _lapse(clock, running)
    clock.at = max(clock.at, _T0 + QUEUED_REDISPATCH_AFTER + timedelta(seconds=1))

    failures, lines = _run_recover(store, jobs, tasks, monkeypatch, tmp_path)

    settled = jobs.get(build.id)
    assert settled is not None
    assert (settled.status, settled.submission_count) == ("queued", 1)
    assert settled.dispatched_at is not None
    (recovered,) = [line for line in lines if line["event"] == "datasets_recovered"]
    assert (
        recovered["task_lookups"],
        recovered["failed_task_lookups"],
        recovered["job_recovery_cut_short"],
    ) == (RECOVER_JOBS_BATCH, RECOVER_JOBS_BATCH if lookup_fails else 0, False)
    reported = [line["event"] for line in lines if line["event"] == "datasets_task_lookups_failed"]
    assert (failures, reported) == (
        (1, ["datasets_task_lookups_failed"]) if lookup_fails else (0, [])
    )


def _dispatched_file_jobs(
    store, jobs: LiveJobStore, clock: _Clock, tasks: FakeTaskClient, *, count: int, first: int = 0
) -> list[Job]:
    """`count` xlsx jobs of versions numbered from `first`, each dispatched at the clock's
    instant."""
    with store.transaction() as tx:
        inserted = [
            insert_file_job(
                tx, dataset=_DATASET, version_id=f"cv_{i:032x}", kind="xlsx", at=clock()
            )
            for i in range(first, first + count)
        ]
    dispatched = []
    for job in inserted:
        assert job is not None
        dispatched.append(dispatch_job_if_due(job, job_store=jobs, task_client=tasks))
    return dispatched


def _run_recover(
    store, jobs: LiveJobStore, tasks, monkeypatch, tmp_path
) -> tuple[int, list[dict[str, object]]]:
    """Run Dataset recovery over an empty bucket and capture its count and event lines."""
    # This fixture provisions only the Dataset store, even if the caller configures Presentation.
    monkeypatch.delenv("PRESENTATION_STORE_RUNTIME_DB_USER", raising=False)
    monkeypatch.setenv("DFO_V2_MOUNT_COMPONENTS", "false")
    lines: list[dict[str, object]] = []
    monkeypatch.setattr(
        upkeep, "emit", lambda event, **fields: lines.append(fields | {"event": event})
    )
    objects = DirectoryObjects(tmp_path / "bucket")

    class _Artifacts:
        def named_objects(self, tier: Tier) -> DirectoryObjects:
            return objects

        def named_copies(self, *, source: Tier, target: Tier) -> DirectoryCopies:
            return DirectoryCopies(objects, tmp_path / "pinned")

    monkeypatch.setattr(upkeep, "LiveArtifactStore", _Artifacts)
    failures = upkeep.run_recover(
        store=store,
        artifact_store=_Artifacts(),  # ty: ignore[invalid-argument-type]
        task_client=tasks,
        job_store=jobs,
    )
    return failures, lines


@pytest.mark.parametrize("lookup_fails", [False, True], ids=["tasks-queued", "lookups-fail"])
def test_recover_asks_about_every_waiting_job_within_two_runs(store, jobs, clock, lookup_fails):
    """Each lookup puts its job behind the ones not yet asked, so 150 jobs waiting with live
    tasks, or whose lookups fail, are each asked about across two runs, and none is
    re-dispatched."""
    tasks = _LookupFails() if lookup_fails else FakeTaskClient()
    waiting = _dispatched_file_jobs(store, jobs, clock, tasks, count=150)
    clock.advance(QUEUED_REDISPATCH_AFTER.total_seconds() + 1)

    first = recover_jobs(job_store=jobs, task_client=tasks)
    clock.advance(RECOVER_PERIOD.total_seconds())
    second = recover_jobs(job_store=jobs, task_client=tasks)

    assert (first.lookups, second.lookups) == (RECOVER_JOBS_BATCH, RECOVER_JOBS_BATCH)
    assert set(tasks.lookups) == {(job.id, 0, "default") for job in waiting}
    assert tasks.enqueued == [(job.id, 0) for job in waiting]
    for job in waiting:
        assert _row_unchanged(jobs, job)


def _row_unchanged(jobs: LiveJobStore, job: Job) -> bool:
    """Whether `job`'s row is still queued on the submission and dispatch it had."""
    current = jobs.get(job.id)
    assert current is not None
    return (current.status, current.submission_count, current.dispatched_at) == (
        "queued",
        job.submission_count,
        job.dispatched_at,
    )


def test_lookups_leave_the_operation_deadline_counting_from_the_dispatch(store, jobs, clock):
    """A task that stays in its queue, as one whose deliveries keep failing, leaves its job to
    the abandonment sweep once the operation deadline passes its dispatch, however many
    `recover` runs found the task queued."""
    tasks = FakeTaskClient()
    job = dispatch_job_if_due(_background_build(jobs), job_store=jobs, task_client=tasks)
    while clock.at <= _T0 + timedelta(seconds=_DEADLINE_SECONDS):
        clock.advance(RECOVER_PERIOD.total_seconds())
        recover_jobs(job_store=jobs, task_client=tasks)

    swept = fail_abandoned_operations(
        store=store, deadline=timedelta(seconds=_DEADLINE_SECONDS), kinds=JOB_KINDS, now=clock
    )

    assert len(tasks.lookups) >= 10
    assert swept == 1
    failed = jobs.get(job.id)
    assert failed is not None and failed.status == "failed"


class _Ticks:
    """A monotonic clock that each task create moves on by `per_create` seconds."""

    def __init__(self, per_create: float) -> None:
        self.at = 0.0
        self.per_create = per_create

    def __call__(self) -> float:
        return self.at


class _SlowCreates(FakeTaskClient):
    def __init__(self, ticks: _Ticks) -> None:
        super().__init__()
        self._ticks = ticks

    def enqueue(self, **kwargs) -> None:
        self._ticks.at += self._ticks.per_create
        super().enqueue(**kwargs)


def test_a_short_budget_recovers_lapsed_leases_before_file_jobs(jobs, clock, monkeypatch):
    """A run whose budget the first task create leaves under a second of settles and
    re-dispatches the lapsed lease, never reads the file jobs to restart, and reports itself
    cut short. The next run finds the file jobs untouched."""
    ticks = _Ticks(per_create=60)
    tasks = _SlowCreates(ticks)
    build, _ = _create(jobs, inline=True)
    _lapse(clock, build)
    file_reads: list[str] = []
    monkeypatch.setattr(
        jobs, "retry_failed_file_jobs", lambda *, limit: file_reads.append("retry") or []
    )
    monkeypatch.setattr(
        jobs, "insert_missing_file_jobs", lambda *, limit: file_reads.append("insert") or []
    )

    cut = recover_jobs(
        job_store=jobs, task_client=tasks, budget=timedelta(seconds=60.5), monotonic=ticks
    )
    reads_when_cut = list(file_reads)
    full = recover_jobs(job_store=jobs, task_client=tasks, monotonic=ticks)

    assert (cut.dispatched, cut.cut_short, reads_when_cut) == (1, True, [])
    assert tasks.enqueued == [(build.id, 1)]
    assert (full.cut_short, file_reads) == (False, ["retry", "insert"])


def test_file_jobs_the_budget_leaves_are_skipped_and_fail_nothing(store, jobs, clock, monkeypatch):
    """A file job restarted after the budget ran out is counted as skipped, apart from the
    creates that failed, so the run's failure count stays clear of it."""
    ticks = _Ticks(per_create=60)
    tasks = _SlowCreates(ticks)
    with store.transaction() as tx:
        restarted = [
            insert_file_job(
                tx, dataset=_DATASET, version_id=f"cv_{i:032x}", kind="xlsx", at=clock()
            )
            for i in range(2)
        ]
    monkeypatch.setattr(jobs, "retry_failed_file_jobs", lambda *, limit: restarted)
    monkeypatch.setattr(jobs, "insert_missing_file_jobs", lambda *, limit: [])

    run = recover_jobs(
        job_store=jobs, task_client=tasks, budget=timedelta(seconds=30), monotonic=ticks
    )

    assert (run.dispatched, run.undispatched, run.skipped, run.cut_short) == (1, 0, 1, True)


def test_a_lost_create_is_dispatched_again_under_the_same_name(jobs, clock):
    tasks = FakeTaskClient()
    job, _ = _create(jobs, inline=False)
    clock.advance(10)
    assert _recover(job, jobs=jobs, tasks=tasks).dispatched_at is None
    clock.advance(60)
    recovered = _recover(job, jobs=jobs, tasks=tasks)
    assert tasks.enqueued == [(job.id, 0)]
    assert recovered.dispatched_at == clock.at


def test_recover_redispatches_lapsed_and_lost_jobs_and_leaves_v1_operations(store, jobs, clock):
    operations = LiveOperationStore(
        store=store, now=clock, backlog_max=20, deadline_seconds=_DEADLINE_SECONDS
    )
    v1 = operations.create_or_get(
        request_identity={"subject_id": "spec_x"},
        options={},
        coverage_stamp="cov",
        origin_catalogue_build_id="b",
        estimate=_ESTIMATE,
    )
    assert operations.claim(
        v1.id, submission_count=0, lease_seconds=LEASE_SECONDS, final_delivery=False
    )
    running, _ = _create(jobs, inline=True)
    lost, _ = _create(jobs, inline=False, mode=rebuild_mode("cv_" + "1" * 32))
    fresh_tasks = FakeTaskClient()
    assert recover_jobs(job_store=jobs, task_client=fresh_tasks) == RecoveredJobs(0, 0, 0)
    assert fresh_tasks.enqueued == []

    _lapse(clock, running)
    clock.advance(LEASE_SECONDS)
    v1_before = operations.get(v1.id)
    tasks = FakeTaskClient()
    recovered = recover_jobs(job_store=jobs, task_client=tasks)

    assert recovered == RecoveredJobs(dispatched=2, failed=0, undispatched=0)
    assert sorted(tasks.enqueued) == sorted([(running.id, 1), (lost.id, 0)])
    assert operations.get(v1.id) == v1_before
    # v1's reads see v1 rows only, so the v1 operations route answers 404 for a `job_` id.
    assert operations.get(running.id) is None
    # Both jobs are dispatched, so a second run finds nothing to recover.
    assert recover_jobs(job_store=jobs, task_client=tasks) == RecoveredJobs(0, 0, 0)


def _run_attempt(jobs: LiveJobStore, clock: _Clock, job: Job, *, memory: float) -> Job:
    """Claims the job's next attempt, writes one progress at `memory`, and lets it lapse."""
    claimed = jobs.claim(job.id, submission_count=job.submission_count)
    assert claimed is not None
    clock.advance(5)
    progressed = jobs.progress(
        job.id,
        attempt=claimed.attempt_count,
        rows_written=100,
        rows_estimated=1_000_000,
        memory_fraction=memory,
    )
    assert progressed is not None
    _lapse(clock, progressed)
    return progressed


def test_two_attempts_out_of_memory_fail_the_job_and_its_key_for_a_day(jobs, clock):
    tasks = FakeTaskClient()
    job, _ = _create(jobs, inline=False)
    first = _run_attempt(jobs, clock, job, memory=0.9)
    settled = _recover(first, jobs=jobs, tasks=tasks)
    assert (settled.status, settled.oom_attempts) == ("queued", 1)
    second = _run_attempt(jobs, clock, settled, memory=0.86)
    failed = _recover(second, jobs=jobs, tasks=tasks)

    assert (failed.status, failed.oom_attempts, failed.problem) == ("failed", 2, TOO_MANY_ROWS)
    assert tasks.enqueued == [(job.id, 1)]

    clock.advance(OOM_REPEAT_WINDOW.total_seconds() - 60)
    repeat, created = _create(jobs, inline=True)
    assert (repeat.id, created, repeat.problem) == (job.id, False, TOO_MANY_ROWS)
    clock.advance(120)
    fresh, created_fresh = _create(jobs, inline=True)
    assert created_fresh and fresh.id != job.id


def test_a_third_lapse_fails_the_job_as_interrupted(jobs, clock):
    tasks = FakeTaskClient()
    job, _ = _create(jobs, inline=True)
    clock.advance(5)
    jobs.progress(job.id, attempt=1, rows_written=1, rows_estimated=9, memory_fraction=0.95)
    current = jobs.get(job.id)
    assert current is not None
    _lapse(clock, current)
    current = _recover(current, jobs=jobs, tasks=tasks)
    for memory in (0.2, 0.5):
        assert current.status == "queued"
        current = _recover(
            _run_attempt(jobs, clock, current, memory=memory), jobs=jobs, tasks=tasks
        )

    assert (current.status, current.attempt_count, current.oom_attempts) == ("failed", 3, 1)
    assert current.problem == BUILD_INTERRUPTED
    assert BUILD_INTERRUPTED["cause"] == "build_interrupted"
    assert len(tasks.enqueued) == 2


def _version(store: LiveDatasetStore, version_id: str) -> None:
    """Record `version_id` as a version of `_DATASET`, with no file."""
    with store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.spec_registry "
            "(spec_id, identity_version, identity_bytes, identity_digest) "
            "VALUES (%s, 'spec2', %s, '')",
            (_DATASET, b"{}"),
        )
        v2.insert_dataset(tx, dataset_id=_DATASET, identity_version="spec2")
        v2.insert_version(
            tx,
            v2.Version(
                version_id=version_id,
                dataset_id=_DATASET,
                built_at=_T0,
                read_at=_T0,
                release="rel-1",
                release_read_at=_T0,
                facts=facts_of(),
                files={},
            ),
        )


def test_a_job_succeeds_with_its_v2_version(jobs, store):
    version_id = "cv_" + "f" * 32
    _version(store, version_id)
    job, _ = _create(jobs, inline=True)
    done = jobs.complete(job.id, attempt=1, version_id=version_id)
    assert done is not None
    assert (done.status, done.result_version) == ("succeeded", version_id)


def _create_v1(operations: LiveOperationStore, subject: str) -> None:
    operations.create_or_get(
        request_identity={"subject_id": subject},
        options={},
        coverage_stamp="cov",
        origin_catalogue_build_id="b",
        estimate=_ESTIMATE,
    )


def test_v2_builds_never_refuse_a_v1_operation_and_callers_count_their_queue(store, clock):
    capped = LiveJobStore(store=store, now=clock, backlog_max=2, deadline_seconds=_DEADLINE_SECONDS)
    operations = LiveOperationStore(
        store=store, now=clock, backlog_max=2, deadline_seconds=_DEADLINE_SECONDS
    )
    _create(capped, inline=False, caller="key_1")
    _create(capped, inline=True, caller="key_1", mode=rebuild_mode("cv_" + "1" * 32))
    with pytest.raises(OperationBacklogFull):
        _create(capped, inline=False, caller="key_1", mode=rebuild_mode("cv_" + "2" * 32))
    _create_v1(operations, "spec_x")
    # An inline build runs in the API, so the worker backlog does not refuse it.
    _create(capped, inline=True, caller="key_1", mode=rebuild_mode("cv_" + "3" * 32))

    assert capped.queued_jobs("key_1") == 1
    assert capped.queued_jobs("key_2") == 0


def test_v1_operations_and_v2_builds_together_refuse_a_v2_build_at_the_cap(store, clock):
    capped = LiveJobStore(store=store, now=clock, backlog_max=2, deadline_seconds=_DEADLINE_SECONDS)
    operations = LiveOperationStore(
        store=store, now=clock, backlog_max=2, deadline_seconds=_DEADLINE_SECONDS
    )
    _create_v1(operations, "spec_x")
    _create_v1(operations, "spec_y")

    with pytest.raises(OperationBacklogFull):
        _create(capped, inline=False, caller="key_1")


def test_v1_abandonment_reads_both_row_kinds_by_their_lease(store, jobs, clock):
    operations = LiveOperationStore(
        store=store, now=clock, backlog_max=20, deadline_seconds=_DEADLINE_SECONDS
    )
    v1 = operations.create_or_get(
        request_identity={"subject_id": "spec_x"},
        options={},
        coverage_stamp="cov",
        origin_catalogue_build_id="b",
        estimate=_ESTIMATE,
    )
    v1_claim = operations.claim(
        v1.id, submission_count=0, lease_seconds=LEASE_SECONDS, final_delivery=True
    )
    assert v1_claim is not None
    job, _ = _create(jobs, inline=True)
    clock.advance(100)
    jobs.progress(job.id, attempt=1, rows_written=1, rows_estimated=9, memory_fraction=0.1)

    def sweep() -> int:
        return fail_abandoned_operations(
            store=store,
            deadline=timedelta(seconds=_DEADLINE_SECONDS),
            kinds=JOB_KINDS,
            now=clock,
        )

    # Past the v2 claim's first lease, inside its renewed one.
    clock.advance(JOB_LEASE_SECONDS - 10)
    assert operations.abandon(job.id, attempt=1) is None
    assert sweep() == 0
    # Both leases ended. The v1 claim was its task's last delivery. The v2 claim stored
    # `final_delivery` false, so it waits for the operation deadline.
    clock.advance(LEASE_SECONDS)
    assert operations.abandon(job.id, attempt=1) is None
    assert sweep() == 1
    failed_v1 = operations.get(v1.id)
    assert failed_v1 is not None and (failed_v1.state, failed_v1.refusal_code) == (
        "failed",
        "internal_error",
    )
    running = jobs.get(job.id)
    assert running is not None and running.status == "running"
    # v1's reads see v1 rows only, so the v1 operations route answers 404 for a `job_` id.
    assert operations.get(job.id) is None

    clock.at = _T0 + timedelta(seconds=_DEADLINE_SECONDS + 1)
    assert sweep() == 1
    abandoned = jobs.get(job.id)
    assert abandoned is not None
    assert (abandoned.status, abandoned.problem) == ("failed", INTERNAL_ERROR)


def test_only_foreground_v2_jobs_make_the_move_facts_sweep_yield(store, jobs, clock):
    operations = LiveOperationStore(
        store=store, now=clock, backlog_max=20, deadline_seconds=_DEADLINE_SECONDS
    )

    def waiting() -> bool:
        return operations.foreground_waiting(background_markers=BACKGROUND_MARKERS)

    jobs.create_or_join(
        kind="build",
        dataset=_DATASET,
        mode="latest",
        build_rule="r1",
        estimate=_ESTIMATE,
        inline=False,
        priority="background",
    )
    assert waiting() is False
    _create(jobs, inline=False, mode=rebuild_mode("cv_" + "1" * 32))
    assert waiting() is True


_DEFAULT_QUEUE = "projects/p/locations/l/queues/default"
_BACKGROUND_QUEUE = "projects/p/locations/l/queues/background"


class _QueueRecordingCloudTasks:
    """A Cloud Tasks stub that records the queue each create names and each lookup's task
    name, and finds no task."""

    def __init__(self) -> None:
        self.queues: list[str] = []
        self.lookups: list[str] = []

    def create_task(self, *, request: dict, timeout: float, retry: object = None) -> None:
        self.queues.append(request["parent"])

    def get_task(self, *, request: dict, timeout: float, retry: object = None) -> None:
        self.lookups.append(request["name"])
        raise NotFound("the task is gone")


def _two_queue_client(cloud_tasks: _QueueRecordingCloudTasks, *, background: str | None):
    return LiveTaskClient(
        client=cloud_tasks,
        queue=_DEFAULT_QUEUE,
        background_queue=background,
        worker_url="https://worker.example.org",
        worker_invoker_service_account="invoker@example.iam.gserviceaccount.com",
    )


def _background_build(jobs: LiveJobStore, *, mode: str = "latest", caller: str = "studio") -> Job:
    job, created = jobs.create_or_join(
        kind="build",
        dataset=_DATASET,
        mode=mode,
        build_rule="r1",
        estimate=_ESTIMATE,
        inline=False,
        priority="background",
        caller=caller,
    )
    assert created
    return job


@pytest.mark.parametrize(
    ("background", "expected"),
    [
        pytest.param(_BACKGROUND_QUEUE, _BACKGROUND_QUEUE, id="background-queue-set"),
        pytest.param(None, _DEFAULT_QUEUE, id="background-queue-unset"),
    ],
)
def test_a_background_build_and_each_re_dispatch_go_to_the_background_queue(
    jobs, clock, background, expected
):
    """The first dispatch, `recover`'s re-dispatch of an unclaimed task and the recovery of a
    worker attempt that lapsed all stay on the background queue."""
    cloud_tasks = _QueueRecordingCloudTasks()
    tasks = _two_queue_client(cloud_tasks, background=background)
    job = dispatch_job_if_due(_background_build(jobs), job_store=jobs, task_client=tasks)

    clock.advance(QUEUED_REDISPATCH_AFTER.total_seconds() + 1)
    assert recover_jobs(job_store=jobs, task_client=tasks).dispatched == 1
    assert cloud_tasks.lookups == [f"{expected}/tasks/{job.id}-0"]
    current = jobs.get(job.id)
    assert current is not None
    claimed = jobs.claim(job.id, submission_count=current.submission_count)
    assert claimed is not None
    _lapse(clock, claimed)
    assert recover_jobs(job_store=jobs, task_client=tasks).dispatched == 1

    assert cloud_tasks.queues == [expected] * 3


def test_a_file_job_and_a_foreground_join_go_to_the_default_queue(store, jobs, clock):
    """A file job is inserted at `background` priority and still takes the default queue. A
    foreground join of a queued background build raises it onto a new submission dispatched
    on the default queue, so the background queue's task is superseded."""
    cloud_tasks = _QueueRecordingCloudTasks()
    tasks = _two_queue_client(cloud_tasks, background=_BACKGROUND_QUEUE)
    with store.transaction() as tx:
        xlsx = insert_file_job(
            tx, dataset=_DATASET, version_id="cv_" + "f" * 32, kind="xlsx", at=clock()
        )
    assert xlsx is not None and xlsx.priority == "background"
    dispatch_job_if_due(xlsx, job_store=jobs, task_client=tasks)
    queued = dispatch_job_if_due(_background_build(jobs), job_store=jobs, task_client=tasks)

    raised, wrote = _create(jobs, inline=False)
    assert wrote and (raised.id, raised.priority) == (queued.id, "foreground")
    assert (raised.submission_count, raised.dispatched_at) == (queued.submission_count + 1, None)
    dispatch_job_if_due(raised, job_store=jobs, task_client=tasks)

    assert cloud_tasks.queues == [_DEFAULT_QUEUE, _BACKGROUND_QUEUE, _DEFAULT_QUEUE]
    assert jobs.claim(queued.id, submission_count=queued.submission_count) is None
    assert jobs.claim(queued.id, submission_count=raised.submission_count) is not None
    # A running build has nothing to raise, and a later join only joins it.
    joined, wrote_again = _create(jobs, inline=True)
    assert (joined.id, joined.priority, wrote_again) == (queued.id, "foreground", False)


def test_a_foreground_join_on_one_shared_queue_keeps_the_queued_task(store, clock):
    """With no background queue of its own, a raised build keeps its submission and its
    dispatch, so the task already on the default queue claims it and no second task is
    created."""
    shared = LiveJobStore(
        store=store,
        now=clock,
        backlog_max=20,
        deadline_seconds=_DEADLINE_SECONDS,
        background_queue=False,
    )
    cloud_tasks = _QueueRecordingCloudTasks()
    tasks = _two_queue_client(cloud_tasks, background=None)
    queued = dispatch_job_if_due(_background_build(shared), job_store=shared, task_client=tasks)

    raised, wrote = _create(shared, inline=False)
    dispatch_job_if_due(raised, job_store=shared, task_client=tasks)

    assert wrote and (raised.id, raised.priority) == (queued.id, "foreground")
    assert (raised.submission_count, raised.dispatched_at) == (0, queued.dispatched_at)
    assert cloud_tasks.queues == [_DEFAULT_QUEUE]
    claimed = shared.claim(queued.id, submission_count=0)
    assert claimed is not None and claimed.attempt_count == 1


@pytest.mark.parametrize("background", [_BACKGROUND_QUEUE, None])
def test_a_pass_job_takes_the_default_queue_and_no_place_in_the_backlog(store, clock, background):
    """A pass job is inserted at `background` priority with no caller, takes the default queue,
    and leaves a v1 backlog of one room for an operation."""
    cloud_tasks = _QueueRecordingCloudTasks()
    tasks = _two_queue_client(cloud_tasks, background=background)
    capped = LiveJobStore(store=store, now=clock, backlog_max=1, deadline_seconds=_DEADLINE_SECONDS)
    operations = LiveOperationStore(
        store=store, now=clock, backlog_max=1, deadline_seconds=_DEADLINE_SECONDS
    )
    with store.transaction() as tx:
        passing = insert_pass_job(tx, dataset=_DATASET, version_id="cv_" + "f" * 32, at=clock())
    assert (passing.kind, passing.priority, passing.state) == ("pass", "background", "pending")

    dispatched = dispatch_job_if_due(passing, job_store=capped, task_client=tasks)
    operations.create_or_get(
        request_identity={"subject_id": "spec_x"},
        options={},
        coverage_stamp="cov",
        origin_catalogue_build_id="b",
        estimate=_ESTIMATE,
    )

    assert dispatched.dispatched_at is not None
    assert cloud_tasks.queues == [_DEFAULT_QUEUE]


def test_a_takedowns_insert_that_meets_a_completing_pass_job_adds_a_new_one(store, jobs, clock):
    """The runner has completed the job and not committed when a takedown asks for the same head.
    The insert waits, finds the job over, and adds one that visits the slot."""
    head = "cv_" + "d" * 32
    _version(store, head)

    def insert() -> Job:
        with store.transaction() as tx:
            return insert_pass_job(
                tx,
                dataset=_DATASET,
                version_id=head,
                kind="component_pass",
                rewind_to=3,
                at=clock(),
            )

    first = insert()
    running = jobs.claim(first.id, submission_count=first.submission_count)
    assert running is not None
    joined: list[Job] = []
    asking = threading.Thread(target=lambda: joined.append(insert()))
    with store.transaction() as tx:
        assert complete_job(
            tx, job_id=running.id, attempt=running.attempt_count, version_id=head, at=clock()
        )
        asking.start()
        wait_for_a_lock(asking)
        assert not joined
    asking.join(timeout=10)

    [added] = joined
    assert added.id != first.id
    assert jobs.get(first.id).status == "succeeded"
    with store.transaction() as tx:
        rows = tx.fetch_all("SELECT id, state, pass_cursor FROM datasets.operation ORDER BY state")
    assert [(row["id"], row["state"], row["pass_cursor"]) for row in rows] == [
        (first.id, "done", 3),
        (added.id, "pending", 3),
    ]


def test_a_store_leaves_every_job_of_a_kind_it_does_not_name(store, jobs, clock):
    """An image that predates a kind, here one that runs builds alone, neither claims, settles,
    nor re-dispatches a pending or a running job of that kind: a delivery, a `recover` run and
    a read leave both rows as they were, and an image that names the kind recovers both."""
    builds_only = LiveJobStore(
        store=store,
        now=clock,
        backlog_max=20,
        deadline_seconds=_DEADLINE_SECONDS,
        kinds=("build",),
    )
    with store.transaction() as tx:
        pending = insert_file_job(
            tx, dataset=_DATASET, version_id="cv_" + "f" * 32, kind="xlsx", at=clock()
        )
        passing = insert_pass_job(tx, dataset=_DATASET, version_id="cv_" + "e" * 32, at=clock())
    assert pending is not None
    running = jobs.claim(passing.id, submission_count=0)
    assert running is not None
    _lapse(clock, running)
    before = [jobs.get(pending.id), jobs.get(running.id)]
    tasks = FakeTaskClient()

    delivered = [
        builds_only.claim(pending.id, submission_count=0),
        builds_only.claim(running.id, submission_count=0),
    ]
    recovered = recover_jobs(job_store=builds_only, task_client=tasks)
    read = [_recover(job, jobs=builds_only, tasks=tasks) for job in (pending, running)]

    assert delivered == [None, None]
    assert recovered == RecoveredJobs(0, 0, 0)
    assert [job.submission_count for job in read] == [0, 0]
    assert tasks.enqueued == []
    assert [jobs.get(pending.id), jobs.get(running.id)] == before
    # The control: a store that names both kinds recovers both.
    assert recover_jobs(job_store=jobs, task_client=tasks).dispatched == 2
    assert sorted(tasks.enqueued) == sorted([(pending.id, 0), (running.id, 1)])


def test_the_age_sweep_leaves_a_pending_job_of_a_kind_it_does_not_name(store, clock):
    """`run_age_operations` fails a pending job of a kind its image names once the operation
    deadline passes, and leaves a pending job of a kind a later release added."""
    # A later release can widen the kind check, as 1021 did for `component_pass`.
    admin = connect_live()
    try:
        admin.run("ALTER TABLE datasets.operation DROP CONSTRAINT operation_kind_1021_check")
        admin.commit()
    finally:
        admin.close()
    with store.transaction() as tx:
        known = insert_file_job(
            tx, dataset=_DATASET, version_id="cv_" + "f" * 32, kind="xlsx", at=clock()
        )
        later = insert_file_job(
            tx, dataset=_DATASET, version_id="cv_" + "e" * 32, kind="xlsx", at=clock()
        )
        assert known is not None and later is not None
        tx.execute("UPDATE datasets.operation SET kind = 'later' WHERE id = %s", (later.id,))
    clock.advance(_DEADLINE_SECONDS + 1)

    upkeep.run_age_operations(store=store, deadline=timedelta(seconds=_DEADLINE_SECONDS), now=clock)

    with store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT id, state FROM datasets.operation WHERE id = ANY(%s)", ([known.id, later.id],)
        )
    assert {row["id"]: row["state"] for row in rows} == {known.id: "failed", later.id: "pending"}


@pytest.mark.parametrize(("memory", "counted"), [(0.85, 0), (0.86, 1)])
def test_a_lapse_counts_as_out_of_memory_only_above_the_threshold(jobs, clock, memory, counted):
    """`memory_fraction` is `real`: a stored 0.85 is at the threshold, not above it."""
    job, _ = _create(jobs, inline=False)
    lapsed = _run_attempt(jobs, clock, job, memory=memory)
    settled = _recover(lapsed, jobs=jobs, tasks=FakeTaskClient())

    assert (settled.status, settled.oom_attempts) == ("queued", counted)


def test_a_same_key_caller_that_lost_the_last_slot_joins_the_winner(store, clock):
    """Two worker requests of one key both read no live job before either takes the backlog
    lock, at a cap of one. The second to take it reads the key again and joins the first's job
    instead of being refused at the full backlog or the caller's cap."""
    pool = _pool(size=3)
    capped_store = LiveDatasetStore(connections=pool)
    capped = LiveJobStore(
        store=capped_store,
        now=clock,
        backlog_max=1,
        deadline_seconds=_DEADLINE_SECONDS,
    )
    results: list[tuple[Job, bool]] = []
    errors: list[BaseException] = []

    def request() -> None:
        try:
            results.append(_create(capped, inline=False, caller="key_1"))
        except BaseException as exc:
            errors.append(exc)

    racers = [threading.Thread(target=request) for _ in range(2)]
    try:
        with store.transaction() as held:
            held.execute("SELECT pg_advisory_xact_lock(%s)", (_BACKLOG_LOCK_KEY,))
            for racer in racers:
                racer.start()
            with capped_store.transaction() as probe:
                for _ in range(200):
                    row = probe.fetch_one(
                        "SELECT count(*) AS n FROM pg_locks "
                        "WHERE locktype = 'advisory' AND NOT granted",
                        (),
                    )
                    if row is not None and row["n"] == 2:
                        break
                    time.sleep(0.05)
                else:
                    pytest.fail("the two requests never waited on the backlog lock")
        for racer in racers:
            racer.join(timeout=30)
    finally:
        pool.close_all()

    assert errors == []
    assert sorted(created for _, created in results) == [False, True]
    assert len({job.id for job, _ in results}) == 1


def _deferred_on(jobs: LiveJobStore, clock: _Clock, input_job: Job) -> Job:
    """A derived build's job, claimed and deferred on `input_job`."""
    parent, _ = _create(jobs, inline=False, mode=rebuild_mode("cv_" + "9" * 32))
    claimed = jobs.claim(parent.id, submission_count=0)
    assert claimed is not None
    deferred = jobs.defer(parent.id, attempt=claimed.attempt_count, waiting_on=input_job.id)
    assert deferred is not None and deferred.dispatched_at is None
    return deferred


def test_a_claim_keeps_waiting_on_and_recording_the_inputs_clears_it(jobs, clock):
    child, _ = _create(jobs, inline=True)
    deferred = _deferred_on(jobs, clock, child)

    resumed = jobs.claim(deferred.id, submission_count=deferred.submission_count)
    assert resumed is not None and resumed.waiting_on == child.id
    recorded = jobs.record_inputs(deferred.id, attempt=resumed.attempt_count, inputs={"a": "b"})
    assert recorded is not None and recorded.waiting_on is None


def test_a_settle_that_fails_a_job_dispatches_its_waiters(jobs, clock):
    """A job lapses at its attempt cap and a read's settle fails it: the job waiting on it is
    dispatched then, as the job's own runner would have on its finish."""
    tasks = FakeTaskClient()
    child, _ = _create(jobs, inline=True)
    deferred = _deferred_on(jobs, clock, child)
    current = jobs.get(child.id)
    assert current is not None
    for _ in range(2):
        _lapse(clock, current)
        current = _recover(current, jobs=jobs, tasks=tasks)
        assert current.status == "queued"
        current = jobs.claim(current.id, submission_count=current.submission_count)
        assert current is not None
    assert [job_id for job_id, _ in tasks.enqueued] == [child.id, child.id]

    _lapse(clock, current)
    failed = _recover(current, jobs=jobs, tasks=tasks)

    assert (failed.status, failed.problem) == ("failed", BUILD_INTERRUPTED)
    assert tasks.enqueued[2:] == [(deferred.id, deferred.submission_count)]
    woken = jobs.get(deferred.id)
    assert woken is not None and woken.dispatched_at is not None


class _DeniedBackground(_QueueRecordingCloudTasks):
    """A Cloud Tasks stub whose background queue refuses lookups and whose default queue holds
    every task."""

    def get_task(self, *, request: dict, timeout: float, retry: object = None) -> None:
        self.lookups.append(request["name"])
        if request["name"].startswith(_BACKGROUND_QUEUE):
            raise PermissionDenied("cloudtasks.tasks.get denied")


def test_a_denied_lookup_redispatches_nothing_and_fails_the_run(
    store, jobs, clock, monkeypatch, tmp_path
):
    """A queue that refuses the lookup to the `recover` identity leaves its job on its
    submission, and the run reports the queue and fails, even while the other queue answers."""
    cloud_tasks = _DeniedBackground()
    tasks = _two_queue_client(cloud_tasks, background=_BACKGROUND_QUEUE)
    builds = [
        dispatch_job_if_due(_background_build(jobs), job_store=jobs, task_client=tasks),
        dispatch_job_if_due(
            _background_build(jobs, mode=rebuild_mode("cv_" + "2" * 32)),
            job_store=jobs,
            task_client=tasks,
        ),
    ]
    (file_job,) = _dispatched_file_jobs(store, jobs, clock, tasks, count=1)
    clock.advance(QUEUED_REDISPATCH_AFTER.total_seconds() + 1)

    failures, lines = _run_recover(store, jobs, tasks, monkeypatch, tmp_path)

    assert len(cloud_tasks.queues) == 3
    # The background queue is asked once and then left for the rest of the run.
    assert sorted(name.rsplit("/", 2)[0] for name in cloud_tasks.lookups) == [
        _BACKGROUND_QUEUE,
        _DEFAULT_QUEUE,
    ]
    for job in (*builds, file_job):
        current = jobs.get(job.id)
        assert current is not None and current.submission_count == 0
    (refused,) = [line for line in lines if line["event"] == "datasets_task_lookups_denied"]
    assert (refused["severity"], refused["denied_queues"]) == ("ERROR", ["background"])
    # The second background build waits on the refusing queue and is left unasked.
    (recovered,) = [line for line in lines if line["event"] == "datasets_recovered"]
    assert (recovered["task_lookups"], recovered["unasked_jobs"]) == (2, 1)
    assert [
        line["event"] for line in lines if line["event"] == "datasets_task_lookups_failed"
    ] == []
    assert failures == 1


def test_the_waiters_of_a_failed_job_are_dispatched_within_the_callers_budget(store, clock):
    """A settle that fails a job dispatches the jobs waiting on it, each create under what is
    left of the caller's budget, and stops once less than a second is left. The waiters it
    leaves are lost creates for a later caller."""
    jobs = LiveJobStore(store=store, now=clock, backlog_max=60, deadline_seconds=_DEADLINE_SECONDS)
    tasks = FakeTaskClient()
    job, _ = _create(jobs, inline=False)
    first = _run_attempt(jobs, clock, job, memory=0.9)
    settled = _recover(first, jobs=jobs, tasks=tasks)
    waiting = []
    for i in range(40):
        parent, _ = _create(jobs, inline=False, mode=rebuild_mode(f"cv_{i:032x}"))
        claimed = jobs.claim(parent.id, submission_count=0)
        assert claimed is not None
        deferred = jobs.defer(parent.id, attempt=claimed.attempt_count, waiting_on=job.id)
        assert deferred is not None
        waiting.append(deferred)
    second = _run_attempt(jobs, clock, settled, memory=0.9)
    ticks = _Ticks(per_create=5)
    slow = _SlowCreates(ticks)
    budget = CallBudget(30, monotonic=ticks)

    current = jobs.get(second.id)
    assert current is not None
    failed = claim_and_dispatch_job(current, job_store=jobs, task_client=slow, budget=budget)

    assert failed.status == "failed"
    assert ticks.at <= 30 and budget.spent
    assert 0 < len(slow.enqueued) < len(waiting)
    undispatched = [jobs.get(waiter.id) for waiter in waiting]
    assert sum(1 for row in undispatched if row is not None and row.dispatched_at is None) == (
        len(waiting) - len(slow.enqueued)
    )


@pytest.mark.parametrize(
    ("answered", "timing_out", "counts", "run_fails"),
    [
        pytest.param(0, False, (3, 3, 0, 0), True, id="none-answers"),
        pytest.param(1, False, (3, 2, 0, 0), False, id="one-answers"),
        pytest.param(0, True, (1, 1, 1, 2), False, id="one-times-out"),
    ],
)
def test_a_run_fails_only_when_every_lookup_fails(
    store, jobs, clock, monkeypatch, tmp_path, answered, timing_out, counts, run_fails
):
    """Three jobs left unclaimed whose lookups all fail fail the run on one `ERROR` line. Once
    one lookup answers, the failed ones are warnings and the run passes. When the first lookup
    times out, with nothing waiting on the other queue, the queue trips, the other two jobs go
    unasked, and the run passes with a warning. `counts` are the lookups, failed, timed-out
    and unasked jobs on the `datasets_recovered` line."""

    class _SomeFail(FakeTaskClient):
        def exists(self, **kwargs) -> bool:
            queued = super().exists(**kwargs)
            if len(self.lookups) > answered:
                if timing_out:
                    raise TaskCallTimedOut(queue=kwargs["queue"])
                raise TimeoutError("the lookup failed")
            return queued

    tasks = _SomeFail()
    _dispatched_file_jobs(store, jobs, clock, tasks, count=3)
    clock.advance(QUEUED_REDISPATCH_AFTER.total_seconds() + 1)

    failures, lines = _run_recover(store, jobs, tasks, monkeypatch, tmp_path)

    (recovered,) = [line for line in lines if line["event"] == "datasets_recovered"]
    assert (
        recovered["task_lookups"],
        recovered["failed_task_lookups"],
        recovered["timed_out_task_lookups"],
        recovered["unasked_jobs"],
    ) == counts
    reported = [line for line in lines if line["event"] == "datasets_task_lookups_failed"]
    if run_fails:
        assert ([line["severity"] for line in reported], failures) == (["ERROR"], 1)
    else:
        assert (reported, failures) == ([], 0)


class _LookupTakesItsTimeout(FakeTaskClient):
    """A queue whose every lookup answers only once its whole timeout has passed on `ticks`."""

    def __init__(self, ticks: _Ticks) -> None:
        super().__init__()
        self._ticks = ticks

    def exists(self, **kwargs) -> bool:
        self._ticks.at += kwargs["timeout"]
        return super().exists(**kwargs)


def test_a_task_found_gone_with_no_call_left_keeps_its_submission(store, jobs, clock):
    """A lookup that spends the last of the lookups' share finds the task gone, and the job
    stays on its submission for the next run instead of moving to one the run cannot
    dispatch."""
    ticks = _Ticks(per_create=0)
    tasks = _LookupTakesItsTimeout(ticks)
    (job,) = _dispatched_file_jobs(store, jobs, clock, tasks, count=1)
    tasks.queued.clear()
    clock.advance(QUEUED_REDISPATCH_AFTER.total_seconds() + 1)

    # Twelve seconds leave the lookups nine beyond the file jobs' three, all of which the one
    # lookup takes.
    run = recover_jobs(
        job_store=jobs, task_client=tasks, budget=timedelta(seconds=12), monotonic=ticks
    )

    assert (run.lookups, run.undispatched, tasks.enqueued) == (1, 0, [(job.id, 0)])
    assert _row_unchanged(jobs, job)


class _SlowLookups(FakeTaskClient):
    """A queue whose every lookup takes `per_lookup` seconds of `ticks`."""

    def __init__(self, ticks: _Ticks, *, per_lookup: float) -> None:
        super().__init__()
        self._ticks = ticks
        self._per_lookup = per_lookup

    def exists(self, **kwargs) -> bool:
        self._ticks.at += self._per_lookup
        return super().exists(**kwargs)


def test_runs_cut_short_reach_every_waiting_job_within_three_runs(store, jobs, clock):
    """Each lookup puts its job behind the others, so 100 waiting jobs and a budget for 40
    lookups a run are each asked about within three runs, whatever the count of due jobs."""
    ticks = _Ticks(per_create=0)
    tasks = _SlowLookups(ticks, per_lookup=1)
    waiting = _dispatched_file_jobs(store, jobs, clock, tasks, count=100)
    clock.advance(QUEUED_REDISPATCH_AFTER.total_seconds() + 1)
    # The lookups may spend all but the file jobs' share, 40.5 seconds, and none starts with
    # less than the call floor left: room for 40 one-second lookups and no 41st.
    budget = timedelta(seconds=40.5 / (1 - RECOVER_FILE_JOBS_SHARE))

    runs = []
    for _ in range(3):
        runs.append(recover_jobs(job_store=jobs, task_client=tasks, budget=budget, monotonic=ticks))
        clock.advance(RECOVER_PERIOD.total_seconds())

    assert [run.lookups for run in runs] == [40, 40, 40]
    assert {job_id for job_id, _, _ in tasks.lookups} == {job.id for job in waiting}
    for job in waiting:
        assert _row_unchanged(jobs, job)


def test_lookups_that_spend_their_share_leave_the_file_jobs_theirs(store, jobs, clock, monkeypatch):
    """A backlog whose lookups would take the whole budget stops at the share the lookups may
    spend, and the run still restarts a failed file job and inserts a missing one."""
    ticks = _Ticks(per_create=0)
    tasks = _SlowLookups(ticks, per_lookup=10)
    _dispatched_file_jobs(store, jobs, clock, tasks, count=20)
    clock.advance(QUEUED_REDISPATCH_AFTER.total_seconds() + 1)
    restarted, _ = _create(jobs, inline=False, mode=rebuild_mode("cv_" + "e" * 32))
    inserted, _ = _create(jobs, inline=False, mode=rebuild_mode("cv_" + "f" * 32))
    monkeypatch.setattr(jobs, "retry_failed_file_jobs", lambda *, limit: [restarted])
    monkeypatch.setattr(jobs, "insert_missing_file_jobs", lambda *, limit: [inserted])

    run = recover_jobs(
        job_store=jobs, task_client=tasks, budget=timedelta(seconds=100), monotonic=ticks
    )

    assert 0 < run.lookups < 20
    assert (run.retried, run.inserted, run.dispatched, run.skipped) == (1, 1, 2, 0)
    assert ticks.at <= 100


class _DeniedDefault(_QueueRecordingCloudTasks):
    """A Cloud Tasks stub whose default queue answers every lookup with `failure`, by default
    a refusal, and whose background queue holds no task."""

    def __init__(self, failure: Exception | None = None) -> None:
        super().__init__()
        self._failure = failure or PermissionDenied("cloudtasks.tasks.get denied")

    def get_task(self, *, request: dict, timeout: float, retry: object = None) -> None:
        self.lookups.append(request["name"])
        if request["name"].startswith(_DEFAULT_QUEUE):
            raise self._failure
        raise NotFound("the task is gone")


@pytest.mark.parametrize(
    ("failure", "denied_queues", "failed_lookups"),
    [
        pytest.param(None, ("default",), 0, id="denied"),
        pytest.param(DeadlineExceeded("the lookup timed out"), (), 1, id="timed-out"),
    ],
)
def test_a_failing_queues_backlog_leaves_the_other_queue_its_lookups(
    store, jobs, clock, failure, denied_queues, failed_lookups
):
    """More than a batch of jobs waiting on a queue that denies lookups, or whose lookups time
    out, all ahead of a lost background task, leave that task to be found gone and
    re-dispatched in the same run: the failing queue is asked once and the listing moves to the
    other queue."""
    cloud_tasks = _DeniedDefault(failure)
    tasks = _two_queue_client(cloud_tasks, background=_BACKGROUND_QUEUE)
    _dispatched_file_jobs(store, jobs, clock, tasks, count=RECOVER_JOBS_BATCH + 1)
    clock.advance(1)
    build = dispatch_job_if_due(_background_build(jobs), job_store=jobs, task_client=tasks)
    clock.advance(QUEUED_REDISPATCH_AFTER.total_seconds() + 1)

    run = recover_jobs(job_store=jobs, task_client=tasks)

    assert (run.lookups, run.denied_queues, run.failed_lookups, run.dispatched) == (
        2,
        denied_queues,
        failed_lookups,
        1,
    )
    redispatched = jobs.get(build.id)
    assert redispatched is not None
    assert (redispatched.submission_count, redispatched.dispatched_at) == (1, clock.at)


def test_the_queue_listing_follows_job_queue_for_every_kind(store, clock):
    """`unclaimed_jobs(queue=...)` lists exactly the jobs `job_queue` sends to that queue, for
    a foreground, background, raised and unprioritised build, both file kinds and a pass job,
    so the SQL rule and the Python rule cannot drift apart unseen."""
    jobs = LiveJobStore(
        store=store,
        now=clock,
        backlog_max=20,
        deadline_seconds=_DEADLINE_SECONDS,
        background_queue=True,
    )
    tasks = FakeTaskClient()
    foreground, _ = _create(jobs, inline=False)
    background = _background_build(jobs, mode=rebuild_mode("cv_" + "1" * 32))
    _background_build(jobs, mode=rebuild_mode("cv_" + "2" * 32))
    raised, _ = _create(jobs, inline=False, mode=rebuild_mode("cv_" + "2" * 32))
    unprioritised, _ = _create(jobs, inline=False, mode=rebuild_mode("cv_" + "3" * 32))
    with store.transaction() as tx:
        xlsx = insert_file_job(
            tx, dataset=_DATASET, version_id="cv_" + "4" * 32, kind="xlsx", at=clock()
        )
        bundle = insert_file_job(
            tx, dataset=_DATASET, version_id="cv_" + "4" * 32, kind="bundle", at=clock()
        )
        passing = insert_pass_job(tx, dataset=_DATASET, version_id="cv_" + "5" * 32, at=clock())
        tx.execute(
            "UPDATE datasets.operation SET priority = NULL WHERE id = %s", (unprioritised.id,)
        )
    assert xlsx is not None and bundle is not None
    ids = [foreground.id, background.id, raised.id, unprioritised.id, xlsx.id, bundle.id]
    ids.append(passing.id)
    for job_id in ids:
        current = jobs.get(job_id)
        assert current is not None
        dispatch_job_if_due(current, job_store=jobs, task_client=tasks)
    clock.advance(QUEUED_REDISPATCH_AFTER.total_seconds() + 1)

    listed = jobs.unclaimed_jobs(limit=100)

    assert sorted(job.id for job in listed) == sorted(ids)
    by_queue = {job.id: job_queue(job) for job in listed}
    assert by_queue[raised.id] == by_queue[unprioritised.id] == "default"
    assert by_queue[background.id] == "background"
    for queue in ("default", "background"):
        assert sorted(job.id for job in jobs.unclaimed_jobs(limit=100, queue=queue)) == sorted(
            job_id for job_id, named in by_queue.items() if named == queue
        )


def test_a_failed_queue_listing_keeps_the_runs_counts_and_its_file_jobs(
    store, jobs, clock, monkeypatch
):
    """A listing of one queue's unclaimed jobs that fails is logged, and the run still asks
    the other queue, reports the lapsed lease it re-dispatched and goes on to the file jobs."""
    cloud_tasks = _DeniedDefault()
    tasks = _two_queue_client(cloud_tasks, background=_BACKGROUND_QUEUE)
    _dispatched_file_jobs(store, jobs, clock, tasks, count=1)
    clock.advance(QUEUED_REDISPATCH_AFTER.total_seconds() + 1)
    build, _ = _create(jobs, inline=True)
    _lapse(clock, build)
    listing = jobs.unclaimed_jobs
    file_reads: list[str] = []

    def unclaimed_jobs(*, limit: int, queue=None) -> list[Job]:
        if queue == "background":
            raise DatasetsStoreUnavailable("the store is down")
        return listing(limit=limit, queue=queue)

    monkeypatch.setattr(jobs, "unclaimed_jobs", unclaimed_jobs)
    monkeypatch.setattr(
        jobs, "retry_failed_file_jobs", lambda *, limit: file_reads.append("retry") or []
    )
    monkeypatch.setattr(
        jobs, "insert_missing_file_jobs", lambda *, limit: file_reads.append("insert") or []
    )

    run = recover_jobs(job_store=jobs, task_client=tasks)

    assert (run.dispatched, run.lookups, run.denied_queues) == (1, 1, ("default",))
    assert run.failed_listings == ("unclaimed_jobs:background",)
    assert file_reads == ["retry", "insert"]


def test_a_budget_under_the_floor_makes_its_first_call_and_no_other():
    """A usable budget under `RECOVER_CALL_FLOOR_SECONDS` grants its first call all of itself,
    a reserve included, and nothing after any time has passed."""
    ticks = _Ticks(per_create=0)
    short = CallBudget(0.5, monotonic=ticks)
    reserved = CallBudget(1.2, reserved=0.4, monotonic=ticks)

    assert short.call_timeout() == pytest.approx(0.5)
    assert reserved.call_timeout() == pytest.approx(0.8)
    ticks.at += 0.1
    assert (short.call_timeout(), short.spent) == (None, True)
    assert (reserved.call_timeout(), reserved.spent) == (None, True)


class _BackgroundFails(FakeTaskClient):
    """A Cloud Tasks queue pair whose background creates each spend their whole timeout on
    `ticks` and then raise, `TaskCallTimedOut` when `timing_out`, else `ServiceUnavailable`,
    and whose default queue answers at once."""

    def __init__(self, ticks: _Ticks, *, timing_out: bool) -> None:
        super().__init__()
        self._ticks = ticks
        self._timing_out = timing_out
        self.failed: list[str] = []

    def enqueue(
        self,
        *,
        operation_id: str,
        submission_count: int,
        timeout=10,
        queue="default",
        delay_seconds=0,
    ):
        if queue == "background":
            self._ticks.at += timeout
            self.failed.append(operation_id)
            if self._timing_out:
                raise TaskCallTimedOut(queue="background")
            raise ServiceUnavailable("the queue is unavailable")
        super().enqueue(
            operation_id=operation_id,
            submission_count=submission_count,
            timeout=timeout,
            queue=queue,
            delay_seconds=delay_seconds,
        )


# The creates that fit in the lapsed leases' and lost creates' share of a run, each taking its
# whole timeout: 48 seconds of 120 is five creates, the last cut to 8 seconds.
_CREATES_IN_THE_FIRST_SHARE = math.ceil(
    RECOVER_JOBS_BUDGET.total_seconds()
    * (1 - RECOVER_LOOKUPS_SHARE - RECOVER_FILE_JOBS_SHARE)
    / ENQUEUE_TIMEOUT_SECONDS
)


@pytest.mark.parametrize(
    ("timing_out", "creates_a_run"),
    [
        pytest.param(True, 1, id="creates-time-out"),
        pytest.param(False, _CREATES_IN_THE_FIRST_SHARE, id="creates-fail-slowly"),
    ],
)
def test_each_recovery_class_makes_a_call_under_every_other_backlog(
    store, clock, timing_out, creates_a_run
):
    """A background queue whose creates fail after their whole timeout, behind more than a
    batch of lapsed leases and lost creates on it that every run finds again, all older than
    the default queue's due jobs, spends at most the first class's share a run: one create
    when the create times out, which trips the queue, else the creates the share holds. Each of
    three consecutive runs still re-dispatches a lapsed lease and a lost create on the default
    queue, and looks up a job on the default queue whose task disappeared and re-dispatches
    it."""
    jobs = LiveJobStore(store=store, now=clock, backlog_max=200, deadline_seconds=_DEADLINE_SECONDS)
    ticks = _Ticks(per_create=0)
    tasks = _BackgroundFails(ticks, timing_out=timing_out)
    # One caller each, under the per-caller queue limit.
    backlog = [
        _background_build(jobs, mode=rebuild_mode(f"cv_{i:032x}"), caller=f"studio-{i}")
        for i in range(RECOVER_JOBS_BATCH + 5)
    ]
    for job in backlog[:3]:
        assert jobs.claim(job.id, submission_count=0) is not None
    clock.advance(JOB_LEASE_SECONDS + 1)

    for run_number in range(3):
        (vanished,) = _dispatched_file_jobs(store, jobs, clock, tasks, count=1, first=run_number)
        tasks.queued.discard((vanished.id, 0, "default"))
        lapsing, _ = _create(
            jobs,
            inline=True,
            mode=rebuild_mode(f"cv_{1000 + run_number:032x}"),
            caller=f"api-{run_number}",
        )
        lost, _ = _create(
            jobs,
            inline=False,
            mode=rebuild_mode(f"cv_{2000 + run_number:032x}"),
            caller=f"api-{run_number}",
        )
        clock.advance(QUEUED_REDISPATCH_AFTER.total_seconds() + 1)
        before = len(tasks.failed)

        run = recover_jobs(job_store=jobs, task_client=tasks, monotonic=ticks)

        # Each earlier run's re-dispatched jobs are asked about again, and found queued.
        assert (run.lookups, len(tasks.failed) - before) == (3 * run_number + 1, creates_a_run)
        found = jobs.get(vanished.id)
        assert found is not None
        assert (found.submission_count, found.dispatched_at) == (1, clock.at)
        for healthy in (lapsing, lost):
            assert job_queue(healthy) == "default"
            current = jobs.get(healthy.id)
            assert current is not None
            assert (current.status, current.dispatched_at) == ("queued", clock.at)
        ticks.at += RECOVER_PERIOD.total_seconds()
        clock.advance(RECOVER_PERIOD.total_seconds())

    for job in backlog:
        current = jobs.get(job.id)
        assert current is not None
        assert (current.status, current.dispatched_at) == ("queued", None)


def test_a_tripped_queue_still_settles_its_lapsed_leases(store, clock):
    """A background create that times out trips the queue, and a background build behind it
    whose lease lapsed at its attempt cap is still failed in the same run, which dispatches
    the job waiting on it on the default queue. The row whose create timed out counts as
    undispatched."""
    jobs = LiveJobStore(store=store, now=clock, backlog_max=20, deadline_seconds=_DEADLINE_SECONDS)
    ticks = _Ticks(per_create=0)
    tasks = _BackgroundFails(ticks, timing_out=True)
    first = _background_build(jobs, mode=rebuild_mode("cv_" + "a" * 32), caller="studio-a")
    clock.advance(1)
    capped = _background_build(jobs, mode=rebuild_mode("cv_" + "b" * 32), caller="studio-b")
    waiter = _deferred_on(jobs, clock, capped)
    current: Job | None = capped
    for _ in range(JOB_MAX_ATTEMPTS):
        assert current is not None
        current = jobs.claim(capped.id, submission_count=current.submission_count)
        assert current is not None
        _lapse(clock, current)
    assert current is not None and current.attempt_count == JOB_MAX_ATTEMPTS

    run = recover_jobs(job_store=jobs, task_client=tasks, monotonic=ticks)

    assert tasks.failed == [first.id]
    failed = jobs.get(capped.id)
    assert failed is not None
    assert (failed.status, failed.problem) == ("failed", BUILD_INTERRUPTED)
    woken = jobs.get(waiter.id)
    assert woken is not None and woken.dispatched_at is not None
    assert (run.failed, run.undispatched, run.dispatched) == (1, 1, 1)


def test_a_failed_listing_fails_the_run_and_leaves_the_other_queue_recovered(
    store, jobs, clock, monkeypatch, tmp_path
):
    """The store cannot list the background queue's lapsed leases and lost creates. The
    default queue's lapsed lease is still settled and dispatched, and the run fails on an
    `ERROR` line naming the listing."""
    tasks = FakeTaskClient()
    build, _ = _create(jobs, inline=True)
    _lapse(clock, build)
    listing = jobs.recoverable_jobs

    def recoverable_jobs(*, retry_after, limit: int, queue=None) -> list[Job]:
        if queue == "background":
            raise DatasetsStoreUnavailable("the listing timed out")
        return listing(retry_after=retry_after, limit=limit, queue=queue)

    monkeypatch.setattr(jobs, "recoverable_jobs", recoverable_jobs)

    failures, lines = _run_recover(store, jobs, tasks, monkeypatch, tmp_path)

    assert tasks.enqueued == [(build.id, 1)]
    (recovered,) = [line for line in lines if line["event"] == "datasets_recovered"]
    assert (recovered["dispatched_jobs"], recovered["failed_job_listings"]) == (
        1,
        ["recoverable_jobs:background"],
    )
    (reported,) = [line for line in lines if line["event"] == "datasets_job_listings_failed"]
    assert (reported["severity"], reported["failed_job_listings"]) == (
        "ERROR",
        ["recoverable_jobs:background"],
    )
    assert failures == 1


def test_jobs_on_a_tripped_queue_past_the_lookup_limit_count_as_unasked(store, clock):
    """With a limit of two, each queue lists two jobs. The second lookup, on the background
    queue, times out and trips it, and the run stops at its lookup limit with the second
    background job still listed after that point: it counts as unasked."""
    jobs = LiveJobStore(store=store, now=clock, backlog_max=20, deadline_seconds=_DEADLINE_SECONDS)

    class _BackgroundLookupsTimeOut(FakeTaskClient):
        def exists(self, **kwargs) -> bool:
            queued = super().exists(**kwargs)
            if kwargs["queue"] == "background":
                raise TaskCallTimedOut(queue="background")
            return queued

    tasks = _BackgroundLookupsTimeOut()
    _dispatched_file_jobs(store, jobs, clock, tasks, count=3)
    for i in range(3):
        dispatch_job_if_due(
            _background_build(jobs, mode=rebuild_mode(f"cv_{100 + i:032x}"), caller=f"s-{i}"),
            job_store=jobs,
            task_client=tasks,
        )
    clock.advance(QUEUED_REDISPATCH_AFTER.total_seconds() + 1)

    run = recover_jobs(job_store=jobs, task_client=tasks, limit=2)

    assert (run.lookups, run.timed_out_lookups, run.unasked) == (2, 1, 1)


@pytest.mark.parametrize(("priority", "queue"), [(None, "default"), ("background", "background")])
def test_a_hand_off_queues_a_live_inline_job_for_the_worker_and_fences_its_attempt(
    jobs, clock, priority, queue
):
    tasks = FakeTaskClient()
    job, _ = _create(jobs, inline=True)
    clock.advance(5)
    # High memory on the handed-off attempt counts nothing: the attempt did not lapse.
    jobs.progress(job.id, attempt=1, rows_written=1, rows_estimated=9, memory_fraction=0.95)

    handed = jobs.hand_off(job.id, attempt=1, priority=priority)

    assert handed is not None
    assert (handed.state, handed.submission_count, handed.dispatched_at) == ("pending", 1, None)
    assert (handed.attempt_count, handed.deferrals, handed.oom_attempts) == (1, 1, 0)
    assert (handed.claimed_at, handed.lease_seconds) == (None, None)
    assert handed.priority == (priority or "foreground")
    stale = [
        jobs.progress(job.id, attempt=1, rows_written=9, rows_estimated=9, memory_fraction=0.1),
        jobs.complete(job.id, attempt=1, version_id="cv_" + "1" * 32),
        jobs.fail(job.id, attempt=1, problem=TOO_MANY_ROWS),
        jobs.hand_off(job.id, attempt=1),
    ]
    assert stale == [None] * 4
    dispatched = dispatch_job_if_due(handed, job_store=jobs, task_client=tasks)
    assert dispatched.dispatched_at is not None
    assert (tasks.enqueued, tasks.queues) == ([(job.id, 1)], [queue])


def test_a_handed_off_job_keeps_every_worker_attempt(jobs, clock):
    """The inline attempt a hand-off ends spends none of `JOB_MAX_ATTEMPTS`: the worker still
    gets three attempts before the job fails as interrupted."""
    tasks = FakeTaskClient()
    job, _ = _create(jobs, inline=True)
    current = jobs.hand_off(job.id, attempt=1)
    assert current is not None
    for _ in range(JOB_MAX_ATTEMPTS):
        assert current.status == "queued"
        current = _recover(_run_attempt(jobs, clock, current, memory=0.2), jobs=jobs, tasks=tasks)

    assert (current.status, current.attempt_count, current.deferrals) == ("failed", 4, 1)
    assert current.problem == BUILD_INTERRUPTED


def test_a_hand_off_does_not_count_the_jobs_it_waits_on_against_its_callers_queue(jobs):
    """The caller has one queued job short of the cap besides the chain of inputs."""
    caller = "user:" + "a" * 32

    def create(n: int, *, inline: bool) -> Job:
        job, _ = _create(jobs, inline=inline, mode=rebuild_mode(f"cv_{n:032x}"), caller=caller)
        return job

    def queued(n: int, *, waiting_on: str | None) -> Job:
        handed = jobs.hand_off(create(n, inline=True).id, attempt=1, waiting_on=waiting_on)
        assert handed is not None and handed.state == "pending", handed
        return handed

    for n in range(CALLER_QUEUED_MAX - 1):
        create(n, inline=False)
    base = queued(10, waiting_on=None)
    inner = queued(11, waiting_on=base.id)
    outer = queued(12, waiting_on=inner.id)
    unrelated = jobs.hand_off(create(13, inline=True).id, attempt=1)

    assert outer.waiting_on == inner.id
    assert unrelated is not None
    assert (unrelated.state, unrelated.problem) == ("failed", CALLER_QUEUE_FULL)


def test_a_hand_off_meets_the_limit_on_all_of_its_callers_queued_jobs(jobs):
    """Each job waits on the one before, so `CALLER_QUEUED_MAX` alone would accept them all."""
    handed: list[Job] = []
    for n in range(CALLER_QUEUED_TOTAL_MAX + 1):
        job, _ = _create(
            jobs, inline=True, mode=rebuild_mode(f"cv_{n:032x}"), caller="user:" + "a" * 32
        )
        waiting_on = handed[-1].id if handed else None
        current = jobs.hand_off(job.id, attempt=1, waiting_on=waiting_on)
        assert current is not None
        handed.append(current)

    assert [job.state for job in handed] == ["pending"] * CALLER_QUEUED_TOTAL_MAX + ["failed"]
    assert handed[-1].problem == CALLER_QUEUE_FULL


def test_a_hand_off_past_the_backlog_cap_fails_the_job_at_its_attempt(store, clock):
    """The inline job counts as one of the live rows, so a hand-off fails only once the other
    live rows reach the cap a worker insert meets."""
    full = LiveJobStore(store=store, now=clock, backlog_max=1, deadline_seconds=_DEADLINE_SECONDS)
    room = LiveJobStore(store=store, now=clock, backlog_max=2, deadline_seconds=_DEADLINE_SECONDS)
    job, _ = _create(full, inline=True)
    other, _ = _create(full, inline=True, mode=rebuild_mode("cv_" + "a" * 32))

    failed = full.hand_off(job.id, attempt=1)
    handed = room.hand_off(other.id, attempt=1)

    assert failed is not None
    assert (failed.state, failed.attempt_count, failed.problem) == ("failed", 1, BACKLOG_FULL)
    assert handed is not None and handed.state == "pending"


def test_a_v1_operation_takes_no_place_of_the_guests_share(store, clock):
    limits = {"backlog_max": 2, "deadline_seconds": _DEADLINE_SECONDS}
    jobs = LiveJobStore(store=store, now=clock, **limits)
    _create_v1(LiveOperationStore(store=store, now=clock, **limits), "a")
    options = dict(guest_options(None))

    job, inserted = _create(jobs, inline=False, options=options)

    assert (job.state, inserted) == ("pending", True)
    with pytest.raises(OperationBacklogFull):
        _create(jobs, inline=False, options=options, mode=rebuild_mode("cv_" + "a" * 32))


def test_a_guests_hand_off_fails_at_half_the_backlog_and_another_callers_does_not(store, clock):
    jobs = LiveJobStore(store=store, now=clock, backlog_max=2, deadline_seconds=_DEADLINE_SECONDS)
    guest, _ = _create(jobs, inline=True, caller="ip:a", options=dict(guest_options(None)))
    other, _ = _create(jobs, inline=True, mode=rebuild_mode("cv_" + "a" * 32))

    failed = jobs.hand_off(guest.id, attempt=1)
    # A guest's job still running takes its place in the count.
    _create(jobs, inline=True, options=dict(guest_options(None)))
    handed = jobs.hand_off(other.id, attempt=1)

    assert failed is not None and handed is not None
    assert (failed.state, failed.problem) == ("failed", GUEST_BACKLOG_FULL)
    assert problem_for(failed, "ip:a") == GUEST_BACKLOG_FULL
    assert problem_for(failed, "user:b") == JOINED_QUEUE_FULL
    assert handed.state == "pending"
