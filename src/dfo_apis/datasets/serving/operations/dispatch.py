"""Creates the Cloud Tasks task of a queued v2 job (`operations.jobs`), and recovers jobs whose
task or worker was lost.

The job's row commits before its task is created, so no database lock spans the Cloud Tasks
call. A create that returns, or reports the task already exists, is recorded with
`LiveJobStore.mark_dispatched`. A create that fails or never returns leaves `dispatched_at` NULL,
a lost create. A submission has at most one task: the task client names it
`{job_id}-{submission_count}` and counts `AlreadyExists` as success (`operations.task_client`),
so a second create of the same submission creates nothing new.

A job recovers through `claim_and_dispatch_job`, which a job read and a join run on the job they
found when it is due (`recovery_due`). A `running` job whose lease
lapsed, inline or worker, is settled (`LiveJobStore.settle_lapsed`) and, unless that fails it,
moves to a new submission whose task goes to the worker queue. A settle that fails the job
dispatches the jobs that wait on it (`dispatch_waiters`), as the job's runner would have on its
finish. A `queued` job whose create was lost is claimed for one caller
(`LiveJobStore.claim_dispatch_retry`) and dispatched again under the same name. The `recover`
maintenance task runs the same recovery over every v2 job due one (`recover_jobs`), so a job
nobody reads is recovered too.

A job with a recorded dispatch belongs to its queue: the background queue runs one task at a
time, so a healthy task can wait behind a long build for longer than any fixed bound. A read or
a join never re-dispatches it, so it never pushes a waiting task to the back of its queue. Only
`recover_jobs` acts on a job left unclaimed `QUEUED_REDISPATCH_AFTER`, so the `recover` schedule
is what recovers a lost task. It asks the queue first (`TaskClient.exists`). A task still there,
or a lookup that fails, leaves the job on its submission. The lookup moves only the job's
`updated_at` (`LiveJobStore.note_lookup`), which puts it behind the others in
`LiveJobStore.unclaimed_jobs`, so successive runs reach every waiting job however few lookups
each makes. The operation deadline keeps counting from `dispatched_at`. A task gone (delivered
and answered, or deleted) moves the job to a new submission that is dispatched, so the old
task's delivery finds itself superseded. The lookup needs
`cloudtasks.tasks.get` on both queues for the identity that runs `recover`. A queue that denies a
lookup (`TaskLookupDenied`) is asked nothing more in that run, and the run fails, so a missing
grant fails loudly (`RecoveredJobs.lookups_denied`). Any other failed lookup is a warning that
leaves the job for a later run, and the run fails only when every lookup it made failed
(`RecoveredJobs.lookups_unavailable`).

Every Cloud Tasks call waits at most `ENQUEUE_TIMEOUT_SECONDS` and makes one attempt
(`task_client.LiveTaskClient`). A recovery that a job read or a join runs makes one such call: it
dispatches the job, or, when its settle fails the job, the first of the jobs waiting on it. The
rest are lost creates that `recover` dispatches. Fixed counts bound a `recover` run
(`QueueCalls`). It stops calling a queue after one timeout (`TaskCallTimedOut`), or after
`QUEUE_FAILURES_MAX` calls that failed or took longer than `SLOW_CALL_SECONDS`, whatever the
calls between them did. It dispatches at most `WAITERS_PER_RECOVERY` of the jobs waiting on each
job it fails.

`recover_jobs` works through three recovery classes in order of need: lapsed leases and lost
creates, then the jobs waiting in a queue, then the file jobs no publication left live. Each
class has a separate limit of `RECOVER_JOBS_BATCH` jobs and a separate `QueueCalls`, so a backlog
or a failing queue in one class never starves the next. The first two classes list each queue apart and
take their jobs in turn. A queue that denies a lookup is asked nothing more in the run. A stopped
queue stops Cloud Tasks calls only: a lapsed lease on it is still settled. Each list rotates
across runs: the store orders it by `updated_at`, which a claim, a settle and a lookup each move,
so a job a run reached and could not recover goes behind those it did not reach. The file-job
class restarts the newest failed job of a file that failed with action `retry` with
attempts left, and inserts
one for a file of a live version that has no file job or whose newest job failed with action
`retry` at the attempt cap at least `jobs.FILE_RESTART_BACKOFF` ago, then dispatches both.

Every v2 job's task goes to the queue `job_queue` names: a build at `background` priority to
the background queue, which dispatches one task at a time, and every other job, file and pass
jobs included, to the default queue. The api, the `recover` task and the worker all dispatch through
`dispatch_job_if_due`, so a background build's re-dispatch stays on its queue, and one that a
foreground join raised (`LiveJobStore.create_or_join`) moves to the default queue.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import timedelta
from itertools import islice, zip_longest
from time import monotonic
from typing import Literal

from dfo_apis.datasets.serving.operations.jobs import (
    QUEUED_REDISPATCH_AFTER,
    Job,
    JobStore,
    LiveJobStore,
)
from dfo_apis.datasets.serving.operations.task_client import (
    ENQUEUE_TIMEOUT_SECONDS,
    TaskCallTimedOut,
    TaskClient,
    TaskLookupDenied,
    TaskQueue,
)
from dfo_apis.datasets.store_errors import DatasetsStoreUnavailable

logger = logging.getLogger(__name__)

# A poll recovers an enqueue only after a create started at submission has had time to return.
ENQUEUE_RECOVERY_SECONDS = 3 * ENQUEUE_TIMEOUT_SECONDS
_RECOVERY = timedelta(seconds=ENQUEUE_RECOVERY_SECONDS)

# The calls to one queue that may fail or run slow before a class of a `recover` run stops calling
# it. A call that timed out stops it at once. Successes do not reset the count, so a queue that
# fails some of its calls costs a run this many of them and no more.
QUEUE_FAILURES_MAX = 3

# How long a call that succeeds may take before it counts as one of `QUEUE_FAILURES_MAX`. Cloud
# Tasks answers in well under this, and a full class of calls each just inside the timeout would
# run for many times `RECOVER_PERIOD`.
SLOW_CALL_SECONDS = 1.0

# The most jobs waiting on a job that a `recover` run dispatches when it fails that job.
WAITERS_PER_RECOVERY = 10


@dataclass
class QueueCalls:
    """The queues one recovery still calls. A queue stops being `open` once a call to it timed
    out or was refused (`stop`), or `QUEUE_FAILURES_MAX` calls to it failed or took longer than
    `SLOW_CALL_SECONDS`. A failing queue so costs a fixed number of calls and takes none from the
    other queue."""

    stopped: set[TaskQueue] = field(default_factory=set)
    _failures: Counter[TaskQueue] = field(default_factory=Counter)

    def open(self, queue: TaskQueue) -> bool:
        return queue not in self.stopped

    def stop(self, queue: TaskQueue) -> None:
        """Allows no further call to `queue`."""
        self.stopped.add(queue)

    def answered(self, queue: TaskQueue, *, seconds: float) -> None:
        """Counts a call to `queue` that succeeded after `seconds`."""
        self._count(queue, failed=seconds > SLOW_CALL_SECONDS)

    def failed(self, queue: TaskQueue, *, timed_out: bool) -> None:
        """Counts a failed call to `queue`."""
        self._count(queue, failed=True)
        if timed_out:
            self.stop(queue)

    def _count(self, queue: TaskQueue, *, failed: bool) -> None:
        self._failures[queue] += failed
        if self._failures[queue] >= QUEUE_FAILURES_MAX:
            self.stop(queue)


def claim_and_dispatch_job(
    job: Job,
    *,
    job_store: LiveJobStore,
    task_client: TaskClient,
    calls: QueueCalls | None = None,
    waiters: int = 1,
) -> Job:
    """Recovers `job` as a read or join found it, when it is due (`recovery_due`): settles a
    lapsed lease and dispatches the job again when the settle leaves it queued, or dispatches
    the jobs waiting on it when the settle fails it (`dispatch_waiters`). A queued job whose
    create was lost is claimed for re-dispatch (`LiveJobStore.claim_dispatch_retry`) and
    dispatched under the same name. A job with a recorded dispatch is its queue's
    (`recover_jobs`). At most `waiters` waiting jobs are dispatched, and none on a queue `calls`
    has stopped, so a read or a join, which leaves `waiters` at one, makes at most one Cloud
    Tasks call. Returns the row as it now stands, or `job` when there was nothing
    to recover or another caller won the claim. A store that cannot answer is logged and leaves
    the job to the next caller."""
    if calls is None:
        calls = QueueCalls()
    if not recovery_due(job):
        return job
    try:
        if job.lease_lapsed(job.read_at):
            recovered = job_store.settle_lapsed(
                job.id, attempt=job.attempt_count, new_submission=True
            )
        else:
            recovered = job_store.claim_dispatch_retry(
                job.id, submission_count=job.submission_count, retry_after=_RECOVERY
            )
    except DatasetsStoreUnavailable:
        logger.warning(
            "Datasets job %r: claiming its recovery failed; a later caller retries it",
            job.id,
            exc_info=True,
        )
        return job
    if recovered is None:
        return job
    if recovered.state == "failed":
        dispatch_waiters(
            recovered.id,
            job_store=job_store,
            dispatch=lambda waiter: dispatch_job_if_due(
                waiter, job_store=job_store, task_client=task_client, calls=calls
            ),
            limit=waiters,
        )
    return dispatch_job_if_due(recovered, job_store=job_store, task_client=task_client, calls=calls)


def recovery_due(job: Job) -> bool:
    """Whether `job`, as the store read it (`Job.read_at`), is due a recovery that asks no
    queue: a `running` job whose lease lapsed, or a queued job with no recorded dispatch updated
    more than `ENQUEUE_RECOVERY_SECONDS` ago, whose create was lost. The second is the rule
    `LiveJobStore.claim_dispatch_retry` applies without `unclaimed_after`."""
    now = job.read_at
    return job.lease_lapsed(now) or (
        job.state == "pending" and job.dispatched_at is None and job.updated_at < now - _RECOVERY
    )


def dispatch_waiters(
    job_id: str,
    *,
    job_store: JobStore,
    dispatch: Callable[[Job], object],
    limit: int | None = None,
) -> None:
    """Hands each job that waits on the job `job_id` with no recorded dispatch
    (`LiveJobStore.waiters`), or the first `limit` of them, to `dispatch`. A failed read or dispatch is logged and leaves the
    waiters to the `recover` task."""
    try:
        waiters = job_store.waiters(job_id)
    except Exception:
        logger.warning(
            "Datasets job %r: reading the jobs that wait on it failed; the recover task "
            "dispatches them",
            job_id,
            exc_info=True,
        )
        return
    for waiter in islice(waiters, limit):
        try:
            dispatch(waiter)
        except Exception:
            logger.warning(
                "Datasets job %r: dispatching job %r, which waits on it, failed; the recover "
                "task dispatches it",
                job_id,
                waiter.id,
                exc_info=True,
            )


type _Lookup = Literal["queued", "gone", "denied", "timed_out", "failed"]


def _look_up_task(job: Job, *, task_client: TaskClient, calls: QueueCalls) -> _Lookup:
    """Whether the task of `job`'s submission is still in its queue (`TaskClient.exists`):
    `queued` or `gone`, else `denied` when the queue refused the lookup (`TaskLookupDenied`),
    `timed_out` when the lookup ran past its timeout (`TaskCallTimedOut`) and `failed` when the
    queue could not answer otherwise. Every failure is logged, and `calls` records the outcome."""
    queue = job_queue(job)
    started = monotonic()
    try:
        queued = task_client.exists(
            operation_id=job.id,
            submission_count=job.submission_count,
            queue=queue,
        )
    except TaskLookupDenied:
        calls.stop(queue)
        logger.error(
            "Datasets job %r: the queue denied the lookup of the task of submission %d; grant "
            "cloudtasks.tasks.get on it to the identity that runs recover",
            job.id,
            job.submission_count,
            exc_info=True,
        )
        return "denied"
    except TaskCallTimedOut:
        logger.warning(
            "Datasets job %r: looking up the task of submission %d timed out; its queue is "
            "asked nothing more in this recover run",
            job.id,
            job.submission_count,
            exc_info=True,
        )
        calls.failed(queue, timed_out=True)
        return "timed_out"
    except Exception:
        logger.warning(
            "Datasets job %r: looking up the task of submission %d failed; left for the next "
            "recover run",
            job.id,
            job.submission_count,
            exc_info=True,
        )
        calls.failed(queue, timed_out=False)
        return "failed"
    calls.answered(queue, seconds=monotonic() - started)
    return "queued" if queued else "gone"


def _redispatch(
    job: Job, *, job_store: LiveJobStore, task_client: TaskClient, calls: QueueCalls
) -> Job:
    """Re-dispatches a queued job left unclaimed whose task is gone from its queue, on a new
    submission. Returns the row as it now stands, or `job` when the claim failed or another
    caller claimed it first."""
    try:
        claimed = job_store.claim_dispatch_retry(
            job.id,
            submission_count=job.submission_count,
            retry_after=_RECOVERY,
            unclaimed_after=QUEUED_REDISPATCH_AFTER,
        )
    except DatasetsStoreUnavailable:
        logger.warning(
            "Datasets job %r: claiming its re-dispatch failed; left for the next recover run",
            job.id,
            exc_info=True,
        )
        return job
    if claimed is None:
        return job
    return dispatch_job_if_due(claimed, job_store=job_store, task_client=task_client, calls=calls)


def _note_lookup(job: Job, *, job_store: LiveJobStore) -> None:
    """Records the lookup of `job`'s task (`LiveJobStore.note_lookup`). A store that cannot
    answer is logged. The job then stays ahead of the others for the next run."""
    try:
        job_store.note_lookup(job.id, submission_count=job.submission_count)
    except DatasetsStoreUnavailable:
        logger.warning(
            "Datasets job %r: recording its task lookup failed; asked about first at the next "
            "recover run",
            job.id,
            exc_info=True,
        )


def job_queue(job: Job) -> TaskQueue:
    """The queue `job`'s task goes to: `background` for a build at `background` priority, and
    `default` for every other job. A file job and a pass job are inserted at `background`
    priority too, and stay on the default queue, so a prepared file or a slot pass never waits
    behind a background build."""
    if job.kind == "build" and job.priority == "background":
        return "background"
    return "default"


def dispatch_job_if_due(
    job: Job,
    *,
    job_store: LiveJobStore,
    task_client: TaskClient,
    calls: QueueCalls | None = None,
    delay_seconds: int = 0,
) -> Job:
    """Creates the task of a queued job with no recorded
    dispatch, named by its submission, on its queue (`job_queue`), to run `delay_seconds`
    ahead, and records it. Any other
    job is returned unchanged, and a failed create or record is logged and left to the next
    caller. `calls`, when given, records the create's outcome, and a job on a queue it has
    stopped is returned unchanged, a lost create for a later caller."""
    if job.state != "pending" or job.dispatched_at is not None:
        return job
    queue = job_queue(job)
    if calls is None:
        calls = QueueCalls()
    if not calls.open(queue):
        return job
    started = monotonic()
    try:
        task_client.enqueue(
            operation_id=job.id,
            submission_count=job.submission_count,
            queue=queue,
            delay_seconds=delay_seconds,
        )
    except Exception as exc:
        logger.warning(
            "Datasets job %r: task create for submission %d had an unknown outcome; left "
            "undispatched for the next caller",
            job.id,
            job.submission_count,
            exc_info=True,
        )
        calls.failed(queue, timed_out=isinstance(exc, TaskCallTimedOut))
        return job
    calls.answered(queue, seconds=monotonic() - started)
    try:
        marked = job_store.mark_dispatched(job.id, submission_count=job.submission_count)
    except DatasetsStoreUnavailable:
        logger.warning(
            "Datasets job %r: task for submission %d was created but not recorded",
            job.id,
            job.submission_count,
            exc_info=True,
        )
        return job
    return marked if marked is not None else job


# The most jobs per queue one `recover_jobs` run lists for its lapsed leases and lost creates and
# for its lookups, the most lookups it makes across both queues, and the most file jobs it
# restarts and inserts.
RECOVER_JOBS_BATCH = 100

# How often the `recover` maintenance task runs: dfo-infra's schedule for it, `*/5 * * * *`,
# behind `datasets_recover_schedule_enabled`. Route 11 asks a caller to wait this long for a
# file no live job prepares.
RECOVER_PERIOD = timedelta(minutes=5)


@dataclass(frozen=True)
class RecoveredJobs:
    """What a `recover_jobs` run did: jobs dispatched, jobs the settle of a lapsed lease failed
    (`LiveJobStore.settle_lapsed`), and jobs whose task create failed, left queued for the next
    run. `retried` and `inserted` count the failed file jobs it restarted and the file jobs it
    inserted, each also counted as dispatched or undispatched. `lookups` counts the queue lookups it made: `failed_lookups` those the queue could not answer, and
    `denied_lookups` those a queue refused (`TaskLookupDenied`), with the queues that refused
    in `denied_queues`. `timed_out_lookups` counts the failed lookups that ran past their
    timeout, each of which stops its queue, and `unasked` the listed jobs left unclaimed on a
    stopped queue that the run therefore did not ask about, those after the point where it
    stopped asking included. `failed_listings` names each listing the store could not answer,
    as `recoverable_jobs:<queue>` or `unclaimed_jobs:<queue>`; that queue's jobs of that class
    wait for the next run, and the other queue's are recovered."""

    dispatched: int
    failed: int
    undispatched: int
    retried: int = 0
    inserted: int = 0
    lookups: int = 0
    failed_lookups: int = 0
    denied_lookups: int = 0
    denied_queues: tuple[TaskQueue, ...] = ()
    timed_out_lookups: int = 0
    unasked: int = 0
    failed_listings: tuple[str, ...] = ()

    @property
    def lookups_denied(self) -> bool:
        """Whether a queue denied a lookup, as when the identity that runs `recover` lacks
        `cloudtasks.tasks.get` on it."""
        return self.denied_lookups > 0

    @property
    def lookups_unavailable(self) -> bool:
        """Whether the run made lookups and the queues could answer none of them, unless its
        one lookup timed out. A timeout stops its queue, so a run with jobs waiting on one queue
        alone makes a single lookup there; a single timeout is a warning, and the next run asks
        again. Two lookups that all failed, or one that failed without timing out, fail the
        run."""
        return (
            self.lookups > 0
            and self.failed_lookups == self.lookups
            and (self.lookups > 1 or self.timed_out_lookups == 0)
        )


def _by_queue(
    list_jobs: Callable[[TaskQueue], list[Job]], *, listing: str
) -> tuple[list[Job], list[str]]:
    """The jobs `list_jobs` lists for each queue, taken in turn, one of each queue's at a time,
    so neither queue's backlog delays the other's jobs and a queue stopped by failing calls
    leaves the other queue its whole listing, and the listings the store could not answer, as
    `<listing>:<queue>`. A failed listing is logged and leaves that queue's jobs to the next
    run; the other queue's listing still runs."""
    listings: list[list[Job]] = []
    failed: list[str] = []
    for queue in _QUEUES:
        try:
            listings.append(list_jobs(queue))
        except DatasetsStoreUnavailable:
            logger.error(
                "Listing %s on the %s queue failed; they are recovered at the next recover run",
                listing,
                queue,
                exc_info=True,
            )
            failed.append(f"{listing}:{queue}")
    return [job for row in zip_longest(*listings) for job in row if job is not None], failed


_QUEUES: tuple[TaskQueue, ...] = ("default", "background")


def recover_jobs(
    *, job_store: LiveJobStore, task_client: TaskClient, limit: int = RECOVER_JOBS_BATCH
) -> RecoveredJobs:
    """Recovers three classes, in this order:

    - up to `limit` v2 jobs per queue whose lease lapsed or whose create was lost
      (`LiveJobStore.recoverable_jobs`), through `claim_and_dispatch_job`.
    - up to `limit` jobs per queue left unclaimed (`LiveJobStore.unclaimed_jobs`, least recently
      asked first), with at most `limit` lookups a run. Each is looked up (`TaskClient.exists`)
      and recorded (`LiveJobStore.note_lookup`). It stays on its submission while its task is
      there or the lookup fails, and is re-dispatched on a new submission once the task is gone,
      unless that lookup stopped the queue.
    - up to `limit` failed file jobs restarted (`LiveJobStore.retry_failed_file_jobs`) and up to
      `limit` missing or replaced ones inserted (`LiveJobStore.insert_missing_file_jobs`), each
      dispatched.

    The first two classes list each queue apart and take the queues' jobs in turn (`_by_queue`),
    so a backlog on one queue never hides the other queue's jobs. Each class has a new
    `QueueCalls`, so a queue that fails in one class gets its calls again in the next. A stopped
    queue stops Cloud Tasks calls only: the first class still settles the lapsed leases on it,
    fails those at their attempt cap and dispatches their waiters, and counts a job it could not
    dispatch as undispatched. The lookups skip a stopped queue's jobs and count them as `unasked`.
    A file job restarted but not dispatched is a lost create for the next run. A job left as it
    was, or another caller recovered first, counts in none of the job totals.

    Two runs may overlap. One caller alone wins each settle, claim, restart and insert, and a task
    is named by its submission, so an overlapping run starts no job twice.

    The run's lookups fail it (`RecoveredJobs.lookups_denied`,
    `RecoveredJobs.lookups_unavailable`) when a queue denied one, or when every lookup failed,
    unless the run made a single lookup and it timed out."""
    dispatched = failed = undispatched = 0
    lookups = failed_lookups = timed_out_lookups = unasked = 0
    denied: list[TaskQueue] = []

    def count(job: Job) -> None:
        nonlocal dispatched, failed, undispatched
        if job.state == "failed":
            failed += 1
        elif job.dispatched_at is not None:
            dispatched += 1
        else:
            undispatched += 1

    recoverable, failed_listings = _by_queue(
        lambda queue: job_store.recoverable_jobs(retry_after=_RECOVERY, limit=limit, queue=queue),
        listing="recoverable_jobs",
    )
    calls = QueueCalls()
    for job in recoverable:
        recovered = claim_and_dispatch_job(
            job,
            job_store=job_store,
            task_client=task_client,
            calls=calls,
            waiters=WAITERS_PER_RECOVERY,
        )
        if recovered is not job:
            count(recovered)

    unclaimed, unlisted = _by_queue(
        lambda queue: job_store.unclaimed_jobs(limit=limit, queue=queue),
        listing="unclaimed_jobs",
    )
    failed_listings.extend(unlisted)
    calls = QueueCalls()
    for job in unclaimed:
        if not calls.open(job_queue(job)):
            unasked += 1
            continue
        if lookups >= limit:
            continue
        lookups += 1
        match _look_up_task(job, task_client=task_client, calls=calls):
            case "gone" if not calls.open(job_queue(job)):
                # That lookup stopped the queue. A new submission could not be dispatched, so the
                # job keeps the one it has for the next run.
                _note_lookup(job, job_store=job_store)
            case "gone":
                recovered = _redispatch(
                    job, job_store=job_store, task_client=task_client, calls=calls
                )
                if recovered is not job:
                    count(recovered)
            case "denied":
                denied.append(job_queue(job))
            case "timed_out":
                failed_lookups += 1
                timed_out_lookups += 1
                _note_lookup(job, job_store=job_store)
            case "failed":
                failed_lookups += 1
                _note_lookup(job, job_store=job_store)
            case "queued":
                _note_lookup(job, job_store=job_store)

    calls = QueueCalls()
    retried = job_store.retry_failed_file_jobs(limit=limit)
    inserted = job_store.insert_missing_file_jobs(limit=limit)
    for job in (*retried, *inserted):
        count(dispatch_job_if_due(job, job_store=job_store, task_client=task_client, calls=calls))
    return RecoveredJobs(
        dispatched=dispatched,
        failed=failed,
        undispatched=undispatched,
        retried=len(retried),
        inserted=len(inserted),
        lookups=lookups,
        failed_lookups=failed_lookups,
        denied_lookups=len(denied),
        denied_queues=tuple(denied),
        timed_out_lookups=timed_out_lookups,
        unasked=unasked,
        failed_listings=tuple(failed_listings),
    )


__all__ = [
    "ENQUEUE_RECOVERY_SECONDS",
    "QUEUE_FAILURES_MAX",
    "RECOVER_JOBS_BATCH",
    "RECOVER_PERIOD",
    "SLOW_CALL_SECONDS",
    "WAITERS_PER_RECOVERY",
    "QueueCalls",
    "RecoveredJobs",
    "claim_and_dispatch_job",
    "dispatch_job_if_due",
    "dispatch_waiters",
    "job_queue",
    "recover_jobs",
    "recovery_due",
]
