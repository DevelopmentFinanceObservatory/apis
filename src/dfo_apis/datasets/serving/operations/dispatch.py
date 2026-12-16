"""Creates the Cloud Tasks task for a pending operation whose submission records no dispatch.

`OperationStore.create_or_join` commits the row before the create, so no database lock spans the
Cloud Tasks call, and tells the one caller whose statement wrote the row that it did; that caller
creates the task. A create that returns, or reports the task already exists, is recorded with
`mark_dispatched`. A create that fails or never returns leaves `dispatched_at` NULL. A caller that
claims the retry once the row has waited `ENQUEUE_RECOVERY_SECONDS` (`claim_and_dispatch`) then
calls `dispatch_if_due` again, so the task is created again under the same name. The claimers are
the operations poll, a submission that joins the row (`operations.submit`), and the reads that
share a row nobody polls: a head check, a render ahead, a renewal and a facts refill. A record
that finds the submission already marked, or the row moved on, reads the row again, so the caller
judges the row as it stands.

Two rules bound the creates. A submission has at most one first-delivery task: the task client
names it `{operation_id}-{submission_count}` and counts `AlreadyExists` as success
(`operations.task_client`), so a second create of the same submission, a late pool create or a
retry racing the first, creates nothing new. The worker's scheduled retries of a failed attempt
are the deliberate exception: each takes its name, `{operation_id}-{submission_count}-retry{n}`.
A lost create is recovered within one recovery interval through a single claim: the claim admits
one caller per interval across instances. A caller claims only when the claim can win
(`retry_claimable`), judged on the row's `read_at`. A claim the store cannot answer is logged
and leaves the row to the next caller, so a request that joins a recorded row never fails on the
recovery.

A caller that joins the row runs one store call, `create_or_join`. The writer adds
`mark_dispatched` once its create returns, and a caller that recovers a lost create adds the
claim before its create and the record after it.

A v2 job (`operations.jobs`) recovers through `claim_and_dispatch_job`, which a job read and a
join run on the job they found. A `running` job whose lease lapsed, inline or worker, is settled
(`LiveJobStore.settle_lapsed`) and, unless that fails it, moves to a new submission whose task
goes to the worker queue. A settle that fails the job dispatches the jobs that wait on it
(`dispatch_waiters`), as the job's runner would have on its finish. A `queued` job whose
create was lost is claimed for one caller (`LiveJobStore.claim_dispatch_retry`) and dispatched
again under the same name. The `recover` maintenance task runs the same recovery over every v2
job due one (`recover_jobs`), so a job nobody reads is recovered too.

A job dispatched and still unclaimed for `QUEUED_REDISPATCH_AFTER` is handled by one of two
rules, chosen by `LiveJobStore.queue_lookup` (`DATASETS_JOB_QUEUE_LOOKUP`, off by default). Off,
a read, a join or `recover_jobs` claims its re-dispatch on a new submission, so its next task
takes a new name and the old task's delivery finds itself superseded. On, the job belongs to
its queue: the background queue runs one task at a time, so a healthy task can wait behind a
long build for longer than any fixed bound. Only `recover_jobs` acts on such a job, and it asks
the queue first (`TaskClient.exists`): a task still there is left alone, a task gone (delivered
and answered, or deleted) moves the job to a new submission that is dispatched, and a lookup
that fails leaves the job for the next run. A read or a join then never re-dispatches a
dispatched job, so it never pushes a waiting task to the back of its queue. `recover_jobs` then
lists the jobs waiting in a queue apart from the lapsed leases and lost creates, each list under
a separate limit, so a long queue never delays the other recoveries. The lookup needs
`cloudtasks.tasks.get` on both queues for the identity that runs `recover`, and a run whose every
lookup fails reports it (`RecoveredJobs.lookups_all_failed`).
It also owns the file jobs no publication left live: it restarts the newest failed job of a file
when `jobs.recover_retries` allows, and inserts one for a file of a live version that has no
file job or whose newest job failed with action `retry` at the attempt cap at least
`jobs.FILE_RESTART_BACKOFF` ago, then dispatches both. Route 11 queues and dispatches a file job itself only for a prepared file
whose recorded object the bucket lost.

Every v2 job's task goes to the queue `job_queue` names: a build at `background` priority to
the background queue, which dispatches one task at a time, and every other job, file and pass
jobs included, to the default queue. The api, the `recover` task and the worker all dispatch through
`dispatch_job_if_due`, so a background build's re-dispatch stays on its queue, and one that a
foreground join raised (`LiveJobStore.create_or_join`) moves to the default queue.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta

from dfo_apis.datasets.serving.operations.jobs import (
    QUEUED_REDISPATCH_AFTER,
    Job,
    JobStore,
    LiveJobStore,
)
from dfo_apis.datasets.serving.operations.store import Operation, OperationStore
from dfo_apis.datasets.serving.operations.task_client import (
    ENQUEUE_TIMEOUT_SECONDS,
    TaskClient,
    TaskQueue,
)
from dfo_apis.datasets.wire.refusals.store_errors import DatasetsStoreUnavailable

logger = logging.getLogger(__name__)

# A poll recovers an enqueue only after a create started at submission has had time to return.
ENQUEUE_RECOVERY_SECONDS = 3 * ENQUEUE_TIMEOUT_SECONDS
_RECOVERY = timedelta(seconds=ENQUEUE_RECOVERY_SECONDS)


def retry_claimable(operation: Operation) -> bool:
    """Whether `claim_dispatch_retry` can win `operation` as the store read it: a `pending` row
    with no recorded dispatch whose `updated_at` is more than `ENQUEUE_RECOVERY_SECONDS` before
    the instant the store read it (`Operation.read_at`), the store's claim rule on the same
    clock. A younger row costs its caller no claim statement."""
    return (
        operation.state == "pending"
        and operation.dispatched_at is None
        and operation.updated_at < operation.read_at - _RECOVERY
    )


def claim_and_dispatch(
    operation: Operation,
    *,
    operation_store: OperationStore,
    task_client: TaskClient,
    timeout: float = ENQUEUE_TIMEOUT_SECONDS,
) -> Operation | None:
    """Retries the lost task create of `operation` when this caller wins its retry: claims it
    (`claim_dispatch_retry`) only when the claim can win (`retry_claimable`), then creates the
    task. Returns the row the create left, or `None` when there was no retry to win or the
    store could not answer the claim, which is logged and left to the next caller."""
    if not retry_claimable(operation):
        return None
    try:
        claimed = operation_store.claim_dispatch_retry(
            operation.id, submission_count=operation.submission_count, retry_after=_RECOVERY
        )
    except DatasetsStoreUnavailable:
        logger.warning(
            "Datasets operation %r: claiming the retry of its lost task create failed; a later "
            "caller retries it",
            operation.id,
            exc_info=True,
        )
        return None
    if claimed is None:
        return None
    return dispatch_if_due(
        claimed, operation_store=operation_store, task_client=task_client, timeout=timeout
    )


def dispatch_if_due(
    operation: Operation,
    *,
    operation_store: OperationStore,
    task_client: TaskClient,
    timeout: float = ENQUEUE_TIMEOUT_SECONDS,
) -> Operation:
    """Creates the task for a `pending` row with no recorded dispatch, waiting at most
    `timeout` seconds for the create, and records it, returning the updated row. Any other row
    is returned unchanged.
    Create and record failures are logged and leave the row for the next poll.
    """
    if operation.state != "pending" or operation.dispatched_at is not None:
        return operation
    try:
        task_client.enqueue(
            operation_id=operation.id, submission_count=operation.submission_count, timeout=timeout
        )
    except Exception:
        logger.warning(
            "Datasets operation %r: task create for submission %d had an unknown outcome; "
            "left undispatched for the next poll",
            operation.id,
            operation.submission_count,
            exc_info=True,
        )
        return operation
    try:
        marked = operation_store.mark_dispatched(
            operation.id, submission_count=operation.submission_count
        )
    except DatasetsStoreUnavailable:
        # The task exists. A later poll creates it again, and Cloud Tasks deduplicates the name.
        logger.warning(
            "Datasets operation %r: task for submission %d was created but not recorded",
            operation.id,
            operation.submission_count,
            exc_info=True,
        )
        return operation
    if marked is not None:
        return marked
    # Another caller marked this submission first, or the row moved on since it was read.
    try:
        current = operation_store.get(operation.id)
    except DatasetsStoreUnavailable:
        logger.warning(
            "Datasets operation %r: task for submission %d was created; reading the row back "
            "failed",
            operation.id,
            operation.submission_count,
            exc_info=True,
        )
        return operation
    return current if current is not None else operation


def claim_and_dispatch_job(
    job: Job,
    *,
    job_store: LiveJobStore,
    task_client: TaskClient,
    timeout: float = ENQUEUE_TIMEOUT_SECONDS,
) -> Job:
    """Recovers `job` as a read or join found it: settles a lapsed lease and dispatches the
    job again when the settle leaves it queued, or dispatches the jobs waiting on it when the
    settle fails it (`dispatch_waiters`). A queued job whose create was lost, or, with
    `LiveJobStore.queue_lookup` off, that waited unclaimed `QUEUED_REDISPATCH_AFTER` since its
    dispatch, is claimed for re-dispatch (`LiveJobStore.claim_dispatch_retry`) and dispatched.
    Returns the row as it now stands, or `job` when there was nothing to recover or another
    caller won the claim. A store that cannot answer is logged and leaves the job to the next
    caller."""
    now = job.read_at
    unclaimed_after = None if job_store.queue_lookup else QUEUED_REDISPATCH_AFTER
    try:
        if job.lease_lapsed(now):
            recovered = job_store.settle_lapsed(
                job.id, attempt=job.attempt_count, new_submission=True
            )
        elif job.state == "pending" and _job_redispatch_due(
            job, now=now, unclaimed_after=unclaimed_after
        ):
            recovered = job_store.claim_dispatch_retry(
                job.id,
                submission_count=job.submission_count,
                retry_after=_RECOVERY,
                unclaimed_after=unclaimed_after,
            )
        else:
            return job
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
                waiter, job_store=job_store, task_client=task_client, timeout=timeout
            ),
        )
    return dispatch_job_if_due(
        recovered, job_store=job_store, task_client=task_client, timeout=timeout
    )


def _job_redispatch_due(job: Job, *, now: datetime, unclaimed_after: timedelta | None) -> bool:
    """The rule `LiveJobStore.claim_dispatch_retry` applies, on the row as read: a lost create,
    or, with `unclaimed_after`, a dispatch that long ago never claimed. Without it a dispatched
    job is the queue's (`recover_jobs`)."""
    if job.dispatched_at is None:
        return job.updated_at < now - _RECOVERY
    return unclaimed_after is not None and job.dispatched_at < now - unclaimed_after


def dispatch_waiters(
    job_id: str, *, job_store: JobStore, dispatch: Callable[[Job], object]
) -> None:
    """Hands each job that waits on the job `job_id` with no recorded dispatch
    (`LiveJobStore.waiters`) to `dispatch`. A failed read or dispatch is logged and leaves the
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
    for waiter in waiters:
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


def _task_queued(job: Job, *, task_client: TaskClient) -> bool | None:
    """Whether the task of `job`'s submission is still in its queue (`TaskClient.exists`), or
    `None` when the lookup failed, which is logged."""
    try:
        return task_client.exists(
            operation_id=job.id, submission_count=job.submission_count, queue=job_queue(job)
        )
    except Exception:
        logger.warning(
            "Datasets job %r: looking up the task of submission %d failed; left for the next "
            "recover run",
            job.id,
            job.submission_count,
            exc_info=True,
        )
        return None


def _redispatch(job: Job, *, job_store: LiveJobStore, task_client: TaskClient) -> Job:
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
    return dispatch_job_if_due(claimed, job_store=job_store, task_client=task_client)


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
    timeout: float = ENQUEUE_TIMEOUT_SECONDS,
) -> Job:
    """`dispatch_if_due` for a v2 job: creates the task of a queued job with no recorded
    dispatch, named by its submission, on its queue (`job_queue`), and records it. Any other
    job is returned unchanged, and a failed create or record is logged and left to the next
    caller."""
    if job.state != "pending" or job.dispatched_at is not None:
        return job
    try:
        task_client.enqueue(
            operation_id=job.id,
            submission_count=job.submission_count,
            timeout=timeout,
            queue=job_queue(job),
        )
    except Exception:
        logger.warning(
            "Datasets job %r: task create for submission %d had an unknown outcome; left "
            "undispatched for the next caller",
            job.id,
            job.submission_count,
            exc_info=True,
        )
        return job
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


# The most jobs one `recover_jobs` run recovers, and the most file jobs it restarts and inserts.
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
    inserted, each also counted as dispatched or undispatched. `queue_lookup` is the rule the
    run re-dispatched unclaimed jobs by (`LiveJobStore.queue_lookup`), and `lookups` and
    `failed_lookups` count the queue lookups it made and the ones that failed."""

    dispatched: int
    failed: int
    undispatched: int
    retried: int = 0
    inserted: int = 0
    queue_lookup: bool = False
    lookups: int = 0
    failed_lookups: int = 0

    @property
    def lookups_all_failed(self) -> bool:
        """Whether the run made lookups and every one failed, as when the identity that runs
        `recover` lacks `cloudtasks.tasks.get`."""
        return self.lookups > 0 and self.failed_lookups == self.lookups


def recover_jobs(
    *, job_store: LiveJobStore, task_client: TaskClient, limit: int = RECOVER_JOBS_BATCH
) -> RecoveredJobs:
    """Restart up to `limit` failed file jobs (`LiveJobStore.retry_failed_file_jobs`) and insert
    up to `limit` missing or replaced ones (`LiveJobStore.insert_missing_file_jobs`), and
    dispatch each.
    Then recover up to `limit` v2 jobs due a recovery (`LiveJobStore.recoverable_jobs`)
    through `claim_and_dispatch_job`, as a job read would. With `LiveJobStore.queue_lookup` on,
    that list leaves out the jobs dispatched and left unclaimed, and up to `limit` of those are
    listed apart (`LiveJobStore.unclaimed_jobs`) and each re-dispatched only when its task is
    gone from its queue (`TaskClient.exists`). A job left as it was, or another caller
    recovered first, counts in none of the job totals."""
    retried = job_store.retry_failed_file_jobs(limit=limit)
    inserted = job_store.insert_missing_file_jobs(limit=limit)
    dispatched = failed = undispatched = lookups = failed_lookups = 0
    for job in (*retried, *inserted):
        started = dispatch_job_if_due(job, job_store=job_store, task_client=task_client)
        if started.dispatched_at is not None:
            dispatched += 1
        else:
            undispatched += 1
    lookup = job_store.queue_lookup
    recovered_jobs: list[Job] = []
    for job in job_store.recoverable_jobs(retry_after=_RECOVERY, limit=limit, unclaimed=not lookup):
        recovered = claim_and_dispatch_job(job, job_store=job_store, task_client=task_client)
        if recovered is not job:
            recovered_jobs.append(recovered)
    for job in job_store.unclaimed_jobs(limit=limit) if lookup else ():
        lookups += 1
        queued = _task_queued(job, task_client=task_client)
        if queued is None:
            failed_lookups += 1
        elif not queued:
            recovered = _redispatch(job, job_store=job_store, task_client=task_client)
            if recovered is not job:
                recovered_jobs.append(recovered)
    for recovered in recovered_jobs:
        if recovered.state == "failed":
            failed += 1
        elif recovered.dispatched_at is not None:
            dispatched += 1
        else:
            undispatched += 1
    return RecoveredJobs(
        dispatched=dispatched,
        failed=failed,
        undispatched=undispatched,
        retried=len(retried),
        inserted=len(inserted),
        queue_lookup=lookup,
        lookups=lookups,
        failed_lookups=failed_lookups,
    )


__all__ = [
    "ENQUEUE_RECOVERY_SECONDS",
    "RECOVER_JOBS_BATCH",
    "RECOVER_PERIOD",
    "RecoveredJobs",
    "claim_and_dispatch",
    "claim_and_dispatch_job",
    "dispatch_if_due",
    "dispatch_job_if_due",
    "dispatch_waiters",
    "job_queue",
    "recover_jobs",
    "retry_claimable",
]
