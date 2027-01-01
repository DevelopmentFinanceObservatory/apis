"""Creates the Cloud Tasks task of a queued v2 job, and recovers jobs whose task or worker was lost.

The job row commits before its task is created, so no database lock spans the Cloud Tasks call, and
the task name makes a repeated create harmless. A job read or join never re-dispatches a dispatched
job, so a waiting task is not pushed to the back of its queue; only `recover_jobs` does, after
asking the queue whether the task is still there. That needs `cloudtasks.tasks.get` on both queues.
Fixed call counts bound a run, and no recovery class or queue starves another.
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

# Successes do not reset the count, so a queue that fails some calls costs a run only this many.
QUEUE_FAILURES_MAX = 3

# A full class of calls each just inside the timeout would run for many times `RECOVER_PERIOD`.
SLOW_CALL_SECONDS = 1.0

WAITERS_PER_RECOVERY = 10


@dataclass
class QueueCalls:
    """The queues one recovery still calls."""

    stopped: set[TaskQueue] = field(default_factory=set)
    _failures: Counter[TaskQueue] = field(default_factory=Counter)

    def open(self, queue: TaskQueue) -> bool:
        return queue not in self.stopped

    def stop(self, queue: TaskQueue) -> None:
        self.stopped.add(queue)

    def answered(self, queue: TaskQueue, *, seconds: float) -> None:
        self._count(queue, failed=seconds > SLOW_CALL_SECONDS)

    def failed(self, queue: TaskQueue, *, timed_out: bool) -> None:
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
    """Recover `job` as a read or join found it, when due. With `waiters` at one it makes at most
    one Cloud Tasks call. Returns the row as it now stands, or `job` when there was nothing to
    recover, another caller won or the store could not answer.
    """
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
    """Whether `job` is due a recovery that asks no queue. Its create-lost rule must match
    `LiveJobStore.claim_dispatch_retry`.
    """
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
    """A job whose lookup could not be recorded stays ahead of the others for the next run."""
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
    """File and pass jobs are `background` priority too, and use the default queue so that they
    never wait behind a long build.
    """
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
    """Create and record the task of a queued job with no recorded dispatch. A failed create or
    record is left to the next caller.
    """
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


RECOVER_JOBS_BATCH = 100

# Must match dfo-infra's schedule for the `recover` task.
RECOVER_PERIOD = timedelta(minutes=5)


@dataclass(frozen=True)
class RecoveredJobs:
    """What a `recover_jobs` run did."""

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
        """Usually the identity that runs `recover` lacks `cloudtasks.tasks.get`."""
        return self.denied_lookups > 0

    @property
    def lookups_unavailable(self) -> bool:
        """Whether the queues could answer none of the lookups. A single lookup that timed out does
        not count, as a timeout stops its queue and the next run asks again.
        """
        return (
            self.lookups > 0
            and self.failed_lookups == self.lookups
            and (self.lookups > 1 or self.timed_out_lookups == 0)
        )


def _by_queue(
    list_jobs: Callable[[TaskQueue], list[Job]], *, listing: str
) -> tuple[list[Job], list[str]]:
    """The jobs of each queue taken in turn, so neither backlog delays the other, and the listings
    that failed.
    """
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
    """Recover lapsed or lost jobs, then jobs left unclaimed, then file jobs.

    Each class has a fresh `QueueCalls`. A stopped queue stops Cloud Tasks calls only, so a lapsed
    lease on it is still settled. Two runs may overlap: one caller wins each claim, and tasks are
    named by submission.
    """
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
