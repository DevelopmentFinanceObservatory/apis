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

A job with a recorded dispatch belongs to its queue: the background queue runs one task at a
time, so a healthy task can wait behind a long build for longer than any fixed bound. Nothing
re-dispatches it on time alone. A read, a join or `recover_jobs` that finds it left unclaimed
`QUEUED_REDISPATCH_AFTER` asks the queue once (`TaskClient.exists`). A task still there, or a
lookup that fails, leaves the job as it is: a lookup writes nothing to the row, so the operation
deadline keeps counting from the dispatch. A task gone (delivered and answered, or deleted)
moves the job to a new submission that is dispatched, so the old task's delivery finds itself
superseded. A lost task is therefore recovered by the next read of its job, and by `recover`
for a job nobody reads. Each `recover` run asks about a window of the due jobs that starts
where the previous `RECOVER_PERIOD`'s window ended (`LiveJobStore.unclaimed_jobs`), so
successive runs rotate through a backlog longer than one batch whatever the lookups answered.
The lookup needs `cloudtasks.tasks.get` on both queues for every identity that reads jobs or
runs `recover`. In a `recover` run, a queue that denies a lookup (`TaskLookupDenied`) is asked
nothing more, and the run fails (`RecoveredJobs.lookups_denied`). Any other failed lookup leaves
the job for later, and fails the run when it was of a job dispatched more than
`LOOKUP_OUTAGE_AFTER` ago, or when every one of at least `LOOKUPS_UNAVAILABLE_MIN` lookups
failed (`RecoveredJobs.lookups_unavailable`).

Every Cloud Tasks call a recovery makes waits at most what is left of its caller's budget
(`CallBudget`): a read's `timeout`, or `RECOVER_JOBS_BUDGET` for a `recover` run, shared by the
lookups, the re-dispatches and the fan-out to the jobs waiting on a failed one. Once less than
`RECOVER_CALL_FLOOR_SECONDS` is left no further call starts.

`recover_jobs` works in order of need under one overall budget (`RECOVER_JOBS_BUDGET`): lapsed
leases and lost creates, then the jobs waiting in a queue, each list under its own limit so a
long queue never delays the other recoveries, then the file jobs no publication left live. It
restarts the newest failed job of a file when `jobs.recover_retries` allows, and inserts one for
a file of a live version that has no file job or whose newest job failed with action `retry` at
the attempt cap at least `jobs.FILE_RESTART_BACKOFF` ago, then dispatches both. No route writes
a file job. Once less than `RECOVER_CALL_FLOOR_SECONDS` of the budget is left the run starts no
further call and reports itself cut short (`RecoveredJobs.cut_short`); what it left is due again
at the next run.

Every v2 job's task goes to the queue `job_queue` names: a build at `background` priority to
the background queue, which dispatches one task at a time, and every other job, file and pass
jobs included, to the default queue. The api, the `recover` task and the worker all dispatch through
`dispatch_job_if_due`, so a background build's re-dispatch stays on its queue, and one that a
foreground join raised (`LiveJobStore.create_or_join`) moves to the default queue.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Literal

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
    TaskLookupDenied,
    TaskQueue,
)
from dfo_apis.datasets.wire.refusals.store_errors import DatasetsStoreUnavailable

logger = logging.getLogger(__name__)

# A poll recovers an enqueue only after a create started at submission has had time to return.
ENQUEUE_RECOVERY_SECONDS = 3 * ENQUEUE_TIMEOUT_SECONDS
_RECOVERY = timedelta(seconds=ENQUEUE_RECOVERY_SECONDS)

# Less than this left of a `CallBudget` counts as spent, so no Cloud Tasks call gets a timeout
# too short to answer in.
RECOVER_CALL_FLOOR_SECONDS = 1.0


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


class CallBudget:
    """The time a caller allows its Cloud Tasks calls, read on `monotonic`. `call_timeout`
    grants each call at most `ENQUEUE_TIMEOUT_SECONDS` of what is left, and nothing once less
    than the floor is left: `RECOVER_CALL_FLOOR_SECONDS`, or the whole budget when that is
    shorter, so a short budget still makes its first call. `spent` says a call was refused."""

    def __init__(self, seconds: float, *, monotonic: Callable[[], float] = time.monotonic) -> None:
        self._monotonic = monotonic
        self._deadline = monotonic() + seconds
        self._floor = min(RECOVER_CALL_FLOOR_SECONDS, seconds)
        self.spent = False

    def call_timeout(self) -> float | None:
        """The timeout for the next call, or `None` once the budget counts as spent."""
        left = self._deadline - self._monotonic()
        if left < self._floor:
            self.spent = True
            return None
        return min(float(ENQUEUE_TIMEOUT_SECONDS), left)


def claim_and_dispatch_job(
    job: Job,
    *,
    job_store: LiveJobStore,
    task_client: TaskClient,
    timeout: float = ENQUEUE_TIMEOUT_SECONDS,
    budget: CallBudget | None = None,
) -> Job:
    """Recovers `job` as a read or join found it: settles a lapsed lease and dispatches the
    job again when the settle leaves it queued, or dispatches the jobs waiting on it when the
    settle fails it (`dispatch_waiters`). A queued job whose create was lost is claimed for
    re-dispatch (`LiveJobStore.claim_dispatch_retry`) and dispatched under the same name. A job
    dispatched and left unclaimed `QUEUED_REDISPATCH_AFTER` has its task looked up once
    (`TaskClient.exists`), and moves to a new submission that is dispatched only when the task
    is gone; a task still queued, or a lookup that fails, leaves the row as it was. Every
    Cloud Tasks call waits at most what is left of `budget`, by default `timeout` seconds for
    the whole recovery, and none starts once it is spent (`CallBudget`). Returns the row as it
    now stands, or `job` when there was nothing to recover or another caller won the claim. A
    store that cannot answer is logged and leaves the job to the next caller."""
    if budget is None:
        budget = CallBudget(timeout)
    now = job.read_at
    try:
        if job.lease_lapsed(now):
            recovered = job_store.settle_lapsed(
                job.id, attempt=job.attempt_count, new_submission=True
            )
        elif _create_lost(job, now=now):
            recovered = job_store.claim_dispatch_retry(
                job.id, submission_count=job.submission_count, retry_after=_RECOVERY
            )
        elif _left_unclaimed(job, now=now):
            return _recover_unclaimed(
                job, job_store=job_store, task_client=task_client, budget=budget
            )[0]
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

        def dispatch_waiter(waiter: Job) -> Job:
            if (call_timeout := budget.call_timeout()) is None:
                return waiter
            return dispatch_job_if_due(
                waiter, job_store=job_store, task_client=task_client, timeout=call_timeout
            )

        dispatch_waiters(recovered.id, job_store=job_store, dispatch=dispatch_waiter)
    if (call_timeout := budget.call_timeout()) is None:
        return recovered
    return dispatch_job_if_due(
        recovered, job_store=job_store, task_client=task_client, timeout=call_timeout
    )


def _left_unclaimed(job: Job, *, now: datetime) -> bool:
    """A queued job dispatched more than `QUEUED_REDISPATCH_AFTER` before `now` that no
    delivery claimed."""
    return (
        job.state == "pending"
        and job.dispatched_at is not None
        and job.dispatched_at < now - QUEUED_REDISPATCH_AFTER
    )


def _create_lost(job: Job, *, now: datetime) -> bool:
    """The rule `LiveJobStore.claim_dispatch_retry` applies without `unclaimed_after`, on the
    row as read: a queued job with no recorded dispatch updated more than `_RECOVERY` ago."""
    return job.state == "pending" and job.dispatched_at is None and job.updated_at < now - _RECOVERY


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


type _Lookup = Literal["queued", "gone", "denied", "failed"]


def _look_up_task(job: Job, *, task_client: TaskClient, timeout: float) -> _Lookup:
    """Whether the task of `job`'s submission is still in its queue (`TaskClient.exists`):
    `queued` or `gone`, else `denied` when the queue refused the lookup (`TaskLookupDenied`)
    and `failed` when it could not answer. Both failures are logged."""
    try:
        queued = task_client.exists(
            operation_id=job.id,
            submission_count=job.submission_count,
            queue=job_queue(job),
            timeout=timeout,
        )
    except TaskLookupDenied:
        logger.error(
            "Datasets job %r: the queue denied the lookup of the task of submission %d; grant "
            "cloudtasks.tasks.get on it to the identity that runs recover",
            job.id,
            job.submission_count,
            exc_info=True,
        )
        return "denied"
    except Exception:
        logger.warning(
            "Datasets job %r: looking up the task of submission %d failed; left for the next "
            "recover run",
            job.id,
            job.submission_count,
            exc_info=True,
        )
        return "failed"
    return "queued" if queued else "gone"


def _redispatch(
    job: Job, *, job_store: LiveJobStore, task_client: TaskClient, timeout: float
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
    return dispatch_job_if_due(
        claimed, job_store=job_store, task_client=task_client, timeout=timeout
    )


def _recover_unclaimed(
    job: Job, *, job_store: LiveJobStore, task_client: TaskClient, budget: CallBudget
) -> tuple[Job, _Lookup | None]:
    """Looks up the task of a job left unclaimed and re-dispatches the job when the task is
    gone (`_redispatch`). Returns the row as it now stands and the lookup's outcome, or `None`
    when the budget allowed no lookup."""
    if (timeout := budget.call_timeout()) is None:
        return job, None
    outcome = _look_up_task(job, task_client=task_client, timeout=timeout)
    if outcome != "gone" or (timeout := budget.call_timeout()) is None:
        return job, outcome
    return _redispatch(job, job_store=job_store, task_client=task_client, timeout=timeout), outcome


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


# The most jobs one `recover_jobs` run recovers, the most it asks a queue about, and the most
# file jobs it restarts and inserts.
RECOVER_JOBS_BATCH = 100

# How often the `recover` maintenance task runs: dfo-infra's schedule for it, `*/5 * * * *`,
# behind `datasets_recover_schedule_enabled`. Route 11 asks a caller to wait this long for a
# file no live job prepares.
RECOVER_PERIOD = timedelta(minutes=5)

# The time one `recover_jobs` run may spend, well inside `RECOVER_PERIOD`, so the rest of the
# `recover` task runs and a run ends before the next one starts. Each task create and lookup
# waits at most what remains of it, and less than `RECOVER_CALL_FLOOR_SECONDS` left counts as
# spent, so no call gets a timeout too short to answer in.
RECOVER_JOBS_BUDGET = timedelta(minutes=2)

# A run whose lookups all failed, none denied, fails when it made at least this many, so one
# or two lookups lost to a timeout fail no run.
LOOKUPS_UNAVAILABLE_MIN = 5

# A failed lookup of a job dispatched longer ago than this fails the run whatever the count,
# so an outage of the queue fails runs even when few jobs wait.
LOOKUP_OUTAGE_AFTER = timedelta(hours=1)


@dataclass(frozen=True)
class RecoveredJobs:
    """What a `recover_jobs` run did: jobs dispatched, jobs the settle of a lapsed lease failed
    (`LiveJobStore.settle_lapsed`), and jobs whose task create failed, left queued for the next
    run. `retried` and `inserted` count the failed file jobs it restarted and the file jobs it
    inserted, each also counted as dispatched, undispatched or skipped. `skipped` counts the
    restarted or inserted file jobs it left undispatched because the budget ran out. `lookups`
    counts the queue lookups it made: `failed_lookups` those the queue could not answer, and
    `denied_lookups` those a queue refused (`TaskLookupDenied`), with the queues that refused
    in `denied_queues`. `outage_lookups` counts the failed lookups of jobs dispatched more than
    `LOOKUP_OUTAGE_AFTER` ago. `cut_short` says the budget ran out before the run finished."""

    dispatched: int
    failed: int
    undispatched: int
    retried: int = 0
    inserted: int = 0
    skipped: int = 0
    lookups: int = 0
    failed_lookups: int = 0
    denied_lookups: int = 0
    denied_queues: tuple[TaskQueue, ...] = ()
    outage_lookups: int = 0
    cut_short: bool = False

    @property
    def lookups_denied(self) -> bool:
        """Whether a queue denied a lookup, as when the identity that runs `recover` lacks
        `cloudtasks.tasks.get` on it."""
        return self.denied_lookups > 0

    @property
    def lookups_unavailable(self) -> bool:
        """Whether a lookup of a job dispatched more than `LOOKUP_OUTAGE_AFTER` ago failed, or
        the run made at least `LOOKUPS_UNAVAILABLE_MIN` lookups and the queues could answer none
        of them."""
        return self.outage_lookups > 0 or (
            self.lookups >= LOOKUPS_UNAVAILABLE_MIN and self.failed_lookups == self.lookups
        )


def recover_jobs(
    *,
    job_store: LiveJobStore,
    task_client: TaskClient,
    limit: int = RECOVER_JOBS_BATCH,
    budget: timedelta = RECOVER_JOBS_BUDGET,
    monotonic: Callable[[], float] = time.monotonic,
) -> RecoveredJobs:
    """Recover, within `budget` read on `monotonic`, in this order: up to `limit` v2 jobs whose
    lease lapsed or whose create was lost (`LiveJobStore.recoverable_jobs`), through
    `claim_and_dispatch_job` as a job read would; then up to `limit` jobs left unclaimed in a
    queue (`LiveJobStore.unclaimed_jobs`, rotating every `RECOVER_PERIOD`), each looked up
    (`TaskClient.exists`), left as it is while its task is there or the lookup fails, and
    re-dispatched on a new submission once the task is gone; then up to `limit` failed file
    jobs restarted (`LiveJobStore.retry_failed_file_jobs`) and up to `limit` missing or
    replaced ones inserted (`LiveJobStore.insert_missing_file_jobs`), each dispatched. A queue
    that denies a lookup is asked nothing more in the run. Each task create and lookup waits at
    most the budget left. Once less than `RECOVER_CALL_FLOOR_SECONDS` is left no further call
    starts, the run returns with `cut_short`, and a file job restarted but not dispatched is
    counted as skipped and is a lost create for the next run. A job left as it was, or another
    caller recovered first, counts in none of the job totals."""
    calls = CallBudget(budget.total_seconds(), monotonic=monotonic)
    dispatched = failed = undispatched = skipped = 0
    lookups = failed_lookups = outage_lookups = 0
    denied: list[TaskQueue] = []
    retried: list[Job] = []
    inserted: list[Job] = []

    def report() -> RecoveredJobs:
        return RecoveredJobs(
            dispatched=dispatched,
            failed=failed,
            undispatched=undispatched,
            retried=len(retried),
            inserted=len(inserted),
            skipped=skipped,
            lookups=lookups,
            failed_lookups=failed_lookups,
            denied_lookups=len(denied),
            denied_queues=tuple(denied),
            outage_lookups=outage_lookups,
            cut_short=calls.spent,
        )

    def count(job: Job) -> None:
        nonlocal dispatched, failed, undispatched
        if job.state == "failed":
            failed += 1
        elif job.dispatched_at is not None:
            dispatched += 1
        else:
            undispatched += 1

    for job in job_store.recoverable_jobs(retry_after=_RECOVERY, limit=limit):
        if calls.call_timeout() is None:
            return report()
        recovered = claim_and_dispatch_job(
            job, job_store=job_store, task_client=task_client, budget=calls
        )
        if recovered is not job:
            count(recovered)

    for job in job_store.unclaimed_jobs(limit=limit, rotation=RECOVER_PERIOD):
        if job_queue(job) in denied:
            continue
        recovered, outcome = _recover_unclaimed(
            job, job_store=job_store, task_client=task_client, budget=calls
        )
        if outcome is None:
            return report()
        lookups += 1
        match outcome:
            case "gone":
                if recovered is not job:
                    count(recovered)
            case "denied":
                denied.append(job_queue(job))
            case "failed":
                failed_lookups += 1
                assert job.dispatched_at is not None
                if job.dispatched_at < job.read_at - LOOKUP_OUTAGE_AFTER:
                    outage_lookups += 1
            case "queued":
                pass

    if calls.call_timeout() is None:
        return report()
    retried = job_store.retry_failed_file_jobs(limit=limit)
    inserted = job_store.insert_missing_file_jobs(limit=limit)
    for job in (*retried, *inserted):
        if (timeout := calls.call_timeout()) is None:
            skipped += 1
            continue
        count(
            dispatch_job_if_due(job, job_store=job_store, task_client=task_client, timeout=timeout)
        )
    return report()


__all__ = [
    "ENQUEUE_RECOVERY_SECONDS",
    "LOOKUPS_UNAVAILABLE_MIN",
    "LOOKUP_OUTAGE_AFTER",
    "RECOVER_CALL_FLOOR_SECONDS",
    "RECOVER_JOBS_BATCH",
    "RECOVER_JOBS_BUDGET",
    "RECOVER_PERIOD",
    "CallBudget",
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
