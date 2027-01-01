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
join run on the job they found when it is due (`recovery_due`). A `running` job whose lease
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

Every Cloud Tasks call a recovery makes waits at most what is left of its caller's budget
(`CallBudget`): a read's `timeout`, or `RECOVER_JOBS_BUDGET` for a `recover` run, and makes one
attempt (`task_client.LiveTaskClient`). Once less than `RECOVER_CALL_FLOOR_SECONDS` is left the
caller stops starting calls. A queue whose call timed out (`TaskCallTimedOut`) gets no further
call from that budget.

`recover_jobs` works through three recovery classes in order of need under one overall budget
(`RECOVER_JOBS_BUDGET`): lapsed leases and lost creates, then the jobs waiting in a queue, then
the file jobs no publication left live, each list under its own limit. Each class owns a share
of the budget that the classes before it cannot spend (`RECOVER_LOOKUPS_SHARE`,
`RECOVER_FILE_JOBS_SHARE`, and the rest for the first), and the time a class leaves passes to
the classes after it, so a backlog of failing creates never starves the lookups and a long
queue never starves the file jobs. The first two classes list each queue apart and take their
jobs in turn. Within a class, a queue whose create or lookup times out gets no further Cloud
Tasks call, as a queue that denies a lookup gets none for the rest of the run, so a failing
queue never spends the time or the listing the healthy one needs. A trip stops Cloud Tasks
calls only: a lapsed lease on a tripped queue is still settled. Each list rotates across runs:
the store orders it by `updated_at`, which a claim, a settle and a lookup each move, so a job a
run reached and could not recover goes behind those it did not reach. The file-job class
restarts the newest failed job of a file when `jobs.recover_retries` allows, and inserts one
for a file of a live version that has no file job or whose newest job failed with action
`retry` at the attempt cap at least `jobs.FILE_RESTART_BACKOFF` ago, then dispatches both. A
class that comes within `RECOVER_CALL_FLOOR_SECONDS` of its share's end stops starting calls,
and the run reports itself cut short (`RecoveredJobs.cut_short`). What it left is due again at
the next run.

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
from datetime import timedelta
from itertools import zip_longest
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
    grants each call at most `ENQUEUE_TIMEOUT_SECONDS` of what is left beyond `reserved`
    seconds, and nothing once less than the floor is left: `RECOVER_CALL_FLOOR_SECONDS`, or the
    budget less the reserve when that is shorter. A usable budget under one second therefore
    makes its first call, with all of itself as the timeout, and none after it. `spent` says a
    call was refused for want of time.

    A queue whose call timed out (`TaskCallTimedOut`) or refused a lookup is `trip`ped: the
    budget grants no further call on it, so a slow queue cannot spend the time the other
    queue's calls need. `share` gives a later part of the same run its own reserve, `spent`
    flag and tripped queues on the same deadline."""

    def __init__(
        self,
        seconds: float,
        *,
        reserved: float = 0.0,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._monotonic = monotonic
        self._deadline = monotonic() + seconds
        self._seconds = seconds
        self._reserved = reserved
        self.spent = False
        self.tripped: set[TaskQueue] = set()

    def share(self, *, reserved: float) -> CallBudget:
        """A budget on this one's deadline that leaves `reserved` seconds to the calls after
        it, with nothing spent and no queue tripped."""
        part = CallBudget(self._seconds, reserved=reserved, monotonic=self._monotonic)
        part._deadline = self._deadline
        return part

    def trip(self, queue: TaskQueue) -> None:
        """Grants no further call on `queue`."""
        self.tripped.add(queue)

    def call_timeout(self, queue: TaskQueue | None = None) -> float | None:
        """The timeout for the next call, on `queue` when one is named, or `None` once the
        budget counts as spent or `queue` was tripped. Only a refusal for want of time sets
        `spent`."""
        if queue in self.tripped:
            return None
        usable = self._seconds - self._reserved
        floor = min(RECOVER_CALL_FLOOR_SECONDS, usable)
        left = self._deadline - self._monotonic() - self._reserved
        if left <= 0 or left < floor:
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
    """Recovers `job` as a read or join found it, when it is due (`recovery_due`): settles a
    lapsed lease and dispatches the job again when the settle leaves it queued, or dispatches
    the jobs waiting on it when the settle fails it (`dispatch_waiters`). A queued job whose
    create was lost is claimed for re-dispatch (`LiveJobStore.claim_dispatch_retry`) and
    dispatched under the same name. A job with a recorded dispatch is its queue's
    (`recover_jobs`). Every Cloud Tasks call waits at most what is left of `budget`, by default
    `timeout` seconds for the whole recovery, and none starts once it is spent or on a queue
    whose create timed out (`CallBudget`). Returns the row as it now stands, or `job` when there
    was nothing to recover or another caller won the claim. A store that cannot answer is
    logged and leaves the job to the next caller."""
    if budget is None:
        budget = CallBudget(timeout)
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
            dispatch=lambda waiter: _dispatch_within(
                waiter, job_store=job_store, task_client=task_client, budget=budget
            ),
        )
    return _dispatch_within(recovered, job_store=job_store, task_client=task_client, budget=budget)


def recovery_due(job: Job) -> bool:
    """Whether `job`, as the store read it (`Job.read_at`), is due a recovery that asks no
    queue: a `running` job whose lease lapsed, or a queued job with no recorded dispatch updated
    more than `ENQUEUE_RECOVERY_SECONDS` ago, whose create was lost. The second is the rule
    `LiveJobStore.claim_dispatch_retry` applies without `unclaimed_after`."""
    now = job.read_at
    return job.lease_lapsed(now) or (
        job.state == "pending" and job.dispatched_at is None and job.updated_at < now - _RECOVERY
    )


def _dispatch_within(
    job: Job, *, job_store: LiveJobStore, task_client: TaskClient, budget: CallBudget
) -> Job:
    """`dispatch_job_if_due` with what is left of `budget` as the timeout. A job whose queue
    the budget tripped, or a budget spent, leaves the job undispatched, a lost create for a
    later caller. A create that times out trips its queue."""
    if (timeout := budget.call_timeout(job_queue(job))) is None:
        return job
    return dispatch_job_if_due(
        job, job_store=job_store, task_client=task_client, timeout=timeout, on_timeout=budget.trip
    )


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


type _Lookup = Literal["queued", "gone", "denied", "timed_out", "failed"]


def _look_up_task(job: Job, *, task_client: TaskClient, timeout: float) -> _Lookup:
    """Whether the task of `job`'s submission is still in its queue (`TaskClient.exists`):
    `queued` or `gone`, else `denied` when the queue refused the lookup (`TaskLookupDenied`),
    `timed_out` when the lookup ran past `timeout` (`TaskCallTimedOut`) and `failed` when the
    queue could not answer otherwise. Every failure is logged."""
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
    except TaskCallTimedOut:
        logger.warning(
            "Datasets job %r: looking up the task of submission %d timed out; its queue is "
            "asked nothing more in this recover run",
            job.id,
            job.submission_count,
            exc_info=True,
        )
        return "timed_out"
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
    job: Job, *, job_store: LiveJobStore, task_client: TaskClient, budget: CallBudget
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
    return _dispatch_within(claimed, job_store=job_store, task_client=task_client, budget=budget)


def _recover_unclaimed(
    job: Job, *, job_store: LiveJobStore, task_client: TaskClient, budget: CallBudget
) -> tuple[Job, _Lookup | None]:
    """Looks up the task of a job left unclaimed and re-dispatches the job when the task is
    gone (`_redispatch`). Returns the row as it now stands and the lookup's outcome, or `None`
    when the budget allowed no lookup."""
    if (timeout := budget.call_timeout(job_queue(job))) is None:
        return job, None
    outcome = _look_up_task(job, task_client=task_client, timeout=timeout)
    # A budget with no call left leaves the job on its submission, for the next run to ask
    # again, so no claim moves it to a submission the run cannot dispatch.
    if outcome != "gone" or budget.call_timeout(job_queue(job)) is None:
        return job, outcome
    return _redispatch(job, job_store=job_store, task_client=task_client, budget=budget), outcome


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
    timeout: float = ENQUEUE_TIMEOUT_SECONDS,
    on_timeout: Callable[[TaskQueue], object] | None = None,
    delay_seconds: int = 0,
) -> Job:
    """`dispatch_if_due` for a v2 job: creates the task of a queued job with no recorded
    dispatch, named by its submission, on its queue (`job_queue`), to run `delay_seconds`
    ahead, and records it. Any other
    job is returned unchanged, and a failed create or record is logged and left to the next
    caller. A create that runs past `timeout` (`TaskCallTimedOut`) also calls `on_timeout`
    with the job's queue."""
    if job.state != "pending" or job.dispatched_at is not None:
        return job
    try:
        task_client.enqueue(
            operation_id=job.id,
            submission_count=job.submission_count,
            timeout=timeout,
            queue=job_queue(job),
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
        if isinstance(exc, TaskCallTimedOut) and on_timeout is not None:
            on_timeout(job_queue(job))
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


# The most jobs per queue one `recover_jobs` run lists for its lapsed leases and lost creates and
# for its lookups, the most lookups it makes across both queues, and the most file jobs it
# restarts and inserts.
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

# The shares of a `recover_jobs` budget its three recovery classes own. The lapsed leases and
# lost creates own the rest, 0.4. No class spends a later class's share, and the time a class
# leaves unspent passes to the classes after it.
RECOVER_LOOKUPS_SHARE = 0.35
RECOVER_FILE_JOBS_SHARE = 0.25


@dataclass(frozen=True)
class RecoveredJobs:
    """What a `recover_jobs` run did: jobs dispatched, jobs the settle of a lapsed lease failed
    (`LiveJobStore.settle_lapsed`), and jobs whose task create failed, left queued for the next
    run. `retried` and `inserted` count the failed file jobs it restarted and the file jobs it
    inserted, each also counted as dispatched, undispatched or skipped. `skipped` counts the
    restarted or inserted file jobs it left undispatched because the budget ran out. `lookups`
    counts the queue lookups it made: `failed_lookups` those the queue could not answer, and
    `denied_lookups` those a queue refused (`TaskLookupDenied`), with the queues that refused
    in `denied_queues`. `timed_out_lookups` counts the failed lookups that ran past their
    timeout, each of which trips its queue, and `unasked` the listed jobs left unclaimed on a
    tripped queue that the run therefore did not ask about, those after the point where it
    stopped asking included. `failed_listings` names each listing the store could not answer,
    as `recoverable_jobs:<queue>` or `unclaimed_jobs:<queue>`; that queue's jobs of that class
    wait for the next run, and the other queue's are recovered. `cut_short` says the budget
    ran out before the run finished."""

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
    timed_out_lookups: int = 0
    unasked: int = 0
    failed_listings: tuple[str, ...] = ()
    cut_short: bool = False

    @property
    def lookups_denied(self) -> bool:
        """Whether a queue denied a lookup, as when the identity that runs `recover` lacks
        `cloudtasks.tasks.get` on it."""
        return self.denied_lookups > 0

    @property
    def lookups_unavailable(self) -> bool:
        """Whether the run made lookups and the queues could answer none of them, unless its
        one lookup timed out. A timeout trips its queue, so a run with jobs waiting on one queue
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
    so neither queue's backlog delays the other's jobs and a queue tripped by a failing call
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
    *,
    job_store: LiveJobStore,
    task_client: TaskClient,
    limit: int = RECOVER_JOBS_BATCH,
    budget: timedelta = RECOVER_JOBS_BUDGET,
    monotonic: Callable[[], float] = time.monotonic,
) -> RecoveredJobs:
    """Recover, within `budget` read on `monotonic`, three classes in this order: up to
    `limit` v2 jobs per queue whose lease lapsed or whose create was lost
    (`LiveJobStore.recoverable_jobs`), through `claim_and_dispatch_job` as a job read would;
    then up to `limit` jobs per queue left unclaimed (`LiveJobStore.unclaimed_jobs`, least
    recently asked first), each looked up (`TaskClient.exists`) and recorded
    (`LiveJobStore.note_lookup`), left on its submission while its task is there or the lookup
    fails, and re-dispatched on a new submission once the task is gone, with at most `limit`
    lookups a run; then up to `limit` failed file jobs restarted
    (`LiveJobStore.retry_failed_file_jobs`) and up to `limit` missing or replaced ones inserted
    (`LiveJobStore.insert_missing_file_jobs`), each dispatched.

    Each class runs on its own `CallBudget` that keeps the shares of the classes after it,
    `RECOVER_LOOKUPS_SHARE` and `RECOVER_FILE_JOBS_SHARE`, so a backlog in one class never
    starves the next, and a class passes on what it leaves unspent. The first two classes list
    each queue apart and take the queues' jobs in turn (`_by_queue`), so a backlog on one queue
    never hides the other queue's jobs. Within a class, a queue whose create or lookup times
    out (`TaskCallTimedOut`) gets no further Cloud Tasks call, and a queue that denies a lookup
    gets none for the rest of the run, so one failing queue never spends the other queue's
    time. A trip stops Cloud Tasks calls only: the first class still settles the lapsed leases
    on a tripped queue, fails those at their attempt cap and dispatches their waiters, and
    counts a job it could not dispatch as undispatched. The lookups skip a tripped queue's jobs
    and count them as `unasked`. Each task create and lookup waits at most the budget left. A
    class stops starting calls once less than `RECOVER_CALL_FLOOR_SECONDS` of its part is left,
    and the run returns with `cut_short`. A file job restarted but not dispatched is counted as
    skipped and is a lost create for the next run. A job left as it was, or another caller
    recovered first, counts in none of the job totals.

    The run's lookups fail it (`RecoveredJobs.lookups_denied`,
    `RecoveredJobs.lookups_unavailable`) when a queue denied one, or when every lookup failed,
    unless the run made a single lookup and it timed out."""
    total = budget.total_seconds()
    run = CallBudget(total, monotonic=monotonic)
    lost = run.share(reserved=total * (RECOVER_LOOKUPS_SHARE + RECOVER_FILE_JOBS_SHARE))
    dispatched = failed = undispatched = skipped = 0
    lookups = failed_lookups = timed_out_lookups = unasked = 0
    denied: list[TaskQueue] = []
    failed_listings: list[str] = []
    retried: list[Job] = []
    inserted: list[Job] = []
    parts = [lost]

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
            timed_out_lookups=timed_out_lookups,
            unasked=unasked,
            failed_listings=tuple(failed_listings),
            cut_short=any(part.spent for part in parts),
        )

    def count(job: Job) -> None:
        nonlocal dispatched, failed, undispatched
        if job.state == "failed":
            failed += 1
        elif job.dispatched_at is not None:
            dispatched += 1
        else:
            undispatched += 1

    recoverable, unlisted = _by_queue(
        lambda queue: job_store.recoverable_jobs(retry_after=_RECOVERY, limit=limit, queue=queue),
        listing="recoverable_jobs",
    )
    failed_listings.extend(unlisted)
    for job in recoverable:
        if lost.call_timeout() is None:
            break
        recovered = claim_and_dispatch_job(
            job, job_store=job_store, task_client=task_client, budget=lost
        )
        if recovered is not job:
            count(recovered)

    asking = run.share(reserved=total * RECOVER_FILE_JOBS_SHARE)
    parts.append(asking)
    unclaimed: list[Job] = []
    if asking.call_timeout() is not None:
        unclaimed, unlisted = _by_queue(
            lambda queue: job_store.unclaimed_jobs(limit=limit, queue=queue),
            listing="unclaimed_jobs",
        )
        failed_listings.extend(unlisted)

    def unasked_from(index: int) -> int:
        """The listed jobs from `index` on whose queue is tripped."""
        return sum(1 for later in unclaimed[index:] if job_queue(later) in asking.tripped)

    for index, job in enumerate(unclaimed):
        queue = job_queue(job)
        if queue in asking.tripped:
            unasked += 1
            continue
        if lookups >= limit:
            unasked += unasked_from(index)
            break
        recovered, outcome = _recover_unclaimed(
            job, job_store=job_store, task_client=task_client, budget=asking
        )
        if outcome is None:
            unasked += unasked_from(index)
            break
        lookups += 1
        match outcome:
            case "gone":
                if recovered is not job:
                    count(recovered)
            case "denied":
                denied.append(queue)
                asking.trip(queue)
            case "timed_out":
                failed_lookups += 1
                timed_out_lookups += 1
                asking.trip(queue)
                _note_lookup(job, job_store=job_store)
            case "failed":
                failed_lookups += 1
                _note_lookup(job, job_store=job_store)
            case "queued":
                _note_lookup(job, job_store=job_store)

    files = run.share(reserved=0.0)
    parts.append(files)
    if files.call_timeout() is None:
        return report()
    retried = job_store.retry_failed_file_jobs(limit=limit)
    inserted = job_store.insert_missing_file_jobs(limit=limit)
    for job in (*retried, *inserted):
        if job_queue(job) in files.tripped:
            undispatched += 1
            continue
        if files.call_timeout() is None:
            skipped += 1
            continue
        count(_dispatch_within(job, job_store=job_store, task_client=task_client, budget=files))
    return report()


__all__ = [
    "ENQUEUE_RECOVERY_SECONDS",
    "RECOVER_CALL_FLOOR_SECONDS",
    "RECOVER_FILE_JOBS_SHARE",
    "RECOVER_JOBS_BATCH",
    "RECOVER_JOBS_BUDGET",
    "RECOVER_LOOKUPS_SHARE",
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
    "recovery_due",
    "retry_claimable",
]
