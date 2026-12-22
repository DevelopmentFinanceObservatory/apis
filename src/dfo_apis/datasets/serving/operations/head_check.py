"""Submits the freshness check of a stored head that `GET /api/datasets/{id}` served past its
recheck window (`current.serve_stored_head`).

The check is an ordinary operation, one per spec. Its `request_identity` is the subject with the
marker `HEAD_CHECK_MARKER` and no `member_dcids`, so its id differs from an over-budget
submission, and the worker resolves the members afresh with nothing to compare them with
(`worker._check_members_unchanged`). Every check includes `HEAD_CHECK_OPTIONS`, whatever
rendering the read asked for, so the readers of every rendering share one row. Those options
name a bare parquet file in the frame layout, which the worker writes from the frame as
reshaped, with no name read. The row includes a zero estimate, which the worker replaces with
its estimate. `run_operation` serves it through `current.serve_current`, which judges the head,
confirms it or rebuilds it, and advances it by compare-and-set. The head is the spec's, so a
confirmation makes it current for every rendering it serves. A rebuild advances it to a version
that has the check's rendering, and a reader of a rendering that version lacks takes the
in-request path, which renders it from the stored frame.

`create_or_join` shares the row across readers and instances. A `done` row, a retryable failed one
and an abandoned one reset under a new `submission_count`, so its task takes a new name and a head
the last check confirmed is checked again once it passes the window once more. A new row or a reset
leaves `1 / HEAD_CHECK_HEADROOM_SHARE` of `operation_backlog_max` free, so checks never fill the
backlog that callers waiting on an export need.

Every read records or joins the row in the request (the `head_check` phase). The read the store
reports as the row's writer (`OperationStore.create_or_join`), since its transaction inserted or
reset the row, hands its task create to the surface's `TaskCreatePool`
(`operations.task_create_pool`), which creates it on a pool thread waiting at most
`HEAD_CHECK_ENQUEUE_TIMEOUT_SECONDS` while the read builds the rest of its answer. The door joins
the create before its response leaves (`task_create_pool.joining_creates`, the `head_check_join`
phase), at most until that deadline, so the create runs while the request has the instance's
CPU. A read outside such a door creates the task in the request. A create that fails, times out,
outlives the join, is refused by a full pool, or never runs leaves the row undispatched. A later
read, or a poll of the check's id (`doors.meta`), retries the create once the row has waited
`ENQUEUE_RECOVERY_SECONDS`, after claiming that retry in the store (`claim_dispatch_retry`), so
one read or poll per recovery interval retries it across instances, and during an outage each
spec costs one short create per interval.

The freshness a read states is a function of the row it last saw and the database's clock in
the statement that read it (`head_check_state`, `Operation.read_at`), the clock that stamped
the row, so every read of one row at one instant states the same, in any request or instance,
whatever its process clock. A check whose task is created, or whose submission is younger than
`ENQUEUE_RECOVERY_SECONDS`, the time its create is given, states `pending`; one whose task is
still not created past that time states `stale`, and so does a read that could record no check.
A create that failed fast or that a full pool refused therefore states `pending` until its
submission is `ENQUEUE_RECOVERY_SECONDS` old, as the poll's recovery treats the row, then `stale`
until a retry creates the task.

A check that failed for good (a deterministic refusal, `over_ceiling` for one) stays `failed`
until retention deletes it, so the read sends the call to the work executor, which judges the
head in the request and answers the refusal.
A read past the window restarts a check that ended, or was abandoned, no sooner than a recheck
window after its last start (`reset_spacing`), so one that keeps failing is queued once a window
and its reads answer `stale` until then. A rebuild queued for a dataset with no servable head
keeps no such spacing, since nothing else answers its caller.
A full backlog or a store error logs and answers `stale`, a full pool logs, and a failed task
create logs on the pool thread. None of them fails the read.

An analysis root under `latest: "stored"` judges the head by the same rules
(`current.stored_head_version`), and a dataset with no servable head queues this same operation
as its rebuild (`head_check_operation`), whose id the 202 names. That rebuild creates its task
in the request, so the 202 names the row as the create left it.
"""

from __future__ import annotations

import functools
import logging
from datetime import datetime, timedelta
from typing import Literal

from dfo_apis.datasets.runtime.timings import phase
from dfo_apis.datasets.serving.operations.dispatch import (
    ENQUEUE_RECOVERY_SECONDS,
    dispatch_if_due,
    retry_claimable,
)
from dfo_apis.datasets.serving.operations.store import (
    Operation,
    OperationBacklogFull,
    OperationStore,
)
from dfo_apis.datasets.serving.operations.task_client import TaskClient
from dfo_apis.datasets.serving.operations.task_create_pool import (
    TaskCreates,
    offered_creates,
)
from dfo_apis.datasets.versions.manifests.origin import catalogue_build_id
from dfo_apis.datasets.wire.models.mint import MintOptions
from dfo_apis.datasets.wire.refusals.store_errors import DatasetsStoreUnavailable
from dfo_data_tools.indexes.series_coverage.coverage_types import Estimate

logger = logging.getLogger(__name__)

# What `x-dfo-freshness` states about a served head. `current`: confirmed inside the recheck
# window. `pending`: past it, and its check is running, or pending with its task created or its
# submission younger than `ENQUEUE_RECOVERY_SECONDS`. `stale`: past it, and no check could be
# recorded, its task is still not created that long after submission, or its last run failed and the
# next is not due.
type HeadFreshness = Literal["current", "pending", "stale"]

# What a read learns of its head's check: the freshness it states, or `failed` for a check that
# failed for good, whose read is judged in the request.
type HeadCheckState = Literal["pending", "stale", "failed"]

# The `request_identity` key that marks an operation as a head check.
HEAD_CHECK_MARKER = "head_check"

# The rendering every head check includes, a bare parquet file in the frame layout written from
# the frame as reshaped with no name read. It is the cheapest file a rebuild can leave on the head.
HEAD_CHECK_OPTIONS = MintOptions(format="parquet", bundle=False, layout="frame")

# A new head check leaves `1 / HEAD_CHECK_HEADROOM_SHARE` of `operation_backlog_max` free, which
# is half of it.
HEAD_CHECK_HEADROOM_SHARE = 2

# The longest a check's task create waits, on a pool thread for a read past the window, whose
# door joins it as long at most, and in the request for a queued rebuild. A Cloud Tasks create
# answers in well under a second when the service is healthy, and a create that times out is
# retried after `ENQUEUE_RECOVERY_SECONDS` under the same task name, so a longer wait buys
# nothing.
HEAD_CHECK_ENQUEUE_TIMEOUT_SECONDS = 1.0

_ZERO_ESTIMATE = Estimate(rows=0, requests=0)
_RECOVERY = timedelta(seconds=ENQUEUE_RECOVERY_SECONDS)


def head_check_identity(subject_id: str) -> dict[str, object]:
    """The `request_identity` of `subject_id`'s head check."""
    return {"subject_id": subject_id, HEAD_CHECK_MARKER: True}


def submit_head_check(
    *,
    subject_id: str,
    coverage_stamp: str,
    operation_store: OperationStore,
    task_client: TaskClient,
    backlog_max: int,
    task_creates: TaskCreates,
    reset_spacing: timedelta,
) -> HeadCheckState:
    """Record or join the head check of `subject_id`, hand its task create to `task_creates`
    when this read wrote the row or claimed the retry of a lost create, and return what the
    served head states: the row's `head_check_state`, or `stale` when no check could be
    recorded."""
    try:
        state, _operation = request_head_check(
            subject_id=subject_id,
            coverage_stamp=coverage_stamp,
            operation_store=operation_store,
            task_client=task_client,
            backlog_max=backlog_max,
            task_creates=task_creates,
            reset_spacing=reset_spacing,
        )
    except OperationBacklogFull as exc:
        logger.warning(
            "Datasets head check for %r not submitted: %s; serving the head as stale",
            subject_id,
            exc,
        )
        return "stale"
    except DatasetsStoreUnavailable:
        logger.warning(
            "Datasets head check for %r failed to submit; serving the head as stale",
            subject_id,
            exc_info=True,
        )
        return "stale"
    return state


def request_head_check(
    *,
    subject_id: str,
    coverage_stamp: str,
    operation_store: OperationStore,
    task_client: TaskClient,
    backlog_max: int,
    task_creates: TaskCreates,
    reset_spacing: timedelta,
) -> tuple[HeadCheckState, Operation]:
    """The state a read past the recheck window states for `subject_id`'s head and the check's row
    as the read last saw it, judged on the store's clock when it read the row. The row is recorded
    or joined in the request (the `head_check` phase), and its task create, when this read is due to
    make it, is handed to `task_creates` and recorded for the door to join
    (`task_create_pool.offered_creates`), so the create runs beside the rest of the read. The read
    states the row as it recorded it (`head_check_state`), whatever the create does after. With no
    door to join it, or once the door's join has started, the read creates the task itself and
    states the row the create left.

    Raises:
        OperationBacklogFull: The backlog does not leave any room for a new row.
        DatasetsStoreUnavailable: The store failed.
    """
    with phase("head_check"):
        operation, due = _record(
            subject_id=subject_id,
            coverage_stamp=coverage_stamp,
            operation_store=operation_store,
            backlog_max=backlog_max,
            reset_spacing=reset_spacing,
        )
    if not due:
        return head_check_state(operation, operation.read_at), operation
    create = functools.partial(
        dispatch_if_due,
        operation,
        operation_store=operation_store,
        task_client=task_client,
        timeout=HEAD_CHECK_ENQUEUE_TIMEOUT_SECONDS,
    )
    offered = offered_creates()
    if offered is None or offered.closed:
        # No door joins a handed-off create, so the read creates it, as `InlineTaskCreates`.
        with phase("head_check"):
            dispatched = create()
        return head_check_state(dispatched, dispatched.read_at), dispatched
    with phase("head_check"):
        future = task_creates.offer(create)
    if future is None:
        logger.warning(
            "Datasets head check for %r recorded but its task create was not queued; a later "
            "read retries it",
            subject_id,
        )
    elif not offered.add(future, timeout=HEAD_CHECK_ENQUEUE_TIMEOUT_SECONDS):
        logger.info(
            "Datasets head check for %r: its task create was queued after the door's join "
            "started; a later read retries it if it stalls",
            subject_id,
        )
    return head_check_state(operation, operation.read_at), operation


def head_check_operation(
    *,
    subject_id: str,
    coverage_stamp: str,
    operation_store: OperationStore,
    task_client: TaskClient,
    backlog_max: int,
) -> Operation:
    """The head check row of `subject_id`, recorded or joined as `request_head_check` records
    it, with its task created in the request when this read wrote the row or claimed the retry
    of a lost create. An analysis root under `latest: "stored"` whose dataset has no servable
    head queues its rebuild here, since the worker's `serve_current` rebuilds a head it cannot
    confirm, and the 202 names the row as it stands after the create.

    Raises:
        OperationBacklogFull: The backlog does not leave any room for a new row.
        DatasetsStoreUnavailable: The store failed.
    """
    with phase("head_check"):
        operation, due = _record(
            subject_id=subject_id,
            coverage_stamp=coverage_stamp,
            operation_store=operation_store,
            backlog_max=backlog_max,
        )
        if not due:
            return operation
        return dispatch_if_due(
            operation,
            operation_store=operation_store,
            task_client=task_client,
            timeout=HEAD_CHECK_ENQUEUE_TIMEOUT_SECONDS,
        )


def _record(
    *,
    subject_id: str,
    coverage_stamp: str,
    operation_store: OperationStore,
    backlog_max: int,
    reset_spacing: timedelta | None = None,
) -> tuple[Operation, bool]:
    """The head check row of `subject_id`, recorded or joined, and whether this read is due to
    create its task: this read inserted or reset the row, by the store's word
    (`create_or_join`), or found it `pending` with no recorded dispatch and claimed the retry of
    its lost create. With `reset_spacing` a row that ended restarts no sooner than that after its
    last start (`create_or_join`). A claim the store cannot answer is logged and leaves the row as read, so
    the read answers from it."""
    operation, wrote = operation_store.create_or_join(
        request_identity=head_check_identity(subject_id),
        options=HEAD_CHECK_OPTIONS.model_dump(mode="json"),
        coverage_stamp=coverage_stamp,
        origin_catalogue_build_id=catalogue_build_id(),
        estimate=_ZERO_ESTIMATE,
        headroom=backlog_max // HEAD_CHECK_HEADROOM_SHARE,
        reset_spacing=reset_spacing,
    )
    if wrote:
        return operation, True
    if not retry_claimable(operation):
        return operation, False
    try:
        claimed = operation_store.claim_dispatch_retry(
            operation.id, submission_count=operation.submission_count, retry_after=_RECOVERY
        )
    except DatasetsStoreUnavailable:
        logger.warning(
            "Datasets head check %r: claiming the retry of its lost task create failed; a later "
            "read retries it",
            operation.id,
            exc_info=True,
        )
        return operation, False
    if claimed is None:
        return operation, False
    return claimed, True


def head_check_state(operation: Operation, now: datetime) -> HeadCheckState:
    """What a read at `now` states of a head check row: `failed` for a check that failed
    for good. `stale` for one whose failure may pass and whose next start is not due, and for one
    pending with no task created whose submission is more than
    `ENQUEUE_RECOVERY_SECONDS` old, the instant its first retry becomes claimable; `pending`
    for one running, done since the head was read, pending with its task created, or pending
    with a submission younger than that, whose create may still be running. `now` is the
    clock that stamped `submitted_at`, the database's on a live store, read in the statement
    that read the row (`Operation.read_at`), so no process clock, early read or lock wait
    moves the boundary."""
    if operation.state == "failed":
        return "stale" if operation.retryable else "failed"
    if (
        operation.state == "pending"
        and operation.dispatched_at is None
        and operation.submitted_at < now - _RECOVERY
    ):
        return "stale"
    return "pending"


__all__ = [
    "HEAD_CHECK_ENQUEUE_TIMEOUT_SECONDS",
    "HEAD_CHECK_HEADROOM_SHARE",
    "HEAD_CHECK_MARKER",
    "HEAD_CHECK_OPTIONS",
    "HeadCheckState",
    "HeadFreshness",
    "head_check_identity",
    "head_check_operation",
    "head_check_state",
    "request_head_check",
    "submit_head_check",
]
