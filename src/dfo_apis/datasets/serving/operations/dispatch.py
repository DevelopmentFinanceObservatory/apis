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
"""

from __future__ import annotations

import logging
from datetime import timedelta

from dfo_apis.datasets.serving.operations.store import Operation, OperationStore
from dfo_apis.datasets.serving.operations.task_client import ENQUEUE_TIMEOUT_SECONDS, TaskClient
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


__all__ = [
    "ENQUEUE_RECOVERY_SECONDS",
    "claim_and_dispatch",
    "dispatch_if_due",
    "retry_claimable",
]
