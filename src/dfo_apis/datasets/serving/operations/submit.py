"""Submits over-budget mint and definition requests as async operations.

`request_identity` contains the resolved `subject_id`, so either door reuses the same operation
for identical identity, origin catalogue build, and rendering. The build is the one bound to the
submitting request. Options stay on the row. Their rendering key sets the id. Different
renderings get separate operations and isolate rendering-specific failures such as
`excel_limit`. The coverage stamp the estimate ran against is stored for lineage and stays out
of the id, so a new graph release never orphans a done operation.

`request_identity` also has `member_dcids`, the statistical variables the submitting door resolved. The
members are part of the operation id: two submissions share an operation only when their doors
resolved the same members, and a failure recorded for one member set is never returned to a
submission that resolved another. The worker resolves the members again and fails the operation
when they differ from `member_dcids`, so a row never records one member set and mints another.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta
from typing import cast

from dfo_apis.datasets.admission.admission import refuse_async_over_ceiling
from dfo_apis.datasets.admission.background_admission import admission_headroom
from dfo_apis.datasets.runtime.timings import phase
from dfo_apis.datasets.serving.operations.dispatch import claim_and_dispatch, dispatch_if_due
from dfo_apis.datasets.serving.operations.store import Operation, OperationStore
from dfo_apis.datasets.serving.operations.task_client import TaskClient
from dfo_apis.datasets.versions.manifests.origin import catalogue_build_id
from dfo_apis.datasets.wire.models.mint import MintOptions
from dfo_apis.datasets.wire.schema import OperationEnvelope, OperationResource
from dfo_data_tools.indexes.series_coverage.coverage_types import Estimate

# The shortest poll interval an operation advertises, and the refresh door's fixed retry interval.
OPERATION_SUBMIT_RETRY_AFTER_MS = 1_500

# The longest poll interval an operation advertises.
OPERATION_POLL_MAX_MS = 8_000


class OperationSubmitted(Exception):
    """Signals a successful 202 submission after recording the operation and creating its task
    when the submission records no dispatch. `operation` is the row as recorded, before the
    task create.

    Mint and definition doors render the envelope outside RFC 9457 error handling.
    """

    def __init__(self, *, operation: Operation) -> None:
        self.operation = operation
        super().__init__(f"operation {operation.id!r} submitted for async execution")


def submit_over_budget(
    *,
    subject_id: str,
    options: MintOptions,
    estimate: Estimate,
    coverage_stamp: str,
    operation_store: OperationStore,
    task_client: TaskClient,
    within_budget: bool,
    async_max_rows: int,
    async_max_requests: int,
    members: Sequence[str],
    reset_spacing: timedelta | None = None,
) -> None:
    """Returns when the caller's sync-budget decision allows inline work.

    `members` are the `StatVar` refs a door resolved, `dcid:`-prefixed or bare. The operation
    stores them as `member_dcids`. A done operation restarts (`OperationStore.create_or_get`),
    so the row the submission records reads pending or running, or failed for a deterministic
    failure. `OperationSubmitted` includes that row. The task create can run the operation to
    completion before it returns, so the row `dispatch_if_due` returns may read done, and the
    202 never reads it. With `reset_spacing` a row that ended or was abandoned is joined as it
    stands until that long after its last start (`OperationStore.create_or_join`), so work that
    keeps killing the worker is not queued again by every caller.

    Otherwise, async row or request limits raise `OverCeilingError` before a row or task exists.
    `OperationBacklogFull` also propagates, and for a background mint
    (`dfo_apis.datasets.admission.background_admission`) a new operation must leave one backlog place free. The
    function records or reuses the operation, creates its task when the submission records no
    dispatch, and raises `OperationSubmitted` for a 202 response.

    The create follows the committed store transaction and is made by the submission that wrote
    the row (`OperationStore.create_or_join`). A create that fails or times out leaves the
    dispatch unrecorded, and the poll or submission that claims the retry once the enqueue
    recovery window has passed (`claim_and_dispatch`) creates the task again under the same
    name.
    """
    if within_budget:
        return
    refuse_async_over_ceiling(
        estimate, async_max_rows=async_max_rows, async_max_requests=async_max_requests
    )
    with phase("operation"):
        accepted, wrote = operation_store.create_or_join(
            request_identity=_request_identity(subject_id, members),
            options=options.model_dump(mode="json"),
            coverage_stamp=coverage_stamp,
            origin_catalogue_build_id=catalogue_build_id(),
            estimate=estimate,
            headroom=admission_headroom(),
            reset_spacing=reset_spacing,
        )
    with phase("dispatch"):
        # The submission that wrote the row creates its task. A row another submission wrote is
        # that submission's to create, until its create has waited out the recovery interval.
        if wrote:
            dispatch_if_due(accepted, operation_store=operation_store, task_client=task_client)
        else:
            claim_and_dispatch(accepted, operation_store=operation_store, task_client=task_client)
    raise OperationSubmitted(operation=accepted)


_STAT_VAR_REF_PREFIX = "dcid:"


def _request_identity(subject_id: str, members: Sequence[str]) -> dict[str, object]:
    """The operation's identity: the subject and its resolved members as sorted bare dcids, so
    the id is independent of resolution order."""
    return {"subject_id": subject_id, "member_dcids": list(member_dcids(members))}


def member_dcids(members: Sequence[str]) -> tuple[str, ...]:
    """`members`, `StatVar` refs `dcid:`-prefixed or bare, as sorted distinct bare dcids, the form
    `member_dcids` stores them in."""
    return tuple(sorted({ref.removeprefix(_STAT_VAR_REF_PREFIX) for ref in members}))


def request_identity_subject_id(request_identity: Mapping[str, object]) -> str:
    """Returns the stored `subject_id`.

    Raises `KeyError` if the identity has another shape.
    """
    return str(request_identity["subject_id"])


def request_identity_member_dcids(request_identity: Mapping[str, object]) -> tuple[str, ...] | None:
    """Returns the stored `member_dcids`, or `None` for an operation recorded without them."""
    member_dcids = request_identity.get("member_dcids")
    if member_dcids is None:
        return None
    return tuple(str(dcid) for dcid in cast("Sequence[object]", member_dcids))


def poll_interval_ms(operation: Operation, *, now: datetime) -> int:
    """The milliseconds a caller waits before polling `operation` again. That is a quarter of the
    time since its current submission (`submitted_at`), bounded between
    `OPERATION_SUBMIT_RETRY_AFTER_MS` and `OPERATION_POLL_MAX_MS`. A repeat submission that
    joins a long build gets the slow value, a resubmission that restarts a failed build starts
    at the floor, and a waiting browser backs off as the build runs. A failed operation
    answers its next poll at once, so it gets the shortest interval.
    """
    if operation.state == "failed":
        return OPERATION_SUBMIT_RETRY_AFTER_MS
    age_ms = (now - operation.submitted_at) // timedelta(milliseconds=1)
    return min(OPERATION_POLL_MAX_MS, max(OPERATION_SUBMIT_RETRY_AFTER_MS, age_ms // 4))


def retry_after_headers(envelope: OperationEnvelope) -> dict[str, str]:
    """The `Retry-After` header for `envelope`: its `retry_after_ms` in whole seconds, rounded
    up. A done envelope has no `retry_after_ms` and does not get any header."""
    if envelope.retry_after_ms is None:
        return {}
    return {"Retry-After": str(math.ceil(envelope.retry_after_ms / 1000))}


def operation_submitted_resource(submitted: OperationSubmitted) -> OperationResource:
    """Builds the 202 resource from the operation state the submission recorded, which may be a
    running or failed row it joined, paced from the row's age on the store's clock when the
    store read it (`Operation.read_at`). Progress stays unset in the submit response and
    appears on polls.
    """
    operation = submitted.operation
    return OperationResource(
        operation=OperationEnvelope(
            operation_id=operation.id,
            status=operation.state,
            poll=f"/api/datasets/operations/{operation.id}",
            retry_after_ms=poll_interval_ms(operation, now=operation.read_at),
        )
    )


__all__ = [
    "OPERATION_POLL_MAX_MS",
    "OPERATION_SUBMIT_RETRY_AFTER_MS",
    "OperationSubmitted",
    "member_dcids",
    "operation_submitted_resource",
    "poll_interval_ms",
    "request_identity_member_dcids",
    "request_identity_subject_id",
    "retry_after_headers",
    "submit_over_budget",
]
