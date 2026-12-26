"""Version 1 submission responses and poll intervals."""

from __future__ import annotations

import math

from dfo_apis.datasets.serving.operations.submit import OperationSubmitted, poll_interval_ms
from dfo_apis.datasets.wire.schema import OperationEnvelope, OperationResource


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
