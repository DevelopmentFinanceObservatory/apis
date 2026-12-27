"""Rollback coverage for the version 1 Dataset and Presentation doors."""

from __future__ import annotations

import pytest

from dfo_apis.datasets.doors.meta import OperationFailed, resolve_operation
from dfo_apis.datasets.models.options import MintOptions
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.serving.operations.dispatch import ENQUEUE_RECOVERY_SECONDS
from dfo_apis.datasets.serving.operations.lease import LEASE_SECONDS
from dfo_apis.datasets.serving.operations.store import LiveOperationStore
from dfo_apis.datasets.serving.operations.submit import OperationSubmitted, submit_over_budget
from dfo_apis.datasets.serving.operations.task_client import ENQUEUE_TIMEOUT_SECONDS
from dfo_apis.datasets.wire.records.versions import NullVersionRecordWriter
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.series_coverage.coverage_types import Estimate
from tests.apis.datasets._version_record_store import TEST_BASIS
from tests.apis.datasets.doors.test_operation_fencing import (
    _Clock,
    _crash_once_then_complete,
    _deliver,
    _store,
)
from tests.apis.datasets.doors.worker.test_worker_app import _client, _submit

_SETTINGS = DatasetsBuildSettings()


class _CrashingTaskClient:
    """Fails the first create the way a process dying after the commit does, then records."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, int]] = []

    def enqueue(
        self,
        *,
        operation_id: str,
        submission_count: int,
        timeout: float = ENQUEUE_TIMEOUT_SECONDS,
    ) -> None:
        self.calls.append((operation_id, submission_count))
        if len(self.calls) == 1:
            raise TimeoutError("process died before create_task returned")


def _poll(store: LiveOperationStore, operation_id: str, task_client, clock: _Clock):
    return resolve_operation(
        operation_id=operation_id,
        operation_store=store,
        task_client=task_client,
        spec_reader=None,
        snapshot_reader=None,
        now=clock,
        settings=_SETTINGS,
        enrichment_digest="digest",
        serving_basis=lambda: TEST_BASIS,
        version_writer=NullVersionRecordWriter(),
        deliver=lambda _manifest: None,
        code_index=get_index(),
    )


def test_a_crash_between_commit_and_enqueue_is_recovered_by_the_next_poll() -> None:
    clock = _Clock()
    store = _store(clock)
    task_client = _CrashingTaskClient()

    with pytest.raises(OperationSubmitted) as excinfo:
        submit_over_budget(
            subject_id="spec_abc",
            options=MintOptions(),
            estimate=Estimate(rows=10, requests=1),
            coverage_stamp="cov_1",
            operation_store=store,
            task_client=task_client,
            within_budget=False,
            async_max_rows=_SETTINGS.async_max_rows,
            async_max_requests=_SETTINGS.async_max_requests,
            members=["dcid:sv_a"],
        )
    operation_id = excinfo.value.operation.id
    crashed = store.get(operation_id)
    assert crashed is not None
    assert crashed.state == "pending"
    assert crashed.dispatched_at is None

    clock.advance(ENQUEUE_RECOVERY_SECONDS - 1)
    assert _poll(store, operation_id, task_client, clock).operation.status == "pending"
    assert task_client.calls == [(operation_id, 0)]

    clock.advance(2)
    assert _poll(store, operation_id, task_client, clock).operation.status == "pending"
    assert task_client.calls == [(operation_id, 0), (operation_id, 0)]
    recovered = store.get(operation_id)
    assert recovered is not None and recovered.dispatched_at == clock.t

    clock.advance(3_600)
    _poll(store, operation_id, task_client, clock)
    assert len(task_client.calls) == 2


_MAX_ATTEMPTS = 3


def test_a_poll_past_the_lease_of_a_crashed_delivery_leaves_the_row_to_the_next_one() -> None:
    clock = _Clock()
    store = _store(clock)
    operation_id = _submit(store)
    ran: list[int] = []
    client = _client(
        operation_store=store, run_in_thread=_crash_once_then_complete(ran), max_attempts=3
    )

    assert _deliver(client, operation_id, retry_count=0).status_code == 500
    claimed = store.get(operation_id)

    clock.advance(LEASE_SECONDS + 1)
    assert _poll(store, operation_id, None, clock).operation.status == "running"
    assert store.get(operation_id) == claimed

    retried = _deliver(client, operation_id, retry_count=1)
    assert (retried.status_code, retried.json()) == (200, {"status": "done"})
    assert ran == [1, 2]


def test_a_poll_past_the_lease_of_a_crashed_final_delivery_fails_retryable() -> None:
    clock = _Clock()
    store = _store(clock)
    operation_id = _submit(store)
    client = _client(
        operation_store=store,
        run_in_thread=_crash_once_then_complete([]),
        max_attempts=_MAX_ATTEMPTS,
    )

    assert _deliver(client, operation_id, retry_count=_MAX_ATTEMPTS - 1).status_code == 500

    clock.advance(LEASE_SECONDS)
    assert _poll(store, operation_id, None, clock).operation.status == "running"
    clock.advance(1)
    with pytest.raises(OperationFailed) as excinfo:
        _poll(store, operation_id, None, clock)
    assert (excinfo.value.refusal_code, excinfo.value.retryable) == ("internal_error", True)
