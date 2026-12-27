"""The public operation poll while a worker finishes its writes."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from dfo_apis.datasets.doors.meta import resolve_operation
from dfo_apis.datasets.doors.worker.runner import (
    RUN_DEADLINE_SECONDS,
)
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.serving.operations.store import (
    LiveOperationStore,
)
from dfo_apis.datasets.wire.records.versions import NullVersionRecordWriter
from dfo_data_tools.indexes.code_index.model.shared import get_index
from tests.apis.datasets._operation_store import FakeOperationDatasetStore
from tests.apis.datasets._version_record_store import TEST_BASIS
from tests.apis.datasets.doors.worker.test_worker_app import (
    _client,
    _complete_run,
    _run_path,
    _submit,
    _task_body,
)


def test_a_poll_past_the_work_deadline_leaves_the_run_its_lease_for_the_final_writes():
    claimed_at = datetime.now(UTC)
    now_box = {"t": claimed_at}
    operation_store = LiveOperationStore(
        store=FakeOperationDatasetStore(), now=lambda: now_box["t"]
    )
    operation_id = _submit(operation_store)
    polled: list[str] = []

    def run(*, operation, deps, operation_store, deadline, is_final_attempt) -> None:
        # The poll and the store's fenced abandon both read the clock past the deadline.
        now_box["t"] = claimed_at + timedelta(seconds=RUN_DEADLINE_SECONDS + 1)
        resource = resolve_operation(
            operation_id=operation.id,
            operation_store=operation_store,
            task_client=None,
            spec_reader=None,
            snapshot_reader=None,
            now=lambda: now_box["t"],
            settings=DatasetsBuildSettings(),
            enrichment_digest="digest",
            serving_basis=lambda: TEST_BASIS,
            version_writer=NullVersionRecordWriter(),
            deliver=lambda _manifest: None,
            code_index=get_index(),
        )
        polled.append(resource.operation.status)
        _complete_run(operation=operation, deps=deps, operation_store=operation_store)

    client = _client(operation_store=operation_store, run_in_thread=run)

    resp = client.post(
        _run_path(operation_id), json=_task_body(), headers={"Authorization": "Bearer t"}
    )

    assert polled == ["running"]
    assert (resp.status_code, resp.json()) == (200, {"status": "done"})
