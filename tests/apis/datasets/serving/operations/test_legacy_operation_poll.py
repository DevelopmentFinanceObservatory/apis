"""Statement count of a public operation poll with no retry due."""

import pytest

from dfo_apis.datasets.serving.operations.store import LiveOperationStore
from dfo_apis.datasets.serving.operations.task_client import FakeTaskClient
from tests.apis.datasets.doors.test_meta_doors import _poll
from tests.apis.datasets.serving.operations.test_operation_store import (
    _BUILD,
    _CONFIRMED_AT,
    _ESTIMATE,
    _IDENTITY,
    _OPTIONS,
    _STAMP,
    _RecordingOperationDatasetStore,
)


@pytest.mark.parametrize("clock", ["injected", "database"])
def test_a_poll_of_a_young_pending_operation_uses_one_read(clock: str) -> None:
    recording = _RecordingOperationDatasetStore()
    store = (
        LiveOperationStore(store=recording, now=lambda: _CONFIRMED_AT)
        if clock == "injected"
        else LiveOperationStore(store=recording, backlog_max=20)
    )
    operation, _ = store.create_or_join(
        request_identity=_IDENTITY,
        options=_OPTIONS,
        coverage_stamp=_STAMP,
        origin_catalogue_build_id=_BUILD,
        estimate=_ESTIMATE,
    )
    recording.executed.clear()

    _poll(store, operation.id, FakeTaskClient(), {"t": _CONFIRMED_AT})

    assert len(recording.executed) == 1
