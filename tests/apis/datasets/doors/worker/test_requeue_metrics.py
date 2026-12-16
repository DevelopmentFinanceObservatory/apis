import logging
from datetime import UTC, datetime, timedelta

from tests.apis.datasets.doors.worker import test_worker_app as worker


def test_claim_clock_restarts_when_a_sweep_yields(monkeypatch, caplog):
    monkeypatch.setenv("DFO_REQUEST_METRICS", "true")
    now = datetime.now(UTC)
    store = worker.LiveOperationStore(store=worker.FakeOperationDatasetStore(clock=lambda: now))
    operation_id = worker._submit(store)

    def run(**kwargs):
        nonlocal now
        if kwargs["operation"].submission_count == 0:
            now += timedelta(minutes=10)
            worker._requeue_run(**kwargs)
        worker._complete_run(**kwargs)

    client = worker._client(
        operation_store=store, run_in_thread=run, retry_client=worker.FakeTaskClient()
    )
    with caplog.at_level(logging.INFO):
        assert worker._deliver(client, operation_id).is_success
        now += timedelta(seconds=1)
        assert worker._deliver(client, operation_id, submission_count=1).is_success
    assert [
        record.json_fields["search"]["submission_to_claim_ms"]
        for record in caplog.records
        if record.msg == "request_metrics"
    ] == [0, 1000]
