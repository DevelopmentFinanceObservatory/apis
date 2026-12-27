"""Tests over-budget submissions through the mint and definition doors. They return 202,
record one operation, and skip inline materialisation. The fixture StatVar estimates zero
rows and requests, so tests patch each door's imported `within_sync_budget` directly.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from dfo_apis.datasets.models.options import MintOptions
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.serving.operations.dispatch import ENQUEUE_RECOVERY_SECONDS
from dfo_apis.datasets.serving.operations.store import LiveOperationStore, compute_operation_id
from dfo_apis.datasets.serving.operations.submit import (
    OperationSubmitted,
    submit_over_budget,
)
from dfo_apis.datasets.serving.operations.task_client import ENQUEUE_TIMEOUT_SECONDS, FakeTaskClient
from dfo_apis.datasets.store_errors import DatasetsStoreUnavailable
from dfo_data_tools.indexes.series_coverage.coverage_types import Estimate
from dfo_data_tools.materialise.vocabulary.errors import OverCeilingError
from tests.apis.datasets._operation_store import (
    CutInOperationStore,
    FakeOperationDatasetStore,
    losing_the_first_create,
)

_SETTINGS = DatasetsBuildSettings()
_MEMBERS = ["dcid:sv_a"]
_MEMBER_DCIDS = ["sv_a"]


def _operation_store() -> LiveOperationStore:
    return LiveOperationStore(store=FakeOperationDatasetStore())


class _RaisingTaskClient:
    """Simulates a Cloud Tasks enqueue with an unknown outcome."""

    def __init__(self) -> None:
        self.calls = 0

    def enqueue(
        self,
        *,
        operation_id: str,
        submission_count: int,
        timeout: float = ENQUEUE_TIMEOUT_SECONDS,
    ) -> None:
        self.calls += 1
        raise RuntimeError("cloud tasks unavailable")


def _submit(
    *, operation_store, task_client, options: MintOptions, stamp: str
) -> OperationSubmitted:
    with pytest.raises(OperationSubmitted) as excinfo:
        submit_over_budget(
            subject_id="spec_abc",
            options=options,
            estimate=Estimate(rows=10, requests=1),
            coverage_stamp=stamp,
            operation_store=operation_store,
            task_client=task_client,
            within_budget=False,
            async_max_rows=_SETTINGS.async_max_rows,
            async_max_requests=_SETTINGS.async_max_requests,
            members=_MEMBERS,
        )
    return excinfo.value


def test_a_successful_enqueue_records_the_dispatch() -> None:
    operation_store = _operation_store()
    task_client = FakeTaskClient()

    submitted = _submit(
        operation_store=operation_store,
        task_client=task_client,
        options=MintOptions(),
        stamp="cov_stamp_1",
    )

    stored = operation_store.get(submitted.operation.id)
    assert stored is not None
    assert stored.dispatched_at is not None
    assert task_client.enqueued == [(stored.id, 0)]


def test_enqueue_failure_leaves_the_operation_pending_and_answers_202() -> None:
    """An enqueue error leaves the row pending with no recorded dispatch, for the poll's
    enqueue recovery."""
    operation_store = _operation_store()
    task_client = _RaisingTaskClient()

    submitted = _submit(
        operation_store=operation_store,
        task_client=task_client,
        options=MintOptions(),
        stamp="cov_stamp_1",
    )

    assert task_client.calls == 1
    assert submitted.operation.state == "pending"
    stored = operation_store.get(submitted.operation.id)
    assert stored is not None
    assert stored.state == "pending"
    assert stored.dispatched_at is None


class _ClaimedMeanwhileTaskClient:
    """Claims the task before simulating a timeout from Cloud Tasks."""

    def __init__(self, operation_store: LiveOperationStore) -> None:
        self._operation_store = operation_store

    def enqueue(
        self,
        *,
        operation_id: str,
        submission_count: int,
        timeout: float = ENQUEUE_TIMEOUT_SECONDS,
    ) -> None:
        claimed = self._operation_store.claim(
            operation_id, submission_count=submission_count, lease_seconds=60, final_delivery=False
        )
        assert claimed is not None
        raise TimeoutError("create_task deadline exceeded")


def test_enqueue_failure_never_fails_an_operation_a_worker_is_running() -> None:
    operation_store = _operation_store()

    submitted = _submit(
        operation_store=operation_store,
        task_client=_ClaimedMeanwhileTaskClient(operation_store),
        options=MintOptions(),
        stamp="cov_stamp_1",
    )

    stored = operation_store.get(submitted.operation.id)
    assert stored is not None
    assert stored.state == "running"
    assert stored.refusal_code is None


def test_resubmit_of_a_never_dispatched_pending_row_enqueues_it() -> None:
    """A pending row with no recorded dispatch gets its task, under the same name, from the
    first resubmit once its create has waited out the recovery interval, and from none
    before."""
    clock = {"t": datetime(2026, 1, 1, tzinfo=UTC)}
    operation_store = LiveOperationStore(store=FakeOperationDatasetStore(), now=lambda: clock["t"])
    options = MintOptions()
    estimate = Estimate(rows=10, requests=1)
    stamp = "cov_stamp_1"

    # Stand in for the row existing with no task ever enqueued for it, by
    # calling create_or_get directly rather than through submit_over_budget.
    operation = operation_store.create_or_get(
        request_identity={"subject_id": "spec_abc", "member_dcids": _MEMBER_DCIDS},
        options=options.model_dump(mode="json"),
        coverage_stamp=stamp,
        origin_catalogue_build_id="fake-catalogue",
        estimate=estimate,
    )
    assert operation.state == "pending"

    task_client = FakeTaskClient()
    _submit(operation_store=operation_store, task_client=task_client, options=options, stamp=stamp)
    assert task_client.enqueued == []

    clock["t"] += timedelta(seconds=ENQUEUE_RECOVERY_SECONDS + 1)
    _submit(operation_store=operation_store, task_client=task_client, options=options, stamp=stamp)
    _submit(operation_store=operation_store, task_client=task_client, options=options, stamp=stamp)

    assert task_client.enqueued == [(operation.id, 0)]


def test_resubmit_after_a_retryable_failure_resets_the_row_and_enqueues_under_a_new_name() -> None:
    """A retryable failure resets the row and increments `submission_count`.

    The new count gives the task a new name, so Cloud Tasks deduplication cannot swallow it.
    """
    operation_store = _operation_store()
    options = MintOptions()
    stamp = "cov_stamp_1"
    first = _submit(
        operation_store=operation_store, task_client=FakeTaskClient(), options=options, stamp=stamp
    )
    operation_id = first.operation.id
    operation_store.claim(operation_id, submission_count=0, lease_seconds=60, final_delivery=False)
    operation_store.fail(operation_id, attempt=1, refusal_code="internal_error", retryable=True)

    task_client = FakeTaskClient()
    resubmitted = _submit(
        operation_store=operation_store, task_client=task_client, options=options, stamp=stamp
    ).operation

    assert resubmitted.id == operation_id
    assert resubmitted.state == "pending"
    assert resubmitted.submission_count == 1
    # submission_count 1, not 0, a different task name than the first
    # submission's own "op_id-0".
    assert task_client.enqueued == [(operation_id, 1)]


def test_resubmit_of_a_deterministically_failed_operation_stays_failed() -> None:
    """A non-retryable failure remains failed after resubmission."""
    operation_store = _operation_store()
    options = MintOptions()
    estimate = Estimate(rows=10, requests=1)
    stamp = "cov_stamp_1"

    operation = operation_store.create_or_get(
        request_identity={"subject_id": "spec_abc", "member_dcids": _MEMBER_DCIDS},
        options=options.model_dump(mode="json"),
        coverage_stamp=stamp,
        origin_catalogue_build_id="fake-catalogue",
        estimate=estimate,
    )
    operation_store.claim(operation.id, submission_count=0, lease_seconds=60, final_delivery=False)
    operation_store.fail(operation.id, attempt=1, refusal_code="excel_limit", retryable=False)

    task_client = FakeTaskClient()
    with pytest.raises(OperationSubmitted) as excinfo:
        submit_over_budget(
            subject_id="spec_abc",
            options=options,
            estimate=estimate,
            coverage_stamp=stamp,
            operation_store=operation_store,
            task_client=task_client,
            within_budget=False,
            async_max_rows=_SETTINGS.async_max_rows,
            async_max_requests=_SETTINGS.async_max_requests,
            members=_MEMBERS,
        )

    assert excinfo.value.operation.state == "failed"
    assert excinfo.value.operation.refusal_code == "excel_limit"
    assert excinfo.value.operation.submission_count == 0
    # Deterministically failed and unchanged, never enqueued again.
    assert task_client.enqueued == []


def _submit_members(operation_store, *, members: list[str]):
    with pytest.raises(OperationSubmitted) as excinfo:
        submit_over_budget(
            subject_id="spec_abc",
            options=MintOptions(),
            estimate=Estimate(rows=10, requests=1),
            coverage_stamp="cov_stamp_1",
            operation_store=operation_store,
            task_client=FakeTaskClient(),
            within_budget=False,
            async_max_rows=_SETTINGS.async_max_rows,
            async_max_requests=_SETTINGS.async_max_requests,
            members=members,
        )
    return excinfo.value.operation


def test_a_failure_recorded_for_one_member_set_is_not_returned_to_another() -> None:
    """A definition's resolved members are part of its operation id."""
    operation_store = _operation_store()
    unseeded = _submit_members(operation_store, members=["dcid:sv_b", "dcid:sv_c"])
    operation_store.claim(unseeded.id, submission_count=0, lease_seconds=60, final_delivery=False)
    operation_store.fail(unseeded.id, attempt=1, refusal_code="over_ceiling", retryable=False)

    seeded = _submit_members(operation_store, members=["dcid:sv_root"])

    assert seeded.id != unseeded.id
    assert seeded.state == "pending"
    assert seeded.request_identity == {"subject_id": "spec_abc", "member_dcids": ["sv_root"]}
    assert _submit_members(operation_store, members=["dcid:sv_b", "dcid:sv_c"]).state == "failed"


def test_the_same_members_share_one_operation_in_any_order_or_form() -> None:
    operation_store = _operation_store()

    first = _submit_members(operation_store, members=["dcid:sv_b", "dcid:sv_a"])
    second = _submit_members(operation_store, members=["sv_a", "sv_b", "sv_a"])

    assert second.id == first.id
    assert first.request_identity["member_dcids"] == ["sv_a", "sv_b"]


def _operation_id(*, subject_id: str, options: MintOptions) -> str:
    return compute_operation_id(
        request_identity={"subject_id": subject_id, "member_dcids": _MEMBER_DCIDS},
        origin_catalogue_build_id="fake-catalogue",
        options=options.model_dump(mode="json"),
    )


def test_over_row_ceiling_refuses_before_any_operation_or_enqueue() -> None:
    """An estimate above the row ceiling refuses before creating an operation or task."""
    operation_store = _operation_store()
    task_client = FakeTaskClient()
    options = MintOptions()
    estimate = Estimate(rows=_SETTINGS.async_max_rows + 1, requests=1)
    stamp = "cov_stamp_async_rows"

    with pytest.raises(OverCeilingError) as excinfo:
        submit_over_budget(
            subject_id="spec_async_rows",
            options=options,
            estimate=estimate,
            coverage_stamp=stamp,
            operation_store=operation_store,
            task_client=task_client,
            within_budget=False,
            async_max_rows=_SETTINGS.async_max_rows,
            async_max_requests=_SETTINGS.async_max_requests,
            members=_MEMBERS,
        )

    assert excinfo.value.code == "over_ceiling"
    assert excinfo.value.status == 422
    assert excinfo.value.ceiling_kind == "operation_rows"
    assert excinfo.value.count == _SETTINGS.async_max_rows + 1
    assert excinfo.value.cap == _SETTINGS.async_max_rows
    operation_id = _operation_id(subject_id="spec_async_rows", options=options)
    assert operation_store.get(operation_id) is None
    assert task_client.enqueued == []


def test_row_ceiling_at_the_cap_is_admitted() -> None:
    """An estimate at the row ceiling is admitted and enqueued."""
    operation_store = _operation_store()
    task_client = FakeTaskClient()
    options = MintOptions()
    estimate = Estimate(rows=_SETTINGS.async_max_rows, requests=1)
    stamp = "cov_stamp_async_rows_at_cap"

    with pytest.raises(OperationSubmitted) as excinfo:
        submit_over_budget(
            subject_id="spec_async_rows_at_cap",
            options=options,
            estimate=estimate,
            coverage_stamp=stamp,
            operation_store=operation_store,
            task_client=task_client,
            within_budget=False,
            async_max_rows=_SETTINGS.async_max_rows,
            async_max_requests=_SETTINGS.async_max_requests,
            members=_MEMBERS,
        )

    operation = excinfo.value.operation
    assert operation.state == "pending"
    assert task_client.enqueued == [(operation.id, 0)]


def test_over_request_ceiling_refuses_before_any_operation_or_enqueue() -> None:
    """An estimate above the request ceiling refuses before operation creation or enqueue."""
    operation_store = _operation_store()
    task_client = FakeTaskClient()
    options = MintOptions()
    estimate = Estimate(rows=1, requests=_SETTINGS.async_max_requests + 1)
    stamp = "cov_stamp_async_requests"

    with pytest.raises(OverCeilingError) as excinfo:
        submit_over_budget(
            subject_id="spec_async_requests",
            options=options,
            estimate=estimate,
            coverage_stamp=stamp,
            operation_store=operation_store,
            task_client=task_client,
            within_budget=False,
            async_max_rows=_SETTINGS.async_max_rows,
            async_max_requests=_SETTINGS.async_max_requests,
            members=_MEMBERS,
        )

    assert excinfo.value.ceiling_kind == "operation_requests"
    assert excinfo.value.count == _SETTINGS.async_max_requests + 1
    assert excinfo.value.cap == _SETTINGS.async_max_requests
    operation_id = _operation_id(subject_id="spec_async_requests", options=options)
    assert operation_store.get(operation_id) is None
    assert task_client.enqueued == []


def test_request_ceiling_at_the_cap_is_admitted() -> None:
    """An estimate at the request ceiling is admitted and enqueued."""
    operation_store = _operation_store()
    task_client = FakeTaskClient()
    options = MintOptions()
    estimate = Estimate(rows=1, requests=_SETTINGS.async_max_requests)
    stamp = "cov_stamp_async_requests_at_cap"

    with pytest.raises(OperationSubmitted) as excinfo:
        submit_over_budget(
            subject_id="spec_async_requests_at_cap",
            options=options,
            estimate=estimate,
            coverage_stamp=stamp,
            operation_store=operation_store,
            task_client=task_client,
            within_budget=False,
            async_max_rows=_SETTINGS.async_max_rows,
            async_max_requests=_SETTINGS.async_max_requests,
            members=_MEMBERS,
        )

    operation = excinfo.value.operation
    assert operation.state == "pending"
    assert task_client.enqueued == [(operation.id, 0)]


def test_over_row_ceiling_takes_priority_over_request_ceiling_reporting() -> None:
    """The row ceiling takes precedence when both limits are exceeded."""
    estimate = Estimate(
        rows=_SETTINGS.async_max_rows + 1, requests=_SETTINGS.async_max_requests + 1
    )
    with pytest.raises(OverCeilingError) as excinfo:
        submit_over_budget(
            subject_id="spec_async_both",
            options=MintOptions(),
            estimate=estimate,
            coverage_stamp="cov_stamp_async_both",
            operation_store=_operation_store(),
            task_client=FakeTaskClient(),
            within_budget=False,
            async_max_rows=_SETTINGS.async_max_rows,
            async_max_requests=_SETTINGS.async_max_requests,
            members=_MEMBERS,
        )
    assert excinfo.value.ceiling_kind == "operation_rows"


def test_two_submissions_racing_to_the_store_create_one_task() -> None:
    """Submission A records the row and loses its create after submission B started and before
    B's store call. B joins the row A wrote and creates no second task; a retry waits for the
    recovery interval."""
    operation_store = CutInOperationStore()
    task_client = losing_the_first_create()
    options = MintOptions()

    def submission_a() -> None:
        _submit(
            operation_store=operation_store,
            task_client=task_client,
            options=options,
            stamp="cov_stamp_1",
        )

    operation_store.cut_in = submission_a
    submitted = _submit(
        operation_store=operation_store,
        task_client=task_client,
        options=options,
        stamp="cov_stamp_1",
    )

    assert task_client.enqueued == [(submitted.operation.id, 0)]


def test_a_submission_joining_a_row_answers_202_when_the_retry_claim_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The joined row's create was lost long ago, and the store fails the retry claim. The
    submission still answers with the row it recorded; a later caller retries the create."""
    clock = {"t": datetime(2026, 1, 1, tzinfo=UTC)}
    operation_store = LiveOperationStore(store=FakeOperationDatasetStore(), now=lambda: clock["t"])
    options = MintOptions()
    operation = operation_store.create_or_get(
        request_identity={"subject_id": "spec_abc", "member_dcids": _MEMBER_DCIDS},
        options=options.model_dump(mode="json"),
        coverage_stamp="cov_stamp_1",
        origin_catalogue_build_id="fake-catalogue",
        estimate=Estimate(rows=10, requests=1),
    )
    clock["t"] += timedelta(seconds=ENQUEUE_RECOVERY_SECONDS + 1)

    def unavailable(*_args: object, **_kwargs: object) -> None:
        raise DatasetsStoreUnavailable("claiming the task create retry failed")

    monkeypatch.setattr(operation_store, "claim_dispatch_retry", unavailable)
    task_client = FakeTaskClient()

    submitted = _submit(
        operation_store=operation_store,
        task_client=task_client,
        options=options,
        stamp="cov_stamp_1",
    )

    assert (submitted.operation.id, submitted.operation.state) == (operation.id, "pending")
    assert task_client.enqueued == []
