"""Tests over-budget submissions through the mint and definition doors. They return 202,
record one operation, and skip inline materialisation. The fixture StatVar estimates zero
rows and requests, so tests patch each door's imported `within_sync_budget` directly.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import httpx
import pytest

from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.serving.heads import kinds
from dfo_apis.datasets.serving.operations.dispatch import ENQUEUE_RECOVERY_SECONDS
from dfo_apis.datasets.serving.operations.store import LiveOperationStore, compute_operation_id
from dfo_apis.datasets.serving.operations.submit import (
    OPERATION_POLL_MAX_MS,
    OPERATION_SUBMIT_RETRY_AFTER_MS,
    OperationSubmitted,
    submit_over_budget,
)
from dfo_apis.datasets.serving.operations.task_client import ENQUEUE_TIMEOUT_SECONDS, FakeTaskClient
from dfo_apis.datasets.serving.reads import frame_rendering as current_module
from dfo_apis.datasets.wire.models.mint import MintOptions
from dfo_apis.datasets.wire.refusals.store_errors import DatasetsStoreUnavailable
from dfo_apis.stores.specs.reader import LiveSpecReader
from dfo_apis.stores.specs.registry import LiveSpecRegistry
from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from dfo_data_tools.indexes.origin_catalogue.serving.service import get_catalogue_service
from dfo_data_tools.indexes.series_coverage.coverage_types import Estimate
from dfo_data_tools.materialise.vocabulary.errors import OverCeilingError
from dfo_data_tools.materialise.vocabulary.trace import UNKNOWN_FAMILY
from tests.apis.datasets._app_factories import make_client
from tests.apis.datasets._artifact_doubles import FakeArtifactStore
from tests.apis.datasets._operation_store import (
    CutInOperationStore,
    FakeOperationDatasetStore,
    losing_the_first_create,
)
from tests.apis.datasets._snapshot_doubles import FakeSnapshotReader
from tests.apis.datasets._version_record_store import TEST_BASIS
from tests.apis.datasets.doors.minting.test_mint_statvar_set import (
    _CSV_BODY,
    _HAPPY_PATH_BODY,
    _STAT_VAR_REF,
    _coverage_service,
    _graph,
)
from tests.apis.datasets.doors.stored.test_pin_door import FakeArtifactReferenceWriter
from tests.apis.datasets.support.fixtures import FakeDatasetStore
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import FakeCatalogue

_BASE_URL = "https://datacommons.one.org/core/api"
_SETTINGS = DatasetsBuildSettings()
_MEMBERS = ["dcid:sv_a"]
_MEMBER_DCIDS = ["sv_a"]


def _sdmx_transport(requests: list[httpx.Request]):
    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            text=_CSV_BODY,
            headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"},
        )

    return httpx.MockTransport(handler)


def _force_mint_over_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    """Patches the mint's imported `within_sync_budget` binding (`kinds.spec_id.serve_mint`)."""
    monkeypatch.setattr(kinds.spec_id, "within_sync_budget", lambda estimate, **_: False)


def _force_definition_over_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(current_module, "within_sync_budget", lambda estimate, **_: False)


def _operation_store() -> LiveOperationStore:
    return LiveOperationStore(store=FakeOperationDatasetStore())


def _client(*, operation_store, task_client, store: FakeDatasetStore | None = None):
    store = store if store is not None else FakeDatasetStore()
    sdmx = SdmxClient(base_url=_BASE_URL, transport=_sdmx_transport([]))
    return make_client(
        registry=LiveSpecRegistry(store=store),
        spec_reader=LiveSpecReader(store=store),
        graph=_graph(),
        sdmx=sdmx,
        artifact_store=FakeArtifactStore(),
        snapshot_reader=FakeSnapshotReader(),
        reference_writer=FakeArtifactReferenceWriter(),
        operation_store=operation_store,
        task_client=task_client,
    )


def test_over_budget_mint_returns_202_with_location_and_pending_status(
    monkeypatch: pytest.MonkeyPatch,
):
    _force_mint_over_budget(monkeypatch)
    operation_store = _operation_store()
    task_client = FakeTaskClient()
    client = _client(operation_store=operation_store, task_client=task_client)

    resp = client.post("/api/datasets", json=_HAPPY_PATH_BODY)

    assert resp.status_code == 202, resp.text
    body = resp.json()
    operation_id = body["operation"]["operation_id"]
    assert operation_id.startswith("op_")
    assert body["operation"]["status"] == "pending"
    assert body["operation"]["poll"] == f"/api/datasets/operations/{operation_id}"
    assert resp.headers["location"] == f"/api/datasets/operations/{operation_id}"
    assert body["operation"]["retry_after_ms"] == OPERATION_SUBMIT_RETRY_AFTER_MS
    assert resp.headers["retry-after"] == "2"
    assert "manifest" not in body

    # Enqueued exactly once, as submission 0's task.
    assert task_client.enqueued == [(operation_id, 0)]

    # The registry write (spec_id registration) still happened, only
    # materialisation was skipped.
    stored = operation_store.get(operation_id)
    assert stored is not None
    assert stored.state == "pending"


def test_a_submission_joining_a_long_running_operation_gets_the_slow_pacing(
    monkeypatch: pytest.MonkeyPatch,
):
    """The operation was created ten minutes ago, so the 202 carries the capped interval. The
    age is the row's on the store's clock when the joining submission read it."""
    _force_mint_over_budget(monkeypatch)
    clock = {"t": datetime.now(UTC) - timedelta(minutes=10)}
    operation_store = LiveOperationStore(store=FakeOperationDatasetStore(), now=lambda: clock["t"])
    client = _client(operation_store=operation_store, task_client=FakeTaskClient())
    created = client.post("/api/datasets", json=_HAPPY_PATH_BODY)
    assert created.status_code == 202, created.text
    clock["t"] += timedelta(minutes=10)

    resp = client.post("/api/datasets", json=_HAPPY_PATH_BODY)

    assert resp.status_code == 202, resp.text
    assert resp.json()["operation"]["retry_after_ms"] == OPERATION_POLL_MAX_MS
    assert resp.headers["retry-after"] == str(OPERATION_POLL_MAX_MS // 1000)


def test_a_new_submission_is_paced_on_the_stores_clock_whatever_the_instances(
    monkeypatch: pytest.MonkeyPatch,
):
    """The store's clock runs ten minutes behind the instance's. The 202 of a submission that
    created its row paces it as new, at the floor, since its age is read on the clock that
    stamped it."""
    _force_mint_over_budget(monkeypatch)
    operation_store = LiveOperationStore(
        store=FakeOperationDatasetStore(clock=lambda: datetime.now(UTC) - timedelta(minutes=10))
    )
    client = _client(operation_store=operation_store, task_client=FakeTaskClient())

    resp = client.post("/api/datasets", json=_HAPPY_PATH_BODY)

    assert resp.status_code == 202, resp.text
    assert resp.json()["operation"]["retry_after_ms"] == OPERATION_SUBMIT_RETRY_AFTER_MS


def test_over_budget_role_bearing_mint_with_no_bound_entity_is_submitted(
    monkeypatch: pytest.MonkeyPatch,
):
    """An unbound role means every entity, so admission submits the mint as an operation."""
    _force_mint_over_budget(monkeypatch)
    operation_store = _operation_store()
    task_client = FakeTaskClient()
    client = _client(operation_store=operation_store, task_client=task_client)

    resp = client.post(
        "/api/datasets",
        json={"schema_version": 1, "input": {"kind": "statvar_set", "statvars": [_STAT_VAR_REF]}},
    )

    assert resp.status_code == 202, resp.text
    assert task_client.enqueued == [(resp.json()["operation"]["operation_id"], 0)]


def test_repeat_submit_returns_the_same_operation_and_does_not_enqueue_a_second_task(
    monkeypatch: pytest.MonkeyPatch,
):
    _force_mint_over_budget(monkeypatch)
    operation_store = _operation_store()
    task_client = FakeTaskClient()
    client = _client(operation_store=operation_store, task_client=task_client)

    first = client.post("/api/datasets", json=_HAPPY_PATH_BODY)
    second = client.post("/api/datasets", json=_HAPPY_PATH_BODY)

    assert first.status_code == 202
    assert second.status_code == 202
    assert first.json()["operation"]["operation_id"] == second.json()["operation"]["operation_id"]
    # create_or_get found the existing pending row rather than minting a
    # second operation, and the first submit already owns its dispatch.
    assert task_client.enqueued == [(first.json()["operation"]["operation_id"], 0)]


def test_a_submit_under_a_new_catalogue_build_starts_a_new_operation(
    monkeypatch: pytest.MonkeyPatch,
):
    """A completed operation is reused only under the catalogue build its submitting request
    was bound to, and so under the same admission. Each row records that build."""
    _force_mint_over_budget(monkeypatch)
    operation_store = _operation_store()
    task_client = FakeTaskClient()
    client = _client(operation_store=operation_store, task_client=task_client)
    first = client.post("/api/datasets", json=_HAPPY_PATH_BODY)
    first_id = first.json()["operation"]["operation_id"]
    operation_store.claim(first_id, submission_count=0, lease_seconds=60, final_delivery=False)
    operation_store.complete(
        first_id,
        attempt=1,
        subject_id="spec_done",
        content_version="cv_1",
        confirmed_at=datetime(2026, 1, 1, tzinfo=UTC),
        family=UNKNOWN_FAMILY,
        basis=TEST_BASIS,
    )
    rebuilt = FakeCatalogue(build_id="20261006T000000Z-ef567890")
    monkeypatch.setattr(get_catalogue_service(), "snapshot", lambda: rebuilt)

    second = client.post("/api/datasets", json=_HAPPY_PATH_BODY)

    assert second.status_code == 202, second.text
    second_id = second.json()["operation"]["operation_id"]
    assert second_id != first_id
    assert second.json()["operation"]["status"] == "pending"
    assert task_client.enqueued == [(first_id, 0), (second_id, 0)]
    first_row, second_row = operation_store.get(first_id), operation_store.get(second_id)
    assert first_row is not None and second_row is not None
    assert first_row.origin_catalogue_build_id == FakeCatalogue().build_id
    assert second_row.origin_catalogue_build_id == "20261006T000000Z-ef567890"


def test_repeat_submit_after_claim_does_not_enqueue_again(monkeypatch: pytest.MonkeyPatch):
    """A resubmit of a running operation reuses its row without another enqueue."""
    _force_mint_over_budget(monkeypatch)
    operation_store = _operation_store()
    task_client = FakeTaskClient()
    client = _client(operation_store=operation_store, task_client=task_client)

    first = client.post("/api/datasets", json=_HAPPY_PATH_BODY)
    operation_id = first.json()["operation"]["operation_id"]
    claimed = operation_store.claim(
        operation_id, submission_count=0, lease_seconds=1_500, final_delivery=False
    )
    assert claimed is not None and claimed.state == "running"

    second = client.post("/api/datasets", json=_HAPPY_PATH_BODY)

    assert second.status_code == 202
    assert second.json()["operation"]["operation_id"] == operation_id
    assert second.json()["operation"]["status"] == "running"
    # Only the first (pre-claim) submit ever enqueued.
    assert task_client.enqueued == [(operation_id, 0)]


def test_over_budget_definition_retrieval_returns_202(monkeypatch: pytest.MonkeyPatch):
    """An over-budget GET returns the same 202 operation envelope as a mint."""
    operation_store = _operation_store()
    task_client = FakeTaskClient()
    store = FakeDatasetStore()

    # First mint inline, with the budget honoured for real (within_sync_budget
    # is not patched yet), to register a spec_id. A real mint resolves a
    # real facet, so this client needs the same coverage double
    # test_mint_statvar_set._coverage_service() gives _graph()'s StatVar
    # (facet_id/provenance/measurement_method/unit matching _graph()'s own
    # facet), not the process-wide default, which carries no row for it.
    inline_client = make_client(
        registry=LiveSpecRegistry(store=store),
        spec_reader=LiveSpecReader(store=store),
        graph=_graph(),
        sdmx=SdmxClient(base_url=_BASE_URL, transport=_sdmx_transport([])),
        artifact_store=FakeArtifactStore(),
        snapshot_reader=FakeSnapshotReader(),
        reference_writer=FakeArtifactReferenceWriter(),
        operation_store=operation_store,
        task_client=task_client,
        coverage=_coverage_service(),
    )
    minted = inline_client.post("/api/datasets", json=_HAPPY_PATH_BODY)
    assert minted.status_code == 200, minted.text
    spec_id = minted.json()["definition"]["spec_id"]

    # Now patch the definition door's own within_sync_budget and GET it
    # back through a fresh client, forcing every retrieval, not just
    # this one, over budget.
    _force_definition_over_budget(monkeypatch)
    client = _client(operation_store=operation_store, task_client=task_client, store=store)
    resp = client.get(f"/api/datasets/{spec_id}")

    assert resp.status_code == 202, resp.text
    body = resp.json()
    assert body["operation"]["operation_id"].startswith("op_")
    assert resp.headers["location"] == body["operation"]["poll"]
    assert resp.headers["retry-after"] == "2"
    # A 202 is no answer to cache or revalidate.
    assert resp.headers["cache-control"] == "no-store"
    assert "etag" not in resp.headers
    assert "x-dfo-freshness" not in resp.headers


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
