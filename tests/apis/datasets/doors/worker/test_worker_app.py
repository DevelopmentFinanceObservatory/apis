"""Pins worker-route authentication, claim outcomes, submission-count validation, and status mapping.
Route tests stub `run_operation`. Dependency-construction tests exercise `live_deps_factory`.
A successful route response reports the operation's stored terminal state."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Collection, Mapping
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import cast, override

import pytest
from fastapi.testclient import TestClient

from dfo_apis.datasets.admission.ledger import ByteLedger
from dfo_apis.datasets.doors.meta import resolve_operation
from dfo_apis.datasets.doors.worker import app as worker_app
from dfo_apis.datasets.doors.worker.app import (
    RUN_ROUTE_PATH,
    build_worker_app,
    live_deps_factory,
)
from dfo_apis.datasets.doors.worker.oidc import FakeOidcVerifier, OidcVerifier
from dfo_apis.datasets.doors.worker.runner import (
    RUN_DEADLINE_SECONDS,
    OperationRequeued,
    OperationSuperseded,
    OperationTransientFailure,
)
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.serving.builds.build import BuildServices
from dfo_apis.datasets.serving.operations.jobs import INTERNAL_ERROR, Job, JobStore
from dfo_apis.datasets.serving.operations.lease import LEASE_SECONDS
from dfo_apis.datasets.serving.operations.store import (
    LiveOperationStore,
    Operation,
    OperationState,
    OperationStore,
)
from dfo_apis.datasets.serving.operations.task_client import (
    DISPATCH_DEADLINE_SECONDS,
    FakeTaskClient,
    RetryTaskClient,
)
from dfo_apis.datasets.serving.reads.definition_deps import DefinitionDeps
from dfo_apis.datasets.wire.models.publish import MAX_ROWS as _MATERIALISE_RAW_FETCH_GUARD_ROWS
from dfo_apis.datasets.wire.records.versions import NullVersionRecordWriter
from dfo_apis.datasets.wire.version import DATASETS_CAPABILITY_VERSION
from dfo_apis.stores.artifacts.store import ArtifactStore
from dfo_apis.stores.dataset_records.snapshot import LiveSnapshotReader
from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from dfo_data_tools.indexes.binding.catalogue import current_catalogue
from dfo_data_tools.indexes.binding.release import current_release
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import Catalogue
from dfo_data_tools.indexes.origin_catalogue.serving.service import CatalogueService
from dfo_data_tools.indexes.series_coverage.coverage_types import Estimate
from dfo_data_tools.indexes.series_coverage.shared import ServedCoverage
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.materialise.vocabulary.trace import UNKNOWN_FAMILY
from dfo_data_tools.release.serving.service import Release, ReleaseService
from tests.apis.datasets._operation_store import FakeOperationDatasetStore
from tests.apis.datasets._version_record_store import TEST_BASIS
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import FakeCatalogue

_CONFIRMED_AT = datetime(2026, 1, 1, tzinfo=UTC)
_WORKER_URL = "https://worker.example.org"
_INVOKER = "worker-invoker@example.iam.gserviceaccount.com"
_SUBJECT_ID = "spec_abc123"
_RETRY_DELAY_SECONDS = 45
_RETRY_LATER_DELAY_SECONDS = 600


def _operation_store() -> LiveOperationStore:
    return LiveOperationStore(store=FakeOperationDatasetStore())


def _submit(operation_store: OperationStore, *, subject_id: str = _SUBJECT_ID) -> str:
    operation = operation_store.create_or_get(
        request_identity={"subject_id": subject_id},
        options={"format": "csv"},
        coverage_stamp="cov_1",
        origin_catalogue_build_id="fake-catalogue",
        estimate=Estimate(rows=200_000, requests=5),
    )
    return operation.id


def _run_path(operation_id: str) -> str:
    return RUN_ROUTE_PATH.format(operation_id=operation_id)


def _task_body(submission_count: int = 0) -> dict[str, object]:
    return {"operation_id": "ignored", "submission_count": submission_count}


def _complete_run(
    *, operation: Operation, deps: object, operation_store: OperationStore, **_: object
) -> None:
    operation_store.complete(
        operation.id,
        attempt=operation.attempt_count,
        subject_id=_SUBJECT_ID,
        content_version="cv_1",
        confirmed_at=_CONFIRMED_AT,
        family=UNKNOWN_FAMILY,
        basis=TEST_BASIS,
    )


def _client(
    *,
    operation_store: OperationStore,
    run_in_thread: Callable[..., None] = _complete_run,
    oidc_verifier: OidcVerifier | None = None,
    max_attempts: int = 5,
    catalogue: CatalogueService | None = None,
    retry_client: RetryTaskClient | None = None,
) -> TestClient:
    app = build_worker_app(
        operation_store=operation_store,
        deps=object(),  # never read: every test injects its own run_in_thread
        oidc_verifier=oidc_verifier if oidc_verifier is not None else FakeOidcVerifier(),
        worker_url=_WORKER_URL,
        worker_invoker_service_account=_INVOKER,
        max_attempts=max_attempts,
        retry_client=retry_client,
        retry_delay_seconds=_RETRY_DELAY_SECONDS,
        retry_later_delay_seconds=_RETRY_LATER_DELAY_SECONDS,
        run_in_thread=run_in_thread,
        catalogue=catalogue,
    )
    return TestClient(app)


def _catalogue_service(*builds: Catalogue | Exception) -> CatalogueService:
    """A service whose first load, at construction, and each later load serve `builds` in
    order. Its `fake://` pointer never resolves, so `snapshot_current` always reloads."""
    queue = list(builds)

    def load(_uri: str) -> Catalogue:
        build = queue.pop(0)
        if isinstance(build, Exception):
            raise build
        return build

    return CatalogueService(artifact_uri="fake://origin-catalogue", recheck_seconds=0, loader=load)


class TestAuthorization:
    def test_missing_bearer_token_is_401(self):
        client = _client(operation_store=_operation_store())

        resp = client.post(_run_path("op_unknown"))

        assert resp.status_code == 401

    def test_rejected_token_is_401(self):
        client = _client(
            operation_store=_operation_store(), oidc_verifier=FakeOidcVerifier.rejecting()
        )

        resp = client.post(
            _run_path("op_unknown"), json=_task_body(), headers={"Authorization": "Bearer anything"}
        )

        assert resp.status_code == 401

    def test_certificate_transport_outage_is_retryable(self):
        from dfo_apis.datasets.admission.oidc import OidcUnavailable

        class UnavailableVerifier:
            def verify(self, token: str, *, audience: str, expected_email: str) -> None:
                raise OidcUnavailable()

        client = _client(operation_store=_operation_store(), oidc_verifier=UnavailableVerifier())
        response = client.post(
            _run_path("op_unknown"), json=_task_body(), headers={"Authorization": "Bearer anything"}
        )
        assert response.status_code == 503
        assert response.headers["retry-after"] == "1"

    def test_token_outside_the_accepted_set_is_401(self):
        client = _client(
            operation_store=_operation_store(),
            oidc_verifier=FakeOidcVerifier(valid_tokens=frozenset({"good-token"})),
        )

        resp = client.post(
            _run_path("op_unknown"),
            json=_task_body(),
            headers={"Authorization": "Bearer wrong-token"},
        )

        assert resp.status_code == 401

    def test_accepted_token_passes_through_to_lease_logic(self):
        operation_store = _operation_store()
        client = _client(
            operation_store=operation_store,
            oidc_verifier=FakeOidcVerifier(valid_tokens=frozenset({"good-token"})),
        )

        # The accepted token reaches lease handling and returns 404 for the unknown operation.
        resp = client.post(
            _run_path("op_unknown"),
            json=_task_body(),
            headers={"Authorization": "Bearer good-token"},
        )

        assert resp.status_code == 404


class TestOriginCatalogue:
    def _bound_build(
        self, operation_store: OperationStore, operation_id: str, catalogue: CatalogueService
    ) -> list[str]:
        bound: list[str] = []

        def run(*, operation, deps, operation_store, **_) -> None:
            bound.append(current_catalogue().build_id)
            _complete_run(operation=operation, deps=deps, operation_store=operation_store)

        client = _client(operation_store=operation_store, run_in_thread=run, catalogue=catalogue)
        resp = client.post(
            _run_path(operation_id), json=_task_body(), headers={"Authorization": "Bearer t"}
        )
        assert resp.status_code == 200
        return bound

    def test_operation_runs_under_the_loaded_build_its_row_names_without_reading_the_pointer(
        self,
    ):
        operation_store = _operation_store()
        operation_id = _submit(operation_store)
        # A second load raises, so reaching `snapshot_current` would answer 503.
        catalogue = _catalogue_service(
            FakeCatalogue(build_id="fake-catalogue"), OSError("bucket unreachable")
        )

        assert self._bound_build(operation_store, operation_id, catalogue) == ["fake-catalogue"]

    def test_operation_naming_another_build_runs_under_the_published_one(self):
        operation_store = _operation_store()
        operation_id = _submit(operation_store)
        catalogue = _catalogue_service(
            FakeCatalogue(build_id="loaded-build"), FakeCatalogue(build_id="published-build")
        )

        assert self._bound_build(operation_store, operation_id, catalogue) == ["published-build"]

    def test_a_row_without_a_build_runs_under_the_published_one(self):
        dataset_store = FakeOperationDatasetStore()
        operation_store = LiveOperationStore(store=dataset_store)
        operation_id = _submit(operation_store)
        with dataset_store.transaction() as tx:
            tx.execute(
                "UPDATE datasets.operation SET origin_catalogue_build_id = NULL WHERE id = %s",
                (operation_id,),
            )
        catalogue = _catalogue_service(
            FakeCatalogue(build_id="fake-catalogue"), FakeCatalogue(build_id="published-build")
        )

        assert self._bound_build(operation_store, operation_id, catalogue) == ["published-build"]

    @pytest.mark.parametrize(
        ("retry_count", "status", "state", "retryable"),
        [
            pytest.param("0", 503, "pending", None, id="released-for-the-retry"),
            pytest.param("4", 200, "failed", True, id="final-attempt-fails-retryable"),
        ],
    )
    def test_an_unreadable_published_catalogue_is_a_transient_failure_of_the_claim(
        self, retry_count: str, status: int, state: str, retryable: bool | None
    ):
        operation_store = _operation_store()
        operation_id = _submit(operation_store)
        ran: list[int] = []
        client = _client(
            operation_store=operation_store,
            run_in_thread=lambda **kw: ran.append(1),
            catalogue=_catalogue_service(
                FakeCatalogue(build_id="loaded-build"), OSError("bucket unreachable")
            ),
        )

        resp = client.post(
            _run_path(operation_id),
            json=_task_body(),
            headers={"Authorization": "Bearer t", "X-CloudTasks-TaskRetryCount": retry_count},
        )

        assert resp.status_code == status
        assert ran == []
        stored = operation_store.get(operation_id)
        assert stored is not None
        assert (stored.state, stored.attempt_count, stored.retryable) == (state, 1, retryable)


class TestRefreshBeforeTheClaim:
    def test_the_catalogue_refresh_waits_for_what_the_release_refresh_left_of_the_cap(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        now = {"t": 1_000.0}
        monkeypatch.setattr(worker_app, "monotonic", lambda: now["t"])
        waits: list[tuple[str, float]] = []

        def refresh_release(_service: ReleaseService, *, timeout: float) -> bool:
            waits.append(("release", timeout))
            now["t"] += 50
            return True

        def refresh_catalogue(_service: CatalogueService, *, timeout: float) -> bool:
            waits.append(("catalogue", timeout))
            return True

        monkeypatch.setattr(ReleaseService, "refresh", refresh_release)
        monkeypatch.setattr(CatalogueService, "refresh", refresh_catalogue)
        operation_store = _operation_store()
        operation_id = _submit(operation_store)

        resp = _deliver(_client(operation_store=operation_store), operation_id)

        assert resp.status_code == 200
        cap = worker_app.REFRESH_TIMEOUT_SECONDS
        assert waits == [("release", cap), ("catalogue", cap - 50)]
        assert cap + LEASE_SECONDS < DISPATCH_DEADLINE_SECONDS


class TestLeaseSemantics:
    def test_unknown_operation_is_404(self):
        client = _client(operation_store=_operation_store())

        resp = client.post(
            _run_path("op_unknown"), json=_task_body(), headers={"Authorization": "Bearer t"}
        )

        assert resp.status_code == 404

    def test_pending_operation_claims_the_lease_and_runs(self):
        operation_store = _operation_store()
        operation_id = _submit(operation_store)
        ran: list[str] = []

        def run(*, operation, deps, operation_store, **_) -> None:
            ran.append(operation.id)
            assert operation.state == "running"  # already claimed by the route
            operation_store.complete(
                operation.id,
                attempt=operation.attempt_count,
                subject_id=_SUBJECT_ID,
                content_version="cv_1",
                confirmed_at=_CONFIRMED_AT,
                family=UNKNOWN_FAMILY,
                basis=TEST_BASIS,
            )

        client = _client(operation_store=operation_store, run_in_thread=run)

        resp = client.post(
            _run_path(operation_id), json=_task_body(), headers={"Authorization": "Bearer t"}
        )

        assert resp.status_code == 200
        assert resp.json() == {"status": "done"}
        assert ran == [operation_id]
        assert operation_store.get(operation_id).state == "done"

    def test_live_lease_from_a_concurrent_attempt_is_non_2xx(self):
        operation_store = _operation_store()
        operation_id = _submit(operation_store)
        claimed = operation_store.claim(
            operation_id, submission_count=0, lease_seconds=1_500, final_delivery=False
        )
        assert claimed is not None
        ran: list[int] = []
        client = _client(operation_store=operation_store, run_in_thread=lambda **kw: ran.append(1))

        resp = client.post(
            _run_path(operation_id), json=_task_body(), headers={"Authorization": "Bearer t"}
        )

        assert resp.status_code >= 300
        assert ran == []  # never ran: the lease was never claimed by this call

    def test_done_operation_is_200_and_does_not_rerun(self):
        operation_store = _operation_store()
        operation_id = _submit(operation_store)
        operation_store.claim(
            operation_id, submission_count=0, lease_seconds=1_500, final_delivery=False
        )
        operation_store.complete(
            operation_id,
            attempt=1,
            subject_id=_SUBJECT_ID,
            content_version="cv_1",
            confirmed_at=_CONFIRMED_AT,
            family=UNKNOWN_FAMILY,
            basis=TEST_BASIS,
        )
        ran: list[int] = []
        client = _client(operation_store=operation_store, run_in_thread=lambda **kw: ran.append(1))

        resp = client.post(
            _run_path(operation_id), json=_task_body(), headers={"Authorization": "Bearer t"}
        )

        assert resp.status_code == 200
        assert resp.json() == {"status": "done"}
        assert ran == []

    def test_failed_operation_is_200_and_does_not_rerun(self):
        operation_store = _operation_store()
        operation_id = _submit(operation_store)
        operation_store.claim(
            operation_id, submission_count=0, lease_seconds=1_500, final_delivery=False
        )
        operation_store.fail(
            operation_id, attempt=1, refusal_code="member_not_resolvable", retryable=False
        )
        ran: list[int] = []
        client = _client(operation_store=operation_store, run_in_thread=lambda **kw: ran.append(1))

        resp = client.post(
            _run_path(operation_id), json=_task_body(), headers={"Authorization": "Bearer t"}
        )

        assert resp.status_code == 200
        assert resp.json() == {"status": "failed"}
        assert ran == []

    def test_a_task_from_an_earlier_submission_is_superseded_and_claims_nothing(self):
        operation_store = _operation_store()
        operation_id = _submit(operation_store)
        operation_store.claim(
            operation_id, submission_count=0, lease_seconds=1_500, final_delivery=False
        )
        operation_store.fail(operation_id, attempt=1, refusal_code="internal_error", retryable=True)
        assert _submit(operation_store) == operation_id  # resets to submission 1
        ran: list[int] = []
        client = _client(operation_store=operation_store, run_in_thread=lambda **kw: ran.append(1))

        resp = client.post(
            _run_path(operation_id), json=_task_body(0), headers={"Authorization": "Bearer t"}
        )

        assert resp.status_code == 200
        assert resp.json() == {"status": "superseded"}
        assert ran == []
        current = operation_store.get(operation_id)
        assert current.state == "pending"
        assert current.submission_count == 1


class _ClaimSpy:
    """Wraps an `OperationStore`, counting `claim` calls. Everything
    else forwards straight through to `inner`.
    """

    def __init__(self, inner: OperationStore) -> None:
        self._inner = inner
        self.claim_calls = 0

    def claim(
        self, id: str, *, submission_count: int, lease_seconds: int, final_delivery: bool
    ) -> Operation | None:
        self.claim_calls += 1
        return self._inner.claim(
            id,
            submission_count=submission_count,
            lease_seconds=lease_seconds,
            final_delivery=final_delivery,
        )

    def __getattr__(self, name: str) -> object:
        return getattr(self._inner, name)


class TestMalformedSubmissionCount:
    """Missing, non-integer, negative, and future counts return 400. Older counts are superseded.

    Missing or invalid fields fail before `claim`. A future count fails its claim."""

    @pytest.mark.parametrize(
        "body",
        [
            pytest.param({"operation_id": "ignored"}, id="missing_field"),
            pytest.param({"operation_id": "ignored", "submission_count": "0"}, id="non_integer"),
            pytest.param({"operation_id": "ignored", "submission_count": -1}, id="negative"),
        ],
    )
    def test_malformed_submission_count_is_400_and_claims_nothing(
        self, body: dict[str, object], caplog: pytest.LogCaptureFixture
    ) -> None:
        operation_store = _operation_store()
        operation_id = _submit(operation_store)
        spy = _ClaimSpy(operation_store)
        ran: list[int] = []
        client = _client(
            operation_store=cast(OperationStore, spy), run_in_thread=lambda **kw: ran.append(1)
        )

        with caplog.at_level(logging.ERROR):
            resp = client.post(
                _run_path(operation_id), json=body, headers={"Authorization": "Bearer t"}
            )

        assert resp.status_code == 400
        assert ran == []
        assert spy.claim_calls == 0
        assert operation_store.get(operation_id).state == "pending"
        assert operation_id in caplog.text

    def test_a_task_naming_a_submission_ahead_of_the_row_is_400_not_superseded(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        operation_store = _operation_store()
        operation_id = _submit(operation_store)  # submission_count starts at 0
        ran: list[int] = []
        client = _client(operation_store=operation_store, run_in_thread=lambda **kw: ran.append(1))

        with caplog.at_level(logging.ERROR):
            resp = client.post(
                _run_path(operation_id), json=_task_body(5), headers={"Authorization": "Bearer t"}
            )

        assert resp.status_code == 400
        assert ran == []
        current = operation_store.get(operation_id)
        assert current.state == "pending"
        assert current.submission_count == 0
        assert operation_id in caplog.text


class TestRunOutcomes:
    def test_transient_failure_is_non_2xx_and_leaves_the_claim_to_its_runner(self):
        operation_store = _operation_store()
        operation_id = _submit(operation_store)

        def run(*, operation, deps, operation_store, **_) -> None:
            raise OperationTransientFailure("upstream SDMX call failed")

        client = _client(operation_store=operation_store, run_in_thread=run)

        resp = client.post(
            _run_path(operation_id), json=_task_body(), headers={"Authorization": "Bearer t"}
        )

        assert resp.status_code == 503
        assert "upstream SDMX call failed" not in resp.text
        # `run_operation` releases a transient failure itself; this stub never did.
        assert operation_store.get(operation_id).state == "running"

    def test_deterministic_failure_calls_fail_and_returns_200(self):
        operation_store = _operation_store()
        operation_id = _submit(operation_store)

        def run(*, operation, deps, operation_store, **_) -> None:
            operation_store.fail(
                operation.id,
                attempt=operation.attempt_count,
                refusal_code="member_not_resolvable",
                retryable=False,
            )

        client = _client(operation_store=operation_store, run_in_thread=run)

        resp = client.post(
            _run_path(operation_id), json=_task_body(), headers={"Authorization": "Bearer t"}
        )

        assert resp.status_code == 200
        assert resp.json() == {"status": "failed"}
        stored = operation_store.get(operation_id)
        assert stored.state == "failed"
        assert stored.refusal_code == "member_not_resolvable"

    def test_a_run_that_lost_its_fence_is_200_superseded(self):
        operation_store = _operation_store()
        operation_id = _submit(operation_store)

        def run(*, operation, deps, operation_store, **_) -> None:
            raise OperationSuperseded("a newer attempt owns the row")

        client = _client(operation_store=operation_store, run_in_thread=run)

        resp = client.post(
            _run_path(operation_id), json=_task_body(), headers={"Authorization": "Bearer t"}
        )

        assert resp.status_code == 200
        assert resp.json() == {"status": "superseded"}

    def test_unexpected_crash_is_500_and_leaves_the_claim_until_its_lease_ends(self):
        operation_store = _operation_store()
        operation_id = _submit(operation_store)

        def run(*, operation, deps, operation_store, **_) -> None:
            raise RuntimeError("unexpected bug")

        client = _client(operation_store=operation_store, run_in_thread=run)

        resp = client.post(
            _run_path(operation_id), json=_task_body(), headers={"Authorization": "Bearer t"}
        )

        assert resp.status_code == 500
        assert operation_store.get(operation_id).state == "running"


def _transient_run(
    *, operation: Operation, deps: object, operation_store: OperationStore, **kwargs: object
) -> None:
    """`run_operation`'s transient path: release and raise before the last attempt, fail the
    row retryable on it."""
    if kwargs["is_final_attempt"]:
        operation_store.fail(
            operation.id,
            attempt=operation.attempt_count,
            refusal_code="internal_error",
            retryable=True,
        )
        return
    operation_store.release(operation.id, attempt=operation.attempt_count)
    raise OperationTransientFailure()


class _FailingRetries:
    def __init__(self) -> None:
        self.calls = 0

    def enqueue_retry(self, **_: object) -> None:
        self.calls += 1
        raise TimeoutError("create_task deadline exceeded")


class _MovedOnRelease(LiveOperationStore):
    """Fails the row at the releasing attempt just before releasing it, as a concurrent
    writer would, so the release returns `None`."""

    @override
    def release(self, id: str, *, attempt: int) -> Operation | None:
        self.fail(id, attempt=attempt, refusal_code="internal_error", retryable=True)
        return super().release(id, attempt=attempt)


def _deliver(client: TestClient, operation_id: str, *, submission_count: int = 0):
    """One delivery of a task's first dispatch, as each retry task's is."""
    return client.post(
        _run_path(operation_id),
        json=_task_body(submission_count),
        headers={"Authorization": "Bearer t", "X-CloudTasks-TaskRetryCount": "0"},
    )


def _requeue_run(
    *, operation: Operation, deps: object, operation_store: OperationStore, **_: object
) -> None:
    """A run that hands its row to a later delivery, as a move facts sweep that yields does."""
    requeued = operation_store.resubmit(operation.id, attempt=operation.attempt_count)
    assert requeued is not None
    raise OperationRequeued(submission_count=requeued.submission_count, delay_seconds=30)


class TestRequeue:
    def test_requeued_runs_schedule_each_new_submission_and_spend_no_attempts(self):
        operation_store = _operation_store()
        operation_id = _submit(operation_store)
        retries = FakeTaskClient()
        outcomes = iter([_requeue_run, _requeue_run, _requeue_run, _complete_run])

        def run(**kwargs) -> None:
            next(outcomes)(**kwargs)

        client = _client(
            operation_store=operation_store,
            run_in_thread=run,
            retry_client=retries,
            max_attempts=2,
        )

        answers = [
            _deliver(client, operation_id, submission_count=count).json() for count in range(4)
        ]

        assert answers == [{"status": "requeued"}] * 3 + [{"status": "done"}]
        assert retries.retries == [(operation_id, count, 0, 30) for count in (1, 2, 3)]
        assert operation_store.get(operation_id).dispatched_at is not None

    def test_a_requeue_whose_scheduled_create_fails_creates_its_first_delivery_at_once(self):
        operation_store = _operation_store()
        operation_id = _submit(operation_store)
        retries = _UnschedulableTaskClient()

        client = _client(
            operation_store=operation_store,
            run_in_thread=_requeue_run,
            retry_client=retries,
        )

        answer = _deliver(client, operation_id).json()

        assert answer == {"status": "requeued"}
        assert retries.enqueued == [(operation_id, 1)]
        assert (requeued := operation_store.get(operation_id)) is not None
        assert requeued.dispatched_at is not None


class _UnschedulableTaskClient(FakeTaskClient):
    """A task client whose scheduled creates fail and whose first-delivery creates succeed."""

    def enqueue_retry(self, **_: object) -> None:
        raise TimeoutError("the scheduled create never returned")


class TestTransientRetry:
    """A transient failure that released its row schedules the next run as a new task and
    answers 200, and the row's claim count caps the runs across tasks."""

    def test_a_released_failure_schedules_a_retry_task_and_answers_200(self):
        operation_store = _operation_store()
        operation_id = _submit(operation_store)
        retries = FakeTaskClient()
        client = _client(
            operation_store=operation_store, run_in_thread=_transient_run, retry_client=retries
        )

        resp = _deliver(client, operation_id)

        assert (resp.status_code, resp.json()) == (200, {"status": "retrying"})
        assert retries.retries == [(operation_id, 0, 1, _RETRY_DELAY_SECONDS)]
        assert operation_store.get(operation_id).state == "pending"

    def test_the_retry_task_claims_the_released_row_and_completes_it(self):
        operation_store = _operation_store()
        operation_id = _submit(operation_store)
        retries = FakeTaskClient()
        outcomes = iter([_transient_run, _complete_run])

        def run(**kwargs) -> None:
            next(outcomes)(**kwargs)

        client = _client(operation_store=operation_store, run_in_thread=run, retry_client=retries)

        first = _deliver(client, operation_id)
        retried = _deliver(client, operation_id)

        assert first.json() == {"status": "retrying"}
        assert (retried.status_code, retried.json()) == (200, {"status": "done"})
        assert retries.retries == [(operation_id, 0, 1, _RETRY_DELAY_SECONDS)]

    def test_three_transient_failures_across_retry_tasks_fail_the_row_retryable(self):
        operation_store = _operation_store()
        operation_id = _submit(operation_store)
        retries = FakeTaskClient()
        client = _client(
            operation_store=operation_store,
            run_in_thread=_transient_run,
            retry_client=retries,
            max_attempts=3,
        )

        answers = [_deliver(client, operation_id).json() for _ in range(3)]

        assert answers == [{"status": "retrying"}, {"status": "retrying"}, {"status": "failed"}]
        assert [(generation, delay) for _, _, generation, delay in retries.retries] == [
            (1, _RETRY_DELAY_SECONDS),
            (2, _RETRY_LATER_DELAY_SECONDS),
        ]
        stored = operation_store.get(operation_id)
        assert (stored.state, stored.refusal_code, stored.retryable) == (
            "failed",
            "internal_error",
            True,
        )

    def test_a_claim_past_the_cap_fails_the_row_without_running(self):
        """A retry task redelivered by the queue after its run crashed claims a fourth time."""
        operation_store = _operation_store()
        operation_id = _submit(operation_store)
        for attempt in (1, 2, 3):
            operation_store.claim(
                operation_id, submission_count=0, lease_seconds=1_500, final_delivery=False
            )
            operation_store.release(operation_id, attempt=attempt)
        ran: list[int] = []
        client = _client(
            operation_store=operation_store,
            run_in_thread=lambda **kw: ran.append(1),
            retry_client=FakeTaskClient(),
            max_attempts=3,
        )

        resp = client.post(
            _run_path(operation_id),
            json=_task_body(),
            headers={"Authorization": "Bearer t", "X-CloudTasks-TaskRetryCount": "1"},
        )

        assert (resp.status_code, resp.json()) == (200, {"status": "failed"})
        assert ran == []
        stored = operation_store.get(operation_id)
        assert (stored.state, stored.retryable) == ("failed", True)

    def test_a_count_an_older_reset_left_behind_still_gives_three_runs(self):
        """An image older than `submission_attempts_of` resets by incrementing
        `submission_count` alone, leaving the earlier submission's count on the row."""
        fake = FakeOperationDatasetStore()
        operation_store = LiveOperationStore(store=fake)
        operation_id = _submit(operation_store)
        operation_store.claim(
            operation_id, submission_count=0, lease_seconds=1_500, final_delivery=False
        )
        with fake.transaction() as tx:
            tx.execute(
                "UPDATE datasets.operation SET state = 'pending', claimed_at = NULL, "
                "lease_seconds = NULL, submission_attempts = 2, "
                "submission_count = submission_count + 1 WHERE id = %s",
                (operation_id,),
            )
        retries = FakeTaskClient()
        client = _client(
            operation_store=operation_store,
            run_in_thread=_transient_run,
            retry_client=retries,
            max_attempts=3,
        )

        answers = [_deliver(client, operation_id, submission_count=1).json() for _ in range(3)]

        assert answers == [{"status": "retrying"}, {"status": "retrying"}, {"status": "failed"}]
        assert [generation for _, _, generation, _ in retries.retries] == [1, 2]

    @pytest.mark.parametrize(
        ("earlier_claims", "retry_count", "final"),
        [
            pytest.param(1, 1, False, id="both-at-second-run"),
            pytest.param(0, 2, True, id="header-ahead"),
            pytest.param(2, 0, True, id="row-ahead"),
            pytest.param(1, 0, False, id="row-below-cap"),
        ],
    )
    def test_the_last_run_is_the_larger_of_the_header_and_the_row_count(
        self, earlier_claims: int, retry_count: int, final: bool
    ):
        operation_store = _operation_store()
        operation_id = _submit(operation_store)
        for attempt in range(1, earlier_claims + 1):
            operation_store.claim(
                operation_id, submission_count=0, lease_seconds=1_500, final_delivery=False
            )
            operation_store.release(operation_id, attempt=attempt)
        captured: dict[str, object] = {}

        def run(*, operation, is_final_attempt, **kwargs) -> None:
            captured["is_final_attempt"] = is_final_attempt
            _complete_run(operation=operation, **kwargs)

        client = _client(operation_store=operation_store, run_in_thread=run, max_attempts=3)

        resp = client.post(
            _run_path(operation_id),
            json=_task_body(),
            headers={
                "Authorization": "Bearer t",
                "X-CloudTasks-TaskRetryCount": str(retry_count),
            },
        )

        assert resp.status_code == 200
        assert captured["is_final_attempt"] is final
        assert operation_store.get(operation_id).final_delivery is final

    def test_a_crash_on_the_last_allowed_run_is_final_and_its_redelivery_fails_the_row(self):
        """The third run crashes, so the poll may fail the row once its lease ends, and the
        queue's redelivery claims a fourth time and fails it without running."""
        now_box = {"t": datetime.now(UTC)}
        operation_store = LiveOperationStore(
            store=FakeOperationDatasetStore(), now=lambda: now_box["t"]
        )
        operation_id = _submit(operation_store)
        ran: list[bool] = []

        def run(*, is_final_attempt, **kwargs) -> None:
            ran.append(is_final_attempt)
            if len(ran) == 3:
                raise RuntimeError("unexpected bug")
            _transient_run(is_final_attempt=is_final_attempt, **kwargs)

        client = _client(
            operation_store=operation_store,
            run_in_thread=run,
            retry_client=FakeTaskClient(),
            max_attempts=3,
        )
        answers = [_deliver(client, operation_id).status_code for _ in range(3)]
        crashed = operation_store.get(operation_id)
        now_box["t"] += timedelta(seconds=LEASE_SECONDS + 1)

        redelivered = client.post(
            _run_path(operation_id),
            json=_task_body(),
            headers={"Authorization": "Bearer t", "X-CloudTasks-TaskRetryCount": "1"},
        )

        assert answers == [200, 200, 500]
        assert ran == [False, False, True]
        assert (crashed.state, crashed.final_delivery) == ("running", True)
        deadline = timedelta(seconds=DatasetsBuildSettings().operation_deadline_seconds)
        assert crashed.abandoned(now_box["t"], deadline=deadline)
        assert (redelivered.status_code, redelivered.json()) == (200, {"status": "failed"})
        assert len(ran) == 3
        stored = operation_store.get(operation_id)
        assert (stored.state, stored.retryable) == ("failed", True)

    def test_a_crashed_run_schedules_nothing_and_leaves_its_lease_to_the_queue(self):
        operation_store = _operation_store()
        operation_id = _submit(operation_store)
        retries = FakeTaskClient()

        def run(**_: object) -> None:
            raise RuntimeError("unexpected bug")

        client = _client(operation_store=operation_store, run_in_thread=run, retry_client=retries)

        resp = _deliver(client, operation_id)

        assert resp.status_code == 500
        assert retries.retries == []
        assert operation_store.get(operation_id).state == "running"

    @pytest.mark.parametrize("moved_on", ["done", "resubmitted"])
    def test_a_retry_for_a_row_that_moved_on_answers_200_without_running(self, moved_on):
        operation_store = _operation_store()
        operation_id = _submit(operation_store)
        retries = FakeTaskClient()
        ran: list[int] = []

        def run(**kwargs) -> None:
            if not ran:
                ran.append(1)
                _transient_run(**kwargs)
                return
            ran.append(2)

        client = _client(operation_store=operation_store, run_in_thread=run, retry_client=retries)
        assert _deliver(client, operation_id).json() == {"status": "retrying"}
        claimed = operation_store.claim(
            operation_id, submission_count=0, lease_seconds=1_500, final_delivery=False
        )
        assert claimed is not None
        if moved_on == "done":
            _complete_run(operation=claimed, deps=None, operation_store=operation_store)
        else:
            operation_store.fail(
                operation_id,
                attempt=claimed.attempt_count,
                refusal_code="internal_error",
                retryable=True,
            )
            _submit(operation_store)

        resp = _deliver(client, operation_id)

        expected = {"done": "done", "resubmitted": "superseded"}[moved_on]
        assert (resp.status_code, resp.json()) == (200, {"status": expected})
        assert ran == [1]

    def test_a_failed_retry_create_answers_503_for_the_queue_to_retry(
        self, caplog: pytest.LogCaptureFixture
    ):
        operation_store = _operation_store()
        operation_id = _submit(operation_store)
        retries = _FailingRetries()
        client = _client(
            operation_store=operation_store, run_in_thread=_transient_run, retry_client=retries
        )

        with caplog.at_level(logging.WARNING, logger="dfo_apis.datasets.doors.worker.app"):
            resp = _deliver(client, operation_id)

        assert resp.status_code == 503
        assert retries.calls == 1
        assert operation_store.get(operation_id).state == "pending"
        warned = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warned) == 1
        assert warned[0].args == (operation_id, _SUBJECT_ID)

    def test_a_failed_catalogue_read_schedules_a_retry_too(self):
        operation_store = _operation_store()
        operation_id = _submit(operation_store)
        retries = FakeTaskClient()
        client = _client(
            operation_store=operation_store,
            retry_client=retries,
            catalogue=_catalogue_service(
                FakeCatalogue(build_id="loaded-build"), OSError("bucket unreachable")
            ),
        )

        resp = _deliver(client, operation_id)

        assert (resp.status_code, resp.json()) == (200, {"status": "retrying"})
        assert retries.retries == [(operation_id, 0, 1, _RETRY_DELAY_SECONDS)]

    def test_a_release_that_finds_the_row_moved_on_schedules_nothing(self):
        """The catalogue read fails while another write ends the row, so the release finds
        it no longer this attempt's."""
        operation_store = _MovedOnRelease(store=FakeOperationDatasetStore())
        operation_id = _submit(operation_store)
        retries = FakeTaskClient()
        client = _client(
            operation_store=operation_store,
            retry_client=retries,
            catalogue=_catalogue_service(
                FakeCatalogue(build_id="loaded-build"), OSError("bucket unreachable")
            ),
        )

        resp = _deliver(client, operation_id)

        assert (resp.status_code, resp.json()) == (200, {"status": "superseded"})
        assert retries.retries == []
        assert operation_store.get(operation_id).state == "failed"

    def test_the_claim_line_names_the_subject_kind_and_attempt(
        self, caplog: pytest.LogCaptureFixture
    ):
        operation_store = _operation_store()
        operation_id = _submit(operation_store)
        client = _client(operation_store=operation_store)

        with caplog.at_level(logging.INFO, logger="dfo_apis.datasets.doors.worker.app"):
            _deliver(client, operation_id)

        claim_lines = [r.args for r in caplog.records if "claimed operation" in r.msg]
        assert claim_lines == [(operation_id, _SUBJECT_ID, "definition", 1, 5, 0)]


class TestFinalAttempt:
    """The route's own `is_final_attempt`/`deadline` wiring into
    `run_in_thread` and the `final_delivery` it stores with the claim, both
    computed from `X-CloudTasks-TaskRetryCount` against `max_attempts`.
    `run_operation`'s own behavior once it receives `is_final_attempt` is
    `test_worker.py`'s concern, not this module's.
    """

    def test_missing_retry_count_header_is_attempt_zero_not_final(self):
        operation_store = _operation_store()
        operation_id = _submit(operation_store)
        captured: dict[str, object] = {}

        def run(*, operation, deps, operation_store, deadline, is_final_attempt) -> None:
            captured["deadline"] = deadline
            captured["is_final_attempt"] = is_final_attempt
            captured["final_delivery"] = operation.final_delivery
            operation_store.complete(
                operation.id,
                attempt=operation.attempt_count,
                subject_id=_SUBJECT_ID,
                content_version="cv_1",
                confirmed_at=_CONFIRMED_AT,
                family=UNKNOWN_FAMILY,
                basis=TEST_BASIS,
            )

        client = _client(operation_store=operation_store, run_in_thread=run, max_attempts=5)

        resp = client.post(
            _run_path(operation_id), json=_task_body(), headers={"Authorization": "Bearer t"}
        )

        assert resp.status_code == 200
        assert captured["is_final_attempt"] is False
        assert captured["final_delivery"] is False
        remaining = cast(float, captured["deadline"]) - time.monotonic()
        assert RUN_DEADLINE_SECONDS - 60 < remaining <= RUN_DEADLINE_SECONDS

    def test_a_claim_whose_round_trip_took_100_s_leaves_100_s_less(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        """The deadline counts from before the claim call, so the time the claim took to answer
        comes off the run."""
        operation_store = _operation_store()
        operation_id = _submit(operation_store)
        monotonic = {"t": 1_000.0}
        monkeypatch.setattr(worker_app, "monotonic", lambda: monotonic["t"])
        claim = operation_store.claim

        def slow_claim(*args: object, **kwargs: object) -> Operation | None:
            claimed = claim(*args, **kwargs)
            monotonic["t"] += 100
            return claimed

        monkeypatch.setattr(operation_store, "claim", slow_claim)
        captured: dict[str, float] = {}

        def run(*, operation, deps, operation_store, deadline, is_final_attempt) -> None:
            captured["remaining"] = deadline - monotonic["t"]
            _complete_run(operation=operation, deps=deps, operation_store=operation_store)

        client = _client(operation_store=operation_store, run_in_thread=run)

        resp = client.post(
            _run_path(operation_id), json=_task_body(), headers={"Authorization": "Bearer t"}
        )

        assert resp.status_code == 200
        assert RUN_DEADLINE_SECONDS - 101 < captured["remaining"] <= RUN_DEADLINE_SECONDS - 100

    @pytest.mark.parametrize("behind", [0, 150])
    def test_the_work_deadline_is_the_same_whatever_this_processs_clock(self, behind: int):
        """The deadline counts from the claim on the store's clock at the claim, so a worker
        whose clock is 150 s behind the database's runs to the same deadline."""
        operation_store = LiveOperationStore(
            store=FakeOperationDatasetStore(
                clock=lambda: datetime.now(UTC) + timedelta(seconds=behind)
            ),
        )
        operation_id = _submit(operation_store)
        captured: dict[str, float] = {}

        def run(*, operation, deps, operation_store, deadline, is_final_attempt) -> None:
            captured["remaining"] = deadline - time.monotonic()
            _complete_run(operation=operation, deps=deps, operation_store=operation_store)

        client = _client(operation_store=operation_store, run_in_thread=run)

        resp = client.post(
            _run_path(operation_id), json=_task_body(), headers={"Authorization": "Bearer t"}
        )

        assert resp.status_code == 200
        assert RUN_DEADLINE_SECONDS - 60 < captured["remaining"] <= RUN_DEADLINE_SECONDS

    def test_a_poll_past_the_work_deadline_leaves_the_run_its_lease_for_the_final_writes(self):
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

    def test_retry_count_below_max_minus_one_is_not_final(self):
        operation_store = _operation_store()
        operation_id = _submit(operation_store)
        captured: dict[str, object] = {}

        def run(*, operation, deps, operation_store, deadline, is_final_attempt) -> None:
            captured["is_final_attempt"] = is_final_attempt
            operation_store.complete(
                operation.id,
                attempt=operation.attempt_count,
                subject_id=_SUBJECT_ID,
                content_version="cv_1",
                confirmed_at=_CONFIRMED_AT,
                family=UNKNOWN_FAMILY,
                basis=TEST_BASIS,
            )

        client = _client(operation_store=operation_store, run_in_thread=run, max_attempts=5)

        resp = client.post(
            _run_path(operation_id),
            json=_task_body(),
            headers={"Authorization": "Bearer t", "X-CloudTasks-TaskRetryCount": "3"},
        )

        assert resp.status_code == 200
        assert captured["is_final_attempt"] is False

    def test_retry_count_at_max_minus_one_is_final(self):
        operation_store = _operation_store()
        operation_id = _submit(operation_store)
        captured: dict[str, object] = {}

        def run(*, operation, deps, operation_store, deadline, is_final_attempt) -> None:
            captured["is_final_attempt"] = is_final_attempt
            captured["final_delivery"] = operation.final_delivery
            operation_store.complete(
                operation.id,
                attempt=operation.attempt_count,
                subject_id=_SUBJECT_ID,
                content_version="cv_1",
                confirmed_at=_CONFIRMED_AT,
                family=UNKNOWN_FAMILY,
                basis=TEST_BASIS,
            )

        client = _client(operation_store=operation_store, run_in_thread=run, max_attempts=5)

        resp = client.post(
            _run_path(operation_id),
            json=_task_body(),
            headers={"Authorization": "Bearer t", "X-CloudTasks-TaskRetryCount": "4"},
        )

        assert resp.status_code == 200
        assert captured["is_final_attempt"] is True
        assert captured["final_delivery"] is True

    def test_retry_count_past_max_minus_one_is_still_final(self):
        """Cloud Tasks itself never dispatches past max_attempts, but a
        malformed or stale header should not read as "not final" and
        answer 503 for a retry that will never come."""
        operation_store = _operation_store()
        operation_id = _submit(operation_store)
        captured: dict[str, object] = {}

        def run(*, operation, deps, operation_store, deadline, is_final_attempt) -> None:
            captured["is_final_attempt"] = is_final_attempt
            operation_store.complete(
                operation.id,
                attempt=operation.attempt_count,
                subject_id=_SUBJECT_ID,
                content_version="cv_1",
                confirmed_at=_CONFIRMED_AT,
                family=UNKNOWN_FAMILY,
                basis=TEST_BASIS,
            )

        client = _client(operation_store=operation_store, run_in_thread=run, max_attempts=5)

        resp = client.post(
            _run_path(operation_id),
            json=_task_body(),
            headers={"Authorization": "Bearer t", "X-CloudTasks-TaskRetryCount": "99"},
        )

        assert resp.status_code == 200
        assert captured["is_final_attempt"] is True

    def test_unparseable_retry_count_header_reads_as_zero(self):
        operation_store = _operation_store()
        operation_id = _submit(operation_store)
        captured: dict[str, object] = {}

        def run(*, operation, deps, operation_store, deadline, is_final_attempt) -> None:
            captured["is_final_attempt"] = is_final_attempt
            operation_store.complete(
                operation.id,
                attempt=operation.attempt_count,
                subject_id=_SUBJECT_ID,
                content_version="cv_1",
                confirmed_at=_CONFIRMED_AT,
                family=UNKNOWN_FAMILY,
                basis=TEST_BASIS,
            )

        client = _client(operation_store=operation_store, run_in_thread=run, max_attempts=5)

        resp = client.post(
            _run_path(operation_id),
            json=_task_body(),
            headers={"Authorization": "Bearer t", "X-CloudTasks-TaskRetryCount": "not-a-number"},
        )

        assert resp.status_code == 200
        assert captured["is_final_attempt"] is False


class TestLiveDefinitionDepsConstruction:
    """`live_deps_factory` is the pure assembly step the
    worker's own `lifespan` calls once its live sub-dependencies (graph,
    SDMX, store, artifact store, coverage) are built.
    Exercised here directly, with cheap stand-ins for those sub-
    dependencies, since none of them do any I/O merely by being
    constructed or referenced."""

    _semaphore = ByteLedger.single(2**20)

    def _factory(self):
        return live_deps_factory(
            store=FakeOperationDatasetStore(),
            graph=cast(GraphReader, object()),
            sdmx=SdmxClient(base_url="https://example.org"),
            artifact_store=cast(ArtifactStore, object()),
            coverage=cast(ServedCoverage, object()),
            materialise_ledger=self._semaphore,
        )

    def _deps(self):
        return self._factory()(code_index=get_index())

    def test_ceiling_is_the_configured_raw_fetch_guard(self):
        """The same `dfo_apis.datasets.wire.models.publish.MAX_ROWS` the mint/
        definition doors build their own `DefinitionDeps` from, not the
        worker's own hardcoded `1_000_000`."""
        assert self._deps().ceiling == _MATERIALISE_RAW_FETCH_GUARD_ROWS

    def test_member_concurrency_is_the_configured_setting(self):
        """The same `DATASETS_MINT_MEMBER_MAX_CONCURRENCY` `sync_estimate`
        prices `lanes` from for the same request, not the worker's own
        hardcoded `8`, so the worker's own dispatch concurrency can never
        diverge from what admission priced."""
        assert (
            self._deps().member_concurrency == DatasetsBuildSettings().mint_member_max_concurrency
        )

    def test_materialisation_takes_the_process_semaphore(self):
        """The worker takes a materialise permit, as the doors do."""
        assert self._deps().materialise_ledger is self._semaphore

    def test_runs_fold_to_the_worker_ceiling(self):
        """A run holds one frame at a time, so it folds up to the worker's ceiling, past the
        serving surface's, which a shared ledger class cap bounds."""
        settings = DatasetsBuildSettings()

        folds = self._deps().settings.groupby_fold_max_rows

        assert folds == settings.worker_groupby_fold_max_rows > settings.groupby_fold_max_rows

    def test_the_factory_holds_no_code_index(self):
        """Each run completes the factory with the index its own bindings read, so the
        long-lived factory pins no index across a release swap."""
        factory = self._factory()
        index = get_index()

        assert "code_index" not in factory.keywords
        assert factory(code_index=index).code_index is index

    def test_runs_share_the_process_rebuild_flights(self):
        """One head-advancing rebuild per subject at a time holds across the process's runs."""
        factory = self._factory()
        index = get_index()

        assert factory(code_index=index).rebuilds is factory(code_index=index).rebuilds

    def test_snapshot_reader_is_live(self):
        """`run_operation` reads artifact locations through it before completing a row."""
        assert isinstance(self._deps().snapshot_reader, LiveSnapshotReader)

    def test_runs_record_the_surface_build_and_capability_version(self, monkeypatch):
        """A worker run records and stamps the release that produced it, as the API does."""
        monkeypatch.setenv("DFO_BUILD_COMMIT", "abc123")

        deps = self._deps()

        assert (deps.materialiser_build, deps.capability_version) == (
            "abc123",
            DATASETS_CAPABILITY_VERSION,
        )


def _job(*, state: OperationState = "pending", submission_count: int = 0) -> Job:
    return Job(
        id="job_01JF3ZZZZZZZZZZZZZZZZZZZZZ",
        kind="build",
        dataset="spec_" + "d" * 32,
        fingerprint="f" * 64,
        mode="latest",
        build_rule="r1",
        state=state,
        estimate=Estimate(rows=500_000, requests=12),
        rows_written=0,
        memory_fraction=None,
        attempt_count=0,
        oom_attempts=0,
        claimed_at=None,
        lease_seconds=None,
        final_delivery=None,
        submission_count=submission_count,
        dispatched_at=None,
        submitted_at=_CONFIRMED_AT,
        priority="foreground",
        caller=None,
        inputs=None,
        problem=None,
        result_version=None,
        created_at=_CONFIRMED_AT,
        updated_at=_CONFIRMED_AT,
        deferrals=0,
        waiting_on=None,
        read_at=_CONFIRMED_AT,
    )


class _FakeJobStore:
    """Holds one job and the jobs that wait on it. `claim` takes a pending one of the task's
    submission and of the kinds it is given, and `fail` ends a running one of the claimed
    attempt."""

    def __init__(self, job: Job, *, waiting: tuple[Job, ...] = ()) -> None:
        self.job = job
        self.waiting = list(waiting)
        self.failed: list[tuple[str, int, Mapping[str, object]]] = []

    def claim(
        self, id: str, *, submission_count: int, kinds: Collection[str] | None = None
    ) -> Job | None:
        job = self.job
        if id != job.id or job.state != "pending" or job.submission_count != submission_count:
            return None
        if kinds is not None and job.kind not in kinds:
            return None
        self.job = replace(job, state="running", attempt_count=job.attempt_count + 1)
        return self.job

    def fail(self, id: str, *, attempt: int, problem: Mapping[str, object]) -> Job | None:
        if self.job.state != "running" or attempt != self.job.attempt_count:
            return None
        self.failed.append((id, attempt, problem))
        self.job = replace(self.job, state="failed", problem=problem)
        return self.job

    def get(self, id: str) -> Job | None:
        return self.job if id == self.job.id else None

    def waiters(self, id: str) -> list[Job]:
        return [job for job in self.waiting if job.waiting_on == id]


class _Services:
    """The `BuildServices` the route hands a runner, recording what it dispatches."""

    def __init__(self) -> None:
        self.dispatched: list[str] = []

    def dispatch(self, job: Job) -> None:
        self.dispatched.append(job.id)


_DEPS = object()
_SERVICES = _Services()
_BUILD_CALLS: list[tuple[str, int, object, object, Release]] = []


def _failing_build(*, job: Job, job_store: JobStore, deps: object, services: object) -> None:
    """Records what the route passed, under the release it bound, then fails the job."""
    _BUILD_CALLS.append((job.id, job.attempt_count, deps, services, current_release()))
    job_store.fail(job.id, attempt=job.attempt_count, problem=INTERNAL_ERROR)


class TestV2Jobs:
    def _post(self, job_store: _FakeJobStore, *, submission_count: int = 0):
        ran: list[str] = []
        _BUILD_CALLS.clear()
        _SERVICES.dispatched.clear()
        client = TestClient(
            build_worker_app(
                operation_store=_operation_store(),
                deps=cast(DefinitionDeps, _DEPS),
                oidc_verifier=FakeOidcVerifier(),
                worker_url=_WORKER_URL,
                worker_invoker_service_account=_INVOKER,
                run_in_thread=lambda **kwargs: ran.append(kwargs["operation"].id),
                job_store=cast(JobStore, job_store),
                job_runners={"build": _failing_build},
                build_services=cast(BuildServices, _SERVICES),
            )
        )
        resp = client.post(
            _run_path(job_store.job.id),
            json=_task_body(submission_count),
            headers={"Authorization": "Bearer t"},
        )
        assert ran == []
        return resp

    def test_a_build_job_runs_its_kinds_entry_point_with_the_runs_deps_and_services(self):
        job_store = _FakeJobStore(_job())

        resp = self._post(job_store)

        assert (resp.status_code, resp.json()) == (200, {"status": "failed"})
        ((job_id, attempt, deps, services, release),) = _BUILD_CALLS
        assert (job_id, attempt, deps, services) == (job_store.job.id, 1, _DEPS, _SERVICES)
        assert release.release_id
        assert job_store.failed == [(job_store.job.id, 1, INTERNAL_ERROR)]

    @pytest.mark.parametrize(
        ("job", "submission_count", "status"),
        [
            pytest.param(_job(state="failed"), 0, "failed", id="terminal"),
            pytest.param(_job(submission_count=2), 1, "superseded", id="earlier-submission"),
        ],
    )
    def test_a_job_it_cannot_claim_is_200_and_runs_nothing(self, job, submission_count, status):
        job_store = _FakeJobStore(job)

        resp = self._post(job_store, submission_count=submission_count)

        assert (resp.status_code, resp.json()) == (200, {"status": status})
        assert job_store.failed == []

    def test_a_delivery_that_finds_its_job_failed_dispatches_the_jobs_waiting_on_it(self):
        """A claim whose settle of a lapsed lease fails the job at its attempt cap answers the
        failure and wakes the job's waiters, which no runner of the job will."""
        failed = _job(state="failed")
        waiter = replace(_job(), id="job_01JF3YYYYYYYYYYYYYYYYYYYYY", waiting_on=failed.id)
        job_store = _FakeJobStore(failed, waiting=(waiter,))

        resp = self._post(job_store)

        assert (resp.status_code, resp.json()) == (200, {"status": "failed"})
        assert _SERVICES.dispatched == [waiter.id]

    def test_a_job_is_claimed_after_the_release_and_catalogue_refresh(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        """The worker's services recheck only on `refresh`, so without it a worker that runs
        v2 jobs alone would build on its startup release for good."""
        job_store = _FakeJobStore(_job())
        seen: list[tuple[str, str]] = []

        def refresh(service: ReleaseService | CatalogueService, *, timeout: float) -> bool:
            seen.append((type(service).__name__, job_store.job.state))
            return True

        monkeypatch.setattr(ReleaseService, "refresh", refresh)
        monkeypatch.setattr(CatalogueService, "refresh", refresh)

        assert self._post(job_store).status_code == 200
        assert seen == [("ReleaseService", "pending"), ("CatalogueService", "pending")]
        assert len(_BUILD_CALLS) == 1

    def test_a_job_inside_a_live_lease_is_409(self):
        job_store = _FakeJobStore(_job(state="running"))

        assert self._post(job_store).status_code == 409

    @pytest.mark.parametrize("state", ["pending", "running"])
    def test_a_job_of_a_kind_no_entry_point_runs_is_200_unsupported_and_left_as_it_was(self, state):
        job = replace(_job(state=state), kind="xlsx")
        job_store = _FakeJobStore(job)

        resp = self._post(job_store)

        assert (resp.status_code, resp.json()) == (200, {"status": "unsupported"})
        assert (job_store.job, job_store.failed, _BUILD_CALLS) == (job, [], [])
