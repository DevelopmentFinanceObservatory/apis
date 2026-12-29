"""Pins worker-route authentication, submission-count validation, job claim outcomes and status
mapping, and the assembly of a run's dependencies (`live_deps_factory`). A successful route
response reports the job's stored state."""

from __future__ import annotations

import logging
from collections.abc import Collection, Mapping
from dataclasses import replace
from datetime import UTC, datetime
from typing import cast
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from dfo_apis.datasets.admission.ledger import ByteLedger
from dfo_apis.datasets.admission.oidc import OidcUnavailable
from dfo_apis.datasets.doors.worker import app as worker_app
from dfo_apis.datasets.doors.worker.app import (
    RUN_ROUTE_PATH,
    build_worker_app,
    live_deps_factory,
)
from dfo_apis.datasets.doors.worker.oidc import FakeOidcVerifier, OidcVerifier
from dfo_apis.datasets.execution.v2_jobs import JobRunner
from dfo_apis.datasets.models.recipe import MAX_ROWS as _MATERIALISE_RAW_FETCH_GUARD_ROWS
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.serving.builds.build import BuildServices
from dfo_apis.datasets.serving.operations.jobs import INTERNAL_ERROR, Job, JobKind, JobStore
from dfo_apis.datasets.serving.operations.lease import LEASE_SECONDS
from dfo_apis.datasets.serving.operations.store import OperationState
from dfo_apis.datasets.serving.operations.task_client import (
    DISPATCH_DEADLINE_SECONDS,
    LiveTaskClient,
)
from dfo_apis.datasets.serving.reads.definition_deps import DefinitionDeps
from dfo_apis.datasets.wire.version import DATASETS_CAPABILITY_VERSION
from dfo_apis.stores.artifacts.store import ArtifactStore
from dfo_apis.stores.dataset_records.snapshot import LiveSnapshotReader
from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from dfo_data_tools.indexes.binding.release import current_release
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.origin_catalogue.serving.service import CatalogueService
from dfo_data_tools.indexes.series_coverage.coverage_types import Estimate
from dfo_data_tools.indexes.series_coverage.shared import ServedCoverage
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.platform.telemetry.trace import continuing_cloud_trace, get_cloud_trace_id
from dfo_data_tools.release.serving.service import Release, ReleaseService
from tests.apis.datasets._operation_store import FakeOperationDatasetStore

_CONFIRMED_AT = datetime(2026, 1, 1, tzinfo=UTC)
_WORKER_URL = "https://worker.example.org"
_INVOKER = "worker-invoker@example.iam.gserviceaccount.com"
_UNKNOWN_JOB = "job_01JF3XXXXXXXXXXXXXXXXXXXXX"


def _run_path(job_id: str) -> str:
    return RUN_ROUTE_PATH.format(operation_id=job_id)


def _task_body(submission_count: int = 0) -> dict[str, object]:
    return {"operation_id": "ignored", "submission_count": submission_count}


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


_RUNNERS: dict[JobKind, JobRunner] = {"build": _failing_build}


def _client(job_store: _FakeJobStore, *, oidc_verifier: OidcVerifier | None = None) -> TestClient:
    return TestClient(
        build_worker_app(
            deps=cast(DefinitionDeps, _DEPS),
            oidc_verifier=oidc_verifier if oidc_verifier is not None else FakeOidcVerifier(),
            worker_url=_WORKER_URL,
            worker_invoker_service_account=_INVOKER,
            job_store=cast(JobStore, job_store),
            job_runners=_RUNNERS,
            build_services=cast(BuildServices, _SERVICES),
        )
    )


class TestAuthorization:
    def _post(self, verifier: OidcVerifier, *, token: str = "anything"):
        return _client(_FakeJobStore(_job()), oidc_verifier=verifier).post(
            _run_path(_UNKNOWN_JOB),
            json=_task_body(),
            headers={"Authorization": f"Bearer {token}"},
        )

    def test_missing_bearer_token_is_401(self):
        resp = _client(_FakeJobStore(_job())).post(_run_path(_UNKNOWN_JOB))

        assert resp.status_code == 401

    def test_rejected_token_is_401(self):
        assert self._post(FakeOidcVerifier.rejecting()).status_code == 401

    def test_certificate_transport_outage_is_retryable(self):
        class UnavailableVerifier:
            def verify(self, token: str, *, audience: str, expected_email: str) -> None:
                raise OidcUnavailable()

        response = self._post(UnavailableVerifier())

        assert response.status_code == 503
        assert response.headers["retry-after"] == "1"

    @pytest.mark.parametrize(
        ("token", "status"),
        [
            pytest.param("wrong-token", 401, id="outside-the-accepted-set"),
            # The accepted token reaches the claim, which finds no such job.
            pytest.param("good-token", 404, id="accepted"),
        ],
    )
    def test_only_an_accepted_token_reaches_the_claim(self, token: str, status: int):
        verifier = FakeOidcVerifier(valid_tokens=frozenset({"good-token"}))

        assert self._post(verifier, token=token).status_code == status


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
        job_store = _FakeJobStore(_job())

        resp = _client(job_store).post(
            _run_path(job_store.job.id), json=_task_body(), headers={"Authorization": "Bearer t"}
        )

        assert resp.status_code == 200
        cap = worker_app.REFRESH_TIMEOUT_SECONDS
        assert waits == [("release", cap), ("catalogue", cap - 50)]
        assert cap + LEASE_SECONDS < DISPATCH_DEADLINE_SECONDS


class TestRefusedTasks:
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
        job_store = _FakeJobStore(_job())

        with caplog.at_level(logging.ERROR):
            resp = _client(job_store).post(
                _run_path(job_store.job.id), json=body, headers={"Authorization": "Bearer t"}
            )

        assert resp.status_code == 400
        assert (job_store.job.state, job_store.job.attempt_count) == ("pending", 0)
        assert job_store.job.id in caplog.text

    def test_a_task_v1_left_in_the_queue_is_dropped_without_a_refresh(
        self, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An `op_` task has no runner. A 200 ends it, since any other status would have Cloud
        Tasks deliver it again."""

        def unreached(_service: ReleaseService, *, timeout: float) -> bool:
            pytest.fail("refreshed for a task it drops")

        monkeypatch.setattr(ReleaseService, "refresh", unreached)
        job_store = _FakeJobStore(_job())

        with caplog.at_level(logging.WARNING):
            resp = _client(job_store).post(
                _run_path("op_abc123"), json=_task_body(), headers={"Authorization": "Bearer t"}
            )

        assert (resp.status_code, resp.json()) == (200, {"status": "unsupported"})
        assert job_store.job.state == "pending"
        assert "op_abc123" in caplog.text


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
        """The same `dfo_apis.datasets.models.recipe.MAX_ROWS` the mint/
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

    def test_snapshot_reader_is_live(self):
        """A run reads stored versions through it."""
        assert isinstance(self._deps().snapshot_reader, LiveSnapshotReader)

    def test_runs_record_the_surface_build_and_capability_version(self, monkeypatch):
        """A worker run records and stamps the release that produced it, as the API does."""
        monkeypatch.setenv("DFO_BUILD_COMMIT", "abc123")

        deps = self._deps()

        assert (deps.materialiser_build, deps.capability_version) == (
            "abc123",
            DATASETS_CAPABILITY_VERSION,
        )


class TestV2Jobs:
    def _post(
        self,
        job_store: _FakeJobStore,
        *,
        submission_count: int = 0,
        headers: Mapping[str, str] | None = None,
    ):
        _BUILD_CALLS.clear()
        _SERVICES.dispatched.clear()
        return _client(job_store).post(
            _run_path(job_store.job.id),
            json=_task_body(submission_count),
            headers={**(headers or {}), "Authorization": "Bearer t"},
        )

    def test_a_build_job_runs_its_kinds_entry_point_with_the_runs_deps_and_services(self):
        job_store = _FakeJobStore(_job())

        resp = self._post(job_store)

        assert (resp.status_code, resp.json()) == (200, {"status": "failed"})
        ((job_id, attempt, deps, services, release),) = _BUILD_CALLS
        assert (job_id, attempt, deps, services) == (job_store.job.id, 1, _DEPS, _SERVICES)
        assert release.release_id
        assert job_store.failed == [(job_store.job.id, 1, INTERNAL_ERROR)]

    def test_a_run_has_the_trace_of_the_request_that_queued_it(self, monkeypatch):
        traces: list[str | None] = []

        def build(**kwargs) -> None:
            traces.append(get_cloud_trace_id())
            _failing_build(**kwargs)

        monkeypatch.setitem(_RUNNERS, "build", build)
        cloud_tasks = MagicMock()
        client = LiveTaskClient(
            client=cloud_tasks,
            queue="q",
            worker_url=_WORKER_URL,
            worker_invoker_service_account=_INVOKER,
        )
        job_store = _FakeJobStore(_job())
        with continuing_cloud_trace({"x-cloud-trace-context": "ab12" * 8}):
            client.enqueue(operation_id=job_store.job.id, submission_count=0)
        task = cloud_tasks.create_task.call_args.kwargs["request"]["task"]

        self._post(job_store, headers=task["http_request"]["headers"])

        assert traces == ["ab12" * 8]
        assert get_cloud_trace_id() is None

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
