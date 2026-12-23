"""Runs the API and worker ASGI apps with a fake task queue and shared stores.
Async and inline mints return the same manifest shape, apart from fresh version stamps."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from dfo_apis.datasets.admission.ledger import ByteLedger
from dfo_apis.datasets.doors.minting.definition import DefinitionDeps
from dfo_apis.datasets.doors.worker.app import build_worker_app
from dfo_apis.datasets.doors.worker.oidc import FakeOidcVerifier
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.serving.heads import current as heads_current
from dfo_apis.datasets.serving.heads import kinds
from dfo_apis.datasets.serving.operations.head_check import HEAD_CHECK_OPTIONS
from dfo_apis.datasets.serving.operations.store import LiveOperationStore, Operation
from dfo_apis.datasets.serving.operations.task_client import FakeTaskClient
from dfo_apis.datasets.versions.storage.head_store import LiveHeadStore
from dfo_apis.datasets.versions.storage.version_store import LiveVersionRecordWriter
from dfo_apis.stores.artifacts.inventory import LiveArtifactInventory
from dfo_apis.stores.database.clock import Clock, utc_now
from dfo_apis.stores.dataset_records.snapshot import EVERY_FACTS_ROW, LiveSnapshotReader
from dfo_apis.stores.specs.reader import LiveSpecReader
from dfo_apis.stores.specs.registry import LiveSpecRegistry
from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.series_coverage.coverage_types import Estimate
from dfo_data_tools.indexes.statvar_members.cache import MemberEnumerator
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from dfo_data_tools.materialise.reads.enrichment import EnrichmentLookup
from dfo_data_tools.materialise.vocabulary import window as window_module
from dfo_data_tools.release.serving.service import ReleaseService
from tests.apis.datasets._app_factories import make_client
from tests.apis.datasets._deps_doubles import ledger_of
from tests.apis.datasets._version_record_store import (
    FakeVersionRecordDatasetStore,
    block_dataset,
    lift_blocks,
    take_down,
)
from tests.apis.datasets.doors.minting.test_mint_statvar_set import (
    _CSV_BODY,
    _HAPPY_PATH_BODY,
    _coverage_service,
    _graph,
)
from tests.apis.datasets.doors.stored.test_pin_door import FakeArtifactReferenceWriter
from tests.apis.datasets.support.fixtures import FakeDatasetStore
from tests.apis.datasets.test_materialise_semaphore import (
    _PermitLog,
    _SwapBeforePermit,
    _swapping_release,
)
from tests.apis.datasets.test_snapshot_lifecycle import _InventoryRecordingArtifactStore
from tests.apis.search.support._fake_coverage import FakeCoverageService

_BASE_URL = "https://datacommons.one.org/core/api"
_WORKER_URL = "https://worker.example.org"
_INVOKER = "worker-invoker@example.iam.gserviceaccount.com"
_PRINCIPAL = "e2e-test-principal"


def _sdmx_transport(requests: list[httpx.Request], body: Callable[[], str] = lambda: _CSV_BODY):
    """Answers every SDMX request with `body()`, read per request so a test can change the
    data between runs."""

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            text=body(),
            headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"},
        )

    return httpx.MockTransport(handler)


def api_and_worker(
    *,
    graph,
    sdmx: Callable[[], SdmxClient],
    coverage: Callable[[], FakeCoverageService],
    worker_permits: ByteLedger | None = None,
    worker_release: ReleaseService | None = None,
    now: Clock = utc_now,
    deferred: list[Callable[[], None]] | None = None,
) -> tuple[TestClient, LiveOperationStore, list[tuple[str, int]]]:
    """The API app and a worker app sharing stores, head store and graph, as the two services
    do in deployment. The fake queue runs each enqueued operation on the worker inline and
    records it in the returned list. `worker_permits` replaces the worker's ledger of one build.
    `worker_release` is the graph release service each run binds from. Both apps and the
    the head and operation stores read `now`. With `deferred` the queue appends each run there for the test
    to call, so the 202 answers before the worker runs."""
    store = FakeDatasetStore()
    version_store = FakeVersionRecordDatasetStore()
    head_store = LiveHeadStore(store=version_store, now=now)
    # One database holds operations and heads, so the worker's fenced head advance reads the row.
    operation_store = LiveOperationStore(store=version_store, now=now)
    artifact_store = _InventoryRecordingArtifactStore(
        inventory=LiveArtifactInventory(store=version_store)
    )
    worker_deps = DefinitionDeps(
        registry=LiveSpecRegistry(store=store),
        spec_reader=LiveSpecReader(store=store),
        graph=graph,
        sdmx=sdmx(),
        artifact_store=artifact_store,
        materialiser_build="test-build",
        capability_version="dset_test",
        ceiling=1_000_000,
        member_concurrency=4,
        enumerator=MemberEnumerator(),
        enrichment=EnrichmentLookup(graph),
        code_index=get_index(),
        rate_cache=RateTableCache(),
        # The worker probes role-bearing facets from this index.
        coverage=FakeCoverageService(coverage().current()),
        version_writer=LiveVersionRecordWriter(store=version_store),
        snapshot_reader=LiveSnapshotReader(store=version_store, facts_stamp=EVERY_FACTS_ROW),
        head_store=head_store,
        # One build, as the worker's lifespan builds it, so a nested ask refuses the run.
        materialise_ledger=(worker_permits if worker_permits is not None else ledger_of(1)),
        head_recheck_interval=timedelta(seconds=DatasetsBuildSettings().head_recheck_seconds),
        head_max_age=timedelta(seconds=DatasetsBuildSettings().head_max_age_seconds),
        now=now,
    )
    worker_client = TestClient(
        build_worker_app(
            operation_store=operation_store,
            deps=worker_deps,
            oidc_verifier=FakeOidcVerifier(),
            worker_url=_WORKER_URL,
            worker_invoker_service_account=_INVOKER,
            release=worker_release,
        )
    )

    forwarded: list[tuple[str, int]] = []

    def _run(operation_id: str, submission_count: int) -> None:
        resp = worker_client.post(
            f"/internal/datasets/operations/{operation_id}/run",
            json={"operation_id": operation_id, "submission_count": submission_count},
            headers={"Authorization": "Bearer t"},
        )
        assert resp.status_code == 200, resp.text

    def _forward_to_worker(operation_id: str, submission_count: int) -> None:
        forwarded.append((operation_id, submission_count))
        if deferred is None:
            _run(operation_id, submission_count)
        else:
            deferred.append(lambda: _run(operation_id, submission_count))

    api_client = make_client(
        registry=LiveSpecRegistry(store=store),
        spec_reader=LiveSpecReader(store=store),
        graph=graph,
        sdmx=sdmx(),
        artifact_store=artifact_store,
        snapshot_reader=LiveSnapshotReader(store=version_store, facts_stamp=EVERY_FACTS_ROW),
        version_writer=LiveVersionRecordWriter(store=version_store),
        head_writer=head_store,
        reference_writer=FakeArtifactReferenceWriter(),
        operation_store=operation_store,
        task_client=FakeTaskClient(on_enqueue=_forward_to_worker),
        pin_allowed_principals=frozenset({_PRINCIPAL}),
        coverage=coverage(),
        now=now,
    )
    return api_client, operation_store, forwarded


def test_local_end_to_end_over_budget_mint_completes_through_the_worker(
    monkeypatch: pytest.MonkeyPatch,
):
    api_client, operation_store, forwarded = api_and_worker(
        graph=_graph(),
        sdmx=lambda: SdmxClient(base_url=_BASE_URL, transport=_sdmx_transport([])),
        coverage=_coverage_service,
    )

    # Force this mint over budget so it takes the worker path.
    monkeypatch.setattr(kinds.spec_id, "within_sync_budget", lambda estimate, **_: False)

    submitted = api_client.post("/api/datasets", json=_HAPPY_PATH_BODY)
    assert submitted.status_code == 202, submitted.text
    operation_id = submitted.json()["operation"]["operation_id"]
    assert submitted.headers["location"] == f"/api/datasets/operations/{operation_id}"

    # The fake queue runs the worker inline. Poll the API route as a client would.
    assert forwarded == [(operation_id, 0)]
    stored = operation_store.get(operation_id)
    assert stored is not None
    assert stored.state == "done"
    assert stored.dispatched_at is not None

    polled = api_client.get(f"/api/datasets/operations/{operation_id}")
    assert polled.status_code == 200, polled.text
    body = polled.json()
    assert body["operation"]["status"] == "done"
    assert "progress" not in body["operation"]
    manifest = body["manifest"]
    assert manifest["content_version"].startswith("cv_")
    assert manifest["definition"]["spec_id"].startswith("spec_")
    assert len(manifest["artifacts"]) >= 1
    assert stored.confirmed_at is not None
    assert (manifest["trace"]["served_from"], manifest["trace"]["confirmed_at"]) == (
        "materialise",
        stored.confirmed_at.isoformat(),
    )

    # Pin the completed operation's `(subject_id, content_version)` as for a sync mint.
    pin_resp = api_client.post(
        f"/api/datasets/{manifest['definition']['spec_id']}/{manifest['content_version']}/pin",
        json={"schema_version": 1, "artifact_digest": manifest["artifacts"][0]["artifact_digest"]},
        headers={"x-dfo-principal": _PRINCIPAL},
    )
    assert pin_resp.status_code == 200, pin_resp.text


def test_a_resubmit_after_the_head_aged_out_restarts_the_done_operation(
    monkeypatch: pytest.MonkeyPatch,
):
    """A done operation whose head then passes `head_max_age` answers the next submit with a
    fresh 202 that reads pending, and its poll reaches done with a manifest. Before, the submit
    returned the done row unchanged, so the 202 read done with nothing behind it."""
    clock = {"t": datetime(2026, 10, 24, tzinfo=UTC)}
    runs: list[Callable[[], None]] = []
    api_client, operation_store, forwarded = api_and_worker(
        graph=_graph(),
        sdmx=lambda: SdmxClient(base_url=_BASE_URL, transport=_sdmx_transport([])),
        coverage=_coverage_service,
        now=lambda: clock["t"],
        deferred=runs,
    )
    monkeypatch.setattr(kinds.spec_id, "within_sync_budget", lambda estimate, **_: False)

    first = api_client.post("/api/datasets", json=_HAPPY_PATH_BODY)
    assert first.status_code == 202, first.text
    runs.pop()()
    operation_id = first.json()["operation"]["operation_id"]
    done = operation_store.get(operation_id)
    assert done is not None and done.state == "done"

    clock["t"] += timedelta(seconds=DatasetsBuildSettings().head_max_age_seconds + 1)
    resubmitted = api_client.post("/api/datasets", json=_HAPPY_PATH_BODY)

    assert resubmitted.status_code == 202, resubmitted.text
    assert resubmitted.json()["operation"] == {
        "operation_id": operation_id,
        "status": "pending",
        "poll": f"/api/datasets/operations/{operation_id}",
        "retry_after_ms": 1_500,
    }
    assert forwarded == [(operation_id, 0), (operation_id, 1)]
    runs.pop()()
    polled = api_client.get(resubmitted.headers["location"])
    assert polled.status_code == 200, polled.text
    assert polled.json()["operation"]["status"] == "done"
    assert polled.json()["manifest"]["content_version"].startswith("cv_")
    rebuilt = operation_store.get(operation_id)
    assert rebuilt is not None and rebuilt.confirmed_at == clock["t"]


def test_a_resubmit_after_another_rendering_moved_the_head_serves_the_new_head(
    monkeypatch: pytest.MonkeyPatch,
):
    """Rendering A completes at V1. The head ages out, the data changes, and rendering B's
    operation rebuilds the head to V2, which does not link A. A resubmit of A resets its done
    operation, so the 202 reads pending and the poll serves V2. Before, the 202 read done and
    the poll served V1."""
    clock = {"t": datetime(2026, 10, 24, tzinfo=UTC)}
    data = {"body": _CSV_BODY}
    runs: list[Callable[[], None]] = []
    api_client, _operation_store, forwarded = api_and_worker(
        graph=_graph(),
        sdmx=lambda: SdmxClient(
            base_url=_BASE_URL, transport=_sdmx_transport([], lambda: data["body"])
        ),
        coverage=_coverage_service,
        now=lambda: clock["t"],
        deferred=runs,
    )
    monkeypatch.setattr(kinds.spec_id, "within_sync_budget", lambda estimate, **_: False)
    body_a = {**_HAPPY_PATH_BODY, "options": {"bundle": False}}
    body_b = {**_HAPPY_PATH_BODY, "options": {"bundle": False, "format": "parquet"}}

    first_a = api_client.post("/api/datasets", json=body_a)
    assert first_a.status_code == 202, first_a.text
    runs.pop()()
    op_a = first_a.json()["operation"]["operation_id"]
    v1 = api_client.get(first_a.headers["location"]).json()["manifest"]["content_version"]

    clock["t"] += timedelta(seconds=DatasetsBuildSettings().head_max_age_seconds + 1)
    data["body"] = _CSV_BODY.replace(",2016,2000,", ",2016,3000,")
    first_b = api_client.post("/api/datasets", json=body_b)
    assert first_b.status_code == 202, first_b.text
    runs.pop()()
    v2 = api_client.get(first_b.headers["location"]).json()["manifest"]["content_version"]
    assert v2 != v1

    again_a = api_client.post("/api/datasets", json=body_a)

    assert again_a.status_code == 202, again_a.text
    assert again_a.json()["operation"]["status"] == "pending"
    assert forwarded[-1] == (op_a, 1)
    runs.pop()()
    polled = api_client.get(again_a.headers["location"])
    assert polled.status_code == 200, polled.text
    assert polled.json()["manifest"]["content_version"] == v2


def _complete_then_fill_backlog(
    monkeypatch: pytest.MonkeyPatch,
    operation_store: LiveOperationStore,
    runs: list[Callable[[], None]],
) -> None:
    """Delays the next submission between its head read and the store: the deferred run
    completes its operation, and another submission takes the backlog's one place."""
    create_or_join = operation_store.create_or_join

    def _delayed(**submission) -> tuple[Operation, bool]:
        runs.pop()()
        create_or_join(
            request_identity={"subject_id": "spec_other", "member_dcids": []},
            options={},
            coverage_stamp="stamp_other",
            origin_catalogue_build_id="build_other",
            estimate=Estimate(rows=1, requests=1),
        )
        return create_or_join(**submission)

    monkeypatch.setattr(operation_store, "create_or_join", _delayed)


@pytest.mark.parametrize("door", ["mint", "definition"])
def test_a_submission_that_finds_its_operation_just_completed_serves_the_head_when_the_backlog_is_full(
    monkeypatch: pytest.MonkeyPatch, door: str
):
    """A second submission reads the head before the first one's run completes and reaches the
    store after it, with the backlog full. It answers 200 from the head that run advanced, and
    resubmits nothing. Before, it reset the done operation into backlog admission and answered
    503 for a result the head served."""
    monkeypatch.setenv("DATASETS_OPERATION_BACKLOG_MAX", "1")
    clock = {"t": datetime(2026, 10, 24, tzinfo=UTC)}
    runs: list[Callable[[], None]] = []
    api_client, operation_store, forwarded = api_and_worker(
        graph=_graph(),
        sdmx=lambda: SdmxClient(base_url=_BASE_URL, transport=_sdmx_transport([])),
        coverage=_coverage_service,
        now=lambda: clock["t"],
        deferred=runs,
    )
    if door == "mint":
        monkeypatch.setattr(kinds.spec_id, "within_sync_budget", lambda estimate, **_: False)
        submit = lambda: api_client.post("/api/datasets", json=_HAPPY_PATH_BODY)  # noqa: E731
    else:
        minted = api_client.post("/api/datasets", json=_HAPPY_PATH_BODY)
        assert minted.status_code == 200, minted.text
        # The head ages out, so the definition door rebuilds, over budget, as an operation.
        clock["t"] += timedelta(seconds=DatasetsBuildSettings().head_max_age_seconds + 1)
        monkeypatch.setattr(heads_current, "within_sync_budget", lambda estimate, **_: False)
        spec_id = minted.json()["definition"]["spec_id"]
        submit = lambda: api_client.get(f"/api/datasets/{spec_id}")  # noqa: E731

    first = submit()
    assert first.status_code == 202, first.text
    operation_id = first.json()["operation"]["operation_id"]
    _complete_then_fill_backlog(monkeypatch, operation_store, runs)

    second = submit()

    assert second.status_code == 200, second.text
    done = operation_store.get(operation_id)
    assert done is not None and (done.state, done.submission_count) == ("done", 0)
    assert second.json()["trace"]["served_from"] == "head"
    assert second.json()["content_version"] == done.content_version
    assert forwarded == [(operation_id, 0)]


@pytest.mark.parametrize("door", ["mint", "definition"])
def test_a_run_that_completes_during_dispatch_leaves_the_202_pending(
    monkeypatch: pytest.MonkeyPatch, door: str
):
    """The fake queue runs the worker inside the enqueue, so the operation is done before the
    submission records its dispatch. The 202 reads the state the submission recorded, pending,
    and the poll serves the manifest. Before, `mark_dispatched` returned the done row and the
    202 read done with no manifest."""
    clock = {"t": datetime(2026, 10, 24, tzinfo=UTC)}
    api_client, operation_store, forwarded = api_and_worker(
        graph=_graph(),
        sdmx=lambda: SdmxClient(base_url=_BASE_URL, transport=_sdmx_transport([])),
        coverage=_coverage_service,
        now=lambda: clock["t"],
    )
    if door == "mint":
        monkeypatch.setattr(kinds.spec_id, "within_sync_budget", lambda estimate, **_: False)
        submit = lambda: api_client.post("/api/datasets", json=_HAPPY_PATH_BODY)  # noqa: E731
    else:
        minted = api_client.post("/api/datasets", json=_HAPPY_PATH_BODY)
        assert minted.status_code == 200, minted.text
        # The head ages out, so the definition door rebuilds, over budget, as an operation.
        clock["t"] += timedelta(seconds=DatasetsBuildSettings().head_max_age_seconds + 1)
        monkeypatch.setattr(heads_current, "within_sync_budget", lambda estimate, **_: False)
        spec_id = minted.json()["definition"]["spec_id"]
        submit = lambda: api_client.get(f"/api/datasets/{spec_id}")  # noqa: E731

    submitted = submit()

    assert submitted.status_code == 202, submitted.text
    operation_id = submitted.json()["operation"]["operation_id"]
    assert forwarded == [(operation_id, 0)]
    stored = operation_store.get(operation_id)
    assert stored is not None and stored.state == "done"
    assert submitted.json()["operation"]["status"] == "pending"
    polled = api_client.get(submitted.headers["location"])
    assert polled.status_code == 200, polled.text
    assert polled.json()["manifest"]["content_version"] == stored.content_version


def _rendered(manifest: dict) -> list[tuple[str, str]]:
    return sorted(
        (json.dumps(artifact["rendering"], sort_keys=True), artifact["artifact_digest"])
        for artifact in manifest["artifacts"]
    )


@pytest.mark.parametrize(
    ("options", "other_options"),
    [
        pytest.param({"bundle": False}, {"bundle": False, "format": "parquet"}, id="bare"),
        pytest.param({}, {"bundle": False}, id="bundle"),
    ],
)
def test_worker_completed_poll_lists_the_artifacts_a_synchronous_mint_lists(
    monkeypatch: pytest.MonkeyPatch, options: dict, other_options: dict
):
    """With another rendering stored under the same version, the done operation's poll and the
    synchronous mint of the same request list the same `(rendering, artifact_digest)` pairs."""
    api_client, _operation_store, _forwarded = api_and_worker(
        graph=_graph(),
        sdmx=lambda: SdmxClient(base_url=_BASE_URL, transport=_sdmx_transport([])),
        coverage=_coverage_service,
    )
    body = {**_HAPPY_PATH_BODY, "options": options}

    other = api_client.post("/api/datasets", json={**_HAPPY_PATH_BODY, "options": other_options})
    assert other.status_code == 200, other.text

    with monkeypatch.context() as mp:
        mp.setattr(kinds.spec_id, "within_sync_budget", lambda estimate, **_: False)
        submitted = api_client.post("/api/datasets", json=body)
    assert submitted.status_code == 202, submitted.text
    polled = api_client.get(submitted.headers["location"])
    assert polled.status_code == 200, polled.text
    async_manifest = polled.json()["manifest"]

    synchronous = api_client.post("/api/datasets", json=body)
    assert synchronous.status_code == 200, synchronous.text
    sync_manifest = synchronous.json()

    assert async_manifest["content_version"] == other.json()["content_version"]
    assert sync_manifest["content_version"] == async_manifest["content_version"]
    assert _rendered(async_manifest) == _rendered(sync_manifest)


def test_a_get_after_the_worker_ran_an_over_budget_mint_is_a_head_hit(
    monkeypatch: pytest.MonkeyPatch,
):
    """The worker advances the head inside `serve_current`, so the next GET of a dataset too
    large to mint inline serves the head with no SDMX request."""
    requests: list[httpx.Request] = []
    api_client, _operation_store, forwarded = api_and_worker(
        graph=_graph(),
        sdmx=lambda: SdmxClient(base_url=_BASE_URL, transport=_sdmx_transport(requests)),
        coverage=_coverage_service,
    )
    monkeypatch.setattr(kinds.spec_id, "within_sync_budget", lambda estimate, **_: False)

    submitted = api_client.post("/api/datasets", json=_HAPPY_PATH_BODY)
    assert submitted.status_code == 202, submitted.text
    assert len(forwarded) == 1
    manifest = api_client.get(submitted.headers["location"]).json()["manifest"]
    fetched = len(requests)

    got = api_client.get(f"/api/datasets/{manifest['definition']['spec_id']}?bundle=false")

    assert got.status_code == 200, got.text
    assert got.json()["trace"]["served_from"] == "head"
    assert got.json()["content_version"] == manifest["content_version"]
    assert len(requests) == fetched


def _head_check_rig(
    *, body: Callable[[], str] = lambda: _CSV_BODY, mint: dict[str, Any] = _HAPPY_PATH_BODY
):
    """A spec minted from `mint`, served by the API and checked by the worker, on one clock.
    Each head check the API submits waits in `runs` until the test runs it."""
    clock = {"t": datetime(2026, 11, 20, 9, tzinfo=UTC)}
    runs: list[Callable[[], None]] = []
    requests: list[httpx.Request] = []
    api_client, operation_store, forwarded = api_and_worker(
        graph=_graph(),
        sdmx=lambda: SdmxClient(base_url=_BASE_URL, transport=_sdmx_transport(requests, body)),
        coverage=_coverage_service,
        now=lambda: clock["t"],
        deferred=runs,
    )
    minted = api_client.post("/api/datasets", json=mint)
    assert minted.status_code == 200, minted.text
    return api_client, operation_store, forwarded, runs, clock, minted.json(), requests


def test_a_job_a_block_refused_runs_again_for_the_same_request_after_the_lift(
    monkeypatch: pytest.MonkeyPatch,
):
    """A takedown that commits after a mint is queued refuses its run. While the block stands the
    same mint answers 410 and queues nothing, and after the lift it runs the job again."""
    runs: list[Callable[[], None]] = []
    api_client, operation_store, forwarded = api_and_worker(
        graph=_graph(),
        sdmx=lambda: SdmxClient(base_url=_BASE_URL, transport=_sdmx_transport([])),
        coverage=_coverage_service,
        deferred=runs,
    )
    monkeypatch.setattr(kinds.spec_id, "within_sync_budget", lambda estimate, **_: False)

    def mint() -> httpx.Response:
        return api_client.post("/api/datasets", json=_HAPPY_PATH_BODY)

    operation_id = mint().json()["operation"]["operation_id"]
    queued = operation_store.get(operation_id)
    assert queued is not None
    store = operation_store._store
    block_dataset(store, str(queued.request_identity["subject_id"]))
    runs.pop()()
    refused = operation_store.get(operation_id)
    assert refused is not None
    assert (refused.state, refused.refusal_code, refused.retryable) == (
        "failed",
        "snapshot_revoked",
        True,
    )

    blocked = mint()
    assert (blocked.status_code, blocked.json()["code"]) == (410, "snapshot_revoked")
    assert forwarded == [(operation_id, 0)]

    lift_blocks(store)
    assert mint().status_code == 202
    assert forwarded == [(operation_id, 0), (operation_id, 1)]
    runs.pop()()
    polled = api_client.get(f"/api/datasets/operations/{operation_id}")
    assert polled.status_code == 200, polled.text
    assert polled.json()["manifest"]["content_version"].startswith("cv_")


def _failed_by_the_takedown(
    api_client: TestClient, operation_store: LiveOperationStore, operation_id: str
) -> None:
    """The row can be reset, and the poll tells its caller not to submit again."""
    row = operation_store.get(operation_id)
    assert row is not None
    assert (row.state, row.refusal_code, row.retryable) == ("failed", "snapshot_revoked", True)
    polled = api_client.get(f"/api/datasets/operations/{operation_id}")
    assert polled.status_code == 500, polled.text
    problem = polled.json()
    assert (problem["code"], problem["cause"]["code"], problem["retryable"]) == (
        "operation_failed",
        "snapshot_revoked",
        False,
    )


_MAX_AGE = timedelta(seconds=DatasetsBuildSettings().head_max_age_seconds + 1)


def test_a_job_that_built_the_withdrawn_version_runs_again_once_the_source_is_corrected(
    monkeypatch: pytest.MonkeyPatch,
):
    """A block lifted before the source changed lets a build make the withdrawn version again."""
    body = {"text": _CSV_BODY}
    api_client, operation_store, forwarded, runs, clock, minted, _requests = _head_check_rig(
        body=lambda: body["text"]
    )
    # The mint admits its own rebuild, except of a withdrawn version, which `serve_current` admits.
    for module in (kinds.spec_id, heads_current):
        monkeypatch.setattr(module, "within_sync_budget", lambda estimate, **_: False)
    clock["t"] += _MAX_AGE
    submitted = api_client.post("/api/datasets", json=_HAPPY_PATH_BODY)
    operation_id = submitted.json()["operation"]["operation_id"]
    store = operation_store._store
    take_down(store, minted["definition"]["spec_id"], minted["content_version"])
    lift_blocks(store)

    runs.pop()()

    _failed_by_the_takedown(api_client, operation_store, operation_id)
    body["text"] = _CSV_BODY.replace("2000", "2500")
    clock["t"] += _MAX_AGE
    again = api_client.post("/api/datasets", json=_HAPPY_PATH_BODY)
    assert again.status_code == 202, again.text
    assert forwarded == [(operation_id, 0), (operation_id, 1)]
    runs.pop()()
    polled = api_client.get(f"/api/datasets/operations/{operation_id}")
    assert polled.status_code == 200, polled.text
    assert polled.json()["manifest"]["content_version"] != minted["content_version"]


def test_a_head_check_a_takedown_failed_runs_again_for_the_corrected_head():
    """The check's row outlives the takedown. A row that stayed failed would refuse every
    analysis over the dataset's stored head once the new head is past its recheck window."""
    body = {"text": _CSV_BODY}
    api_client, operation_store, forwarded, runs, clock, minted, _requests = _head_check_rig(
        body=lambda: body["text"]
    )
    spec_id = minted["definition"]["spec_id"]
    url = f"/api/datasets/{spec_id}?bundle=false"
    clock["t"] += _PAST_RECHECK
    assert api_client.get(url).headers["x-dfo-freshness"] == "pending"
    ((check_id, _),) = forwarded
    store = operation_store._store
    take_down(store, spec_id, minted["content_version"])

    runs.pop()()

    _failed_by_the_takedown(api_client, operation_store, check_id)
    lift_blocks(store)
    body["text"] = _CSV_BODY.replace("2000", "2500")
    clock["t"] += _MAX_AGE
    corrected = api_client.post("/api/datasets", json=_HAPPY_PATH_BODY)
    assert corrected.status_code == 200, corrected.text
    clock["t"] += _PAST_RECHECK
    served = api_client.get(url)
    assert served.headers["x-dfo-freshness"] == "pending"
    assert served.json()["content_version"] == corrected.json()["content_version"]
    assert forwarded == [(check_id, 0), (check_id, 1)]
    runs.pop()()
    check = operation_store.get(check_id)
    assert check is not None and check.state == "done"


def test_a_blocked_head_is_confirmed_in_the_request_until_it_is_due_for_a_rebuild():
    """The standing version answers by its dataset's id while a check only confirms it. Past its
    maximum age the rebuild is refused, and no read under the block queues a job."""
    api_client, operation_store, forwarded, _runs, clock, minted, requests = _head_check_rig()
    spec_id = minted["definition"]["spec_id"]
    url = f"/api/datasets/{spec_id}?bundle=false"
    store = operation_store._store
    block_dataset(store, spec_id)
    fetched = len(requests)

    clock["t"] += _PAST_RECHECK
    confirmed = api_client.get(url)
    assert confirmed.status_code == 200, confirmed.text
    assert confirmed.json()["content_version"] == minted["content_version"]
    assert confirmed.json()["trace"]["confirmed_at"] == clock["t"].isoformat()

    clock["t"] += timedelta(seconds=DatasetsBuildSettings().head_max_age_seconds)
    due = api_client.get(url)
    assert (due.status_code, due.json()["code"]) == (410, "snapshot_revoked")
    standing = api_client.get(f"/api/datasets/{spec_id}/{minted['content_version']}")
    assert standing.status_code == 200, standing.text
    assert (forwarded, len(requests)) == ([], fetched)

    lift_blocks(store)
    assert api_client.get(url).headers["x-dfo-freshness"] == "pending"
    assert len(forwarded) == 1


_PAST_RECHECK = timedelta(seconds=DatasetsBuildSettings().head_recheck_seconds + 300)


def test_a_head_past_the_window_is_served_at_once_and_checked_again_after_each_confirmation():
    """A GET past the recheck window serves the head and submits its check. The worker confirms
    the head under the check's own rendering, the next GET of the reader's rendering is current,
    and once the confirmed head passes the window again the done check runs once more under a
    new submission."""
    api_client, operation_store, forwarded, runs, clock, minted, requests = _head_check_rig()
    url = f"/api/datasets/{minted['definition']['spec_id']}?bundle=false"
    fetched = len(requests)
    check_ids: list[str] = []

    for submission in (0, 1):
        clock["t"] += _PAST_RECHECK
        served = api_client.get(url)
        assert served.status_code == 200, served.text
        assert served.headers["x-dfo-freshness"] == "pending"
        assert served.json()["content_version"] == minted["content_version"]
        operation_id, count = forwarded[-1]
        assert (len(forwarded), count) == (submission + 1, submission)
        check_ids.append(operation_id)

        runs.pop()()

        check = operation_store.get(operation_id)
        assert check is not None and check.state == "done"
        assert check.options == HEAD_CHECK_OPTIONS.model_dump(mode="json")
        current = api_client.get(url)
        assert current.headers["x-dfo-freshness"] == "current"
        assert current.json()["trace"]["confirmed_at"] == clock["t"].isoformat()
        assert current.json()["content_version"] == minted["content_version"]

    assert check_ids[0] == check_ids[1]
    # Both checks confirmed the head with a graph read and no fetch.
    assert len(requests) == fetched


def test_a_head_past_the_maximum_age_is_served_while_the_worker_rebuilds_it():
    """A head a day old serves at once, and its check rebuilds it on the worker and advances the
    head, so the next GET serves the new version. The rebuild leaves the check's rendering on
    the new head, so the reader's rendering is rendered from the stored frame in the request."""
    body = {"text": _CSV_BODY}
    api_client, _operation_store, forwarded, runs, clock, minted, requests = _head_check_rig(
        body=lambda: body["text"]
    )
    url = f"/api/datasets/{minted['definition']['spec_id']}?bundle=false"
    body["text"] = _CSV_BODY.replace("2000", "2500")
    fetched = len(requests)
    clock["t"] += timedelta(seconds=DatasetsBuildSettings().head_max_age_seconds + 60)

    served = api_client.get(url)

    assert served.headers["x-dfo-freshness"] == "pending"
    assert served.json()["content_version"] == minted["content_version"]
    assert len(requests) == fetched
    assert len(forwarded) == 1
    runs.pop()()
    rebuilt = api_client.get(url)
    assert rebuilt.headers["x-dfo-freshness"] == "current"
    assert rebuilt.json()["trace"]["served_from"] == "head"
    assert rebuilt.json()["content_version"] != minted["content_version"]
    assert rebuilt.headers["x-dfo-content-version"] == rebuilt.json()["content_version"]
    assert len(requests) > fetched


def test_the_check_behind_a_get_re_reads_an_open_ended_head_in_a_new_year(
    monkeypatch: pytest.MonkeyPatch,
):
    """A head minted in 2026 under "since 2015" read its window to 2026. In 2027 a GET past the
    recheck window serves it and submits the check, and the worker re-reads the data to 2027.
    The data ends in 2016, so the re-read keeps the content version, and the next GET is
    current."""
    monkeypatch.setattr(window_module, "current_year", lambda: 2026)
    scope = {**_HAPPY_PATH_BODY["input"]["scope"], "window": {"kind": "range", "start_year": 2015}}
    mint = {**_HAPPY_PATH_BODY, "input": {**_HAPPY_PATH_BODY["input"], "scope": scope}}
    api_client, _operation_store, forwarded, runs, clock, minted, requests = _head_check_rig(
        mint=mint
    )
    url = f"/api/datasets/{minted['definition']['spec_id']}?bundle=false"
    fetched = len(requests)

    monkeypatch.setattr(window_module, "current_year", lambda: 2027)
    clock["t"] += _PAST_RECHECK
    served = api_client.get(url)
    assert served.headers["x-dfo-freshness"] == "pending"
    assert len(forwarded) == 1
    runs.pop()()

    assert len(requests) == fetched + 1
    current = api_client.get(url)
    assert current.headers["x-dfo-freshness"] == "current"
    assert current.json()["content_version"] == minted["content_version"]
    assert len(requests) == fetched + 1


def test_a_worker_run_bound_to_a_swapped_out_release_takes_no_permit(
    monkeypatch: pytest.MonkeyPatch, tmp_path
):
    """The run bound the first release at delivery, and the service swapped to the second
    before the run's permit. The run resolved its members from the first release's code index,
    so it takes no permit and fetches nothing, and the operation is left for a later delivery,
    which binds the served release."""
    log = _PermitLog()
    permit = ledger_of(1, _SwapBeforePermit, log=log)
    release, swap = _swapping_release(monkeypatch, tmp_path)
    # The worker's lifespan registers the same guard.
    release.register_swap_guard(permit.exclusive)
    requests: list[httpx.Request] = []
    api_client, operation_store, forwarded = api_and_worker(
        graph=_graph(),
        sdmx=lambda: SdmxClient(base_url=_BASE_URL, transport=_sdmx_transport(requests)),
        coverage=_coverage_service,
        worker_permits=permit,
        worker_release=release,
    )
    monkeypatch.setattr(kinds.spec_id, "within_sync_budget", lambda estimate, **_: False)
    permit.before_acquire = swap

    submitted = api_client.post("/api/datasets", json=_HAPPY_PATH_BODY)

    assert submitted.status_code == 202, submitted.text
    stored = operation_store.get(submitted.json()["operation"]["operation_id"])
    # Released for redelivery, as a transient failure before the final attempt is.
    assert stored is not None and stored.state == "pending"
    assert len(forwarded) == 1
    assert log.kinds() == ["swap"]
    assert requests == []
