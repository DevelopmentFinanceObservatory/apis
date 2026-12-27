"""Rollback coverage for the version 1 Dataset and Presentation doors."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import httpx
import pytest

from dfo_apis.datasets.serving.heads import current, kinds
from dfo_apis.datasets.serving.operations.store import LiveOperationStore
from dfo_apis.datasets.serving.operations.submit import (
    OPERATION_POLL_MAX_MS,
    OPERATION_SUBMIT_RETRY_AFTER_MS,
)
from dfo_apis.datasets.serving.operations.task_client import FakeTaskClient
from dfo_apis.stores.specs.reader import LiveSpecReader
from dfo_apis.stores.specs.registry import LiveSpecRegistry
from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from dfo_data_tools.indexes.origin_catalogue.serving.service import get_catalogue_service
from dfo_data_tools.materialise.vocabulary.trace import UNKNOWN_FAMILY
from tests.apis.datasets._app_factories import make_client
from tests.apis.datasets._artifact_doubles import FakeArtifactStore
from tests.apis.datasets._operation_store import (
    FakeOperationDatasetStore,
)
from tests.apis.datasets._reference_doubles import FakeArtifactReferenceWriter
from tests.apis.datasets._single_statvar_doubles import (
    _CSV_BODY,
    _HAPPY_PATH_BODY,
    _coverage_service,
    _graph,
)
from tests.apis.datasets._snapshot_doubles import FakeSnapshotReader
from tests.apis.datasets._statvar_feed import _STAT_VAR_REF
from tests.apis.datasets._version_record_store import TEST_BASIS
from tests.apis.datasets.serving.operations.test_operation_submit_door import (
    _operation_store,
)
from tests.apis.datasets.support.fixtures import FakeDatasetStore
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import FakeCatalogue

_BASE_URL = "https://datacommons.one.org/core/api"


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
    monkeypatch.setattr(current, "within_sync_budget", lambda estimate, **_: False)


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
