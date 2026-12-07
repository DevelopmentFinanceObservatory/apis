"""The move facts sweep's selection (`LiveSweptFiles`) and the operation store statements it
runs (`LiveOperationStore.foreground_waiting`, `resubmit`, `finish`, and one row per stamp)
against Postgres. Skipped unless DFO_DATASET_STORE_LIVE_DSN is set, as `test_live.py` is."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from dataset_store import LiveDatasetStore
from datasets_api.config import DatasetsBuildSettings
from datasets_api.operation_store import LiveOperationStore
from datasets_api.operations.move_facts_refill import REFILL_MARKER
from datasets_api.operations.move_facts_sweep import (
    LiveSweptFiles,
    SweptFile,
    ensure_sweep,
    sweep_operation_id,
)
from datasets_api.operations.task_client import FakeTaskClient
from datasets_api.operations.worker import BACKGROUND_MARKERS
from series_coverage.index import Estimate
from tests.dataset_store.live_database import live_database  # noqa: F401  (a fixture)
from tests.dataset_store.test_live import _DSN, _pool

pytestmark = [
    pytest.mark.live,
    pytest.mark.usefixtures("live_database"),
    pytest.mark.skipif(
        not _DSN, reason="set DFO_DATASET_STORE_LIVE_DSN to run live dataset_store tests"
    ),
]

_NEW = "index_b+coverage+move_facts.6"
_OLD = "index_a+coverage+move_facts.6"
_NOW = datetime(2026, 12, 8, 9, tzinfo=UTC)
_SINCE = _NOW - timedelta(days=7)


@pytest.fixture
def live_store():
    pool = _pool()
    try:
        yield LiveDatasetStore(connections=pool)
    finally:
        pool.close_all()


def _facts_row(
    store: LiveDatasetStore,
    subject_id: str,
    digest: str,
    *,
    stamp: str,
    written_at: datetime,
    judged: str = "judged",
) -> None:
    with store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.move_facts "
            "(subject_id, content_version, artifact_digest, stamp, judged, move_facts, "
            "written_at) VALUES (%s, 'cv_1', %s, %s, %s, %s::jsonb, %s)",
            (subject_id, digest, stamp, judged, json.dumps({"facts": None}), written_at),
        )


def test_the_sweep_selects_the_window_s_files_unread_under_its_stamp_newest_first(
    live_store: LiveDatasetStore,
) -> None:
    hours = [_NOW - timedelta(hours=hour) for hour in range(5)]
    _facts_row(live_store, "spec_older", "sha256:older", stamp=_OLD, written_at=hours[3])
    _facts_row(live_store, "spec_newer", "sha256:newer", stamp=_OLD, written_at=hours[2])
    # Read twice under older stamps: selected once, at its latest read.
    _facts_row(live_store, "spec_twice", "sha256:twice", stamp=_OLD, written_at=hours[4])
    _facts_row(live_store, "spec_twice", "sha256:twice", stamp="x", written_at=hours[1])
    # Read already under the sweep's stamp, under another judged digest as well.
    _facts_row(live_store, "spec_done", "sha256:done", stamp=_OLD, written_at=hours[0])
    _facts_row(live_store, "spec_done", "sha256:done", stamp=_NEW, written_at=hours[0], judged="j2")
    # A derived version's record, and a read before the window opened.
    _facts_row(live_store, "ops_derived", "sha256:derived", stamp=_OLD, written_at=hours[0])
    _facts_row(
        live_store,
        "spec_stale",
        "sha256:stale",
        stamp=_OLD,
        written_at=_SINCE - timedelta(seconds=1),
    )

    selected = LiveSweptFiles(store=live_store).select(stamp=_NEW, since=_SINCE, limit=10)
    limited = LiveSweptFiles(store=live_store).select(stamp=_NEW, since=_SINCE, limit=2)

    assert selected == [
        SweptFile("spec_twice", "cv_1", "sha256:twice"),
        SweptFile("spec_newer", "cv_1", "sha256:newer"),
        SweptFile("spec_older", "cv_1", "sha256:older"),
    ]
    assert limited == selected[:2]


def _operations(store: LiveDatasetStore) -> LiveOperationStore:
    return LiveOperationStore(store=store, now=lambda: _NOW, backlog_max=20, deadline_seconds=3600)


def _pending(operations: LiveOperationStore, identity: dict[str, object]) -> str:
    return operations.create_or_get(
        request_identity=identity,
        options={"format": "csv"},
        coverage_stamp="",
        origin_catalogue_build_id="build",
        estimate=Estimate(rows=1, requests=1),
    ).id


@pytest.mark.parametrize(
    ("identity", "waiting"),
    [
        pytest.param({"subject_id": "spec_mint", "member_dcids": []}, True, id="mint"),
        pytest.param({"subject_id": "spec_a", REFILL_MARKER: "rk"}, False, id="refill"),
        pytest.param(None, False, id="none"),
    ],
)
def test_a_pending_mint_alone_waits_for_the_sweep_s_slot(
    live_store: LiveDatasetStore, identity: dict[str, object] | None, waiting: bool
) -> None:
    operations = _operations(live_store)
    if identity is not None:
        _pending(operations, identity)

    assert operations.foreground_waiting(background_markers=BACKGROUND_MARKERS) is waiting


def test_a_mint_running_or_abandoned_waits_for_no_slot(live_store: LiveDatasetStore) -> None:
    operations = _operations(live_store)
    running = _pending(operations, {"subject_id": "spec_running"})
    operations.claim(running, submission_count=0, lease_seconds=60, final_delivery=False)
    later = LiveOperationStore(
        store=live_store,
        now=lambda: _NOW + timedelta(hours=2),
        backlog_max=20,
        deadline_seconds=3600,
    )
    _pending(operations, {"subject_id": "spec_abandoned"})

    assert operations.foreground_waiting(background_markers=BACKGROUND_MARKERS) is True
    assert later.foreground_waiting(background_markers=BACKGROUND_MARKERS) is False


def test_one_sweep_row_per_stamp_resubmits_and_finishes_naming_no_version(
    live_store: LiveDatasetStore,
) -> None:
    operations = _operations(live_store)
    tasks = FakeTaskClient()
    queue = SimpleNamespace(
        settings=DatasetsBuildSettings(),
        operation_store=operations,
        task_client=tasks,
        facts_stamp=_NEW,
    )
    ensure_sweep(queue)
    ensure_sweep(queue)
    sweep_id = sweep_operation_id(_NEW)
    claimed = operations.claim(sweep_id, submission_count=0, lease_seconds=60, final_delivery=True)
    assert claimed is not None

    requeued = operations.resubmit(sweep_id, attempt=claimed.attempt_count)
    assert requeued is not None
    reclaimed = operations.claim(
        sweep_id, submission_count=1, lease_seconds=60, final_delivery=False, max_attempts=1
    )
    assert reclaimed is not None
    finished = operations.finish(sweep_id, attempt=reclaimed.attempt_count)
    ensure_sweep(queue)

    assert tasks.enqueued == [(sweep_id, 0)]
    assert (requeued.state, requeued.submission_count, requeued.dispatched_at) == (
        "pending",
        1,
        None,
    )
    assert reclaimed.submission_attempts == 1
    assert finished is not None
    assert (finished.state, finished.subject_id, finished.content_version) == ("done", None, None)
    assert operations.resubmit(sweep_id, attempt=claimed.attempt_count) is None
