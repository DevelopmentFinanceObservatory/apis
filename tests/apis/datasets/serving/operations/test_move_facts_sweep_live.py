"""The move facts sweep's selection (`LiveSweptFiles`), the read mark it selects by
(`LiveVersionLister.mark_files_read`), the reads migration 0064 seeds, and the operation store
statements it runs (`LiveOperationStore.foreground_waiting`, `record_resume_state`,
`resubmit`, `finish`, the spaced reset, and one row per stamp) against Postgres. Skipped unless
DFO_DATASET_STORE_LIVE_DSN is set, as `test_live.py` is."""

from __future__ import annotations

import json
import threading
import time
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from dfo_apis.datasets.doors.worker.runner import BACKGROUND_MARKERS
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.serving.operations import store as operation_store
from dfo_apis.datasets.serving.operations.dispatch import ENQUEUE_RECOVERY_SECONDS
from dfo_apis.datasets.serving.operations.move_facts_sweep import (
    FILE_READ_RETENTION,
    SWEEP_RESET_INTERVAL_SECONDS,
    LiveSweptFiles,
    SweepCursor,
    SweptFile,
    ensure_sweep,
    sweep_operation_id,
)
from dfo_apis.datasets.serving.operations.store import LiveOperationStore
from dfo_apis.datasets.serving.operations.task_client import FakeTaskClient
from dfo_apis.datasets.serving.reads.move_facts_refill import REFILL_MARKER
from dfo_apis.datasets.versions.storage.head_store import (
    delete_aged_file_reads,
)
from dfo_apis.datasets.versions.storage.version_lister import (
    LiveVersionLister,
)
from dfo_apis.maintenance import upkeep
from dfo_apis.stores.database.migrate import MIGRATIONS_DIR
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_data_tools.indexes.series_coverage.coverage_types import Estimate
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    connect_live,
    live_database,  # noqa: F401 (fixture)
)

pytestmark = [
    pytest.mark.live,
    pytest.mark.usefixtures("live_database"),
    pytest.mark.skipif(
        not SERVER_DSN, reason="set DFO_DATASET_STORE_LIVE_DSN to run live dataset_store tests"
    ),
]

_NEW = "index_b+coverage+move_facts.6"
_OLD = "index_a+coverage+move_facts.6"
_NOW = datetime(2026, 12, 8, 9, tzinfo=UTC)
_SINCE = _NOW - timedelta(days=7)


@pytest.fixture
def live_store():
    pool = ConnectionPool(connect=connect_live, size=2)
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
    judged: str = "judged",
) -> None:
    with store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.move_facts "
            "(subject_id, content_version, artifact_digest, stamp, judged, move_facts, "
            "written_at) VALUES (%s, 'cv_1', %s, %s, %s, %s::jsonb, %s)",
            (subject_id, digest, stamp, judged, json.dumps({"facts": None}), _NOW),
        )


def _read(store: LiveDatasetStore, subject_id: str, digest: str, *, read_at: datetime) -> None:
    LiveVersionLister(store=store).mark_files_read(
        subject_id,
        content_version="cv_1",
        artifact_digests=[digest],
        read_at=read_at,
        unless_read_since=read_at - timedelta(hours=1),
    )


def _read_at(store: LiveDatasetStore, subject_id: str, digest: str) -> datetime:
    with store.transaction() as tx:
        row = tx.fetch_one(
            "SELECT read_at FROM datasets.file_read WHERE subject_id = %s "
            "AND content_version = 'cv_1' AND artifact_digest = %s",
            (subject_id, digest),
        )
    assert row is not None
    read_at = row["read_at"]
    assert isinstance(read_at, datetime)
    return read_at


def test_the_sweep_selects_the_files_read_in_the_window_unread_under_its_stamp(
    live_store: LiveDatasetStore,
) -> None:
    hours = [_NOW - timedelta(hours=hour) for hour in range(5)]
    _read(live_store, "spec_older", "sha256:older", read_at=hours[3])
    _read(live_store, "spec_newer", "sha256:newer", read_at=hours[2])
    _read(live_store, "spec_twin_b", "sha256:twin", read_at=hours[1])
    _read(live_store, "spec_twin_a", "sha256:twin", read_at=hours[1])
    # Read already under the sweep's stamp, under another judged digest as well.
    _read(live_store, "spec_done", "sha256:done", read_at=hours[0])
    _facts_row(live_store, "spec_done", "sha256:done", stamp=_NEW, judged="j2")
    # Refilled under an older stamp, by a sweep or a refill, with no reader since the window
    # opened: a refill writes no read.
    _facts_row(live_store, "spec_refilled", "sha256:refilled", stamp=_OLD)
    _read(live_store, "spec_stale", "sha256:stale", read_at=_SINCE - timedelta(seconds=1))
    _read(live_store, "ops_derived", "sha256:derived", read_at=hours[0])

    files = LiveSweptFiles(store=live_store)
    selected = files.select(stamp=_NEW, since=_SINCE, after=None, limit=10)
    page = files.select(stamp=_NEW, since=_SINCE, after=None, limit=2)
    rest = files.select(
        stamp=_NEW,
        since=_SINCE,
        after=SweepCursor(
            read_at=page[-1].read_at,
            subject_id=page[-1].subject_id,
            content_version=page[-1].content_version,
            artifact_digest=page[-1].artifact_digest,
        ),
        limit=10,
    )

    assert [(file.subject_id, file.read_at) for file in selected] == [
        ("spec_twin_b", hours[1]),
        ("spec_twin_a", hours[1]),
        ("spec_newer", hours[2]),
        ("spec_older", hours[3]),
    ]
    assert selected[0] == SweptFile("spec_twin_b", "cv_1", "sha256:twin", hours[1])
    assert page + rest == selected


def test_a_read_mark_moves_at_most_once_an_hour(live_store: LiveDatasetStore) -> None:
    _read(live_store, "spec_a", "sha256:a", read_at=_NOW)
    _read(live_store, "spec_a", "sha256:a", read_at=_NOW + timedelta(minutes=59))
    within = _read_at(live_store, "spec_a", "sha256:a")
    _read(live_store, "spec_a", "sha256:a", read_at=_NOW + timedelta(minutes=61))

    assert within == _NOW
    assert _read_at(live_store, "spec_a", "sha256:a") == _NOW + timedelta(minutes=61)


def test_age_operations_deletes_the_reads_past_the_sweep_s_retention(
    live_store: LiveDatasetStore,
) -> None:
    cutoff = _NOW - FILE_READ_RETENTION
    _read(live_store, "spec_aged", "sha256:aged", read_at=cutoff - timedelta(seconds=1))
    _read(live_store, "spec_kept", "sha256:kept", read_at=cutoff)

    code = upkeep.run_age_operations(
        store=live_store, deadline=timedelta(hours=10), now=lambda: _NOW
    )

    with live_store.transaction() as tx:
        rows = tx.fetch_all("SELECT subject_id FROM datasets.file_read")
    assert code == 0
    assert [row["subject_id"] for row in rows] == ["spec_kept"]


def test_the_retention_delete_keeps_a_read_written_while_it_waits(
    live_store: LiveDatasetStore,
) -> None:
    """A listing refreshes an aged read the delete selected before the delete locks the row.
    The delete checks the read's age again after its lock wait, and keeps the row."""
    cutoff = _NOW - FILE_READ_RETENTION
    _read(live_store, "spec_fresh", "sha256:fresh", read_at=cutoff - timedelta(days=1))
    _read(live_store, "spec_aged", "sha256:aged", read_at=cutoff - timedelta(days=1))
    pool = ConnectionPool(connect=connect_live, size=3)
    store = LiveDatasetStore(connections=pool)
    deleted: list[int] = []
    try:
        with store.transaction() as listing:
            listing.execute(
                "UPDATE datasets.file_read SET read_at = %s WHERE subject_id = 'spec_fresh'",
                (_NOW,),
            )
            deleting = threading.Thread(
                target=lambda: deleted.append(
                    delete_aged_file_reads(
                        store=store, older_than=FILE_READ_RETENTION, now=lambda: _NOW
                    )
                )
            )
            deleting.start()
            _wait_for_lock_wait(live_store)
        deleting.join(timeout=10)
    finally:
        pool.close_all()

    with live_store.transaction() as tx:
        rows = tx.fetch_all("SELECT subject_id FROM datasets.file_read")
    assert deleted == [1]
    assert [row["subject_id"] for row in rows] == ["spec_fresh"]


def _wait_for_lock_wait(store: LiveDatasetStore) -> None:
    """Return once a delete of `datasets.file_read` waits on a row lock."""
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        with store.transaction() as tx:
            waiting = tx.fetch_one(
                "SELECT 1 AS waiting FROM pg_stat_activity WHERE wait_event_type = 'Lock' "
                "AND query LIKE 'DELETE FROM datasets.file_read%%'",
                (),
            )
        if waiting is not None:
            return
        time.sleep(0.05)
    raise AssertionError("the delete never waited on the listing's lock")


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


def _later(store: LiveDatasetStore, seconds: float) -> LiveOperationStore:
    return LiveOperationStore(
        store=store,
        now=lambda: _NOW + timedelta(seconds=seconds),
        backlog_max=20,
        deadline_seconds=3600,
    )


def test_a_mint_on_a_scheduled_retry_or_a_lost_create_waits_for_no_slot(
    live_store: LiveDatasetStore,
) -> None:
    operations = _operations(live_store)
    released = _pending(operations, {"subject_id": "spec_retry"})
    operations.mark_dispatched(released, submission_count=0)
    claimed = operations.claim(released, submission_count=0, lease_seconds=60, final_delivery=False)
    assert claimed is not None
    operations.release(released, attempt=claimed.attempt_count)
    lost = _pending(operations, {"subject_id": "spec_lost"})
    dispatched = _later(live_store, ENQUEUE_RECOVERY_SECONDS + 1)

    assert operations.foreground_waiting(background_markers=BACKGROUND_MARKERS) is True
    assert dispatched.foreground_waiting(background_markers=BACKGROUND_MARKERS) is False
    dispatched.mark_dispatched(lost, submission_count=0)
    assert dispatched.foreground_waiting(background_markers=BACKGROUND_MARKERS) is True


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

    recorded = operations.record_resume_state(
        sweep_id, attempt=claimed.attempt_count, resume_state={"files": 3}
    )
    requeued = operations.resubmit(
        sweep_id, attempt=claimed.attempt_count, resume_state={"files": 4, "yielding": True}
    )
    assert requeued is not None
    reclaimed = operations.claim(
        sweep_id, submission_count=1, lease_seconds=60, final_delivery=False, max_attempts=1
    )
    assert reclaimed is not None
    finished = operations.finish(
        sweep_id, attempt=reclaimed.attempt_count, resume_state={"files": 4, "ending": "complete"}
    )
    ensure_sweep(queue)

    assert tasks.enqueued == [(sweep_id, 0)]
    assert (requeued.state, requeued.submission_count, requeued.dispatched_at) == (
        "pending",
        1,
        None,
    )
    assert reclaimed.submission_attempts == 1
    assert recorded is not None
    assert recorded.resume_state == {"files": 3}
    assert requeued.resume_state == reclaimed.resume_state == {"files": 4, "yielding": True}
    assert finished is not None
    assert (finished.state, finished.subject_id, finished.content_version) == ("done", None, None)
    assert finished.resume_state == {"files": 4, "ending": "complete"}
    assert operations.resubmit(sweep_id, attempt=claimed.attempt_count) is None


@pytest.mark.parametrize(
    ("since_reset", "reset"), [(115, False), (SWEEP_RESET_INTERVAL_SECONDS, True)]
)
def test_a_sweep_row_resets_only_an_hour_after_its_last_reset_whatever_the_read_decided(
    live_store: LiveDatasetStore,
    monkeypatch: pytest.MonkeyPatch,
    since_reset: float,
    reset: bool,
) -> None:
    """The reset statement keeps the sweep's spacing on Postgres, the row's creation counting
    as its first reset: a second process whose read judged the row resettable, 115 seconds
    after the first reset it an hour after its creation, finds the statement refuses, and one
    an hour after resets it."""
    tasks = FakeTaskClient()

    def queue(operations: LiveOperationStore) -> SimpleNamespace:
        return SimpleNamespace(
            settings=DatasetsBuildSettings(),
            operation_store=operations,
            task_client=tasks,
            facts_stamp=_NEW,
        )

    def fail(operations: LiveOperationStore) -> None:
        sweep = operations.get(sweep_operation_id(_NEW))
        assert sweep is not None
        claimed = operations.claim(
            sweep.id,
            submission_count=sweep.submission_count,
            lease_seconds=60,
            final_delivery=True,
        )
        assert claimed is not None
        operations.fail(
            sweep.id, attempt=claimed.attempt_count, refusal_code="internal_error", retryable=True
        )

    hour = SWEEP_RESET_INTERVAL_SECONDS
    first = _operations(live_store)
    ensure_sweep(queue(first))
    fail(first)
    reset_by = _later(live_store, hour)
    ensure_sweep(queue(reset_by))
    fail(reset_by)
    monkeypatch.setattr(operation_store, "resettable", lambda *_args, **_kwargs: True)
    second = _later(live_store, hour + since_reset)

    ensured = ensure_sweep(queue(second))
    swept = second.get(sweep_operation_id(_NEW))

    assert swept is not None
    assert ensured is reset
    assert (swept.state, swept.submission_count) == (("pending", 2) if reset else ("failed", 1))
    assert swept.reset_at == _NOW + timedelta(seconds=hour + since_reset if reset else hour)


def test_migration_0064_seeds_the_files_written_in_the_window_and_keeps_recorded_reads(
    live_store: LiveDatasetStore,
) -> None:
    """Each file whose facts were written in the last seven days gets its latest write as its
    read, across its stamps; a derived frame's row, a file written before the window, and a
    file with a recorded read are left as they are, so re-running the migration keeps every
    row."""
    now = datetime.now(UTC)
    rows = [
        ("spec_two_stamps", "sha256:two", _OLD, "judged", now - timedelta(days=2)),
        ("spec_two_stamps", "sha256:two", _NEW, "judged", now - timedelta(days=1)),
        ("ops_derived", "sha256:derived", _NEW, "", now - timedelta(days=1)),
        ("spec_before", "sha256:before", _NEW, "judged", now - timedelta(days=8)),
        ("spec_read", "sha256:read", _NEW, "judged", now - timedelta(days=2)),
    ]
    with live_store.transaction() as tx:
        for subject_id, digest, stamp, judged, written_at in rows:
            tx.execute(
                "INSERT INTO datasets.move_facts "
                "(subject_id, content_version, artifact_digest, stamp, judged, move_facts, "
                "written_at) VALUES (%s, 'cv_1', %s, %s, %s, %s::jsonb, %s)",
                (subject_id, digest, stamp, judged, json.dumps({"facts": None}), written_at),
            )
    recorded = now - timedelta(hours=3)
    _read(live_store, "spec_read", "sha256:read", read_at=recorded)

    pool = ConnectionPool(connect=connect_live, size=2)
    try:
        with pool.borrow() as conn:
            cursor = conn.cursor()
            cursor.execute((MIGRATIONS_DIR / "0064_file_read.sql").read_text())
            cursor.close()
            conn.commit()
    finally:
        pool.close_all()
    with live_store.transaction() as tx:
        seeded = tx.fetch_all(
            "SELECT subject_id, artifact_digest, read_at FROM datasets.file_read "
            "ORDER BY subject_id",
            (),
        )

    assert [(row["subject_id"], row["artifact_digest"], row["read_at"]) for row in seeded] == [
        ("spec_read", "sha256:read", recorded),
        ("spec_two_stamps", "sha256:two", now - timedelta(days=1)),
    ]
