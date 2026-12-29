"""`datasets-maintenance` dispatches tasks by subcommand. Its daily sweep reports reconciliation
counts per tier, `age-operations` fails abandoned operations and deletes terminal ones past
the published retention, each reporting structured log lines."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from dfo_apis.datasets.admission.allowance import (
    BUDGET_KEY,
    AllowanceKind,
    ClaimState,
    CopyClaim,
    LiveAllowanceLedger,
    Spend,
)
from dfo_apis.datasets.admission.retention_admission import sweep_budget, sweep_copy_claims
from dfo_apis.datasets.runtime import config as config_module
from dfo_apis.datasets.runtime.config import (
    DatasetsBuildSettings,
    LedgerPastMemory,
    WorkerFoldBelowAsyncRows,
)
from dfo_apis.datasets.serving.builds.expiry import PinnedDeletes
from dfo_apis.datasets.serving.operations.store import LiveOperationStore
from dfo_apis.datasets.store_errors import DatasetsStoreUnavailable
from dfo_apis.maintenance import (
    capped_place_lists,
    job_budget,
    render_ahead,
    upkeep,
)
from dfo_apis.maintenance import cli as maintenance
from dfo_apis.maintenance import references as maintenance_references
from dfo_apis.maintenance.recipes import restore
from dfo_apis.presentation.store import provider
from dfo_apis.presentation.store.shares import LiveShareStore, ShareNotFound
from dfo_apis.stores.artifacts.errors import ArtifactWriteError
from dfo_apis.stores.artifacts.store import ExistsRead, Tier
from dfo_apis.stores.dataset_records.snapshot import (
    WORKING_TIER_RETENTION,
)
from dfo_data_tools.indexes.binding.release import URI_ENV_VAR, bound_release_or_none
from dfo_data_tools.release.serving.service import Release, get_release_service
from dfo_data_tools.release.serving.service import singleton as release_singleton
from tests.apis.datasets._artifact_doubles import FakeArtifactStore
from tests.apis.datasets._operation_store import FakeOperationDatasetStore
from tests.apis.datasets._version_record_store import FakeVersionRecordDatasetStore
from tests.apis.presentation.store.conftest import FakePresentationStore
from tests.apis.stores.artifacts.conftest import FakeGCSClient


def test_the_daily_run_logs_counts_and_capped_sorted_names_for_each_tier(capsys):
    """A working row past retention whose object is gone counts as expired, one inside retention
    counts as missing, and each non-empty leg carries its first names in sorted order."""
    now = datetime(2026, 6, 1, tzinfo=UTC)
    store = FakeVersionRecordDatasetStore()
    artifact_store = FakeArtifactStore()
    pinned_missing = [f"sha256:missing-{index:02d}" for index in range(25, 0, -1)]
    working_rows = (
        ("sha256:expired-gone", now - WORKING_TIER_RETENTION - timedelta(seconds=1)),
        ("sha256:fresh-gone", now - WORKING_TIER_RETENTION),
    )
    try:
        orphan = artifact_store.put(b"orphan-bytes", tier=Tier.working)
        with store.transaction() as tx:
            for digest, tier, stored_at in (
                *((digest, "pinned", now) for digest in pinned_missing),
                *((digest, "working", stored_at) for digest, stored_at in working_rows),
            ):
                tx.execute(
                    "INSERT INTO datasets.artifact_location "
                    "(artifact_digest, tier, bucket, object_name, stored_at) "
                    "VALUES (%s, %s, %s, %s, %s)",
                    (digest, tier, "fake-bucket", digest, stored_at),
                )

        upkeep.run_sweep(store=store, artifact_store=artifact_store, now=lambda: now)
    finally:
        store.close()

    lines = {
        line["tier"]: line
        for line in map(json.loads, capsys.readouterr().out.splitlines())
        if line["event"] == "datasets_reconciliation_sweep"
    }
    counts = {
        tier: (
            line["orphaned_objects"],
            line["missing_objects"],
            line["expired_working_locations"],
            line["unreferenced_pinned_digests"],
        )
        for tier, line in lines.items()
    }
    assert counts == {"working": (1, 1, 1, 0), "pinned": (0, 25, 0, 25)}
    assert lines["working"]["orphaned_objects_sample"] == [orphan.digest]
    assert lines["working"]["missing_objects_sample"] == ["sha256:fresh-gone"]
    assert "unreferenced_pinned_digests_sample" not in lines["working"]
    first_names = sorted(pinned_missing)[: upkeep.SWEEP_NAMES_PER_LEG]
    assert lines["pinned"]["missing_objects_sample"] == first_names
    assert lines["pinned"]["unreferenced_pinned_digests_sample"] == first_names
    assert "orphaned_objects_sample" not in lines["pinned"]


def _claims() -> LiveAllowanceLedger:
    return LiveAllowanceLedger(
        store=FakeVersionRecordDatasetStore(),
        limits={AllowanceKind.pin_budget: 5},
    )


_SPENT_AT = datetime(2026, 6, 1, 12, tzinfo=UTC)


def _held(ledger: LiveAllowanceLedger, export: str = "exp_a") -> CopyClaim:
    claim = ledger.claim(export, now=_SPENT_AT, expires_at=_SPENT_AT + timedelta(minutes=2))
    return ledger.hold_claim(
        claim, [Spend(BUDGET_KEY, AllowanceKind.pin_budget)], clock=lambda: _SPENT_AT
    )


def _units(ledger: LiveAllowanceLedger) -> dict[str, int]:
    with ledger._store.transaction() as tx:
        rows = tx.fetch_all("SELECT kind, count FROM datasets.caller_allowance")
    return {row["kind"]: row["count"] for row in rows}


@pytest.mark.parametrize(
    ("digest", "pinned", "later", "units", "left"),
    [
        pytest.param(None, False, False, {}, False, id="died-mid-render"),
        pytest.param("sha256:a", False, False, {}, False, id="copy-never-landed"),
        pytest.param("sha256:a", True, False, {"pin_budget": 1}, True, id="copy-stands-same-day"),
        pytest.param("sha256:a", True, True, {"pin_budget": 1}, False, id="copy-stands-day-passed"),
    ],
)
def test_the_sweep_gives_back_the_units_of_a_claim_only_when_no_copy_stands(
    digest: str | None, pinned: bool, later: bool, units: dict[str, int], left: bool, capsys
):
    """A second run changes nothing, and a standing copy is read from the bucket, since its
    inventory row can be what failed."""
    now = _SPENT_AT + timedelta(days=1 if later else 0, minutes=5)
    ledger = _claims()
    artifact_store = FakeArtifactStore()
    held = _held(ledger)
    if digest is not None:
        ledger.begin_copy(held, digest, clock=lambda: _SPENT_AT, lease=timedelta(0))
    if pinned:
        artifact_store._objects[(digest, Tier.pinned.value)] = b"bytes"

    for _ in range(3):
        upkeep.run_copy_claim_sweep(
            store=ledger._store, artifact_store=artifact_store, now=lambda: now
        )

    assert _units(ledger) == units
    assert (ledger.read_claim("exp_a") is not None) is left


class _BrokenFor(FakeArtifactStore):
    """A bucket whose read of one digest fails."""

    def exists(self, digest: str, *, tier: Tier, read: object = None) -> bool:
        if digest == "sha256:broken":
            raise ArtifactWriteError(object_name=digest, digest=digest)
        return super().exists(digest, tier=tier)


def test_a_claim_that_fails_leaves_the_rest_settled_and_the_sweep_counts_it(capsys):
    now = _SPENT_AT + timedelta(minutes=5)
    ledger = _claims()
    ledger.begin_copy(
        _held(ledger, "exp_a"), "sha256:broken", clock=lambda: _SPENT_AT, lease=timedelta(0)
    )
    _held(ledger, "exp_b")

    failed = upkeep.run_copy_claim_sweep(
        store=ledger._store, artifact_store=_BrokenFor(), now=lambda: now
    )

    assert failed == 1
    assert ledger.read_claim("exp_a").state == ClaimState.copying
    assert ledger.read_claim("exp_b") is None
    assert _units(ledger) == {"pin_budget": 1}
    line = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert (line["settled_claims"], line["failed_claims"], line["deferred_claims"]) == (1, 1, 0)


def test_the_sweep_starts_no_claim_whose_read_could_outrun_its_budget():
    """One run ends before the next starts, whatever the bucket does: a `copying` claim
    starts only with room left for the whole long read."""
    ledger = _claims()
    _held(ledger, "exp_a")
    ledger.begin_copy(
        _held(ledger, "exp_b"), "sha256:a", clock=lambda: _SPENT_AT, lease=timedelta(0)
    )
    room = (sweep_budget(ledger.bounds) - ExistsRead.long.within).total_seconds()
    elapsed = iter([0.0, 0.0, room + 1])

    swept = sweep_copy_claims(
        allowances=ledger,
        artifacts=FakeArtifactStore(),
        now=_SPENT_AT + timedelta(minutes=5),
        monotonic=lambda: next(elapsed),
    )

    assert swept == (1, 0, 1)
    assert ledger.read_claim("exp_a") is None
    assert ledger.read_claim("exp_b").state == ClaimState.copying


def test_the_sweep_reserves_a_ledger_write_before_starting_any_claim():
    ledger = _claims()
    _held(ledger, "exp_a")
    elapsed = iter([0.0, sweep_budget(ledger.bounds).total_seconds() + 1])

    swept = sweep_copy_claims(
        allowances=ledger,
        artifacts=FakeArtifactStore(),
        now=_SPENT_AT + timedelta(minutes=5),
        monotonic=lambda: next(elapsed),
    )

    assert swept == (0, 0, 1)
    assert _units(ledger) == {"pin_budget": 1}


def test_the_sweep_counts_only_the_claims_it_moved(capsys):
    now = _SPENT_AT + timedelta(minutes=5)
    ledger = _claims()
    copying = ledger.begin_copy(
        _held(ledger), "sha256:a", clock=lambda: _SPENT_AT, lease=timedelta(0)
    )
    ledger.settle_copy(copying, landed=True, expires_at=_SPENT_AT)

    upkeep.run_copy_claim_sweep(
        store=ledger._store, artifact_store=FakeArtifactStore(), now=lambda: now
    )

    line = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert (line["settled_claims"], line["failed_claims"]) == (0, 0)


@pytest.mark.parametrize("error", [None, RuntimeError("the ledger is down")], ids=["one", "all"])
def test_the_daily_sweep_writes_its_report_whatever_the_claims_did(error, capsys, monkeypatch):
    now = _SPENT_AT + timedelta(minutes=5)
    ledger = _claims()
    ledger.begin_copy(_held(ledger), "sha256:broken", clock=lambda: _SPENT_AT, lease=timedelta(0))
    if error is not None:

        def down(**_: object) -> int:
            raise error

        monkeypatch.setattr(upkeep, "run_copy_claim_sweep", down)

    failed = upkeep.run_sweep(store=ledger._store, artifact_store=_BrokenFor(), now=lambda: now)

    assert failed == 1
    events = [json.loads(line)["event"] for line in capsys.readouterr().out.splitlines()]
    assert events.count("datasets_reconciliation_sweep") == 2


def test_the_sweep_leaves_a_claim_with_a_running_lease():
    now = datetime(2026, 6, 1, 12, tzinfo=UTC)
    ledger = _claims()
    ledger.claim("exp_a", now=now, expires_at=now + timedelta(minutes=2))

    upkeep.run_copy_claim_sweep(
        store=ledger._store, artifact_store=FakeArtifactStore(), now=lambda: now
    )

    assert ledger.read_claim("exp_a") is not None


def test_a_missing_or_unknown_task_is_refused():
    for argv in ([], ["no-such-task"]):
        with pytest.raises(SystemExit) as excinfo:
            maintenance.main(argv)
        assert excinfo.value.code == 2


def test_age_operations_fails_abandoned_rows_and_deletes_terminal_ones_past_retention(capsys):
    """No poll or delivery touches these rows. The abandoned ones are failed at this run's time,
    so the same run's delete leaves them for the retention window. A running row stays unless
    its lease ended and its claim was the final delivery. A refused sum recorded past the
    window is deleted too, and one recorded within it stays."""
    now = datetime(2026, 3, 1, tzinfo=UTC)
    published = timedelta(days=WORKING_TIER_RETENTION.days)
    deadline = timedelta(seconds=600)
    lease = timedelta(seconds=60)
    # Each row is (id, state, age, claim); a claim is (claimed_ago, final_delivery) under `lease`.
    rows = (
        ("op_old", "done", published + timedelta(seconds=1), None),
        ("op_fresh", "done", published, None),
        ("op_abandoned", "pending", published + timedelta(seconds=1), None),
        ("op_queued", "pending", deadline, None),
        ("op_live_lease", "running", timedelta(seconds=300), (lease / 6, True)),
        ("op_lease_ended_final", "running", timedelta(seconds=300), (lease * 2, True)),
        ("op_lease_ended_due", "running", timedelta(seconds=300), (lease * 2, False)),
    )
    fake = FakeOperationDatasetStore()
    try:
        with fake.transaction() as tx:
            for id, state, age, claim in rows:
                claimed_ago, final_delivery = claim or (None, None)
                tx.execute(
                    "INSERT INTO datasets.operation (id, request_identity, options, "
                    "coverage_stamp, state, estimate_rows, estimate_requests, created_at, "
                    "updated_at, submitted_at, claimed_at, lease_seconds, final_delivery) "
                    "VALUES (%s, '{}', '{}', 'stamp', %s, 1, 1, %s, %s, %s, %s, %s, %s)",
                    (
                        id,
                        state,
                        now - age,
                        now - age,
                        now - age,
                        None if claimed_ago is None else now - claimed_ago,
                        None if claim is None else int(lease.total_seconds()),
                        final_delivery,
                    ),
                )
            for options_sha256, age in (
                ("old", published + timedelta(seconds=1)),
                ("new", published),
            ):
                tx.execute(
                    "INSERT INTO datasets.version_sum_refusal (subject_id, content_version, "
                    "options_sha256, rendered_under, fold_version, method_status, axis, "
                    "precondition, recorded_at) VALUES ('spec_a', 'cv_a', %s, 'stamp', 1, "
                    "'sha256:m', 'recipient', 'facet_homogeneity', %s)",
                    (options_sha256, now - age),
                )
        store = LiveOperationStore(store=fake, now=lambda: now)

        upkeep.run_age_operations(store=fake, deadline=deadline, now=lambda: now)

        stored = {id: store.get(id) for id, *_ in rows}
        with fake.transaction() as tx:
            refusals = tx.fetch_all("SELECT options_sha256 FROM datasets.version_sum_refusal")
    finally:
        fake.close()

    assert {id: operation.state for id, operation in stored.items() if operation is not None} == {
        "op_fresh": "done",
        "op_abandoned": "failed",
        "op_queued": "pending",
        "op_live_lease": "running",
        "op_lease_ended_final": "failed",
        "op_lease_ended_due": "running",
    }
    for id in ("op_abandoned", "op_lease_ended_final"):
        failed = stored[id]
        assert failed is not None
        assert (failed.refusal_code, failed.retryable) == ("internal_error", True)
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    aged = [line for line in lines if line["event"] == "datasets_operations_aged"]
    assert [(line["failed_abandoned_operations"], line["deleted_operations"]) for line in aged] == [
        (2, 1)
    ]
    assert [line["deleted_sum_refusals"] for line in aged] == [1]
    assert [row["options_sha256"] for row in refusals] == ["new"]


_TASKS = ["sweep", "age-operations"]
# The `maintenance` function each task runs.
_TASK_RUNS = {
    "sweep": "sweep_command",
    "age-operations": "age_operations",
}


@pytest.mark.parametrize("task", _TASKS)
def test_each_subcommand_dispatches_to_its_task(monkeypatch, task):
    ran: list[str] = []
    for name in _TASKS:
        attr = _TASK_RUNS[name]
        monkeypatch.setattr(maintenance, attr, lambda name=name, **_: ran.append(name) or 0)

    assert maintenance.main([task]) == 0
    assert ran == [task]


# The environment the `infra` maintenance Job sets, and nothing else.
_JOB_ENV = {
    "DATASETS_ARTIFACT_BUCKET_WORKING": "working-bucket",
    "DATASETS_ARTIFACT_BUCKET_PINNED": "pinned-bucket",
    "DATASET_STORE_INSTANCE_CONNECTION_NAME": "project:region:instance",
    "DATASET_STORE_RUNTIME_DB_USER": "runtime@project.iam",
    "DATASETS_OPERATION_DEADLINE_SECONDS": "36000",
    "DATASETS_SDMX_BASE_URL": "http://sdmx.test",
    "DFO_PUBLIC_SITE_URL": "https://site.example",
}


@pytest.fixture
def job_env(monkeypatch):
    """Only the Job's variables: every variable this process holds that the Job does not set
    is removed. The Job sets `DFO_PUBLIC_SITE_URL` (`datasets_maintenance_job.tf` in `infra`),
    which the Datasets build settings read."""
    for name in list(os.environ):
        if name.startswith(("DATASETS_", "DATASET_STORE_", "DFO_", "COVERAGE_", "ORIGIN_")):
            monkeypatch.delenv(name)
    for name, value in _JOB_ENV.items():
        monkeypatch.setenv(name, value)


@pytest.mark.usefixtures("job_env")
def test_age_operations_runs_from_the_job_environment_alone(monkeypatch, capsys):
    fake = FakeOperationDatasetStore()
    closed: list[bool] = []
    monkeypatch.setattr(restore, "LiveDatasetStore", lambda connections: fake)
    monkeypatch.setattr(maintenance_references, "LiveDatasetStore", lambda connections: fake)
    monkeypatch.setattr(render_ahead, "LiveDatasetStore", lambda connections: fake)
    monkeypatch.setattr(upkeep, "LiveDatasetStore", lambda connections: fake)
    monkeypatch.setattr(restore, "shared_pool", lambda: object())
    monkeypatch.setattr(maintenance_references, "shared_pool", lambda: object())
    monkeypatch.setattr(render_ahead, "shared_pool", lambda: object())
    monkeypatch.setattr(upkeep, "shared_pool", lambda: object())
    monkeypatch.setattr(restore, "close_shared_pool", lambda: closed.append(True))
    monkeypatch.setattr(maintenance_references, "close_shared_pool", lambda: closed.append(True))
    monkeypatch.setattr(render_ahead, "close_shared_pool", lambda: closed.append(True))
    monkeypatch.setattr(upkeep, "close_shared_pool", lambda: closed.append(True))
    # The v2 retention and the memo and daily count cleanups run on the same store; their SQL
    # is covered against Postgres (`test_expiry_live`, `test_answer_memo_live`,
    # `test_ledger_live`). The component write cleanup runs only with Presentation's database
    # configured, which this job environment leaves out.
    retained: list[object] = []
    monkeypatch.setattr(upkeep, "run_v2_retention", lambda *, store: retained.append(store))
    cleaned: list[object] = []
    monkeypatch.delenv("PRESENTATION_STORE_RUNTIME_DB_USER", raising=False)
    monkeypatch.setattr(upkeep, "delete_expired_memos", lambda store: cleaned.append(store) or 0)
    monkeypatch.setattr(
        upkeep, "delete_aged_daily_counts", lambda *, store: cleaned.append(store) or 0
    )
    monkeypatch.setattr(capped_place_lists, "due_series", lambda tx, **_: [])
    try:
        assert maintenance.main(["age-operations"]) == 0
    finally:
        fake.close()

    assert retained == [fake]
    assert cleaned == [fake, fake]

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [
        (line["failed_abandoned_operations"], line["deleted_operations"])
        for line in lines
        if line["event"] == "datasets_operations_aged"
    ] == [(0, 0)]
    assert closed == [True]


@pytest.mark.usefixtures("job_env")
def test_age_operations_counts_the_operations_it_aged_when_the_refusal_delete_fails(
    monkeypatch, capsys
):
    """A refusal delete that fails leaves the operation counts on the aged line, with the
    refusal count null, logs the failure and fails the job."""
    fake = FakeOperationDatasetStore()

    def failing(**_: object) -> int:
        raise DatasetsStoreUnavailable("the delete lost its connection")

    monkeypatch.setattr(restore, "LiveDatasetStore", lambda connections: fake)
    monkeypatch.setattr(maintenance_references, "LiveDatasetStore", lambda connections: fake)
    monkeypatch.setattr(render_ahead, "LiveDatasetStore", lambda connections: fake)
    monkeypatch.setattr(upkeep, "LiveDatasetStore", lambda connections: fake)
    monkeypatch.setattr(restore, "shared_pool", lambda: object())
    monkeypatch.setattr(maintenance_references, "shared_pool", lambda: object())
    monkeypatch.setattr(render_ahead, "shared_pool", lambda: object())
    monkeypatch.setattr(upkeep, "shared_pool", lambda: object())
    monkeypatch.setattr(restore, "close_shared_pool", lambda: None)
    monkeypatch.setattr(maintenance_references, "close_shared_pool", lambda: None)
    monkeypatch.setattr(render_ahead, "close_shared_pool", lambda: None)
    monkeypatch.setattr(upkeep, "close_shared_pool", lambda: None)
    monkeypatch.setattr(upkeep, "delete_aged_sum_refusals", failing)
    monkeypatch.setattr(upkeep, "run_v2_retention", lambda *, store: 0)
    monkeypatch.setattr(upkeep, "run_recheck_place_lists", lambda *, store: None)
    try:
        assert maintenance.main(["age-operations"]) == 1
    finally:
        fake.close()

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [
        (
            line["failed_abandoned_operations"],
            line["deleted_operations"],
            line["deleted_sum_refusals"],
        )
        for line in lines
        if line["event"] == "datasets_operations_aged"
    ] == [(0, 0, None)]
    assert [
        (line["task"], line["step"])
        for line in lines
        if line["event"] == "datasets_maintenance_failed"
    ] == [("age-operations", "delete_aged_sum_refusals")]


class _V2TablesStore:
    """A store whose database has the v2 tables."""

    @contextmanager
    def transaction(self, *, deadline: float | None = None):
        class _Transaction:
            def fetch_one(self, sql: str, params: object = ()) -> dict:
                return {"?column?": 1}

        yield _Transaction()


def test_a_failed_v2_retention_step_logs_its_type_and_frames(monkeypatch, capsys):
    def failing(store: object) -> int:
        raise RuntimeError("the mark lost its connection")

    monkeypatch.setattr(upkeep, "mark_expired", failing)

    assert upkeep.run_v2_retention(store=_V2TablesStore()) == 1

    [line] = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert {key: line[key] for key in ("event", "severity", "step", "error", "error_type")} == {
        "event": "datasets_maintenance_failed",
        "severity": "ERROR",
        "step": "mark_expired",
        "error": "RuntimeError: the mark lost its connection",
        "error_type": "RuntimeError",
    }
    assert line["stack_trace"].startswith("Traceback")
    assert "in failing" in line["stack_trace"]


@pytest.mark.usefixtures("job_env")
def test_sweep_runs_from_the_job_environment_alone(monkeypatch, capsys):
    store = FakeVersionRecordDatasetStore()
    opened: list[dict[Tier, str]] = []

    def _artifact_store(*, buckets: dict[Tier, str], inventory):
        opened.append(buckets)
        return FakeArtifactStore()

    monkeypatch.setattr(restore, "LiveDatasetStore", lambda connections: store)
    monkeypatch.setattr(maintenance_references, "LiveDatasetStore", lambda connections: store)
    monkeypatch.setattr(render_ahead, "LiveDatasetStore", lambda connections: store)
    monkeypatch.setattr(upkeep, "LiveDatasetStore", lambda connections: store)
    monkeypatch.setattr(restore, "shared_pool", lambda: object())
    monkeypatch.setattr(maintenance_references, "shared_pool", lambda: object())
    monkeypatch.setattr(render_ahead, "shared_pool", lambda: object())
    monkeypatch.setattr(upkeep, "shared_pool", lambda: object())
    monkeypatch.setattr(restore, "close_shared_pool", lambda: None)
    monkeypatch.setattr(maintenance_references, "close_shared_pool", lambda: None)
    monkeypatch.setattr(render_ahead, "close_shared_pool", lambda: None)
    monkeypatch.setattr(upkeep, "close_shared_pool", lambda: None)
    monkeypatch.setattr(render_ahead, "LiveArtifactStore", _artifact_store)
    monkeypatch.setattr(upkeep, "LiveArtifactStore", _artifact_store)
    try:
        assert maintenance.main(["sweep"]) == 0
    finally:
        store.close()

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert {line["tier"] for line in lines if line["event"] == "datasets_reconciliation_sweep"} == {
        "working",
        "pinned",
    }
    assert opened == [{Tier.working: "working-bucket", Tier.pinned: "pinned-bucket"}]


@pytest.mark.usefixtures("job_env")
@pytest.mark.parametrize(
    ("outcome", "status", "severity"),
    [
        (PinnedDeletes(deferred=["cv_busy"]), 1, "WARNING"),
        (PinnedDeletes(failed=["cv_failed/"]), 1, "ERROR"),
        (PinnedDeletes(deferred=["cv_busy"], failed=["cv_failed/"]), 1, "ERROR"),
        (PinnedDeletes(versions=["cv_busy"]), 0, "INFO"),
    ],
)
def test_delete_expired_pinned_reports_work_left_for_a_rerun(
    monkeypatch, capsys, outcome, status, severity
):
    monkeypatch.setattr(upkeep, "shared_pool", lambda: object())
    monkeypatch.setattr(upkeep, "close_shared_pool", lambda: None)
    monkeypatch.setattr("dfo_apis.stores.artifacts.store.storage.Client", FakeGCSClient)
    monkeypatch.setattr(upkeep, "delete_marked", lambda store, pinned: outcome)

    assert maintenance.main(["admin", "delete-expired-pinned"]) == status

    report = json.loads(capsys.readouterr().out)
    assert report["event"] == "datasets_expired_pinned_deleted"
    assert report["severity"] == severity
    assert report["versions"] == outcome.versions
    assert report["deferred_versions"] == outcome.deferred
    assert report["failed_deletes"] == outcome.failed


def test_a_share_taken_down_twice_is_logged_once_taken_down_and_once_not_found(capsys):
    store = LiveShareStore(store=FakePresentationStore())
    share = store.create_share(
        kind="card", mode="live", title=None, write_token_sha256=None, cards=[], renderings={}
    )

    maintenance_references.run_take_down_share(share_store=store, share_id=share.id)
    maintenance_references.run_take_down_share(share_store=store, share_id=share.id)

    with pytest.raises(ShareNotFound):
        store.read_share(share_id=share.id)
    assert [
        (line["event"], line["share_id"])
        for line in map(json.loads, capsys.readouterr().out.splitlines())
    ] == [
        ("presentation_share_taken_down", share.id),
        ("presentation_share_take_down_not_found", share.id),
    ]


@pytest.mark.parametrize("share_id", ["short", "k3Qx8vT/", "k3Qx8vTa9"])
def test_take_down_share_refuses_an_id_that_is_not_a_share_id_before_opening_a_store(
    capsys, monkeypatch, share_id
):
    def no_pool():
        raise AssertionError("the store was opened")

    monkeypatch.setattr(provider, "shared_pool", no_pool)

    assert maintenance.main(["take-down-share", share_id]) == 1

    [line] = map(json.loads, capsys.readouterr().out.splitlines())
    assert (line["event"], line["severity"], line["share_id"]) == (
        "presentation_share_take_down_refused",
        "ERROR",
        share_id,
    )


@pytest.mark.parametrize(
    ("task", "output"),
    [("render-ahead", None), ("diff-recipes", "--report"), ("record-recipe-golden", "--out")],
)
@pytest.mark.parametrize(
    ("env", "memory_limit", "refusal", "carried"),
    [
        pytest.param(
            {"DATASETS_WORKER_GROUPBY_FOLD_MAX_ROWS": "1600000"},
            None,
            WorkerFoldBelowAsyncRows,
            {"worker_fold_max_rows": 1_600_000, "async_max_rows": 2_000_000},
            id="worker-fold-below-async-rows",
        ),
        pytest.param(
            {},
            4 * 2**30,
            LedgerPastMemory,
            {"limit_bytes": 4 * 2**30, "idle_bytes": 1_190 * 2**20},
            id="ledger-past-a-4-gib-container",
        ),
    ],
)
def test_a_task_folding_under_the_one_holder_ledger_refuses_to_start_before_opening_a_store(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    capsys,
    task: str,
    output: str | None,
    env: dict[str, str],
    memory_limit: int | None,
    refusal: type[Exception],
    carried: dict[str, int],
):
    """A maintenance task that sizes a one-holder ledger, or folds under its ceiling, checks it
    at start: a worker fold ceiling below `async_max_rows`, or a ledger that beside the idle
    process passes the container's memory limit, writes one `datasets_maintenance_failed` line
    and exits 1 before any store, release or client opens."""
    for variable, value in env.items():
        monkeypatch.setenv(variable, value)
    limit = tmp_path / "memory.max"
    limit.write_text("max\n" if memory_limit is None else f"{memory_limit}\n")
    monkeypatch.setattr(config_module, "CGROUP_MEMORY_LIMITS", (limit,))
    checked: list[Exception] = []
    check = job_budget.check_one_holder

    def recording(build: DatasetsBuildSettings, *, task: str) -> None:
        try:
            check(build, task=task)
        except Exception as exc:
            checked.append(exc)
            raise

    def unopened(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("opened before the check")

    monkeypatch.setattr(job_budget, "check_one_holder", recording)
    monkeypatch.setattr(render_ahead, "check_one_holder", recording)
    monkeypatch.setattr(restore, "shared_pool", unopened)
    monkeypatch.setattr(maintenance_references, "shared_pool", unopened)
    monkeypatch.setattr(render_ahead, "shared_pool", unopened)
    monkeypatch.setattr(upkeep, "shared_pool", unopened)
    monkeypatch.setattr(render_ahead, "get_release_service", unopened)

    argv = [task] if output is None else [task, output, str(tmp_path / "out")]
    assert maintenance.main(argv) == 1

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [(line["event"], line["severity"], line["task"]) for line in lines] == [
        ("datasets_maintenance_failed", "ERROR", task)
    ]
    [exc] = checked
    assert isinstance(exc, refusal)
    assert {name: getattr(exc, name) for name in carried} == carried


@pytest.mark.parametrize(
    "background_queue", ["projects/p/locations/l/queues/background", None], ids=["set", "unset"]
)
def test_recover_builds_its_task_client_on_both_queues(
    monkeypatch: pytest.MonkeyPatch, background_queue: str | None
) -> None:
    """`recover` re-dispatches a background build on the background queue when one is set."""
    built: list[dict[str, object]] = []

    class _Client:
        def close(self) -> None:
            pass

    def build(**kwargs: object) -> _Client:
        built.append(kwargs)
        return _Client()

    monkeypatch.setenv("DFO_WORKER_URL", "https://worker.example.org")
    monkeypatch.setenv(
        "DFO_WORKER_INVOKER_SERVICE_ACCOUNT", "invoker@example.iam.gserviceaccount.com"
    )
    monkeypatch.setenv("DFO_TASKS_QUEUE", "projects/p/locations/l/queues/default")
    if background_queue is None:
        monkeypatch.delenv("DFO_TASKS_BACKGROUND_QUEUE", raising=False)
    else:
        monkeypatch.setenv("DFO_TASKS_BACKGROUND_QUEUE", background_queue)
    monkeypatch.setattr(upkeep, "build_live_task_client", build)
    monkeypatch.setattr(upkeep, "run_over_artifacts", lambda task, run: 0)

    assert upkeep.recover_command() == 0

    [kwargs] = built
    assert (kwargs["queue"], kwargs["background_queue"]) == (
        "projects/p/locations/l/queues/default",
        background_queue,
    )


_CITED_GATE = [
    "admin",
    "cited-frames-gate",
    "--ai-bucket",
    "ai-frames",
    "--conversation-export",
    "exports/conversation-frames/v1/20261215T090000Z.jsonl",
    "--sha256",
    "0" * 64,
]


def test_the_cited_frames_gate_refuses_a_pair_accepted_twice_before_it_reads_a_store(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    from dfo_apis.maintenance import cited_gate

    def unread() -> None:
        raise AssertionError("the gate read its settings")

    monkeypatch.setattr(cited_gate, "MaintenanceSettings", unread)
    accepts = ["--accept", "spec_a@cv_b=rebuilt by route 8", "--accept", "spec_a@cv_b=again"]

    assert maintenance.main([*_CITED_GATE, *accepts]) == 1

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [(line["event"], line["task"]) for line in lines] == [
        ("datasets_maintenance_failed", "cited-frames-gate")
    ]


@pytest.mark.parametrize("task", ["backfill-cited-frames", "cited-frames-gate"])
def test_a_cited_frames_run_with_no_storage_credentials_refuses_before_a_store_opens(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], task: str
):
    """The ai bucket's client is made first, and missing credentials refuse as `unreadable`."""
    from google.auth.exceptions import DefaultCredentialsError

    from dfo_apis.maintenance import cited_frames, cited_gate, conversation_export

    def no_credentials() -> None:
        raise DefaultCredentialsError("Your default credentials were not found.")

    def no_store() -> None:
        raise AssertionError("the run opened the store")

    module = cited_frames if task == "backfill-cited-frames" else cited_gate
    monkeypatch.setattr(module, "MaintenanceSettings", lambda: object())
    monkeypatch.setattr(module, "shared_pool", no_store)
    monkeypatch.setattr(cited_frames.TaskClientSettings, "from_env", lambda: object())
    monkeypatch.setattr(conversation_export.storage, "Client", no_credentials)
    pinned = {"ai_bucket": "ai-frames", "conversation_export": "e.jsonl", "sha256": "0" * 64}

    if task == "backfill-cited-frames":
        exit_code = cited_frames.backfill_cited_frames_command(
            **pinned, dry_run=True, inventory=no_store
        )
    else:
        exit_code = cited_gate.cited_frames_gate_command(**pinned, references=no_store)

    assert exit_code == 1
    [failed] = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert (failed["event"], failed["task"], failed["reason"]) == (
        "datasets_maintenance_failed",
        task,
        "unreadable",
    )
    assert "DefaultCredentialsError" in failed["error"]


def _pin_command(monkeypatch: pytest.MonkeyPatch, task: str, run: Callable[..., object]) -> int:
    """Run `task` through its command, a dry run over stand-in stores, with `run` in place of
    the move and its export unread."""
    from dfo_apis.maintenance import cited_frames, pin_migration

    module = cited_frames if task == "backfill-cited-frames" else pin_migration
    settings = SimpleNamespace(artifact_bucket_working="working", artifact_bucket_pinned="pinned")
    monkeypatch.setattr(module, "MaintenanceSettings", lambda: settings)
    monkeypatch.setattr(module, "LiveArtifactStore", MagicMock())
    monkeypatch.setattr("dfo_apis.presentation.store.provider.shared_pool", MagicMock())
    if module is pin_migration:
        monkeypatch.setattr(module, "migrate_pins", run)
        monkeypatch.setattr(module, "report_migration", lambda *_, **__: 0)
        return pin_migration.migrate_pins_command(dry_run=True)
    monkeypatch.setattr(cited_frames.TaskClientSettings, "from_env", MagicMock())
    monkeypatch.setattr(module, "build_live_task_client", MagicMock())
    monkeypatch.setattr(module, "bucket_reads", MagicMock())
    monkeypatch.setattr(module, "read_conversation_export", MagicMock())
    monkeypatch.setattr(module, "backfill_cited_frames", run)
    monkeypatch.setattr(module, "report_backfill", lambda *_, **__: 0)
    return cited_frames.backfill_cited_frames_command(
        ai_bucket="ai-frames",
        conversation_export="e.jsonl",
        sha256="0" * 64,
        dry_run=True,
        inventory=lambda *_: (),
    )


_PIN_COMMANDS = pytest.mark.parametrize("task", ["migrate-pins", "backfill-cited-frames"])


@pytest.mark.unbound_release
@_PIN_COMMANDS
def test_a_pin_command_runs_under_the_served_release_and_leaves_none_bound(
    monkeypatch: pytest.MonkeyPatch, task: str
):
    from dfo_apis.maintenance import cited_frames, pin_migration

    for module in (cited_frames, pin_migration):
        monkeypatch.setattr(module, "shared_pool", MagicMock())
    bound: list[Release | None] = []

    assert (
        _pin_command(monkeypatch, task, lambda *_, **__: bound.append(bound_release_or_none())) == 0
    )

    assert bound == [get_release_service().snapshot()]
    assert bound_release_or_none() is None


@pytest.mark.unbound_release
@_PIN_COMMANDS
def test_a_pin_command_with_no_release_to_open_stops_before_a_store_opens(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    task: str,
):
    from dfo_apis.maintenance import cited_frames, pin_migration

    def unopened(*_: object, **__: object) -> None:
        raise AssertionError("the run went on with no release")

    for module in (cited_frames, pin_migration):
        monkeypatch.setattr(module, "shared_pool", unopened)
    monkeypatch.setenv(URI_ENV_VAR, tmp_path.as_uri())

    with release_singleton.isolated():
        assert _pin_command(monkeypatch, task, unopened) == 1

    [failed] = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert (failed["event"], failed["severity"], failed["task"], failed["reason"]) == (
        "datasets_maintenance_failed",
        "ERROR",
        task,
        "graph_release_unavailable",
    )


@pytest.mark.parametrize(
    "value", ["spec_a@cv_b", "spec_a@cv_b=  ", "spec_a=reason", "@cv_b=reason"]
)
def test_a_cited_frames_gate_accept_needs_a_pair_and_a_reason(value: str):
    with pytest.raises(SystemExit) as exited:
        maintenance.main([*_CITED_GATE, "--accept", value])
    assert exited.value.code == 2


@pytest.mark.parametrize(
    "options",
    [
        [],
        ["--all", "--source", "OECD_DAC2A"],
        ["--all", "--empty"],
        ["--operation", "growth", "--variable", "SomeVariable"],
        ["--shape", "stat_type=sum", "--shape", "stat_type=mean"],
    ],
    ids=["none", "all-and-one", "all-and-empty", "operation-of-a-base", "field-twice"],
)
def test_mark_stale_refuses_options_that_select_nothing_or_contradict_before_a_store_opens(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], options: list[str]
):
    from dfo_apis.maintenance import mark_stale

    def unread() -> None:
        raise AssertionError("the run opened the store")

    monkeypatch.setattr(mark_stale, "shared_pool", unread)
    command = ["admin", "mark-stale", "--before", "2026-12-22T10:00:00Z", "--apply", "9"]

    assert maintenance.main([*command, *options]) == 1

    [line] = [json.loads(text) for text in capsys.readouterr().out.splitlines()]
    assert (line["event"], line["task"]) == ("datasets_maintenance_failed", "mark-stale")


@pytest.mark.parametrize(
    "options",
    [
        ["--before", "2026-12-22T10:00:00", "--all"],
        ["--before", "2026-12-22T10:00:00Z", "--operation", "grow"],
        ["--before", "2026-12-22T10:00:00Z", "--shape", "measured_property=amount"],
    ],
    ids=["no-offset", "unknown-operation", "unknown-shape-field"],
)
def test_mark_stale_takes_no_malformed_option(options: list[str]):
    with pytest.raises(SystemExit) as exited:
        maintenance.main(["admin", "mark-stale", *options])

    assert exited.value.code == 2


def test_mark_stale_selects_a_shape_in_either_identity_version():
    from dfo_apis.maintenance.mark_stale import Selection

    selection = Selection(shape={"measure": "amount", "population_type": "Aid"})
    stored = [
        {"shape": {"measure": "amount", "population_type": "Aid", "slots": {}}},
        {
            "shape": {
                "kind": "statvar_schema",
                "measured_property": "amount",
                "population_type": "Aid",
            }
        },
        {"shape": {"measure": "amount", "population_type": "Loan"}},
        {"shape": {"kind": "stat_var", "id": "amount"}},
        {"inputs": {"aid": "spec_a"}, "steps": [{"as": "top", "op": "rank"}]},
    ]

    assert [selection.matches((), definition) for definition in stored] == [
        True,
        True,
        False,
        False,
        False,
    ]


@pytest.mark.parametrize(
    ("definition", "traced", "counted"),
    [
        ({"shape": {"measure": "gdp", "stat_type": "growthRate"}}, False, True),
        ({"shape": {"kind": "statvar_schema", "stat_type": "growthRate"}}, False, True),
        ({"shape": {"variable": "SomeVariable"}}, True, True),
        ({"shape": {"variable": "SomeVariable"}}, False, False),
        ({"shape": {"variable": "SomeVariable"}}, None, None),
        ({"shape": {"measure": "gdp", "stat_type": "measuredValue"}}, None, False),
        ({"inputs": {"a": "spec_a"}, "steps": [{"op": "growth"}]}, True, False),
    ],
    ids=["public", "legacy", "traced", "traced-level", "unstated", "level", "derived"],
)
def test_a_growth_rate_base_is_named_by_its_definition_or_its_trace(
    definition: dict[str, object], traced: bool | None, counted: bool | None
):
    from dfo_apis.maintenance.mark_stale import _growth_rate_base
    from dfo_apis.stores.database.v2_versions import BuiltHead

    head = BuiltHead(
        dataset_id="spec_a",
        head_read_at=None,
        stale_at=None,
        sources=(),
        identity_bytes=b"{}",
        rows=0,
        withdrawn=False,
        traced_growth_rate=traced,
    )

    assert _growth_rate_base(head, definition) is counted


@pytest.mark.parametrize("state", ["55P03", "57014"], ids=["lock", "statement"])
def test_mark_stale_ends_a_timed_out_run_with_one_line_and_exit_1(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], state: str
):
    from dfo_apis.maintenance import mark_stale

    def timed_out(*args: object, **kwargs: object) -> int:
        raise RuntimeError({"C": state})

    monkeypatch.setenv("DFO_PUBLIC_SITE_URL", "https://site.invalid")
    monkeypatch.setattr(mark_stale, "shared_pool", lambda: None)
    monkeypatch.setattr(mark_stale, "close_shared_pool", lambda: None)
    monkeypatch.setattr(mark_stale, "LiveDatasetStore", lambda **kwargs: None)
    monkeypatch.setattr(mark_stale, "run_mark_stale", timed_out)

    code = maintenance.main(["admin", "mark-stale", "--before", "2026-12-22T10:00:00Z", "--all"])

    [line] = [json.loads(text) for text in capsys.readouterr().out.splitlines()]
    assert code == 1
    assert (line["event"], line["task"]) == ("datasets_maintenance_failed", "mark-stale")
