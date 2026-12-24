"""`datasets-maintenance` dispatches tasks by subcommand. Its daily sweep reports reconciliation
counts per tier, `age-operations` fails abandoned operations and deletes terminal ones past
the published retention, `backfill-frame1` converts pinned frame1 documents to canonical
frames, `settle` labels the raw pin principals migration 0026 missed and counts the version
rows holding no facts or the enrichment `kind`, and `rewrite-warnings` rewrites stored warnings
in an old format, each reporting structured log lines."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any, get_args
from unittest.mock import MagicMock

import pytest
from dfo_frame_grammar import frame_sha256

from dfo_apis.datasets.admission import pricing
from dfo_apis.datasets.admission.allowance import (
    BUDGET_KEY,
    AllowanceKind,
    ClaimState,
    CopyClaim,
    LiveAllowanceLedger,
    Spend,
)
from dfo_apis.datasets.admission.retention_admission import sweep_budget, sweep_copy_claims
from dfo_apis.datasets.render.render_and_store import (
    render_and_store_canonical_frame,
)
from dfo_apis.datasets.render.renditions import (
    CANONICAL_FRAME_RENDERING,
    linked_stored_frame,
)
from dfo_apis.datasets.runtime import config as config_module
from dfo_apis.datasets.runtime.config import (
    DatasetsBuildSettings,
    LedgerPastMemory,
    WorkerFoldBelowAsyncRows,
    stored_render_rows_fitting,
)
from dfo_apis.datasets.serving.builds.expiry import PinnedDeletes
from dfo_apis.datasets.serving.operations.store import LiveOperationStore
from dfo_apis.datasets.versions.storage.version_store import LiveVersionRecordWriter
from dfo_apis.datasets.wire.records.versions import ArtifactRecord, VersionRecord
from dfo_apis.datasets.wire.refusals.store_errors import DatasetsStoreUnavailable
from dfo_apis.maintenance import (
    capped_place_lists,
    descriptions,
    frame1_backfill,
    frame_facts_backfills,
    render_ahead,
    upkeep,
)
from dfo_apis.maintenance import cli as maintenance
from dfo_apis.maintenance import references as maintenance_references
from dfo_apis.maintenance.recipes import restore
from dfo_apis.maintenance.reconciliation import sweep_tier
from dfo_apis.presentation.store import provider
from dfo_apis.presentation.store.shares import LiveShareStore, ShareNotFound
from dfo_apis.stores.artifacts.errors import ArtifactWriteError
from dfo_apis.stores.artifacts.inventory import LiveArtifactInventory
from dfo_apis.stores.artifacts.store import ExistsRead, LiveArtifactStore, Tier
from dfo_apis.stores.database.migrate import MIGRATIONS_DIR
from dfo_apis.stores.dataset_records.snapshot import (
    EVERY_FACTS_ROW,
    WORKING_TIER_RETENTION,
    FrameLineage,
    LiveSnapshotReader,
    StoredArtifactLocation,
)
from dfo_data_tools.indexes.binding.release import URI_ENV_VAR, bound_release_or_none
from dfo_data_tools.materialise.frames.frame_build import build_frame
from dfo_data_tools.materialise.output.formats import (
    CANONICAL_FRAME_MEDIA_TYPE,
    FRAME1_MEDIA_TYPE,
    read_canonical_frame,
    read_frame1,
    write_frame1,
)
from dfo_data_tools.platform.wire.caller import (
    CALLER_KEY_DIGEST_LENGTH,
    CALLER_KEY_PREFIXES,
    CallerKind,
)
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


_TASKS = ["sweep", "age-operations", "backfill-frame1", "settle"]
# The `maintenance` function each task runs.
_TASK_RUNS = {
    "sweep": "sweep_command",
    "age-operations": "age_operations",
    "backfill-frame1": "backfill_frame1",
    "settle": "settle",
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
    monkeypatch.setattr(descriptions, "LiveDatasetStore", lambda connections: fake)
    monkeypatch.setattr(restore, "LiveDatasetStore", lambda connections: fake)
    monkeypatch.setattr(maintenance_references, "LiveDatasetStore", lambda connections: fake)
    monkeypatch.setattr(render_ahead, "LiveDatasetStore", lambda connections: fake)
    monkeypatch.setattr(upkeep, "LiveDatasetStore", lambda connections: fake)
    monkeypatch.setattr(descriptions, "shared_pool", lambda: object())
    monkeypatch.setattr(restore, "shared_pool", lambda: object())
    monkeypatch.setattr(maintenance_references, "shared_pool", lambda: object())
    monkeypatch.setattr(render_ahead, "shared_pool", lambda: object())
    monkeypatch.setattr(upkeep, "shared_pool", lambda: object())
    monkeypatch.setattr(descriptions, "close_shared_pool", lambda: closed.append(True))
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

    monkeypatch.setattr(descriptions, "LiveDatasetStore", lambda connections: fake)
    monkeypatch.setattr(restore, "LiveDatasetStore", lambda connections: fake)
    monkeypatch.setattr(maintenance_references, "LiveDatasetStore", lambda connections: fake)
    monkeypatch.setattr(render_ahead, "LiveDatasetStore", lambda connections: fake)
    monkeypatch.setattr(upkeep, "LiveDatasetStore", lambda connections: fake)
    monkeypatch.setattr(descriptions, "shared_pool", lambda: object())
    monkeypatch.setattr(restore, "shared_pool", lambda: object())
    monkeypatch.setattr(maintenance_references, "shared_pool", lambda: object())
    monkeypatch.setattr(render_ahead, "shared_pool", lambda: object())
    monkeypatch.setattr(upkeep, "shared_pool", lambda: object())
    monkeypatch.setattr(descriptions, "close_shared_pool", lambda: None)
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

    monkeypatch.setattr(descriptions, "LiveDatasetStore", lambda connections: store)
    monkeypatch.setattr(restore, "LiveDatasetStore", lambda connections: store)
    monkeypatch.setattr(maintenance_references, "LiveDatasetStore", lambda connections: store)
    monkeypatch.setattr(render_ahead, "LiveDatasetStore", lambda connections: store)
    monkeypatch.setattr(upkeep, "LiveDatasetStore", lambda connections: store)
    monkeypatch.setattr(descriptions, "shared_pool", lambda: object())
    monkeypatch.setattr(restore, "shared_pool", lambda: object())
    monkeypatch.setattr(maintenance_references, "shared_pool", lambda: object())
    monkeypatch.setattr(render_ahead, "shared_pool", lambda: object())
    monkeypatch.setattr(upkeep, "shared_pool", lambda: object())
    monkeypatch.setattr(descriptions, "close_shared_pool", lambda: None)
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


class _RecordingStore:
    """A store that records each transaction's statements and answers every count with
    `count`."""

    def __init__(self, *, count: int = 0) -> None:
        self.transactions: list[list[str]] = []
        self._count = count

    @contextmanager
    def transaction(self, *, deadline: float | None = None):
        statements: list[str] = []
        self.transactions.append(statements)
        yield _RecordingTransaction(statements, count=self._count)


class _RecordingTransaction:
    def __init__(self, statements: list[str], *, count: int) -> None:
        self._statements = statements
        self._count = count

    def execute(self, sql: str, params: object = None) -> None:
        self._statements.append(sql)

    def fetch_one(self, sql: str, params: object = None) -> dict[str, object]:
        self._statements.append(sql)
        return {"count": self._count}


@pytest.mark.usefixtures("job_env")
@pytest.mark.parametrize(("left", "exit_code", "severity"), [(0, 0, "INFO"), (1, 1, "ERROR")])
def test_settle_runs_from_the_job_environment_alone_and_fails_on_rows_left_unsettled(
    monkeypatch, capsys, left, exit_code, severity
):
    """A version row holding no facts fails every read of it, a raw pin principal matches no
    caller, and a profile naming the enrichment `kind` loses it from the options document, so
    the deploy step running settle fails on any of them."""
    store = _RecordingStore(count=left)
    closed: list[bool] = []
    monkeypatch.setattr(descriptions, "LiveDatasetStore", lambda connections: store)
    monkeypatch.setattr(restore, "LiveDatasetStore", lambda connections: store)
    monkeypatch.setattr(maintenance_references, "LiveDatasetStore", lambda connections: store)
    monkeypatch.setattr(render_ahead, "LiveDatasetStore", lambda connections: store)
    monkeypatch.setattr(upkeep, "LiveDatasetStore", lambda connections: store)
    monkeypatch.setattr(descriptions, "shared_pool", lambda: object())
    monkeypatch.setattr(restore, "shared_pool", lambda: object())
    monkeypatch.setattr(maintenance_references, "shared_pool", lambda: object())
    monkeypatch.setattr(render_ahead, "shared_pool", lambda: object())
    monkeypatch.setattr(upkeep, "shared_pool", lambda: object())
    monkeypatch.setattr(descriptions, "close_shared_pool", lambda: closed.append(True))
    monkeypatch.setattr(restore, "close_shared_pool", lambda: closed.append(True))
    monkeypatch.setattr(maintenance_references, "close_shared_pool", lambda: closed.append(True))
    monkeypatch.setattr(render_ahead, "close_shared_pool", lambda: closed.append(True))
    monkeypatch.setattr(upkeep, "close_shared_pool", lambda: closed.append(True))

    assert maintenance.main(["settle"]) == exit_code

    (statements,) = store.transactions
    assert statements[: len(upkeep.SETTLE_STATEMENTS)] == list(upkeep.SETTLE_STATEMENTS)
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [
        (
            line["severity"],
            line["factless_versions"],
            line["raw_pin_principals"],
            line["legacy_party_kind_profiles"],
        )
        for line in lines
        if line["event"] == "datasets_settled"
    ] == [(severity, left, left, left)]
    assert closed == [True]


@pytest.mark.usefixtures("job_env")
def test_rewrite_warnings_runs_from_the_job_environment_alone(monkeypatch, capsys):
    """`rewrite-warnings` counts each page once it has committed and closes the pool. A page
    that raises fails the task after an `ERROR` line counting only the pages before it."""
    committed = [2, 1]
    failure = RuntimeError("lock timeout")

    def pages(store, *, fail: bool):
        yield committed[0]
        if fail:
            raise failure
        yield committed[1]

    closed: list[bool] = []
    monkeypatch.setattr(descriptions, "LiveDatasetStore", lambda connections: object())
    monkeypatch.setattr(restore, "LiveDatasetStore", lambda connections: object())
    monkeypatch.setattr(maintenance_references, "LiveDatasetStore", lambda connections: object())
    monkeypatch.setattr(render_ahead, "LiveDatasetStore", lambda connections: object())
    monkeypatch.setattr(upkeep, "LiveDatasetStore", lambda connections: object())
    monkeypatch.setattr(descriptions, "shared_pool", lambda: object())
    monkeypatch.setattr(restore, "shared_pool", lambda: object())
    monkeypatch.setattr(maintenance_references, "shared_pool", lambda: object())
    monkeypatch.setattr(render_ahead, "shared_pool", lambda: object())
    monkeypatch.setattr(upkeep, "shared_pool", lambda: object())
    monkeypatch.setattr(descriptions, "close_shared_pool", lambda: closed.append(True))
    monkeypatch.setattr(restore, "close_shared_pool", lambda: closed.append(True))
    monkeypatch.setattr(maintenance_references, "close_shared_pool", lambda: closed.append(True))
    monkeypatch.setattr(render_ahead, "close_shared_pool", lambda: closed.append(True))
    monkeypatch.setattr(upkeep, "close_shared_pool", lambda: closed.append(True))

    monkeypatch.setattr(upkeep, "rewrite_old_formats", partial(pages, fail=False))
    assert maintenance.main(["rewrite-warnings"]) == 0
    monkeypatch.setattr(upkeep, "rewrite_old_formats", partial(pages, fail=True))
    assert maintenance.main(["rewrite-warnings"]) == 1

    out, err = capsys.readouterr()
    assert json.loads(err)["error"] == "RuntimeError step='rewrite-warnings': lock timeout"
    lines = [json.loads(line) for line in out.splitlines()]
    assert [
        (line["severity"], line["rewritten_warning_rows"])
        for line in lines
        if line["event"] == "datasets_warnings_rewritten"
    ] == [("INFO", 3), ("ERROR", 2)]
    assert closed == [True, True]


def _statements(sql: str) -> list[str]:
    """`sql`'s statements with comments dropped and whitespace collapsed."""
    code = "\n".join(line for line in sql.splitlines() if not line.lstrip().startswith("--"))
    return [" ".join(statement.split()) for statement in code.split(";") if statement.strip()]


def test_settle_repeats_the_statements_of_0026_for_raw_secrets_alone():
    """After its lock, each settle statement is a statement of migration 0026, whose window it
    closes, with the old shape narrowed from "not a label" to "neither a label nor a caller
    key" (an address's `ip:`, an account's `user:` or a conversation's `conversation:`), so they
    cannot drift apart otherwise. Version facts and the enrichment `kind` are counted only: the
    insert triggers of migrations 0030 and 0033 repair them."""
    migration = (MIGRATIONS_DIR / "0026_artifact_reference_principal_label.sql").read_text()
    expected = [
        statement.replace(
            f"NOT starts_with({column}, 'secret-sha256:')",
            f"{column} !~ '^(secret-sha256:[0-9a-f]{{16}}"
            r"|account:[a-z0-9._-]+@[a-z0-9.-]+\.gserviceaccount\.com"
            "|ip:[0-9a-f]{32}|user:[0-9a-f]{32}|conversation:[0-9a-f]{32})$'",
        )
        for statement, column in zip(
            _statements(migration), ("raw.principal", "raw.principal", "principal"), strict=True
        )
    ]

    lock, *statements = upkeep.SETTLE_STATEMENTS
    assert lock == "LOCK TABLE datasets.artifact_reference IN SHARE ROW EXCLUSIVE MODE"
    assert [" ".join(statement.split()) for statement in statements] == expected


def test_settle_labels_cover_every_caller_kind_and_only_its_well_formed_keys():
    """`_LABELLED` is built from `dfo_data_tools.platform.wire.caller.CALLER_KEY_PREFIXES`, which names a prefix
    for every `CallerKind`, so a pin keyed by a caller of any kind, one added later included, is
    left alone by `settle`, and a raw secret is still rewritten."""
    assert set(CALLER_KEY_PREFIXES) == set(get_args(CallerKind.__value__))
    labelled = re.compile(upkeep.LABELLED.removeprefix("'").removesuffix("'"))
    for prefix in CALLER_KEY_PREFIXES.values():
        # Spliced into a SQL literal and a regular expression, so it must need no escaping.
        assert re.fullmatch(r"[a-z]+:", prefix)
        assert labelled.fullmatch(prefix + "0f" * (CALLER_KEY_DIGEST_LENGTH // 2))
        assert not labelled.fullmatch(prefix + "0" * (CALLER_KEY_DIGEST_LENGTH - 1))
        assert not labelled.fullmatch(prefix + "F" * CALLER_KEY_DIGEST_LENGTH)
    assert labelled.fullmatch("account:website@project.iam.gserviceaccount.com")
    assert not labelled.fullmatch("account:website@project.example")
    assert not labelled.fullmatch("website-secret")


def _frame(value: float):
    return build_frame(
        role_keys=("recipient",),
        rows=[
            {
                "stat_var": "dcid:MalariaGrantDisbursements",
                "recipient": recipient,
                "time_period": "2020",
                "value": value,
                "unit": {"currency": "EUR", "prices": "constant", "base_year": 2024},
            }
            for recipient in ("country/KEN", "country/TGO")
        ],
    )


class _Sink:
    def __init__(self) -> None:
        self.data = b""

    def write(self, data: bytes, /) -> int:
        self.data += bytes(data)
        return len(data)


def _record_frame1_version(
    store,
    artifact_store,
    *,
    content_version: str,
    value: float,
    pinned: bool,
    data: bytes | None = None,
) -> str:
    """A version of `spec_backfill` holding the frame1 document of `_frame(value)`, or `data`,
    and the document's digest."""
    if data is None:
        sink = _Sink()
        write_frame1((_frame(value),), sink=sink)
        data = sink.data
    stored = artifact_store.put(data, tier=Tier.working)
    if pinned:
        artifact_store.copy(stored.digest, from_tier=Tier.working, to_tier=Tier.pinned)
    LiveVersionRecordWriter(store=store).record_version(
        VersionRecord(
            subject_id="spec_backfill",
            subject_kind="spec",
            content_version=content_version,
            schema_version=1,
            facts=FrameLineage(input_content_versions=[]),
            artifacts=(
                ArtifactRecord(
                    artifact_digest=stored.digest,
                    rendering={"format": "frame1"},
                    media_type=FRAME1_MEDIA_TYPE,
                ),
            ),
        )
    )
    return stored.digest


def _backfill_counts(capsys) -> list[tuple[int, int]]:
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    return [
        (line["converted"], line["failed"])
        for line in lines
        if line["event"] == "datasets_frame1_backfilled"
    ]


def test_backfill_links_each_frame1_only_version_as_a_canonical_frame_in_its_tier_once(capsys):
    """A pinned frame1 document converts to a canonical frame in both tiers, and a working one
    to a working canonical frame, each version recording its frame's hash. A second run
    converts nothing."""
    store = FakeVersionRecordDatasetStore()
    try:
        artifact_store = LiveArtifactStore(
            buckets={Tier.working: "working-bucket", Tier.pinned: "pinned-bucket"},
            inventory=LiveArtifactInventory(store=store),
            client=FakeGCSClient(),
        )
        _record_frame1_version(
            store, artifact_store, content_version="cv_pinned", value=1.0, pinned=True
        )
        _record_frame1_version(
            store, artifact_store, content_version="cv_working", value=2.0, pinned=False
        )

        frame1_backfill.run_backfill_frame1(store=store, artifact_store=artifact_store)
        frame1_backfill.run_backfill_frame1(store=store, artifact_store=artifact_store)

        reader = LiveSnapshotReader(store=store, facts_stamp=EVERY_FACTS_ROW)

        def canonical(content_version: str) -> list[StoredArtifactLocation]:
            return [
                location
                for location in reader.read_artifact_locations("spec_backfill", content_version)
                if location.rendering == CANONICAL_FRAME_RENDERING
            ]

        pinned, working = canonical("cv_pinned"), canonical("cv_working")
        assert {(frame.media_type, frame.tier) for frame in pinned} == {
            (CANONICAL_FRAME_MEDIA_TYPE, "working"),
            (CANONICAL_FRAME_MEDIA_TYPE, "pinned"),
        }
        assert [(frame.media_type, frame.tier) for frame in working] == [
            (CANONICAL_FRAME_MEDIA_TYPE, "working")
        ]
        data = artifact_store.get(artifact_digest=pinned[0].artifact_digest, tier=Tier.pinned)
        assert read_canonical_frame(data) == _frame(1.0)
        data = artifact_store.get(artifact_digest=working[0].artifact_digest, tier=Tier.working)
        assert read_canonical_frame(data) == _frame(2.0)
        hashes = {
            content_version: reader.read_version("spec_backfill", content_version).frame_sha256
            for content_version in ("cv_pinned", "cv_working")
        }
    finally:
        store.close()

    assert hashes == {
        "cv_pinned": frame_sha256(_frame(1.0)),
        "cv_working": frame_sha256(_frame(2.0)),
    }
    assert _backfill_counts(capsys) == [(2, 0), (0, 0)]


def _link_canonical_frame(
    store, artifact_store, *, content_version: str, value: float, beside: str | None = None
) -> None:
    """Link a working canonical frame of `_frame(value)` under the `spec_backfill` version,
    recording the version when it links no frame1 document `beside`."""
    record = render_and_store_canonical_frame(
        frame_chunks=(_frame(value),),
        subject_id="spec_backfill",
        content_version=content_version,
        artifact_store=artifact_store,
    )
    artifact = ArtifactRecord(
        artifact_digest=record.artifact_digest,
        rendering=record.rendering,
        media_type=record.media_type,
    )
    writer = LiveVersionRecordWriter(store=store)
    if beside is not None:
        writer.record_replacement_artifact(
            subject_id="spec_backfill",
            content_version=content_version,
            artifact=artifact,
            replaces=beside,
        )
        return
    writer.record_version(
        VersionRecord(
            subject_id="spec_backfill",
            subject_kind="spec",
            content_version=content_version,
            schema_version=1,
            facts=FrameLineage(input_content_versions=[]),
            artifacts=(artifact,),
        )
    )


def test_backfill_selects_frame1_only_versions_and_skips_those_a_canonical_frame_serves(
    capsys,
):
    """The dry run counts and sizes the frame1 documents that alone serve their version, pinned
    or working, and converts nothing. A version that also links a canonical frame is skipped by
    the dry run and the run alike, as is a version holding a canonical frame alone."""
    store = FakeVersionRecordDatasetStore()
    try:
        artifact_store = LiveArtifactStore(
            buckets={Tier.working: "working-bucket", Tier.pinned: "pinned-bucket"},
            inventory=LiveArtifactInventory(store=store),
            client=FakeGCSClient(),
        )
        _record_frame1_version(
            store, artifact_store, content_version="cv_pinned", value=1.0, pinned=True
        )
        _record_frame1_version(
            store, artifact_store, content_version="cv_working", value=2.0, pinned=False
        )
        both = _record_frame1_version(
            store, artifact_store, content_version="cv_both", value=3.0, pinned=False
        )
        _link_canonical_frame(
            store, artifact_store, content_version="cv_both", value=3.0, beside=both
        )
        _link_canonical_frame(store, artifact_store, content_version="cv_parquet", value=4.0)
        sizes = sorted(len(_frame1_bytes(_frame(value))) for value in (1.0, 2.0))

        frame1_backfill.run_backfill_frame1(
            store=store, artifact_store=artifact_store, dry_run=True
        )
        dry = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
        reader = LiveSnapshotReader(store=store, facts_stamp=EVERY_FACTS_ROW)
        unconverted = [
            content_version
            for content_version in ("cv_pinned", "cv_working")
            if not any(
                location.rendering == CANONICAL_FRAME_RENDERING
                for location in reader.read_artifact_locations("spec_backfill", content_version)
            )
        ]
        frame1_backfill.run_backfill_frame1(store=store, artifact_store=artifact_store)
    finally:
        store.close()

    (planned,) = [line for line in dry if line["event"] == "datasets_frame1_backfill_planned"]
    assert {key: planned[key] for key in planned if key.endswith("bytes") or key == "versions"} == {
        "versions": 2,
        "total_bytes": sum(sizes),
        "p50_bytes": sizes[0],
        "p90_bytes": sizes[1],
        "max_bytes": sizes[1],
    }
    assert not [line for line in dry if line["event"] == "datasets_frame1_backfilled"]
    assert unconverted == ["cv_pinned", "cv_working"]
    assert _backfill_counts(capsys) == [(2, 0)]


def _set_working_stored_at(store, locations: list[StoredArtifactLocation], *, at: datetime) -> None:
    """Move the working-tier `stored_at` of each of `locations` to `at`."""
    with store.transaction() as tx:
        for location in locations:
            tx.execute(
                "UPDATE datasets.artifact_location SET stored_at = %s "
                "WHERE artifact_digest = %s AND tier = 'working'",
                (at, location.artifact_digest),
            )


def _delete_working_objects(client: FakeGCSClient, locations: list[StoredArtifactLocation]) -> None:
    """Delete the working-tier objects of `locations`, as the bucket's lifecycle rule does."""
    for location in locations:
        if location.tier == "working":
            client.bucket("working-bucket").objects.pop(location.object_name, None)


def _past_retention() -> datetime:
    return datetime.now(UTC) - WORKING_TIER_RETENTION - timedelta(days=1)


def _planned(lines: list[dict[str, Any]]) -> dict[str, Any]:
    (planned,) = [line for line in lines if line["event"] == "datasets_frame1_backfill_planned"]
    return {key: planned[key] for key in ("versions", "pinned", "working", "aged")}


def test_backfill_pins_a_canonical_frame_for_a_pinned_frame1_beside_a_working_canonical_frame(
    capsys,
):
    """A pinned frame1 document beside a working canonical frame serves once that working copy
    expires. The dry run counts it, the run pins a canonical frame for it, and once the working
    copies have expired and their objects are gone, a read capped below the document serves the
    pinned canonical frame."""
    store = FakeVersionRecordDatasetStore()
    client = FakeGCSClient()
    try:
        artifact_store = LiveArtifactStore(
            buckets={Tier.working: "working-bucket", Tier.pinned: "pinned-bucket"},
            inventory=LiveArtifactInventory(store=store),
            client=client,
        )
        frame1 = _record_frame1_version(
            store, artifact_store, content_version="cv_pinned", value=1.0, pinned=True
        )
        _link_canonical_frame(
            store, artifact_store, content_version="cv_pinned", value=1.0, beside=frame1
        )

        frame1_backfill.run_backfill_frame1(
            store=store, artifact_store=artifact_store, dry_run=True
        )
        frame1_backfill.run_backfill_frame1(store=store, artifact_store=artifact_store)

        reader = LiveSnapshotReader(store=store, facts_stamp=EVERY_FACTS_ROW)
        locations = reader.read_artifact_locations("spec_backfill", "cv_pinned")
        _set_working_stored_at(store, locations, at=_past_retention())
        _delete_working_objects(client, locations)
        served = linked_stored_frame(
            reader.read_artifact_locations("spec_backfill", "cv_pinned"),
            artifact_store=artifact_store,
            now=datetime.now(UTC),
            frame1_max_bytes=1,
        )
    finally:
        store.close()

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert _planned(lines) == {"versions": 1, "pinned": 1, "working": 0, "aged": 0}
    assert [
        (line["converted"], line["failed"])
        for line in lines
        if line["event"] == "datasets_frame1_backfilled"
    ] == [(1, 0)]
    assert served == _frame(1.0)


def test_backfill_converts_an_aged_working_frame1_whose_object_survives(capsys):
    """A working frame1 document past retention whose object is still in the bucket renews on
    a read and then serves, so it is converted to a working canonical frame within retention.
    One whose object is gone cannot serve and is left alone."""
    store = FakeVersionRecordDatasetStore()
    client = FakeGCSClient()
    try:
        artifact_store = LiveArtifactStore(
            buckets={Tier.working: "working-bucket", Tier.pinned: "pinned-bucket"},
            inventory=LiveArtifactInventory(store=store),
            client=client,
        )
        reader = LiveSnapshotReader(store=store, facts_stamp=EVERY_FACTS_ROW)
        for content_version, value in (("cv_aged", 1.0), ("cv_gone", 2.0)):
            _record_frame1_version(
                store, artifact_store, content_version=content_version, value=value, pinned=False
            )
            locations = reader.read_artifact_locations("spec_backfill", content_version)
            _set_working_stored_at(store, locations, at=_past_retention())
            if content_version == "cv_gone":
                _delete_working_objects(client, locations)

        frame1_backfill.run_backfill_frame1(
            store=store, artifact_store=artifact_store, dry_run=True
        )
        frame1_backfill.run_backfill_frame1(store=store, artifact_store=artifact_store)

        now = datetime.now(UTC)
        canonical = {
            content_version: [
                (location.tier, now - location.stored_at < WORKING_TIER_RETENTION)
                for location in reader.read_artifact_locations("spec_backfill", content_version)
                if location.rendering == CANONICAL_FRAME_RENDERING
            ]
            for content_version in ("cv_aged", "cv_gone")
        }
    finally:
        store.close()

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert _planned(lines) == {"versions": 1, "pinned": 0, "working": 0, "aged": 1}
    assert canonical == {"cv_aged": [("working", True)], "cv_gone": []}


def _flat_charge_rows() -> int:
    """The most rows of a canonical frame whose decode fits the flat charge a serving read
    decodes within, one fewer than a version must record to need the job's own budget."""
    return stored_render_rows_fitting(
        DatasetsBuildSettings.from_env().materialise_flat_charge_bytes,
        folds=False,
        fold_max_rows=0,
    )


@pytest.mark.parametrize(
    ("max_rows", "recorded_rows", "hashed"),
    [
        pytest.param(None, None, True, id="within"),
        pytest.param(1, None, False, id="past"),
        # Past the rows a decode within the flat charge holds and within those the job's
        # one-holder ledger holds (`maintenance._job_decode_rows`).
        pytest.param(None, "past_the_flat_charge", True, id="past_the_flat_charge"),
    ],
)
def test_backfill_hashes_a_version_converted_before_conversions_recorded_the_hash(
    max_rows, recorded_rows, hashed, capsys
):
    """A version whose frame1 document an earlier run converted, recording no frame hash, is
    counted `hashless` by the dry run and the verify, and the run records its canonical frame's
    hash, after which the verify passes. A canonical frame past the decode's row bound is
    refused before it is decoded, and the version stays hashless. The bound is the job's own
    budget, so a version recording more rows than a decode within the flat charge holds is
    hashed too."""
    store = FakeVersionRecordDatasetStore()
    try:
        artifact_store = LiveArtifactStore(
            buckets={Tier.working: "working-bucket", Tier.pinned: "pinned-bucket"},
            inventory=LiveArtifactInventory(store=store),
            client=FakeGCSClient(),
        )
        _record_frame1_version(
            store, artifact_store, content_version="cv_earlier", value=1.0, pinned=True
        )
        frame1_backfill.run_backfill_frame1(store=store, artifact_store=artifact_store)
        with store.transaction() as tx:
            tx.execute("UPDATE datasets.version_record SET frame_sha256 = NULL")
        if recorded_rows is not None:
            rows = _flat_charge_rows() + 1
            assert rows <= frame1_backfill.job_decode_rows(frame1_backfill.job_budget_bytes())
            with store.transaction() as tx:
                # The facts of a minted version, whose coverage states `rows`.
                tx.execute(
                    "UPDATE datasets.version_record SET prepared_at = %s, definition = '{}', "
                    "coverage = %s, citation = '{}', trace = '{}', "
                    "input_content_versions = NULL WHERE content_version = 'cv_earlier'",
                    ("2026-01-01T00:00:00+00:00", json.dumps({"rows": rows, "dimensions": []})),
                )
            reader = LiveSnapshotReader(store=store, facts_stamp=EVERY_FACTS_ROW)
            assert frame1_backfill.recorded_rows(reader, "spec_backfill", "cv_earlier") == rows
        capsys.readouterr()

        def verify() -> int:
            return frame1_backfill.run_backfill_frame1(
                store=store, artifact_store=artifact_store, verify=True
            )

        before = verify()
        frame1_backfill.run_backfill_frame1(
            store=store, artifact_store=artifact_store, dry_run=True
        )
        failed = frame1_backfill.run_backfill_frame1(
            store=store, artifact_store=artifact_store, max_rows=max_rows
        )
        after = verify()
        recorded = (
            LiveSnapshotReader(store=store, facts_stamp=EVERY_FACTS_ROW)
            .read_version("spec_backfill", "cv_earlier")
            .frame_sha256
        )
    finally:
        store.close()

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    (planned,) = [line for line in lines if line["event"] == "datasets_frame1_backfill_planned"]
    (run,) = [line for line in lines if line["event"] == "datasets_frame1_backfilled"]
    assert (planned["versions"], planned["hashless"]) == (0, 1)
    assert [
        line["content_version"]
        for line in lines
        if line["event"] == "datasets_frame1_backfill_hashless"
    ] == ["cv_earlier"] * (1 if hashed else 2)
    if hashed:
        assert (before, failed, after) == (1, 0, 0)
        assert (run["converted"], run["hashed"]) == (0, 1)
        assert recorded == frame_sha256(_frame(1.0))
    else:
        assert (before, failed, after) == (1, 1, 1)
        (refused,) = [line for line in lines if line["event"] == "datasets_frame1_backfill_failed"]
        assert (refused["step"], refused["error"].split(":")[0]) == ("hash", "OverCeilingError")
        assert recorded is None


def test_backfill_verify_reports_apart_the_hashless_versions_no_run_can_hash(capsys):
    """A hashless version whose canonical object is gone from its bucket, or whose record
    states more rows than the decode holds (2 here), cannot be hashed by any run, so the
    verify names it `unhashable` in a `WARNING` line and counts it apart, and it never fails
    the verify. The dry run counts it apart the same way, and the run skips it with the same
    line and exits 0. A version a run can hash still fails the verify until the run hashes it.
    The dry run and the verify each list a bucket at most once."""
    store = FakeVersionRecordDatasetStore()
    client = FakeGCSClient()
    try:
        artifact_store = LiveArtifactStore(
            buckets={Tier.working: "working-bucket", Tier.pinned: "pinned-bucket"},
            inventory=LiveArtifactInventory(store=store),
            client=client,
        )
        for value, content_version in enumerate(("cv_hashable", "cv_missing")):
            _record_frame1_version(
                store,
                artifact_store,
                content_version=content_version,
                value=float(value),
                pinned=False,
            )
        # Three rows, one past the bound below, where the others hold two.
        large = build_frame(
            role_keys=("recipient",),
            rows=[
                {
                    "stat_var": "dcid:MalariaGrantDisbursements",
                    "recipient": recipient,
                    "time_period": "2020",
                    "value": 2.0,
                    "unit": {"currency": "EUR", "prices": "constant", "base_year": 2024},
                }
                for recipient in ("country/KEN", "country/TGO", "country/UGA")
            ],
        )
        _record_frame1_version(
            store,
            artifact_store,
            content_version="cv_large",
            value=2.0,
            pinned=False,
            data=_frame1_bytes(large),
        )
        frame1_backfill.run_backfill_frame1(store=store, artifact_store=artifact_store)
        reader = LiveSnapshotReader(store=store, facts_stamp=EVERY_FACTS_ROW)
        _delete_working_objects(
            client,
            [
                location
                for location in reader.read_artifact_locations("spec_backfill", "cv_missing")
                if location.rendering == CANONICAL_FRAME_RENDERING
            ],
        )
        with store.transaction() as tx:
            tx.execute("UPDATE datasets.version_record SET frame_sha256 = NULL")
            # The facts of a minted version, whose coverage states its frame's three rows.
            tx.execute(
                "UPDATE datasets.version_record SET prepared_at = %s, definition = '{}', "
                "coverage = %s, citation = '{}', trace = '{}', input_content_versions = NULL "
                "WHERE content_version = 'cv_large'",
                ("2026-01-01T00:00:00+00:00", json.dumps({"rows": 3, "dimensions": []})),
            )
        capsys.readouterr()
        listings: list[Tier] = []
        list_bucket = artifact_store.list

        def listing(*, tier: Tier) -> frozenset[str]:
            listings.append(tier)
            return list_bucket(tier=tier)

        artifact_store.list = listing  # ty: ignore[invalid-assignment]

        def listed_once(**options: Any) -> int:
            listings.clear()
            code = frame1_backfill.run_backfill_frame1(
                store=store, artifact_store=artifact_store, max_rows=2, **options
            )
            assert sorted(listings) == sorted(set(listings))
            return code

        before = listed_once(verify=True)
        listed_once(dry_run=True)
        failed = frame1_backfill.run_backfill_frame1(
            store=store, artifact_store=artifact_store, max_rows=2
        )
        after = listed_once(verify=True)
    finally:
        store.close()

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    verified = [
        (line["hashless"], line["unhashable"])
        for line in lines
        if line["event"] == "datasets_frame1_backfill_verified"
    ]
    unhashable = [
        (line["content_version"], line["reason"], line["severity"])
        for line in lines
        if line["event"] == "datasets_frame1_backfill_unhashable"
    ]
    (run,) = [line for line in lines if line["event"] == "datasets_frame1_backfilled"]
    (planned,) = [line for line in lines if line["event"] == "datasets_frame1_backfill_planned"]
    assert (before, failed, after) == (1, 0, 0)
    assert verified == [(1, 2), (0, 2)]
    assert (planned["hashless"], planned["unhashable"]) == verified[0]
    assert (run["hashed"], run["unhashable"], run["failed"]) == (1, 2, 0)
    assert (
        unhashable
        == [
            ("cv_large", "past_decode_bound", "WARNING"),
            ("cv_missing", "object_missing", "WARNING"),
        ]
        * 3
    )
    assert not [line for line in lines if line["event"] == "datasets_frame1_backfill_failed"]
    assert [
        line["content_version"]
        for line in lines
        if line["event"] == "datasets_frame1_backfill_hashless"
    ] == ["cv_hashable"]


@pytest.mark.usefixtures("job_env")
def test_backfill_verify_fails_while_a_frame1_copy_outlives_its_canonical_copies(
    monkeypatch, capsys
):
    """`--verify` names each version with a frame1 copy no canonical copy outlives, counts them
    per exposure and exits 1, and after the run reports zero and exits 0. A working canonical
    frame stored before its working frame1 document counts until the run renews it."""
    store = FakeVersionRecordDatasetStore()
    client = FakeGCSClient()
    artifact_store = LiveArtifactStore(
        buckets={Tier.working: "working-bucket", Tier.pinned: "pinned-bucket"},
        inventory=LiveArtifactInventory(store=store),
        client=client,
    )
    monkeypatch.setattr(descriptions, "LiveDatasetStore", lambda connections: store)
    monkeypatch.setattr(restore, "LiveDatasetStore", lambda connections: store)
    monkeypatch.setattr(maintenance_references, "LiveDatasetStore", lambda connections: store)
    monkeypatch.setattr(render_ahead, "LiveDatasetStore", lambda connections: store)
    monkeypatch.setattr(upkeep, "LiveDatasetStore", lambda connections: store)
    monkeypatch.setattr(descriptions, "shared_pool", lambda: object())
    monkeypatch.setattr(restore, "shared_pool", lambda: object())
    monkeypatch.setattr(maintenance_references, "shared_pool", lambda: object())
    monkeypatch.setattr(render_ahead, "shared_pool", lambda: object())
    monkeypatch.setattr(upkeep, "shared_pool", lambda: object())
    monkeypatch.setattr(descriptions, "close_shared_pool", lambda: None)
    monkeypatch.setattr(restore, "close_shared_pool", lambda: None)
    monkeypatch.setattr(maintenance_references, "close_shared_pool", lambda: None)
    monkeypatch.setattr(render_ahead, "close_shared_pool", lambda: None)
    monkeypatch.setattr(upkeep, "close_shared_pool", lambda: None)
    monkeypatch.setattr(render_ahead, "LiveArtifactStore", lambda **_: artifact_store)
    monkeypatch.setattr(upkeep, "LiveArtifactStore", lambda **_: artifact_store)
    try:
        reader = LiveSnapshotReader(store=store, facts_stamp=EVERY_FACTS_ROW)
        _record_frame1_version(
            store, artifact_store, content_version="cv_pinned", value=1.0, pinned=True
        )
        _record_frame1_version(
            store, artifact_store, content_version="cv_working", value=2.0, pinned=False
        )
        _record_frame1_version(
            store, artifact_store, content_version="cv_aged", value=3.0, pinned=False
        )
        _set_working_stored_at(
            store,
            reader.read_artifact_locations("spec_backfill", "cv_aged"),
            at=_past_retention(),
        )
        stale = _record_frame1_version(
            store, artifact_store, content_version="cv_stale", value=4.0, pinned=False
        )
        _link_canonical_frame(
            store, artifact_store, content_version="cv_stale", value=4.0, beside=stale
        )
        _set_working_stored_at(
            store,
            [
                location
                for location in reader.read_artifact_locations("spec_backfill", "cv_stale")
                if location.rendering == CANONICAL_FRAME_RENDERING
            ],
            at=datetime.now(UTC) - timedelta(days=10),
        )

        before = maintenance.main(["backfill-frame1", "--verify"])
        run = maintenance.main(["backfill-frame1"])
        after = maintenance.main(["backfill-frame1", "--verify"])
    finally:
        store.close()

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert (before, run, after) == (1, 0, 0)
    assert [
        (line["content_version"], line["exposure"])
        for line in lines
        if line["event"] == "datasets_frame1_backfill_unconverted"
    ] == [
        ("cv_aged", "aged"),
        ("cv_pinned", "pinned"),
        ("cv_stale", "working"),
        ("cv_working", "working"),
    ]
    assert [
        {key: line[key] for key in ("versions", "pinned", "working", "aged", "hashless")}
        for line in lines
        if line["event"] == "datasets_frame1_backfill_verified"
    ] == [
        {"versions": 4, "pinned": 1, "working": 2, "aged": 1, "hashless": 0},
        {"versions": 0, "pinned": 0, "working": 0, "aged": 0, "hashless": 0},
    ]


def test_backfill_gives_each_canonical_frame_the_references_of_the_frame1_it_replaces():
    """The daily sweep counts a pinned digest referenced by its `artifact_reference` rows, so
    every reference the frame1 held, live or removed, is copied to the canonical frame."""
    store = FakeVersionRecordDatasetStore()
    try:
        artifact_store = LiveArtifactStore(
            buckets={Tier.working: "working-bucket", Tier.pinned: "pinned-bucket"},
            inventory=LiveArtifactInventory(store=store),
            client=FakeGCSClient(),
        )
        _record_frame1_version(
            store, artifact_store, content_version="cv_pinned", value=1.0, pinned=True
        )
        reader = LiveSnapshotReader(store=store, facts_stamp=EVERY_FACTS_ROW)
        (frame1,) = {
            location.artifact_digest
            for location in reader.read_artifact_locations("spec_backfill", "cv_pinned")
        }
        references = [
            ("secret-sha256:aaaa", "pin", "2026-01-01T00:00:00+00:00", None),
            (
                "presentation:chart",
                "presentation",
                "2026-02-01T00:00:00+00:00",
                "2026-03-01T00:00:00+00:00",
            ),
        ]
        with store.transaction() as tx:
            for principal, kind, created_at, removed_at in references:
                tx.execute(
                    "INSERT INTO datasets.artifact_reference (principal, artifact_digest, "
                    "subject_id, content_version, reference_kind, created_at, removed_at) "
                    "VALUES (%s, %s, 'spec_backfill', 'cv_pinned', %s, %s, %s)",
                    (principal, frame1, kind, created_at, removed_at),
                )

        frame1_backfill.run_backfill_frame1(store=store, artifact_store=artifact_store)

        (frame,) = {
            location.artifact_digest
            for location in reader.read_artifact_locations("spec_backfill", "cv_pinned")
            if location.rendering == CANONICAL_FRAME_RENDERING
        }

        def _references(digest: str) -> list[tuple[object, ...]]:
            with store.transaction() as tx:
                rows = tx.fetch_all(
                    "SELECT principal, reference_kind, created_at, removed_at "
                    "FROM datasets.artifact_reference WHERE artifact_digest = %s "
                    "AND subject_id = 'spec_backfill' AND content_version = 'cv_pinned' "
                    "ORDER BY principal",
                    (digest,),
                )
            return [tuple(row.values()) for row in rows]

        assert len(_references(frame1)) == 2
        assert _references(frame) == _references(frame1)
        pinned = sweep_tier(
            store=store, artifact_store=artifact_store, tier=Tier.pinned, now=datetime.now(UTC)
        )
        assert pinned.unreferenced_pinned_digests == frozenset()
    finally:
        store.close()


def _rendering_another_frame(**kwargs: object):
    """`render_and_store_canonical_frame` storing another frame than the one it is given."""
    return render_and_store_canonical_frame(**{**kwargs, "frame_chunks": (_frame(9.0),)})


@pytest.mark.usefixtures("job_env")
def test_backfill_exits_non_zero_when_a_version_cannot_be_converted(monkeypatch, capsys):
    """A pinned frame1 whose canonical frame does not read back as its frame stays
    unconverted, and the execution fails, so nothing gated on the backfill reads it as
    complete."""
    store = FakeVersionRecordDatasetStore()
    artifact_store = LiveArtifactStore(
        buckets={Tier.working: "working-bucket", Tier.pinned: "pinned-bucket"},
        inventory=LiveArtifactInventory(store=store),
        client=FakeGCSClient(),
    )
    monkeypatch.setattr(descriptions, "LiveDatasetStore", lambda connections: store)
    monkeypatch.setattr(restore, "LiveDatasetStore", lambda connections: store)
    monkeypatch.setattr(maintenance_references, "LiveDatasetStore", lambda connections: store)
    monkeypatch.setattr(render_ahead, "LiveDatasetStore", lambda connections: store)
    monkeypatch.setattr(upkeep, "LiveDatasetStore", lambda connections: store)
    monkeypatch.setattr(descriptions, "shared_pool", lambda: object())
    monkeypatch.setattr(restore, "shared_pool", lambda: object())
    monkeypatch.setattr(maintenance_references, "shared_pool", lambda: object())
    monkeypatch.setattr(render_ahead, "shared_pool", lambda: object())
    monkeypatch.setattr(upkeep, "shared_pool", lambda: object())
    monkeypatch.setattr(descriptions, "close_shared_pool", lambda: None)
    monkeypatch.setattr(restore, "close_shared_pool", lambda: None)
    monkeypatch.setattr(maintenance_references, "close_shared_pool", lambda: None)
    monkeypatch.setattr(render_ahead, "close_shared_pool", lambda: None)
    monkeypatch.setattr(upkeep, "close_shared_pool", lambda: None)
    monkeypatch.setattr(render_ahead, "LiveArtifactStore", lambda **_: artifact_store)
    monkeypatch.setattr(upkeep, "LiveArtifactStore", lambda **_: artifact_store)
    try:
        _record_frame1_version(
            store, artifact_store, content_version="cv_pinned", value=1.0, pinned=True
        )
        assert maintenance.main(["backfill-frame1"]) == 0

        _record_frame1_version(
            store, artifact_store, content_version="cv_broken", value=2.0, pinned=True
        )
        monkeypatch.setattr(
            frame1_backfill, "render_and_store_canonical_frame", _rendering_another_frame
        )
        assert maintenance.main(["backfill-frame1"]) == 1
    finally:
        store.close()

    assert _backfill_counts(capsys) == [(1, 0), (0, 1)]


def test_backfill_counts_an_unreadable_frame1_as_failed_and_converts_the_rest(capsys):
    store = FakeVersionRecordDatasetStore()
    try:
        artifact_store = LiveArtifactStore(
            buckets={Tier.working: "working-bucket", Tier.pinned: "pinned-bucket"},
            inventory=LiveArtifactInventory(store=store),
            client=FakeGCSClient(),
        )
        unreadable = json.loads(_frame1_bytes(_frame(2.0)))
        unreadable["rows"][0][unreadable["columns"].index("value")] = "abc"
        for content_version, data in (
            ("cv_a", None),
            ("cv_b", json.dumps(unreadable).encode()),
            ("cv_c", None),
        ):
            _record_frame1_version(
                store,
                artifact_store,
                content_version=content_version,
                value=1.0,
                pinned=True,
                data=data,
            )

        failed = frame1_backfill.run_backfill_frame1(store=store, artifact_store=artifact_store)

        reader = LiveSnapshotReader(store=store, facts_stamp=EVERY_FACTS_ROW)
        converted = [
            content_version
            for content_version in ("cv_a", "cv_b", "cv_c")
            if any(
                location.rendering == CANONICAL_FRAME_RENDERING
                for location in reader.read_artifact_locations("spec_backfill", content_version)
            )
        ]
    finally:
        store.close()

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert failed == 1
    assert converted == ["cv_a", "cv_c"]
    assert [
        line["content_version"]
        for line in lines
        if line["event"] == "datasets_frame1_backfill_failed"
    ] == ["cv_b"]


def test_backfill_skips_a_frame1_whose_decode_passes_the_job_budget_and_blocks_the_verify(
    capsys,
):
    """A frame1 document whose decode (`pricing.frame1_decode_bytes`) passes the job's budget is
    priced from its recorded size and left unread with an `ERROR` line, and the run converts
    the rest. No read can serve that version, so the run and the verify both fail on it, and
    the dry run counts it apart as `unconvertible`."""
    store = FakeVersionRecordDatasetStore()
    try:
        artifact_store = LiveArtifactStore(
            buckets={Tier.working: "working-bucket", Tier.pinned: "pinned-bucket"},
            inventory=LiveArtifactInventory(store=store),
            client=FakeGCSClient(),
        )
        large = build_frame(
            role_keys=("recipient",),
            rows=[
                {
                    "stat_var": "dcid:MalariaGrantDisbursements",
                    "recipient": recipient,
                    "time_period": "2020",
                    "value": 1.0,
                    "unit": {"currency": "EUR", "prices": "constant", "base_year": 2024},
                }
                for recipient in ("country/KEN", "country/TGO", "country/UGA")
            ],
        )
        for content_version, data in (
            ("cv_a", None),
            ("cv_large", _frame1_bytes(large)),
            ("cv_c", None),
        ):
            _record_frame1_version(
                store,
                artifact_store,
                content_version=content_version,
                value=1.0,
                pinned=True,
                data=data,
            )
        reader = LiveSnapshotReader(store=store, facts_stamp=EVERY_FACTS_ROW)
        decodes = {
            content_version: pricing.frame1_decode_bytes(location)
            for content_version in ("cv_a", "cv_large", "cv_c")
            for location in reader.read_artifact_locations("spec_backfill", content_version)
            if location.tier == Tier.working
        }
        budget = max(decodes["cv_a"], decodes["cv_c"])
        assert decodes["cv_large"] > budget
        backfill = partial(
            frame1_backfill.run_backfill_frame1,
            store=store,
            artifact_store=artifact_store,
            budget_bytes=budget,
        )
        before = backfill(verify=True)
        backfill(dry_run=True)
        failed = backfill()
        after = backfill(verify=True)
        converted = [
            content_version
            for content_version in ("cv_a", "cv_large", "cv_c")
            if any(
                location.rendering == CANONICAL_FRAME_RENDERING
                for location in reader.read_artifact_locations("spec_backfill", content_version)
            )
        ]
    finally:
        store.close()

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert (before, failed, after) == (3, 1, 1)
    assert converted == ["cv_a", "cv_c"]
    assert [
        (line["content_version"], line["severity"], line["decode_bytes"], line["budget_bytes"])
        for line in lines
        if line["event"] == "datasets_frame1_backfill_unconvertible"
    ] == [("cv_large", "ERROR", decodes["cv_large"], budget)] * 3
    assert [
        (line["versions"], line["unconvertible"])
        for line in lines
        if line["event"]
        in ("datasets_frame1_backfill_verified", "datasets_frame1_backfill_planned")
    ] == [(2, 1), (2, 1), (0, 1)]
    (run,) = [line for line in lines if line["event"] == "datasets_frame1_backfilled"]
    assert (run["converted"], run["unconvertible"], run["failed"]) == (2, 1, 0)
    assert not [line for line in lines if line["event"] == "datasets_frame1_backfill_failed"]


def test_backfill_converts_a_frame1_past_the_serving_cap_within_the_job_budget(capsys):
    """A 60 MB frame1 document is past the serving decode cap and its decode passes the flat
    charge, but fits the job's own one-holder ledger (`single_holder_bytes`), so the run
    converts it and the verify passes. Whitespace pads the document, so its decode stays cheap
    while its recorded size is the one priced."""
    store = FakeVersionRecordDatasetStore()
    try:
        artifact_store = LiveArtifactStore(
            buckets={Tier.working: "working-bucket", Tier.pinned: "pinned-bucket"},
            inventory=LiveArtifactInventory(store=store),
            client=FakeGCSClient(),
        )
        document = _frame1_bytes(_frame(1.0))
        _record_frame1_version(
            store,
            artifact_store,
            content_version="cv_large",
            value=1.0,
            pinned=True,
            data=document + b" " * (60_000_000 - len(document)),
        )
        reader = LiveSnapshotReader(store=store, facts_stamp=EVERY_FACTS_ROW)
        (location,) = [
            location
            for location in reader.read_artifact_locations("spec_backfill", "cv_large")
            if location.tier == Tier.working
        ]
        settings = DatasetsBuildSettings.from_env()
        assert location.size_bytes > settings.frame1_decode_max_bytes
        assert pricing.frame1_decode_bytes(location) > settings.materialise_flat_charge_bytes
        backfill = partial(
            frame1_backfill.run_backfill_frame1, store=store, artifact_store=artifact_store
        )
        before = backfill(verify=True)
        failed = backfill()
        after = backfill(verify=True)
        converted = any(
            location.rendering == CANONICAL_FRAME_RENDERING
            for location in reader.read_artifact_locations("spec_backfill", "cv_large")
        )
    finally:
        store.close()

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert (before, failed, after) == (1, 0, 0)
    assert converted
    assert not [line for line in lines if line["event"] == "datasets_frame1_backfill_unconvertible"]


def _frame1_bytes(frame) -> bytes:
    sink = _Sink()
    write_frame1((frame,), sink=sink)
    return sink.data


def _without(column: str) -> Callable[[dict[str, Any]], None]:
    def drop(document: dict[str, Any]) -> None:
        index = document["columns"].index(column)
        del document["columns"][index]
        for row in document["rows"]:
            del row[index]

    return drop


def _first_unit_recipe(document: dict[str, Any]) -> None:
    index = document["columns"].index("unit")
    document["rows"][0][index] = {**document["rows"][0][index], "recipe": "r1"}


@pytest.mark.parametrize(
    "older",
    [
        pytest.param(_without("unit"), id="no-unit"),
        pytest.param(_without("measurementMethod"), id="no-measurement-method"),
        pytest.param(_without("status"), id="no-status"),
        pytest.param(_first_unit_recipe, id="a-unit-recipe"),
    ],
)
def test_backfill_converts_a_frame1_whose_own_frame1_differs(older, capsys):
    """A frame1 document written before a column it may lack, or holding a unit recipe, reads
    as a frame whose own frame1 differs from it, and converts to the canonical frame of that
    frame, in that frame's `unit` layout."""
    document = json.loads(_frame1_bytes(_frame(1.0)))
    older(document)
    data = json.dumps(document).encode()
    store = FakeVersionRecordDatasetStore()
    try:
        artifact_store = LiveArtifactStore(
            buckets={Tier.working: "working-bucket", Tier.pinned: "pinned-bucket"},
            inventory=LiveArtifactInventory(store=store),
            client=FakeGCSClient(),
        )
        _record_frame1_version(
            store, artifact_store, content_version="cv_older", value=1.0, pinned=True, data=data
        )

        failed = frame1_backfill.run_backfill_frame1(store=store, artifact_store=artifact_store)

        (frame,) = {
            location.artifact_digest
            for location in LiveSnapshotReader(
                store=store, facts_stamp=EVERY_FACTS_ROW
            ).read_artifact_locations("spec_backfill", "cv_older")
            if location.rendering == CANONICAL_FRAME_RENDERING
        }
        converted = read_canonical_frame(
            artifact_store.get(artifact_digest=frame, tier=Tier.pinned)
        )
    finally:
        store.close()

    assert failed == 0
    assert converted == read_frame1(data)
    assert _backfill_counts(capsys) == [(1, 0)]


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


@pytest.mark.parametrize("task", ["render-ahead", "backfill-frame1", "backfill-frame-summed"])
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
    check = frame1_backfill.check_one_holder

    def recording(build: DatasetsBuildSettings, *, task: str) -> None:
        try:
            check(build, task=task)
        except Exception as exc:
            checked.append(exc)
            raise

    def unopened(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("opened before the check")

    monkeypatch.setattr(frame1_backfill, "check_one_holder", recording)
    monkeypatch.setattr(frame_facts_backfills, "check_one_holder", recording)
    monkeypatch.setattr(render_ahead, "check_one_holder", recording)
    monkeypatch.setattr(descriptions, "shared_pool", unopened)
    monkeypatch.setattr(restore, "shared_pool", unopened)
    monkeypatch.setattr(maintenance_references, "shared_pool", unopened)
    monkeypatch.setattr(render_ahead, "shared_pool", unopened)
    monkeypatch.setattr(upkeep, "shared_pool", unopened)
    monkeypatch.setattr(descriptions, "get_release_service", unopened)
    monkeypatch.setattr(frame_facts_backfills, "get_release_service", unopened)
    monkeypatch.setattr(render_ahead, "get_release_service", unopened)

    assert maintenance.main([task]) == 1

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
    monkeypatch.setattr(module, "mint_version", lambda: 2)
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
    monkeypatch.setattr(module, "mint_version", lambda: 2)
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
