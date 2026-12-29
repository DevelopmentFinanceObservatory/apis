"""Tests the rules and the maintenance statements over `datasets.operation`
(`serving.operations.store`) against the SQLite-backed `FakeOperationDatasetStore`."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

import pytest

from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.serving.operations.dispatch import ENQUEUE_RECOVERY_SECONDS
from dfo_apis.datasets.serving.operations.jobs import JOB_LEASE_SECONDS
from dfo_apis.datasets.serving.operations.lease import LEASE_SECONDS
from dfo_apis.datasets.serving.operations.store import (
    delete_terminal_operations,
    lease_ended_at,
    now_minus,
)
from dfo_apis.datasets.serving.operations.task_client import DISPATCH_DEADLINE_SECONDS
from dfo_apis.stores.dataset_records.snapshot import WORKING_TIER_RETENTION
from tests.apis.datasets._operation_store import FakeOperationDatasetStore, _to_sqlite_paramstyle

_STAMP = "cov_stamp_1"


def test_the_operation_deadline_default_lets_every_delivery_wait_out_a_full_backlog_and_run():
    """The queue's locals in `infra`: 3 attempts, a 180 s backoff (a job's lease plus
    60 s skew) and 4 concurrent dispatches. A change to the backlog max, the lease or the
    dispatch deadline moves the deadline, so this fails until the default follows."""
    settings = DatasetsBuildSettings()
    dispatch_concurrency = 4
    backoff = JOB_LEASE_SECONDS + 60
    attempts = 3
    queue_wait = (
        math.ceil(settings.operation_backlog_max / dispatch_concurrency) * DISPATCH_DEADLINE_SECONDS
    )
    deliveries = attempts * (queue_wait + DISPATCH_DEADLINE_SECONDS)

    assert (backoff, settings.operation_backlog_max) == (180, 20)
    assert settings.operation_deadline_seconds == deliveries + (attempts - 1) * backoff + 240


def test_delete_terminal_removes_only_done_and_failed_rows_past_the_window() -> None:
    now = datetime(2026, 3, 1, tzinfo=UTC)
    window = timedelta(days=30)
    fake = FakeOperationDatasetStore()
    try:
        rows = [
            (f"op_{state}_{age}", state, now - age)
            for state in ("pending", "running", "done", "failed")
            for age in (window - timedelta(seconds=1), window, window + timedelta(seconds=1))
        ]
        with fake.transaction() as tx:
            for id, state, updated_at in rows:
                tx.execute(
                    "INSERT INTO datasets.operation (id, request_identity, options, "
                    "coverage_stamp, state, estimate_rows, estimate_requests, claimed_at, "
                    "lease_seconds, created_at, updated_at, submitted_at) "
                    "VALUES (%s, '{}', '{}', %s, %s, 1, 1, %s, 60, %s, %s, %s)",
                    (id, _STAMP, state, updated_at, updated_at, updated_at, updated_at),
                )

        assert (
            delete_terminal_operations(store=fake, older_than=window, now=lambda: now, batch_size=1)
            == 2
        )
        with fake.transaction() as tx:
            left = {row["id"] for row in tx.fetch_all("SELECT id FROM datasets.operation")}
        assert {id for id, _, _ in rows} - left == {
            f"op_{state}_{window + timedelta(seconds=1)}" for state in ("done", "failed")
        }
    finally:
        fake.close()


def test_delete_terminal_keeps_a_failed_file_job_while_its_version_row_exists() -> None:
    now = datetime(2026, 3, 1, tzinfo=UTC)
    window = timedelta(days=30)
    old = now - window - timedelta(seconds=1)
    live_cv, gone_cv = f"cv_{'a' * 32}", f"cv_{'b' * 32}"
    rows = [
        ("job_kept_xlsx", "failed", "xlsx", f"{live_cv}:xlsx"),
        ("job_kept_bundle", "failed", "bundle", f"{live_cv}:bundle"),
        ("job_done_xlsx", "done", "xlsx", f"{live_cv}:xlsx"),
        ("job_gone_xlsx", "failed", "xlsx", f"{gone_cv}:xlsx"),
        ("job_failed_build", "failed", "build", f"{live_cv}:build"),
    ]
    fake = FakeOperationDatasetStore()
    try:
        with fake.transaction() as tx:
            tx.execute("INSERT INTO datasets.v2_version (id) VALUES (%s)", (live_cv,))
            for id, state, kind, fingerprint in rows:
                tx.execute(
                    "INSERT INTO datasets.operation (id, request_identity, options, "
                    "coverage_stamp, state, estimate_rows, estimate_requests, created_at, "
                    "updated_at, submitted_at, kind, dataset, fingerprint) "
                    "VALUES (%s, '{}', '{}', %s, %s, 1, 1, %s, %s, %s, %s, 'spec_x', %s)",
                    (id, _STAMP, state, old, old, old, kind, fingerprint),
                )

        assert delete_terminal_operations(store=fake, older_than=window, now=lambda: now) == 3
        with fake.transaction() as tx:
            left = {r["id"] for r in tx.fetch_all("SELECT id FROM datasets.operation", ())}
        assert left == {"job_kept_xlsx", "job_kept_bundle"}
    finally:
        fake.close()


@pytest.mark.parametrize(
    "seconds",
    [
        ENQUEUE_RECOVERY_SECONDS,
        LEASE_SECONDS,
        DatasetsBuildSettings().operation_deadline_seconds,
        WORKING_TIER_RETENTION.total_seconds(),
        1e-6,
        1e9,
    ],
)
def test_the_fake_rewrites_every_interval_the_store_writes(seconds: float) -> None:
    """`now_minus` writes fixed point whatever the value, so the SQLite fake's rewrite of it
    leaves no interval arithmetic behind."""
    rewritten = _to_sqlite_paramstyle(now_minus(seconds))

    assert rewritten.startswith("seconds_before(clock.t, ")
    assert "make_interval" not in rewritten


@pytest.mark.parametrize(
    ("claimed", "since_seconds", "ended"),
    [
        pytest.param(True, 59, False, id="claimed_inside_lease"),
        pytest.param(True, 61, True, id="claimed_past_lease"),
        pytest.param(False, LEASE_SECONDS - 1, False, id="untracked_fresh"),
        pytest.param(False, LEASE_SECONDS + 1, True, id="untracked_past_lease"),
    ],
)
def test_a_running_row_without_a_claim_time_leases_from_its_last_update(
    claimed: bool, since_seconds: int, ended: bool
) -> None:
    at = datetime(2026, 1, 1, tzinfo=UTC)
    now = at + timedelta(seconds=since_seconds)
    fake = FakeOperationDatasetStore()
    try:
        with fake.transaction() as tx:
            tx.execute(
                "INSERT INTO datasets.operation (id, request_identity, options, coverage_stamp, "
                "state, estimate_rows, estimate_requests, claimed_at, lease_seconds, created_at, "
                "updated_at, submitted_at) VALUES ('op_a', '{}', '{}', %s, 'running', 1, 1, %s, "
                "%s, %s, %s, %s)",
                (_STAMP, at if claimed else None, 60 if claimed else None, at, at, at),
            )
            row = tx.fetch_one(
                f"SELECT {lease_ended_at('%s', '%s')} AS ended FROM datasets.operation",
                (now, now - timedelta(seconds=LEASE_SECONDS)),
            )
        assert row is not None and bool(row["ended"]) is ended
    finally:
        fake.close()
