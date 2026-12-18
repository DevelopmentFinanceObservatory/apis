"""Seed and drain the rows a landing check needs between the head's `migrate up` and the base's
checks.

The landing job in `.github/workflows/migrations.yml` migrates one database with the base tree,
records its tables (`tables`), migrates it with the head tree, and runs `seed` from the head tree.
`seed` writes one row to every v2 table through the head's own store functions and, when the head
has v2 jobs (`dfo_apis.datasets.serving.operations.jobs`), one queued and one running job of every
job kind. It then fails unless every table the head added holds a row and every job kind has its
live rows, so a head that adds a table or a kind without a seed here fails the landing job.
`user-pin` prints the principal of the one pin reference `seed` writes under an account's `user:`
key, which the job checks after the base's `settle`. `live-jobs` prints how many v2 jobs are queued
or running, and `drain` fails each of them, the state an operator leaves before rolling back across
`1003_v2_jobs.sql`.

`seed` writes one `datasets.pinned_version_map` row to cover the table. `release-rollback` removes
it, so the floor's approvals see an empty table, which a real rollback before the first
`migrate-pins` or `backfill-cited-frames` run has anyway, and writes a purge row for every
withdrawal without one. It is for the landing job's throwaway database only: the purge rows it
writes assert tombstones nobody checked, so an operator gets them from `admin takedown` or
`recover`, never from this script.

Connects as `DATASET_STORE_MIGRATOR_DB_USER`, as `python -m dfo_apis.stores.database.migrate`
does.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import cast, get_args

from dfo_apis.stores.database import component_live, connection, write_grants
from dfo_apis.stores.database import v2_versions as v2
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore, Transaction
from dfo_data_tools.indexes.series_coverage.coverage_types import Estimate
from dfo_data_tools.platform.wire.caller import CALLER_KEY_DIGEST_LENGTH, CALLER_KEY_PREFIXES

_JOBS_MODULE = "dfo_apis.datasets.serving.operations.jobs"
_DATASET = "spec_" + "5eed" * 8
_VERSION = "cv_" + "5eed" * 8
_REPLACEMENT = "cv_" + "0" * 32
_UNPURGED = "cv_" + "1" * 32
_COMPONENT = "seed"
_PIN_SUBJECT = "spec_" + "2" * 32
_PIN_CONTENT_VERSION = "cv_" + "2" * 32
_PIN_DIGEST = "sha256:" + "5eed" * 16
_USER_PRINCIPAL = CALLER_KEY_PREFIXES["account"] + "a" * CALLER_KEY_DIGEST_LENGTH
_T0 = datetime(2026, 12, 1, tzinfo=UTC)
_SOURCES = [v2.VersionSource(source="dfo/seed", revision="r1", known_by="release")]
_ESTIMATE = Estimate(rows=1_000, requests=1)
_PURGE_MISSING = (
    "INSERT INTO datasets.withdrawal_purge "
    "(version_id, withdrawn_at, listed_at, verified_by, verified_at) "
    "SELECT w.version_id, w.withdrawn_at, w.withdrawn_at + interval '1 minute', "
    "'landing', w.withdrawn_at + interval '1 minute' FROM datasets.withdrawal w "
    "WHERE NOT EXISTS (SELECT 1 FROM datasets.withdrawal_purge p "
    "WHERE p.version_id = w.version_id) RETURNING version_id"
)
_LIVE_JOBS = (
    "SELECT id, state, attempt_count, submission_count FROM datasets.operation "
    "WHERE kind IS NOT NULL AND state IN ('pending', 'running') ORDER BY id"
)


def _store() -> LiveDatasetStore:
    settings = connection.ConnectionSettings.from_env(
        user_var="DATASET_STORE_MIGRATOR_DB_USER",
        password_var="DATASET_STORE_MIGRATOR_DB_PASSWORD",
        enable_iam_auth=False,
    )
    return LiveDatasetStore(
        connections=ConnectionPool(connect=settings.connect_callable(connector=None), size=1)
    )


def _jobs_module() -> ModuleType | None:
    """The head's v2 jobs module, or `None` when the head has none."""
    if importlib.util.find_spec(_JOBS_MODULE) is None:
        return None
    return importlib.import_module(_JOBS_MODULE)


def _job_kinds(jobs: ModuleType) -> tuple[str, ...]:
    return get_args(jobs.JobKind.__value__)


def _tables(tx: Transaction) -> list[str]:
    rows = tx.fetch_all(
        "SELECT tablename FROM pg_tables WHERE schemaname = 'datasets' ORDER BY tablename", ()
    )
    return [cast(str, row["tablename"]) for row in rows]


def _has_job_columns(tx: Transaction) -> bool:
    row = tx.fetch_one(
        "SELECT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_schema = 'datasets' "
        "AND table_name = 'operation' AND column_name = 'kind') AS present",
        (),
    )
    return row is not None and bool(row["present"])


def _live_jobs(tx: Transaction) -> list[dict[str, object]]:
    if not _has_job_columns(tx):
        return []
    return [dict(row) for row in tx.fetch_all(_LIVE_JOBS, ())]


def _release_rollback(tx: Transaction) -> tuple[int, int]:
    """Remove the pinned map row `seed` wrote to cover the table and give every withdrawal a
    purge row, so the rollback preconditions that read those tables hold. Return the pins
    removed and the purge rows written. A head without a table has nothing to release there."""
    tables = set(_tables(tx))
    pins = purges = 0
    if "pinned_version_map" in tables:
        pins = len(
            tx.fetch_all("DELETE FROM datasets.pinned_version_map RETURNING old_dataset", ())
        )
    if {"withdrawal", "withdrawal_purge"} <= tables:
        purges = len(tx.fetch_all(_PURGE_MISSING, ()))
    return pins, purges


def _seed_versions(tx: Transaction) -> None:
    tx.execute(
        "INSERT INTO datasets.spec_registry "
        "(spec_id, identity_version, identity_bytes, identity_digest) "
        "VALUES (%s, 'spec2', %s, '')",
        (_DATASET, b"{}"),
    )
    assert v2.insert_dataset(tx, dataset_id=_DATASET, identity_version="spec2")
    assert v2.insert_version(
        tx,
        v2.Version(
            version_id=_VERSION,
            dataset_id=_DATASET,
            built_at=_T0,
            read_at=_T0,
            release="rel-landing",
            release_read_at=_T0,
            facts={"rows_sha256": "5eed"},
            files={"csv": v2.RecordedFile(object_name="working/seed.csv", bytes=1, sha256="ab")},
        ),
    )
    assert v2.observe_head(
        tx,
        dataset_id=_DATASET,
        version_id=_VERSION,
        observation=v2.Observation(activation=1, release_read_at=_T0, read_at=_T0),
        sources=_SOURCES,
    )
    assert v2.insert_hold(tx, version_id=_VERSION, holder_kind="component", holder_id=_COMPONENT)
    assert v2.insert_withdrawal(tx, version_id=_REPLACEMENT, withdrawn_by="landing", reason="seed")
    assert v2.insert_withdrawal(tx, version_id=_UNPURGED, withdrawn_by="landing", reason="seed")
    v2.record_version_sources(tx, _VERSION, _SOURCES)
    assert v2.insert_id_mapping(
        tx,
        v2.IdMapping(old_id="spec_" + "1" * 32, new_id=_DATASET, kind="spec_v1", support="single"),
    )
    tx.execute(
        "INSERT INTO datasets.pinned_version_map "
        "(old_dataset, old_version, dataset_id, new_version, support) "
        "VALUES (%s, 'cv_seed', %s, %s, 'rows_equal')",
        ("spec_" + "1" * 32, _DATASET, _VERSION),
    )
    tx.execute(
        "INSERT INTO datasets.withdrawal_purge "
        "(version_id, withdrawn_at, listed_at, verified_by, verified_at) "
        "SELECT version_id, withdrawn_at, withdrawn_at + interval '1 minute', "
        "'landing', withdrawn_at + interval '1 minute' FROM datasets.withdrawal "
        "WHERE version_id = %s",
        (_REPLACEMENT,),
    )
    tx.execute(
        "INSERT INTO datasets.ops_proof "
        "(normal_form_hash, dataset_id, release, out_digest, input_versions) "
        "VALUES (%s, %s, 'rel-landing', %s, %s)",
        ("rnf_" + "5eed" * 8, _DATASET, "out_" + "5eed" * 8, f'{{"a": "{_VERSION}"}}'),
    )
    assert isinstance(
        write_grants.register(tx, _VERSION, "working", [f"{_VERSION}/seed.csv"]),
        write_grants.WriteGrant,
    )
    tx.execute(
        "INSERT INTO datasets.memo (key_hash, kind, versions_hash, payload, datasets) "
        "VALUES ('5eed', 'definition', '5eed', %s, %s)",
        (b"{}", [_DATASET]),
    )
    v2.put_held_id(
        tx, "spec_" + "2" * 32, v2.HeldId(reason="no_family", taxonomy_digest="5eed" * 16)
    )
    # The daily counts' writer is the `/v2` ledger, which needs a caller's tier and limits, so
    # the seed writes its one row directly.
    tx.execute(
        "INSERT INTO datasets.daily_count (caller_key, class, day, count) "
        "VALUES (%s, 'answer', %s, 1)",
        ("landing", _T0.date()),
    )


def _seed_component_settlement(tx: Transaction) -> None:
    """Record a settled component drawing to exercise the schema on rollback."""
    tx.execute(
        "INSERT INTO datasets.component_hold (component_id, drawn_seq, drawn) VALUES (%s, 1, %s)",
        (_COMPONENT, [_VERSION]),
    )
    tx.execute(
        "INSERT INTO datasets.component_settlement "
        "(intent_key, component_id, state, state_seq, versions, kept_versions, day) "
        "VALUES ('landing', %s, 'settled', 1, %s, %s, %s)",
        (_COMPONENT, [_VERSION], [_VERSION], _T0.date()),
    )


def _seed_component_subscription(tx: Transaction) -> None:
    tx.execute(
        "UPDATE datasets.component_settlement SET live_dataset_id = %s, live_drawn_on = %s "
        "WHERE intent_key = 'landing'",
        (_DATASET, _VERSION),
    )
    component_live.update(
        tx, component_id=_COMPONENT, dataset_id=_DATASET, drawn_on=_VERSION, checked_on=None
    )


def _seed_user_pin(tx: Transaction) -> None:
    """One pin reference held by an account's `user:` key, as the pin door writes it. A rollback
    image's `settle` must leave its principal as it is, which the landing job asserts."""
    tx.execute(
        "INSERT INTO datasets.version_record "
        "(subject_id, subject_kind, content_version, schema_version, immutable_body, recorded_at, "
        "prepared_at) VALUES (%s, 'spec', %s, 1, '{}', %s, %s)",
        (_PIN_SUBJECT, _PIN_CONTENT_VERSION, _T0, _T0),
    )
    tx.execute(
        "INSERT INTO datasets.artifact_inventory (artifact_digest, size_bytes) VALUES (%s, 1)",
        (_PIN_DIGEST,),
    )
    tx.execute(
        "INSERT INTO datasets.artifact_reference "
        "(principal, artifact_digest, subject_id, content_version, reference_kind, created_at) "
        "VALUES (%s, %s, %s, %s, 'pin', %s)",
        (_USER_PRINCIPAL, _PIN_DIGEST, _PIN_SUBJECT, _PIN_CONTENT_VERSION, _T0),
    )


def _seed_jobs(store: LiveDatasetStore, jobs: ModuleType) -> None:
    """One queued and one running job of each kind, each on the worker's path. The queued job
    is `background`, the priority v1's move facts sweep does not yield to."""
    job_store = jobs.LiveJobStore(store=store, backlog_max=1_000, deadline_seconds=3_600)
    for kind in _job_kinds(jobs):
        queued, running = (
            job_store.create_or_join(
                kind=kind,
                dataset=_DATASET,
                mode=mode,
                build_rule="landing",
                estimate=_ESTIMATE,
                inline=False,
                priority=priority,
            )[0]
            for mode, priority in (
                ("latest", "background"),
                (jobs.rebuild_mode(_VERSION), "foreground"),
            )
        )
        assert queued.state == "pending", kind
        claimed = job_store.claim(running.id, submission_count=running.submission_count)
        assert claimed is not None and claimed.state == "running", kind


def _check(tx: Transaction, base_tables: set[str], jobs: ModuleType | None) -> list[str]:
    """What the seed missed: a table the head added with no row, or a job kind without a
    queued and a running row."""
    missing = []
    for table in _tables(tx):
        if table in base_tables:
            continue
        row = tx.fetch_one(f'SELECT EXISTS (SELECT 1 FROM datasets."{table}") AS seeded', ())
        if row is None or not row["seeded"]:
            missing.append(f"table datasets.{table} has no row")
    for kind in _job_kinds(jobs) if jobs is not None else ():
        row = tx.fetch_one(
            "SELECT count(*) AS n FROM datasets.operation "
            "WHERE kind = %s AND state IN ('pending', 'running')",
            (kind,),
        )
        if row is None or cast(int, row["n"]) < 2:
            missing.append(f"job kind {kind} has no queued and running row")
    return missing


def _drain(store: LiveDatasetStore, jobs: ModuleType) -> int:
    """Fail every queued or running v2 job through the head's job store, claiming a queued one
    first, and return how many."""
    job_store = jobs.LiveJobStore(store=store, backlog_max=1_000, deadline_seconds=3_600)
    with store.transaction() as tx:
        live = _live_jobs(tx)
    for row in live:
        job_id = cast(str, row["id"])
        attempt = cast(int, row["attempt_count"])
        if row["state"] == "pending":
            claimed = job_store.claim(job_id, submission_count=row["submission_count"])
            assert claimed is not None, job_id
            attempt = claimed.attempt_count
        failed = job_store.fail(job_id, attempt=attempt, problem=jobs.INTERNAL_ERROR)
        assert failed is not None and failed.status == "failed", job_id
    return len(live)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python scripts/seed_landing_rows.py")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("tables", help="print the datasets schema's tables, one per line")
    seed = commands.add_parser("seed", help="seed the head's tables and job kinds")
    seed.add_argument("--base-tables", type=Path, required=True)
    commands.add_parser("live-jobs", help="print how many v2 jobs are queued or running")
    commands.add_parser("drain", help="fail every queued or running v2 job")
    commands.add_parser("user-pin", help="print the seeded pin's `user:` principal")
    commands.add_parser(
        "release-rollback",
        help="remove the seeded pinned map row and complete every withdrawal's purge row",
    )
    args = parser.parse_args(argv)

    store = _store()
    jobs = _jobs_module()
    if args.command == "tables":
        with store.transaction() as tx:
            print("\n".join(_tables(tx)))
        return 0
    if args.command == "live-jobs":
        with store.transaction() as tx:
            print(len(_live_jobs(tx)))
        return 0
    if args.command == "drain":
        drained = _drain(store, jobs) if jobs is not None else 0
        print(f"failed {drained} live v2 job(s)")
        return 0

    if args.command == "user-pin":
        print(_USER_PRINCIPAL)
        return 0
    if args.command == "release-rollback":
        with store.transaction() as tx:
            pins, purges = _release_rollback(tx)
        print(f"removed {pins} pinned map row(s), wrote {purges} purge row(s)")
        return 0

    base_tables = set(args.base_tables.read_text(encoding="utf-8").split())
    if not base_tables:
        print(f"ERROR: {args.base_tables} lists no table", file=sys.stderr)
        return 1
    with store.transaction() as tx:
        _seed_versions(tx)
        _seed_component_settlement(tx)
        _seed_component_subscription(tx)
        _seed_user_pin(tx)
    if jobs is not None:
        _seed_jobs(store, jobs)
    with store.transaction() as tx:
        missing = _check(tx, base_tables, jobs)
    for line in missing:
        print(f"ERROR: {line}", file=sys.stderr)
    if missing:
        return 1
    seeded = "every table the head added" + (" and every job kind" if jobs else "")
    print(f"seeded {seeded}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
