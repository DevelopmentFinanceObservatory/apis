"""`python -m dfo_apis.stores.database.rollback_preflight`: refuse a rollback to the datasets v2
floor image while the store has a state that image cannot take back.

The floor is `FLOOR_COMMIT`, whose `verify-rollback` approves migrations up to
`FLOOR_LAST_MIGRATION` and cannot gain checks. A floor rollback runs this command on the image
the apis service serves instead, so the floor constants are those of the deployed release. It
runs as an execution of the datasets migration job, which logs in as the migrator, since the
runtime role cannot read the migration bookkeeping table. It reads in one read-only snapshot
and writes nothing. A refusal has one of four codes:

- `version_held_or_kept`: a v2 version has a `kept_at` or any `hold` row, released or not
  (`v2_versions.HELD_OR_KEPT`). A consumer may have stored its id. The floor serves the `/v2`
  routes that open it, so this refusal is stricter than the floor needs.
- `migration_past_floor`: a migration numbered after `FLOOR_LAST_MIGRATION` has applied, which
  the floor's verifier refuses.
- `v2_jobs_active`: a v2 job is queued or running. The floor runs v2 jobs (`1003_v2_jobs.sql`),
  so this refusal only keeps a job from crossing the change of image.
- `pins_migrated`: `admin migrate-pins` or `admin backfill-cited-frames` has run without
  `--dry-run`: a `pinned_version_map` row, or a version with no `release`, stands (the
  preconditions of `1011` and `1007`). The floor reads both, so this refusal is stricter than
  the floor needs.

It writes one `datasets_rollback_refused` `ERROR` line per refusal, with the matching count
and up to `SAMPLE` ids, then one `datasets_rollback_preflight` line naming the floor and the
refused codes, or, when the checks cannot run, the `error`. It exits 0 when nothing refuses,
`REFUSED_EXIT` on a refusal and `UNCHECKED_EXIT` when the store cannot be read or `--floor`
names another floor than this image's. A check whose
tables an unapplied migration would create has nothing to refuse.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, cast

from dfo_apis.stores.database import connection, migrate
from dfo_apis.stores.database.errors import DatasetStoreConfigError
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore, Transaction
from dfo_apis.stores.database.v2_versions import held_or_kept_versions
from dfo_data_tools.platform.publication.jobs import emit

type RefusalCode = Literal[
    "version_held_or_kept", "migration_past_floor", "v2_jobs_active", "pins_migrated"
]

FLOOR_COMMIT = "ff0f1f0d78d2568757887bb047e1e6a6045bdf15"
"""The rollback floor of the datasets v2 tables: the merge of #988, the first image whose
`verify-rollback` approves `1020` and `1021`, and Presentation's `1000` through `1004`."""

FLOOR_LAST_MIGRATION = "1021_v2_live_components.sql"
"""The newest migration `FLOOR_COMMIT`'s `verify-rollback` approves.

The two move together. A migration after `FLOOR_LAST_MIGRATION` gets its approval in a release of
its own, one release before the migration. Once that release has deployed it is the floor:
`FLOOR_COMMIT` names it, and `FLOOR_LAST_MIGRATION` the newest migration it approves. The deploy workflow and the landing
job read `FLOOR_COMMIT` from this file."""

SAMPLE = 10
"""The most ids one refusal line names."""

REFUSED_EXIT = 3
"""The exit status of a refusal."""

UNCHECKED_EXIT = 4
"""The exit status when the checks could not run. Python exits 1 when the module is missing."""


@dataclass(frozen=True)
class Refusal:
    code: RefusalCode
    count: int
    sample: list[str]


def _number(migration: str) -> int:
    return int(migration.split("_", 1)[0])


def _rows(tx: Transaction, sql: str) -> tuple[int, list[str]]:
    rows = tx.fetch_all(
        f"SELECT id, count(*) OVER () AS total FROM ({sql}) AS found ORDER BY id LIMIT %s",
        (SAMPLE,),
    )
    return (cast(int, rows[0]["total"]) if rows else 0), [cast(str, row["id"]) for row in rows]


def rollback_refusals(
    tx: Transaction, *, bookkeeping_table: str = migrate._BOOKKEEPING_TABLE
) -> list[Refusal]:
    """Every check that refuses a rollback to the floor, read in `tx`."""
    applied = sorted(
        cast(str, row["version"])
        for row in tx.fetch_all(f"SELECT version FROM {bookkeeping_table}")
    )
    found: list[tuple[RefusalCode, tuple[int, list[str]]]] = []
    if "1002_v2_versions.sql" in applied:
        found.append(("version_held_or_kept", held_or_kept_versions(tx, limit=SAMPLE)))
    past = [name for name in applied if _number(name) > _number(FLOOR_LAST_MIGRATION)]
    found.append(("migration_past_floor", (len(past), past[:SAMPLE])))
    if "1003_v2_jobs.sql" in applied:
        found.append(
            (
                "v2_jobs_active",
                _rows(
                    tx,
                    "SELECT id::text AS id FROM datasets.operation "
                    "WHERE kind IS NOT NULL AND state IN ('pending', 'running')",
                ),
            )
        )
    if "1002_v2_versions.sql" in applied:
        pinned = (
            " UNION ALL SELECT old_version AS id FROM datasets.pinned_version_map"
            if "1011_v2_pinned_version_map.sql" in applied
            else ""
        )
        found.append(
            (
                "pins_migrated",
                _rows(tx, "SELECT id FROM datasets.v2_version WHERE release IS NULL" + pinned),
            )
        )
    return [Refusal(code, count, sample) for code, (count, sample) in found if count]


def preflight(store: LiveDatasetStore) -> list[Refusal]:
    """`rollback_refusals` over one read-only, repeatable-read transaction of `store`."""
    with store.transaction() as tx:
        tx.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        return rollback_refusals(tx)


def _error(message: str) -> int:
    emit(
        "datasets_rollback_preflight",
        severity="ERROR",
        floor_commit=FLOOR_COMMIT,
        floor_last_migration=FLOOR_LAST_MIGRATION,
        error=message,
    )
    return UNCHECKED_EXIT


def main(argv: Sequence[str] | None = None) -> int:
    """Run the preflight as the migrator against the floor `--floor` names.

    Exits 0 when nothing refuses, `REFUSED_EXIT` on a refusal, and `UNCHECKED_EXIT` when the
    store cannot be read or `--floor` names another floor than `FLOOR_COMMIT`.
    """
    parser = argparse.ArgumentParser(prog="rollback_preflight")
    parser.add_argument("--floor", help="the floor commit the deploy rolls back to")
    args = parser.parse_args(argv)
    if args.floor is not None and args.floor != FLOOR_COMMIT:
        return _error(f"this image's floor is {FLOOR_COMMIT}, not {args.floor}")
    try:
        settings = connection.ConnectionSettings.from_env(
            user_var="DATASET_STORE_MIGRATOR_DB_USER",
            password_var="DATASET_STORE_MIGRATOR_DB_PASSWORD",
            enable_iam_auth=False,
        )
    except DatasetStoreConfigError as exc:
        return _error(f"{type(exc).__name__}: {exc}")
    connector = connection.build_connector() if settings.instance_connection_name else None
    pool = ConnectionPool(connect=settings.connect_callable(connector=connector), size=1)
    try:
        refusals = preflight(LiveDatasetStore(connections=pool))
    except Exception as exc:  # the process boundary: any failure to read is unchecked
        return _error(f"{type(exc).__name__}: {exc}")
    finally:
        pool.close_all()
    for refusal in refusals:
        emit(
            "datasets_rollback_refused",
            severity="ERROR",
            code=refusal.code,
            count=refusal.count,
            sample=refusal.sample,
        )
    emit(
        "datasets_rollback_preflight",
        severity="ERROR" if refusals else "INFO",
        floor_commit=FLOOR_COMMIT,
        floor_last_migration=FLOOR_LAST_MIGRATION,
        refused=[refusal.code for refusal in refusals],
    )
    return REFUSED_EXIT if refusals else 0


if __name__ == "__main__":
    sys.exit(main())
