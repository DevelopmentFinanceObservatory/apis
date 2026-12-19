"""Forward-only migrations. Fix an applied migration with a new file.

SQL files run in filename order, each in its transaction. The bookkeeping
table stores each file's raw-byte SHA-256 and detects edits, deletion, or
renaming of applied files. Placeholder values and bookkeeping identifiers
are validated before interpolation into DDL.

Each file runs in one `cursor.execute()` call. With no parameters, pg8000
uses Postgres's simple-query protocol, which accepts multiple statements.
Splitting on semicolons would break semicolons inside string literals.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import cast

from dfo_apis.stores.database import connection
from dfo_apis.stores.database.dbapi import DBAPIConnection
from dfo_apis.stores.database.errors import DatasetStoreConfigError, DatasetStoreError

MIGRATIONS_DIR = Path(__file__).parent / "migrations"
_BOOKKEEPING_SCHEMA = "datasets"
_BOOKKEEPING_TABLE = "datasets.dataset_store_schema_migrations"
_PRESENTATION_TABLE = "presentation.presentation_store_schema_migrations"
_VALID_SUBSTITUTION = re.compile(r"^[A-Za-z0-9@._-]+$")
_PLACEHOLDER = re.compile(r"\{\{(\w+)\}\}")
_VALID_BOOKKEEPING_SCHEMA = re.compile(r"^[a-z_][a-z0-9_]*$")
_VALID_BOOKKEEPING_TABLE = re.compile(r"^[a-z_][a-z0-9_]*\.[a-z_][a-z0-9_]*$")


class MigrationTemplateError(DatasetStoreError):
    """A placeholder is undefined or its value fails the identifier-safety check."""


def _validate_bookkeeping_identifiers(*, bookkeeping_schema: str, bookkeeping_table: str) -> None:
    """Validate DDL identifiers before SQL runs. Invalid names raise `ValueError`."""
    if not _VALID_BOOKKEEPING_SCHEMA.fullmatch(bookkeeping_schema):
        raise ValueError(
            f"invalid bookkeeping_schema {bookkeeping_schema!r}: must match "
            f"{_VALID_BOOKKEEPING_SCHEMA.pattern}"
        )
    if not _VALID_BOOKKEEPING_TABLE.fullmatch(bookkeeping_table):
        raise ValueError(
            f"invalid bookkeeping_table {bookkeeping_table!r}: must match "
            f"{_VALID_BOOKKEEPING_TABLE.pattern}"
        )


class MigrationChecksumError(DatasetStoreError):
    """An applied migration changed or disappeared. Add a new migration to fix it."""


def migration_content_hash(path: Path) -> str:
    """Return the raw-file SHA-256, before environment-specific substitution."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def discover_migrations(directory: Path = MIGRATIONS_DIR) -> list[Path]:
    """Every `*.sql` file directly under `directory`, sorted by filename."""
    return sorted(directory.glob("*.sql"))


def render(sql_text: str, *, substitutions: Mapping[str, str]) -> str:
    """Substitute `{{KEY}}` tokens.

    Raise `MigrationTemplateError` for missing keys or unsafe values.
    """

    def _sub(match: re.Match[str]) -> str:
        key = match.group(1)
        if key not in substitutions:
            raise MigrationTemplateError(
                f"migration references undefined placeholder {{{{{key}}}}}"
            )
        value = substitutions[key]
        if not _VALID_SUBSTITUTION.fullmatch(value):
            raise MigrationTemplateError(
                f"substitution value for {key} contains characters outside "
                f"[A-Za-z0-9@._-]: {value!r}"
            )
        return value

    return _PLACEHOLDER.sub(_sub, sql_text)


def _ensure_bookkeeping(
    conn: DBAPIConnection, *, bookkeeping_schema: str, bookkeeping_table: str
) -> None:
    cursor = conn.cursor()
    try:
        cursor.execute(f"CREATE SCHEMA IF NOT EXISTS {bookkeeping_schema}")
        cursor.execute(
            f"CREATE TABLE IF NOT EXISTS {bookkeeping_table} "
            "(version text PRIMARY KEY, applied_at timestamptz NOT NULL DEFAULT now(), "
            "content_sha256 text)"
        )
        # Add `content_sha256` when absent, preserving existing migration rows.
        cursor.execute(
            f"ALTER TABLE {bookkeeping_table} ADD COLUMN IF NOT EXISTS content_sha256 text"
        )
    finally:
        cursor.close()
    conn.commit()


def _applied_checksums(conn: DBAPIConnection, *, bookkeeping_table: str) -> dict[str, str | None]:
    """Map recorded versions to their hash, using `None` for legacy rows."""
    cursor = conn.cursor()
    try:
        cursor.execute(f"SELECT version, content_sha256 FROM {bookkeeping_table}")
        return {cast(str, row[0]): cast("str | None", row[1]) for row in cursor.fetchall()}
    finally:
        cursor.close()


type _Applied = tuple[str, str | None, datetime]


def _applied_migrations(conn: DBAPIConnection, *, bookkeeping_table: str) -> list[_Applied]:
    """Read the checksums and application times in one snapshot."""
    cursor = conn.cursor()
    try:
        cursor.execute(f"SELECT version, content_sha256, applied_at FROM {bookkeeping_table}")
        return cast(list[_Applied], cursor.fetchall())
    finally:
        cursor.close()


def _database_ahead(history: list[_Applied], *, on_disk: set[str], missing: set[str]) -> bool:
    """Only a complete, nonempty earlier image can establish a rollback boundary."""
    if not on_disk or not on_disk.issubset(row[0] for row in history):
        return False
    # A dev migration below 1000 can follow a v2 migration above it.
    # A tie at the boundary cannot prove the missing file came later.
    times = {version: applied_at for version, _, applied_at in history}
    return max(times[v] for v in on_disk) < min(times[v] for v in missing)


class RollbackPreconditionError(DatasetStoreError):
    """The database contains rows an image without an approved migration cannot run beside."""


@dataclass(frozen=True)
class RollbackApproval:
    """The reviewed SHA-256 of a migration an earlier image may run beside, and a read that
    must return zero rows before it does. The precondition is no part of the digest."""

    digest: str
    precondition: str | None = None


# Review the raw SQL for compatibility with the earlier image before adding a digest. An entry
# serves the image that lacks the file, so it ships before the file does.
_ROLLBACK_SAFE = {
    # The memo table, index and sequence introduce no changes to existing objects.
    (_BOOKKEEPING_TABLE, "1000_memo.sql"): RollbackApproval(
        "f8b08ee886a4a49a277c28d59816b4cb03e58d257da9cda72d11f1be42db33c8"
    ),
    # The gate grant adds column reads without changing the prior image's queries.
    (_BOOKKEEPING_TABLE, "1001_reference_gate_registry.sql"): RollbackApproval(
        "83d1abbf28335b2f286bd0c2593adf9eac60c8fd66f0e32b3c1ef938cc6fae79"
    ),
    # New v2 tables and grants on them alone. Their foreign key's `spec_registry` rows stay.
    (_BOOKKEEPING_TABLE, "1002_v2_versions.sql"): RollbackApproval(
        "3a03abadc6a11440eefb48ab96e9c8722c6d1d2a3e754b451632fd4e328e7609"
    ),
    # Nullable or defaulted `operation` columns the prior image never names. That image has no
    # `kind IS NULL` filter: it reads a v2 job by id as a v1 operation, claims one a task
    # delivers, and yields its move facts sweep to a queued one. So it runs only once no v2 job
    # is queued or running.
    (_BOOKKEEPING_TABLE, "1003_v2_jobs.sql"): RollbackApproval(
        "e619632a6bcc7fa6f4951481f91f00f93efff4f398ce3433d4b9d2bd5ec07ad5",
        precondition="SELECT id FROM datasets.operation "
        "WHERE kind IS NOT NULL AND state IN ('pending', 'running')",
    ),
    # Widened memo checks; prior lookups read by key, question and datasets, never a definition.
    (_BOOKKEEPING_TABLE, "1004_memo_definition.sql"): RollbackApproval(
        "408c80c7d0ff46f6a0787cb996a26a9302ed93e82ece2bc9506640dae62ebf25"
    ),
    # Widened `kind` check. The prior image writes `build` rows and fails a file job it claims,
    # so it runs only once no file job is queued or running.
    (_BOOKKEEPING_TABLE, "1005_v2_file_jobs.sql"): RollbackApproval(
        "67937918f7572dfd56bf6f05e08b49e8c72a1c690db3ce0e8b9321d4de2e0e30",
        precondition="SELECT id FROM datasets.operation "
        "WHERE kind IN ('xlsx', 'bundle') AND state IN ('pending', 'running')",
    ),
    # A nullable `v2_dataset` column and a new table the prior image never names. A head it
    # observes leaves `head_sources_read_at` behind, which the later image reads as unobserved.
    (_BOOKKEEPING_TABLE, "1006_v2_head_source.sql"): RollbackApproval(
        "7c0571eab677172f361a0037d1b2ccc26380ccd61d1292d47054a1336af92a8a"
    ),
    # A nullable `v2_version.release`. The prior image sends `release` as a string on every
    # version, so it runs only once no version lacks one.
    (_BOOKKEEPING_TABLE, "1007_v2_version_release_nullable.sql"): RollbackApproval(
        "866fb4afb6e0dfd81b7d0cd1f4b8205f789bbe7c305cfbd32feafffbc1fc9481",
        precondition="SELECT id FROM datasets.v2_version WHERE release IS NULL",
    ),
    # Widened `kind` check and a cursor column only a `pass` row has. The prior image fails a
    # pass job it claims, so it runs only once no pass job is queued or running.
    (_BOOKKEEPING_TABLE, "1008_v2_pass_jobs.sql"): RollbackApproval(
        "023d851b52fbe06794f4538a94cfe8945e19ab627db5b1ce93033279c04d4d95",
        precondition="SELECT id FROM datasets.operation "
        "WHERE kind = 'pass' AND state IN ('pending', 'running')",
    ),
    # Two `operation` columns the prior image never names. Its cap counts a deferred claim as an
    # attempt, so it runs only once no live job has deferred.
    (_BOOKKEEPING_TABLE, "1009_v2_job_waits.sql"): RollbackApproval(
        "a78b6c5e84744ea1b8008d460c8ff43aba4b364d6e90d140972bf01035019fc9",
        precondition="SELECT id FROM datasets.operation "
        "WHERE deferrals > 0 AND state IN ('pending', 'running')",
    ),
    # `v2_dataset` rows for registered definitions, of the shape route 5 writes.
    (_BOOKKEEPING_TABLE, "1010_v2_dataset_backfill.sql"): RollbackApproval(
        "b3b413137e2892b7abb8ded862d0cd19331bd37ff723e5c42dab85812127a0b7"
    ),
    # A new table the prior image never names. It reads pinned redirects from `id_map`, so it
    # runs only while the new table is empty.
    (_BOOKKEEPING_TABLE, "1011_v2_pinned_version_map.sql"): RollbackApproval(
        "b2f4a38bbbfd644bf5e7fd7a7c618747eeb8cc6938c276053a08cddf4970b7d3",
        precondition="SELECT old_dataset, old_version FROM datasets.pinned_version_map",
    ),
    # An append-only table and a unique index on `withdrawal` the prior image never names.
    (_BOOKKEEPING_TABLE, "1012_v2_withdrawal_purge.sql"): RollbackApproval(
        "12ec4b1f582ba7a6293c0258716b216623482c57b57d15fd0b032742a1cca9a0"
    ),
    # Paired nullable `hold` columns. A charged `hold` row the prior image ends leaves its units
    # spent.
    (_BOOKKEEPING_TABLE, "1013_v2_hold_charge.sql"): RollbackApproval(
        "e5fd5c5f87641c45b3cc1a585637160223b694e0545648e0c34d631ca056e057"
    ),
    # An append-only table the prior image never names.
    (_BOOKKEEPING_TABLE, "1014_v2_ops_proof.sql"): RollbackApproval(
        "8918cee6dd636e57a835ec7403ccb16535d53f649b6b72fa146bbd89f72872b6"
    ),
    # Paired nullable `v2_dataset` columns. A head the prior image moves keeps an activation
    # read stamp that differs from `head_read_at`, which the later image reads as unobserved.
    (_BOOKKEEPING_TABLE, "1015_v2_head_activation.sql"): RollbackApproval(
        "a33efa7ed9bcafd29afc5372efa14529f9c68089723a760c6a5dc52eb8332bc3"
    ),
    # Moves pinned redirects out of `id_map` and narrows its `kind` check. The prior image reads
    # them from `id_map`, so it runs only while the new table is empty.
    (_BOOKKEEPING_TABLE, "1016_v2_id_map_pinned_move.sql"): RollbackApproval(
        "e6cff701257f8272afa82b37b52e52d7727dff7b77d9cf62fb9e312d21c51db8",
        precondition="SELECT old_dataset, old_version FROM datasets.pinned_version_map",
    ),
    # The `version_write` table, which the prior image never reads, and a purge row without
    # `writer_deadline`. The prior image's purge insert names that column, so a rollback waits
    # until every withdrawal has its purge row.
    (_BOOKKEEPING_TABLE, "1017_v2_version_write.sql"): RollbackApproval(
        "49e33a9ad52342a8e893411976e1f5469a355f0b510fa6b9b3aa01193e71208d",
        precondition=(
            "SELECT version_id FROM datasets.withdrawal w WHERE NOT EXISTS"
            " (SELECT 1 FROM datasets.withdrawal_purge p WHERE p.version_id = w.version_id)"
        ),
    ),
    # A new daily count table. The prior image reads no object it touches.
    (_BOOKKEEPING_TABLE, "1018_daily_count.sql"): RollbackApproval(
        "970649cfef990c268f47c53d08fb17be587bb789b97f1e2702e0d1608a72ca76"
    ),
    # A new table of ids. The prior image reads no object it touches.
    (_BOOKKEEPING_TABLE, "1019_held_id.sql"): RollbackApproval(
        "e3d2a1be6c8fe97187ab43e01229e13c7daa0ad74636f69e5b5f8a19eeb5008e"
    ),
    # Finish or refund each reservation before removing the worker that repairs it.
    (_BOOKKEEPING_TABLE, "1020_v2_component_settlement.sql"): RollbackApproval(
        "b4aaf8319fc34a258014f0fbd4609c277b40e8924e63cf473cf9ac22060a00d7",
        precondition="SELECT intent_key FROM datasets.component_settlement WHERE state = 'reserved' LIMIT 1",
    ),
    # Stop publishing and drain the component queue. A v1 slot pass cannot process it.
    (_BOOKKEEPING_TABLE, "1021_v2_live_components.sql"): RollbackApproval(
        "a04515486471845848b7ab1f9f8808e252539d82b3fa4579d546730517fc4f1a",
        precondition="SELECT id FROM datasets.operation "
        "WHERE kind = 'component_pass' AND state IN ('pending', 'running')",
    ),
    # Defaulted spend columns the prior image never names. It counts reservations in
    # `spend_micros` and ignores what this image writes to `reserved_micros`, which the slots
    # count out within two minutes.
    (_BOOKKEEPING_TABLE, "1022_daily_count_reserved.sql"): RollbackApproval(
        "1232d35c386bccb312fa1eb2a884395187ad1e22a7f7a178c0b600a93ff52dcf"
    ),
    # Rewrites stored facts: drops `label` beside `name` in `dimensions`, drops `trace` and
    # `inputs`, adds `facts_format` 1, and drops `codes` from `files`. The prior image serves
    # the stored facts as the body, except `files`, which it renders from the row, so the
    # missing `codes` changes nothing it serves. Beside rewritten rows its routes 8 and 10
    # serve every version with no `trace` and a derived one with no `inputs`, which its schema
    # does not require, and with `facts_format`, a member its closed response schema does not
    # declare. A client that validates those two responses against the prior image's document
    # refuses them until this image serves again. Nothing is lost, since the row's `manifest` and
    # `inputs` contain `trace` and `inputs`, and this image renders them.
    (_BOOKKEEPING_TABLE, "1023_v2_version_stored_facts.sql"): RollbackApproval(
        "d1889db2bb9375eebe61b7f698670de6fdf6e3b6d90e3758a6d4ac08290289f4"
    ),
    # Only new tables and indexes. The mapping check below protects v2 readers.
    (_PRESENTATION_TABLE, "1000_v2_component.sql"): RollbackApproval(
        "c66e62e1e813f4551d99a0a450f7eb9b78860adeeba84c4182c162fa2b81b53a"
    ),
    # An earlier image cannot repair an intent or honour an account fence.
    (_PRESENTATION_TABLE, "1001_component_write.sql"): RollbackApproval(
        "0c38a4d0ea3d679392c4bef269d5ae59b2ab75bef38d7639a4636d4a8213365b",
        precondition="SELECT 1 FROM presentation.component_write "
        "WHERE state IN ('pending', 'committed', 'lost', 'abandoned') "
        "UNION ALL SELECT 1 FROM presentation.component_subject WHERE state <> 'active' LIMIT 1",
    ),
    # Refilling an empty v1 slot moves its map to the replacement. Its old tombstone
    # can be unmapped. Verify the release separately once 1003 has created the outbox.
    (_PRESENTATION_TABLE, "1002_v2_component_map.sql"): RollbackApproval(
        "888fc68c0e04def436e327d1b2aa65ab4baf0f370c85daaf33ce16df5da07e77",
        precondition=(
            "SELECT comp_id FROM presentation.v2_component_map WHERE authority <> 'v1' "
            "UNION ALL SELECT c.id FROM presentation.v2_component c WHERE c.withdrawn_at IS NULL "
            "AND NOT EXISTS (SELECT 1 FROM presentation.v2_component_map m WHERE m.comp_id = c.id) LIMIT 1"
        ),
    ),
    # Reject unreleased and v2 withdrawals. Only a refilled legacy slot can lose its map.
    (_PRESENTATION_TABLE, "1003_component_withdrawal.sql"): RollbackApproval(
        "9c7e602d41591aede572a86b0640c91ca99885bb1f378dba61c111c86e049cb8",
        precondition=(
            "SELECT component_id FROM presentation.component_withdrawal WHERE released_at IS NULL "
            "OR NOT (withdrawn_by = 'v1' "
            "AND cause IN ('legacy_deleted', 'legacy_share_deleted', 'legacy_slot_empty', "
            "'legacy_share_snapshotted')) "
            "UNION ALL SELECT c.id FROM presentation.v2_component c WHERE c.withdrawn_at IS NOT NULL "
            "AND NOT EXISTS (SELECT 1 FROM presentation.v2_component_map m WHERE m.comp_id = c.id) "
            "AND NOT EXISTS (SELECT 1 FROM presentation.component_withdrawal w "
            "WHERE w.component_id = c.id AND w.cause = 'legacy_slot_empty') LIMIT 1"
        ),
    ),
    # Only the scheduled mapper reads the independent scan position and lease.
    (_PRESENTATION_TABLE, "1004_component_mapping_cursor.sql"): RollbackApproval(
        "99ef92b1f1e7d6f654452f748986ca62b5673af2baf0e5baba21067c17805f8b",
    ),
    # The earlier image reads a citation as an uncited component of an unknown kind, and its
    # recovery refuses an unsettled citation intent, which may have no component row yet.
    (_PRESENTATION_TABLE, "1005_citation_kind.sql"): RollbackApproval(
        "fcb8e2d9666742f3ec6f574941f44d787e79117bdc13ed2ba94a5bb449c52b39",
        precondition=(
            "SELECT id FROM presentation.v2_component WHERE kind = 'citation' "
            "UNION ALL SELECT intent_key FROM presentation.component_write "
            "WHERE request -> 'editing_state' ->> 'kind' = 'citation' "
            "AND state IN ('pending', 'committed', 'lost', 'abandoned') LIMIT 1"
        ),
    ),
}


def _precondition_rows(conn: DBAPIConnection, sql: str) -> int:
    cursor = conn.cursor()
    try:
        cursor.execute(sql)
        return len(cursor.fetchall())
    finally:
        cursor.close()


def verify_rollback(
    *,
    connect: Callable[[], DBAPIConnection],
    migrations_dir: Path = MIGRATIONS_DIR,
    substitutions: Mapping[str, str],
    bookkeeping_schema: str = _BOOKKEEPING_SCHEMA,
    bookkeeping_table: str = _BOOKKEEPING_TABLE,
) -> list[str]:
    """Check a rollback image without applying SQL or backfilling legacy checksums.

    Each migration recorded in the database and absent from the image needs an approval at its
    recorded digest, and its precondition, when it has one, must return zero rows. A refused
    precondition raises `RollbackPreconditionError` naming the migration and the row count."""
    _validate_bookkeeping_identifiers(
        bookkeeping_schema=bookkeeping_schema, bookkeeping_table=bookkeeping_table
    )
    conn = connect()
    try:
        history = _applied_migrations(conn, bookkeeping_table=bookkeeping_table)
        recorded = {name: digest for name, digest, _ in history}
        files = discover_migrations(migrations_dir)
        on_disk = {path.name for path in files}
        missing = recorded.keys() - on_disk
        if missing and not _database_ahead(history, on_disk=on_disk, missing=missing):
            raise MigrationChecksumError(
                f"ambiguous rollback history, missing {', '.join(sorted(missing))}"
            )
        if not on_disk:
            raise MigrationChecksumError("empty rollback image")
        for path in files:
            if recorded.get(path.name) != migration_content_hash(path):
                raise MigrationChecksumError(f"cannot verify applied checksum for {path.name}")
        for name in sorted(missing):
            approval = _ROLLBACK_SAFE.get((bookkeeping_table, name))
            if approval is None or recorded[name] != approval.digest:
                raise MigrationChecksumError(
                    f"unapproved rollback across {bookkeeping_table} {name}"
                )
            if approval.precondition is not None:
                rows = _precondition_rows(conn, approval.precondition)
                if rows:
                    raise RollbackPreconditionError(
                        f"rollback across {bookkeeping_table} {name} refused: "
                        f"{rows} row(s) match its precondition"
                    )
            print(f"verified rollback across {bookkeeping_table} {name}")
    finally:
        conn.close()
    return []


def migration_manifest(migrations_dir: Path = MIGRATIONS_DIR) -> dict[str, str]:
    """Map each migration file in `migrations_dir` to its raw-byte SHA-256."""
    return {path.name: migration_content_hash(path) for path in discover_migrations(migrations_dir)}


def verify_forward(
    *,
    incoming: Mapping[str, str],
    migrations_dir: Path = MIGRATIONS_DIR,
    bookkeeping_table: str = _BOOKKEEPING_TABLE,
) -> list[str]:
    """Check that this image can verify a rollback once an incoming image applies its migrations.

    `incoming` maps the incoming image's migration files to their digests. A file in this image
    must have the same digest, and a file it lacks needs an approval here at the incoming
    digest, which is what `verify_rollback` asks of the recorded row after the migration runs.
    Preconditions read rows at rollback time, so this check reads no database. Return the
    approved files this image lacks. Refusals raise `MigrationChecksumError` naming every file.
    """
    own = migration_manifest(migrations_dir)
    approved: list[str] = []
    refused: list[str] = []
    for name, digest in sorted(incoming.items()):
        if name in own:
            if own[name] != digest:
                refused.append(f"{name} differs from this image's file")
            continue
        approval = _ROLLBACK_SAFE.get((bookkeeping_table, name))
        if approval is None or approval.digest != digest:
            refused.append(f"{name} has no rollback approval at digest {digest}")
            continue
        approved.append(name)
    if refused:
        raise MigrationChecksumError(
            f"this image cannot verify a rollback across {bookkeeping_table}: " + "; ".join(refused)
        )
    return approved


COMPATIBLE_EXIT = 0
"""`verify-compatible`'s exit status when the other image can run beside the store."""

REFUSED_EXIT = 3
"""`verify-compatible`'s exit status when at least one reason refuses the other image."""

UNCHECKED_EXIT = 4
"""`verify-compatible`'s exit status when the manifest or the store cannot be read."""

_MANIFEST_NAME = re.compile(r"^[0-9]{4}_[a-z0-9_]+\.sql$")
_MANIFEST_DIGEST = re.compile(r"^[0-9a-f]{64}$")


class ManifestError(ValueError):
    """A migration manifest is unreadable, malformed, empty, or names another store."""


def read_manifest(text: str, *, bookkeeping_table: str) -> dict[str, str]:
    """Parse a migration manifest for `bookkeeping_table`, as `manifest` prints it.

    The manifest is one JSON object with exactly two keys: `bookkeeping_table`, the store's
    bookkeeping table, and `migrations`, a nonempty object mapping each `NNNN_name.sql` file
    directly under the store's migration directory to the lowercase hex SHA-256 of its raw
    bytes. Key order does not matter. Raises `ManifestError` on anything else."""
    try:
        manifest = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ManifestError(f"the manifest is not JSON: {exc}") from exc
    if not isinstance(manifest, dict) or set(manifest) != {"bookkeeping_table", "migrations"}:
        raise ManifestError("the manifest must hold exactly bookkeeping_table and migrations")
    if manifest["bookkeeping_table"] != bookkeeping_table:
        raise ManifestError(
            f"the manifest names {manifest['bookkeeping_table']!r}, not {bookkeeping_table!r}"
        )
    migrations = manifest["migrations"]
    if not isinstance(migrations, dict) or not migrations:
        raise ManifestError("the manifest's migrations must be a nonempty object")
    for name, digest in migrations.items():
        if not _MANIFEST_NAME.fullmatch(name):
            raise ManifestError(f"the manifest names {name!r}, which is no migration file name")
        if not isinstance(digest, str) or not _MANIFEST_DIGEST.fullmatch(digest):
            raise ManifestError(f"the manifest's digest for {name} is no lowercase hex SHA-256")
    return cast(dict[str, str], migrations)


@dataclass(frozen=True)
class StateCheck:
    """A kind of v2 state an image whose manifest lacks `trigger` cannot run beside. `sql`
    counts the rows found, and runs only once `created_by`, the migration that creates the
    table it reads, has applied. `trigger` is `created_by` unless the table predates v2."""

    code: str
    trigger: str
    sql: str
    created_by: str = ""

    def __post_init__(self) -> None:
        if not self.created_by:
            object.__setattr__(self, "created_by", self.trigger)


V2_STATE: dict[str, tuple[StateCheck, ...]] = {
    _BOOKKEEPING_TABLE: (
        # The earlier image claims an operation row by id and runs it as a v1 operation.
        StateCheck(
            "v2_jobs_present",
            "1003_v2_jobs.sql",
            "SELECT count(*) FROM datasets.operation WHERE kind IS NOT NULL",
        ),
        # The earlier image has no reader for a version, or for the share or pin that names it.
        StateCheck(
            "v2_versions_present",
            "1002_v2_versions.sql",
            "SELECT count(*) FROM datasets.v2_version",
        ),
        # The earlier image's `settle` hashes every pin principal it cannot label, for good.
        StateCheck(
            "account_pin_principals",
            "1003_v2_jobs.sql",
            "SELECT count(*) FROM datasets.artifact_reference "
            "WHERE reference_kind = 'pin' AND starts_with(principal, 'account:')",
            created_by="0007_artifact_references.sql",
        ),
    ),
    _PRESENTATION_TABLE: (
        StateCheck(
            "v2_components_present",
            "1000_v2_component.sql",
            "SELECT count(*) FROM presentation.v2_component",
        ),
        StateCheck(
            "component_writes_present",
            "1001_component_write.sql",
            "SELECT count(*) FROM presentation.component_write",
        ),
        StateCheck(
            "component_subjects_present",
            "1001_component_write.sql",
            "SELECT count(*) FROM presentation.component_subject",
        ),
        # The earlier image reads no withdrawal, so it would serve a withdrawn card again.
        StateCheck(
            "component_withdrawals_present",
            "1003_component_withdrawal.sql",
            "SELECT count(*) FROM presentation.component_withdrawal",
        ),
    ),
}


@dataclass(frozen=True)
class Refusal:
    """One reason the other image cannot run beside the store. `subject` names the migration
    file, for a state check its trigger. `count` is the rows found, when the reason reads rows."""

    code: str
    subject: str
    count: int | None = None


def _scalar(conn: DBAPIConnection, sql: str) -> int:
    cursor = conn.cursor()
    try:
        cursor.execute(sql)
        row = cursor.fetchone()
        return int(cast(int, row[0])) if row is not None else 0
    finally:
        cursor.close()


def verify_compatible(
    *,
    connect: Callable[[], DBAPIConnection],
    other: Mapping[str, str],
    migrations_dir: Path = MIGRATIONS_DIR,
    bookkeeping_table: str = _BOOKKEEPING_TABLE,
) -> list[Refusal]:
    """Every reason the image whose manifest is `other` cannot run beside the store once this
    image's migrations have applied, read in one read-only snapshot. Empty means compatible.

    The files `other` lacks are those the store records and this image's files the store has
    not yet applied. Each needs an approval in this image at its digest, and a recorded one must
    have applied after every recorded file of `other` and match no row of its precondition. A
    file of `other` must match the recorded and this image's digest, and one the store never
    applied refuses unless this image has it at the same digest. When `other` lacks the
    trigger migration of a `V2_STATE` check, that check refuses when it finds rows.

    Raises the driver's error when the store cannot be read."""
    _validate_bookkeeping_identifiers(
        bookkeeping_schema=bookkeeping_table.split(".", 1)[0], bookkeeping_table=bookkeeping_table
    )
    own = migration_manifest(migrations_dir)
    refusals: list[Refusal] = []
    conn = connect()
    try:
        cursor = conn.cursor()
        try:
            cursor.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        finally:
            cursor.close()
        history = _applied_migrations(conn, bookkeeping_table=bookkeeping_table)
        recorded = {name: digest for name, digest, _ in history}
        applied_at = {name: at for name, _, at in history}
        for name, digest in sorted(other.items()):
            known = recorded.get(name, own.get(name))
            if known is None:
                refusals.append(Refusal("migration_unrecorded", name))
            elif known != digest or own.get(name, digest) != digest:
                refusals.append(Refusal("migration_digest_differs", name))
        lacked = sorted((recorded.keys() | own.keys()) - other.keys())
        shared = [applied_at[name] for name in other if name in applied_at]
        for name in lacked:
            digest = recorded.get(name) or own[name]
            if name in applied_at and shared and applied_at[name] <= max(shared):
                refusals.append(Refusal("history_ambiguous", name))
            approval = _ROLLBACK_SAFE.get((bookkeeping_table, name))
            if approval is None or approval.digest != digest:
                refusals.append(Refusal("migration_unapproved", name))
                continue
            if approval.precondition is not None and name in recorded:
                rows = _precondition_rows(conn, approval.precondition)
                if rows:
                    refusals.append(Refusal("precondition_rows", name, rows))
        for check in V2_STATE[bookkeeping_table]:
            if check.trigger not in other and check.created_by in recorded:
                count = _scalar(conn, check.sql)
                if count:
                    refusals.append(Refusal(check.code, check.trigger, count))
        conn.rollback()
    finally:
        conn.close()
    return refusals


def run_compatibility_check(
    *,
    other_manifest: Path,
    connect: Callable[[], DBAPIConnection],
    migrations_dir: Path,
    bookkeeping_table: str,
) -> int:
    """Run `verify-compatible` and print its outcome as JSON lines on stdout.

    A refusal prints one `{"refused": code, "store", "subject", "count"}` line per reason and
    returns `REFUSED_EXIT`. An unreadable manifest or store prints one
    `{"unchecked": code, "store", "error"}` line and returns `UNCHECKED_EXIT`, with
    `manifest_invalid` or `store_unreadable`. Approval prints `{"compatible": true, "store",
    "lacked"}`, naming the files the other image lacks, and returns `COMPATIBLE_EXIT`."""

    def unchecked(code: str, error: str) -> int:
        print(json.dumps({"unchecked": code, "store": bookkeeping_table, "error": error}))
        print(f"ERROR: {error}", file=sys.stderr)
        return UNCHECKED_EXIT

    try:
        other = read_manifest(other_manifest.read_text(), bookkeeping_table=bookkeeping_table)
    except (OSError, UnicodeDecodeError, ManifestError) as exc:
        return unchecked("manifest_invalid", f"{other_manifest}: {exc}")
    try:
        refusals = verify_compatible(
            connect=connect,
            other=other,
            migrations_dir=migrations_dir,
            bookkeeping_table=bookkeeping_table,
        )
    except Exception as exc:  # at the process boundary, any failure to read is unchecked
        return unchecked("store_unreadable", f"{type(exc).__name__}: {exc}")
    for refusal in refusals:
        print(
            json.dumps(
                {
                    "refused": refusal.code,
                    "store": bookkeeping_table,
                    "subject": refusal.subject,
                    "count": refusal.count,
                }
            )
        )
    if refusals:
        return REFUSED_EXIT
    own = migration_manifest(migrations_dir)
    lacked = sorted(name for name in own if name not in other)
    print(json.dumps({"compatible": True, "store": bookkeeping_table, "lacked": lacked}))
    return COMPATIBLE_EXIT


OFFLINE_COMMANDS = ("manifest", "verify-forward")


def _incoming_manifest(text: str, *, bookkeeping_table: str) -> dict[str, str]:
    manifest = json.loads(text)
    if not isinstance(manifest, dict) or manifest.get("bookkeeping_table") != bookkeeping_table:
        raise ValueError(f"the incoming manifest names no migrations for {bookkeeping_table}")
    migrations = manifest.get("migrations")
    if not isinstance(migrations, dict) or not all(
        isinstance(name, str) and isinstance(digest, str) for name, digest in migrations.items()
    ):
        raise ValueError("the incoming manifest's migrations must map file names to digests")
    return migrations


def run_offline_command(command: str, *, migrations_dir: Path, bookkeeping_table: str) -> int:
    """Run a command that reads no database, for the deploy's forward preflight.

    `manifest` prints this image's migration files and digests as JSON. `verify-forward` reads
    an incoming image's manifest from stdin and runs `verify_forward` against it. Refusals print
    to stderr and return 1.
    """
    if command == "manifest":
        manifest = migration_manifest(migrations_dir)
        print(json.dumps({"bookkeeping_table": bookkeeping_table, "migrations": manifest}))
        return 0
    try:
        incoming = _incoming_manifest(sys.stdin.read(), bookkeeping_table=bookkeeping_table)
        approved = verify_forward(
            incoming=incoming, migrations_dir=migrations_dir, bookkeeping_table=bookkeeping_table
        )
    except (DatasetStoreError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    for name in approved:
        print(f"approved rollback across {bookkeeping_table} {name}")
    print(f"forward verified: {len(incoming)} incoming migration(s)")
    return 0


def apply_pending(
    *,
    connect: Callable[[], DBAPIConnection],
    migrations_dir: Path = MIGRATIONS_DIR,
    substitutions: Mapping[str, str],
    bookkeeping_schema: str = _BOOKKEEPING_SCHEMA,
    bookkeeping_table: str = _BOOKKEEPING_TABLE,
) -> list[str]:
    """Apply pending files in filename order, each in its transaction.

    Return applied filenames and open one connection. A failure rolls back
    only its migration. Missing or changed applied files raise
    `MigrationChecksumError`. Legacy rows with missing hashes are backfilled in
    their transaction. The bookkeeping schema and table can be set for
    a sibling package.
    """
    _validate_bookkeeping_identifiers(
        bookkeeping_schema=bookkeeping_schema, bookkeeping_table=bookkeeping_table
    )
    conn = connect()
    try:
        _ensure_bookkeeping(
            conn, bookkeeping_schema=bookkeeping_schema, bookkeeping_table=bookkeeping_table
        )
        already = _applied_checksums(conn, bookkeeping_table=bookkeeping_table)
        discovered = discover_migrations(migrations_dir)
        on_disk = {path.name for path in discovered}
        missing = sorted(set(already) - on_disk)
        if missing:
            raise MigrationChecksumError(
                f"recorded as applied but no longer in {migrations_dir}: "
                f"{', '.join(missing)}; applied migrations stay in the tree "
                "-- fix forward with a new migration instead of removing or "
                "renaming one already applied"
            )
        applied: list[str] = []
        for path in discovered:
            version = path.name
            content_hash = migration_content_hash(path)
            if version in already:
                stored_hash = already[version]
                if stored_hash is None:
                    cursor = conn.cursor()
                    try:
                        cursor.execute(
                            f"UPDATE {bookkeeping_table} SET content_sha256 = %s WHERE version = %s",
                            (content_hash, version),
                        )
                    finally:
                        cursor.close()
                    conn.commit()
                elif stored_hash != content_hash:
                    raise MigrationChecksumError(
                        f"{version} has changed since it was applied "
                        f"(recorded {stored_hash}, on disk {content_hash}); "
                        "applied migrations are immutable -- fix forward with a new migration"
                    )
                continue
            rendered = render(path.read_text(), substitutions=substitutions)
            cursor = conn.cursor()
            try:
                cursor.execute(rendered)
                cursor.execute(
                    f"INSERT INTO {bookkeeping_table} (version, content_sha256) VALUES (%s, %s)",
                    (version, content_hash),
                )
            finally:
                cursor.close()
            conn.commit()
            applied.append(version)
        return applied
    except BaseException:
        conn.rollback()
        raise
    finally:
        conn.close()


def main(argv: Sequence[str] | None = None) -> int:
    """Run `python -m dfo_apis.stores.database.migrate up`, or another command it lists.

    Configuration and migration errors exit 1. `verify-compatible --other-manifest FILE` exits
    as `run_compatibility_check` returns, and `UNCHECKED_EXIT` on a configuration error.
    """
    parser = argparse.ArgumentParser(prog="python -m dfo_apis.stores.database.migrate")
    parser.add_argument(
        "command", choices=["up", "verify-rollback", "verify-compatible", *OFFLINE_COMMANDS]
    )
    parser.add_argument("--bookkeeping-schema", default=_BOOKKEEPING_SCHEMA)
    parser.add_argument("--bookkeeping-table", default=_BOOKKEEPING_TABLE)
    parser.add_argument("--other-manifest", type=Path, help="verify-compatible's other image")
    args = parser.parse_args(argv)
    if (args.command == "verify-compatible") != (args.other_manifest is not None):
        parser.error("--other-manifest goes with verify-compatible, and only with it")
    if args.command in OFFLINE_COMMANDS:
        _validate_bookkeeping_identifiers(
            bookkeeping_schema=args.bookkeeping_schema, bookkeeping_table=args.bookkeeping_table
        )
        return run_offline_command(
            args.command, migrations_dir=MIGRATIONS_DIR, bookkeeping_table=args.bookkeeping_table
        )
    run = verify_rollback if args.command == "verify-rollback" else apply_pending

    try:
        settings = connection.ConnectionSettings.from_env(
            user_var="DATASET_STORE_MIGRATOR_DB_USER",
            password_var="DATASET_STORE_MIGRATOR_DB_PASSWORD",
            enable_iam_auth=False,
        )
        runtime_user = os.environ["DATASET_STORE_RUNTIME_DB_USER"]
        worker_user = os.environ["DATASET_STORE_WORKER_DB_USER"]
    except (DatasetStoreConfigError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return UNCHECKED_EXIT if args.command == "verify-compatible" else 1

    connector = connection.build_connector() if settings.instance_connection_name else None
    if args.command == "verify-compatible":
        _validate_bookkeeping_identifiers(
            bookkeeping_schema=args.bookkeeping_schema, bookkeeping_table=args.bookkeeping_table
        )
        return run_compatibility_check(
            other_manifest=args.other_manifest,
            connect=settings.connect_callable(connector=connector),
            migrations_dir=MIGRATIONS_DIR,
            bookkeeping_table=args.bookkeeping_table,
        )
    try:
        applied = run(
            connect=settings.connect_callable(connector=connector),
            substitutions={"RUNTIME_DB_USER": runtime_user, "WORKER_DB_USER": worker_user},
            bookkeeping_schema=args.bookkeeping_schema,
            bookkeeping_table=args.bookkeeping_table,
        )
    except (DatasetStoreError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    if args.command == "verify-rollback":
        print("rollback verified")
    elif applied:
        print(f"applied: {', '.join(applied)}")
    else:
        print("nothing to apply")
    return 0


if __name__ == "__main__":
    sys.exit(main())
