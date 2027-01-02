"""Forward-only migrations. Fix an applied migration with a new file.

Each file runs in one `cursor.execute()` with no parameters, which uses the simple-query protocol
and accepts several statements. Splitting on semicolons would break string literals.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from collections.abc import Callable, Mapping, Sequence, Set
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal, cast

from dfo_apis.stores.database import api_heads, connection
from dfo_apis.stores.database.dbapi import DBAPIConnection
from dfo_apis.stores.database.errors import DatasetStoreConfigError, DatasetStoreError
from dfo_data_tools.platform.telemetry.job_output import (
    JobRefusal,
    failure_text,
    job_entry,
    job_step,
)

MIGRATIONS_DIR = Path(__file__).parent / "migrations"
_BOOKKEEPING_SCHEMA = "datasets"
_BOOKKEEPING_TABLE = "datasets.dataset_store_schema_migrations"
_PRESENTATION_TABLE = "presentation.presentation_store_schema_migrations"
_VALID_SUBSTITUTION = re.compile(r"^[A-Za-z0-9@._-]+$")
_PLACEHOLDER = re.compile(r"\{\{(\w+)\}\}")
_VALID_BOOKKEEPING_SCHEMA = re.compile(r"^[a-z_][a-z0-9_]*$")
_VALID_BOOKKEEPING_TABLE = re.compile(r"^[a-z_][a-z0-9_]*\.[a-z_][a-z0-9_]*$")


class MigrationTemplateError(DatasetStoreError):
    """A placeholder is undefined or its value is not a safe identifier."""


def _validate_bookkeeping_identifiers(*, bookkeeping_schema: str, bookkeeping_table: str) -> None:
    if not _VALID_BOOKKEEPING_SCHEMA.fullmatch(bookkeeping_schema):
        raise JobRefusal(
            f"invalid bookkeeping_schema {bookkeeping_schema!r}: must match "
            f"{_VALID_BOOKKEEPING_SCHEMA.pattern}"
        )
    if not _VALID_BOOKKEEPING_TABLE.fullmatch(bookkeeping_table):
        raise JobRefusal(
            f"invalid bookkeeping_table {bookkeeping_table!r}: must match "
            f"{_VALID_BOOKKEEPING_TABLE.pattern}"
        )


class MigrationChecksumError(DatasetStoreError):
    """An applied migration changed or disappeared. Add a new migration to fix it."""


def migration_content_hash(path: Path) -> str:
    """The hash of the raw file, before substitution."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def discover_migrations(directory: Path = MIGRATIONS_DIR) -> list[Path]:
    return sorted(directory.glob("*.sql"))


def render(sql_text: str, *, substitutions: Mapping[str, str]) -> str:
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
        cursor.execute(
            f"ALTER TABLE {bookkeeping_table} ADD COLUMN IF NOT EXISTS content_sha256 text"
        )
    finally:
        cursor.close()
    conn.commit()


def _applied_checksums(conn: DBAPIConnection, *, bookkeeping_table: str) -> dict[str, str | None]:
    cursor = conn.cursor()
    try:
        cursor.execute(f"SELECT version, content_sha256 FROM {bookkeeping_table}")
        return {cast(str, row[0]): cast("str | None", row[1]) for row in cursor.fetchall()}
    finally:
        cursor.close()


type _Applied = tuple[str, str | None, datetime]


def _applied_migrations(conn: DBAPIConnection, *, bookkeeping_table: str) -> list[_Applied]:
    cursor = conn.cursor()
    try:
        cursor.execute(f"SELECT version, content_sha256, applied_at FROM {bookkeeping_table}")
        return cast(list[_Applied], cursor.fetchall())
    finally:
        cursor.close()


@dataclass(frozen=True)
class RollbackApproval:
    """The reviewed digest of a migration an earlier image may run beside, and a read that must
    return no rows first. The precondition is not part of the digest.
    """

    digest: str
    precondition: str | None = None


# Review the SQL against the earlier image before adding a digest. An entry serves the image that
# lacks the file, so it ships before the file does.
_ROLLBACK_SAFE = {
    # New objects only.
    (_BOOKKEEPING_TABLE, "1000_memo.sql"): RollbackApproval(
        "f8b08ee886a4a49a277c28d59816b4cb03e58d257da9cda72d11f1be42db33c8"
    ),
    # Only adds column read grants.
    (_BOOKKEEPING_TABLE, "1001_reference_gate_registry.sql"): RollbackApproval(
        "83d1abbf28335b2f286bd0c2593adf9eac60c8fd66f0e32b3c1ef938cc6fae79"
    ),
    # New v2 tables and grants only.
    (_BOOKKEEPING_TABLE, "1002_v2_versions.sql"): RollbackApproval(
        "3a03abadc6a11440eefb48ab96e9c8722c6d1d2a3e754b451632fd4e328e7609"
    ),
    # The prior image reads a v2 job as a v1 operation, so it runs only once no v2 job is queued or
    # running.
    (_BOOKKEEPING_TABLE, "1003_v2_jobs.sql"): RollbackApproval(
        "e619632a6bcc7fa6f4951481f91f00f93efff4f398ce3433d4b9d2bd5ec07ad5",
        precondition="SELECT id FROM datasets.operation "
        "WHERE kind IS NOT NULL AND state IN ('pending', 'running')",
    ),
    # Widens checks; prior lookups never read a definition.
    (_BOOKKEEPING_TABLE, "1004_memo_definition.sql"): RollbackApproval(
        "408c80c7d0ff46f6a0787cb996a26a9302ed93e82ece2bc9506640dae62ebf25"
    ),
    # The prior image fails a file job it claims, so none may be queued or running.
    (_BOOKKEEPING_TABLE, "1005_v2_file_jobs.sql"): RollbackApproval(
        "67937918f7572dfd56bf6f05e08b49e8c72a1c690db3ce0e8b9321d4de2e0e30",
        precondition="SELECT id FROM datasets.operation "
        "WHERE kind IN ('xlsx', 'bundle') AND state IN ('pending', 'running')",
    ),
    # Additive. A head the prior image observes reads as unobserved here.
    (_BOOKKEEPING_TABLE, "1006_v2_head_source.sql"): RollbackApproval(
        "7c0571eab677172f361a0037d1b2ccc26380ccd61d1292d47054a1336af92a8a"
    ),
    # The prior image sends `release` as a string on every version, so no version may lack one.
    (_BOOKKEEPING_TABLE, "1007_v2_version_release_nullable.sql"): RollbackApproval(
        "866fb4afb6e0dfd81b7d0cd1f4b8205f789bbe7c305cfbd32feafffbc1fc9481",
        precondition="SELECT id FROM datasets.v2_version WHERE release IS NULL",
    ),
    # The prior image fails a pass job it claims, so none may be queued or running.
    (_BOOKKEEPING_TABLE, "1008_v2_pass_jobs.sql"): RollbackApproval(
        "023d851b52fbe06794f4538a94cfe8945e19ab627db5b1ce93033279c04d4d95",
        precondition="SELECT id FROM datasets.operation "
        "WHERE kind = 'pass' AND state IN ('pending', 'running')",
    ),
    # The prior image counts a deferred claim as an attempt, so no live job may have deferred.
    (_BOOKKEEPING_TABLE, "1009_v2_job_waits.sql"): RollbackApproval(
        "a78b6c5e84744ea1b8008d460c8ff43aba4b364d6e90d140972bf01035019fc9",
        precondition="SELECT id FROM datasets.operation "
        "WHERE deferrals > 0 AND state IN ('pending', 'running')",
    ),
    # Rows of the shape route 5 writes.
    (_BOOKKEEPING_TABLE, "1010_v2_dataset_backfill.sql"): RollbackApproval(
        "b3b413137e2892b7abb8ded862d0cd19331bd37ff723e5c42dab85812127a0b7"
    ),
    # The prior image reads pinned redirects from `id_map`, so the new table must be empty.
    (_BOOKKEEPING_TABLE, "1011_v2_pinned_version_map.sql"): RollbackApproval(
        "b2f4a38bbbfd644bf5e7fd7a7c618747eeb8cc6938c276053a08cddf4970b7d3",
        precondition="SELECT old_dataset, old_version FROM datasets.pinned_version_map",
    ),
    # Additive.
    (_BOOKKEEPING_TABLE, "1012_v2_withdrawal_purge.sql"): RollbackApproval(
        "12ec4b1f582ba7a6293c0258716b216623482c57b57d15fd0b032742a1cca9a0"
    ),
    # A charged `hold` row the prior image ends leaves its units spent.
    (_BOOKKEEPING_TABLE, "1013_v2_hold_charge.sql"): RollbackApproval(
        "e5fd5c5f87641c45b3cc1a585637160223b694e0545648e0c34d631ca056e057"
    ),
    # Additive.
    (_BOOKKEEPING_TABLE, "1014_v2_ops_proof.sql"): RollbackApproval(
        "8918cee6dd636e57a835ec7403ccb16535d53f649b6b72fa146bbd89f72872b6"
    ),
    # A head the prior image moves reads as unobserved here.
    (_BOOKKEEPING_TABLE, "1015_v2_head_activation.sql"): RollbackApproval(
        "a33efa7ed9bcafd29afc5372efa14529f9c68089723a760c6a5dc52eb8332bc3"
    ),
    # The prior image reads pinned redirects from `id_map`, so the new table must be empty.
    (_BOOKKEEPING_TABLE, "1016_v2_id_map_pinned_move.sql"): RollbackApproval(
        "e6cff701257f8272afa82b37b52e52d7727dff7b77d9cf62fb9e312d21c51db8",
        precondition="SELECT old_dataset, old_version FROM datasets.pinned_version_map",
    ),
    # The prior image's purge insert names `writer_deadline`, so every withdrawal needs its purge
    # row.
    (_BOOKKEEPING_TABLE, "1017_v2_version_write.sql"): RollbackApproval(
        "49e33a9ad52342a8e893411976e1f5469a355f0b510fa6b9b3aa01193e71208d",
        precondition=(
            "SELECT version_id FROM datasets.withdrawal w WHERE NOT EXISTS"
            " (SELECT 1 FROM datasets.withdrawal_purge p WHERE p.version_id = w.version_id)"
        ),
    ),
    # Additive.
    (_BOOKKEEPING_TABLE, "1018_daily_count.sql"): RollbackApproval(
        "970649cfef990c268f47c53d08fb17be587bb789b97f1e2702e0d1608a72ca76"
    ),
    # Additive.
    (_BOOKKEEPING_TABLE, "1019_held_id.sql"): RollbackApproval(
        "e3d2a1be6c8fe97187ab43e01229e13c7daa0ad74636f69e5b5f8a19eeb5008e"
    ),
    # Finish or refund each reservation before removing the worker that repairs it.
    (_BOOKKEEPING_TABLE, "1020_v2_component_settlement.sql"): RollbackApproval(
        "b4aaf8319fc34a258014f0fbd4609c277b40e8924e63cf473cf9ac22060a00d7",
        precondition="SELECT intent_key FROM datasets.component_settlement WHERE state = 'reserved' LIMIT 1",
    ),
    # Stop publishing and drain the component queue: a v1 slot pass cannot process it.
    (_BOOKKEEPING_TABLE, "1021_v2_live_components.sql"): RollbackApproval(
        "a04515486471845848b7ab1f9f8808e252539d82b3fa4579d546730517fc4f1a",
        precondition="SELECT id FROM datasets.operation "
        "WHERE kind = 'component_pass' AND state IN ('pending', 'running')",
    ),
    # The prior image ignores `reserved_micros`, so a row's committed spend can reach twice its
    # ceiling while both serve and for 240 s after a rollback.
    (_BOOKKEEPING_TABLE, "1022_daily_count_reserved.sql"): RollbackApproval(
        "9583c90f417e67f2519b700d616378415e7605f5446d76451f49f672fc2dfe98"
    ),
    # The prior image's clients may refuse the rewritten facts until this image serves again.
    # Nothing is lost, since `manifest` and `inputs` keep what was dropped.
    (_BOOKKEEPING_TABLE, "1023_v2_version_stored_facts.sql"): RollbackApproval(
        "d1889db2bb9375eebe61b7f698670de6fdf6e3b6d90e3758a6d4ac08290289f4"
    ),
    # The same rewrite as 1023, of rows written beside it.
    (_BOOKKEEPING_TABLE, "1024_v2_version_unmarked_facts.sql"): RollbackApproval(
        "c65d939f834a72e68f30fafcd12f8da5566bfde383612154fbbfd0d5a4af03cf"
    ),
    # One index; `rows_sha256` is 64 characters, which always fits an entry.
    (_BOOKKEEPING_TABLE, "1025_v2_version_rows_digest.sql"): RollbackApproval(
        "c1401a7e22c41df6f4879f6c25d24d557c529e26675207c35e11162771c30766"
    ),
    # One more read grant.
    (_BOOKKEEPING_TABLE, "1028_reference_gate_pinned_map.sql"): RollbackApproval(
        "2f98116e75208f50d83e66e87c82a6dc88cc3213660c75f6a605c2d143fcf0be"
    ),
    # The prior image enforces no block, which `dataset_blocks_present` refuses.
    (_BOOKKEEPING_TABLE, "1029_v2_dataset_block.sql"): RollbackApproval(
        "8867e91bebdf21cf0f0a37f5026fc93c0bc945f3eaa7e6f9ed7ba8507219f441"
    ),
    # A head the prior image moves reads here as a full scope.
    (_BOOKKEEPING_TABLE, "1030_v2_head_scope.sql"): RollbackApproval(
        "3766e6c23023e5b95dd574f8618185bbf57ff924c9e122c63e7a33a13ccb36d3"
    ),
    # Additive.
    (_BOOKKEEPING_TABLE, "1031_capped_place_list.sql"): RollbackApproval(
        "4b33c31449ca0594708a9a08848c04f47b30e8bf4bb98fa168f0702d3ba4f645"
    ),
    # The prior image records no cause, which counts as the strictest. It reads each settled
    # version's withdrawal, so each must have one.
    (_BOOKKEEPING_TABLE, "1032_v2_takedown_cause.sql"): RollbackApproval(
        "9cd59e571a0f3a536ae771fb83b8104df17d7284660f3202517a22957271bb61",
        precondition="SELECT s.intent_key FROM datasets.component_settlement s "
        "WHERE s.withdrawn_version IS NOT NULL AND NOT EXISTS (SELECT 1 FROM datasets.withdrawal w "
        "WHERE w.version_id = s.withdrawn_version) LIMIT 1",
    ),
    # The prior image builds a refused calculation again each day.
    (_BOOKKEEPING_TABLE, "1033_v2_head_refused.sql"): RollbackApproval(
        "f38a6d271b2e9bf566621c681340c742f7e8eeb6f4e1df60f46e05f01b00c381"
    ),
    # The prior image's response schema does not declare `data_built_at`.
    (_BOOKKEEPING_TABLE, "1034_v2_version_data_built_at.sql"): RollbackApproval(
        "4364d6df4bff5bdb192b1080521739fd66d15ec0ffe9a7c72f719f58d14c2f64"
    ),
    # The prior image compares ids alone, which `withheld_contents_present` refuses.
    (_BOOKKEEPING_TABLE, "1036_v2_dataset_block_content.sql"): RollbackApproval(
        "befc3acecb489c05b44bba47f3783b1dec5af8048ec0077833d05ee405ff45e2"
    ),
    # A build that issues a withdrawn version again replaces the document.
    (_BOOKKEEPING_TABLE, "1037_v2_version_description.sql"): RollbackApproval(
        "97e6400bdfb215baf7b6c73ce02547cba9e06ceb9141e2ed0a89386d11b128d3"
    ),
    # Indexes only.
    (_BOOKKEEPING_TABLE, "1038_v2_takedown_indexes.sql"): RollbackApproval(
        "2d693b90501fd59f6ee4b484c8a95e32e5eb8c5915932ffe938e5b13cda2bd4b"
    ),
    # Beside the prior image, versions this image built fail on its routes until built again.
    (_BOOKKEEPING_TABLE, "1039_v2_version_facts_form.sql"): RollbackApproval(
        "b751b661e0dab5a5f1dbda05eb8086fedd9f1c024e58ba2e4ebc61a312bdea54"
    ),
    # The prior image compares no withheld row, which `withheld_rows_present` refuses.
    (_BOOKKEEPING_TABLE, "1040_v2_withheld_rows.sql"): RollbackApproval(
        "f8197906dab8af67e63aeaf1d900acbbf8634798e7404a50e747924a82c15772"
    ),
    # Additive.
    (_BOOKKEEPING_TABLE, "1041_daily_count_call.sql"): RollbackApproval(
        "c054cf0f9de894e4d0b9bcc706f9abde757c5bd629d700b842b82964c2e2871a"
    ),
    # The prior image already writes the digest with each version.
    (_BOOKKEEPING_TABLE, "1043_v2_version_rows_digest_required.sql"): RollbackApproval(
        "d060af5385aded9df2a564897e480f8eca4b87ad6039ec9ca6c5540d57ee931e"
    ),
    # The prior image's `recover` leaves unfinished searches for the next image.
    (_BOOKKEEPING_TABLE, "1044_v2_takedown_search.sql"): RollbackApproval(
        "bfa08013ab01b5d452325a5cf73d7d7baecb8cb1d5dc27f6aed4dfa4b644d71a"
    ),
    # Additive. The mapping check below protects v2 readers.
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
    # Refilling an empty v1 slot moves its map, so the old tombstone can be unmapped.
    (_PRESENTATION_TABLE, "1002_v2_component_map.sql"): RollbackApproval(
        "888fc68c0e04def436e327d1b2aa65ab4baf0f370c85daaf33ce16df5da07e77",
        precondition=(
            "SELECT comp_id FROM presentation.v2_component_map WHERE authority <> 'v1' "
            "UNION ALL SELECT c.id FROM presentation.v2_component c WHERE c.withdrawn_at IS NULL "
            "AND NOT EXISTS (SELECT 1 FROM presentation.v2_component_map m WHERE m.comp_id = c.id) LIMIT 1"
        ),
    ),
    # Only a refilled legacy slot can lose its map.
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
    # Only the scheduled mapper reads these.
    (_PRESENTATION_TABLE, "1004_component_mapping_cursor.sql"): RollbackApproval(
        "99ef92b1f1e7d6f654452f748986ca62b5673af2baf0e5baba21067c17805f8b",
    ),
    # The earlier image's recovery refuses an unsettled citation intent.
    (_PRESENTATION_TABLE, "1005_citation_kind.sql"): RollbackApproval(
        "fcb8e2d9666742f3ec6f574941f44d787e79117bdc13ed2ba94a5bb449c52b39",
        precondition=(
            "SELECT id FROM presentation.v2_component WHERE kind = 'citation' "
            "UNION ALL SELECT intent_key FROM presentation.component_write "
            "WHERE request -> 'editing_state' ->> 'kind' = 'citation' "
            "AND state IN ('pending', 'committed', 'lost', 'abandoned') LIMIT 1"
        ),
    ),
    # The same rewrite as 1005, of rows written beside it.
    (_PRESENTATION_TABLE, "1006_citation_kind_cite_flags.sql"): RollbackApproval(
        "bcc284884b1191d1fb6ae7aee6702e81dcca8e69296cba783c30278318c8755a"
    ),
    # `operator_withdrawals_present` refuses an image that cannot hide the stored card.
    (_PRESENTATION_TABLE, "1008_operator_withdrawal.sql"): RollbackApproval(
        "3e4281db1a039f55a16d60c8c0106c06718fa64ac1b9f89d56e68545fa78cdf6"
    ),
    # Only the mapper calls it.
    (_PRESENTATION_TABLE, "1009_component_intent_fill.sql"): RollbackApproval(
        "b79e03f3d5fbfa6c636e44a3655babf904230a6b54872d860ba9ee4e64fbbd5d"
    ),
    # The earlier image answers 404 to codes of other pages stored before.
    (_PRESENTATION_TABLE, "1010_v2_share_code.sql"): RollbackApproval(
        "ff8266aef2bd584be622b8c31eb6c33b9f2927818f0d27c2c76c576e733b3e3c"
    ),
    # A deletion the earlier image runs keeps the text until `recover` runs on an image with this
    # file.
    (_PRESENTATION_TABLE, "1011_erase_account_text.sql"): RollbackApproval(
        "ee2fefb9aaa82290245c4a4f1135f78710a3074a93443f3b9471ae407aef2dd9"
    ),
    # Triggers clear the text for takedowns the earlier image runs.
    (_PRESENTATION_TABLE, "1012_erase_taken_down_text.sql"): RollbackApproval(
        "cc7fd501a3238d7822c32d75407e832368735cb24bdaaab456aa2def6aeac272"
    ),
}


def _precondition_rows(conn: DBAPIConnection, sql: str) -> int:
    cursor = conn.cursor()
    try:
        cursor.execute(sql)
        return len(cursor.fetchall())
    finally:
        cursor.close()


def migration_manifest(migrations_dir: Path = MIGRATIONS_DIR) -> dict[str, str]:
    return {path.name: migration_content_hash(path) for path in discover_migrations(migrations_dir)}


COMPATIBLE_EXIT = 0
UNCHECKED_EXIT = 4
_MANIFEST_NAME = re.compile(r"^[0-9]{4}_[a-z0-9_]+\.sql$")
_MANIFEST_DIGEST = re.compile(r"^[0-9a-f]{64}$")
_PROTECTION = re.compile(r"^[a-z][a-z0-9_]*$")


class ManifestError(ValueError):
    """A migration manifest is unreadable, malformed, empty, or names another store."""


@dataclass(frozen=True)
class Manifest:
    """What an image holds: its `migrations`, file name to SHA-256, and the protections its
    source states it `honours`."""

    migrations: dict[str, str]
    honours: frozenset[str]


def read_manifest(text: str, *, bookkeeping_table: str) -> Manifest:
    """Parse a migration manifest: `bookkeeping_table`, `migrations` (file name to SHA-256) and
    optional `honours`. Raises `ManifestError`.
    """
    try:
        manifest = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ManifestError(f"the manifest is not JSON: {failure_text(exc)}") from exc
    if not isinstance(manifest, dict) or manifest.keys() - {"honours"} != {
        "bookkeeping_table",
        "migrations",
    }:
        raise ManifestError(
            "the manifest must hold bookkeeping_table and migrations, and may hold honours alone"
        )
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
    honours = manifest.get("honours", [])
    if not isinstance(honours, list) or not all(
        isinstance(name, str) and _PROTECTION.fullmatch(name) for name in honours
    ):
        raise ManifestError("the manifest's honours must be a list of protection names")
    return Manifest(migrations=migrations, honours=frozenset(honours))


@dataclass(frozen=True)
class StateCheck:
    """State an image whose manifest lacks `trigger` cannot run beside.

    `sql` runs only once `created_by` has applied. With `named`, it counts the listed datasets.
    """

    code: str
    trigger: str
    sql: str = ""
    created_by: str = ""
    named: str = ""

    def __post_init__(self) -> None:
        if not self.created_by:
            object.__setattr__(self, "created_by", self.trigger)
        if self.named:
            object.__setattr__(self, "sql", f"SELECT count(*) FROM ({self.named}) AS counted")


NAMED_LIMIT = 20
NAMED_TIMEOUT = "10s"
"""A read that fails or runs longer leaves the store unchecked, which stops the deploy."""


# A trigger file stands for the code that reads its state, which every deploying-branch image with
# the file has. Code with no migration states `HONOURS = "<protection>"`, which
# `.github/scripts/migration_manifests.py` reads, and that name is the trigger.
V2_STATE: dict[str, tuple[StateCheck, ...]] = {
    _BOOKKEEPING_TABLE: (
        # The earlier image runs an operation row as a v1 operation.
        StateCheck(
            "v2_jobs_present",
            "1003_v2_jobs.sql",
            "SELECT count(*) FROM datasets.operation WHERE kind IS NOT NULL",
        ),
        # The earlier image cannot read a version, or a share or pin naming it.
        StateCheck(
            "v2_versions_present",
            "1002_v2_versions.sql",
            "SELECT count(*) FROM datasets.v2_version",
        ),
        # An image without the v1 identity filter serves a v2 identity as a v1 definition.
        StateCheck(
            "v2_definitions_present",
            "1001_reference_gate_registry.sql",
            "SELECT count(*) FROM datasets.spec_registry WHERE identity_version <> 'spec1'",
            created_by="0002_spec_registry.sql",
        ),
        # An image without account labelling hashes every `account:` pin principal for good.
        StateCheck(
            "account_pin_principals",
            "1021_v2_live_components.sql",
            "SELECT count(*) FROM datasets.artifact_reference "
            "WHERE reference_kind = 'pin' AND starts_with(principal, 'account:')",
            created_by="0007_artifact_references.sql",
        ),
        # The earlier image reads no block and would publish the withdrawn figures again.
        StateCheck(
            "dataset_blocks_present",
            "1029_v2_dataset_block.sql",
            "SELECT count(*) FROM datasets.dataset_block WHERE lifted_at IS NULL",
        ),
        # An image with the migration can still let `/api` publish the dataset, so it states that it
        # refuses.
        StateCheck(
            "dataset_blocks_in_api_present",
            "dataset_blocks_in_api",
            "SELECT count(*) FROM datasets.dataset_block WHERE lifted_at IS NULL",
            created_by="1029_v2_dataset_block.sql",
        ),
        # After a lift only the withdrawal withholds the rows, which an image that compares none
        # would serve.
        StateCheck(
            "api_row_withdrawals_present",
            "withdrawn_rows_in_api",
            "SELECT count(*) FROM datasets.withdrawal",
            created_by="1002_v2_versions.sql",
        ),
        # One content has several ids with no row linking them, so comparing ids alone shows
        # withheld content under another. The count is what Search withholds or a block refuses.
        StateCheck(
            "withheld_contents_present",
            "withdrawn_contents_in_every_unit",
            named="SELECT dataset_id, min(withheld_by) FROM ("
            "SELECT dataset_id, 'block' AS withheld_by FROM datasets.dataset_block "
            "WHERE lifted_at IS NULL UNION ALL SELECT d.dataset_id, 'withdrawn_latest_version' "
            "FROM datasets.withdrawal w JOIN datasets.v2_version v ON v.id = w.version_id "
            "JOIN datasets.v2_dataset d ON d.dataset_id = v.dataset_id AND d.latest_version = v.id "
            "UNION ALL SELECT dataset_id, 'withdrawn_latest_version' "
            f"FROM ({api_heads.REVOKED_BEHIND_API}) AS revoked"
            ") AS withheld GROUP BY dataset_id ORDER BY dataset_id",
            created_by="1029_v2_dataset_block.sql",
        ),
        # The earlier image would publish withheld rows in datasets with another year or place.
        StateCheck(
            "withheld_rows_present",
            "1040_v2_withheld_rows.sql",
            "SELECT count(*) FROM datasets.withheld_rows w WHERE EXISTS "
            "(SELECT 1 FROM datasets.dataset_block b "
            "WHERE b.version_id = w.version_id AND b.lifted_at IS NULL)",
        ),
        # A stored share has its cards' numbers. Shares live in the Presentation database, so any
        # takedown counts.
        StateCheck(
            "share_withdrawals_present",
            "withdrawn_versions_in_shares",
            "SELECT count(*) FROM datasets.withdrawal",
            created_by="1002_v2_versions.sql",
        ),
        StateCheck(
            "share_revocations_present",
            "withdrawn_versions_in_shares",
            "SELECT count(*) FROM datasets.version_revocation",
            created_by="0006_version_revocation.sql",
        ),
        # A stored card revision has its numbers, which the v1 card read serves.
        StateCheck(
            "component_card_withdrawals_present",
            "withdrawn_versions_in_components",
            "SELECT count(*) FROM datasets.withdrawal",
            created_by="1002_v2_versions.sql",
        ),
        StateCheck(
            "component_card_revocations_present",
            "withdrawn_versions_in_components",
            "SELECT count(*) FROM datasets.version_revocation",
            created_by="0006_version_revocation.sql",
        ),
        # An image can refuse a version and still serve an analysis of it. Counting the analyses
        # reached would duplicate `ops_proofs.withdrawn_frame`, so any takedown counts.
        StateCheck(
            "computed_address_withdrawals_present",
            "withdrawn_inputs_at_computed_addresses",
            "SELECT count(*) FROM datasets.withdrawal",
            created_by="1002_v2_versions.sql",
        ),
        StateCheck(
            "computed_address_revocations_present",
            "withdrawn_inputs_at_computed_addresses",
            "SELECT count(*) FROM datasets.version_revocation",
            created_by="0006_version_revocation.sql",
        ),
        # A share or card can keep analysis numbers or a title that the image does not hide.
        StateCheck(
            "share_input_withdrawals_present",
            "withdrawn_components_and_inputs_in_shares",
            "SELECT count(*) FROM datasets.withdrawal",
            created_by="1002_v2_versions.sql",
        ),
        StateCheck(
            "share_input_revocations_present",
            "withdrawn_components_and_inputs_in_shares",
            "SELECT count(*) FROM datasets.version_revocation",
            created_by="0006_version_revocation.sql",
        ),
    ),
    _PRESENTATION_TABLE: (
        # A live v2 answer share keeps no version, so `v2_versions_present` can miss it.
        StateCheck(
            "answer_shares_present",
            "1000_v2_component.sql",
            "SELECT count(*) FROM presentation.share "
            "WHERE deleted_at IS NULL AND payload ->> 'identity_version' = '2'",
            created_by="0012_share.sql",
        ),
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
        # The earlier image would serve a withdrawn card again.
        StateCheck(
            "component_withdrawals_present",
            "1003_component_withdrawal.sql",
            "SELECT count(*) FROM presentation.component_withdrawal",
        ),
        # An operator or owner withdrawal takes down no version, so card components count as well as
        # slots. The causes left out hide no v1 slot or follow a v1 share deletion, which every
        # image reads.
        StateCheck(
            "slot_withdrawals_present",
            "withdrawn_versions_in_shares",
            "SELECT count(*) FROM presentation.component_withdrawal w WHERE EXISTS "
            "(SELECT 1 FROM presentation.v2_component_map m WHERE m.comp_id = w.component_id "
            "AND m.kind IN ('component', 'slot')) AND substr(w.cause, 1, 9) <> 'takedown:' "
            "AND substr(w.cause, 1, 7) <> 'legacy_'",
            created_by="1003_component_withdrawal.sql",
        ),
        # An operator's withdrawal also hides share copies, so a card mapped to none counts.
        StateCheck(
            "operator_withdrawals_present",
            "withdrawn_components_and_inputs_in_shares",
            "SELECT count(*) FROM presentation.component_withdrawal "
            "WHERE substr(cause, 1, 6) = 'admin:'",
            created_by="1003_component_withdrawal.sql",
        ),
        # A deleted account's components stay readable until `recover` withdraws them.
        StateCheck(
            "closed_account_components_present",
            "closed_accounts_in_components",
            "SELECT count(*) FROM presentation.v2_component c "
            "JOIN presentation.component_subject s "
            "ON s.owner_kind = c.owner_kind AND s.owner = c.owner "
            "LEFT JOIN presentation.component_subject account "
            "ON account.owner_kind = 'user' AND account.owner = s.moved_to "
            "WHERE c.published AND c.withdrawn_at IS NULL AND 'deleted' IN (s.state, account.state)",
            created_by="1001_component_write.sql",
        ),
    ),
}

# Beside these the other image misreads or publishes state, so no override passes them. The value is
# the exit status, which `.github/scripts/deploy_compatibility.sh` reads: it stops on 20 to 99.
# Never change or reuse a status; 3 is what earlier images return.
NEVER_OVERRIDE: dict[str, int] = {
    "v2_jobs_present": 20,
    "v2_versions_present": 21,
    "v2_definitions_present": 22,
    "account_pin_principals": 23,
    "answer_shares_present": 24,
    "v2_components_present": 25,
    "component_writes_present": 26,
    "component_subjects_present": 27,
    "component_withdrawals_present": 28,
    # Also covers targets that would show a `component_card` code after a takedown.
    "share_withdrawals_present": 29,
    "share_revocations_present": 30,
    "component_card_withdrawals_present": 31,
    "component_card_revocations_present": 32,
    "computed_address_withdrawals_present": 33,
    "computed_address_revocations_present": 34,
    "share_input_withdrawals_present": 35,
    "share_input_revocations_present": 36,
    "operator_withdrawals_present": 37,
    "precondition_rows": 38,
    "history_ambiguous": 39,
    "migration_unrecorded": 40,
    "migration_absent": 41,
    "migration_unapproved": 42,
    "dataset_blocks_present": 43,
    "dataset_blocks_in_api_present": 44,
    "api_row_withdrawals_present": 45,
    "withheld_contents_present": 46,
    "withheld_rows_present": 47,
    "closed_account_components_present": 48,
}
# Each can be a false positive, which the deploy script or the operator checks. The slot code is
# lower so no other status hides it.
OVERRIDABLE: dict[str, int] = {"slot_withdrawals_present": 10, "migration_digest_differs": 11}


@dataclass(frozen=True)
class Refusal:
    """One reason the other image cannot run beside the store. `subject` names the migration
    file, for a state check its trigger, a file or a protection. `count` is the rows found,
    when the reason reads rows, and `datasets` the first of them, each with what withholds it and
    what to do (`_withheld`). A `warning` reports the reason without refusing: the other
    image already runs beside it."""

    code: str
    subject: str
    count: int | None = None
    warning: bool = False
    datasets: tuple[Mapping[str, str], ...] = ()


Direction = Literal["forward", "rollback"]
"""`forward`: this image replaces the one whose manifest is `other`. `rollback`: the reverse."""


def _scalar(conn: DBAPIConnection, sql: str) -> int:
    cursor = conn.cursor()
    try:
        cursor.execute(sql)
        row = cursor.fetchone()
        return int(cast(int, row[0])) if row is not None else 0
    finally:
        cursor.close()


_NEXT = {
    "block": "correct the source, lift the block (`admin lift-block`), and build the dataset",
    "withdrawn_latest_version": "build the dataset, so that a clean version is its latest",
}
"""One with both gets the first by name."""


def _withheld(
    conn: DBAPIConnection, check: StateCheck
) -> tuple[int, tuple[Mapping[str, str], ...]]:
    cursor = conn.cursor()
    try:
        cursor.execute(f"SET LOCAL statement_timeout = '{NAMED_TIMEOUT}'")
        rows: Sequence[Sequence[object]] = ()
        if count := _scalar(conn, check.sql):
            cursor.execute(f"{check.named} LIMIT {NAMED_LIMIT}")
            rows = cursor.fetchall()
        cursor.execute("SET LOCAL statement_timeout TO DEFAULT")
    finally:
        cursor.close()
    return count, tuple(
        {"dataset": str(dataset), "withheld_by": str(by), "next": _NEXT[str(by)]}
        for dataset, by in rows
    )


def verify_compatible(
    *,
    connect: Callable[[], DBAPIConnection],
    other: Mapping[str, str],
    honours: Set[str] = frozenset(),
    migrations_dir: Path = MIGRATIONS_DIR,
    bookkeeping_table: str = _BOOKKEEPING_TABLE,
    direction: Direction = "rollback",
) -> list[Refusal]:
    """Every reason the image described by `other` and `honours` cannot run beside the store.

    On `forward`, reasons about files and state the serving image already runs beside are warnings.
    `rollback` is the default, so a caller naming no direction gets every refusal.
    """
    forward = direction == "forward"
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
            if name not in recorded and name not in own:
                refusals.append(Refusal("migration_unrecorded", name))
            elif recorded.get(name, digest) != digest or own.get(name, digest) != digest:
                # A legacy row has no digest to compare.
                refusals.append(Refusal("migration_digest_differs", name))
        absent = recorded.keys() - own.keys() if forward else set()
        # `up` refuses a recorded file this image does not hold.
        refusals.extend(Refusal("migration_absent", name) for name in sorted(absent))
        lacked = sorted((recorded.keys() | own.keys()) - other.keys() - absent)
        shared = [applied_at[name] for name in other if name in applied_at]
        for name in lacked:
            digest = recorded[name] if name in recorded else own[name]
            warn = forward and name in recorded
            if warn and own[name] != digest:
                refusals.append(Refusal("migration_digest_differs", name))
            if name in applied_at and shared and applied_at[name] <= max(shared):
                refusals.append(Refusal("history_ambiguous", name, warning=warn))
            approval = _ROLLBACK_SAFE.get((bookkeeping_table, name))
            if approval is None or approval.digest != digest:
                refusals.append(Refusal("migration_unapproved", name, warning=warn))
                continue
            if approval.precondition is not None and name in recorded:
                rows = _precondition_rows(conn, approval.precondition)
                if rows:
                    refusals.append(Refusal("precondition_rows", name, rows, warning=warn))
        for check in V2_STATE[bookkeeping_table]:
            held = check.trigger in other or check.trigger in honours
            if not held and check.created_by in recorded:
                named: tuple[Mapping[str, str], ...] = ()
                with job_step(f"check {check.code}"):
                    if check.named:
                        count, named = _withheld(conn, check)
                    else:
                        count = _scalar(conn, check.sql)
                if count:
                    refusals.append(
                        Refusal(check.code, check.trigger, count, warning=forward, datasets=named)
                    )
        conn.rollback()
    finally:
        conn.close()
    return refusals


def connect_building_connector(
    settings: connection.BaseConnectionSettings,
) -> Callable[[], DBAPIConnection]:
    """Builds the connector inside the call, so a failure is reported as `store_unreadable`."""

    def connect() -> DBAPIConnection:
        connector = connection.build_connector() if settings.instance_connection_name else None
        return settings.connect_callable(connector=connector)()

    return connect


def print_unchecked(code: str, *, store: str, error: str) -> int:
    print(json.dumps({"unchecked": code, "store": store, "error": error}))
    print(f"ERROR: {error}", file=sys.stderr)
    return UNCHECKED_EXIT


def add_other_manifest_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--other-manifest", type=Path, help="a file holding the manifest")
    parser.add_argument(
        "--other-manifest-env", metavar="VAR", help="an environment variable holding the manifest"
    )
    parser.add_argument(
        "--direction",
        choices=["forward", "rollback"],
        help="forward: this image replaces the other; rollback (the default): the other "
        "replaces this image",
    )


def check_other_manifest_arguments(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> None:
    given = (args.other_manifest is not None) + (args.other_manifest_env is not None)
    compatible = args.command == "verify-compatible"
    if given != (1 if compatible else 0) or (args.direction is not None and not compatible):
        parser.error(
            "verify-compatible takes exactly one of --other-manifest and --other-manifest-env, "
            "and no other command takes either or --direction"
        )


def run_compatibility_check(
    *,
    other_manifest: Path | None = None,
    other_manifest_env: str | None = None,
    connect: Callable[[], DBAPIConnection],
    migrations_dir: Path,
    bookkeeping_table: str,
    direction: Direction = "rollback",
) -> int:
    """Run `verify-compatible`, printing JSON lines, and return the exit status.

    A refusal returns the lowest `NEVER_OVERRIDE` status, else the lowest `OVERRIDABLE` one.
    Warnings refuse nothing. An unreadable manifest or store returns `UNCHECKED_EXIT`.
    """

    def unchecked(code: str, error: str) -> int:
        return print_unchecked(code, store=bookkeeping_table, error=error)

    if bookkeeping_table not in V2_STATE:
        return unchecked("config_invalid", f"{bookkeeping_table} is no store's bookkeeping table")
    if (other_manifest is None) == (other_manifest_env is None):
        raise JobRefusal("name exactly one of other_manifest and other_manifest_env")
    if other_manifest_env is not None:
        source = f"${other_manifest_env}"
        text = os.environ.get(other_manifest_env, "")
        if not text:
            return unchecked("manifest_invalid", f"{source}: the variable is unset or empty")
    else:
        source = str(other_manifest)
        try:
            text = cast(Path, other_manifest).read_text()
        except (OSError, UnicodeDecodeError) as exc:
            return unchecked("manifest_invalid", f"{source}: {failure_text(exc)}")
    try:
        other = read_manifest(text, bookkeeping_table=bookkeeping_table)
    except ManifestError as exc:
        return unchecked("manifest_invalid", f"{source}: {failure_text(exc)}")
    try:
        refusals = verify_compatible(
            connect=connect,
            other=other.migrations,
            honours=other.honours,
            migrations_dir=migrations_dir,
            bookkeeping_table=bookkeeping_table,
            direction=direction,
        )
    except Exception as exc:  # at the process boundary, any failure to read is unchecked
        return unchecked("store_unreadable", failure_text(exc))
    for refusal in refusals:
        line = {
            "warning" if refusal.warning else "refused": refusal.code,
            "store": bookkeeping_table,
            "subject": refusal.subject,
            "count": refusal.count,
        }
        if _PROTECTION.fullmatch(refusal.subject):
            line["reason"] = f"the other image does not state that it honours {refusal.subject}"
        if refusal.datasets:
            line["datasets"] = list(refusal.datasets)
        print(json.dumps(line))
    refused = {refusal.code for refusal in refusals if not refusal.warning}
    if refused:
        never = refused & NEVER_OVERRIDE.keys()
        return min((NEVER_OVERRIDE if never else OVERRIDABLE)[code] for code in never or refused)
    own = migration_manifest(migrations_dir)
    lacked = sorted(name for name in own if name not in other.migrations)
    triggers = {check.trigger for check in V2_STATE[bookkeeping_table]} - other.honours
    unstated = sorted(name for name in triggers if _PROTECTION.fullmatch(name))
    outcome = {"lacked": lacked, "unstated": unstated}
    print(json.dumps({"compatible": True, "store": bookkeeping_table, **outcome}))
    return COMPATIBLE_EXIT


def apply_pending(
    *,
    connect: Callable[[], DBAPIConnection],
    migrations_dir: Path = MIGRATIONS_DIR,
    substitutions: Mapping[str, str],
    bookkeeping_schema: str = _BOOKKEEPING_SCHEMA,
    bookkeeping_table: str = _BOOKKEEPING_TABLE,
) -> list[str]:
    """Apply pending files in order, each in its transaction, and return their names.

    Raises `MigrationChecksumError` for a changed or missing applied file.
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
            with job_step(f"migration {version}"):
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


@job_entry
def main(argv: Sequence[str] | None = None) -> int:
    """Run `up` or `verify-compatible`."""
    parser = argparse.ArgumentParser(prog="python -m dfo_apis.stores.database.migrate")
    parser.add_argument("command", choices=["up", "verify-compatible"])
    parser.add_argument("--bookkeeping-schema")
    parser.add_argument("--bookkeeping-table")
    add_other_manifest_arguments(parser)
    args = parser.parse_args(argv)
    check_other_manifest_arguments(parser, args)
    compatible = args.command == "verify-compatible"
    if compatible and (args.bookkeeping_schema or args.bookkeeping_table):
        parser.error("verify-compatible takes neither --bookkeeping-schema nor --bookkeeping-table")
    schema = args.bookkeeping_schema or _BOOKKEEPING_SCHEMA
    table = args.bookkeeping_table or _BOOKKEEPING_TABLE

    try:
        settings = connection.ConnectionSettings.from_env(
            user_var="DATASET_STORE_MIGRATOR_DB_USER",
            password_var="DATASET_STORE_MIGRATOR_DB_PASSWORD",
            enable_iam_auth=False,
        )
        if not compatible:
            runtime_user = connection.required_env("DATASET_STORE_RUNTIME_DB_USER")
            worker_user = connection.required_env("DATASET_STORE_WORKER_DB_USER")
    except DatasetStoreConfigError as exc:
        if compatible:
            return print_unchecked("config_invalid", store=table, error=failure_text(exc))
        print(f"ERROR: {failure_text(exc)}", file=sys.stderr)
        return 1

    if compatible:
        return run_compatibility_check(
            other_manifest=args.other_manifest,
            other_manifest_env=args.other_manifest_env,
            connect=connect_building_connector(settings),
            migrations_dir=MIGRATIONS_DIR,
            bookkeeping_table=table,
            direction=args.direction or "rollback",
        )
    connector = connection.build_connector() if settings.instance_connection_name else None
    try:
        applied = apply_pending(
            connect=settings.connect_callable(connector=connector),
            substitutions={"RUNTIME_DB_USER": runtime_user, "WORKER_DB_USER": worker_user},
            bookkeeping_schema=schema,
            bookkeeping_table=table,
        )
    except (DatasetStoreError, ValueError) as exc:
        print(f"ERROR: {failure_text(exc)}", file=sys.stderr)
        return 1
    if applied:
        print(f"applied: {', '.join(applied)}")
    else:
        print("nothing to apply")
    return 0


if __name__ == "__main__":
    sys.exit(main())
