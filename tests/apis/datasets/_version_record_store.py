"""SQLite-backed store double for version, snapshot, and reference tests.

It also holds `datasets.operation`, as the one Postgres database does, so a `LiveOperationStore`
over it shares the database a fenced `LiveHeadStore.advance_head` reads.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from datetime import date, datetime
from typing import ClassVar

from dfo_apis.datasets.versions.storage.version_lister import ROLE_COLUMNS_SQL
from dfo_apis.datasets.wire.records.versions import MaterialisationRecord, Trigger
from dfo_apis.stores.database.bounds import DEFAULT_TRANSACTION_BOUNDS
from dfo_apis.stores.database.clock import utc_now
from tests.apis.datasets._operation_store import (
    _OPERATION_SCHEMA,
    _lease_end,
    _to_sqlite_paramstyle,
    database_clock,
)

# The schema covers version records, artifacts and their heads, what analysis reads recorded of a
# version, revocations, references, caller allowances,
# inventory, frame recipes and their pre-images, the frame names mints recorded, analysis answers, exports, description records, materialisation runs, subject heads,
# and the registry's definitions, bindings and quarantine that `LiveHeadStore.read_stored_heads` reads. `LiveRecipeStore` and `LiveVersionLister` over this store are the recipe and
# version-list doubles.
# SQLite runs the real reader/writer SQL here. `frame_run_warning` declares its foreign key to
# `frame_recipe`, which the connection enforces (`PRAGMA foreign_keys = ON`); the other tables
# declare none of the foreign keys the migrations hold.
_VERSION_RECORD_SCHEMA = """
CREATE TABLE datasets.version_record (
    subject_id TEXT NOT NULL,
    subject_kind TEXT NOT NULL CHECK (subject_kind IN ('spec', 'collection')),
    content_version TEXT NOT NULL,
    schema_version INTEGER NOT NULL,
    immutable_body TEXT NOT NULL,
    trace_id TEXT,
    recorded_at TEXT NOT NULL,
    base_content_version TEXT,
    frame_grammar_version TEXT,
    prepared_at TEXT,
    definition TEXT,
    coverage TEXT,
    citation TEXT,
    trace TEXT,
    warnings TEXT,
    series_count INTEGER,
    series_coverage_stamp TEXT,
    output_profile TEXT,
    series_conversions TEXT,
    default_scope_plural INTEGER,
    input_content_versions TEXT,
    composed_stat_vars TEXT,
    continuations TEXT,
    incomplete_after TEXT,
    incomplete_after_built_at TEXT,
    labels_incomplete TEXT,
    frame_sha256 TEXT,
    frame_summed INTEGER,
    reporter_policy_key TEXT,
    missing_year TEXT,
    PRIMARY KEY (subject_id, content_version)
);
CREATE TABLE datasets.version_artifact (
    subject_id TEXT NOT NULL,
    content_version TEXT NOT NULL,
    artifact_digest TEXT NOT NULL,
    rendering_key TEXT NOT NULL,
    rendering TEXT NOT NULL,
    media_type TEXT NOT NULL,
    move_facts TEXT,
    PRIMARY KEY (subject_id, content_version, rendering_key)
);
CREATE TABLE datasets.move_facts (
    subject_id TEXT NOT NULL,
    content_version TEXT NOT NULL,
    artifact_digest TEXT NOT NULL,
    stamp TEXT NOT NULL,
    judged TEXT NOT NULL,
    move_facts TEXT NOT NULL,
    written_at TEXT NOT NULL,
    PRIMARY KEY (subject_id, content_version, artifact_digest, stamp, judged)
);
CREATE TABLE datasets.version_artifact_head (
    subject_id TEXT NOT NULL,
    content_version TEXT NOT NULL,
    rendering_key TEXT NOT NULL,
    head_content_version TEXT NOT NULL,
    code_index_stamp TEXT,
    read_at TEXT,
    PRIMARY KEY (subject_id, content_version, rendering_key, head_content_version)
);
CREATE TABLE datasets.version_stat_vars (
    subject_id TEXT NOT NULL,
    content_version TEXT NOT NULL,
    stat_vars TEXT NOT NULL,
    recorded_at TEXT NOT NULL,
    PRIMARY KEY (subject_id, content_version)
);
CREATE TABLE datasets.version_revocation (
    subject_id TEXT NOT NULL,
    content_version TEXT NOT NULL,
    reason TEXT,
    trace_id TEXT,
    revoked_at TEXT NOT NULL,
    PRIMARY KEY (subject_id, content_version)
);
CREATE TABLE datasets.artifact_reference (
    principal TEXT NOT NULL,
    artifact_digest TEXT NOT NULL,
    subject_id TEXT NOT NULL,
    content_version TEXT NOT NULL,
    reference_kind TEXT NOT NULL,
    created_at TEXT NOT NULL,
    removed_at TEXT,
    PRIMARY KEY (principal, artifact_digest, subject_id, content_version, reference_kind)
);
CREATE TABLE datasets.caller_allowance (
    caller_key TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('share', 'card', 'pin', 'pin_budget', 'open_pin_budget')),
    day TEXT NOT NULL,
    count INTEGER NOT NULL CHECK (count > 0),
    PRIMARY KEY (caller_key, kind, day)
);
CREATE TABLE datasets.artifact_inventory (
    artifact_digest TEXT PRIMARY KEY,
    size_bytes INTEGER NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE datasets.dataset_block (
    dataset_id TEXT NOT NULL,
    version_id TEXT NOT NULL,
    reason_code TEXT NOT NULL,
    set_by TEXT NOT NULL,
    set_at TEXT NOT NULL,
    lifted_at TEXT,
    lifted_by TEXT,
    lift_reason TEXT,
    PRIMARY KEY (dataset_id, version_id)
);
CREATE TABLE datasets.withheld_rows (
    version_id TEXT NOT NULL,
    stat_var TEXT NOT NULL,
    source TEXT,
    nodes TEXT NOT NULL,
    first_period TEXT,
    last_period TEXT
);
CREATE TABLE datasets.v2_version (
    id TEXT PRIMARY KEY,
    dataset_id TEXT NOT NULL,
    built_at TEXT NOT NULL,
    read_at TEXT,
    release TEXT,
    release_read_at TEXT,
    facts TEXT,
    files TEXT,
    window_end TEXT,
    resolved_periods TEXT,
    inputs TEXT,
    manifest TEXT,
    expires_at TEXT,
    kept_at TEXT,
    released_at TEXT,
    cited_at TEXT,
    delete_marked_at TEXT
);
CREATE TABLE datasets.hold (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    version_id TEXT NOT NULL,
    holder_kind TEXT NOT NULL,
    holder_id TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    released_at TEXT,
    charge TEXT,
    charged_at TEXT
);
CREATE TABLE datasets.withdrawal (
    version_id TEXT PRIMARY KEY,
    withdrawn_by TEXT NOT NULL,
    reason TEXT NOT NULL,
    withdrawn_at TEXT NOT NULL,
    replaced_by TEXT
);
CREATE TABLE datasets.artifact_location (
    artifact_digest TEXT NOT NULL,
    tier TEXT NOT NULL,
    bucket TEXT NOT NULL,
    object_name TEXT NOT NULL,
    stored_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    renewal INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (artifact_digest, tier)
);
CREATE TABLE datasets.frame_recipe (
    subject_id TEXT NOT NULL,
    content_version TEXT NOT NULL,
    normal_form_hash TEXT NOT NULL,
    replay_key TEXT NOT NULL,
    recipe TEXT NOT NULL,
    recorded_at TEXT NOT NULL,
    superseded_at TEXT,
    PRIMARY KEY (subject_id, content_version)
);
CREATE UNIQUE INDEX datasets.frame_recipe_replay_key_idx
    ON frame_recipe (replay_key) WHERE superseded_at IS NULL;
CREATE TABLE datasets.frame_recipe_preimage (
    run_id TEXT NOT NULL,
    run_at TEXT NOT NULL,
    subject_id TEXT NOT NULL,
    content_version TEXT NOT NULL,
    schema_version INTEGER,
    recipe TEXT NOT NULL,
    normal_form_hash TEXT NOT NULL,
    replay_key TEXT NOT NULL,
    superseded_at TEXT,
    swept_recipe TEXT NOT NULL,
    swept_normal_form_hash TEXT NOT NULL,
    swept_replay_key TEXT NOT NULL,
    swept_superseded_at TEXT,
    PRIMARY KEY (run_id, subject_id, content_version)
);
CREATE TABLE datasets.frame_run_warning (
    subject_id TEXT NOT NULL,
    content_version TEXT NOT NULL,
    policy_key TEXT NOT NULL,
    overlapping_reporters TEXT NOT NULL,
    summed_reporters TEXT NOT NULL,
    warnings TEXT NOT NULL,
    reporting_organisation_count INTEGER,
    reporting_organisation_count_of TEXT,
    recorded_at TEXT NOT NULL,
    PRIMARY KEY (subject_id, content_version, policy_key),
    FOREIGN KEY (subject_id, content_version) REFERENCES frame_recipe (subject_id, content_version),
    CONSTRAINT frame_run_warning_count CHECK (json_array_length(warnings) BETWEEN 1 AND 16),
    -- Measures the UTF-8 bytes of the JSON text the store sends, the measure Postgres takes of
    -- `warnings::text` and `recipe_store.run_warnings_breach` takes.
    CONSTRAINT frame_run_warning_bytes CHECK (length(CAST(warnings AS BLOB)) <= 16384)
);
CREATE TABLE datasets.analysis_answer (
    request_key TEXT PRIMARY KEY,
    subject_id TEXT NOT NULL,
    content_version TEXT NOT NULL,
    body TEXT NOT NULL,
    facts_basis TEXT,
    recorded_at TEXT NOT NULL
);
CREATE TABLE datasets.export (
    export_id TEXT PRIMARY KEY,
    subject_id TEXT NOT NULL,
    content_version TEXT NOT NULL,
    artifact_digest TEXT NOT NULL,
    bucket TEXT NOT NULL,
    object_name TEXT NOT NULL,
    body TEXT NOT NULL,
    recorded_at TEXT NOT NULL
);
CREATE TABLE datasets.copy_claim (
    claim_key TEXT PRIMARY KEY,
    generation TEXT NOT NULL,
    state TEXT NOT NULL DEFAULT 'open',
    expires_at TEXT NOT NULL,
    spends TEXT NOT NULL DEFAULT '{}',
    spent_at TEXT,
    artifact_digest TEXT
);
CREATE TABLE datasets.description_record (
    subject_id TEXT NOT NULL,
    content_version TEXT NOT NULL,
    schema_version INTEGER NOT NULL,
    basis TEXT NOT NULL CHECK (basis IN ('mint', 'publish', 'backfill')),
    record TEXT NOT NULL,
    recorded_at TEXT NOT NULL,
    PRIMARY KEY (subject_id, content_version)
);
CREATE TABLE datasets.materialisation (
    id INTEGER PRIMARY KEY,
    subject_id TEXT NOT NULL,
    content_version TEXT NOT NULL,
    materialised_at TEXT NOT NULL,
    "trigger" TEXT NOT NULL
        CHECK ("trigger" IN ('mint', 'get', 'options', 'refresh', 'worker')),
    materialiser_build TEXT NOT NULL,
    frame_grammar_version TEXT NOT NULL,
    code_index_stamp TEXT NOT NULL,
    origin_catalogue_build_id TEXT NOT NULL,
    coverage_stamp TEXT,
    graph_generation TEXT,
    dependencies TEXT NOT NULL,
    selection TEXT NOT NULL,
    conversion TEXT,
    trace_id TEXT
);
CREATE TABLE datasets.spec_registry (
    spec_id TEXT PRIMARY KEY,
    identity_version TEXT NOT NULL,
    identity_bytes BLOB NOT NULL,
    identity_digest TEXT NOT NULL
);
CREATE TABLE datasets.spec_definition (
    spec_id TEXT NOT NULL,
    schema_version INTEGER NOT NULL,
    definition TEXT NOT NULL,
    PRIMARY KEY (spec_id, schema_version)
);
CREATE TABLE datasets.spec_alias (
    posted_spec_id TEXT NOT NULL,
    served_spec_id TEXT NOT NULL,
    bound_at TEXT NOT NULL,
    PRIMARY KEY (posted_spec_id, served_spec_id)
);
CREATE TABLE datasets.identity_quarantine (
    id INTEGER PRIMARY KEY,
    id_kind TEXT NOT NULL,
    subject_id TEXT NOT NULL
);
CREATE TABLE datasets.rendering_name (
    spec_id TEXT NOT NULL,
    frame_version TEXT NOT NULL,
    content_version TEXT NOT NULL,
    rendering TEXT NOT NULL,
    artifact_digest TEXT,
    enrichment_stamp TEXT,
    created_at TEXT NOT NULL,
    PRIMARY KEY (spec_id, frame_version)
);
CREATE TABLE datasets.subject_head (
    subject_id TEXT PRIMARY KEY,
    content_version TEXT NOT NULL,
    confirmed_at TEXT NOT NULL,
    materialised_at TEXT NOT NULL,
    signal TEXT NOT NULL DEFAULT '{"members": []}',
    materialisation_id INTEGER,
    dependencies TEXT,
    family TEXT
);
"""


def _role_columns(output_profile: str | None) -> str | None:
    """SQLite's stand-in for the `jsonb_path_query_array` of `ROLE_COLUMNS_SQL`: the names of
    the profile's columns of kind `role`, as a JSON array."""
    if output_profile is None:
        return None
    columns = json.loads(output_profile).get("columns", [])
    return json.dumps([column["name"] for column in columns if column.get("kind") == "role"])


_JSONB_REPLACE = re.compile(r"jsonb_set\((\w+), '\{(\w+)\}', %s::jsonb, false\)")
"""A `jsonb_set` that sets one existing top-level key and adds none (`create_missing` false),
SQLite's `json_replace`."""
_JSONB_SET = re.compile(r"jsonb_set\((\w+), '\{(\w+)\}', %s::jsonb\)")
"""A `jsonb_set` that sets one top-level key, adding it when missing, SQLite's `json_set`."""
_JSONB_TYPEOF = re.compile(r"jsonb_typeof\((\w+)\)")
"""The JSON type of a JSONB column, SQLite's `json_type`."""
_JSONB_EQUALS = re.compile(r"(\w+(?: -> '\w+')?) = %s::jsonb")
"""A JSONB column, or one key of it, compared with a parameter in a `WHERE` clause."""


_JSONB_CONTAINS = re.compile(r"COALESCE\((\w+), '\[\]'::jsonb\) @> %s::jsonb")
"""A JSONB array column, NULL read as empty, tested for containing a parameter, SQLite's
`jsonb_contains` (`_jsonb_contains`)."""


def _jsonb_contains(held: str | None, wanted: str) -> bool:
    """Postgres's `@>` for a JSON array of objects: whether every object of `wanted` has its
    keys and values in some object of `held`, NULL held as an empty array."""
    items = json.loads(held) if held is not None else []
    return all(
        any(
            isinstance(item, dict) and all(item.get(key) == value for key, value in want.items())
            for item in items
        )
        for want in json.loads(wanted)
    )


_JSONB_REMOVE = re.compile(r"(\w+) - '(\w+)' AS \1")
"""A JSONB column read without one top-level key, SQLite's `json_remove`."""


def _to_sqlite(sql: str) -> str:
    sql = sql.replace(ROLE_COLUMNS_SQL, "role_columns(output_profile) AS role_columns")
    # SQLite runs one writer at a time, so a row lock has nothing to add.
    sql = sql.removesuffix(" FOR UPDATE")
    sql = _JSONB_REPLACE.sub(r"json_replace(\1, '$.\2', json(%s))", sql)
    sql = _JSONB_SET.sub(r"json_set(\1, '$.\2', json(%s))", sql)
    sql = _JSONB_TYPEOF.sub(r"json_type(\1)", sql)
    sql = _JSONB_CONTAINS.sub(r"jsonb_contains(\1, %s)", sql)
    sql = sql.replace(
        "unnest(%s::text[], %s::text[]) AS n(dataset, version)",
        "(SELECT d.value AS dataset, v.value AS version "
        "FROM json_each(%s) d JOIN json_each(%s) v ON d.key = v.key)",
    )
    sql = sql.replace(
        "unnest(%s::text[]) AS d(digest)", "(SELECT value AS digest FROM json_each(%s)) AS d"
    )
    sql = sql.replace(" = ANY(%s)", " IN (SELECT value FROM json_each(%s))")
    # SQLite's `json_each` yields the same `key` and `value` columns as `jsonb_each`.
    sql = sql.replace("jsonb_each(", "json_each(")
    # A JSONB comparison compares values; `json` minifies both texts alike.
    head, where, condition = sql.partition(" WHERE ")
    sql = head + where + _JSONB_EQUALS.sub(r"json(\1) = json(%s)", condition)
    sql = sql.replace("%s::jsonb", "%s")
    sql = _JSONB_REMOVE.sub(r"json_remove(\1, '$.\2') AS \1", sql)
    return _to_sqlite_paramstyle(sql)


def _sqlite_param(value: object) -> object:
    """Encode dicts, lists, datetimes and dates as SQLite text for JSONB, timestamp and date
    columns."""
    if isinstance(value, dict | list):
        return json.dumps(value)
    if isinstance(value, date):
        return value.isoformat()
    return value


# Decode SQLite text to the dict and datetime values that pg8000 returns for JSONB and timestamps.
_JSON_COLUMNS = frozenset(
    {
        "immutable_body",
        "definition",
        "coverage",
        "missing_year",
        "nodes",
        "citation",
        "trace",
        "warnings",
        "overlapping_reporters",
        "summed_reporters",
        "output_profile",
        "body_profile",
        "body_warnings",
        "role_columns",
        "series_conversions",
        "input_content_versions",
        "composed_stat_vars",
        "continuations",
        "incomplete_after",
        "rendering",
        "move_facts",
        "signal",
        "recipe",
        "swept_recipe",
        "body",
        "facts_basis",
        "record",
        "dependencies",
        "selection",
        "conversion",
        "request_identity",
        "options",
        "refusal",
        "spends",
        "family",
        "stat_vars",
    }
)
_TIMESTAMP_COLUMNS = frozenset(
    {
        "expires_at",
        "spent_at",
        "recorded_at",
        "created_at",
        "revoked_at",
        "stored_at",
        "removed_at",
        "confirmed_at",
        "materialised_at",
        "prepared_at",
        "incomplete_after_built_at",
        "claimed_at",
        "updated_at",
        "dispatched_at",
        "submitted_at",
        "read_at",
        "run_at",
        "now",
    }
)
_BOOL_COLUMNS = frozenset({"retryable", "final_delivery", "frame_summed"})


def _decode_row(row: sqlite3.Row) -> dict[str, object]:
    decoded: dict[str, object] = {}
    for key in row.keys():  # noqa: SIM118 -- sqlite3.Row.__iter__ yields values, not keys
        value = row[key]
        if isinstance(value, str) and key in _JSON_COLUMNS:
            value = json.loads(value)
        elif isinstance(value, str) and key in _TIMESTAMP_COLUMNS:
            value = datetime.fromisoformat(value)
        elif isinstance(value, int) and key in _BOOL_COLUMNS:
            value = bool(value)
        decoded[key] = value
    return decoded


class UniqueViolation(sqlite3.IntegrityError):
    """A write a unique index refuses, carrying the SQLSTATE pg8000 reports (`args[0]["C"]`),
    so code that reads a store failure's SQLSTATE reads the fake's as Postgres's."""


def _run(conn: sqlite3.Connection, sql: str, params: Sequence[object]) -> sqlite3.Cursor:
    try:
        return conn.execute(_to_sqlite(sql), tuple(_sqlite_param(p) for p in params))
    except sqlite3.IntegrityError as exc:
        if "UNIQUE constraint failed" not in str(exc):
            raise _as_pg8000(exc) from exc
        raise UniqueViolation({"C": "23505", "M": str(exc)}) from exc


_CHECK_FAILED = "CHECK constraint failed: "
_RUN_WARNING_CHECKS = frozenset({"frame_run_warning_count", "frame_run_warning_bytes"})


def _as_pg8000(exc: sqlite3.IntegrityError) -> sqlite3.IntegrityError:
    """`exc` with pg8000's `{"C": sqlstate, "n": constraint}` payload when it reports a CHECK
    of `frame_run_warning`, as Postgres reports one under SQLSTATE 23514; else `exc` itself."""
    constraint = str(exc).removeprefix(_CHECK_FAILED)
    if constraint not in _RUN_WARNING_CHECKS:
        return exc
    return sqlite3.IntegrityError({"C": "23514", "n": constraint})


def write_functions(conn: sqlite3.Connection) -> None:
    """Give `conn` what a version write calls: `now()`, and `set_config` for its bound on lock
    waits, which sets nothing, since the fake takes no database lock."""
    conn.create_function("now", 0, lambda: utc_now().isoformat())
    conn.create_function("set_config", 3, lambda _name, value, _local: value)


def block_dataset(store: FakeVersionRecordDatasetStore, dataset_id: str) -> str:
    """Block `dataset_id` as a takedown does, and return the version taken down."""
    version = "cv_" + "a" * 32
    with store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.dataset_block (dataset_id, version_id, reason_code, set_by, "
            "set_at) VALUES (%s, %s, 'version_withdrawn', 'ops', '2026-01-01')",
            (dataset_id, version),
        )
    return version


def take_down(store: FakeVersionRecordDatasetStore, dataset_id: str, version: str) -> None:
    """Withdraw `version` and block its dataset, as a takedown does."""
    with store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.version_revocation "
            "(subject_id, content_version, reason, revoked_at) VALUES (%s, %s, 'licence', %s)",
            (dataset_id, version, utc_now()),
        )
    block_dataset(store, dataset_id)


def lift_blocks(store: FakeVersionRecordDatasetStore) -> None:
    with store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.dataset_block SET lifted_at = %s, lifted_by = 'ops'", (utc_now(),)
        )


def own_blocks_only(sql: str, params: Sequence[object]) -> tuple[str, Sequence[object]]:
    """`dataset_blocks.refusing_block`'s statement over the dataset's own rows,
    `dataset_blocks.ids_of`'s over the ids it is given, `dataset_ids`' read of the version 1
    definitions over none, `v2_versions.known_datasets`' of the names a block keeps over none,
    `v2_versions.latest_traces`' over none, `takedown_causes.may_end`'s over no lift, `takedown_causes.issued_again`'s
    over no closing that ended, and `takedown_causes.closed`'s over the same two tables, any other
    statement as it is. SQLite has no lateral join to walk the
    definitions and the id maps with, and this store has no definition registry."""
    if sql.startswith("SELECT d.spec_id, d.definition FROM datasets.spec_definition d"):
        return "SELECT NULL AS spec_id, NULL AS definition WHERE 0", ()
    if sql.startswith("SELECT b.dataset_id, to_jsonb(b) "):
        return "SELECT NULL AS dataset_id, NULL AS names WHERE 0", ()
    if sql.startswith("WITH read_as("):
        return "SELECT NULL AS dataset_id, NULL AS trace WHERE 0", ()
    if "datasets.takedown_freed_at(" in sql:
        return "SELECT NULL AS may WHERE 0", ()
    if sql.startswith("SELECT DISTINCT closed FROM datasets.withdrawal_ended "):
        return "SELECT NULL AS closed WHERE 0", ()
    if sql.endswith("SELECT closed FROM closing"):
        return (
            "SELECT value AS closed FROM json_each(%s) WHERE value IN "
            "(SELECT version_id FROM datasets.withdrawal UNION SELECT subject_id || '@' || "
            "content_version FROM datasets.version_revocation)",
            params,
        )
    if sql.startswith("WITH RECURSIVE own(") and sql.endswith("SELECT named, dataset_id FROM own"):
        return "SELECT value AS named, value AS dataset_id FROM json_each(%s)", params
    if not sql.lstrip().startswith("WITH RECURSIVE tree("):
        return sql, params
    if sql.endswith("SELECT DISTINCT dataset_id FROM tree"):
        return "SELECT value AS dataset_id FROM json_each(%s)", params
    ids, read_at, _ = params
    return (
        "SELECT * FROM datasets.dataset_block WHERE dataset_id IN (SELECT value FROM json_each(%s)) "
        "AND (lifted_at IS NULL OR lifted_at >= %s) ORDER BY set_at DESC LIMIT 1",
        (ids, read_at),
    )


class _VersionRecordFakeTransaction:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def execute(self, sql: str, params: Sequence[object] = ()) -> None:
        if sql.strip().upper().startswith("SELECT PG_ADVISORY_XACT_LOCK"):
            # The store lock serialises transactions, so SQLite needs no advisory-lock function.
            return
        statement = sql.strip().upper()
        if statement.startswith(("SAVEPOINT", "CREATE")) and not self._conn.in_transaction:
            # A Postgres transaction is open from its first statement. A SQLite savepoint with
            # none open starts one, which its RELEASE would commit, and sqlite3 commits DDL run
            # outside one, so open it first and let a rollback drop what it created.
            self._conn.execute("BEGIN")
        _run(self._conn, sql, params)

    def fetch_one(self, sql: str, params: Sequence[object] = ()) -> Mapping[str, object] | None:
        rows = self.fetch_all(sql, params)
        if not rows:
            return None
        if len(rows) > 1:
            raise ValueError(f"fetch_one got {len(rows)} rows for {sql!r}")
        return rows[0]

    def fetch_all(self, sql: str, params: Sequence[object] = ()) -> list[Mapping[str, object]]:
        for opening, answer in self._WITHDRAWAL_READS.items():
            if sql.split()[: len(opening.split())] == opening.split():
                return answer(self, *params)
        cursor = _run(self._conn, *own_blocks_only(sql, params))
        return [_decode_row(row) for row in cursor.fetchall()]

    # `ops_proofs.withdrawn_frame` reads arrays and JSON paths SQLite has no form of, so its four
    # reads are answered here from the same tables. The map of pinned versions is not among
    # them, so no pair is withdrawn through it.

    def _inputs(self, dataset: str, version: str) -> tuple[list[tuple[object, object]], list[str]]:
        """The roots the frame's recipe names, and the versions its record lists."""
        recipe = self._conn.execute(
            "SELECT recipe FROM datasets.frame_recipe WHERE subject_id = ? AND content_version = ?",
            (dataset, version),
        ).fetchone()
        roots = json.loads(recipe[0]).get("roots") or [] if recipe else []
        named = [root.get("dataset") or {} for root in roots if isinstance(root, dict)]
        record = self._conn.execute(
            "SELECT input_content_versions FROM datasets.version_record "
            "WHERE subject_id = ? AND content_version = ?",
            (dataset, version),
        ).fetchone()
        listed = json.loads(record[0]) if record and record[0] else []
        return [(root.get("spec_id"), root.get("content_version")) for root in named], listed

    def _recipe_roots(
        self,
        datasets: list[str],
        versions: list[str],
        given_datasets: list[str],
        given_versions: list[str],
        given: list[str],
    ) -> list[Mapping[str, object]]:
        frames = zip(given_datasets, given_versions, strict=True)
        unstored = {
            frame: [
                (root["dataset"]["spec_id"], root["dataset"]["content_version"])
                for root in json.loads(recipe)["roots"]
            ]
            for frame, recipe in zip(frames, given, strict=True)
        }
        return [
            {
                "frame_dataset": dataset,
                "frame_version": version,
                "dataset": d,
                "version": v,
                "named": n,
            }
            for dataset, version in zip(datasets, versions, strict=True)
            for d, v, n in self._roots_of_frame(dataset, version, unstored)
        ]

    def _told_apart(self, roots: list[tuple[object, object]], version: str) -> bool:
        """Whether a recipe's `roots` alone say which dataset the input at `version` is of."""
        return (
            any(v == version for _, v in roots)
            and not any(None in root for root in roots)
            and all(
                self._conn.execute(
                    "SELECT 1 FROM datasets.version_record WHERE content_version = ? AND "
                    "(subject_id = ? OR subject_id IN "
                    "(SELECT served_spec_id FROM datasets.spec_alias WHERE posted_spec_id = ?))",
                    (version, d, d),
                ).fetchone()
                for d, v in roots
                if v == version
            )
        )

    def _roots_of_frame(
        self,
        dataset: str,
        version: str,
        unstored: Mapping[tuple[str, str], list[tuple[object, object]]],
    ) -> set[tuple[str, str, str]]:
        found, unread = {(dataset, version, version)}, [(dataset, version, version)]
        while unread:
            frame = unread.pop()[:2]
            roots, listed = self._inputs(*frame)
            recipes = [roots, unstored.get(frame, [])]
            listed = [
                each
                for each in listed
                if not any(self._told_apart(recipe, each) for recipe in recipes)
            ]
            named = []
            for d, v in roots:
                bases = self._conn.execute(
                    "SELECT base_content_version FROM datasets.version_record "
                    "WHERE content_version = ? AND (subject_id = ? OR subject_id IN "
                    "(SELECT served_spec_id FROM datasets.spec_alias WHERE posted_spec_id = ?))",
                    (v, d, d),
                ).fetchall()
                if d is not None and v is not None:
                    named += [(str(d), str(base[0] or v), str(v)) for base in bases or [(None,)]]
            for each in listed:
                holders = self._conn.execute(
                    "SELECT subject_id, coalesce(base_content_version, content_version) "
                    "FROM datasets.version_record WHERE content_version = ?",
                    (each,),
                ).fetchall()
                named += [(holder[0], holder[1], each) for holder in holders] or [("", each, each)]
            unread += (new := set(named) - found)
            found |= new
        return found

    def _without_inputs(
        self, datasets: list[str], versions: list[str]
    ) -> list[Mapping[str, object]]:
        rows: list[Mapping[str, object]] = []
        for dataset, version in zip(datasets, versions, strict=True):
            roots, listed = self._inputs(dataset, version)
            if not listed and (not roots or any(None in root for root in roots)):
                rows.append({"dataset": dataset, "version": version})
        return rows

    def _withdrawn_versions(self, versions: list[str]) -> list[Mapping[str, object]]:
        held = {row[0] for row in self._conn.execute("SELECT version_id FROM datasets.withdrawal")}
        return [{"version_id": version} for version in versions if version in held]

    def _revoked_pairs(
        self, datasets: list[str], versions: list[str], exclude_withdrawal: str | None
    ) -> list[Mapping[str, object]]:
        if exclude_withdrawal is not None:
            raise AssertionError("Replacement causes require the PostgreSQL store")
        revoked = {
            tuple(row)
            for row in self._conn.execute(
                "SELECT subject_id, content_version FROM datasets.version_revocation"
            )
        }
        rows: list[Mapping[str, object]] = []
        for dataset, version in zip(datasets, versions, strict=True):
            served = self._conn.execute(
                "SELECT served_spec_id FROM datasets.spec_alias WHERE posted_spec_id = ?",
                (dataset,),
            ).fetchall()
            ids = [dataset, *(row[0] for row in served)]
            held = {version}
            for each in ids:
                base = self._conn.execute(
                    "SELECT base_content_version FROM datasets.version_record "
                    "WHERE subject_id = ? AND content_version = ?",
                    (each, version),
                ).fetchone()
                if base and base[0]:
                    held.add(base[0])
            if any((each, one) in revoked for each in ids for one in held):
                rows.append({"dataset": dataset, "version": version})
        return rows

    _WITHDRAWAL_READS: ClassVar[Mapping[str, Callable[..., list[Mapping[str, object]]]]] = {
        "WITH RECURSIVE root(frame_dataset, frame_version, dataset, version, named)": _recipe_roots,
        "SELECT dataset, version FROM unnest(%s::text[], %s::text[]) AS": _without_inputs,
        "SELECT version_id FROM datasets.withdrawal WHERE version_id = ANY(%s)": _withdrawn_versions,
        "WITH frame AS (": _revoked_pairs,
    }


class FakeVersionRecordDatasetStore:
    """Share one SQLite connection across transactions so committed writes remain visible."""

    bounds = DEFAULT_TRANSACTION_BOUNDS

    def __init__(self) -> None:
        # The mint worker uses this connection from a different thread.
        self._conn = sqlite3.connect(":memory:", check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.create_function("lease_end", 2, _lease_end, deterministic=True)
        database_clock(self._conn, utc_now)
        write_functions(self._conn)
        self._conn.create_function("role_columns", 1, _role_columns, deterministic=True)
        self._conn.create_function("jsonb_contains", 2, _jsonb_contains, deterministic=True)
        self._conn.execute("ATTACH DATABASE ':memory:' AS datasets")
        self._conn.executescript(_VERSION_RECORD_SCHEMA)
        self._conn.executescript(_OPERATION_SCHEMA)
        # Mint work and the request thread share this connection, so serialize transaction spans.
        # Postgres gives each call its own pooled connection.
        self._lock = threading.Lock()

    @property
    def total_changes(self) -> int:
        """Rows every statement so far inserted, updated or deleted."""
        return self._conn.total_changes

    @contextmanager
    def transaction(
        self, *, deadline: float | None = None
    ) -> Generator[_VersionRecordFakeTransaction, None, None]:
        with self._lock:
            try:
                yield _VersionRecordFakeTransaction(self._conn)
            except BaseException:
                self._conn.rollback()
                raise
            else:
                self._conn.commit()

    def close(self) -> None:
        self._conn.close()


# The member-resolution inputs head-store tests state a family under (`adapter.family_basis`).
TEST_BASIS = "test-basis"


def materialisation_record(
    *, subject_id: str, content_version: str, trigger: Trigger = "get"
) -> MaterialisationRecord:
    """A run record for head-store tests, carrying a fixed schema-1 fingerprint."""
    return MaterialisationRecord(
        subject_id=subject_id,
        content_version=content_version,
        trigger=trigger,
        materialiser_build="test-build",
        frame_grammar_version="1.0.0",
        code_index_stamp="test-stamp",
        origin_catalogue_build_id="test-catalogue",
        coverage_stamp=None,
        graph_generation=None,
        dependencies={"schema": 1, "members": f"sha256:{content_version}"},
        selection={"facets": []},
        conversion=None,
        trace_id=None,
    )
