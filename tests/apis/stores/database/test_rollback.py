"""Both deploy jobs compare a rollback image with the order PostgreSQL recorded."""

import io
import json
import sqlite3
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from typing import cast

import pytest

from dfo_apis.presentation.store import migrate as presentation_migrate
from dfo_apis.stores.database import migrate as datasets_migrate
from dfo_apis.stores.database.dbapi import DBAPIConnection
from dfo_apis.stores.database.migrate import (
    _BOOKKEEPING_TABLE,
    _PRESENTATION_TABLE,
    _ROLLBACK_SAFE,
    MIGRATIONS_DIR,
    MigrationChecksumError,
    RollbackApproval,
    RollbackPreconditionError,
    apply_pending,
    discover_migrations,
    migration_content_hash,
    verify_forward,
    verify_rollback,
)
from tests.apis.stores.database.conftest import RecordingConnection

_BASE = "0001_base.sql"
_DEV = "0002_next.sql"
_V2 = "1000_additive.sql"
_LAST = "1001_later.sql"
_START = datetime(2026, 1, 1, tzinfo=UTC)
_SQL = "SELECT 1;"
_HASH = sha256(_SQL.encode()).hexdigest()


@pytest.fixture(
    params=[
        "datasets.dataset_store_schema_migrations",
        "presentation.presentation_store_schema_migrations",
    ]
)
def run_image(request, tmp_path: Path, monkeypatch):
    table = request.param
    for name in (_DEV, _V2, _LAST):
        monkeypatch.setitem(_ROLLBACK_SAFE, (table, name), RollbackApproval(_HASH))
    schema = table.split(".")[0]

    def run(image, history):
        for name in image:
            (tmp_path / name).write_text(_SQL)
        conn = RecordingConnection(fetchall_result=history)
        try:
            return verify_rollback(
                # The recording cursor exposes a read-only description.
                connect=lambda: cast(DBAPIConnection, conn),
                migrations_dir=tmp_path,
                substitutions={},
                bookkeeping_schema=schema,
                bookkeeping_table=table,
            )
        finally:
            assert (f"SELECT version, content_sha256, applied_at FROM {table}", ()) in conn.executed
            assert not any(
                sql.startswith(("INSERT ", "UPDATE ", "DELETE ")) or sql == _SQL
                for sql, _ in conn.executed
            )
            assert conn.closed

    return run


def _row(version: str, second: int, checksum: str | None = _HASH):
    return version, checksum, _START + timedelta(seconds=second)


def test_older_image_skips_a_newer_suffix_even_across_number_blocks(run_image):
    # 0002 landed after 1000. PostgreSQL may return the rows in any order.
    history = [_row(_DEV, 2), _row(_BASE, 0), _row(_LAST, 3), _row(_V2, 1)]
    assert run_image([_BASE, _V2], history) == []


@pytest.mark.parametrize(
    ("image", "history"),
    [
        ([_BASE, _DEV], [_row(_BASE, 0), _row(_V2, 1), _row(_DEV, 2), _row(_LAST, 3)]),
        ([_BASE, _DEV], [_row(_BASE, 0), _row(_DEV, 1), _row(_V2, 1)]),
        ([_BASE, _DEV], [_row(_BASE, 0), _row(_V2, 1)]),
        ([], [_row(_V2, 0)]),
    ],
    ids=["hole", "tie", "pending-and-missing", "empty-image"],
)
def test_ambiguous_or_divergent_history_fails_before_writes(run_image, image, history):
    with pytest.raises(MigrationChecksumError, match=_V2):
        run_image(image, history)


@pytest.mark.parametrize("checksum", ["changed", None])
def test_rollback_requires_verified_shared_files(run_image, checksum):
    with pytest.raises(MigrationChecksumError, match=_BASE):
        run_image([_BASE], [_row(_BASE, 0, checksum), _row(_V2, 1)])


_MEMO = "1000_memo.sql"
_DIGEST = "f8b08ee886a4a49a277c28d59816b4cb03e58d257da9cda72d11f1be42db33c8"


@pytest.mark.parametrize(("name", "digest"), [(_MEMO, _DIGEST), ("0066_branch.sql", _HASH)])
def test_up_refuses_even_the_newest_missing_file(tmp_path, name, digest):
    (tmp_path / _BASE).write_text(_SQL)
    conn = RecordingConnection(fetchall_result=[(_BASE, _HASH), (name, digest)])
    with pytest.raises(MigrationChecksumError, match=name):
        apply_pending(
            connect=lambda: cast(DBAPIConnection, conn), migrations_dir=tmp_path, substitutions={}
        )


@pytest.mark.parametrize(
    ("name", "digest"),
    [
        ("1002_drop.sql", sha256(b"DROP TABLE datasets.memo").hexdigest()),
        ("0066_branch.sql", _DIGEST),
        (_MEMO, None),
        (_MEMO, _HASH),
    ],
)
def test_rollback_denies_unreviewed_sql(run_image, name, digest):
    with pytest.raises(MigrationChecksumError, match=name):
        run_image([_BASE], [_row(_BASE, 0), _row(name, 1, digest)])


@pytest.mark.parametrize(
    ("name", "digest"),
    [
        (name, approval.digest)
        for (table, name), approval in _ROLLBACK_SAFE.items()
        if table == _BOOKKEEPING_TABLE and approval.precondition is None
    ],
)
def test_review_is_scoped_to_the_datasets_table(run_image, request, name, digest):
    history = [_row(_BASE, 0), _row(name, 1, digest)]
    if request.node.callspec.params["run_image"].startswith("datasets."):
        assert run_image([_BASE], history) == []
    else:
        with pytest.raises(MigrationChecksumError, match=name):
            run_image([_BASE], history)


def test_every_v2_migration_on_disk_is_approved_at_its_digest():
    """The image before a migration approves it, so a file that drifts from the approved bytes
    fails in the change that edits it."""
    shipped = {
        path.name: migration_content_hash(path)
        for path in discover_migrations(MIGRATIONS_DIR)
        if int(path.name.split("_", 1)[0]) >= 1000
    }
    assert shipped
    approved = {
        name: approval.digest
        if (approval := _ROLLBACK_SAFE.get((_BOOKKEEPING_TABLE, name)))
        else None
        for name in shipped
    }
    assert approved == shipped


_GUARDED = "1003_guarded.sql"
_PRECONDITION = "SELECT id FROM datasets.operation WHERE kind IS NOT NULL"


@pytest.mark.parametrize("live", [[], [("job_1",), ("job_2",)]], ids=["clear", "two-live"])
def test_rollback_runs_a_missing_migration_s_precondition(tmp_path, monkeypatch, live):
    monkeypatch.setitem(
        _ROLLBACK_SAFE,
        (_BOOKKEEPING_TABLE, _GUARDED),
        RollbackApproval(_HASH, precondition=_PRECONDITION),
    )
    (tmp_path / _BASE).write_text(_SQL)

    def answer(sql, _params):
        conn.fetchall_result = list(live) if sql == _PRECONDITION else conn.fetchall_result

    conn = RecordingConnection(
        fetchall_result=[_row(_BASE, 0), _row(_GUARDED, 1)], on_execute=answer
    )

    def run():
        return verify_rollback(
            connect=lambda: cast(DBAPIConnection, conn), migrations_dir=tmp_path, substitutions={}
        )

    if live:
        with pytest.raises(RollbackPreconditionError, match=rf"{_GUARDED} refused: 2 row"):
            run()
    else:
        assert run() == []
    assert (_PRECONDITION, ()) in conn.executed
    assert conn.closed


def test_a_precondition_runs_only_for_a_missing_migration(tmp_path, monkeypatch):
    monkeypatch.setitem(
        _ROLLBACK_SAFE,
        (_BOOKKEEPING_TABLE, _GUARDED),
        RollbackApproval(_HASH, precondition=_PRECONDITION),
    )
    for name in (_BASE, _GUARDED):
        (tmp_path / name).write_text(_SQL)
    conn = RecordingConnection(fetchall_result=[_row(_BASE, 0), _row(_GUARDED, 1)])

    verify_rollback(
        connect=lambda: cast(DBAPIConnection, conn), migrations_dir=tmp_path, substitutions={}
    )

    assert (_PRECONDITION, ()) not in conn.executed


def _rollback_across(
    tmp_path: Path, name: str, setup: str = "", *, table: str = _BOOKKEEPING_TABLE
):
    """Run `verify_rollback` for an image missing `name`, with the migration's own precondition
    answered by SQLite tables built from `setup`."""
    approval = _ROLLBACK_SAFE[(table, name)]
    (tmp_path / _BASE).write_text(_SQL)
    db = sqlite3.connect(":memory:")
    db.execute("ATTACH DATABASE ':memory:' AS datasets")
    db.execute("ATTACH DATABASE ':memory:' AS presentation")
    db.executescript(setup)

    def answer(sql, _params):
        if sql == approval.precondition:
            conn.fetchall_result = db.execute(sql).fetchall()

    conn = RecordingConnection(
        fetchall_result=[_row(_BASE, 0), _row(name, 1, approval.digest)], on_execute=answer
    )
    try:
        return verify_rollback(
            connect=lambda: cast(DBAPIConnection, conn),
            migrations_dir=tmp_path,
            substitutions={},
            bookkeeping_schema=table.split(".")[0],
            bookkeeping_table=table,
        )
    finally:
        db.close()


_OPERATION = """
CREATE TABLE datasets.operation (
    id text PRIMARY KEY, kind text NOT NULL, state text NOT NULL, deferrals integer NOT NULL
);
"""


def _operation(kind: str, state: str, deferrals: int = 0) -> str:
    return f"INSERT INTO datasets.operation VALUES ('job', '{kind}', '{state}', {deferrals});"


@pytest.mark.parametrize(
    ("setup", "refused"),
    [
        ("", False),
        (_operation("xlsx", "pending"), True),
        (_operation("bundle", "running"), True),
        (_operation("xlsx", "succeeded"), False),
        (_operation("pass", "pending"), False),
    ],
    ids=["none", "pending-xlsx", "running-bundle", "finished-xlsx", "other-kind"],
)
def test_rollback_across_file_jobs_waits_for_live_ones(tmp_path, setup, refused):
    name = "1005_v2_file_jobs.sql"
    if refused:
        with pytest.raises(RollbackPreconditionError, match=rf"{name} refused"):
            _rollback_across(tmp_path, name, _OPERATION + setup)
    else:
        assert _rollback_across(tmp_path, name, _OPERATION + setup) == []


@pytest.mark.parametrize(
    ("setup", "refused"),
    [
        (_operation("pass", "pending", 0), False),
        (_operation("pass", "pending", 2), True),
        (_operation("build", "running", 1), True),
        (_operation("pass", "succeeded", 3), False),
    ],
    ids=["undeferred", "pending-deferred", "running-deferred", "finished-deferred"],
)
def test_rollback_across_job_waits_refuses_a_live_deferred_job(tmp_path, setup, refused):
    name = "1009_v2_job_waits.sql"
    if refused:
        with pytest.raises(RollbackPreconditionError, match=rf"{name} refused"):
            _rollback_across(tmp_path, name, _OPERATION + setup)
    else:
        assert _rollback_across(tmp_path, name, _OPERATION + setup) == []


@pytest.mark.parametrize(
    "name", ["1011_v2_pinned_version_map.sql", "1016_v2_id_map_pinned_move.sql"]
)
@pytest.mark.parametrize("rows", [0, 1])
def test_rollback_across_pinned_redirect_moves_needs_an_empty_map(tmp_path, name, rows):
    setup = "CREATE TABLE datasets.pinned_version_map (old_dataset text, old_version text);"
    setup += "INSERT INTO datasets.pinned_version_map VALUES ('d', 'v');" * rows
    if rows:
        with pytest.raises(RollbackPreconditionError, match=rf"{name} refused: 1 row"):
            _rollback_across(tmp_path, name, setup)
    else:
        assert _rollback_across(tmp_path, name, setup) == []


@pytest.mark.parametrize(
    "name",
    [
        "1010_v2_dataset_backfill.sql",
        "1012_v2_withdrawal_purge.sql",
        "1013_v2_hold_charge.sql",
        "1014_v2_ops_proof.sql",
        "1015_v2_head_activation.sql",
        "1018_daily_count.sql",
        "1019_held_id.sql",
    ],
)
def test_rollback_across_additive_migrations_is_approved_at_its_digest(tmp_path, name):
    assert _rollback_across(tmp_path, name) == []


def test_identical_store_is_read_only(run_image):
    assert run_image([_BASE], [_row(_BASE, 0)]) == []


def test_rollback_never_applies_pending_migrations(run_image):
    with pytest.raises(MigrationChecksumError, match=_DEV):
        run_image([_BASE, _DEV], [_row(_BASE, 0)])


_DAILY = "1018_daily_count.sql"


@pytest.mark.parametrize(
    ("incoming", "refused"),
    [
        ({_BASE: _HASH}, None),
        ({_BASE: _HASH, _DAILY: _ROLLBACK_SAFE[(_BOOKKEEPING_TABLE, _DAILY)].digest}, None),
        ({_BASE: _HASH, "1020_unreviewed.sql": _HASH}, "1020_unreviewed.sql"),
        ({_BASE: _HASH, _DAILY: _HASH}, _DAILY),
        ({_BASE: "edited"}, _BASE),
    ],
    ids=["same-image", "approved", "unapproved", "approved-at-another-digest", "edited-shared"],
)
def test_forward_preflight_refuses_what_this_image_cannot_roll_back_across(
    tmp_path, incoming, refused
):
    (tmp_path / _BASE).write_text(_SQL)

    def run():
        return verify_forward(incoming=incoming, migrations_dir=tmp_path)

    if refused is None:
        assert run() == sorted(incoming.keys() - {_BASE})
    else:
        with pytest.raises(MigrationChecksumError, match=refused):
            run()


def test_forward_preflight_reads_approvals_for_its_own_table(tmp_path):
    (tmp_path / _BASE).write_text(_SQL)
    digest = _ROLLBACK_SAFE[(_BOOKKEEPING_TABLE, _DAILY)].digest
    with pytest.raises(MigrationChecksumError, match=_DAILY):
        verify_forward(
            incoming={_DAILY: digest},
            migrations_dir=tmp_path,
            bookkeeping_table="presentation.presentation_store_schema_migrations",
        )


@pytest.mark.parametrize("module", [datasets_migrate, presentation_migrate])
def test_the_running_image_checks_the_incoming_manifest_from_stdin(module, monkeypatch, capsys):
    """The deploy pipes one image's `manifest` into another image's `verify-forward`."""
    monkeypatch.delenv("DATASET_STORE_MIGRATOR_DB_USER", raising=False)
    assert module.main(["manifest"]) == 0
    manifest = json.loads(capsys.readouterr().out)
    assert manifest["migrations"]

    def verify(text):
        monkeypatch.setattr("sys.stdin", io.StringIO(text))
        return module.main(["verify-forward"])

    assert verify(json.dumps(manifest)) == 0
    manifest["migrations"]["9999_unreviewed.sql"] = _HASH
    assert verify(json.dumps(manifest)) == 1
    assert "9999_unreviewed.sql" in capsys.readouterr().err
    other = "datasets.other_schema_migrations"
    assert verify(json.dumps({"bookkeeping_table": other, "migrations": {}})) == 1


@pytest.mark.parametrize(
    ("name", "schema", "live", "drained"),
    [
        (
            "1020_v2_component_settlement.sql",
            "CREATE TABLE datasets.component_settlement (intent_key TEXT, state TEXT);",
            "INSERT INTO datasets.component_settlement VALUES ('intent', 'reserved');",
            "UPDATE datasets.component_settlement SET state = 'settled';",
        ),
        (
            "1021_v2_live_components.sql",
            _OPERATION,
            _operation("component_pass", "pending"),
            "UPDATE datasets.operation SET state = 'succeeded';",
        ),
        (
            "1021_v2_live_components.sql",
            _OPERATION,
            _operation("component_pass", "running"),
            "UPDATE datasets.operation SET state = 'failed';",
        ),
    ],
)
def test_component_rollback_requires_drained_work(tmp_path, name, schema, live, drained):
    with pytest.raises(RollbackPreconditionError, match=name):
        _rollback_across(tmp_path, name, schema + live)
    assert _rollback_across(tmp_path, name, schema + live + drained) == []


_PRESENTATION = """
CREATE TABLE presentation.v2_component (id TEXT, withdrawn_at TEXT);
CREATE TABLE presentation.v2_component_map (comp_id TEXT, authority TEXT);
CREATE TABLE presentation.component_write (state TEXT);
CREATE TABLE presentation.component_subject (state TEXT);
CREATE TABLE presentation.component_withdrawal (component_id TEXT, released_at TEXT, withdrawn_by TEXT, cause TEXT);
INSERT INTO presentation.v2_component VALUES ('mapped', NULL);
INSERT INTO presentation.v2_component_map VALUES ('mapped', 'v1');
"""


@pytest.mark.parametrize(
    ("name", "change"),
    [
        (
            "1001_component_write.sql",
            "INSERT INTO presentation.component_write VALUES ('committed');",
        ),
        (
            "1001_component_write.sql",
            "INSERT INTO presentation.component_subject VALUES ('deleted');",
        ),
        (
            "1002_v2_component_map.sql",
            "INSERT INTO presentation.v2_component VALUES ('native', NULL);",
        ),
        ("1002_v2_component_map.sql", "UPDATE presentation.v2_component_map SET authority='v2';"),
        (
            "1003_component_withdrawal.sql",
            "INSERT INTO presentation.component_withdrawal VALUES ('mapped',NULL,'v1','legacy_deleted');",
        ),
        (
            "1003_component_withdrawal.sql",
            "INSERT INTO presentation.component_withdrawal VALUES ('mapped','done','operator','admin');",
        ),
    ],
)
def test_older_reader_requires_legacy_authority_and_completed_cleanup(tmp_path, name, change):
    assert _rollback_across(tmp_path, name, _PRESENTATION, table=_PRESENTATION_TABLE) == []
    with pytest.raises(RollbackPreconditionError, match=name):
        _rollback_across(tmp_path, name, _PRESENTATION + change, table=_PRESENTATION_TABLE)


def test_an_older_reader_runs_only_while_no_component_or_open_intent_is_a_citation(tmp_path):
    name = "1005_citation_kind.sql"
    state = (
        "CREATE TABLE presentation.v2_component (id TEXT, kind TEXT);"
        "CREATE TABLE presentation.component_write (intent_key TEXT, request TEXT, state TEXT);"
        "INSERT INTO presentation.v2_component VALUES ('plain', 'source');"
        "INSERT INTO presentation.component_write VALUES "
        """('done', '{"editing_state": {"kind": "citation"}}', 'settled'),"""
        """('open', '{"editing_state": {"kind": "source"}}', 'pending');"""
    )
    assert _rollback_across(tmp_path, name, state, table=_PRESENTATION_TABLE) == []
    cited = state + "INSERT INTO presentation.v2_component VALUES ('cited', 'citation');"
    opened = state + (
        "INSERT INTO presentation.component_write VALUES "
        """('create', '{"editing_state": {"kind": "citation"}}', 'pending');"""
    )
    for refused in (cited, opened):
        with pytest.raises(RollbackPreconditionError, match=name):
            _rollback_across(tmp_path, name, refused, table=_PRESENTATION_TABLE)


def test_only_a_released_legacy_slot_can_lose_its_map(tmp_path):
    state = _PRESENTATION + "INSERT INTO presentation.v2_component VALUES ('old','gone');"
    check = "1003_component_withdrawal.sql"
    with pytest.raises(RollbackPreconditionError, match=check):
        _rollback_across(tmp_path, check, state, table=_PRESENTATION_TABLE)
    marker = "INSERT INTO presentation.component_withdrawal VALUES ('old','done','v1','legacy_slot_empty');"
    for name in ("1002_v2_component_map.sql", check):
        assert _rollback_across(tmp_path, name, state + marker, table=_PRESENTATION_TABLE) == []
    with pytest.raises(RollbackPreconditionError, match=check):
        _rollback_across(
            tmp_path,
            check,
            state + marker.replace("legacy_slot_empty", "legacy_deleted"),
            table=_PRESENTATION_TABLE,
        )


def test_completed_legacy_deletion_is_visible_to_the_older_reader(tmp_path):
    state = _PRESENTATION + (
        "INSERT INTO presentation.component_withdrawal VALUES ('mapped','done','v1','legacy_deleted');"
    )
    assert (
        _rollback_across(
            tmp_path, "1003_component_withdrawal.sql", state, table=_PRESENTATION_TABLE
        )
        == []
    )


def test_presentation_approvals_use_the_presentation_ledger():
    assert _PRESENTATION_TABLE == presentation_migrate._BOOKKEEPING_TABLE
    approved = {
        name: review.digest
        for (table, name), review in _ROLLBACK_SAFE.items()
        if table == _PRESENTATION_TABLE
    }
    assert "1000_v2_component.sql" in approved
    for path in discover_migrations(presentation_migrate.MIGRATIONS_DIR):
        if int(path.name.split("_", 1)[0]) >= 1000:
            assert approved[path.name] == migration_content_hash(path)
