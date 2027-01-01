"""`verify_compatible` compares another image's manifest with the order PostgreSQL recorded,
and runs the approval precondition of each applied file that image lacks."""

import sqlite3
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from typing import cast

import pytest

from dfo_apis.presentation.store import migrate as presentation_migrate
from dfo_apis.stores.database.api_heads import REVOKED_BEHIND_API
from dfo_apis.stores.database.dbapi import DBAPIConnection
from dfo_apis.stores.database.migrate import (
    _BOOKKEEPING_TABLE,
    _PRESENTATION_TABLE,
    _ROLLBACK_SAFE,
    MIGRATIONS_DIR,
    NAMED_LIMIT,
    V2_STATE,
    MigrationChecksumError,
    RollbackApproval,
    apply_pending,
    discover_migrations,
    migration_content_hash,
    verify_compatible,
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
    own = tmp_path / "own"
    own.mkdir()

    state = {check.sql for check in V2_STATE[table]}

    def run(image, history):
        def answer(sql, _params):
            # Each state check counts no rows here; `_rollback_across` seeds some.
            conn.fetchall_result = [(0,)] if sql in state else history

        conn = RecordingConnection(fetchall_result=history, on_execute=answer)
        try:
            return _codes(
                verify_compatible(
                    # The recording cursor exposes a read-only description.
                    connect=lambda: cast(DBAPIConnection, conn),
                    other=dict.fromkeys(image, _HASH),
                    migrations_dir=own,
                    bookkeeping_table=table,
                )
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


def _codes(refusals) -> list[tuple[str, str]]:
    return [(refusal.code, refusal.subject) for refusal in refusals]


def test_older_image_skips_a_newer_suffix_even_across_number_blocks(run_image):
    # 0002 landed after 1000. PostgreSQL may return the rows in any order.
    history = [_row(_DEV, 2), _row(_BASE, 0), _row(_LAST, 3), _row(_V2, 1)]
    assert run_image([_BASE, _V2], history) == []


# An empty manifest never reaches the check: `read_manifest` refuses it
# (`test_verify_compatible.py::test_an_unreadable_manifest_is_unchecked[no-migrations]`).
@pytest.mark.parametrize(
    ("image", "history", "refused"),
    [
        (
            [_BASE, _DEV],
            [_row(_BASE, 0), _row(_V2, 1), _row(_DEV, 2), _row(_LAST, 3)],
            ("history_ambiguous", _V2),
        ),
        (
            [_BASE, _DEV],
            [_row(_BASE, 0), _row(_DEV, 1), _row(_V2, 1)],
            ("history_ambiguous", _V2),
        ),
        ([_BASE, _DEV], [_row(_BASE, 0), _row(_V2, 1)], ("migration_unrecorded", _DEV)),
    ],
    ids=["hole", "tie", "pending-and-missing"],
)
def test_ambiguous_or_divergent_history_is_refused_without_writes(
    run_image, image, history, refused
):
    assert run_image(image, history) == [refused]


@pytest.mark.parametrize("checksum", ["changed", None])
def test_rollback_requires_verified_shared_files(run_image, checksum):
    assert run_image([_BASE], [_row(_BASE, 0, checksum), _row(_V2, 1)]) == [
        ("migration_digest_differs", _BASE)
    ]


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
    assert run_image([_BASE], [_row(_BASE, 0), _row(name, 1, digest)]) == [
        ("migration_unapproved", name)
    ]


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
        assert run_image([_BASE], history) == [("migration_unapproved", name)]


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

    def answer(sql, _params):
        conn.fetchall_result = list(live) if sql == _PRECONDITION else conn.fetchall_result

    conn = RecordingConnection(
        fetchall_result=[_row(_BASE, 0), _row(_GUARDED, 1)], on_execute=answer
    )

    refusals = verify_compatible(
        connect=lambda: cast(DBAPIConnection, conn), other={_BASE: _HASH}, migrations_dir=tmp_path
    )

    expected = [("precondition_rows", _GUARDED, 2)] if live else []
    assert [(r.code, r.subject, r.count) for r in refusals] == expected
    assert (_PRECONDITION, ()) in conn.executed
    assert conn.closed


def test_a_precondition_runs_only_for_a_missing_migration(tmp_path, monkeypatch):
    monkeypatch.setitem(
        _ROLLBACK_SAFE,
        (_BOOKKEEPING_TABLE, _GUARDED),
        RollbackApproval(_HASH, precondition=_PRECONDITION),
    )
    conn = RecordingConnection(fetchall_result=[_row(_BASE, 0), _row(_GUARDED, 1)])

    assert (
        verify_compatible(
            connect=lambda: cast(DBAPIConnection, conn),
            other={_BASE: _HASH, _GUARDED: _HASH},
            migrations_dir=tmp_path,
        )
        == []
    )

    assert (_PRECONDITION, ()) not in conn.executed


def _rollback_across(
    tmp_path: Path, name: str, setup: str = "", *, table: str = _BOOKKEEPING_TABLE
):
    """`verify_compatible`'s refusals, as `(code, subject)`, for an image missing `name` over a
    store that applied it, with the migration's precondition and the state checks it unlocks
    answered by SQLite tables built from `setup`."""
    approval = _ROLLBACK_SAFE[(table, name)]
    reads = {approval.precondition, *(check.sql for check in V2_STATE[table])}
    reads |= {f"{check.named} LIMIT {NAMED_LIMIT}" for check in V2_STATE[table]}
    db = sqlite3.connect(":memory:")
    db.execute("ATTACH DATABASE ':memory:' AS datasets")
    db.execute("ATTACH DATABASE ':memory:' AS presentation")
    db.executescript(setup)

    def answer(sql, _params):
        if sql in reads:
            # SQLite cannot run this one, whose rows each have a block. Postgres runs it in
            # `test_verify_compatible_live`.
            sql = sql.replace(REVOKED_BEHIND_API, "SELECT dataset_id FROM datasets.dataset_block")
            conn.fetchall_result = db.execute(sql).fetchall()

    conn = RecordingConnection(
        fetchall_result=[_row(_BASE, 0), _row(name, 1, approval.digest)], on_execute=answer
    )
    try:
        return _codes(
            verify_compatible(
                connect=lambda: cast(DBAPIConnection, conn),
                other={_BASE: _HASH},
                migrations_dir=tmp_path,
                bookkeeping_table=table,
            )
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
    expected = [("precondition_rows", name)] if refused else []
    assert _rollback_across(tmp_path, name, _OPERATION + setup) == expected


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
    expected = [("precondition_rows", name)] if refused else []
    assert _rollback_across(tmp_path, name, _OPERATION + setup) == expected


@pytest.mark.parametrize(
    "name", ["1011_v2_pinned_version_map.sql", "1016_v2_id_map_pinned_move.sql"]
)
@pytest.mark.parametrize("rows", [0, 1])
def test_rollback_across_pinned_redirect_moves_needs_an_empty_map(tmp_path, name, rows):
    setup = "CREATE TABLE datasets.pinned_version_map (old_dataset text, old_version text);"
    setup += "INSERT INTO datasets.pinned_version_map VALUES ('d', 'v');" * rows
    expected = [("precondition_rows", name)] if rows else []
    assert _rollback_across(tmp_path, name, setup) == expected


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
        "1024_v2_version_unmarked_facts.sql",
        "1025_v2_version_rows_digest.sql",
        "1028_reference_gate_pinned_map.sql",
        "1029_v2_dataset_block.sql",
        "1030_v2_head_scope.sql",
        "1031_capped_place_list.sql",
        "1033_v2_head_refused.sql",
        "1034_v2_version_data_built_at.sql",
        "1036_v2_dataset_block_content.sql",
        "1037_v2_version_description.sql",
        "1038_v2_takedown_indexes.sql",
        "1039_v2_version_facts_form.sql",
        "1040_v2_withheld_rows.sql",
        "1041_daily_count_call.sql",
        "1043_v2_version_rows_digest_required.sql",
        "1044_v2_takedown_search.sql",
    ],
)
def test_rollback_across_additive_migrations_is_approved_at_its_digest(tmp_path, name):
    # The state checks of 1029 and 1040 read these tables; nothing is blocked or withdrawn.
    setup = (
        "CREATE TABLE datasets.dataset_block (dataset_id text, version_id text, lifted_at text);"
        "CREATE TABLE datasets.withdrawal (version_id text);"
        "CREATE TABLE datasets.v2_version (id text, dataset_id text);"
        "CREATE TABLE datasets.v2_dataset (dataset_id text, latest_version text);"
        "CREATE TABLE datasets.version_revocation (subject_id text, content_version text, "
        "revoked_at text);"
        "CREATE TABLE datasets.withheld_rows (version_id text);"
    )
    assert _rollback_across(tmp_path, name, setup) == []


@pytest.mark.parametrize("withdrawn", [True, False])
def test_rollback_across_takedown_causes_waits_for_settlements_of_ended_withdrawals(
    tmp_path, withdrawn
):
    """The prior image replays a settlement with the withdrawal alone."""
    name = "1032_v2_takedown_cause.sql"
    setup = (
        "CREATE TABLE datasets.component_settlement (intent_key text, withdrawn_version text);"
        "CREATE TABLE datasets.withdrawal (version_id text);"
        "INSERT INTO datasets.component_settlement VALUES ('other', NULL), ('edit', 'cv');"
    )
    setup += "INSERT INTO datasets.withdrawal VALUES ('cv');" * withdrawn
    expected = [] if withdrawn else [("precondition_rows", name)]
    assert _rollback_across(tmp_path, name, setup) == expected


def test_identical_store_is_read_only(run_image):
    assert run_image([_BASE], [_row(_BASE, 0)]) == []


def test_an_image_with_a_file_the_store_never_applied_is_refused(run_image):
    assert run_image([_BASE, _DEV], [_row(_BASE, 0)]) == [("migration_unrecorded", _DEV)]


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
    assert _rollback_across(tmp_path, name, schema + live) == [("precondition_rows", name)]
    assert _rollback_across(tmp_path, name, schema + live + drained) == []


_PRESENTATION = """
CREATE TABLE presentation.v2_component (
    id TEXT, withdrawn_at TEXT, published INTEGER, owner_kind TEXT, owner TEXT
);
CREATE TABLE presentation.v2_component_map (comp_id TEXT, kind TEXT, authority TEXT);
CREATE TABLE presentation.component_write (state TEXT);
CREATE TABLE presentation.component_subject (
    state TEXT, owner_kind TEXT, owner TEXT, moved_to TEXT
);
CREATE TABLE presentation.component_withdrawal (component_id TEXT, released_at TEXT, withdrawn_by TEXT, cause TEXT);
INSERT INTO presentation.v2_component (id, withdrawn_at) VALUES ('mapped', NULL);
INSERT INTO presentation.v2_component_map VALUES ('mapped', 'component', 'v1');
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
            "INSERT INTO presentation.component_subject (state) VALUES ('deleted');",
        ),
        (
            "1002_v2_component_map.sql",
            "INSERT INTO presentation.v2_component (id, withdrawn_at) VALUES ('native', NULL);",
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
    refused = _rollback_across(tmp_path, name, _PRESENTATION + change, table=_PRESENTATION_TABLE)
    assert ("precondition_rows", name) in refused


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
        assert ("precondition_rows", name) in _rollback_across(
            tmp_path, name, refused, table=_PRESENTATION_TABLE
        )
        # An image that has 1005 and lacks 1006 reads citations itself.
        assert (
            _rollback_across(
                tmp_path, "1006_citation_kind_cite_flags.sql", refused, table=_PRESENTATION_TABLE
            )
            == []
        )


def test_only_a_released_legacy_slot_passes_the_withdrawal_precondition(tmp_path):
    state = (
        _PRESENTATION
        + "INSERT INTO presentation.v2_component (id, withdrawn_at) VALUES ('old','gone');"
    )
    check = "1003_component_withdrawal.sql"
    withdrawals = ("component_withdrawals_present", check)
    assert _rollback_across(tmp_path, check, state, table=_PRESENTATION_TABLE) == [
        ("precondition_rows", check)
    ]
    marker = "INSERT INTO presentation.component_withdrawal VALUES ('old','done','v1','legacy_slot_empty');"
    map_file = "1002_v2_component_map.sql"
    assert _rollback_across(tmp_path, map_file, state + marker, table=_PRESENTATION_TABLE) == []
    # The precondition passes; the withdrawal row itself refuses an image without 1003.
    assert _rollback_across(tmp_path, check, state + marker, table=_PRESENTATION_TABLE) == [
        withdrawals
    ]
    assert _rollback_across(
        tmp_path,
        check,
        state + marker.replace("legacy_slot_empty", "legacy_deleted"),
        table=_PRESENTATION_TABLE,
    ) == [("precondition_rows", check), withdrawals]


def test_a_completed_legacy_deletion_refuses_the_older_reader_by_its_withdrawal_row(tmp_path):
    state = _PRESENTATION + (
        "INSERT INTO presentation.component_withdrawal VALUES ('mapped','done','v1','legacy_deleted');"
    )
    # The precondition passes; the withdrawal row itself refuses an image without 1003.
    assert _rollback_across(
        tmp_path, "1003_component_withdrawal.sql", state, table=_PRESENTATION_TABLE
    ) == [("component_withdrawals_present", "1003_component_withdrawal.sql")]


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
