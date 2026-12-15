"""Both deploy jobs compare a rollback image with the order PostgreSQL recorded."""

from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from typing import cast

import pytest

from dfo_apis.stores.database.dbapi import DBAPIConnection
from dfo_apis.stores.database.migrate import (
    _ROLLBACK_SAFE,
    MigrationChecksumError,
    apply_pending,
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
        monkeypatch.setitem(_ROLLBACK_SAFE, (table, name), _HASH)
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
        (_MEMO, _DIGEST),
        (
            "1001_reference_gate_registry.sql",
            "83d1abbf28335b2f286bd0c2593adf9eac60c8fd66f0e32b3c1ef938cc6fae79",
        ),
        (
            "1002_v2_versions.sql",
            "0c163bf5be8cddee3e3561dfd68595b6edee451f340b89d116a1b0a4de99031e",
        ),
        ("1003_v2_jobs.sql", "e619632a6bcc7fa6f4951481f91f00f93efff4f398ce3433d4b9d2bd5ec07ad5"),
        (
            "1004_memo_definition.sql",
            "408c80c7d0ff46f6a0787cb996a26a9302ed93e82ece2bc9506640dae62ebf25",
        ),
        (
            "1005_v2_file_jobs.sql",
            "67937918f7572dfd56bf6f05e08b49e8c72a1c690db3ce0e8b9321d4de2e0e30",
        ),
        (
            "1006_daily_count.sql",
            "970649cfef990c268f47c53d08fb17be587bb789b97f1e2702e0d1608a72ca76",
        ),
    ],
)
def test_review_is_scoped_to_the_datasets_table(run_image, request, name, digest):
    history = [_row(_BASE, 0), _row(name, 1, digest)]
    if request.node.callspec.params["run_image"].startswith("datasets."):
        assert run_image([_BASE], history) == []
    else:
        with pytest.raises(MigrationChecksumError, match=name):
            run_image([_BASE], history)


def test_identical_store_is_read_only(run_image):
    assert run_image([_BASE], [_row(_BASE, 0)]) == []


def test_rollback_never_applies_pending_migrations(run_image):
    with pytest.raises(MigrationChecksumError, match=_DEV):
        run_image([_BASE, _DEV], [_row(_BASE, 0)])
