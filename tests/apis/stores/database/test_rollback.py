"""Both deploy jobs compare a rollback image with the order PostgreSQL recorded."""

from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from typing import cast

import pytest

from dfo_apis.stores.database.dbapi import DBAPIConnection
from dfo_apis.stores.database.migrate import MigrationChecksumError, apply_pending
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
def run_image(request, tmp_path: Path):
    table = request.param
    schema = table.split(".")[0]

    def run(image, history):
        for name in image:
            (tmp_path / name).write_text(_SQL)
        conn = RecordingConnection(fetchall_result=history)
        try:
            return apply_pending(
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
