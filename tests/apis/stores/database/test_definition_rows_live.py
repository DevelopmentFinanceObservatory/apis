"""Definition rows in `datasets.memo` against a migrated Postgres clone: the write, its
renewal, and the memo cleanup that leaves them alone."""

import asyncio
import os
from contextlib import aclosing
from datetime import timedelta

import pytest

from dfo_apis.stores.database.answer_memo import AnswerMemo, delete_expired_memos, purge
from dfo_apis.stores.database.definition_rows import (
    DefinitionRow,
    DefinitionRows,
    read_definition_row,
    write_definition_rows,
)
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    connect_live,
    connect_live_as,
    live_database,  # noqa: F401 (fixture)
    live_params,
)

pytestmark = [
    pytest.mark.live,
    pytest.mark.usefixtures("live_database"),
    pytest.mark.skipif(not SERVER_DSN, reason="set DFO_DATASET_STORE_LIVE_DSN to run live tests"),
]

_FIRST = "spec_" + "a" * 32
_SECOND = "spec_" + "b" * 32
_DEFINITION = {"identity_version": 2, "shape": {"variable": "X"}, "window": {"kind": "all"}}


@pytest.fixture
def store(monkeypatch):
    role = os.environ.get("DATASET_STORE_RUNTIME_DB_USER")
    for key, value in live_params().items():
        monkeypatch.setenv(key.replace("MIGRATOR", "RUNTIME"), value)
    monkeypatch.delenv("DATASET_STORE_INSTANCE_CONNECTION_NAME", raising=False)
    pool = ConnectionPool(connect=connect_live_as(role) if role else connect_live, size=1)
    try:
        yield LiveDatasetStore(connections=pool)
    finally:
        pool.close_all()


def _rows(store: LiveDatasetStore) -> list[dict]:
    with store.transaction() as tx:
        return tx.fetch_all(
            "SELECT key_hash, kind, question_hash, datasets, expires_at - created_at AS ttl "
            "FROM datasets.memo WHERE kind = 'definition' ORDER BY key_hash"
        )


def test_one_row_per_dataset_keeps_its_definition_and_renews_daily(store):
    rows = {
        _FIRST: DefinitionRow(identity_version=2, definition=_DEFINITION),
        _SECOND: DefinitionRow(identity_version="spec1", definition={"identity_version": "spec1"}),
    }

    async def write() -> None:
        async with aclosing(DefinitionRows()) as writer:
            await writer.write(rows)
            await writer.write(rows)

    asyncio.run(write())

    stored = _rows(store)
    assert [row["key_hash"] for row in stored] == [_FIRST, _SECOND]
    assert all(row["question_hash"] is None and row["datasets"] == [] for row in stored)
    assert {row["ttl"] for row in stored} == {timedelta(days=365)}
    with store.transaction() as tx:
        assert read_definition_row(tx, _FIRST) == rows[_FIRST]
        assert read_definition_row(tx, "spec_" + "c" * 32) is None
        # A row a day or more from renewal moves to 12 months on, and keeps its payload.
        tx.execute(
            "UPDATE datasets.memo SET expires_at = now() + interval '30 days' WHERE key_hash = %s",
            (_FIRST,),
        )
        write_definition_rows(
            tx, {_FIRST: DefinitionRow(identity_version=2, definition={"other": True})}
        )
        assert read_definition_row(tx, _FIRST) == rows[_FIRST]
        renewed = tx.fetch_one(
            "SELECT expires_at > now() + interval '364 days' AS renewed FROM datasets.memo "
            "WHERE key_hash = %s",
            (_FIRST,),
        )
    assert renewed == {"renewed": True}


def test_purge_and_ageing_leave_definition_rows(store):
    async def write() -> None:
        async with aclosing(AnswerMemo()) as memo:
            await memo.put("d" * 64, b"answer", question="aid to Kenya", datasets=(_FIRST,))
        async with aclosing(DefinitionRows()) as writer:
            await writer.write({_FIRST: DefinitionRow(identity_version=2, definition=_DEFINITION)})

    asyncio.run(write())
    with store.transaction() as tx:
        tx.execute("UPDATE datasets.memo SET expires_at = now() - interval '1 second'")

    assert purge(store, question=None, dataset=_FIRST) == 1
    assert purge(store, question="aid to Kenya", dataset=None) == 0
    assert delete_expired_memos(store) == 0
    assert [row["key_hash"] for row in _rows(store)] == [_FIRST]
