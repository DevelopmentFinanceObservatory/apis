"""Bound the synchronous Datasets adapter independently of the Postgres timeout."""

import asyncio
import threading
from contextlib import aclosing

import pytest

from dfo_apis.stores.database import answer_memo
from dfo_apis.stores.database.errors import DatasetStoreConfigError
from dfo_apis.stores.database.pool import ConnectionPool
from tests.apis.stores.database.conftest import RecordingConnection


def test_unconfigured_store_does_not_block_startup(monkeypatch):
    monkeypatch.delenv("DATASET_STORE_RUNTIME_DB_USER", raising=False)

    async def run():
        async with aclosing(answer_memo.AnswerMemo()) as memo:
            with pytest.raises(DatasetStoreConfigError):
                await memo.get(("key",))

    asyncio.run(run())


def test_late_dials_cannot_write_or_starve_the_shared_pool(monkeypatch):
    release = threading.Event()
    entered = threading.Event()
    closed = []
    conn = RecordingConnection()

    def connect():
        entered.set()
        assert release.wait(5)
        return conn

    pool = ConnectionPool(connect=connect, size=1)
    monkeypatch.setattr(answer_memo, "shared_pool", lambda: pool)
    monkeypatch.setattr(answer_memo, "close_shared_pool", lambda: closed.append(True))

    async def run():
        async with aclosing(answer_memo.AnswerMemo()) as memo:
            try:
                with pytest.raises(TimeoutError):
                    await memo.put("key", b"value", question="q", datasets=())
                assert entered.is_set()
            finally:
                release.set()

    asyncio.run(run())
    assert conn.rollbacks == 1
    assert closed == [True]
    assert not any("INSERT" in sql for sql, _ in conn.executed)
    with pool.borrow(timeout=0):
        pass
    pool.close_all()
