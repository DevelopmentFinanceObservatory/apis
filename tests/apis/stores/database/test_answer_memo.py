"""Bound the synchronous Datasets adapter independently of the Postgres timeout."""

import asyncio
import threading
import time
from contextlib import aclosing
from typing import cast

import pytest

from dfo_apis.stores.database import answer_memo
from dfo_apis.stores.database.dbapi import DBAPIConnection
from dfo_apis.stores.database.errors import DatasetStoreConfigError, DatasetStoreConnectionError
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_data_tools.platform.runtime.request_deadline import request_deadline
from tests.apis.stores.database.conftest import RecordingConnection


def test_unconfigured_store_does_not_block_startup(monkeypatch):
    # The worker raises the configuration error; 0.1 s could end before the thread starts.
    monkeypatch.setattr(answer_memo, "_REQUEST_SECONDS", 1.0)
    monkeypatch.delenv("DATASET_STORE_RUNTIME_DB_USER", raising=False)

    async def run():
        async with aclosing(answer_memo.AnswerMemo()) as memo:
            with pytest.raises(DatasetStoreConfigError):
                await memo.get(("key",))

    asyncio.run(run())


def test_an_answer_is_stored_after_the_request_that_started_it_has_ended(monkeypatch):
    """The store cuts a borrow by the bound request deadline. The memo lifts that."""
    conn = RecordingConnection(description=("locked",), fetchall_result=[(True,)])
    pool = ConnectionPool(connect=lambda: cast(DBAPIConnection, conn), size=1)
    monkeypatch.setattr(answer_memo, "_REQUEST_SECONDS", 5.0)
    monkeypatch.setattr(answer_memo, "shared_pool", lambda: pool)
    monkeypatch.setattr(answer_memo, "close_shared_pool", pool.close_all)

    async def run():
        async with aclosing(answer_memo.AnswerMemo()) as memo:
            with request_deadline(time.monotonic() - 1):
                await memo.put("key", b"value", question="q", datasets=())

    asyncio.run(run())
    assert conn.commits == 1


def test_late_dials_cannot_write_or_starve_the_shared_pool(monkeypatch):
    # The budget outlasts a worker thread's start on a loaded runner, so the dial is under
    # way when the put times out; at 0.1 s the put could end before the dial began.
    monkeypatch.setattr(answer_memo, "_REQUEST_SECONDS", 1.0)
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


@pytest.mark.parametrize("reason", ["dial", "purge", "operation", "socket", "rollback"])
def test_only_transport_or_rollback_failure_discards_the_connection(monkeypatch, reason):
    now = 0.0
    monkeypatch.setattr(answer_memo, "monotonic", lambda: now)
    opened = []

    def connect():
        nonlocal now
        if reason == "dial":
            now = 2.0
        conn = RecordingConnection(description=("locked",), fetchall_result=[(reason != "purge",)])
        if reason == "rollback":

            def bad_rollback():
                raise OSError("rollback failed")

            monkeypatch.setattr(conn, "rollback", bad_rollback)
        opened.append(conn)
        return conn

    def operation(tx):
        nonlocal now
        if reason in ("dial", "purge"):
            pytest.fail("operation ran past the deadline or under a purge")
        if reason == "socket":
            raise TimeoutError("socket read")
        tx.execute("INSERT INTO sample VALUES (1)")
        now = 2.0

    pool = ConnectionPool(connect=connect, size=1)
    monkeypatch.setattr(answer_memo, "shared_pool", lambda: pool)
    monkeypatch.setattr(answer_memo, "close_shared_pool", pool.close_all)

    async def run():
        async with aclosing(answer_memo.AnswerMemo()) as memo:
            error = DatasetStoreConnectionError if reason == "rollback" else TimeoutError
            with pytest.raises(error):
                memo._transaction(operation, deadline=1.0)
            first = opened[0]
            assert first.commits == 0
            if reason != "rollback":
                assert first.rollbacks == 1
            broken = reason in ("socket", "rollback")
            assert first.closed is broken
            with pool.borrow(timeout=0) as next_conn:
                assert (next_conn is first) is (not broken)

    asyncio.run(run())


@pytest.mark.parametrize("stage", ["in_budget", "purge_lock", "insert"])
def test_publication_spends_one_budget_on_purge_lock_and_write(monkeypatch, stage):
    from dfo_apis.search.runtime import durable_memo

    now = 0.0
    monkeypatch.setattr(durable_memo, "monotonic", lambda: now)
    monkeypatch.setattr(answer_memo, "monotonic", lambda: now)
    monkeypatch.setattr(answer_memo, "_REQUEST_SECONDS", 1.0)

    def execute(sql, params):
        nonlocal now
        if "pg_try_advisory" in sql:
            conn.description = [("locked",)]
            now = 1.01 if stage == "purge_lock" else 0.6
        elif "INSERT" in sql and now < 1:
            now = 1.01 if stage == "insert" else 0.99

    conn = RecordingConnection(fetchall_result=[(True,)], on_execute=execute)
    pool = ConnectionPool(connect=lambda: cast(DBAPIConnection, conn), size=1)
    monkeypatch.setattr(answer_memo, "shared_pool", lambda: pool)
    monkeypatch.setattr(answer_memo, "close_shared_pool", pool.close_all)

    async def run():
        nonlocal now
        async with aclosing(answer_memo.AnswerMemo()) as store:
            memo = durable_memo.Memo(store, timeout=1.0)
            request = durable_memo.MemoRequest(memo, {}, "query", "2026-01-01")
            await request.publish(b"{}")
            assert conn.commits == (1 if stage == "in_budget" else 0)
            assert conn.rollbacks == memo.failures == (0 if stage == "in_budget" else 1)
            assert any("INSERT" in sql for sql, _ in conn.executed) is (stage != "purge_lock")
            # A later operation in the caller's task inherits no spent publication budget.
            now = 2.0
            await store.put("other", b"answer", question="other", datasets=())

    asyncio.run(run())


@pytest.mark.parametrize("stage", ["dial", "insert"])
def test_cancelled_waiter_stops_worker_before_commit(monkeypatch, stage):
    entered = threading.Event()
    release = threading.Event()
    monkeypatch.setattr(answer_memo, "_REQUEST_SECONDS", 30.0)

    def pause():
        entered.set()
        assert release.wait(5)

    def execute(sql, params):
        if stage == "insert" and "INSERT" in sql:
            pause()

    conn = RecordingConnection(
        description=("locked",), fetchall_result=[(True,)], on_execute=execute
    )

    def connect():
        if stage == "dial":
            pause()
        return conn

    pool = ConnectionPool(connect=connect, size=1)
    monkeypatch.setattr(answer_memo, "shared_pool", lambda: pool)
    monkeypatch.setattr(answer_memo, "close_shared_pool", pool.close_all)

    async def run():
        async with aclosing(answer_memo.AnswerMemo()) as memo:
            task = asyncio.create_task(memo.put("key", b"value", question="q", datasets=()))
            try:
                assert await asyncio.to_thread(entered.wait, 5)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            finally:
                release.set()

    asyncio.run(run())
    assert conn.commits == 0
    assert conn.rollbacks == 1
    if stage == "dial":
        assert not conn.executed


def test_commit_guard_runs_inside_the_rollback_boundary(monkeypatch):
    from dfo_apis.stores.database.store import LiveDatasetStore

    conn = RecordingConnection()
    pool = ConnectionPool(connect=lambda: cast(DBAPIConnection, conn), size=1)
    store = LiveDatasetStore(connections=pool)
    now = 0.0
    monkeypatch.setattr(answer_memo, "monotonic", lambda: now)

    def guard():
        answer_memo._check_budget(1.0)

    try:
        with (
            pytest.raises(answer_memo._MemoUnavailable),
            store.transaction(commit_guard=guard) as tx,
        ):
            tx.execute("INSERT INTO sample VALUES (1)")
            now = 1.0
        assert conn.rollbacks == 1
        assert conn.commits == 0
        with pool.borrow(timeout=0) as next_conn:
            assert next_conn is conn
    finally:
        pool.close_all()
