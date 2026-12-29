"""Test `LiveDatasetStore` with a recording connection and `FakeDatasetStore` with SQLite."""

from __future__ import annotations

import threading
import time
from collections.abc import Generator
from contextlib import contextmanager
from types import SimpleNamespace

import pg8000.exceptions
import pytest

from dfo_apis.stores.database.bounds import TransactionBounds
from dfo_apis.stores.database.definition_rows import bound_statement
from dfo_apis.stores.database.errors import (
    DatasetStoreConnectionError,
    DatasetStoreError,
    DeadlinePassed,
    PoolTimeoutError,
)
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_data_tools.platform.runtime.request_deadline import request_deadline
from tests.apis.stores.database.conftest import (
    FakeDatasetStore,
    RecordingConnection,
    _to_sqlite_paramstyle,
)


class _RecordingConnectionSource:
    """Record each borrow timeout and yield `conn`."""

    connect_timeout = 30.0

    def __init__(self, conn: RecordingConnection) -> None:
        self._conn = conn
        self.borrow_timeouts: list[float | None] = []

    @contextmanager
    def borrow(self, *, timeout: float | None = 30.0) -> Generator[RecordingConnection, None, None]:
        self.borrow_timeouts.append(timeout)
        yield self._conn


# LiveDatasetStore with a recording connection.


def test_a_store_states_the_bounds_it_was_configured_with():
    source = _RecordingConnectionSource(RecordingConnection())
    source.connect_timeout = 7.0

    store = LiveDatasetStore(connections=source, borrow_timeout=5.0)

    assert store.bounds == TransactionBounds(borrow=5.0, connect=7.0)
    assert store.bounds.stall.total_seconds() == 19.0


def test_commit_once_on_clean_exit():
    conn = RecordingConnection()
    store = LiveDatasetStore(connections=_RecordingConnectionSource(conn))

    with store.transaction() as tx:
        tx.execute("INSERT INTO t VALUES (%s)", (1,))

    assert conn.commits == 1
    assert conn.rollbacks == 0


def test_rollback_once_and_propagate_on_exception():
    conn = RecordingConnection()
    store = LiveDatasetStore(connections=_RecordingConnectionSource(conn))

    with pytest.raises(ValueError, match="boom"), store.transaction() as tx:
        tx.execute("INSERT INTO t VALUES (%s)", (1,))
        raise ValueError("boom")

    assert conn.rollbacks == 1
    assert conn.commits == 0


def test_cursors_are_closed_on_clean_exit():
    conn = RecordingConnection()
    store = LiveDatasetStore(connections=_RecordingConnectionSource(conn))

    with store.transaction() as tx:
        tx.execute("INSERT INTO t VALUES (%s)", (1,))

    assert conn.cursors
    assert all(c.closed for c in conn.cursors)


def test_cursors_are_closed_on_rollback():
    conn = RecordingConnection()
    store = LiveDatasetStore(connections=_RecordingConnectionSource(conn))

    with pytest.raises(ValueError), store.transaction() as tx:
        tx.execute("INSERT INTO t VALUES (%s)", (1,))
        raise ValueError("boom")

    assert conn.cursors
    assert all(c.closed for c in conn.cursors)


def test_fetch_all_maps_description_names_onto_row_tuples():
    conn = RecordingConnection(
        fetchall_result=[(1, "a"), (2, "b")],
        description=["id", "name"],
    )
    store = LiveDatasetStore(connections=_RecordingConnectionSource(conn))

    with store.transaction() as tx:
        rows = tx.fetch_all("SELECT id, name FROM t")

    assert rows == [{"id": 1, "name": "a"}, {"id": 2, "name": "b"}]


def test_fetch_one_raises_on_more_than_one_row():
    conn = RecordingConnection(fetchall_result=[(1,), (2,)], description=["id"])
    store = LiveDatasetStore(connections=_RecordingConnectionSource(conn))

    with store.transaction() as tx, pytest.raises(ValueError, match="fetch_one got 2 rows"):
        tx.fetch_one("SELECT id FROM t")


def test_fetch_one_returns_none_on_zero_rows():
    conn = RecordingConnection(fetchall_result=[], description=["id"])
    store = LiveDatasetStore(connections=_RecordingConnectionSource(conn))

    with store.transaction() as tx:
        assert tx.fetch_one("SELECT id FROM t") is None


def test_borrow_is_called_with_the_configured_timeout():
    conn = RecordingConnection()
    source = _RecordingConnectionSource(conn)
    store = LiveDatasetStore(connections=source, borrow_timeout=12.5)

    with store.transaction() as tx:
        tx.execute("SELECT 1")

    assert source.borrow_timeouts == [12.5]


@pytest.mark.parametrize("left_s", [0.1, -1.0], ids=["leaves-0.1s", "passed"])
def test_a_borrow_from_an_exhausted_pool_ends_at_the_given_deadline(left_s):
    """With every connection borrowed, a transaction given a deadline stops waiting when the
    deadline leaves, well inside the store's 30 s borrow timeout, and one whose deadline has
    passed does not wait at all."""
    pool = ConnectionPool(connect=RecordingConnection, size=1)
    store = LiveDatasetStore(connections=pool, borrow_timeout=30.0)
    with pool.borrow():
        started = time.monotonic()
        with pytest.raises(DeadlinePassed), store.transaction(deadline=started + left_s):
            pass
        took = time.monotonic() - started
    assert took < max(left_s, 0) + 0.5


def test_a_transaction_ends_its_borrow_by_the_bound_request_deadline():
    conn = RecordingConnection()
    source = _RecordingConnectionSource(conn)
    store = LiveDatasetStore(connections=source, borrow_timeout=12.5)

    with request_deadline(time.monotonic() + 0.5), store.transaction() as tx:
        tx.execute("SELECT 1")
    with (
        pytest.raises(DeadlinePassed),
        request_deadline(time.monotonic() - 0.01),
        store.transaction(),
    ):
        pass

    [timeout] = source.borrow_timeouts
    assert timeout is not None and 0 < timeout <= 0.5
    assert conn.commits == 1


@pytest.mark.parametrize(
    ("after_s", "borrowed"), [(None, 12.5), (2.0, 2.0)], ids=["lifted", "later"]
)
def test_a_named_deadline_replaces_the_bound_request_deadline(after_s, borrowed):
    """A transaction that settles a charge or renews a lease borrows and commits after its
    request's deadline has passed."""
    conn = RecordingConnection()
    source = _RecordingConnectionSource(conn)
    store = LiveDatasetStore(connections=source, borrow_timeout=12.5)
    deadline = None if after_s is None else time.monotonic() + after_s

    with (
        request_deadline(time.monotonic() - 0.01),
        store.transaction(deadline=deadline) as tx,
    ):
        tx.execute("SELECT 1")

    assert source.borrow_timeouts == [pytest.approx(borrowed, abs=0.1)]
    assert conn.commits == 1


def test_a_request_deadline_that_passes_inside_a_transaction_does_not_cut_its_commit():
    conn = RecordingConnection()
    store = LiveDatasetStore(connections=_RecordingConnectionSource(conn))

    with request_deadline(time.monotonic() + 0.02), store.transaction() as tx:
        tx.execute("SELECT 1")
        time.sleep(0.03)

    assert conn.commits == 1


def test_a_bounded_transaction_gives_each_statement_the_time_left():
    """The commit too. A statement after the deadline is not sent."""
    bounds: list[float] = []
    conn = RecordingConnection()
    conn._usock = SimpleNamespace(settimeout=bounds.append)
    pool = ConnectionPool(connect=lambda timeout: conn, size=1)
    store = LiveDatasetStore(connections=pool)

    with store.transaction(deadline=time.monotonic() + 5.0, bound_io=True) as tx:
        tx.execute("SELECT 1")
        time.sleep(0.01)
        tx.execute("SELECT 2")
    # The borrow, two statements, the commit, then the pool's own bound.
    *used, kept = bounds
    assert (len(used), kept) == (4, pool.connect_timeout)
    assert used == sorted(used, reverse=True)
    assert used[2] <= 5.0 - 0.01

    sent = len(conn.executed)
    with (
        pytest.raises(DeadlinePassed),
        store.transaction(deadline=time.monotonic() + 0.02, bound_io=True) as tx,
    ):
        time.sleep(0.03)
        tx.execute("SELECT 3")
    assert len(conn.executed) == sent
    assert (conn.commits, conn.rollbacks) == (1, 1)


def test_the_borrow_timeout_of_an_exhausted_pool_is_not_the_deadline():
    pool = ConnectionPool(connect=RecordingConnection, size=1)
    store = LiveDatasetStore(connections=pool, borrow_timeout=0.02)
    with (
        pool.borrow(),
        pytest.raises(PoolTimeoutError) as raised,
        store.transaction(deadline=time.monotonic() + 30),
    ):
        pass
    assert not isinstance(raised.value, DeadlinePassed)


_CANCELLED = pg8000.exceptions.DatabaseError({"C": "57014"})
_REFUSED = pg8000.exceptions.DatabaseError({"C": "23505"})
_SOCKET_CUT = pg8000.exceptions.InterfaceError("network error")


@pytest.mark.parametrize(
    ("fault", "left_s", "bound_io", "raised", "kept"),
    [
        (_CANCELLED, 0.02, False, DeadlinePassed, True),
        (_CANCELLED, 30.0, False, type(_CANCELLED), True),
        (_REFUSED, 0.02, True, type(_REFUSED), True),
        (_SOCKET_CUT, 0.02, True, DeadlinePassed, False),
        (_SOCKET_CUT, 0.02, False, type(_SOCKET_CUT), False),
    ],
    ids=["cancelled", "cancelled-early", "refused", "socket-cut", "connection-lost"],
)
def test_a_statement_the_deadline_ends_raises_deadline_passed(
    fault, left_s, bound_io, raised, kept
):
    """A fault the deadline did not cause stays as the driver raised it. The pool keeps a
    connection whose statement the server cancelled, and closes one it lost."""

    def fail(*_: object) -> None:
        if left_s < 1:
            time.sleep(left_s + 0.01)
        raise fault

    conn = RecordingConnection(on_execute=fail)
    conn._usock = SimpleNamespace(settimeout=lambda _: None)
    pool = ConnectionPool(connect=lambda timeout=None: conn, size=1)
    store = LiveDatasetStore(connections=pool)

    with (
        pytest.raises(raised),
        store.transaction(deadline=time.monotonic() + left_s, bound_io=bound_io) as tx,
    ):
        tx.execute("SELECT 1")
    assert conn.rollbacks == 1
    assert conn.closed is not kept


def test_a_dial_the_deadline_ends_raises_deadline_passed():
    def dial(*, timeout: float) -> RecordingConnection:
        time.sleep(timeout)
        raise DatasetStoreConnectionError("no answer")

    store = LiveDatasetStore(connections=ConnectionPool(connect=dial, size=1))
    with (
        pytest.raises(DeadlinePassed),
        store.transaction(deadline=time.monotonic() + 0.02, bound_io=True),
    ):
        pass


def test_a_bound_statement_is_not_cancelled_before_its_deadline(monkeypatch):
    monkeypatch.setattr(time, "monotonic", lambda: 100.0)
    conn = RecordingConnection()
    with LiveDatasetStore(connections=_RecordingConnectionSource(conn)).transaction() as tx:
        bound_statement(tx, 100.0105)
    [(_, params)] = conn.executed
    assert params == ("11ms",)


def test_a_given_deadline_cuts_the_borrow_timeout_to_what_it_leaves():
    conn = RecordingConnection()
    source = _RecordingConnectionSource(conn)
    store = LiveDatasetStore(connections=source, borrow_timeout=12.5)

    with store.transaction(deadline=time.monotonic() + 2.0) as tx:
        tx.execute("SELECT 1")

    [timeout] = source.borrow_timeouts
    assert timeout is not None
    assert 1.0 < timeout <= 2.0


def test_failed_rollback_raises_connection_error_chaining_the_original():
    class _RollbackFailsConnection(RecordingConnection):
        def rollback(self) -> None:
            super().rollback()
            raise RuntimeError("dead socket during rollback")

    conn = _RollbackFailsConnection()
    store = LiveDatasetStore(connections=_RecordingConnectionSource(conn))

    with pytest.raises(DatasetStoreConnectionError) as excinfo, store.transaction() as tx:
        tx.execute("INSERT INTO t VALUES (%s)", (1,))
        raise ValueError("boom")

    assert conn.rollbacks == 1
    rollback_exc = excinfo.value.__cause__
    assert isinstance(rollback_exc, RuntimeError)
    assert str(rollback_exc) == "dead socket during rollback"
    original_exc = rollback_exc.__context__
    assert isinstance(original_exc, ValueError)
    assert str(original_exc) == "boom"


def test_failed_rollback_gets_the_connection_discarded_by_a_real_pool():
    """Confirm a real pool discards a connection whose rollback fails."""

    class _RollbackFailsConnection(RecordingConnection):
        def rollback(self) -> None:
            super().rollback()
            raise RuntimeError("dead socket during rollback")

    poisoned = _RollbackFailsConnection()
    fresh = RecordingConnection()
    remaining = [poisoned, fresh]

    def factory():
        return remaining.pop(0)

    pool = ConnectionPool(connect=factory, size=1)
    store = LiveDatasetStore(connections=pool)

    with pytest.raises(DatasetStoreConnectionError), store.transaction() as tx:
        tx.execute("INSERT INTO t VALUES (%s)", (1,))
        raise ValueError("boom")

    assert poisoned.closed

    with pool.borrow() as conn:
        assert conn is fresh


def test_nested_transaction_raises_immediately_without_a_second_borrow():
    conn = RecordingConnection()
    source = _RecordingConnectionSource(conn)
    store = LiveDatasetStore(connections=source, borrow_timeout=5.0)

    start = time.monotonic()
    with store.transaction() as tx:
        tx.execute("SELECT 1")
        with (
            pytest.raises(DatasetStoreError, match="one transaction at a time"),
            store.transaction(),
        ):
            pass
    elapsed = time.monotonic() - start

    # Nested transactions fail before borrowing instead of waiting for the 5 s timeout.
    assert source.borrow_timeouts == [5.0]
    assert elapsed < 1.0


def test_nested_transaction_error_points_the_caller_at_the_no_await_contract():
    conn = RecordingConnection()
    store = LiveDatasetStore(connections=_RecordingConnectionSource(conn))

    with (
        store.transaction(),
        pytest.raises(DatasetStoreError, match="synchronous and must not span an await"),
        store.transaction(),
    ):
        pass


def test_sequential_transactions_on_the_same_store_each_succeed():
    conn = RecordingConnection()
    store = LiveDatasetStore(connections=_RecordingConnectionSource(conn))

    with store.transaction() as tx:
        tx.execute("INSERT INTO t VALUES (%s)", (1,))
    with store.transaction() as tx:
        tx.execute("INSERT INTO t VALUES (%s)", (2,))

    assert conn.commits == 2
    assert conn.rollbacks == 0


def test_transaction_works_again_after_a_previous_one_raised():
    conn = RecordingConnection()
    store = LiveDatasetStore(connections=_RecordingConnectionSource(conn))

    with pytest.raises(ValueError, match="boom"), store.transaction() as tx:
        tx.execute("INSERT INTO t VALUES (%s)", (1,))
        raise ValueError("boom")

    with store.transaction() as tx:
        tx.execute("INSERT INTO t VALUES (%s)", (2,))

    assert conn.commits == 1
    assert conn.rollbacks == 1


def test_two_threads_can_each_hold_a_transaction_concurrently():
    ready = threading.Barrier(2)
    results: dict[str, RecordingConnection] = {}
    errors: list[BaseException] = []

    def worker(name: str) -> None:
        try:
            conn = RecordingConnection()
            store = LiveDatasetStore(connections=_RecordingConnectionSource(conn))
            with store.transaction() as tx:
                # A transaction guard leaking across threads would deadlock here.
                ready.wait(timeout=5)
                tx.execute("SELECT 1")
            results[name] = conn
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(name,)) for name in ("a", "b")]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5)

    assert not errors
    assert results["a"].commits == 1
    assert results["b"].commits == 1


def test_a_transaction_on_a_second_independent_store_works_inside_the_first():
    conn_a = RecordingConnection()
    conn_b = RecordingConnection()
    store_a = LiveDatasetStore(connections=_RecordingConnectionSource(conn_a))
    store_b = LiveDatasetStore(connections=_RecordingConnectionSource(conn_b))

    with store_a.transaction() as tx_a:
        tx_a.execute("SELECT 1")
        with store_b.transaction() as tx_b:
            tx_b.execute("SELECT 1")

    assert conn_a.commits == 1
    assert conn_b.commits == 1


def test_a_thread_spawned_inside_an_open_transaction_runs_its_own_transaction_on_the_same_store():
    conn = RecordingConnection()
    store = LiveDatasetStore(connections=_RecordingConnectionSource(conn))
    child_error: list[BaseException] = []

    def child() -> None:
        try:
            with store.transaction() as tx:
                tx.execute("SELECT 1")
        except BaseException as exc:
            child_error.append(exc)

    with store.transaction() as tx:
        tx.execute("SELECT 1")
        # A new thread has a fresh `threading.local`, so it can transact on this store.
        t = threading.Thread(target=child)
        t.start()
        t.join(timeout=5)

    assert not child_error
    assert conn.commits == 2


# SQLite-backed FakeDatasetStore.


def test_fake_read_your_own_write_across_transactions():
    store = FakeDatasetStore()

    with store.transaction() as tx:
        tx.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v TEXT)")
        tx.execute("INSERT INTO t (id, v) VALUES (%s, %s)", (1, "first"))

    with store.transaction() as tx:
        row = tx.fetch_one("SELECT v FROM t WHERE id = %s", (1,))

    assert row == {"v": "first"}
    store.close()


def test_fake_rollback_on_exception_leaves_no_row():
    store = FakeDatasetStore()

    with store.transaction() as tx:
        tx.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v TEXT)")

    with pytest.raises(ValueError), store.transaction() as tx:
        tx.execute("INSERT INTO t (id, v) VALUES (%s, %s)", (1, "first"))
        raise ValueError("boom")

    with store.transaction() as tx:
        assert tx.fetch_all("SELECT * FROM t") == []
    store.close()


def test_fake_upsert_idiom_leaves_exactly_one_row_with_the_latest_value():
    store = FakeDatasetStore()

    with store.transaction() as tx:
        tx.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v TEXT)")

    upsert = "INSERT INTO t (id, v) VALUES (%s, %s) ON CONFLICT (id) DO UPDATE SET v = excluded.v"
    with store.transaction() as tx:
        tx.execute(upsert, (1, "first"))
    with store.transaction() as tx:
        tx.execute(upsert, (1, "second"))

    with store.transaction() as tx:
        rows = tx.fetch_all("SELECT id, v FROM t")

    assert rows == [{"id": 1, "v": "second"}]
    store.close()


def test_fake_fetch_one_and_fetch_all_zero_and_multi_row_behaviour():
    store = FakeDatasetStore()

    with store.transaction() as tx:
        tx.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v TEXT)")
        assert tx.fetch_one("SELECT v FROM t WHERE id = %s", (1,)) is None
        assert tx.fetch_all("SELECT v FROM t") == []
        tx.execute("INSERT INTO t (id, v) VALUES (1, 'a')")
        tx.execute("INSERT INTO t (id, v) VALUES (2, 'b')")
        with pytest.raises(ValueError, match="fetch_one got 2 rows"):
            tx.fetch_one("SELECT v FROM t")

    store.close()


# Paramstyle translation.


def test_paramstyle_translator_s_becomes_positional_placeholder():
    assert _to_sqlite_paramstyle("SELECT %s FROM t") == "SELECT ? FROM t"


def test_paramstyle_translator_double_percent_unescapes_to_literal_percent():
    assert _to_sqlite_paramstyle("SELECT 1 WHERE 2 %% 2 = %s") == "SELECT 1 WHERE 2 % 2 = ?"


def test_paramstyle_translator_quoted_percent_passes_through_verbatim():
    assert (
        _to_sqlite_paramstyle("SELECT * FROM t WHERE a LIKE 'a%' AND id = %s")
        == "SELECT * FROM t WHERE a LIKE 'a%' AND id = ?"
    )


def test_paramstyle_translator_quoted_literal_with_escaped_quote_is_untouched():
    assert _to_sqlite_paramstyle("SELECT 'it''s 100%s' FROM t") == "SELECT 'it''s 100%s' FROM t"


def test_paramstyle_translator_unquoted_bare_percent_raises_with_pg8000s_message():
    with pytest.raises(ValueError, match=r"Only %s and %% are supported in the query\."):
        _to_sqlite_paramstyle("SELECT 100 % 3 FROM t")
