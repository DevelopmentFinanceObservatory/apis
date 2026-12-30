"""Transactional SQL adapter for Postgres, with `DatasetStore` and `Transaction` protocols.

Queries use pg8000's `%s` placeholders. Empty `params` sends SQL unchanged.
Parameterized queries scan `%` outside single-quoted literals. `%%` escapes a
per cent. A bare `%` raises `InterfaceError`.

Schema-qualify every dataset table as `datasets.<table>`.

`LiveDatasetStore.transaction` adds one to the call's `db_transactions` count
(`dfo_data_tools.platform.telemetry.timings.count`), so each request's timings line says how many
transactions, and so how many pool borrows, that request made.

A transaction ends its waits by the request deadline bound around it
(`request_deadline.bounded_deadline`), so a caller names none. A `deadline` it is given replaces the
request's, earlier or later, and `deadline=None` lifts it, for the work a request must finish once
its answer has timed out: settling a charge and renewing a lease. The deadline cuts the wait to
open a transaction. A commit is never cut, `bound_io` apart.

A transaction with a deadline waits for a pooled connection at most as long as the deadline
leaves, and one whose deadline has passed does not wait, so no borrow keeps the caller's worker
thread past its cut. Whatever wait the deadline ends, for a connection, a dial or a statement,
the transaction raises `DeadlinePassed`. The configured borrow timeout raises plain
`PoolTimeoutError`. With no deadline, a transaction waits that timeout.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from typing import Final, Literal, Protocol

from dfo_apis.stores.database.bounds import BORROW_TIMEOUT_SECONDS, TransactionBounds
from dfo_apis.stores.database.connection import bound_socket_io, store_is_unavailable
from dfo_apis.stores.database.dbapi import DBAPIConnection
from dfo_apis.stores.database.errors import (
    DatasetStoreConnectionError,
    DatasetStoreError,
    DeadlinePassed,
    PoolTimeoutError,
)
from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline
from dfo_data_tools.platform.telemetry.timings import count
from dfo_data_tools.platform.wire.store_errors import extract_sqlstate

_QUERY_CANCELED = "57014"

type RequestDeadline = Literal["request"]
REQUEST_DEADLINE: Final[RequestDeadline] = "request"
"""The deadline of a transaction whose caller names none: the one bound to the request, if any."""


class Transaction(Protocol):
    def execute(self, sql: str, params: Sequence[object] = ()) -> None:
        """Run DDL/DML. Use `fetch_one()` or `fetch_all()` for statements that return rows."""
        ...

    def fetch_one(self, sql: str, params: Sequence[object] = ()) -> Mapping[str, object] | None:
        """Return `None` for zero rows. Raise `ValueError` for multiple rows."""
        ...

    def fetch_all(self, sql: str, params: Sequence[object] = ()) -> list[Mapping[str, object]]:
        """Return column-name mappings in selected order, or an empty list."""
        ...


class DatasetStore(Protocol):
    def transaction(
        self, *, deadline: float | RequestDeadline | None = REQUEST_DEADLINE
    ) -> AbstractContextManager[Transaction]:
        """Commit on clean exit. Roll back and re-raise on failure.

        The bound request deadline, or the `time.monotonic` instant `deadline` in its place, cuts
        the wait for a connection to the time it leaves. `None` lifts it (module docstring).

        One transaction per store per thread. Nested calls raise
        `DatasetStoreError`. Other instances or threads may run concurrently.
        Transactions are synchronous. Async callers use a worker thread to
        avoid event-loop interleaving.
        """
        ...

    @property
    def bounds(self) -> TransactionBounds:
        """The bounds this store's transactions run under, as configured."""
        ...


class ConnectionSource(Protocol):
    """Connection-pool interface required by `LiveDatasetStore`. `connect_timeout` bounds a
    dial and each read or write on a connection."""

    connect_timeout: float

    def borrow(
        self, *, timeout: float | None = ..., deadline: float | None = ...
    ) -> AbstractContextManager[DBAPIConnection]: ...


class _LiveTransaction:
    def __init__(self, conn: DBAPIConnection) -> None:
        self._conn = conn

    def execute(self, sql: str, params: Sequence[object] = ()) -> None:
        cursor = self._conn.cursor()
        try:
            cursor.execute(sql, params)
        finally:
            cursor.close()

    def fetch_one(self, sql: str, params: Sequence[object] = ()) -> Mapping[str, object] | None:
        rows = self.fetch_all(sql, params)
        if not rows:
            return None
        if len(rows) > 1:
            raise ValueError(f"fetch_one got {len(rows)} rows for {sql!r}")
        return rows[0]

    def fetch_all(self, sql: str, params: Sequence[object] = ()) -> list[Mapping[str, object]]:
        cursor = self._conn.cursor()
        try:
            cursor.execute(sql, params)
            columns = [col[0] for col in cursor.description or []]
            return [dict(zip(columns, row, strict=True)) for row in cursor.fetchall()]
        finally:
            cursor.close()


class _BoundTransaction(_LiveTransaction):
    """A transaction whose every statement reads its socket under the time `deadline` leaves."""

    def __init__(self, conn: DBAPIConnection, deadline: float) -> None:
        super().__init__(conn)
        self._deadline = deadline

    def bound(self) -> None:
        left = self._deadline - time.monotonic()
        if left <= 0:
            raise DeadlinePassed("the deadline passed inside the transaction")
        bound_socket_io(self._conn, timeout=left)

    def execute(self, sql: str, params: Sequence[object] = ()) -> None:
        self.bound()
        super().execute(sql, params)

    def fetch_all(self, sql: str, params: Sequence[object] = ()) -> list[Mapping[str, object]]:
        self.bound()
        return super().fetch_all(sql, params)


class LiveDatasetStore:
    """`connections` implements `ConnectionSource`."""

    def __init__(
        self, *, connections: ConnectionSource, borrow_timeout: float = BORROW_TIMEOUT_SECONDS
    ) -> None:
        self._connections = connections
        self._borrow_timeout = borrow_timeout
        # The guard is per store and thread. Worker threads start with independent state.
        self._local = threading.local()

    @property
    def bounds(self) -> TransactionBounds:
        """The bounds this store's transactions run under, as configured."""
        return TransactionBounds(
            borrow=self._borrow_timeout, connect=self._connections.connect_timeout
        )

    @property
    def connections(self) -> ConnectionSource:
        """The pool this store borrows from, for a second store over it, whose transaction
        runs beside one of this store's on the same thread."""
        return self._connections

    @contextmanager
    def transaction(
        self,
        *,
        commit_guard: Callable[[], None] | None = None,
        deadline: float | RequestDeadline | None = REQUEST_DEADLINE,
        bound_io: bool = False,
    ) -> Generator[Transaction, None, None]:
        """Synchronous operation. Async callers run it in a worker thread. The borrow waits
        the configured timeout, cut to what the request deadline leaves, or `deadline`, a
        `time.monotonic` instant, when one is named (module docstring). With `bound_io`,
        `deadline` cuts the dial and each socket read and write too, the commit included. It is
        for reads: a write whose commit the deadline cuts may or may not have been stored.

        Raises:
            PoolTimeoutError: no connection freed up within the configured timeout.
            DeadlinePassed: `deadline` passed before a connection was ready, or ended a wait
                for one or for a statement.
        """
        if getattr(self._local, "in_transaction", False):
            # Fail before a nested borrow self-deadlocks into an opaque pool timeout.
            raise DatasetStoreError(
                "transaction() called on this store while a transaction is "
                "already open on this thread; run one transaction at a time "
                "per store and start the next unit of work after the first "
                "exits. Transactions are synchronous and must not span an "
                "await -- async callers run them in worker threads"
            )
        if isinstance(deadline, str):
            deadline = bounded_deadline(None)
        borrow_timeout = self._borrow_timeout
        if deadline is not None:
            left = deadline - time.monotonic()
            if left <= 0:
                raise DeadlinePassed("the deadline passed before the borrow")
            borrow_timeout = min(borrow_timeout, left)
        self._local.in_transaction = True
        count("db_transactions")
        try:
            with (
                self._connections.borrow(timeout=borrow_timeout, deadline=deadline)
                if bound_io
                else self._connections.borrow(timeout=borrow_timeout)
            ) as conn:
                try:
                    if bound_io and deadline is not None:
                        bounded = _BoundTransaction(conn, deadline)
                        yield bounded
                        bounded.bound()
                    else:
                        yield _LiveTransaction(conn)
                    if commit_guard is not None:
                        commit_guard()
                except BaseException as exc:
                    # Mark failed rollbacks as broken so the pool discards the connection.
                    try:
                        conn.rollback()
                    except Exception as rollback_exc:
                        raise DatasetStoreConnectionError(
                            f"rollback failed ({type(rollback_exc).__name__}) after "
                            f"{type(exc).__name__}; connection unusable"
                        ) from rollback_exc
                    raise
                else:
                    try:
                        conn.commit()
                    except Exception as exc:
                        if commit_guard is None:
                            raise
                        raise DatasetStoreConnectionError("commit outcome unknown") from exc
        except DeadlinePassed:
            raise
        except Exception as exc:
            # Outside the borrow, so the pool has judged the connection by the driver's error.
            if deadline is None or not _cut_at(deadline, exc, bound_io=bound_io):
                raise
            raise DeadlinePassed("the deadline ended a wait on the store") from exc
        finally:
            self._local.in_transaction = False


def _cut_at(deadline: float, exc: Exception, *, bound_io: bool) -> bool:
    """Whether `exc`, which a transaction given `deadline` raised, is a wait that the deadline
    ended: for a connection, for a statement the server cancelled, or with `bound_io` for any
    answer of the store, since each of its waits ends at the deadline."""
    if time.monotonic() < deadline:
        return False
    return (
        isinstance(exc, PoolTimeoutError)
        or extract_sqlstate(exc) == _QUERY_CANCELED
        or (bound_io and store_is_unavailable(exc))
    )
