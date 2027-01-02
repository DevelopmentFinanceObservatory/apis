"""Transactional SQL adapter for Postgres.

Queries use `%s`, and a bare `%` in parameterised SQL raises, so write `%%`. Schema-qualify every
table as `datasets.<table>`. A transaction waits no longer than the request deadline and raises
`DeadlinePassed`; a commit is cut only with `bound_io`. `deadline=None` lifts it, for work that must
finish after the answer times out, such as settling a charge or renewing a lease.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Generator, Mapping, Sequence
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


class Transaction(Protocol):
    def execute(self, sql: str, params: Sequence[object] = ()) -> None: ...

    def fetch_one(self, sql: str, params: Sequence[object] = ()) -> Mapping[str, object] | None:
        """Returns None for no row and raises `ValueError` for several."""
        ...

    def fetch_all(self, sql: str, params: Sequence[object] = ()) -> list[Mapping[str, object]]: ...


class DatasetStore(Protocol):
    def transaction(
        self, *, deadline: float | RequestDeadline | None = REQUEST_DEADLINE
    ) -> AbstractContextManager[Transaction]:
        """Commit on clean exit, roll back otherwise.

        One transaction per store per thread: nesting raises `DatasetStoreError`. Synchronous, so
        async callers use a worker thread.
        """
        ...

    @property
    def bounds(self) -> TransactionBounds: ...


class ConnectionSource(Protocol):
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
    def __init__(
        self, *, connections: ConnectionSource, borrow_timeout: float = BORROW_TIMEOUT_SECONDS
    ) -> None:
        self._connections = connections
        self._borrow_timeout = borrow_timeout
        self._local = threading.local()

    @property
    def bounds(self) -> TransactionBounds:
        return TransactionBounds(
            borrow=self._borrow_timeout, connect=self._connections.connect_timeout
        )

    @property
    def connections(self) -> ConnectionSource:
        """For a second store whose transaction runs beside this one's on the same thread."""
        return self._connections

    @contextmanager
    def transaction(
        self,
        *,
        deadline: float | RequestDeadline | None = REQUEST_DEADLINE,
        bound_io: bool = False,
    ) -> Generator[Transaction, None, None]:
        """Run a transaction on a pooled connection.

        `bound_io` cuts socket I/O at `deadline` too, commit included, so use it for reads only: a
        cut write may or may not be stored. Raises `PoolTimeoutError` or `DeadlinePassed`.
        """
        if getattr(self._local, "in_transaction", False):
            # Fail before a nested borrow deadlocks into an opaque pool timeout.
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
                except BaseException as exc:
                    # A failed rollback marks the connection broken, so the pool discards it.
                    try:
                        conn.rollback()
                    except Exception as rollback_exc:
                        raise DatasetStoreConnectionError(
                            f"rollback failed ({type(rollback_exc).__name__}) after "
                            f"{type(exc).__name__}; connection unusable"
                        ) from rollback_exc
                    raise
                else:
                    conn.commit()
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
    if time.monotonic() < deadline:
        return False
    return (
        isinstance(exc, PoolTimeoutError)
        or extract_sqlstate(exc) == _QUERY_CANCELED
        or (bound_io and store_is_unavailable(exc))
    )
