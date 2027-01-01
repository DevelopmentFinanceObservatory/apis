"""Lazy, bounded DB-API pool with connection checks for Cloud Run freeze and thaw.

Every service on the Postgres instance shares one budget: the sum of pool size times max instances,
plus a reserve, must stay within `max_connections`. Raising a pool size or an instance cap in
`infra` moves `max_connections` with it.
"""

from __future__ import annotations

import queue
import threading
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager, suppress

from dfo_apis.stores.database.bounds import CONNECT_TIMEOUT_SECONDS
from dfo_apis.stores.database.connection import bound_socket_io, default_is_broken
from dfo_apis.stores.database.dbapi import DBAPIConnection
from dfo_apis.stores.database.errors import DeadlinePassed, PoolTimeoutError
from dfo_data_tools.platform.telemetry.timings import phase


class ConnectionPool:
    """Connect lazily, with at most `size` idle or borrowed connections. `is_broken` decides which
    exceptions discard one.
    """

    def __init__(
        self,
        *,
        connect: Callable[..., DBAPIConnection],
        size: int,
        is_broken: Callable[[BaseException], bool] = default_is_broken,
        max_idle_seconds: float = 300.0,
        validate_after_idle_seconds: float = 60.0,
        connect_timeout: float = CONNECT_TIMEOUT_SECONDS,
    ) -> None:
        if size < 1:
            raise ValueError(f"size must be >= 1; got {size!r}")
        self._connect = connect
        self.connect_timeout = connect_timeout
        self._is_broken = is_broken
        self._size = size
        self._max_idle_seconds = max_idle_seconds
        self._validate_after_idle_seconds = validate_after_idle_seconds
        self._idle: queue.LifoQueue[tuple[DBAPIConnection, float]] = queue.LifoQueue(maxsize=size)
        self._semaphore = threading.Semaphore(size)

    @contextmanager
    def borrow(
        self, *, timeout: float | None = 30.0, deadline: float | None = None
    ) -> Generator[DBAPIConnection, None, None]:
        """`timeout` bounds the slot wait, `deadline` (`time.monotonic`) the dial and query I/O.

        Raises `PoolTimeoutError` or `DeadlinePassed`.
        """
        with phase("db_pool_wait"):
            acquired = self._semaphore.acquire(timeout=timeout)
        if not acquired:
            raise PoolTimeoutError(
                f"no connection freed up within {timeout}s (pool size {self._size})"
            )
        try:
            # Release the slot if connection creation fails.
            conn = self._take_or_create(deadline)
        except BaseException:
            self._semaphore.release()
            raise

        broken = False
        try:
            if deadline is not None:
                bound_socket_io(conn, timeout=self._left(deadline))
            yield conn
        except BaseException as exc:
            try:
                broken = self._is_broken(exc)
            except Exception:
                # Discard the connection if its classifier fails.
                broken = True
            raise
        finally:
            if deadline is not None and not broken:
                try:
                    bound_socket_io(conn, timeout=self.connect_timeout)
                except Exception:
                    broken = True
            if broken:
                self._close_quietly(conn)
            else:
                self._idle.put_nowait((conn, time.monotonic()))
            self._semaphore.release()

    def close_all(self) -> None:
        """Borrowed connections close on return. Safe to repeat."""
        while True:
            try:
                conn, _ = self._idle.get_nowait()
            except queue.Empty:
                break
            self._close_quietly(conn)

    def _left(self, deadline: float) -> float:
        left = deadline - time.monotonic()
        if left <= 0:
            raise DeadlinePassed("the deadline passed before the connection was ready")
        return min(left, self.connect_timeout)

    def _take_or_create(self, deadline: float | None) -> DBAPIConnection:
        while True:
            if deadline is not None:
                # Checked with no connection in hand, so a slow ping costs only its connection.
                self._left(deadline)
            try:
                conn, returned_at = self._idle.get_nowait()
            except queue.Empty:
                with phase("db_connect"):
                    if deadline is None:
                        return self._connect()
                    return self._connect(timeout=self._left(deadline))
            idle_for = time.monotonic() - returned_at
            if idle_for > self._max_idle_seconds:
                self._close_quietly(conn)
                continue
            if idle_for > self._validate_after_idle_seconds and not self._ping(conn, deadline):
                self._close_quietly(conn)
                continue
            return conn

    def _ping(self, conn: DBAPIConnection, deadline: float | None) -> bool:
        with phase("db_ping"):
            try:
                if deadline is not None:
                    bound_socket_io(conn, timeout=self._left(deadline))
                cursor = conn.cursor()
                try:
                    cursor.execute("SELECT 1")
                    cursor.fetchall()
                finally:
                    cursor.close()
                # The ping opened a transaction. End it, or `SET TRANSACTION ISOLATION LEVEL` fails
                # in the borrower.
                conn.rollback()
                return True
            except Exception:
                return False

    @staticmethod
    def _close_quietly(conn: DBAPIConnection) -> None:
        with suppress(Exception):
            conn.close()
