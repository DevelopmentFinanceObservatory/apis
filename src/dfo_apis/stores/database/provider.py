"""One process-wide pool for every dataset-store consumer.

Calls to `shared_pool()` register borrows. The pool and Connector close
when matching `close_shared_pool()` calls release them all. Independent
FastAPI lifespans can therefore share the pool safely.
"""

from __future__ import annotations

import logging
import threading
from typing import TYPE_CHECKING

from dfo_apis.stores.database.connection import ConnectionSettings, build_connector
from dfo_apis.stores.database.pool import ConnectionPool

if TYPE_CHECKING:
    from google.cloud.sql.connector import Connector

logger = logging.getLogger(__name__)

_lock = threading.Lock()
pool: ConnectionPool | None = None
connector: Connector | None = None
borrowers = 0


def shared_pool() -> ConnectionPool:
    """Return the process pool, building it from runtime settings on first use.

    Each successful call registers one borrow. Failed construction registers none.
    """
    global pool, connector, borrowers
    with _lock:
        if pool is None:
            settings = ConnectionSettings.from_env(
                user_var="DATASET_STORE_RUNTIME_DB_USER",
                optional_password_var="DATASET_STORE_RUNTIME_DB_PASSWORD",
                enable_iam_auth=True,
            )
            connector = build_connector() if settings.instance_connection_name else None
            pool = ConnectionPool(
                connect=settings.connect_callable(connector=connector),
                size=settings.pool_size,
                connect_timeout=settings.connect_timeout,
            )
        borrowers += 1
        return pool


def close_shared_pool() -> None:
    """Release one borrow. Close idle connections and Connector at zero.

    The final release clears shared state for the next `shared_pool()` call.
    Connections in use remain with their callers. A release without an
    outstanding borrow logs a warning.
    """
    global pool, connector, borrowers
    with _lock:
        if borrowers > 0:
            borrowers -= 1
        else:
            logger.warning(
                "close_shared_pool() called with zero outstanding borrowers -- some "
                "caller's shared_pool()/close_shared_pool() accounting is unbalanced"
            )
        if borrowers > 0:
            return
        if pool is not None:
            pool.close_all()
            pool = None
        if connector is not None:
            connector.close()
            connector = None
