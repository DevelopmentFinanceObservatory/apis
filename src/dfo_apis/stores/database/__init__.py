"""Postgres persistence for the Datasets API: connections, pooling, migrations,
and DB-API protocols.

Connection setup owns environment and credential access. `LiveDatasetStore`
receives its dependencies through the constructor.
"""

from __future__ import annotations

from dfo_apis.stores.database.bounds import DEFAULT_TRANSACTION_BOUNDS, TransactionBounds
from dfo_apis.stores.database.connection import (
    ConnectionSettings,
    build_connector,
    connect,
    default_is_broken,
)
from dfo_apis.stores.database.dbapi import DBAPIConnection, DBAPICursor
from dfo_apis.stores.database.errors import (
    DatasetStoreConfigError,
    DatasetStoreConnectionError,
    DatasetStoreError,
    PoolTimeoutError,
)
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.provider import close_shared_pool, shared_pool
from dfo_apis.stores.database.store import (
    ConnectionSource,
    DatasetStore,
    LiveDatasetStore,
    Transaction,
)

__all__ = [
    "DEFAULT_TRANSACTION_BOUNDS",
    "ConnectionPool",
    "ConnectionSettings",
    "ConnectionSource",
    "DBAPIConnection",
    "DBAPICursor",
    "DatasetStore",
    "DatasetStoreConfigError",
    "DatasetStoreConnectionError",
    "DatasetStoreError",
    "LiveDatasetStore",
    "PoolTimeoutError",
    "Transaction",
    "TransactionBounds",
    "build_connector",
    "close_shared_pool",
    "connect",
    "default_is_broken",
    "shared_pool",
]
