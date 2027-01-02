from __future__ import annotations

import pg8000.exceptions


class DatasetStoreError(Exception):
    """Base for every dataset_store exception."""


class DatasetStoreConfigError(DatasetStoreError):
    """Required connection settings are missing or invalid."""


class DatasetStoreConnectionError(DatasetStoreError):
    """Connection transport or authentication failed. The driver error is `__cause__`."""


class PoolTimeoutError(DatasetStoreError):
    """No connection came free within the borrow timeout."""


class DeadlinePassed(PoolTimeoutError, TimeoutError):
    """The caller's deadline ended a transaction.

    A `PoolTimeoutError` so it answers a retryable 503, and a `TimeoutError` so it reads as the
    caller's timer does.
    """


STORE_FAILURES: tuple[type[Exception], ...] = (
    DatasetStoreError,
    pg8000.exceptions.Error,
    OSError,
)
