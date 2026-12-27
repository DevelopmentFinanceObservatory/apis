"""Persistence errors. Connection and pool boundaries wrap driver exceptions here."""

from __future__ import annotations

import pg8000.exceptions


class DatasetStoreError(Exception):
    """Base for every dataset_store exception."""


class DatasetStoreConfigError(DatasetStoreError):
    """Required connection settings are missing or invalid."""


class DatasetStoreConnectionError(DatasetStoreError):
    """Connection transport or authentication failed. The driver error is `__cause__`."""


class PoolTimeoutError(DatasetStoreError):
    """The borrow timeout expired before a connection became free.

    Connection dial failures raise `DatasetStoreConnectionError`.
    """


class DeadlinePassed(PoolTimeoutError, TimeoutError):
    """The caller's deadline ended a transaction (`LiveDatasetStore.transaction`): it passed
    before a connection was ready or a statement started, or it cut a statement short.

    It is a `PoolTimeoutError`, so a caller that answers a retryable 503 for a store that gave no
    connection in time answers one here, and a `TimeoutError`, so it reads as the caller's own
    timer does when both end at one instant.
    """


STORE_FAILURES: tuple[type[Exception], ...] = (
    DatasetStoreError,
    pg8000.exceptions.Error,
    OSError,
)
"""What a keyed read raises when its store cannot answer: a connection the pool cannot give
(`DatasetStoreError`), a query the database refuses (`pg8000.exceptions.Error`), or a socket
that fails (`OSError`)."""
