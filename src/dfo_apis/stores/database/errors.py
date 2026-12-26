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


STORE_FAILURES: tuple[type[Exception], ...] = (
    DatasetStoreError,
    pg8000.exceptions.Error,
    OSError,
)
"""What a keyed read raises when its store cannot answer: a connection the pool cannot give
(`DatasetStoreError`), a query the database refuses (`pg8000.exceptions.Error`), or a socket
that fails (`OSError`)."""
