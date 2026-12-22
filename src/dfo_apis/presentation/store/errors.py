"""Configuration and store exceptions for `presentation_store`. Connection failures use
`dfo_apis.stores.database.errors.DatasetStoreConnectionError`.
"""

from __future__ import annotations


class PresentationStoreError(Exception):
    """Base exception for this package."""


class PresentationStoreConfigError(PresentationStoreError):
    """A required connection setting is missing or invalid."""

    message_quotes_no_row = True
