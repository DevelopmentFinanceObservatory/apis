"""Configuration and store exceptions."""

from __future__ import annotations


class PresentationStoreError(Exception):
    """Base exception for this package."""


class PresentationStoreConfigError(PresentationStoreError):
    """A required connection setting is missing or invalid."""
