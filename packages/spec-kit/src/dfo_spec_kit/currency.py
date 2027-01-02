"""The currency-code shape test. This module reads no data file, so importing it cannot fail on a
registry.
"""

from __future__ import annotations


def is_currency_code(value: object) -> bool:
    """Three upper-case ASCII letters, so an unconvertible or withdrawn code still types a unit."""
    return (
        isinstance(value, str)
        and len(value) == 3
        and value.isascii()
        and value.isalpha()
        and value.isupper()
    )


__all__ = ["is_currency_code"]
