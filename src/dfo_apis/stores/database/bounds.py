from __future__ import annotations

from dataclasses import dataclass

BORROW_TIMEOUT_SECONDS = 30.0
CONNECT_TIMEOUT_SECONDS = 30.0
"""Bounds a dial and each read or write on the socket."""


@dataclass(frozen=True)
class TransactionBounds:
    borrow: float = BORROW_TIMEOUT_SECONDS
    connect: float = CONNECT_TIMEOUT_SECONDS


DEFAULT_TRANSACTION_BOUNDS = TransactionBounds()
