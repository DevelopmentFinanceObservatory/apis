"""Transactional daily charges for one recoverable component write."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, datetime
from typing import cast

from dfo_apis.stores.database.store import Transaction

type Count = tuple[str, str, int]
"""Caller key, metered class and daily limit."""


def keyed_count_key(account: str) -> str:
    """The caller key of the class counts of an account's API-key requests, while the account has
    a raised daily limit (`v2.limits.ledger.class_count_keys`). A subject has no space, so no
    other caller key equals it."""
    return f"keyed {account}"


class CountRefused(Exception):
    """A component write would exceed a daily limit."""

    def __init__(self, count: Count, *, used: int, day: date, now: datetime) -> None:
        self.caller_key, self.metered_class, self.limit = count
        self.used = used
        self.day = day
        self.now = now
        super().__init__(f"the daily {self.metered_class} allowance is exhausted")


def charge(tx: Transaction, counts: Sequence[Count], *, day: date, now: datetime) -> None:
    """Charge each count once. A refusal rolls back the caller's transaction."""
    for count in sorted(counts):
        caller, metered_class, limit = count
        added = tx.fetch_one(
            """
            INSERT INTO datasets.daily_count AS d (caller_key, class, day, count, count_limit)
            SELECT %s, %s, %s, 1, %s WHERE %s > 0
            ON CONFLICT ON CONSTRAINT daily_count_window DO UPDATE
            SET count = d.count + 1, count_limit = EXCLUDED.count_limit
            WHERE d.count < EXCLUDED.count_limit
            RETURNING count
            """,
            (caller, metered_class, day, limit, limit),
        )
        if added is None:
            current = tx.fetch_one(
                """
                SELECT count FROM datasets.daily_count
                WHERE caller_key = %s AND class = %s AND day = %s AND hour IS NULL
                """,
                (caller, metered_class, day),
            )
            raise CountRefused(
                count, used=cast(int, current["count"]) if current else 0, day=day, now=now
            )


def refund(tx: Transaction, counts: Sequence[Count], *, day: date) -> None:
    """Refund the reserved day's counts while the caller owns the settlement row."""
    for caller, metered_class, _ in sorted(counts):
        tx.execute(
            """
            UPDATE datasets.daily_count SET count = count - 1
            WHERE caller_key = %s AND class = %s AND day = %s AND hour IS NULL AND count > 0
            """,
            (caller, metered_class, day),
        )
