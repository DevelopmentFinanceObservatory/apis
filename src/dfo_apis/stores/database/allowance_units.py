"""Refunds of units in `datasets.caller_allowance`, inside a caller's `Transaction`.

Every spend and refund locks a day's rows in `LOCK_ORDER`, then by caller key, so transactions never
deadlock on each other.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import UTC, datetime

from dfo_apis.stores.database.store import Transaction

LOCK_ORDER: tuple[str, ...] = ("pin_budget", "open_pin_budget", "pin", "share")


def refund_units(tx: Transaction, units: Iterable[tuple[str, str]], spent_at: datetime) -> None:
    """Give back one unit of each `(caller_key, kind)` on the UTC day of `spent_at`."""
    day = spent_at.astimezone(UTC).date()
    for key, kind in sorted(units, key=lambda unit: (LOCK_ORDER.index(unit[1]), unit[0])):
        params = (key, kind, day)
        # The lock keeps the count until commit, so a racing spend waits. The count is positive, so
        # the last unit deletes the row.
        row = tx.fetch_one(
            "SELECT count FROM datasets.caller_allowance "
            "WHERE caller_key = %s AND kind = %s AND day = %s FOR UPDATE",
            params,
        )
        if row is None:
            continue
        if row["count"] == 1:
            tx.execute(
                "DELETE FROM datasets.caller_allowance "
                "WHERE caller_key = %s AND kind = %s AND day = %s",
                params,
            )
        else:
            tx.execute(
                "UPDATE datasets.caller_allowance SET count = count - 1 "
                "WHERE caller_key = %s AND kind = %s AND day = %s",
                params,
            )


__all__ = ["LOCK_ORDER", "refund_units"]
