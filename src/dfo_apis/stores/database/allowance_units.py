"""Refunds of units in `datasets.caller_allowance` (`0039_caller_allowance.sql`), run inside a
caller's `Transaction`.

The limit ledger (`dfo_apis.datasets.admission.allowance`) refunds through `refund_units`,
and so does the transaction that ends a `hold` row with a keep's charge
(`v2_versions.release_hold`, `v2_versions.release_unkept_holds`), whichever process runs it.
Every spend and refund locks a day's rows in `LOCK_ORDER`, then by caller key, so two
transactions that touch the same rows never wait on each other in a cycle.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import UTC, datetime

from dfo_apis.stores.database.store import Transaction

LOCK_ORDER: tuple[str, ...] = ("pin_budget", "open_pin_budget", "pin", "share", "card")
"""Each allowance kind, in the order its rows are locked."""


def refund_units(tx: Transaction, units: Iterable[tuple[str, str]], spent_at: datetime) -> None:
    """Give back one unit of each `(caller_key, kind)` of `units` spent on the UTC day of
    `spent_at`. A unit whose day's row is gone is skipped."""
    day = spent_at.astimezone(UTC).date()
    for key, kind in sorted(units, key=lambda unit: (LOCK_ORDER.index(unit[1]), unit[0])):
        params = (key, kind, day)
        # The row has a positive count, so the last unit deletes it. The lock has the count
        # read here until commit, so a racing spend waits.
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
