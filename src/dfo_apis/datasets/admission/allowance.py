"""Daily limits per caller, and budgets all callers share, in `datasets.caller_allowance`.

Each resets at UTC midnight. A failed write is refunded. Spends and refunds lock rows in one order,
and a multi-unit spend is all or none.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Generator, Iterable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from enum import StrEnum
from types import MappingProxyType
from typing import Protocol

from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.store_errors import DatasetsStoreUnavailable
from dfo_apis.stores.database.allowance_units import LOCK_ORDER, refund_units
from dfo_apis.stores.database.clock import Clock
from dfo_apis.stores.database.connection import (
    default_is_broken,
)
from dfo_apis.stores.database.store import (
    DatasetStore,
    Transaction,
)
from dfo_data_tools.platform.wire.caller import Caller
from dfo_data_tools.platform.wire.problem import Refusal
from dfo_data_tools.platform.wire.store_errors import extract_sqlstate, safe_diagnostics

logger = logging.getLogger(__name__)


class AllowanceKind(StrEnum):
    share = "share"
    pin = "pin"
    pin_budget = "pin_budget"
    open_pin_budget = "open_pin_budget"


BUDGET_KEY = "all"
"""The key of a shared budget."""


@dataclass(frozen=True)
class Spend:
    key: str
    kind: AllowanceKind


def seconds_to_reset(now: datetime) -> int:
    midnight = datetime.combine(now.astimezone(UTC).date() + timedelta(days=1), time(), UTC)
    return max(1, math.ceil((midnight - now).total_seconds()))


class AllowanceExhausted(Refusal):
    """The caller has spent today's limit of one kind. Maps to 429 with `retryable: false`,
    since a client that waits for the reset has a request open for hours, and `Retry-After`
    naming the reset at the next UTC midnight. `held_for` says a keep that has not finished has
    a unit, so the limit can free again today, and how many seconds to wait on it."""

    code = "allowance_exhausted"
    retryable = False

    def __init__(
        self, *, kind: AllowanceKind, limit: int, now: datetime, held_for: int | None = None
    ) -> None:
        self.kind = kind
        self.limit = limit
        self.now = now
        self.held_for = held_for
        self.headers = MappingProxyType({"Retry-After": str(seconds_to_reset(now))})
        super().__init__(
            f"this caller has spent today's {kind} allowance of {limit}; it resets at the next "
            "UTC midnight"
        )


def allowance_limits(settings: DatasetsBuildSettings) -> Mapping[AllowanceKind, int]:
    return {
        AllowanceKind.share: settings.share_daily_allowance,
        AllowanceKind.pin: settings.pin_daily_allowance,
        AllowanceKind.pin_budget: settings.pin_daily_max,
        AllowanceKind.open_pin_budget: settings.pin_open_daily_max,
    }


class AllowanceLedger(Protocol):
    def spend(self, caller: Caller, kind: AllowanceKind, now: datetime) -> None:
        """Raises:
        AllowanceExhausted: The day's limit is spent.
        DatasetsStoreUnavailable: The ledger could not be read or written.
        """
        ...

    def refund(self, caller: Caller, kind: AllowanceKind, now: datetime) -> None:
        """A day with nothing spent stays at nothing."""
        ...


@contextmanager
def spending(
    ledger: AllowanceLedger, caller: Caller, kind: AllowanceKind, now: datetime
) -> Generator[None]:
    """Spend one unit for the block, and refund it when the block raises. A refund that fails is
    logged and the block's error propagates.

    Raises:
        AllowanceExhausted: The day's limit is spent. The block does not run.
        DatasetsStoreUnavailable: The spend could not be written.
    """
    ledger.spend(caller, kind, now)
    try:
        yield
    except BaseException:
        try:
            ledger.refund(caller, kind, now)
        except Exception:
            logger.exception("Refunding a %s allowance unit of %s failed", kind, caller.key)
        raise


class SharedAllowanceLedger(AllowanceLedger, Protocol):
    def spend_units(self, spends: Sequence[Spend], *, clock: Clock) -> datetime:
        """Spend one unit of each of `spends`, all or none, and return the clock read that
        `refund_units` takes.

        Raises:
            AllowanceExhausted: The first of `spends` whose day's limit is reached.
            DatasetsStoreUnavailable: The units could not be written.
        """
        ...

    def refund_units(self, spends: Sequence[Spend], *, spent_at: datetime) -> None: ...

    def spend_units_in(self, tx: Transaction, spends: Sequence[Spend], *, clock: Clock) -> datetime:
        """`spend_units` inside `tx`, so the units commit or roll back with the caller's write.

        Raises:
            AllowanceExhausted: Raised out of `tx`, it rolls the units back with it.
        """
        ...


class _LimitReached(Exception):
    """Rolls back a transaction's spends when a row is at its limit."""

    def __init__(self, spend: Spend, *, now: datetime, held_for: int | None) -> None:
        self.spend = spend
        self.now = now
        self.held_for = held_for


_LOCK_ORDER = {AllowanceKind(kind): rank for rank, kind in enumerate(LOCK_ORDER)}


def _in_lock_order(spends: Iterable[Spend]) -> list[Spend]:
    """Every spend and refund locks rows in this order, which avoids deadlocks."""
    return sorted(spends, key=lambda spend: (_LOCK_ORDER[spend.kind], spend.key))


def utc_day(now: datetime) -> date:
    return now.astimezone(UTC).date()


UNFINISHED_KEEP_RETRY_SECONDS = 10


class LiveAllowanceLedger:
    def __init__(self, *, store: DatasetStore, limits: Mapping[AllowanceKind, int]) -> None:
        self._store = store
        self._limits = dict(limits)

    def spend(self, caller: Caller, kind: AllowanceKind, now: datetime) -> None:
        with self._spending(f"spending {kind} of {caller.key!r}") as tx:
            self._spend_in(tx, [Spend(caller.key, kind)], now)

    @contextmanager
    def _transaction(self, doing: str) -> Generator[Transaction]:
        """The store error is raised after the handler exits, so it has no `__context__`. The
        transaction is not cut by the request deadline: a spend is settled or refunded after the
        request timed out.
        """
        failure: str | None = None
        sqlstate: str | None = None
        broken = False
        try:
            with self._store.transaction(deadline=None) as tx:
                yield tx
        except _LimitReached:
            raise
        except Exception as exc:
            failure = f"{doing} failed: {safe_diagnostics(exc)}"
            sqlstate = extract_sqlstate(exc)
            broken = default_is_broken(exc)
        if failure is not None:
            raise DatasetsStoreUnavailable(failure, sqlstate=sqlstate, connection_broken=broken)

    def _spend_in(self, tx: Transaction, spends: Sequence[Spend], now: datetime) -> None:
        for spend in _in_lock_order(spends):
            if self._limits[spend.kind] <= 0:
                raise _LimitReached(spend, now=now, held_for=None)
            # At the limit the update is skipped but the row stays locked, so no refund can land
            # between the failed spend and the verdict.
            row = tx.fetch_one(
                "INSERT INTO datasets.caller_allowance (caller_key, kind, day, count) "
                "VALUES (%s, %s, %s, 1) "
                "ON CONFLICT (caller_key, kind, day) DO UPDATE "
                "SET count = datasets.caller_allowance.count + 1 "
                "WHERE datasets.caller_allowance.count < %s "
                "RETURNING count",
                (spend.key, spend.kind.value, utc_day(now), self._limits[spend.kind]),
            )
            if row is None:
                raise _LimitReached(spend, now=now, held_for=self._held_for(tx, spend, now))

    def _held_for(self, tx: Transaction, spend: Spend, now: datetime) -> int | None:
        midnight = datetime.combine(utc_day(now), time(), UTC)
        unkept = tx.fetch_one(
            "SELECT 1 FROM datasets.hold h JOIN datasets.v2_version v ON v.id = h.version_id "
            "WHERE h.charge ->> CAST(%s AS text) = %s AND h.charged_at >= %s "
            "AND h.charged_at < %s AND h.released_at IS NULL AND v.kept_at IS NULL LIMIT 1",
            (spend.kind.value, spend.key, midnight, midnight + timedelta(days=1)),
        )
        return None if unkept is None else UNFINISHED_KEEP_RETRY_SECONDS

    @contextmanager
    def _spending(self, doing: str) -> Generator[Transaction]:
        """Raises:
        AllowanceExhausted: The first unit whose day's limit is reached.
        DatasetsStoreUnavailable: The units could not be written.
        """
        try:
            with self._transaction(doing) as tx:
                yield tx
        except _LimitReached as reached:
            raise self._exhausted(reached) from None

    def _exhausted(self, reached: _LimitReached) -> AllowanceExhausted:
        return AllowanceExhausted(
            kind=reached.spend.kind,
            limit=self._limits[reached.spend.kind],
            now=reached.now,
            held_for=reached.held_for,
        )

    def refund(self, caller: Caller, kind: AllowanceKind, now: datetime) -> None:
        self.refund_units([Spend(caller.key, kind)], spent_at=now)

    def refund_units(self, spends: Sequence[Spend], *, spent_at: datetime) -> None:
        units = [(spend.key, spend.kind.value) for spend in spends]
        with self._transaction(f"refunding {units}") as tx:
            refund_units(tx, units, spent_at)

    def spend_units(self, spends: Sequence[Spend], *, clock: Clock) -> datetime:
        with self._spending("spending the units of a pinned copy") as tx:
            now = clock()
            self._spend_in(tx, spends, now)
        return now

    def spend_units_in(self, tx: Transaction, spends: Sequence[Spend], *, clock: Clock) -> datetime:
        now = clock()
        try:
            self._spend_in(tx, spends, now)
        except _LimitReached as reached:
            raise self._exhausted(reached) from None
        return now


__all__ = [
    "BUDGET_KEY",
    "UNFINISHED_KEEP_RETRY_SECONDS",
    "AllowanceExhausted",
    "AllowanceKind",
    "AllowanceLedger",
    "LiveAllowanceLedger",
    "SharedAllowanceLedger",
    "Spend",
    "allowance_limits",
    "seconds_to_reset",
    "spending",
    "utc_day",
]
