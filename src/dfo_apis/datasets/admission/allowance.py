"""Daily limits per caller, kept in `datasets.caller_allowance`.

A caller (`dfo_data_tools.platform.wire.caller.Caller`) has one limit of each caller kind per UTC day:
`share` (`DATASETS_SHARE_DAILY_ALLOWANCE`, default 250) for share writes, `card`
(`DATASETS_CARD_DAILY_ALLOWANCE`, default 500) for Presentation card creates and revisions, and
`pin` (`DATASETS_PIN_DAILY_ALLOWANCE`, default 100) for the pins of callers without the pin
grant. Two budgets every caller shares are kept the same way, under `BUDGET_KEY`: `pin_budget`
(`DATASETS_PIN_DAILY_MAX`, default 2,500), the new pinned copies the pin door and the share routes
make (`dfo_apis.datasets.admission.retention_admission`), and `open_pin_budget` (`DATASETS_PIN_OPEN_DAILY_MAX`,
default 2,000), those they make for callers without the pin grant. `AllowanceLedger.spend`
takes one unit, or refuses `AllowanceExhausted` (429 `allowance_exhausted`) with `Retry-After`
counting the seconds to the next UTC midnight, when every limit and budget resets.
`AllowanceLedger.refund` gives one unit back, and `spending` spends one around a write and
refunds it when the write fails, so a failed write costs its caller nothing. A new pinned copy's
units are spent together in one transaction, all or none, refusing naming the first spent out
(`retention_admission`).

A limit-reached spend reads inside its transaction, whose skipped upsert keeps the day's row
locked, so no refund can land between the failed spend and the verdict. A unit charged that day
to a live `hold` row on a version with no `kept_at` may come back: the keep has not finished, and
its `hold` refunds its charge when it ends unkept. That is read only while `DFO_V2_KEEPING`
or `DFO_V2_MOUNT_DATASETS` is on (`v2_serving.v2_serving_enabled`), and raises
`AllowanceExhausted` with `held_for` set to `UNFINISHED_KEEP_RETRY_SECONDS`. Spends and refunds
lock rows in one order (`_in_lock_order`).

`LiveAllowanceLedger` spends each unit with one upsert that adds one to the day's row only while
it is below the limit, so spends racing on one row cannot pass it. A refund locks the day's row,
then takes one from it or deletes the row it would leave at zero, so a spend racing the refund
waits for its commit.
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
from dfo_apis.datasets.runtime.v2_serving import v2_serving_enabled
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
    card = "card"
    pin = "pin"
    pin_budget = "pin_budget"
    open_pin_budget = "open_pin_budget"


BUDGET_KEY = "all"
"""The key a budget every caller shares is kept under, beside the `ip:`, `user:` and
`conversation:` keys of callers."""


@dataclass(frozen=True)
class Spend:
    """One unit of the `kind` limit or budget kept under `key`."""

    key: str
    kind: AllowanceKind


def seconds_to_reset(now: datetime) -> int:
    """Whole seconds from `now` to the next UTC midnight, at least 1."""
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
    """Each kind's daily limit from `settings`."""
    return {
        AllowanceKind.share: settings.share_daily_allowance,
        AllowanceKind.card: settings.card_daily_allowance,
        AllowanceKind.pin: settings.pin_daily_allowance,
        AllowanceKind.pin_budget: settings.pin_daily_max,
        AllowanceKind.open_pin_budget: settings.pin_open_daily_max,
    }


class AllowanceLedger(Protocol):
    def spend(self, caller: Caller, kind: AllowanceKind, now: datetime) -> None:
        """Spend one unit of `caller`'s `kind` limit for the UTC day of `now`.

        Raises:
            AllowanceExhausted: The day's limit is spent.
            DatasetsStoreUnavailable: The ledger could not be read or written.
        """
        ...

    def refund(self, caller: Caller, kind: AllowanceKind, now: datetime) -> None:
        """Give back one unit of `caller`'s `kind` limit spent for the UTC day of `now`. A
        day with nothing spent stays at nothing.

        Raises:
            DatasetsStoreUnavailable: The ledger could not be written.
        """
        ...


@contextmanager
def spending(
    ledger: AllowanceLedger, caller: Caller, kind: AllowanceKind, now: datetime
) -> Generator[None]:
    """Spend one unit of `caller`'s `kind` limit for the block, and give it back when the
    block raises, so a retry of a failed write spends one unit in all. A refund that fails is
    logged, and the block's error propagates.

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
        """Spend one unit of each of `spends`, all or none, for the UTC day of a read of `clock`,
        and return that read, which `refund_units` takes.

        Raises:
            AllowanceExhausted: The first of `spends` whose day's limit is reached.
            DatasetsStoreUnavailable: The units could not be written.
        """
        ...

    def refund_units(self, spends: Sequence[Spend], *, spent_at: datetime) -> None:
        """Give back one unit of each of `spends`, spent for the UTC day of `spent_at`.

        Raises:
            DatasetsStoreUnavailable: The ledger could not be written.
        """
        ...

    def spend_units_in(self, tx: Transaction, spends: Sequence[Spend], *, clock: Clock) -> datetime:
        """`spend_units` in `tx`, a transaction of the ledger's database. The units commit or roll
        back with `tx`. A keep of a v2 version spends this way, in the transaction that writes its
        `hold` row, which records the units and the instant returned as its charge
        (`retention_admission.spend_keep_units`).

        Raises:
            AllowanceExhausted: The first of `spends` whose day's limit is reached. Raised out
                of `tx`, it rolls the units back with it.
        """
        ...


class _LimitReached(Exception):
    """Rolls back a transaction's spends when one finds its row at the limit. `held_for` is
    `AllowanceExhausted`'s."""

    def __init__(self, spend: Spend, *, now: datetime, held_for: int | None) -> None:
        self.spend = spend
        self.now = now
        self.held_for = held_for


_LOCK_ORDER = {AllowanceKind(kind): rank for rank, kind in enumerate(LOCK_ORDER)}


def _in_lock_order(spends: Iterable[Spend]) -> list[Spend]:
    """`spends` in the one order every spend and refund takes their rows' locks."""
    return sorted(spends, key=lambda spend: (_LOCK_ORDER[spend.kind], spend.key))


def utc_day(now: datetime) -> date:
    return now.astimezone(UTC).date()


UNFINISHED_KEEP_RETRY_SECONDS = 10
"""The wait on a keep that has not finished. One takes a few seconds, so a typical one finishes
before the retry."""


class LiveAllowanceLedger:
    """`AllowanceLedger` over `datasets.caller_allowance`."""

    def __init__(self, *, store: DatasetStore, limits: Mapping[AllowanceKind, int]) -> None:
        self._store = store
        self._limits = dict(limits)

    def spend(self, caller: Caller, kind: AllowanceKind, now: datetime) -> None:
        with self._spending(f"spending {kind} of {caller.key!r}") as tx:
            self._spend_in(tx, [Spend(caller.key, kind)], now)

    @contextmanager
    def _transaction(self, doing: str) -> Generator[Transaction]:
        """A transaction whose store failure raises `DatasetsStoreUnavailable` after the handler
        exits, so the wrapped error has no `__context__`. It is not cut by the request deadline: a
        spend is settled, refunded or freed after the request that made it has timed out."""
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
            # A day's first spend inserts 1. Later ones add one while the count is below the
            # limit, and At the limit the update is skipped and the row stays locked. It does not return a row.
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
        """The wait on a live `hold` row of an unfinished keep with a unit of `spend` for `now`'s
        UTC day, or `None` when none has one."""
        if not v2_serving_enabled():
            return None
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
        """A transaction whose block spends units with `_spend_in`, all or none.

        Raises:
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
