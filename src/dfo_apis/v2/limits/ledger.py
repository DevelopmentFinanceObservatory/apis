"""Model spend and daily counts of `/v2`, kept in `datasets.daily_count`.

Spend is reserved before it is spent. Before a model call `SpendLedger.reserve` adds the most
the call can cost (`dfo_apis.v2.limits.prices.max_cost_micros`) to the caller's tier rows. They are the
tier's row for the UTC day and, for an anonymous caller, the anonymous row for the clock hour.
One statement adds to every row only while every total stays within its ceiling, so concurrent
reservations cannot overrun one. With `parts` the same statement adds an answer's parts to the
caller's daily `answer` rows, so the counts and reservation are written together or not at
all. A guest has a subject row and shares its address row with other callers there. An answer's parts counted past those it delivers are taken back from the count of the day
that counted them (`release_parts`). After the call `SpendLedger.settle` corrects the rows once, to the actual cost, in the
day and hour the reservation names, so a call that spans midnight is corrected in the day it
reserved. A correction charges at most the amount reserved, so a settlement never takes a row
past its ceiling; a cost above it is a broken bound, which the spend scope logs as an
overshoot. A call whose outcome is unknown stays unsettled and keeps its full reservation. A
retry reserves again, when it is sent, in the day and hour it is sent.

| Tier         | Spend rows                         | Ceiling                                     |
| :----------- | :--------------------------------- | :------------------------------------------ |
| anonymous    | `tier:anonymous`, day and hour     | the anonymous share, a part of it an hour   |
| signed-in    | `tier:other`, day                  | the rest of the daily ceiling               |
| first-party  | `tier:other`, day                  | the rest of the daily ceiling               |
| every tier   | `tier:total`, day                  | the daily ceiling                           |

Every reservation also adds to the `tier:total` day row, limited by the whole daily ceiling, in
the same statement. The shares are read from the current `SpendSettings` on every call, so two
revisions with different splits, or a split changed during the day, can both admit a share's
reservation. The total row keeps the day to the ceiling.

A spent share refuses `503 model_unavailable` with `Retry-After` until the window ends
(`SpendExhausted`). A daily count over the tier's limit (`x-limits` in the contract) refuses
`429 allowance_exhausted` with the `X-RateLimit-*` headers of the row that refused
(`CountExhausted`).

Every reservation writes the share's spend row and the total row for the day, so concurrent
reservations queue on the total row's lock. A statement waits at most `LOCK_TIMEOUT` (500 ms) for a lock
and then runs within 50 ms more. Postgres counts a statement's lock wait inside its statement
timeout, so `STATEMENT_TIMEOUT` is the two together. The store borrows a pooled connection
within 250 ms (`spend.SPEND_BORROW_TIMEOUT_S`), and under a count's `deadline` no later than
it. A reservation the store cannot write
raises `LedgerUnavailable`, `503 model_unavailable`, since a model call runs only with its
reservation. A count without a model call (`count`, for an answer's parts or a `read-heavy`
read) that the store cannot write is skipped, and the request is served. A correction or a release the
store cannot write is skipped too, which keeps the full reservation or count. A correction or a
release runs under its deadline, `CLEANUP_BOUND_S` from when it starts, in place of the
request's, so one made after the request's deadline has passed writes all the same.

The ledger is synchronous over a `DatasetStore`. Async callers run it in a worker thread.
"""

from __future__ import annotations

import contextlib
import logging
import math
import time
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from enum import StrEnum
from typing import Protocol

from dfo_apis.datasets.admission.allowance import seconds_to_reset, utc_day
from dfo_apis.stores.database.store import DatasetStore, Transaction
from dfo_apis.v2.callers import Tier, V2Caller
from dfo_apis.v2.contract import document
from dfo_apis.v2.limits.prices import SpendSettings
from dfo_apis.v2.problems import ProblemError
from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline, request_deadline
from dfo_data_tools.platform.wire.store_errors import safe_diagnostics

logger = logging.getLogger(__name__)

# The longest a statement waits for a row lock, and its whole bound, the wait plus 50 ms to run.
_LOCK_TIMEOUT_MS = 500
_STATEMENT_TIMEOUT_MS = 550
LOCK_TIMEOUT = f"{_LOCK_TIMEOUT_MS}ms"
STATEMENT_TIMEOUT = f"{_STATEMENT_TIMEOUT_MS}ms"
# The bound of a correction or a release: a borrow, a lock wait and a statement.
CLEANUP_BOUND_S = 1.0
SPEND_CLASS = "spend"
# The caller key of the day row every reservation adds to, limited by the whole ceiling.
TOTAL_KEY = "tier:total"
ANSWER_CLASS = "answer"
READ_HEAVY_CLASS = "read-heavy"
BUILD_CLASS = "build"
WRITE_CLASS = "write"
COMPONENT_CLASS = "component"
CITE_CLASS = "cite"
TOKENLESS_COMPONENT_CLASS = "component-tokenless"


class Share(StrEnum):
    """The part of the daily ceiling a tier spends from."""

    ANONYMOUS = "anonymous"
    OTHER = "other"

    @property
    def key(self) -> str:
        """The caller key of the share's spend rows."""
        return f"tier:{self.value}"


def share_of(tier: Tier) -> Share:
    return Share.ANONYMOUS if tier is Tier.ANONYMOUS else Share.OTHER


def daily_limit(tier: Tier, metered_class: str) -> int | None:
    """The contract's daily limit (`x-limits`) of `metered_class` for `tier`, or `None` when
    the tier has none."""
    limits = document()["x-limits"][tier.value]
    if metered_class == TOKENLESS_COMPONENT_CLASS:
        return limits.get("component_writes", {}).get("mcp_without_token_day")
    contract_class = "component_writes" if metered_class == COMPONENT_CLASS else metered_class
    return limits.get(contract_class, {}).get("day")


def component_count_keys(caller: V2Caller, *, cite: bool) -> tuple[tuple[str, str, int], ...]:
    """The daily rows and limits to reserve and persist with a component write attempt."""
    write_class = COMPONENT_CLASS if caller.token else TOKENLESS_COMPONENT_CLASS
    classes = (write_class, CITE_CLASS) if cite else (write_class,)
    return tuple(
        (key, metered_class, limit)
        for metered_class in classes
        if (limit := daily_limit(caller.tier, metered_class)) is not None
        for key in caller.count_keys
    )


RATE_LIMIT_HEADERS = ("X-RateLimit-Limit", "X-RateLimit-Remaining", "X-RateLimit-Reset")
"""The headers of a limit (`rate_limit_headers`), which the composed app's CORS layer exposes to
browser scripts."""


def rate_limit_headers(*, limit: int, remaining: int, reset_seconds: int) -> dict[str, str]:
    """The `X-RateLimit-*` headers of a limit, from a daily row or a per-minute bucket."""
    limit_name, remaining_name, reset_name = RATE_LIMIT_HEADERS
    return {
        limit_name: str(limit),
        remaining_name: str(max(0, remaining)),
        reset_name: str(reset_seconds),
    }


@dataclass(frozen=True, slots=True, kw_only=True)
class Window:
    """One row's limit and use, and the whole seconds to the end of its window."""

    limit: int
    used: int
    reset_seconds: int

    @property
    def remaining(self) -> int:
        return max(0, self.limit - self.used)

    def headers(self) -> dict[str, str]:
        return rate_limit_headers(
            limit=self.limit, remaining=self.remaining, reset_seconds=self.reset_seconds
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class Reservation:
    """Spend added to a share's rows before a model call: the day row of `day` and, for the
    anonymous share, the hour row of `hour`."""

    share: Share
    day: date
    hour: int | None
    amount_micros: int


class LedgerUnavailable(ProblemError):
    """The store could not write a reservation in time, so the model call does not run."""

    def __init__(self) -> None:
        super().__init__(
            "model_unavailable", detail="model spend could not be recorded; retry shortly"
        )


class SpendExhausted(ProblemError):
    """A share's spend for the day, or the anonymous spend for the hour, is at its ceiling.
    `Retry-After` counts to the end of that window."""

    def __init__(self, *, share: Share, hourly: bool, window: Window) -> None:
        self.share = share
        self.hourly = hourly
        self.window = window
        period = "clock hour" if hourly else "UTC day"
        super().__init__(
            "model_unavailable",
            detail=f"the {share} model-spend share for this {period} is spent",
            retry_after=window.reset_seconds,
        )


class CountExhausted(ProblemError):
    """The caller's daily count of a class is at the tier's limit, reported in the
    `X-RateLimit-*` headers."""

    def __init__(self, *, metered_class: str, window: Window) -> None:
        self.metered_class = metered_class
        self.window = window
        super().__init__(
            "allowance_exhausted",
            detail=f"this caller has used today's {metered_class} allowance of {window.limit}",
            retry_after=window.reset_seconds,
            headers=window.headers(),
        )


class ComponentCountRefusal(Protocol):
    """The limit details supplied by the component settlement ledger."""

    @property
    def metered_class(self) -> str: ...
    @property
    def limit(self) -> int: ...
    @property
    def used(self) -> int: ...
    @property
    def now(self) -> datetime: ...


def component_count_problem(refused: ComponentCountRefusal) -> CountExhausted:
    """Expose the refusing component limit and its UTC reset in the HTTP response."""
    return CountExhausted(
        metered_class=refused.metered_class,
        window=Window(
            limit=refused.limit, used=refused.used, reset_seconds=seconds_to_reset(refused.now)
        ),
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class _Add:
    """An addition to one row, made only within the row's limit."""

    caller_key: str
    metered_class: str
    day: date
    hour: int | None = None
    count: int = 0
    count_limit: int | None = None
    spend_micros: int = 0
    spend_limit_micros: int | None = None

    @property
    def row(self) -> tuple[str, str, int | None]:
        return (self.caller_key, self.metered_class, self.hour)


class _Refused(Exception):
    def __init__(self, add: _Add, used: Mapping[str, object] | None) -> None:
        self.add = add
        self.used = used


_ADD_ROW = "(%s, %s, %s::date, %s::smallint, %s::bigint, %s::bigint, %s::bigint, %s::bigint)"

# Rows are written in one order, so two statements over the same rows lock them alike. A new
# row past its limit is not inserted, and an existing one is not updated, so it is missing
# from the rows returned.
_ADD_SQL = """
INSERT INTO datasets.daily_count AS d
    (caller_key, class, day, hour, count, count_limit, spend_micros, spend_limit_micros)
SELECT w.caller_key, w.class, w.day, w.hour, w.count, w.count_limit, w.spend_micros,
       w.spend_limit_micros
  FROM (VALUES {rows}) AS w (caller_key, class, day, hour, count, count_limit, spend_micros,
                             spend_limit_micros)
 WHERE (w.count_limit IS NULL OR w.count <= w.count_limit)
   AND (w.spend_limit_micros IS NULL OR w.spend_micros <= w.spend_limit_micros)
 ORDER BY w.caller_key, w.class, w.hour NULLS FIRST
ON CONFLICT ON CONSTRAINT daily_count_window DO UPDATE
   SET count = d.count + excluded.count,
       count_limit = excluded.count_limit,
       spend_micros = d.spend_micros + excluded.spend_micros,
       spend_limit_micros = excluded.spend_limit_micros
 WHERE (excluded.count_limit IS NULL OR d.count + excluded.count <= excluded.count_limit)
   AND (excluded.spend_limit_micros IS NULL
        OR d.spend_micros + excluded.spend_micros <= excluded.spend_limit_micros)
RETURNING d.caller_key, d.class, d.hour
"""

# The share's rows and the total row, locked in `_ADD_SQL`'s order.
_SETTLE_SQL = """
WITH locked AS (
    SELECT caller_key, class, day, hour
      FROM datasets.daily_count
     WHERE class = 'spend' AND day = %s
       AND ((caller_key = %s AND (hour IS NULL OR hour = %s))
            OR (caller_key = %s AND hour IS NULL))
     ORDER BY caller_key, hour NULLS FIRST
       FOR UPDATE
)
UPDATE datasets.daily_count AS d
   SET spend_micros = greatest(0, d.spend_micros - %s + %s)
  FROM locked
 WHERE d.caller_key = locked.caller_key AND d.class = locked.class AND d.day = locked.day
   AND d.hour IS NOT DISTINCT FROM locked.hour
"""

_RELEASE_SQL = """
WITH locked AS (
    SELECT caller_key, class, day
      FROM datasets.daily_count
     WHERE caller_key = ANY(%s) AND class = %s AND day = %s AND hour IS NULL
     ORDER BY caller_key
       FOR UPDATE
)
UPDATE datasets.daily_count AS d
   SET count = greatest(0, d.count - %s)
  FROM locked
 WHERE d.caller_key = locked.caller_key AND d.class = locked.class AND d.day = locked.day
   AND d.hour IS NULL
"""


def _seconds_to_hour_end(now: datetime) -> int:
    hour_start = now.astimezone(UTC).replace(minute=0, second=0, microsecond=0)
    return max(1, math.ceil((hour_start + timedelta(hours=1) - now).total_seconds()))


class SpendLedger:
    """Reservations, corrections and daily counts over `datasets.daily_count`. See the module
    docstring."""

    def __init__(self, *, store: DatasetStore, settings: SpendSettings) -> None:
        self._store = store
        self._settings = settings

    def reserve(
        self,
        caller: V2Caller,
        max_cost_micros: int,
        *,
        parts: int = 0,
        now: datetime | None = None,
    ) -> Reservation:
        """Add `max_cost_micros` to the caller's tier rows, and `parts` to its daily `answer`
        count, all or none.

        Raises:
            CountExhausted: the `answer` count would pass the tier's daily limit.
            SpendExhausted: the share's day, the anonymous hour, or the whole day would pass
                its ceiling.
            LedgerUnavailable: the store failed or the statement timed out.
        """
        now = now or datetime.now(UTC)
        share = share_of(caller.tier)
        day = utc_day(now)
        hour = now.astimezone(UTC).hour if share is Share.ANONYMOUS else None
        daily_ceiling = (
            self._settings.anonymous_micros
            if share is Share.ANONYMOUS
            else self._settings.other_micros
        )
        adds = [
            _Add(
                caller_key=share.key,
                metered_class=SPEND_CLASS,
                day=day,
                spend_micros=max_cost_micros,
                spend_limit_micros=daily_ceiling,
            ),
            _Add(
                caller_key=TOTAL_KEY,
                metered_class=SPEND_CLASS,
                day=day,
                spend_micros=max_cost_micros,
                spend_limit_micros=self._settings.ceiling_micros,
            ),
        ]
        if hour is not None:
            adds.append(
                _Add(
                    caller_key=share.key,
                    metered_class=SPEND_CLASS,
                    day=day,
                    hour=hour,
                    spend_micros=max_cost_micros,
                    spend_limit_micros=self._settings.anonymous_hourly_micros,
                )
            )
        if parts > 0:
            adds.extend(self._count_adds(caller, parts, day))
        try:
            self._add(adds, f"reserving spend of {caller.key!r}")
        except _Refused as refused:
            raise self._refusal(refused, now, share=share) from None
        except _StoreFailed:
            raise LedgerUnavailable() from None
        return Reservation(share=share, day=day, hour=hour, amount_micros=max_cost_micros)

    def settle(self, reservation: Reservation, actual_cost_micros: int) -> bool:
        """Correct the reservation's rows, its share's and the total row, once, from the amount
        reserved to `actual_cost_micros`, charging at most the amount reserved. So no correction
        takes a row past the ceiling its reservation was admitted under. A store fault skips
        the correction, which keeps the full reservation, and returns False. Runs under the
        ledger's deadline (`CLEANUP_BOUND_S`)."""
        charged = min(actual_cost_micros, reservation.amount_micros)
        try:
            with self._transaction("settling a reservation", cleanup=True) as tx:
                tx.execute(
                    _SETTLE_SQL,
                    (
                        reservation.day,
                        reservation.share.key,
                        reservation.hour,
                        TOTAL_KEY,
                        reservation.amount_micros,
                        charged,
                    ),
                )
        except _StoreFailed:
            return False
        return True

    def count(
        self,
        caller: V2Caller,
        amount: int,
        *,
        metered_class: str = ANSWER_CLASS,
        now: datetime | None = None,
        deadline: float | None = None,
    ) -> Window | None:
        """Add `amount` to the caller's daily count of `metered_class`, for a request that calls
        no model: an answer's parts, or one `read-heavy` read. Returns the count's window when
        the tier has a daily limit, and `None` when it has none or the store could not write
        the count, which skips it.

        Under `deadline`, a `time.monotonic` instant, the borrow waits no later than the
        deadline, the count is skipped once the deadline has passed, and its statement times
        out at the deadline. So a count the caller stopped awaiting there writes nothing and
        leaves nothing running in a thread after it.

        Raises:
            CountExhausted: the count would pass the tier's daily limit.
        """
        now = now or datetime.now(UTC)
        adds = self._count_adds(caller, amount, utc_day(now), metered_class=metered_class)
        if not self._write_count(adds, now, deadline=deadline) or adds[0].count_limit is None:
            return None
        return self._read_window(adds, now)

    def count_parts(
        self,
        caller: V2Caller,
        parts: int,
        *,
        now: datetime | None = None,
        deadline: float | None = None,
    ) -> date | None:
        """Add `parts` to the caller's daily `answer` count as `count` does, and return the
        UTC day that counted them, or `None` when the count was skipped.

        Raises:
            CountExhausted: the count would pass the tier's daily limit.
        """
        now = now or datetime.now(UTC)
        day = utc_day(now)
        adds = self._count_adds(caller, parts, day)
        return day if self._write_count(adds, now, deadline=deadline) else None

    def release_parts(self, caller: V2Caller, parts: int, *, day: date) -> bool:
        """Take `parts` back from the caller's daily `answer` count of `day`, the day that
        counted them, to a floor of zero. A store fault skips the release, which keeps them
        counted, and returns False. Runs under the ledger's deadline (`CLEANUP_BOUND_S`)."""
        try:
            with self._transaction(f"releasing parts of {caller.key!r}", cleanup=True) as tx:
                tx.execute(_RELEASE_SQL, (list(caller.count_keys), ANSWER_CLASS, day, parts))
        except _StoreFailed:
            return False
        return True

    def _write_count(self, adds: Sequence[_Add], now: datetime, *, deadline: float | None) -> bool:
        """Return `False` if the store skipped the additions.

        Raises:
            CountExhausted: the count would pass the tier's daily limit.
        """
        first = adds[0]
        doing = f"counting {first.metered_class} of {first.caller_key!r}"
        try:
            self._add(adds, doing, deadline=deadline)
        except _Refused as refused:
            raise self._refusal(refused, now, share=None) from None
        except _StoreFailed:
            return False
        return True

    def _count_adds(
        self, caller: V2Caller, amount: int, day: date, *, metered_class: str = ANSWER_CLASS
    ) -> list[_Add]:
        limit = daily_limit(caller.tier, metered_class)
        return [
            _Add(
                caller_key=key,
                metered_class=metered_class,
                day=day,
                count=amount,
                count_limit=limit,
            )
            for key in caller.count_keys
        ]

    def _read_window(self, adds: Sequence[_Add], now: datetime) -> Window | None:
        windows = []
        reset = seconds_to_reset(now)
        try:
            with self._transaction("reading a daily count") as tx:
                for add in adds:
                    used = _read_row(tx, add)
                    if used is not None and add.count_limit is not None:
                        windows.append(
                            Window(
                                limit=add.count_limit,
                                used=_bigint(used, "count"),
                                reset_seconds=reset,
                            )
                        )
        except _StoreFailed:
            return None
        return min(windows, key=lambda window: window.remaining, default=None)

    @contextmanager
    def _transaction(
        self, doing: str, *, deadline: float | None = None, cleanup: bool = False
    ) -> Generator[Transaction]:
        """A transaction whose borrow and statements run under the store's borrow timeout and
        the lock and statement timeouts, all cut to the time `deadline`, a `time.monotonic`
        instant, leaves. The request's bound deadline narrows `deadline`. A `cleanup`
        transaction binds `CLEANUP_BOUND_S` from now in its place. A store fault, a timeout or
        a deadline passed before the first statement raises `_StoreFailed` after the
        transaction rolls back."""
        failed = False
        # The store cuts its borrow to the bound deadline.
        if cleanup:
            deadline = narrowed = time.monotonic() + CLEANUP_BOUND_S
        else:
            narrowed = bounded_deadline(deadline)
        bound = request_deadline(narrowed) if narrowed is not None else contextlib.nullcontext()
        try:
            with bound, self._store.transaction() as tx:
                lock_timeout, statement_timeout = LOCK_TIMEOUT, STATEMENT_TIMEOUT
                if deadline is not None:
                    left_ms = int((deadline - time.monotonic()) * 1000)
                    if left_ms <= 0:
                        raise TimeoutError("the deadline passed before the statement")
                    lock_timeout = f"{min(_LOCK_TIMEOUT_MS, left_ms)}ms"
                    statement_timeout = f"{min(_STATEMENT_TIMEOUT_MS, left_ms)}ms"
                tx.fetch_one(
                    "SELECT set_config('lock_timeout', %s, true),"
                    " set_config('statement_timeout', %s, true)",
                    (lock_timeout, statement_timeout),
                )
                yield tx
        except _Refused:
            raise
        except Exception as exc:
            logger.warning("%s failed: %s", doing, safe_diagnostics(exc))
            failed = True
        if failed:
            raise _StoreFailed

    def _add(self, adds: Sequence[_Add], doing: str, *, deadline: float | None = None) -> None:
        """Write `adds` in one statement, all or none.

        Raises:
            _Refused: an addition would pass its row's limit. Nothing is written.
            _StoreFailed: the store failed or the statement timed out.
        """
        params: list[object] = []
        for add in adds:
            params += [
                add.caller_key,
                add.metered_class,
                add.day,
                add.hour,
                add.count,
                add.count_limit,
                add.spend_micros,
                add.spend_limit_micros,
            ]
        sql = _ADD_SQL.format(rows=", ".join([_ADD_ROW] * len(adds)))
        with self._transaction(doing, deadline=deadline) as tx:
            written = {
                (str(row["caller_key"]), str(row["class"]), row["hour"])
                for row in tx.fetch_all(sql, params)
            }
            refused = [add for add in _in_refusal_order(adds) if add.row not in written]
            if not refused:
                return
            first = refused[0]
            if first.metered_class == SPEND_CLASS:
                raise _Refused(first, _read_row(tx, first))
            # A guest's subject and address share a limit. Report the tighter
            # window even when neither row admitted the request.
            counts = (
                (add, _read_row(tx, add))
                for add in refused
                if add.metered_class == first.metered_class
            )
            tightest, used = max(counts, key=lambda pair: _bigint(pair[1] or {}, "count"))
            raise _Refused(tightest, used)

    def _refusal(self, refused: _Refused, now: datetime, *, share: Share | None) -> ProblemError:
        """The problem of `refused`. A refusal by the total row reports the caller's `share`."""
        add = refused.add
        used = refused.used or {}
        if add.metered_class == SPEND_CLASS:
            hourly = add.hour is not None
            window = Window(
                limit=add.spend_limit_micros or 0,
                used=_bigint(used, "spend_micros"),
                reset_seconds=_seconds_to_hour_end(now) if hourly else seconds_to_reset(now),
            )
            if add.caller_key != TOTAL_KEY or share is None:
                share = Share.ANONYMOUS if add.caller_key == Share.ANONYMOUS.key else Share.OTHER
            return SpendExhausted(share=share, hourly=hourly, window=window)
        window = Window(
            limit=add.count_limit or 0,
            used=_bigint(used, "count"),
            reset_seconds=seconds_to_reset(now),
        )
        return CountExhausted(metered_class=add.metered_class, window=window)


class _StoreFailed(Exception):
    """The store failed or a statement timed out. The transaction rolled back."""


def _in_refusal_order(adds: Sequence[_Add]) -> list[_Add]:
    """A count before spend, and a day before an hour, so a refusal reports the window that
    lasts longest."""
    return sorted(adds, key=lambda add: (add.metered_class == SPEND_CLASS, add.hour is not None))


def _bigint(row: Mapping[str, object], column: str) -> int:
    """A bigint column of `row`, 0 when the row has none."""
    value = row.get(column, 0)
    assert isinstance(value, int)
    return value


def _read_row(tx: Transaction, add: _Add) -> Mapping[str, object] | None:
    return tx.fetch_one(
        "SELECT count, spend_micros FROM datasets.daily_count "
        "WHERE caller_key = %s AND class = %s AND day = %s AND hour IS NOT DISTINCT FROM %s",
        (add.caller_key, add.metered_class, add.day, add.hour),
    )


__all__ = [
    "ANSWER_CLASS",
    "BUILD_CLASS",
    "CITE_CLASS",
    "CLEANUP_BOUND_S",
    "COMPONENT_CLASS",
    "RATE_LIMIT_HEADERS",
    "READ_HEAVY_CLASS",
    "SPEND_CLASS",
    "TOKENLESS_COMPONENT_CLASS",
    "TOTAL_KEY",
    "WRITE_CLASS",
    "CountExhausted",
    "LedgerUnavailable",
    "Reservation",
    "Share",
    "SpendExhausted",
    "SpendLedger",
    "Window",
    "component_count_keys",
    "component_count_problem",
    "daily_limit",
    "rate_limit_headers",
    "share_of",
]
