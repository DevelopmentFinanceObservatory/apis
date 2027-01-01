"""Model spend and daily counts of `/v2`, kept in `datasets.daily_count`. Synchronous.

The most a call can cost is reserved on every row it counts under, in one statement that keeps spent
plus reserved within each ceiling, so that concurrent reservations cannot overrun. Every reservation
is settled once, in the window it names, and one never settled drops out with its slot. Where an
outcome is unknown the larger charge stands: overstating spend refuses sooner, and no reservation is
released twice. A model call runs only with its reservation, while a count without a model call that
the store cannot write is skipped.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from enum import StrEnum
from functools import cache
from typing import Protocol

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from dfo_apis.contract import document
from dfo_apis.datasets.admission.allowance import seconds_to_reset, utc_day
from dfo_apis.stores.database.component_counts import keyed_count_key
from dfo_apis.stores.database.store import DatasetStore, Transaction
from dfo_apis.v2.callers import Credential, Tier, V2Caller, mcp_address_key
from dfo_apis.v2.limits.prices import SpendSettings
from dfo_apis.v2.problems import ProblemError
from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline
from dfo_data_tools.platform.telemetry.cloud_logging import log_event
from dfo_data_tools.platform.telemetry.timings import phase
from dfo_data_tools.platform.wire.store_errors import extract_sqlstate, safe_diagnostics

logger = logging.getLogger(__name__)

# Postgres counts a statement's lock wait inside its statement timeout, so that is the two together.
_LOCK_TIMEOUT_MS = 500
_STATEMENT_TIMEOUT_MS = 550
LOCK_TIMEOUT = f"{_LOCK_TIMEOUT_MS}ms"
STATEMENT_TIMEOUT = f"{_STATEMENT_TIMEOUT_MS}ms"
# A reservation whose lock is not granted has written nothing, so it tries again: a busy instance
# can keep the total row locked past one wait.
RESERVE_WAIT_S = 2.0
_LOCK_NOT_GRANTED = "55P03"
# A borrow, a lock wait and a statement. It replaces the request's deadline, so that a settlement
# after that deadline still writes.
CLEANUP_BOUND_S = 1.0
SPEND_CLASS = "spend"
RESERVATION_SLOT_S = 120
"""It outlasts the longest answer with its settlement, so that no reservation is counted out while
its answer can still spend it.
"""
IN_FLIGHT_RETRY_S = 5
TOTAL_KEY = "tier:total"
ANSWER_CLASS = "answer"
READ_HEAVY_CLASS = "read-heavy"
BUILD_CLASS = "build"
WRITE_CLASS = "write"
COMPONENT_CLASS = "component"
CITE_CLASS = "cite"
FILE_CLASS = "file"
CALL_CLASS = "call"
ADDRESS_LIMITS = "address"
MCP_ADDRESS_LIMITS = "mcp-address"
_CONTRACT_CLASS = {
    COMPONENT_CLASS: "component_writes",
    FILE_CLASS: "file_redirects",
    SPEND_CLASS: "model_spend",
}


def allowance(metered_class: str) -> str:
    return _CONTRACT_CLASS.get(metered_class, metered_class)


class Share(StrEnum):
    """The part of the daily ceiling a tier spends from."""

    ANONYMOUS = "anonymous"
    OTHER = "other"

    @property
    def key(self) -> str:
        return f"tier:{self.value}"


NEARLY_SPENT_PERCENT = 80
_SHARED_KEYS = frozenset({TOTAL_KEY, *(share.key for share in Share)})
"""Any other spend row is one caller's."""


def share_of(tier: Tier) -> Share:
    return Share.ANONYMOUS if tier is Tier.ANONYMOUS else Share.OTHER


class _DailyLimitSettings(BaseSettings):
    """`DFO_V2_DAILY_LIMIT_SCALE` multiplies every daily limit of the contract and the daily limit
    set for an account, so a deployment used for testing can allow more than the published limits.
    The per-minute rates, the largest build, the model-spend ceiling and the cap a holder puts on
    one API key keep their values."""

    model_config = SettingsConfigDict(env_prefix="DFO_V2_", extra="ignore")

    daily_limit_scale: int = Field(default=1, ge=1, le=1_000)


@cache
def _daily_scale() -> int:
    return _DailyLimitSettings().daily_limit_scale


@cache
def tier_limits() -> dict[str, dict[str, dict[str, int]]]:
    """Each daily limit is scaled by `DFO_V2_DAILY_LIMIT_SCALE`, read once per process."""
    scale = _daily_scale()
    return {
        tier: {
            name: {
                window: value * scale if window == "day" else value
                for window, value in limits.items()
            }
            for name, limits in classes.items()
        }
        for tier, classes in document()["x-limits"].items()
        if isinstance(classes, dict)
    }


def _published(group: str, metered_class: str, window: str) -> int | None:
    return tier_limits()[group].get(allowance(metered_class), {}).get(window)


def daily_limit(tier: Tier, metered_class: str) -> int | None:
    return _published(tier.value, metered_class, "day")


def caller_limits(
    caller: V2Caller, metered_class: str, window: str
) -> tuple[tuple[str, int | None], ...]:
    """Each key that counts the caller's requests, with its limit. Every key must have room.

    A key of an account with more than the published `call` limit has its other limits raised in
    proportion, under keys apart from the website token's. An anonymous caller counts as a visitor
    and in the total of its address. A caller known by address alone is one visitor, apart from the
    total, so that guests there do not use its allowance.
    """
    published = _published(caller.tier.value, metered_class, window)
    if (account := caller.keyed) is not None:
        own = account.daily_limit if window == "day" else account.rate_limit
        if own is not None and window == "day":
            own *= _daily_scale()
        if metered_class == CALL_CLASS:
            return ((account.account, published if own is None else own),)
        calls = _published(caller.tier.value, CALL_CLASS, window)
        if published is not None and own is not None and calls is not None and own > calls:
            return ((keyed_count_key(account.account), -(-published * own // calls)),)
        return ((caller.key, published),)
    address = caller.address if caller.anonymous else None
    if address is None:
        return ((caller.key, published),)
    if caller.credential is Credential.MCP_ADDRESS:
        shared = _published(MCP_ADDRESS_LIMITS, metered_class, window)
        return ((address, published),) if shared is None else ((mcp_address_key(address), shared),)
    total = _published(ADDRESS_LIMITS, metered_class, window)
    if total is None:
        return tuple((key, published) for key in dict.fromkeys((caller.key, address)))
    visitor = f"visitor {address}" if caller.key == address else caller.key
    return ((visitor, published), (address, total))


def key_count_key(key_id: str) -> str:
    return f"key:{key_id}"


def component_count_keys(caller: V2Caller, *, cite: bool) -> tuple[tuple[str, str, int], ...]:
    classes = (COMPONENT_CLASS, CITE_CLASS) if cite else (COMPONENT_CLASS,)
    return tuple(
        (key, metered_class, limit)
        for metered_class in classes
        for key, limit in caller_limits(caller, metered_class, "day")
        if limit is not None
    )


RATE_LIMIT_HEADERS = ("X-RateLimit-Limit", "X-RateLimit-Remaining", "X-RateLimit-Reset")
"""The composed app's CORS layer exposes these to browser scripts."""


def rate_limit_headers(*, limit: int, remaining: int, reset_seconds: int) -> dict[str, str]:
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


class Settled(StrEnum):
    """How a settlement ended (`SpendLedger.settle`): `written`; `refused`, a store fault
    before its commit was sent, so nothing was written; `ambiguous`, a fault while its commit
    was sent, so it may have been written; `broken`, a reservation with no rows."""

    WRITTEN = "written"
    REFUSED = "refused"
    AMBIGUOUS = "ambiguous"
    BROKEN = "broken"


@dataclass(frozen=True, slots=True, kw_only=True)
class Reservation:
    """Spend reserved on a share's rows, the total row and the caller's rows. A `spent` one joined
    the spent total when made, and its settlement gives back what the calls did not cost.
    """

    share: Share
    day: date
    hour: int | None
    amount_micros: int
    slots: tuple[tuple[str, int | None, int], ...] = ()
    spent: bool = False

    def held_on(self, caller_key: str, day: date, hour: int | None) -> int:
        rows = {(key, window) for key, window, _ in self.slots}
        return self.amount_micros if day == self.day and (caller_key, hour) in rows else 0


class LedgerUnavailable(ProblemError):
    def __init__(self) -> None:
        super().__init__(
            "model_unavailable", detail="model spend could not be recorded; retry shortly"
        )


_STILL_SERVED = (
    "Stored answers, parts whose text is a publisher's code, a base with its edits, and stored "
    "datasets, files and charts are still served."
)


class _SpendRefused(ProblemError):
    """A question refused by a limit on model spend. Open reservations (`in_flight`) settle within
    seconds, and otherwise the limit is spent for its window.
    """

    refused_by: str

    def __init__(
        self,
        *,
        whose: str,
        cause: str,
        hourly: bool,
        retry_after: int,
        in_flight: bool,
        share: Share,
    ) -> None:
        self.share = share
        self.hourly = hourly
        self.in_flight = in_flight
        period = "clock hour" if hourly else "UTC day"
        if in_flight:
            super().__init__(
                "model_unavailable",
                detail=f"{whose} model spend for this {period} is reserved by answers in "
                "progress; retry shortly",
                retry_after=IN_FLIGHT_RETRY_S,
                cause="spend_in_flight",
            )
            return
        account = " Sign in or send an API key to ask now." if share is Share.ANONYMOUS else ""
        super().__init__(
            "allowance_exhausted",
            detail=f"{whose} model spend for this {period} is used, so a new question in words "
            f"waits until it starts again. {_STILL_SERVED}{account}",
            retry_after=retry_after,
            cause=cause,
            params={"allowance": allowance(SPEND_CLASS)},
        )


class SpendExhausted(_SpendRefused):
    """A share's spend, or the whole day's, would pass its ceiling."""

    refused_by = "share"

    def __init__(
        self, *, share: Share, hourly: bool, window: Window, in_flight: bool = False
    ) -> None:
        self.window = window
        callers = "callers without an account" if share is Share.ANONYMOUS else "accounts"
        super().__init__(
            whose=f"The part that all {callers} share of",
            cause="spend_share_spent",
            hourly=hourly,
            retry_after=window.reset_seconds,
            in_flight=in_flight,
            share=share,
        )


class CallerSpendExhausted(_SpendRefused):
    """The response does not state the amounts."""

    refused_by = "caller"

    def __init__(
        self, *, share: Share, reset_seconds: int, in_flight: bool, hourly: bool = False
    ) -> None:
        caller = "address" if share is Share.ANONYMOUS else "account"
        super().__init__(
            whose=f"The part that one {caller} has of",
            cause="spend_caller_spent",
            hourly=hourly,
            retry_after=reset_seconds,
            in_flight=in_flight,
            share=share,
        )


class CountExhausted(ProblemError):
    """`params.allowance` names the class as the contract does."""

    def __init__(self, *, metered_class: str, window: Window) -> None:
        self.metered_class = metered_class
        self.window = window
        super().__init__(
            "allowance_exhausted",
            detail=f"today's {metered_class} allowance of {window.limit} is used",
            retry_after=window.reset_seconds,
            params={"allowance": allowance(metered_class)},
            headers=window.headers(),
        )


class ComponentCountRefusal(Protocol):
    @property
    def metered_class(self) -> str: ...
    @property
    def limit(self) -> int: ...
    @property
    def used(self) -> int: ...
    @property
    def now(self) -> datetime: ...


def component_count_problem(refused: ComponentCountRefusal) -> CountExhausted:
    return CountExhausted(
        metered_class=refused.metered_class,
        window=Window(
            limit=refused.limit, used=refused.used, reset_seconds=seconds_to_reset(refused.now)
        ),
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class _Add:
    caller_key: str
    metered_class: str
    day: date
    hour: int | None = None
    count: int = 0
    count_limit: int | None = None
    reserve_micros: int = 0
    spend_micros: int = 0
    spend_limit_micros: int | None = None
    held_micros: int = 0
    """What the row has for the same answer already, which its limit leaves room for."""

    @property
    def row(self) -> tuple[str, str, int | None]:
        return (self.caller_key, self.metered_class, self.hour)


class _Refused(Exception):
    def __init__(self, add: _Add, used: Mapping[str, object] | None) -> None:
        self.add = add
        self.used = used


_ADD_ROW = (
    "(%s, %s, %s::date, %s::smallint, %s::bigint, %s::bigint, %s::bigint, %s::bigint,"
    " %s::bigint, %s::bigint)"
)

# A row ahead of `{slot}`, moved there by an instance whose clock runs ahead, counts both slots.
_LIVE_RESERVED = """CASE WHEN {row}.reserved_slot >= {slot}
          THEN {row}.reserved_micros + {row}.prior_reserved_micros
          WHEN {row}.reserved_slot = {slot} - 1 THEN {row}.reserved_micros
          ELSE 0 END"""

# Rows are written in one order, so two statements over the same rows lock them alike. A row past
# its limit is missing from the rows returned. Every expression of the update reads the row as it
# was.
_ADD_SQL = """
INSERT INTO datasets.daily_count AS d
    (caller_key, class, day, hour, count, count_limit, reserved_micros, spend_micros,
     spend_limit_micros, reserved_slot)
SELECT w.caller_key, w.class, w.day, w.hour, w.count, w.count_limit, w.reserve_micros,
       w.spend_micros, w.spend_limit_micros, w.slot
  FROM (VALUES {rows}) AS w (caller_key, class, day, hour, count, count_limit, reserve_micros,
                             spend_micros, spend_limit_micros, slot)
 WHERE (w.count_limit IS NULL OR w.count <= w.count_limit)
   AND (w.spend_limit_micros IS NULL
        OR w.reserve_micros + w.spend_micros <= w.spend_limit_micros)
 ORDER BY w.caller_key, w.class, w.hour NULLS FIRST
ON CONFLICT ON CONSTRAINT daily_count_window DO UPDATE
   SET count = d.count + excluded.count,
       count_limit = excluded.count_limit,
       spend_micros = d.spend_micros + excluded.spend_micros,
       reserved_micros = excluded.reserved_micros
           + CASE WHEN d.reserved_slot >= excluded.reserved_slot THEN d.reserved_micros
                  ELSE 0 END,
       prior_reserved_micros = CASE
           WHEN d.reserved_slot >= excluded.reserved_slot THEN d.prior_reserved_micros
           WHEN d.reserved_slot = excluded.reserved_slot - 1 THEN d.reserved_micros
           ELSE 0 END,
       reserved_slot = greatest(d.reserved_slot, excluded.reserved_slot),
       spend_limit_micros = excluded.spend_limit_micros
 WHERE (excluded.count_limit IS NULL OR d.count + excluded.count <= excluded.count_limit)
   AND (excluded.spend_limit_micros IS NULL
        OR d.spend_micros + {live} + excluded.reserved_micros + excluded.spend_micros
           <= excluded.spend_limit_micros)
RETURNING d.caller_key, d.class, d.hour, d.reserved_slot, d.spend_micros, d.spend_limit_micros
"""

_SETTLE_ROW = "(%s::text, %s::smallint, %s::bigint, %s::bigint)"

# Locked in `_ADD_SQL`'s order. The released amount leaves its slot, or nothing once that slot is
# counted out. `short` marks a slot that held less, and the floor of zero keeps the row valid.
_SETTLE_SQL = """
WITH made (caller_key, hour, slot, spend_change) AS (VALUES {rows}),
locked AS (
    SELECT d.caller_key, d.class, d.day, d.hour, made.slot, made.spend_change,
           d.reserved_slot AS was_slot,
           d.reserved_micros AS was_reserved, d.prior_reserved_micros AS was_prior
      FROM datasets.daily_count AS d
      JOIN made ON d.caller_key = made.caller_key AND d.hour IS NOT DISTINCT FROM made.hour
     WHERE d.class = 'spend' AND d.day = %s
     ORDER BY d.caller_key, d.hour NULLS FIRST
       FOR UPDATE OF d
)
UPDATE datasets.daily_count AS d
   SET spend_micros = d.spend_micros + locked.spend_change,
       reserved_micros = CASE WHEN d.reserved_slot = locked.slot
                              THEN greatest(0, d.reserved_micros - %s)
                              ELSE d.reserved_micros END,
       prior_reserved_micros = CASE WHEN d.reserved_slot = locked.slot + 1
                                    THEN greatest(0, d.prior_reserved_micros - %s)
                                    ELSE d.prior_reserved_micros END
  FROM locked
 WHERE d.caller_key = locked.caller_key AND d.class = locked.class AND d.day = locked.day
   AND d.hour IS NOT DISTINCT FROM locked.hour
RETURNING d.caller_key, d.hour, d.spend_micros, d.spend_limit_micros,
          (locked.was_slot = locked.slot AND locked.was_reserved < %s)
          OR (locked.was_slot = locked.slot + 1 AND locked.was_prior < %s) AS short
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


_READ_CALLS_SQL = (
    "SELECT caller_key, count FROM datasets.daily_count"
    " WHERE caller_key = ANY(%s) AND class = %s AND day = %s AND hour IS NULL"
)
# Rows are locked in `_ADD_SQL`'s order.
_RESET_CALLS_SQL = """
WITH locked AS (
    SELECT caller_key, class, day
      FROM datasets.daily_count
     WHERE caller_key = ANY(%s) AND class <> %s AND day = %s AND hour IS NULL
     ORDER BY caller_key, class
       FOR UPDATE
)
UPDATE datasets.daily_count AS d
   SET count = 0
  FROM locked
 WHERE d.caller_key = locked.caller_key AND d.class = locked.class AND d.day = locked.day
   AND d.hour IS NULL
"""


def _counts_unavailable() -> ProblemError:
    return ProblemError("upstream_unavailable", detail="The counts could not be read or written.")


def reservation_slot(now: datetime) -> int:
    return int(now.timestamp()) // RESERVATION_SLOT_S


def _seconds_to_hour_end(now: datetime) -> int:
    hour_start = now.astimezone(UTC).replace(minute=0, second=0, microsecond=0)
    return max(1, math.ceil((hour_start + timedelta(hours=1) - now).total_seconds()))


class SpendLedger:
    def __init__(self, *, store: DatasetStore, settings: SpendSettings) -> None:
        self._store = store
        self._settings = settings

    def reserve(
        self,
        caller: V2Caller,
        max_cost_micros: int,
        *,
        parts: int = 0,
        spent: bool = False,
        held: Sequence[Reservation] = (),
        now: datetime | None = None,
    ) -> Reservation:
        """Add `max_cost_micros` to the caller's rows, and `parts` to its daily `answer` count, all
        or none.

        A caller's cap admits while the rest of the row is below it, and does not count this
        answer's `held`. A `spent` reservation is never counted out, which suits a service call,
        since nothing closes it.

        Raises `CountExhausted`, `SpendExhausted`, `CallerSpendExhausted` and `LedgerUnavailable`.
        """
        now = now or datetime.now(UTC)
        amounts = {"spend_micros" if spent else "reserve_micros": max_cost_micros}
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
                **amounts,
                spend_limit_micros=daily_ceiling,
            ),
            _Add(
                caller_key=TOTAL_KEY,
                metered_class=SPEND_CLASS,
                day=day,
                **amounts,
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
                    **amounts,
                    spend_limit_micros=self._settings.anonymous_hourly_micros,
                )
            )
        for window, cap in self._caller_caps(caller, hour):
            for key in caller.spend_keys if window is None else caller.hourly_spend_keys:
                held_micros = sum(each.held_on(key, day, window) for each in held)
                adds.append(
                    _Add(
                        caller_key=key,
                        metered_class=SPEND_CLASS,
                        day=day,
                        hour=window,
                        **amounts,
                        # Admits the answer while the rest of the row is below the cap.
                        spend_limit_micros=cap - 1 + held_micros + max_cost_micros,
                        held_micros=held_micros,
                    )
                )
        if parts > 0:
            adds.extend(self._count_adds(caller, parts, day))
        last_try = time.monotonic() + RESERVE_WAIT_S
        slots = None
        while slots is None:
            try:
                slots = self._add(adds, f"reserving spend of {caller.key!r}", now=now)
            except _Refused as refused:
                raise self._refusal(refused, now, share=share) from None
            except _StoreFailed as failed:
                if not failed.lock_not_granted or time.monotonic() >= last_try:
                    raise LedgerUnavailable() from None
        return Reservation(
            share=share,
            day=day,
            hour=hour,
            amount_micros=max_cost_micros,
            slots=slots,
            spent=spent,
        )

    def _caller_caps(self, caller: V2Caller, hour: int | None) -> list[tuple[int | None, int]]:
        settings = self._settings
        if caller.tier is Tier.FIRST_PARTY:
            return []
        mcp = caller.credential is Credential.MCP_ADDRESS
        daily = settings.mcp_address_fraction if mcp else settings.caller_fraction
        share = settings.anonymous_micros if caller.anonymous else settings.other_micros
        caps = [(None, share, daily)]
        if hour is not None:
            caps.append((hour, settings.anonymous_hourly_micros, settings.caller_hourly_fraction))
        return [
            (window, max(1, int(amount * fraction)))
            for window, amount, fraction in caps
            if fraction < 1
        ]

    def settle(
        self,
        reservation: Reservation,
        actual_cost_micros: int,
        *,
        failed_micros: int = 0,
        release: bool = True,
    ) -> Settled:
        """Close the reservation on every row once: release it and add the actual cost, at most the
        amount reserved. `failed_micros` is kept off the caller's rows.

        Without `release`, only the charge is added, as a retry after an attempt that may have
        committed must, so that nothing is released twice. A fault while the commit was sent may
        have written it.
        """
        amount = reservation.amount_micros
        if not reservation.slots:
            logger.error(
                "a reservation came back without its rows, so it is not settled",
                extra={"spend_reserved_micros": amount},
            )
            return Settled.BROKEN
        charged = min(actual_cost_micros, amount)
        own = max(0, charged - failed_micros)
        counted = amount if reservation.spent else 0
        released = 0 if reservation.spent or not release else amount
        params: list[object] = []
        for key, hour, slot in reservation.slots:
            cost = charged if key in _SHARED_KEYS else own
            params += [key, hour, slot, cost - counted]
        params += [reservation.day, released, released, released, released]
        sql = _SETTLE_SQL.format(rows=", ".join([_SETTLE_ROW] * len(reservation.slots)))
        try:
            with self._transaction("settling a reservation", cleanup=True) as tx:
                rows = tx.fetch_all(sql, params)
        except _StoreFailed as failed:
            return Settled.AMBIGUOUS if failed.committing else Settled.REFUSED
        _note_nearly_spent(rows, charged - counted)
        if short := [(row["caller_key"], row["hour"]) for row in rows if row["short"]]:
            logger.error(
                "a settlement released more than its slot held",
                extra={"spend_released_micros": released, "spend_short_rows": short},
            )
        return Settled.WRITTEN

    def take(
        self,
        caller: V2Caller,
        amount: int,
        *,
        metered_class: str = ANSWER_CLASS,
        now: datetime | None = None,
        deadline: float | None = None,
    ) -> date | None:
        """Add `amount` to the daily count, returning the day for `give_back`, or `None` when
        skipped.

        Under `deadline`, a count the caller stopped awaiting writes nothing and leaves no thread
        running. Raises `CountExhausted`.
        """
        now = now or datetime.now(UTC)
        day = utc_day(now)
        adds = self._count_adds(caller, amount, day, metered_class=metered_class)
        return day if self._write_count(adds, now, deadline=deadline) else None

    def give_back(
        self, caller: V2Caller, amount: int, *, day: date, metered_class: str = ANSWER_CLASS
    ) -> bool:
        """A store fault skips the release, which keeps it counted, and returns False."""
        try:
            with self._transaction(
                f"releasing {metered_class} of {caller.key!r}", cleanup=True
            ) as tx:
                keys = [key for key, _ in caller_limits(caller, metered_class, "day")]
                tx.execute(_RELEASE_SQL, (keys, metered_class, day, amount))
        except _StoreFailed:
            return False
        return True

    def count_call(self, caller: V2Caller, *, now: datetime | None = None) -> None:
        """One statement writes the account's count and the key's, so a refused call counts in
        neither. Raises `CountExhausted`.
        """
        keyed = caller.keyed
        if keyed is None:
            return
        now = now or datetime.now(UTC)
        day = utc_day(now)
        limits = [*caller_limits(caller, CALL_CLASS, "day")]
        if keyed.key_daily_limit is not None:
            limits.append((key_count_key(keyed.key_id), keyed.key_daily_limit))
        adds = [
            _Add(caller_key=key, metered_class=CALL_CLASS, day=day, count=1, count_limit=limit)
            for key, limit in limits
        ]
        self._write_count(adds, now, deadline=None)

    def calls_today(
        self, caller_keys: Sequence[str], *, now: datetime | None = None
    ) -> dict[str, int]:
        """Raises `ProblemError` (`upstream_unavailable`)."""
        day = utc_day(now or datetime.now(UTC))
        try:
            with self._transaction("reading call counts") as tx:
                rows = tx.fetch_all(_READ_CALLS_SQL, (list(caller_keys), CALL_CLASS, day))
        except _StoreFailed:
            raise _counts_unavailable() from None
        return {str(row["caller_key"]): _bigint(row, "count") for row in rows}

    def reset_calls(self, caller_keys: Sequence[str], *, now: datetime | None = None) -> None:
        """Also zeroes an account's other class counts, its keys' separate rows included. Model
        spend stays. Raises `ProblemError`.
        """
        rows = [*caller_keys, *(keyed_count_key(key) for key in caller_keys)]
        day = utc_day(now or datetime.now(UTC))
        try:
            with self._transaction("resetting call counts") as tx:
                tx.execute(_RESET_CALLS_SQL, (rows, SPEND_CLASS, day))
        except _StoreFailed:
            raise _counts_unavailable() from None

    def _write_count(self, adds: Sequence[_Add], now: datetime, *, deadline: float | None) -> bool:
        """`False` if the store skipped the additions. Raises `CountExhausted`."""
        first = adds[0]
        doing = f"counting {first.metered_class} of {first.caller_key!r}"
        try:
            self._add(adds, doing, now=now, deadline=deadline)
        except _Refused as refused:
            raise self._refusal(refused, now, share=None) from None
        except _StoreFailed:
            return False
        return True

    def _count_adds(
        self, caller: V2Caller, amount: int, day: date, *, metered_class: str = ANSWER_CLASS
    ) -> list[_Add]:
        return [
            _Add(
                caller_key=key,
                metered_class=metered_class,
                day=day,
                count=amount,
                count_limit=limit,
            )
            for key, limit in caller_limits(caller, metered_class, "day")
        ]

    @contextmanager
    def _transaction(
        self, doing: str, *, deadline: float | None = None, cleanup: bool = False
    ) -> Generator[Transaction]:
        """A transaction under the ledger's timeouts, cut to `deadline`.

        A `cleanup` one replaces the request's deadline with `CLEANUP_BOUND_S`. A fault while the
        commit is sent raises `_StoreFailed` with `committing`, since it may have landed.
        """
        failed = committing = lock_not_granted = False
        if cleanup:
            deadline = narrowed = time.monotonic() + CLEANUP_BOUND_S
        else:
            narrowed = bounded_deadline(deadline)
        try:
            with phase("ledger"), self._store.transaction(deadline=narrowed) as tx:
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
                committing = True
        except _Refused:
            raise
        except Exception as exc:
            logger.warning("%s failed: %s", doing, safe_diagnostics(exc))
            failed = True
            lock_not_granted = extract_sqlstate(exc) == _LOCK_NOT_GRANTED
        if failed:
            raise _StoreFailed(committing=committing, lock_not_granted=lock_not_granted)

    def _add(
        self,
        adds: Sequence[_Add],
        doing: str,
        *,
        now: datetime,
        deadline: float | None = None,
    ) -> tuple[tuple[str, int | None, int], ...]:
        """Write `adds` in one statement, all or none. Raises `_Refused` and `_StoreFailed`."""
        slot = reservation_slot(now)
        params: list[object] = []
        for add in adds:
            params += [
                add.caller_key,
                add.metered_class,
                add.day,
                add.hour,
                add.count,
                add.count_limit,
                add.reserve_micros,
                add.spend_micros,
                add.spend_limit_micros,
                slot,
            ]
        sql = _ADD_SQL.format(
            rows=", ".join([_ADD_ROW] * len(adds)),
            live=_LIVE_RESERVED.format(row="d", slot="excluded.reserved_slot"),
        )
        with self._transaction(doing, deadline=deadline) as tx:
            returned = tx.fetch_all(sql, params)
            written = {(str(row["caller_key"]), str(row["class"]), row["hour"]) for row in returned}
            refused = [add for add in _in_refusal_order(adds) if add.row not in written]
            if not refused:
                _note_nearly_spent(returned, adds[0].spend_micros)
                return tuple(
                    (str(row["caller_key"]), _hour(row), _bigint(row, "reserved_slot"))
                    for row in returned
                    if row["class"] == SPEND_CLASS
                )
            first = refused[0]
            if first.metered_class == SPEND_CLASS:
                # A row whose spent total alone refuses is reported before one that open
                # reservations refused, since a retry clears only the second.
                read = [(add, _read_row(tx, add, slot=slot)) for add in refused]
                spent = [pair for pair in read if not _in_flight(*pair)]
                raise _Refused(*(spent or read)[0])
            # A caller can be counted in two rows. Report the one with less left.
            counts = (
                (add, _read_row(tx, add, slot=slot))
                for add in refused
                if add.metered_class == first.metered_class
            )
            tightest, used = min(
                counts,
                key=lambda pair: (pair[0].count_limit or 0) - _bigint(pair[1] or {}, "count"),
            )
            raise _Refused(tightest, used)

    def _refusal(self, refused: _Refused, now: datetime, *, share: Share | None) -> ProblemError:
        add = refused.add
        used = refused.used or {}
        if add.metered_class == SPEND_CLASS:
            in_flight = _in_flight(add, used)
            hourly = add.hour is not None
            reset_seconds = _seconds_to_hour_end(now) if hourly else seconds_to_reset(now)
            if add.caller_key not in _SHARED_KEYS:
                assert share is not None
                return CallerSpendExhausted(
                    share=share,
                    reset_seconds=reset_seconds,
                    in_flight=in_flight,
                    hourly=hourly,
                )
            limit = add.spend_limit_micros or 0
            spent = _bigint(used, "spend_micros")
            window = Window(
                limit=limit,
                used=spent + _bigint(used, "reserved_micros"),
                reset_seconds=reset_seconds,
            )
            if add.caller_key != TOTAL_KEY or share is None:
                share = Share.ANONYMOUS if add.caller_key == Share.ANONYMOUS.key else Share.OTHER
            return SpendExhausted(share=share, hourly=hourly, window=window, in_flight=in_flight)
        window = Window(
            limit=add.count_limit or 0,
            used=_bigint(used, "count"),
            reset_seconds=seconds_to_reset(now),
        )
        return CountExhausted(metered_class=add.metered_class, window=window)


class _StoreFailed(Exception):
    """`committing` means it may have committed. With `lock_not_granted` nothing was written."""

    def __init__(self, *, committing: bool = False, lock_not_granted: bool = False) -> None:
        super().__init__()
        self.committing = committing
        self.lock_not_granted = lock_not_granted


def _in_flight(add: _Add, used: Mapping[str, object] | None) -> bool:
    spent = _bigint(used or {}, "spend_micros") + add.held_micros
    return spent + add.reserve_micros + add.spend_micros <= (add.spend_limit_micros or 0)


def _note_nearly_spent(rows: Sequence[Mapping[str, object]], change: int) -> None:
    """Logged once a window across instances, since the row's lock orders the changes."""
    for row in rows:
        if row["caller_key"] not in _SHARED_KEYS:
            continue
        spent, limit = _bigint(row, "spend_micros"), _bigint(row, "spend_limit_micros")
        part = limit * NEARLY_SPENT_PERCENT
        if (spent - change) * 100 < part <= spent * 100:
            log_event(
                logger,
                logging.WARNING,
                "spend_share_nearly_spent",
                share=str(row["caller_key"]).removeprefix("tier:"),
                window="day" if row["hour"] is None else "hour",
                spent_micros=spent,
                limit_micros=limit,
            )


def _in_refusal_order(adds: Sequence[_Add]) -> list[_Add]:
    """A count before spend and a day before an hour, so a refusal reports the longest window."""
    return sorted(adds, key=lambda add: (add.metered_class == SPEND_CLASS, add.hour is not None))


def _bigint(row: Mapping[str, object], column: str) -> int:
    value = row.get(column, 0)
    assert isinstance(value, int)
    return value


def _hour(row: Mapping[str, object]) -> int | None:
    hour = row["hour"]
    assert hour is None or isinstance(hour, int)
    return hour


_READ_ROW_SQL = (
    "SELECT count, spend_micros, "
    + _LIVE_RESERVED.format(row="r", slot="%s::bigint")
    + " AS reserved_micros FROM datasets.daily_count AS r WHERE caller_key = %s"
    " AND class = %s AND day = %s AND hour IS NOT DISTINCT FROM %s"
)


def _read_row(tx: Transaction, add: _Add, *, slot: int) -> Mapping[str, object] | None:
    return tx.fetch_one(
        _READ_ROW_SQL, (slot, slot, add.caller_key, add.metered_class, add.day, add.hour)
    )


__all__ = [
    "ANSWER_CLASS",
    "BUILD_CLASS",
    "CALL_CLASS",
    "CITE_CLASS",
    "CLEANUP_BOUND_S",
    "COMPONENT_CLASS",
    "FILE_CLASS",
    "IN_FLIGHT_RETRY_S",
    "RATE_LIMIT_HEADERS",
    "READ_HEAVY_CLASS",
    "RESERVATION_SLOT_S",
    "SPEND_CLASS",
    "TOTAL_KEY",
    "WRITE_CLASS",
    "CallerSpendExhausted",
    "CountExhausted",
    "LedgerUnavailable",
    "Reservation",
    "Settled",
    "Share",
    "SpendExhausted",
    "SpendLedger",
    "Window",
    "caller_limits",
    "component_count_keys",
    "component_count_problem",
    "daily_limit",
    "rate_limit_headers",
    "reservation_slot",
    "share_of",
    "tier_limits",
]
