"""Spend reservations, corrections and daily counts (`dfo_apis.v2.limits.ledger`) against a
migrated Postgres clone."""

from __future__ import annotations

import asyncio
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

import httpx
import pytest
from google.genai import errors

from dfo_apis.contract import code_rules
from dfo_apis.maintenance.upkeep import delete_aged_daily_counts
from dfo_apis.search.runtime import config as search_config
from dfo_apis.search.runtime.errors import LLMInfraError
from dfo_apis.stores.database.component_counts import keyed_count_key
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_apis.v2.api_keys import KeyedAccount
from dfo_apis.v2.callers import Credential, Tier, V2Caller
from dfo_apis.v2.limits import ledger as ledger_module
from dfo_apis.v2.limits import spend as spend_module
from dfo_apis.v2.limits.ledger import (
    IN_FLIGHT_RETRY_S,
    RESERVATION_SLOT_S,
    CallerSpendExhausted,
    CountExhausted,
    LedgerUnavailable,
    Settled,
    SpendExhausted,
    SpendLedger,
    key_count_key,
)
from dfo_apis.v2.limits.prices import SpendSettings
from dfo_apis.v2.limits.spend import SERVICE_CALLER, RequestSpend
from dfo_apis.v2.limits.stages import answer_reserve_micros
from dfo_data_tools.platform.runtime.request_deadline import request_deadline
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    connect_live,
    connect_live_as,
    live_database,  # noqa: F401 (fixture)
)
from tests.apis.v2.limits.test_prices import _caller
from tests.apis.v2.limits.test_spend import _Answer, _ask, _Gemini, _llm

pytestmark = [
    pytest.mark.live,
    pytest.mark.usefixtures("live_database"),
    pytest.mark.skipif(not SERVER_DSN, reason="set DFO_DATASET_STORE_LIVE_DSN to run live tests"),
]

_RUNTIME = os.environ.get("DATASET_STORE_RUNTIME_DB_USER")
_ANONYMOUS = V2Caller(tier=Tier.ANONYMOUS, key="ip:" + "a" * 32)
_SIGNED_IN = V2Caller(tier=Tier.SIGNED_IN, key="user:" + "b" * 32)
# US$1 a day: 600,000 micro-USD for signed-in and first-party callers, 400,000 for anonymous
# ones and 66,666 of that in one clock hour. A fraction of 1 sets no cap on one caller, so a
# single caller can fill a share.
_UNCAPPED = {"caller_fraction": Decimal(1), "caller_hourly_fraction": Decimal(1)}
_SETTINGS = SpendSettings(ceiling_usd=Decimal(1), **_UNCAPPED)
_NOON = datetime(2026, 12, 14, 12, 0, tzinfo=UTC)


@pytest.fixture
def store():
    pool = ConnectionPool(connect=connect_live_as(_RUNTIME) if _RUNTIME else connect_live, size=8)
    try:
        yield LiveDatasetStore(connections=pool)
    finally:
        pool.close_all()


@pytest.fixture
def ledger(store):
    return SpendLedger(store=store, settings=_SETTINGS)


def _spend(store, share: str, day: str, hour: int | None = None) -> int | None:
    """What the row has spent and reserved together."""
    with store.transaction() as tx:
        row = tx.fetch_one(
            "SELECT spend_micros + reserved_micros + prior_reserved_micros AS spend_micros"
            " FROM datasets.daily_count WHERE caller_key = %s "
            "AND class = 'spend' AND day = %s::date AND hour IS NOT DISTINCT FROM %s::smallint",
            (f"tier:{share}", day, hour),
        )
    return None if row is None else row["spend_micros"]


def _count(store, key: str, *, day: str | None = None) -> int | None:
    with store.transaction() as tx:
        row = tx.fetch_one(
            "SELECT count FROM datasets.daily_count WHERE caller_key = %s AND class = 'answer'"
            " AND (%s::date IS NULL OR day = %s::date)",
            (key, day, day),
        )
    return None if row is None else row["count"]


def test_a_call_costing_more_than_an_average_answer_is_corrected_to_its_cost(ledger, store):
    average = ledger.reserve(_SIGNED_IN, 20_000, now=_NOON)
    ledger.settle(average, 3_000)
    costly = ledger.reserve(_SIGNED_IN, 500_000, now=_NOON)
    assert _spend(store, "other", "2026-12-14") == 503_000 <= _SETTINGS.other_micros
    ledger.settle(costly, 450_000)
    assert _spend(store, "other", "2026-12-14") == 453_000 <= _SETTINGS.other_micros
    assert _spend(store, "total", "2026-12-14") == 453_000


def test_a_split_changed_during_the_day_still_holds_the_day_to_the_ceiling(store):
    """US$6 reserved under a 40/60 split fills the signed-in share of a US$10 day. US$5 for
    anonymous callers under a 50/50 split fits that share, and the total row refuses it."""
    split = {
        "ceiling_usd": Decimal(10),
        "anonymous_hourly_fraction": Decimal(1),
        **_UNCAPPED,
    }
    forty = SpendLedger(store=store, settings=SpendSettings(**split))
    fifty = SpendLedger(
        store=store, settings=SpendSettings(**split, anonymous_share=Decimal("0.5"))
    )
    forty.reserve(_SIGNED_IN, 6_000_000, now=_NOON)
    with pytest.raises(SpendExhausted) as refused:
        fifty.reserve(_ANONYMOUS, 5_000_000, now=_NOON)
    assert (refused.value.share, refused.value.hourly) == ("anonymous", False)
    assert (refused.value.window.limit, refused.value.window.used) == (10_000_000, 6_000_000)
    assert _spend(store, "anonymous", "2026-12-14") is None
    assert _spend(store, "total", "2026-12-14") == 6_000_000


def test_a_settlement_and_a_release_after_the_request_deadline_still_write(ledger, store):
    """Cleanup binds its own deadline, so one run after the request's has passed writes."""
    reservation = ledger.reserve(_SIGNED_IN, 5_000, parts=3, now=_NOON)
    with request_deadline(time.monotonic() - 1):
        ledger.settle(reservation, 1_000)
        ledger.give_back(_SIGNED_IN, 2, day=date(2026, 12, 14))
    assert _spend(store, "other", "2026-12-14") == 1_000
    assert _spend(store, "total", "2026-12-14") == 1_000
    assert _count(store, _SIGNED_IN.key) == 1


def test_a_settlement_past_its_reservation_charges_the_reservation(ledger, store):
    """A cost above the reservation is a broken bound; the row is charged the reservation, so
    it never passes the ceiling the reservation was admitted under."""
    reservation = ledger.reserve(_SIGNED_IN, 590_000, now=_NOON)
    ledger.settle(reservation, 700_000)
    assert _spend(store, "other", "2026-12-14") == 590_000 <= _SETTINGS.other_micros


def test_a_retry_reserves_again_and_an_unknown_outcome_keeps_its_reservation(ledger, store):
    first = ledger.reserve(_ANONYMOUS, 30_000, now=_NOON)
    retry = ledger.reserve(_ANONYMOUS, 30_000, now=_NOON)
    ledger.settle(retry, 1_000)
    assert first.amount_micros == 30_000
    assert _spend(store, "anonymous", "2026-12-14") == 31_000 <= _SETTINGS.anonymous_micros
    assert (
        _spend(store, "anonymous", "2026-12-14", 12) == 31_000 <= _SETTINGS.anonymous_hourly_micros
    )
    # The hour holds 66,666: the kept reservation and the retry's cost leave no room for a
    # third maximum of 40,000.
    with pytest.raises(SpendExhausted) as refused:
        ledger.reserve(_ANONYMOUS, 40_000, now=_NOON)
    assert refused.value.hourly
    assert refused.value.window.remaining == 66_666 - 31_000


def test_a_call_spanning_midnight_is_corrected_in_the_day_it_reserved(ledger, store):
    before = datetime(2026, 12, 14, 23, 59, 59, 900_000, tzinfo=UTC)
    reservation = ledger.reserve(_ANONYMOUS, 50_000, now=before)
    ledger.reserve(_ANONYMOUS, 10_000, now=datetime(2026, 12, 15, 0, 0, 1, tzinfo=UTC))
    ledger.settle(reservation, 2_000)
    assert _spend(store, "anonymous", "2026-12-14") == 2_000 <= _SETTINGS.anonymous_micros
    assert (
        _spend(store, "anonymous", "2026-12-14", 23) == 2_000 <= _SETTINGS.anonymous_hourly_micros
    )
    assert _spend(store, "anonymous", "2026-12-15") == 10_000 <= _SETTINGS.anonymous_micros
    assert (
        _spend(store, "anonymous", "2026-12-15", 0) == 10_000 <= _SETTINGS.anonymous_hourly_micros
    )


def test_concurrent_reservations_never_overrun_the_ceiling(ledger, store, monkeypatch):
    # Every reservation of a tier writes one row, so they queue on its lock. The test is of
    # the ceiling: a longer timeout keeps the queue from timing out on a loaded machine.
    monkeypatch.setattr(ledger_module, "LOCK_TIMEOUT", "5s")
    monkeypatch.setattr(ledger_module, "STATEMENT_TIMEOUT", "5s")

    def reserve(_: int) -> bool:
        try:
            ledger.reserve(_SIGNED_IN, 70_000, parts=1, now=_NOON)
        except SpendExhausted:
            return False
        return True

    with ThreadPoolExecutor(max_workers=8) as pool:
        granted = sum(pool.map(reserve, range(24)))
    # 600,000 holds eight reservations of 70,000, and a ninth would reach 630,000.
    assert granted == 8
    assert _spend(store, "other", "2026-12-14") == 560_000
    assert _count(store, _SIGNED_IN.key) == 8


def test_a_spent_anonymous_share_refuses_anonymous_callers_alone(ledger, store):
    hourly = _SETTINGS.anonymous_hourly_micros
    for hour in range(6):
        spent = ledger.reserve(_ANONYMOUS, hourly, now=_NOON.replace(hour=hour))
        ledger.settle(spent, hourly)
    late = _NOON.replace(hour=18)
    with pytest.raises(SpendExhausted) as refused:
        ledger.reserve(_ANONYMOUS, hourly, now=late)
    assert not refused.value.hourly
    assert refused.value.retry_after == 6 * 3600
    assert _spend(store, "anonymous", "2026-12-14", 18) is None
    ledger.reserve(_SIGNED_IN, hourly, now=late)
    assert _spend(store, "other", "2026-12-14") == hourly


def test_the_anonymous_hourly_cap_trips_and_frees_with_the_next_hour(ledger, store):
    ledger.settle(ledger.reserve(_ANONYMOUS, 60_000, now=_NOON), 60_000)
    with pytest.raises(SpendExhausted) as refused:
        ledger.reserve(_ANONYMOUS, 10_000, now=_NOON.replace(minute=30))
    assert refused.value.hourly
    assert refused.value.retry_after == 1800
    assert _spend(store, "anonymous", "2026-12-14") == 60_000
    ledger.reserve(_ANONYMOUS, 10_000, now=_NOON.replace(hour=13))
    assert _spend(store, "anonymous", "2026-12-14") == 70_000


def test_a_six_part_answer_counts_six_up_to_the_daily_limit(ledger, store):
    ledger.take(_ANONYMOUS, 6, now=_NOON)
    assert _count(store, _ANONYMOUS.key) == 6
    ledger.reserve(_ANONYMOUS, 1_000, parts=6, now=_NOON)
    assert _count(store, _ANONYMOUS.key) == 12
    ledger.take(_ANONYMOUS, 986, now=_NOON)
    with pytest.raises(CountExhausted) as refused:
        ledger.reserve(_ANONYMOUS, 1_000, parts=6, now=_NOON)
    assert refused.value.code == "allowance_exhausted"
    assert refused.value.headers == {
        "X-RateLimit-Limit": "1000",
        "X-RateLimit-Remaining": "2",
        "X-RateLimit-Reset": str(12 * 3600),
    }
    # The refused reservation wrote neither its spend nor its parts.
    assert _count(store, _ANONYMOUS.key) == 998
    assert _spend(store, "anonymous", "2026-12-14") == 1_000


def test_parts_released_leave_the_count_of_the_day_that_counted_them(ledger, store):
    """An answer's parts counted past those it delivered come back off the day that counted
    them, never below zero; another day's count is untouched."""
    from datetime import date, timedelta

    ledger.reserve(_SIGNED_IN, 1_000, parts=2, now=_NOON)
    assert ledger.take(_SIGNED_IN, 3, now=_NOON) == date(2026, 12, 14)
    ledger.take(_SIGNED_IN, 4, now=_NOON + timedelta(days=1))
    ledger.give_back(_SIGNED_IN, 4, day=date(2026, 12, 14))
    assert _count(store, _SIGNED_IN.key, day="2026-12-14") == 1
    ledger.give_back(_SIGNED_IN, 9, day=date(2026, 12, 14))
    assert _count(store, _SIGNED_IN.key, day="2026-12-14") == 0
    assert _count(store, _SIGNED_IN.key, day="2026-12-15") == 4


def test_a_count_cut_by_its_deadline_writes_nothing(ledger, store):
    """A count due after its deadline is skipped, and one waiting on a lock times out at the
    deadline, so an answer that failed there is charged nothing after it."""
    import time

    ledger.take(_SIGNED_IN, 1, now=_NOON)
    assert ledger.take(_SIGNED_IN, 5, now=_NOON, deadline=time.monotonic() - 1) is None
    with store.transaction() as tx:
        tx.fetch_all(
            "SELECT 1 FROM datasets.daily_count WHERE caller_key = %s FOR UPDATE",
            (_SIGNED_IN.key,),
        )
        started = time.monotonic()
        cut = ledger.take(_SIGNED_IN, 5, now=_NOON, deadline=started + 0.2)
        took = time.monotonic() - started
    assert cut is None
    assert took < 0.45
    assert _count(store, _SIGNED_IN.key) == 1


def test_two_addresses_in_one_56_share_a_count(ledger, store):
    one, two = _caller("2001:db8:7:100::1"), _caller("2001:db8:7:1ff:abcd::2")
    ledger.take(one, 1, now=_NOON)
    ledger.take(two, 2, now=_NOON)
    assert one.key == two.key
    assert _count(store, one.key) == 3


def test_a_read_heavy_read_counts_one_a_day_up_to_its_tier_limit(ledger, store):
    ledger.take(_ANONYMOUS, 2_999, metered_class="read-heavy", now=_NOON)
    ledger.take(_ANONYMOUS, 1, metered_class="read-heavy", now=_NOON)
    with pytest.raises(CountExhausted) as refused:
        ledger.take(_ANONYMOUS, 1, metered_class="read-heavy", now=_NOON)
    assert (refused.value.window.limit, refused.value.window.used) == (3_000, 3_000)
    assert _count(store, _ANONYMOUS.key) is None


def test_a_store_fault_on_the_first_reservation_writes_neither_its_count_nor_its_spend(
    ledger, store
):
    """The answer's count and its first reservation are one statement: a transient fault on
    the count's row leaves both unwritten, and the retry writes both."""
    held = _hold(
        "INSERT INTO datasets.daily_count (caller_key, class, day, count) "
        "VALUES (%s, 'answer', %s::date, 0)",
        (_SIGNED_IN.key, "2026-12-14"),
    )
    try:
        with pytest.raises(LedgerUnavailable):
            ledger.reserve(_SIGNED_IN, 1_000, parts=2, now=_NOON)
    finally:
        held.rollback()
        held.close()
    assert _count(store, _SIGNED_IN.key) is None
    assert _spend(store, "other", "2026-12-14") is None

    ledger.reserve(_SIGNED_IN, 1_000, parts=2, now=_NOON)
    assert _count(store, _SIGNED_IN.key) == 2
    assert _spend(store, "other", "2026-12-14") == 1_000


def _hold(sql: str, params: tuple[object, ...]):
    """A connection outside the ledger holding the rows `sql` locks until it rolls back."""
    conn = connect_live()
    cursor = conn.cursor()
    cursor.execute(sql, params)
    return conn


def test_a_statement_timeout_refuses_the_model_call_with_model_unavailable(ledger, store):
    ledger.reserve(_SIGNED_IN, 1_000, now=_NOON)
    held = _hold(
        "SELECT 1 FROM datasets.daily_count WHERE caller_key = 'tier:other' FOR UPDATE", ()
    )
    try:
        with pytest.raises(LedgerUnavailable) as refused:
            ledger.reserve(_SIGNED_IN, 1_000, now=_NOON)
        rule = code_rules()[refused.value.code]
        assert (refused.value.code, rule.status, rule.action) == ("model_unavailable", 503, "retry")
        # A correction that times out is skipped and keeps the full reservation, and a count
        # that times out is skipped.
        reservation = ledger.reserve(_ANONYMOUS, 1_000, now=_NOON)
        ledger.take(_ANONYMOUS, 1, now=_NOON)
        held2 = _hold(
            "SELECT 1 FROM datasets.daily_count "
            "WHERE caller_key IN ('tier:anonymous', %s) FOR UPDATE",
            (_ANONYMOUS.key,),
        )
        try:
            ledger.settle(reservation, 10)
            assert ledger.take(_ANONYMOUS, 1, now=_NOON) is None
        finally:
            held2.rollback()
            held2.close()
    finally:
        held.rollback()
        held.close()
    assert _spend(store, "other", "2026-12-14") == 1_000
    assert _spend(store, "anonymous", "2026-12-14") == 1_000
    assert _count(store, _ANONYMOUS.key) == 1


@pytest.mark.parametrize("held_for", [0.2, 0.8], ids=["one-wait", "two-waits"])
def test_a_reservation_queued_behind_another_waits_for_its_lock(ledger, store, held_for):
    ledger.reserve(_SIGNED_IN, 1_000, now=_NOON)
    held = _hold(
        "SELECT 1 FROM datasets.daily_count WHERE caller_key = 'tier:other' FOR UPDATE", ()
    )
    # The other reservation holds the row past the statement's own 50 ms, or past one lock wait.
    release = threading.Timer(held_for, held.rollback)
    release.start()
    try:
        ledger.reserve(_SIGNED_IN, 1_000, now=_NOON)
    finally:
        release.join()
        held.close()
    assert _spend(store, "other", "2026-12-14") == 2_000


def test_the_daily_sweep_deletes_rows_older_than_the_retention(ledger, store):
    for day in (10, 11, 14):
        ledger.reserve(_ANONYMOUS, 1_000, parts=1, now=_NOON.replace(day=day))

    # Three days before the 14th is the 11th: the rows of the 10th go, those of the 11th stay.
    # Each day has a count of the visitor and of its address, an anonymous day and hour, and a total.
    assert delete_aged_daily_counts(store=store, now=lambda: _NOON) == 5
    with store.transaction() as tx:
        days = {str(row["day"]) for row in tx.fetch_all("SELECT day FROM datasets.daily_count")}
    assert days == {"2026-12-11", "2026-12-14"}


def _guest(letter: str) -> V2Caller:
    key = "guest_" + letter * 26
    return V2Caller(Tier.ANONYMOUS, key, address_key=_ANONYMOUS.key, token=True)


def test_guest_reserves_counts_and_releases_both_subject_and_address_in_one_transaction(
    ledger, store
):
    address = _ANONYMOUS.key
    guests = [_guest(letter) for letter in "abcde"]
    for guest in guests[:4]:
        ledger.take(guest, 1_000, now=_NOON)
    with pytest.raises(CountExhausted) as own:
        ledger.take(guests[0], 1, now=_NOON)
    assert own.value.window.limit == 1_000
    ledger.take(guests[4], 900, now=_NOON)

    # The address has 100 left, for guests and callers without a token alike.
    last = _guest("f")
    with pytest.raises(CountExhausted) as refused:
        ledger.reserve(last, 1_000, parts=101, now=_NOON)
    assert (refused.value.window.limit, refused.value.window.remaining) == (5_000, 100)
    assert _count(store, last.key) is None
    assert _count(store, address) == 4_900
    assert _spend(store, "anonymous", "2026-12-14") is None

    reservation = ledger.reserve(last, 1_000, parts=60, now=_NOON)
    ledger.take(_ANONYMOUS, 40, now=_NOON)
    assert _count(store, last.key) == 60
    assert _count(store, f"visitor {address}") == 40
    assert _count(store, address) == 5_000
    with pytest.raises(CountExhausted):
        ledger.take(_ANONYMOUS, 1, now=_NOON)
    assert ledger.give_back(last, 1, day=reservation.day)
    assert _count(store, last.key) == 59
    assert _count(store, address) == 4_999
    # Both rows refuse this request. The visitor has none left.
    with pytest.raises(CountExhausted) as both:
        ledger.take(guests[0], 2, now=_NOON)
    assert (both.value.window.limit, both.value.window.remaining) == (1_000, 0)
    assert _count(store, address) == 4_999

    mcp = V2Caller(Tier.ANONYMOUS, address, credential=Credential.MCP_ADDRESS)
    ledger.take(mcp, 5_000, now=_NOON)
    with pytest.raises(CountExhausted):
        ledger.take(mcp, 1, now=_NOON)


# ---------------------------------------------------------------- open reservations


# The US$10 default: US$4 a day for anonymous callers and 666,666 micro-USD of it an hour. One
# caller has no cap.
_DEFAULTS = SpendSettings(**_UNCAPPED)
_CALL = 41_000


def test_sixteen_open_reservations_refuse_a_seventeenth_as_in_flight_until_they_settle(
    store, monkeypatch
):
    """Sixteen calls in flight leave the anonymous hour no room for a seventeenth: it is
    refused for a few seconds, with what is spent far under the hour, and admitted once they
    settle."""
    # The reservations queue on the hour row's lock; a longer timeout keeps a loaded machine
    # from timing the queue out.
    monkeypatch.setattr(ledger_module, "LOCK_TIMEOUT", "5s")
    monkeypatch.setattr(ledger_module, "STATEMENT_TIMEOUT", "5s")
    ledger = SpendLedger(store=store, settings=_DEFAULTS)
    with ThreadPoolExecutor(max_workers=8) as pool:
        open_calls = list(
            pool.map(lambda _: ledger.reserve(_ANONYMOUS, _CALL, now=_NOON), range(16))
        )
    with pytest.raises(SpendExhausted) as refused:
        ledger.reserve(_ANONYMOUS, _CALL, now=_NOON)
    problem = refused.value
    assert (problem.hourly, problem.in_flight) == (True, True)
    assert (problem.code, problem.cause, problem.retry_after) == (
        "model_unavailable",
        "spend_in_flight",
        IN_FLIGHT_RETRY_S,
    )
    assert problem.window.used == 16 * _CALL
    for reservation in open_calls:
        assert ledger.settle(reservation, 1_000) is Settled.WRITTEN
    assert _spend(store, "anonymous", "2026-12-14", 12) == 16_000
    ledger.reserve(_ANONYMOUS, _CALL, now=_NOON)
    assert _spend(store, "anonymous", "2026-12-14", 12) == 16_000 + _CALL


def test_a_spent_hour_refuses_with_the_window_end_as_before(store):
    ledger = SpendLedger(store=store, settings=_DEFAULTS)
    for _ in range(16):
        ledger.settle(ledger.reserve(_ANONYMOUS, _CALL, now=_NOON), _CALL)
    with pytest.raises(SpendExhausted) as refused:
        ledger.reserve(_ANONYMOUS, _CALL, now=_NOON.replace(minute=45))
    problem = refused.value
    assert (problem.hourly, problem.in_flight) == (True, False)
    assert (problem.code, problem.cause, problem.retry_after) == (
        "allowance_exhausted",
        "spend_share_spent",
        15 * 60,
    )


def test_a_spent_hour_is_reported_over_a_day_held_by_open_reservations(ledger):
    """At US$1, five earlier hours spend 330,000 of the anonymous day's 400,000 and this hour
    spends 60,000 of its 66,666, and 5,000 more is reserved. A reservation of 8,000 fits the
    day's spent total but not its open reservations, and the hour's spent total alone refuses
    it, so the refusal is the hour's, with its window's end."""
    for hour in range(7, 12):
        ledger.settle(ledger.reserve(_ANONYMOUS, 66_000, now=_NOON.replace(hour=hour)), 66_000)
    ledger.settle(ledger.reserve(_ANONYMOUS, 60_000, now=_NOON), 60_000)
    ledger.reserve(_ANONYMOUS, 5_000, now=_NOON)
    with pytest.raises(SpendExhausted) as refused:
        ledger.reserve(_ANONYMOUS, 8_000, now=_NOON)
    problem = refused.value
    assert (problem.hourly, problem.in_flight) == (True, False)
    assert (problem.code, problem.cause, problem.retry_after) == (
        "allowance_exhausted",
        "spend_share_spent",
        60 * 60,
    )


def test_a_reservation_never_settled_is_counted_out_within_two_slots(store):
    """An open reservation that fills the hour still refuses one slot later, and no longer
    counts two slots after the slot it was made in. A late settlement then takes nothing more
    from the slots and charges its cost."""
    ledger = SpendLedger(store=store, settings=_DEFAULTS)
    start = datetime.fromtimestamp(
        (int(_NOON.timestamp()) // RESERVATION_SLOT_S) * RESERVATION_SLOT_S, UTC
    )
    lost = ledger.reserve(_ANONYMOUS, _DEFAULTS.anonymous_hourly_micros, now=start)
    one_slot = start + timedelta(seconds=RESERVATION_SLOT_S)
    with pytest.raises(SpendExhausted) as refused:
        ledger.reserve(_ANONYMOUS, _CALL, now=one_slot)
    assert refused.value.in_flight
    two_slots = start + timedelta(seconds=2 * RESERVATION_SLOT_S)
    admitted = ledger.reserve(_ANONYMOUS, _CALL, now=two_slots)
    assert ledger.settle(lost, 5_000) is Settled.WRITTEN
    assert ledger.settle(admitted, 1_000) is Settled.WRITTEN
    with store.transaction() as tx:
        row = tx.fetch_one(
            "SELECT spend_micros, reserved_micros, prior_reserved_micros FROM datasets.daily_count"
            " WHERE caller_key = 'tier:anonymous' AND class = 'spend' AND hour = 12"
        )
    assert row == {"spend_micros": 6_000, "reserved_micros": 0, "prior_reserved_micros": 0}


def _hour_row(store) -> dict[str, int]:
    """The anonymous hour row's spent total, both slots' reservations and its slot."""
    with store.transaction() as tx:
        row = tx.fetch_one(
            "SELECT spend_micros, reserved_micros, prior_reserved_micros, reserved_slot"
            " FROM datasets.daily_count"
            " WHERE caller_key = 'tier:anonymous' AND class = 'spend' AND hour = 12"
        )
    assert row is not None
    return dict(row)


def _slot_start() -> datetime:
    return datetime.fromtimestamp(
        (int(_NOON.timestamp()) // RESERVATION_SLOT_S) * RESERVATION_SLOT_S, UTC
    )


def test_a_reservation_moved_to_the_prior_slot_settles_from_it(store):
    """A reservation at slot S+1 moves S's amount to the prior column, and the S reservation's
    settlement takes it from there."""
    ledger = SpendLedger(store=store, settings=_DEFAULTS)
    start = _slot_start()
    slot = int(start.timestamp()) // RESERVATION_SLOT_S
    early = ledger.reserve(_ANONYMOUS, 10_000, now=start)
    late = ledger.reserve(_ANONYMOUS, 20_000, now=start + timedelta(seconds=RESERVATION_SLOT_S))
    assert _hour_row(store) == {
        "spend_micros": 0,
        "reserved_micros": 20_000,
        "prior_reserved_micros": 10_000,
        "reserved_slot": slot + 1,
    }
    assert ledger.settle(early, 3_000) is Settled.WRITTEN
    assert _hour_row(store)["prior_reserved_micros"] == 0
    assert _hour_row(store)["reserved_micros"] == 20_000
    assert ledger.settle(late, 1_000) is Settled.WRITTEN
    assert _hour_row(store) == {
        "spend_micros": 4_000,
        "reserved_micros": 0,
        "prior_reserved_micros": 0,
        "reserved_slot": slot + 1,
    }


def test_a_reservation_from_a_clock_behind_joins_the_rows_newer_slot(store):
    """An instance whose clock is a slot behind adds to the row's current slot, and its
    reservation settles from that slot."""
    ledger = SpendLedger(store=store, settings=_DEFAULTS)
    start = _slot_start()
    ahead = ledger.reserve(_ANONYMOUS, 10_000, now=start + timedelta(seconds=RESERVATION_SLOT_S))
    behind = ledger.reserve(_ANONYMOUS, 20_000, now=start)
    row = _hour_row(store)
    assert (row["reserved_micros"], row["prior_reserved_micros"]) == (30_000, 0)
    assert {(key, hour): slot for key, hour, slot in behind.slots}[("tier:anonymous", 12)] == row[
        "reserved_slot"
    ]
    assert ledger.settle(behind, 2_000) is Settled.WRITTEN
    assert (_hour_row(store)["reserved_micros"], _hour_row(store)["spend_micros"]) == (
        10_000,
        2_000,
    )
    assert ledger.settle(ahead, 0) is Settled.WRITTEN
    assert _hour_row(store)["reserved_micros"] == 0


def test_an_unsettled_reservation_lapses_as_other_reservations_move_the_row(store):
    """A reservation the row has moved two slots past no longer counts, and its late
    settlement charges its cost and takes nothing from the reservations made since."""
    ledger = SpendLedger(store=store, settings=_DEFAULTS)
    start = _slot_start()
    lost = ledger.reserve(_ANONYMOUS, 10_000, now=start)
    ledger.reserve(_ANONYMOUS, 5_000, now=start + timedelta(seconds=RESERVATION_SLOT_S))
    ledger.reserve(_ANONYMOUS, 7_000, now=start + timedelta(seconds=2 * RESERVATION_SLOT_S))
    row = _hour_row(store)
    assert (row["reserved_micros"], row["prior_reserved_micros"]) == (7_000, 5_000)
    assert ledger.settle(lost, 4_000) is Settled.WRITTEN
    row = _hour_row(store)
    assert (row["spend_micros"], row["reserved_micros"], row["prior_reserved_micros"]) == (
        4_000,
        7_000,
        5_000,
    )


def test_a_spent_reservation_is_charged_at_once_and_gives_back_what_it_did_not_cost(store):
    """A service call's reservation joins the spent total, so one never settled stays charged
    past its slots, and a settlement takes back the unused part."""
    ledger = SpendLedger(store=store, settings=_DEFAULTS)
    start = _slot_start()
    kept = ledger.reserve(_ANONYMOUS, 30_000, spent=True, now=start)
    settled = ledger.reserve(_ANONYMOUS, 20_000, spent=True, now=start)
    assert kept.spent
    assert ledger.settle(settled, 1_000) is Settled.WRITTEN
    ledger.reserve(_ANONYMOUS, 1, now=start + timedelta(seconds=3 * RESERVATION_SLOT_S))
    row = _hour_row(store)
    assert (row["spend_micros"], row["prior_reserved_micros"]) == (31_000, 0)
    assert _spend(store, "total", "2026-12-14") == 31_001


def test_a_settlement_given_no_rows_writes_nothing_and_reports_it(ledger, caplog):
    rowless = ledger_module.Reservation(
        share=ledger_module.Share.OTHER, day=date(2026, 12, 14), hour=None, amount_micros=5
    )
    assert ledger.settle(rowless, 5) is ledger_module.Settled.BROKEN
    assert [record.levelname for record in caplog.records] == ["ERROR"]


@pytest.mark.parametrize(
    ("finish", "error"),
    [("MAX_TOKENS", None), ("STOP", RuntimeError("connection reset"))],
    ids=["cut-at-max-tokens", "failed-after-sending"],
)
def test_a_service_call_no_client_settles_stays_charged_its_full_reservation(
    store, monkeypatch, finish, error
):
    scope = RequestSpend(ledger=SpendLedger(store=store, settings=_SETTINGS), caller=_SIGNED_IN)
    with pytest.raises(LLMInfraError):
        _ask(_llm(monkeypatch, _Gemini([], finish=finish, error=error)), scope)
    with store.transaction() as tx:
        row = tx.fetch_one(
            "SELECT spend_micros, reserved_micros, prior_reserved_micros"
            " FROM datasets.daily_count WHERE caller_key = 'tier:other' AND class = 'spend'"
        )
    assert row == {
        "spend_micros": scope.reserved_micros,
        "reserved_micros": 0,
        "prior_reserved_micros": 0,
    }
    assert scope.reserved_micros > 0


class _CommitLostOnce:
    """A ledger whose first settlement commits and then reports its commit as failed, as a
    connection dropped while the commit was sent does."""

    def __init__(self, ledger: SpendLedger) -> None:
        self._ledger = ledger
        self.calls = 0

    def settle(self, reservation, actual_cost_micros, *, release=True, **_):
        self.calls += 1
        written = self._ledger.settle(reservation, actual_cost_micros, release=release)
        return Settled.AMBIGUOUS if self.calls == 1 else written


def test_a_retry_after_a_commit_lost_in_flight_never_releases_twice(store, monkeypatch, caplog):
    """The first settlement of A lands and reports failure; its retry adds A's cost again and
    releases nothing, so B's open reservation stays counted and the hour still refuses at its
    ceiling. A release past what its slot holds is logged at error."""
    monkeypatch.setattr(spend_module, "SETTLE_RETRY_FIRST_S", 0.01)
    ledger = SpendLedger(store=store, settings=_DEFAULTS)
    start = _slot_start()
    first = ledger.reserve(_ANONYMOUS, 100_000, now=start)
    other = ledger.reserve(_ANONYMOUS, 200_000, now=start)
    lost = _CommitLostOnce(ledger)
    assert lost.settle(first, 10_000) is Settled.AMBIGUOUS
    asyncio.run(spend_module._retry_settlement(lost, first, 10_000, maybe_written=True))
    assert lost.calls == 2
    row = _hour_row(store)
    assert (row["spend_micros"], row["reserved_micros"]) == (20_000, 200_000)
    room = _DEFAULTS.anonymous_hourly_micros - 20_000 - 200_000
    with pytest.raises(SpendExhausted):
        ledger.reserve(_ANONYMOUS, room + 1, now=start)
    assert ledger.settle(other, 0) is Settled.WRITTEN
    with caplog.at_level("ERROR"):
        assert ledger.settle(other, 0) is Settled.WRITTEN
    assert [
        record.spend_released_micros
        for record in caplog.records
        if hasattr(record, "spend_short_rows")
    ] == [200_000]


def _keyed(key_id: str = "k1", **limits: int) -> V2Caller:
    keyed = KeyedAccount(key_id=key_id, account="account", **limits)
    return V2Caller(tier=Tier.SIGNED_IN, key="account", token=True, keyed=keyed)


def test_a_key_stops_at_its_cap_while_the_accounts_other_keys_work(ledger):
    capped, other = _keyed(key_daily_limit=2), _keyed("k2")
    for _ in range(2):
        ledger.count_call(capped, now=_NOON)
    with pytest.raises(CountExhausted) as refused:
        ledger.count_call(capped, now=_NOON)
    assert (refused.value.window.limit, refused.value.window.used) == (2, 2)
    assert refused.value.params == {"allowance": "call"}
    ledger.count_call(other, now=_NOON)

    # The refused call is in neither count, and a key without a cap has no count of its own.
    keys = ["account", key_count_key("k1"), key_count_key("k2")]
    assert ledger.calls_today(keys, now=_NOON) == {"account": 3, key_count_key("k1"): 2}
    assert ledger.calls_today(keys, now=_NOON + timedelta(days=1)) == {}


@pytest.mark.parametrize("scale", [1, 2])
def test_an_accounts_own_limit_refuses_every_key_and_spends_no_cap(
    ledger, monkeypatch, request, scale
):
    monkeypatch.setattr(ledger_module, "_daily_scale", lambda: scale)
    ledger_module.tier_limits.cache_clear()
    request.addfinalizer(ledger_module.tier_limits.cache_clear)
    keys = [_keyed(daily_limit=1, key_daily_limit=5), _keyed("k2", daily_limit=1)]
    for _ in range(scale):
        ledger.count_call(keys[1], now=_NOON)
    for key in keys:
        with pytest.raises(CountExhausted) as refused:
            ledger.count_call(key, now=_NOON)
        assert (refused.value.window.limit, refused.value.window.used) == (scale, scale)
    assert ledger.calls_today([key_count_key("k1")], now=_NOON) == {}

    ledger.reset_calls(["account"], now=_NOON)
    ledger.count_call(keys[0], now=_NOON)


def test_a_call_made_without_a_key_is_not_a_call_of_the_account(ledger):
    ledger.count_call(_SIGNED_IN, now=_NOON)
    assert ledger.calls_today([_SIGNED_IN.key], now=_NOON) == {}


def test_a_raised_accounts_keys_use_nothing_of_what_its_website_token_may_do(ledger, store):
    website = V2Caller(tier=Tier.SIGNED_IN, key="account", token=True)
    raised = _keyed(daily_limit=20_000)
    published = ledger_module.daily_limit(Tier.SIGNED_IN, "answer")
    ledger.take(raised, published, now=_NOON)
    ledger.reserve(raised, 1_000, parts=3, now=_NOON)
    ledger.take(website, 1, now=_NOON)
    ledger.give_back(raised, 2, day=_NOON.date())
    assert _count(store, "account") == 1
    assert _count(store, keyed_count_key("account")) == published + 1

    # An account with the published limit has one count for its keys and its website token.
    ledger.take(_keyed(), 4, now=_NOON)
    assert _count(store, "account") == 5


def test_a_reset_clears_an_accounts_counts_of_every_class_and_keeps_spend(ledger, store):
    raised = _keyed(daily_limit=20_000, key_daily_limit=9)
    other = V2Caller(tier=Tier.SIGNED_IN, key="other", token=True)
    for caller in (raised, _keyed(), other):
        ledger.take(caller, 2, now=_NOON)
        ledger.take(caller, 1, metered_class="write", now=_NOON)
    ledger.take(raised, 1, now=_NOON - timedelta(days=1))
    ledger.count_call(raised, now=_NOON)
    ledger.reserve(raised, 1_000, now=_NOON)

    ledger.reset_calls(["account"], now=_NOON)
    with store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT caller_key, class, day, count FROM datasets.daily_count"
            " WHERE class <> 'spend' AND count > 0"
        )
    left = {(row["caller_key"], row["class"], row["day"].day, row["count"]) for row in rows}
    assert left == {
        ("other", "answer", 14, 2),
        ("other", "write", 14, 1),
        (keyed_count_key("account"), "answer", 13, 1),
        (key_count_key("k1"), "call", 14, 1),
    }
    assert _spend(store, "other", "2026-12-14") == 1_000


# ---------------------------------------------------------------- the cap of one caller


# The default day: 400,000 micro-USD for one anonymous caller, 600,000 for one account. The
# hourly cap has its own tests.
_CAPPED = SpendSettings(caller_hourly_fraction=Decimal(1))
_ADDRESS = "ip:" + "c" * 32


def _own_spend(store, key: str) -> int | None:
    with store.transaction() as tx:
        row = tx.fetch_one(
            "SELECT spend_micros + reserved_micros + prior_reserved_micros AS used"
            " FROM datasets.daily_count WHERE caller_key = %s AND class = 'spend'",
            (key,),
        )
    return None if row is None else row["used"]


@pytest.mark.parametrize(
    ("caller", "same", "other", "cap"),
    [
        (
            _ANONYMOUS,
            V2Caller(Tier.ANONYMOUS, "guest_" + "a" * 26, address_key=_ANONYMOUS.key, token=True),
            V2Caller(Tier.ANONYMOUS, _ADDRESS),
            400_000,
        ),
        (
            V2Caller(Tier.ANONYMOUS, "guest_" + "b" * 26, address_key=_ANONYMOUS.key, token=True),
            V2Caller(Tier.ANONYMOUS, "guest_" + "b" * 26, address_key=_ADDRESS, token=True),
            V2Caller(Tier.ANONYMOUS, "guest_" + "c" * 26, address_key=_ADDRESS, token=True),
            400_000,
        ),
        (
            _SIGNED_IN,
            V2Caller(
                Tier.SIGNED_IN,
                "account",
                credential=Credential.API_KEY,
                keyed=KeyedAccount(account="account", key_id="k1", daily_limit=100_000),
                spend_key=_SIGNED_IN.key,
            ),
            V2Caller(Tier.SIGNED_IN, "user:" + "d" * 32),
            600_000,
        ),
    ],
    ids=["address", "guest-at-another-address", "relayed-account-and-its-key"],
)
def test_a_caller_at_its_cap_is_refused_and_another_of_its_share_is_answered(
    store, caller, same, other, cap
):
    ledger = SpendLedger(store=store, settings=_CAPPED)
    ledger.settle(ledger.reserve(caller, cap - 1_000, now=_NOON), cap - 1_000)
    ledger.settle(ledger.reserve(caller, 1_000, now=_NOON), 1_000)

    for refused_caller in (caller, same):
        with pytest.raises(CallerSpendExhausted) as refused:
            ledger.reserve(refused_caller, 8_258, parts=1, now=_NOON)
        problem = refused.value
        assert (problem.code, problem.retry_after) == ("allowance_exhausted", 12 * 3600)
    # The refused reservations wrote neither their spend nor their parts.
    assert _spend(store, "total", "2026-12-14") == cap
    assert _count(store, caller.key) is None

    # The same clock hour has room for the other caller.
    ledger.reserve(other, 8_258, now=_NOON)
    assert _own_spend(store, other.key) == 8_258
    # The next day starts again.
    ledger.reserve(caller, 8_258, now=_NOON + timedelta(days=1))


@pytest.mark.parametrize(
    "caller",
    [
        V2Caller(Tier.FIRST_PARTY, "account:service", credential=Credential.DATASETS_GRANT),
        SERVICE_CALLER,
    ],
    ids=["service-account", "comparison-calls"],
)
def test_our_own_services_spend_past_a_callers_cap(store, caller):
    ledger = SpendLedger(store=store, settings=_CAPPED)
    for _ in range(8):
        ledger.settle(ledger.reserve(caller, 600_000, now=_NOON), 600_000)
    assert _spend(store, "other", "2026-12-14") == 4_800_000
    assert _own_spend(store, caller.key) is None


@pytest.mark.parametrize("binder", ["jev", "gemini", "shadow"])
@pytest.mark.parametrize("parser_url", ["", "https://parser.example"], ids=["alone", "parser"])
def test_a_caller_below_its_cap_reserves_a_whole_answer_and_passes_the_cap_by_one(
    store, binder, parser_url
):
    """Six parts reserve up to 441,450 of an anonymous caller's 400,000."""
    settings = search_config.settings().model_copy(
        update={"binder": binder, "parser_service_url": parser_url}
    )
    whole = answer_reserve_micros(settings, parts=6)
    ledger = SpendLedger(store=store, settings=_CAPPED)
    ledger.settle(ledger.reserve(_ANONYMOUS, 3_000, now=_NOON), 3_000)
    ledger.settle(ledger.reserve(_ANONYMOUS, whole, now=_NOON), 1_000)

    # Answers left open count against the next, so the cap is passed once.
    admitted = 0
    with pytest.raises(CallerSpendExhausted) as refused:
        while admitted < 50:
            ledger.reserve(_SIGNED_IN, whole, now=_NOON)
            admitted += 1
    assert refused.value.cause == "spend_in_flight"
    assert 600_000 <= admitted * whole < 600_000 + whole


@pytest.mark.parametrize(
    ("settled", "cause"),
    [(330_000, None), (399_999, None), (400_000, "allowance_exhausted")],
)
def test_an_answers_own_reservation_is_not_another_in_progress(store, settled, cause):
    """An answer that holds 50,000 tops up by 57,000 while the caller's other spend is below
    400,000. At 400,000 it is refused for the day, not for the seconds its own is open."""
    ledger = SpendLedger(store=store, settings=_CAPPED)
    own = ledger.reserve(_ANONYMOUS, 50_000, now=_NOON)
    ledger.settle(ledger.reserve(_ANONYMOUS, settled, now=_NOON), settled)

    def top_up() -> None:
        ledger.reserve(_ANONYMOUS, 57_000, held=[own], now=_NOON)

    if cause is None:
        top_up()
        return
    with pytest.raises(CallerSpendExhausted) as refused:
        top_up()
    assert refused.value.code == cause


def test_an_answer_that_crosses_an_hour_has_no_extra_room_in_the_next(store):
    """Its first 50,000 are in the hour it began in, so the next hour's part of 333,333, spent,
    refuses its top-up. While that part has 1 micro-USD left, the top-up is admitted."""
    ledger = SpendLedger(store=store, settings=SpendSettings())
    one_oclock = _NOON + timedelta(hours=1)
    own = ledger.reserve(_ANONYMOUS, 50_000, now=one_oclock - timedelta(seconds=1))
    ledger.settle(ledger.reserve(_ANONYMOUS, 333_332, now=one_oclock), 333_332)
    topped_up = ledger.reserve(_ANONYMOUS, 1_000, held=[own], now=one_oclock)
    ledger.settle(topped_up, 1)

    with pytest.raises(CallerSpendExhausted) as refused:
        ledger.reserve(_ANONYMOUS, 1_000, held=[own], now=one_oclock)
    assert (refused.value.code, refused.value.hourly) == ("allowance_exhausted", True)


def test_reservations_racing_at_the_cap_admit_one_past_it(store, monkeypatch):
    """After 390,000 of 400,000, one reservation of 15,000 passes the cap. The rest are refused
    for the seconds it is open."""
    monkeypatch.setattr(ledger_module, "LOCK_TIMEOUT", "5s")
    monkeypatch.setattr(ledger_module, "STATEMENT_TIMEOUT", "5s")
    ledger = SpendLedger(store=store, settings=_CAPPED)
    ledger.settle(ledger.reserve(_ANONYMOUS, 390_000, now=_NOON), 390_000)
    start = threading.Barrier(6)

    def race(_: int) -> object:
        start.wait(timeout=5)
        try:
            return ledger.reserve(_ANONYMOUS, 15_000, now=_NOON)
        except CallerSpendExhausted as refused:
            return refused

    with ThreadPoolExecutor(max_workers=6) as pool:
        ends = list(pool.map(race, range(6)))
    refused = [end for end in ends if isinstance(end, CallerSpendExhausted)]
    (admitted,) = [end for end in ends if isinstance(end, ledger_module.Reservation)]
    assert {(each.code, each.cause, each.retry_after) for each in refused} == {
        ("model_unavailable", "spend_in_flight", IN_FLIGHT_RETRY_S)
    }
    assert _own_spend(store, _ANONYMOUS.key) == 405_000

    ledger.settle(admitted, 1_000)
    ledger.reserve(_ANONYMOUS, 15_000, now=_NOON)
    assert _own_spend(store, _ANONYMOUS.key) == 406_000


def _gemini_error(status: int) -> errors.APIError:
    kind = errors.ServerError if status >= 500 else errors.ClientError
    return kind(status, {"error": {"code": status, "message": "scripted"}})


@pytest.mark.parametrize(
    ("failure", "counts_to_the_caller"),
    [
        ({"error": _gemini_error(503)}, False),
        ({"error": _gemini_error(429)}, False),
        ({"error": httpx.ReadError("reset")}, False),
        ({"error": _gemini_error(504)}, True),
        ({"error": _gemini_error(400)}, True),
        ({"error": httpx.ReadTimeout("no answer")}, True),
        ({"finish": "MAX_TOKENS"}, True),
    ],
    ids=["503", "429", "reset", "504", "400", "timeout", "cut"],
)
def test_a_callers_own_row_leaves_out_only_the_calls_the_provider_failed(
    store, monkeypatch, failure, counts_to_the_caller
):
    """An answer's first call costs 155 micro-USD and its second fails. The shared rows keep the
    second's whole draw either way, and no row holds anything once the answer ends."""
    ledger = SpendLedger(store=store, settings=_CAPPED)
    scope = RequestSpend(ledger=ledger, caller=_ANONYMOUS, parts=1, per_answer=True)

    async def run():
        with spend_module.spending(scope):
            await _llm(monkeypatch, _Gemini([])).generate_structured(
                prompt="p", system="s", schema=_Answer
            )
            with pytest.raises(LLMInfraError):
                await _llm(monkeypatch, _Gemini([], **failure)).generate_structured(
                    prompt="p", system="s", schema=_Answer
                )
        await scope.close()

    asyncio.run(run())
    with store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT caller_key, hour, spend_micros, reserved_micros + prior_reserved_micros AS held"
            " FROM datasets.daily_count WHERE class = 'spend'"
        )
    assert scope.ledger_reservations == 1
    assert scope.spent_micros == 155
    whole = 155 + scope.open_micros
    assert whole > 40_000
    assert {row["held"] for row in rows} == {0}
    shared = [row["spend_micros"] for row in rows if row["caller_key"] != _ANONYMOUS.key]
    assert shared == [whole] * 3
    assert _own_spend(store, _ANONYMOUS.key) == (whole if counts_to_the_caller else 155)


def test_a_first_question_past_the_cap_is_answered_with_its_top_ups_and_the_next_is_not(store):
    """At US$1 an account's cap is 60,000. Its first answer reserves its stages, then 313,000
    for a prompt past them, and the second answer is refused."""
    ledger = SpendLedger(
        store=store, settings=SpendSettings(ceiling_usd=Decimal(1), caller_fraction=Decimal("0.1"))
    )
    model = "gemini-3.5-flash-lite"

    def answer() -> RequestSpend:
        return RequestSpend(ledger=ledger, caller=_SIGNED_IN, parts=1, per_answer=True)

    async def run() -> int:
        first = answer()
        await first.reserve(model=model, input_tokens=10, capped=True)
        await first.reserve(model=model, input_tokens=1_000_000, capped=True)
        await first.close()
        with pytest.raises(CallerSpendExhausted):
            await answer().reserve(model=model, input_tokens=10, capped=True)
        return first.ledger_reservations

    assert asyncio.run(run()) == 2
    assert (_own_spend(store, _SIGNED_IN.key) or 0) > 300_000


def test_one_answers_simultaneous_top_ups_are_all_admitted(store):
    """At US$1 an account's cap is 60,000. Two calls of its only answer each top up by more than
    that at the same moment, and neither counts as another answer's use."""
    ledger = SpendLedger(
        store=store, settings=SpendSettings(ceiling_usd=Decimal(1), caller_fraction=Decimal("0.1"))
    )
    model = "gemini-3.5-flash-lite"

    async def run() -> int:
        only = RequestSpend(ledger=ledger, caller=_SIGNED_IN, parts=1, per_answer=True)
        await only.reserve(model=model, input_tokens=10, capped=True)
        await asyncio.wait_for(
            asyncio.gather(
                *(only.reserve(model=model, input_tokens=500_000, capped=True) for _ in range(2))
            ),
            timeout=20,
        )
        await only.close()
        return only.ledger_reservations

    assert asyncio.run(run()) == 3


_MCP = V2Caller(Tier.ANONYMOUS, _ANONYMOUS.key, credential=Credential.MCP_ADDRESS)


def test_no_address_takes_the_anonymous_hour_from_the_others(store):
    """Of 666,666 an hour one address has 333,333, which new guest tokens there share."""
    ledger = SpendLedger(store=store, settings=SpendSettings())
    guests = [
        V2Caller(Tier.ANONYMOUS, f"guest_{i:026}", address_key=_ANONYMOUS.key, token=True)
        for i in range(40)
    ]
    admitted = 0
    with pytest.raises(CallerSpendExhausted) as refused:
        for guest in guests:
            ledger.settle(ledger.reserve(guest, 10_000, now=_NOON), 10_000)
            admitted += 10_000
    assert admitted == 340_000
    problem = refused.value
    assert (problem.cause, problem.retry_after, problem.hourly) == (
        "spend_caller_spent",
        3600,
        True,
    )
    ledger.reserve(V2Caller(Tier.ANONYMOUS, _ADDRESS), 10_000, now=_NOON)
    # The rest of the day's 400,000 is there in the next hour.
    ledger.settle(ledger.reserve(guests[0], 60_000, now=_NOON + timedelta(hours=1)), 60_000)
    with pytest.raises(CallerSpendExhausted) as day:
        ledger.reserve(guests[0], 10_000, now=_NOON + timedelta(hours=1))
    assert (day.value.hourly, day.value.retry_after) == (False, 11 * 3600)


@pytest.mark.parametrize("first", [_ANONYMOUS, _MCP], ids=["itself-first", "mcp-first"])
def test_an_address_has_one_part_of_the_hour_by_both_ways_of_asking(store, first):
    """Each way keeps a part of the day of its own."""
    ledger = SpendLedger(store=store, settings=SpendSettings())
    second = _MCP if first is _ANONYMOUS else _ANONYMOUS
    ledger.settle(ledger.reserve(first, 333_333, now=_NOON), 333_333)
    with pytest.raises(CallerSpendExhausted) as refused:
        ledger.reserve(second, 1_000, now=_NOON)
    assert (refused.value.cause, refused.value.hourly) == ("spend_caller_spent", True)

    # The address's own day of 400,000 is untouched by what the public MCP server asked there.
    later = _NOON + timedelta(hours=1)
    ledger.settle(ledger.reserve(_ANONYMOUS, 66_667, now=later), 66_667)
    if first is _ANONYMOUS:
        with pytest.raises(CallerSpendExhausted) as day:
            ledger.reserve(_ANONYMOUS, 1_000, now=later)
        assert not day.value.hourly
    else:
        ledger.reserve(_ANONYMOUS, 1_000, now=later)
    ledger.reserve(_MCP, 1_000, now=later)


def test_an_address_of_the_public_mcp_server_has_half_the_anonymous_day(store):
    ledger = SpendLedger(store=store, settings=SpendSettings())
    hours = 0
    with pytest.raises(CallerSpendExhausted) as refused:
        for hours in range(12):
            at = _NOON + timedelta(hours=hours)
            ledger.settle(ledger.reserve(_MCP, 333_333, now=at), 333_333)
    # Six hours leave 2 micro-USD of 2,000,000, which admit one more answer.
    assert (hours, refused.value.hourly) == (7, False)


def test_a_spent_share_is_reported_before_the_callers_own_part(store):
    """Both refuse until the same midnight, and only the share's cause says that others are
    refused too."""
    settings = SpendSettings(
        ceiling_usd=Decimal(1),
        anonymous_hourly_fraction=Decimal(1),
        caller_fraction=Decimal("0.5"),
        caller_hourly_fraction=Decimal(1),
    )
    ledger = SpendLedger(store=store, settings=settings)
    ledger.settle(ledger.reserve(_ANONYMOUS, 400_000, now=_NOON), 400_000)
    with pytest.raises(SpendExhausted) as refused:
        ledger.reserve(_ANONYMOUS, 1_000, now=_NOON)
    assert (refused.value.code, refused.value.cause) == ("allowance_exhausted", "spend_share_spent")


@pytest.mark.parametrize("spent", [False, True], ids=["answer", "service-call"])
def test_a_shared_row_logs_once_that_four_fifths_of_it_is_spent(store, caplog, spent):
    """A caller's own row logs nothing, and no line names a caller."""
    ledger = SpendLedger(store=store, settings=_SETTINGS)
    caller = SERVICE_CALLER if spent else _ANONYMOUS
    limit = 600_000 if spent else 66_666
    step = limit // 10
    with caplog.at_level(logging.WARNING):
        for _ in range(9):
            ledger.settle(ledger.reserve(caller, step, spent=spent, now=_NOON), step)
    lines = [
        record.json_fields
        for record in caplog.records
        if record.getMessage() == "spend_share_nearly_spent"
    ]
    share, window = ("other", "day") if spent else ("anonymous", "hour")
    assert lines == [
        {
            "event": "spend_share_nearly_spent",
            "share": share,
            "window": window,
            "spent_micros": step * 9 if step * 8 * 100 < limit * 80 else step * 8,
            "limit_micros": limit,
        }
    ]


def test_a_fraction_of_one_lets_one_caller_fill_its_share(store):
    ledger = SpendLedger(store=store, settings=_SETTINGS)
    for _ in range(6):
        ledger.settle(ledger.reserve(_SIGNED_IN, 100_000, now=_NOON), 100_000)
    with pytest.raises(SpendExhausted) as refused:
        ledger.reserve(_SIGNED_IN, 100_000, now=_NOON)
    assert refused.value.cause == "spend_share_spent"
    assert _own_spend(store, _SIGNED_IN.key) is None
