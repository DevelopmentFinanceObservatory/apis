"""Spend reservations, corrections and daily counts (`dfo_apis.v2.limits.ledger`) against a
migrated Postgres clone."""

from __future__ import annotations

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime
from decimal import Decimal

import pytest

from dfo_apis.maintenance.upkeep import delete_aged_daily_counts
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_apis.v2.callers import Tier, V2Caller
from dfo_apis.v2.contract import code_rules
from dfo_apis.v2.limits import ledger as ledger_module
from dfo_apis.v2.limits.ledger import (
    CountExhausted,
    LedgerUnavailable,
    SpendExhausted,
    SpendLedger,
)
from dfo_apis.v2.limits.prices import SpendSettings
from dfo_data_tools.platform.runtime.request_deadline import request_deadline
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    connect_live,
    connect_live_as,
    live_database,  # noqa: F401 (fixture)
)
from tests.apis.v2.limits.test_prices import _caller

pytestmark = [
    pytest.mark.live,
    pytest.mark.usefixtures("live_database"),
    pytest.mark.skipif(not SERVER_DSN, reason="set DFO_DATASET_STORE_LIVE_DSN to run live tests"),
]

_RUNTIME = os.environ.get("DATASET_STORE_RUNTIME_DB_USER")
_ANONYMOUS = V2Caller(tier=Tier.ANONYMOUS, key="ip:" + "a" * 32)
_SIGNED_IN = V2Caller(tier=Tier.SIGNED_IN, key="user:" + "b" * 32)
# US$1 a day: 600,000 micro-USD for signed-in and first-party callers, 400,000 for anonymous
# ones and 66,666 of that in one clock hour.
_SETTINGS = SpendSettings(ceiling_usd=Decimal(1))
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
    with store.transaction() as tx:
        row = tx.fetch_one(
            "SELECT spend_micros FROM datasets.daily_count WHERE caller_key = %s "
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
    split = {"ceiling_usd": Decimal(10), "anonymous_hourly_fraction": Decimal(1)}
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
        ledger.release_parts(_SIGNED_IN, 2, day=date(2026, 12, 14))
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
        ledger.reserve(_ANONYMOUS, hourly, now=_NOON.replace(hour=hour))
    late = _NOON.replace(hour=18)
    with pytest.raises(SpendExhausted) as refused:
        ledger.reserve(_ANONYMOUS, hourly, now=late)
    assert not refused.value.hourly
    assert refused.value.retry_after == 6 * 3600
    assert _spend(store, "anonymous", "2026-12-14", 18) is None
    ledger.reserve(_SIGNED_IN, hourly, now=late)
    assert _spend(store, "other", "2026-12-14") == hourly


def test_the_anonymous_hourly_cap_trips_and_frees_with_the_next_hour(ledger, store):
    ledger.reserve(_ANONYMOUS, 60_000, now=_NOON)
    with pytest.raises(SpendExhausted) as refused:
        ledger.reserve(_ANONYMOUS, 10_000, now=_NOON.replace(minute=30))
    assert refused.value.hourly
    assert refused.value.retry_after == 1800
    assert _spend(store, "anonymous", "2026-12-14") == 60_000
    ledger.reserve(_ANONYMOUS, 10_000, now=_NOON.replace(hour=13))
    assert _spend(store, "anonymous", "2026-12-14") == 70_000


def test_a_six_part_answer_counts_six_up_to_the_daily_limit(ledger, store):
    window = ledger.count(_ANONYMOUS, 6, now=_NOON)
    assert window is not None
    assert (window.limit, window.used) == (1_000, 6)
    ledger.reserve(_ANONYMOUS, 1_000, parts=6, now=_NOON)
    assert _count(store, _ANONYMOUS.key) == 12
    ledger.count(_ANONYMOUS, 986, now=_NOON)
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
    assert ledger.count_parts(_SIGNED_IN, 3, now=_NOON) == date(2026, 12, 14)
    ledger.count_parts(_SIGNED_IN, 4, now=_NOON + timedelta(days=1))
    ledger.release_parts(_SIGNED_IN, 4, day=date(2026, 12, 14))
    assert _count(store, _SIGNED_IN.key, day="2026-12-14") == 1
    ledger.release_parts(_SIGNED_IN, 9, day=date(2026, 12, 14))
    assert _count(store, _SIGNED_IN.key, day="2026-12-14") == 0
    assert _count(store, _SIGNED_IN.key, day="2026-12-15") == 4


def test_a_count_cut_by_its_deadline_writes_nothing(ledger, store):
    """A count due after its deadline is skipped, and one waiting on a lock times out at the
    deadline, so an answer that failed there is charged nothing after it."""
    import time

    ledger.count(_SIGNED_IN, 1, now=_NOON)
    assert ledger.count(_SIGNED_IN, 5, now=_NOON, deadline=time.monotonic() - 1) is None
    with store.transaction() as tx:
        tx.fetch_all(
            "SELECT 1 FROM datasets.daily_count WHERE caller_key = %s FOR UPDATE",
            (_SIGNED_IN.key,),
        )
        started = time.monotonic()
        cut = ledger.count(_SIGNED_IN, 5, now=_NOON, deadline=started + 0.2)
        took = time.monotonic() - started
    assert cut is None
    assert took < 0.45
    assert _count(store, _SIGNED_IN.key) == 1


def test_two_addresses_in_one_56_share_a_count(ledger, store):
    one, two = _caller("2001:db8:7:100::1"), _caller("2001:db8:7:1ff:abcd::2")
    ledger.count(one, 1, now=_NOON)
    window = ledger.count(two, 2, now=_NOON)
    assert window is not None
    assert window.used == 3


def test_a_read_heavy_read_counts_one_a_day_up_to_its_tier_limit(ledger, store):
    window = ledger.count(_ANONYMOUS, 2_999, metered_class="read-heavy", now=_NOON)
    assert window is not None
    assert (window.limit, window.used) == (3_000, 2_999)
    ledger.count(_ANONYMOUS, 1, metered_class="read-heavy", now=_NOON)
    with pytest.raises(CountExhausted) as refused:
        ledger.count(_ANONYMOUS, 1, metered_class="read-heavy", now=_NOON)
    assert refused.value.headers["X-RateLimit-Limit"] == "3000"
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
        ledger.count(_ANONYMOUS, 1, now=_NOON)
        held2 = _hold(
            "SELECT 1 FROM datasets.daily_count "
            "WHERE caller_key IN ('tier:anonymous', %s) FOR UPDATE",
            (_ANONYMOUS.key,),
        )
        try:
            ledger.settle(reservation, 10)
            assert ledger.count(_ANONYMOUS, 1, now=_NOON) is None
        finally:
            held2.rollback()
            held2.close()
    finally:
        held.rollback()
        held.close()
    assert _spend(store, "other", "2026-12-14") == 1_000
    assert _spend(store, "anonymous", "2026-12-14") == 1_000
    assert _count(store, _ANONYMOUS.key) == 1


def test_a_reservation_queued_behind_another_waits_for_its_lock(ledger, store):
    ledger.reserve(_SIGNED_IN, 1_000, now=_NOON)
    held = _hold(
        "SELECT 1 FROM datasets.daily_count WHERE caller_key = 'tier:other' FOR UPDATE", ()
    )
    # The other reservation holds the row for 200 ms, past the statement's own 50 ms.
    release = threading.Timer(0.2, held.rollback)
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
    # Each day has a count, an anonymous day and hour, and a total.
    assert delete_aged_daily_counts(store=store, now=lambda: _NOON) == 4
    with store.transaction() as tx:
        days = {str(row["day"]) for row in tx.fetch_all("SELECT day FROM datasets.daily_count")}
    assert days == {"2026-12-11", "2026-12-14"}


def test_guest_reserves_counts_and_releases_both_subject_and_address_in_one_transaction(
    ledger, store
):
    address = _ANONYMOUS.key
    first = V2Caller(Tier.ANONYMOUS, "guest_" + "a" * 26, address_key=address, token=True)
    second = V2Caller(Tier.ANONYMOUS, "guest_" + "b" * 26, address_key=address, token=True)
    ledger.count(first, 998, now=_NOON)

    with pytest.raises(CountExhausted) as refused:
        ledger.reserve(second, 1_000, parts=3, now=_NOON)
    assert refused.value.window.remaining == 2
    assert _count(store, second.key) is None
    assert _count(store, address) == _count(store, first.key) == 998
    assert _spend(store, "anonymous", "2026-12-14") is None

    reservation = ledger.reserve(second, 1_000, parts=2, now=_NOON)
    assert _count(store, second.key) == 2
    assert _count(store, address) == 1_000
    with pytest.raises(CountExhausted):
        ledger.count(_ANONYMOUS, 1, now=_NOON)
    assert ledger.release_parts(second, 1, day=reservation.day)
    assert _count(store, second.key) == 1
    assert _count(store, address) == 999
    window = ledger.count(first, 1, now=_NOON)
    assert window.remaining == 0
    assert _count(store, first.key) == 999
    # Both rows refuse this request. The address has no parts left.
    with pytest.raises(CountExhausted) as both:
        ledger.count(first, 2, now=_NOON)
    assert both.value.window.remaining == 0
    assert _count(store, first.key) == 999
    assert _count(store, address) == 1_000
