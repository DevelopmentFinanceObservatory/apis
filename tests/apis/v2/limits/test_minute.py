"""The per-minute token buckets of `dfo_apis.v2.limits.minute`."""

from __future__ import annotations

import pytest

from dfo_apis.v2.api_keys import KeyedAccount
from dfo_apis.v2.callers import Tier, V2Caller
from dfo_apis.v2.limits.ledger import (
    BUILD_CLASS,
    CALL_CLASS,
    READ_HEAVY_CLASS,
    WRITE_CLASS,
    Window,
    caller_limits,
)
from dfo_apis.v2.limits.minute import MinuteBuckets, RateLimited

_ANONYMOUS = V2Caller(tier=Tier.ANONYMOUS, key="ip:" + "a" * 32)
_SIGNED_IN = V2Caller(tier=Tier.SIGNED_IN, key="user:" + "b" * 32)


_SECOND = 10**9


def _rate(caller: V2Caller, metered_class: str) -> int:
    """The limit of each of the caller's buckets of a class whose buckets have one limit."""
    (limit,) = {limit for _, limit in caller_limits(caller, metered_class, "minute")}
    assert limit is not None
    return limit


class _Clock:
    """A monotonic clock in integer nanoseconds, moved by hand."""

    def __init__(self, origin: int = 1_000 * _SECOND) -> None:
        self.now = origin

    def __call__(self) -> int:
        return self.now


def _refused(buckets: MinuteBuckets, caller: V2Caller, metered_class: str) -> RateLimited:
    with pytest.raises(RateLimited) as raised:
        buckets.take(caller, metered_class)
    assert raised.value.code == "rate_limited"
    return raised.value


@pytest.mark.parametrize(
    ("metered_class", "anonymous_rate", "retry_after"),
    [(BUILD_CLASS, 10, 6), (WRITE_CLASS, 20, 3)],
)
def test_the_contract_rate_admits_a_minute_of_requests_then_refuses_until_a_token_is_back(
    metered_class: str, anonymous_rate: int, retry_after: int
) -> None:
    clock = _Clock()
    buckets = MinuteBuckets(clock=clock)
    for _ in range(anonymous_rate):
        buckets.take(_ANONYMOUS, metered_class)

    assert _refused(buckets, _ANONYMOUS, metered_class).retry_after == retry_after
    buckets.take(_SIGNED_IN, metered_class)

    clock.now += (retry_after - 1) * _SECOND
    _refused(buckets, _ANONYMOUS, metered_class)
    clock.now += _SECOND
    buckets.take(_ANONYMOUS, metered_class)
    _refused(buckets, _ANONYMOUS, metered_class)


@pytest.mark.parametrize("metered_class", [READ_HEAVY_CLASS, WRITE_CLASS])
def test_a_subject_in_two_tiers_has_the_allowance_of_each(metered_class: str) -> None:
    clock = _Clock(origin=30 * 86_400 * _SECOND)
    buckets = MinuteBuckets(clock=clock)
    callers = [V2Caller(tier=tier, key="admin") for tier in (Tier.FIRST_PARTY, Tier.SIGNED_IN)]
    limits = [_rate(caller, metered_class) for caller in callers]
    assert limits[0] != limits[1]

    for caller, limit in zip(callers, limits, strict=True):
        windows = [buckets.take(caller, metered_class) for _ in range(limit)]
        assert (windows[0].remaining, windows[-1].remaining) == (limit - 1, 0)
    for caller in callers * 2:
        assert _refused(buckets, caller, metered_class).retry_after == 1


def test_a_bucket_refills_no_further_than_the_rate() -> None:
    clock = _Clock()
    buckets = MinuteBuckets(clock=clock)
    buckets.take(_ANONYMOUS, BUILD_CLASS)
    clock.now += 3_600 * _SECOND

    for _ in range(10):
        buckets.take(_ANONYMOUS, BUILD_CLASS)
    _refused(buckets, _ANONYMOUS, BUILD_CLASS)


def test_the_map_keeps_max_buckets_and_evicts_the_least_recently_used() -> None:
    buckets = MinuteBuckets(clock=_Clock(), max_buckets=2)
    a, b, c = (V2Caller(tier=Tier.ANONYMOUS, key=key) for key in "abc")
    for _ in range(10):
        buckets.take(a, BUILD_CLASS)
        buckets.take(b, BUILD_CLASS)
    _refused(buckets, b, BUILD_CLASS)
    _refused(buckets, a, BUILD_CLASS)

    buckets.take(c, BUILD_CLASS)

    assert len(buckets) == 2
    _refused(buckets, a, BUILD_CLASS)
    buckets.take(b, BUILD_CLASS)


@pytest.mark.parametrize("origin", [0, 1_000 * _SECOND, 100_000 * _SECOND, 7 * _SECOND + 1])
@pytest.mark.parametrize(
    ("tier", "metered_class"),
    [(tier, metered_class) for tier in Tier for metered_class in (BUILD_CLASS, WRITE_CLASS)],
)
def test_a_full_bucket_admits_exactly_its_rate_at_any_clock_origin(
    tier: Tier, metered_class: str, origin: int
) -> None:
    caller = V2Caller(tier=tier, key="k")
    limit = _rate(caller, metered_class)
    clock = _Clock(origin)
    buckets = MinuteBuckets(clock=clock)

    windows = [buckets.take(caller, metered_class) for _ in range(limit)]

    assert [window.remaining for window in windows] == list(range(limit - 1, -1, -1))
    _refused(buckets, caller, metered_class)
    # A token is back a refill interval later, in whole nanoseconds, and not one before.
    back = -(-60 * _SECOND // limit)
    clock.now += back - 1
    _refused(buckets, caller, metered_class)
    clock.now += 1
    assert buckets.take(caller, metered_class).remaining == 0


def test_a_window_gives_the_limit_the_tokens_left_and_the_seconds_to_full() -> None:
    clock = _Clock()
    buckets = MinuteBuckets(clock=clock)

    assert buckets.take(_ANONYMOUS, BUILD_CLASS) == Window(limit=10, used=1, reset_seconds=6)
    assert buckets.take(_ANONYMOUS, BUILD_CLASS) == Window(limit=10, used=2, reset_seconds=12)
    clock.now += 7 * _SECOND
    assert buckets.take(_ANONYMOUS, BUILD_CLASS) == Window(limit=10, used=2, reset_seconds=11)
    for _ in range(8):
        buckets.take(_ANONYMOUS, BUILD_CLASS)

    refused = _refused(buckets, _ANONYMOUS, BUILD_CLASS)

    assert refused.headers == {
        "X-RateLimit-Limit": "10",
        "X-RateLimit-Remaining": "0",
        "X-RateLimit-Reset": "59",
    }
    assert refused.retry_after == 5


def test_a_check_refuses_as_a_take_would_and_takes_no_token() -> None:
    buckets = MinuteBuckets(clock=_Clock())
    for _ in range(_rate(_ANONYMOUS, BUILD_CLASS) - 1):
        buckets.take(_ANONYMOUS, BUILD_CLASS)
    for _ in range(3):
        assert buckets.check(_ANONYMOUS, BUILD_CLASS).remaining == 1
    buckets.take(_ANONYMOUS, BUILD_CLASS)
    with pytest.raises(RateLimited) as raised:
        buckets.check(_ANONYMOUS, BUILD_CLASS)
    assert raised.value.headers == _refused(buckets, _ANONYMOUS, BUILD_CLASS).headers


def test_a_token_given_back_is_free_again_and_never_fills_a_bucket_past_its_limit() -> None:
    clock = _Clock()
    buckets = MinuteBuckets(clock=clock)
    guest = V2Caller(Tier.ANONYMOUS, "guest_" + "a" * 26, address_key="ip:" + "a" * 32, token=True)
    limit = _rate(guest, BUILD_CLASS)
    for _ in range(limit):
        buckets.take(guest, BUILD_CLASS)

    buckets.give_back(guest, BUILD_CLASS)
    assert buckets.take(guest, BUILD_CLASS).remaining == 0

    clock.now += 60 * _SECOND
    buckets.give_back(guest, BUILD_CLASS)
    assert buckets.check(guest, BUILD_CLASS) == Window(limit=limit, used=0, reset_seconds=0)
    for _ in range(limit):
        buckets.take(guest, BUILD_CLASS)
    _refused(buckets, guest, BUILD_CLASS)


def _keyed(**limits: int) -> V2Caller:
    keyed = KeyedAccount(key_id="k", account="account", **limits)
    return V2Caller(tier=Tier.SIGNED_IN, key="account", token=True, keyed=keyed)


@pytest.mark.parametrize(
    ("limits", "calls", "writes"),
    [({}, 600, 60), ({"rate_limit": 900}, 900, 90), ({"rate_limit": 30}, 30, 60)],
)
def test_an_accounts_own_rate_replaces_the_call_limit_and_only_raises_the_others(
    limits: dict[str, int], calls: int, writes: int
) -> None:
    caller = _keyed(**limits)
    assert _rate(caller, CALL_CLASS) == calls
    assert _rate(caller, WRITE_CLASS) == writes


def test_a_changed_rate_starts_a_bucket_of_its_own() -> None:
    buckets = MinuteBuckets(clock=lambda: 0)
    before, after = _keyed(rate_limit=2), _keyed(rate_limit=5)
    for _ in range(2):
        buckets.take(before, CALL_CLASS)
    _refused(buckets, before, CALL_CLASS)
    assert buckets.take(after, CALL_CLASS).remaining == 4
