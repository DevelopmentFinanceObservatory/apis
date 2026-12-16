"""The per-minute token buckets of `dfo_apis.v2.rates`."""

from __future__ import annotations

import pytest

from dfo_apis.v2.callers import Tier, V2Caller
from dfo_apis.v2.contract import minute_rates
from dfo_apis.v2.problems import ProblemError
from dfo_apis.v2.rates import CallerRates, RateClass, RateCount

_ANONYMOUS = V2Caller(tier=Tier.ANONYMOUS, key="ip:" + "a" * 32)
_SIGNED_IN = V2Caller(tier=Tier.SIGNED_IN, key="user:" + "b" * 32)
_SECOND = 10**9


class _Clock:
    """A monotonic clock in integer nanoseconds, moved by hand."""

    def __init__(self, origin: int = 1_000 * _SECOND) -> None:
        self.now = origin

    def __call__(self) -> int:
        return self.now


def _refused(rates: CallerRates, caller: V2Caller, rate_class: RateClass) -> ProblemError:
    with pytest.raises(ProblemError) as raised:
        rates.admit(caller, rate_class)
    assert raised.value.code == "rate_limited"
    return raised.value


@pytest.mark.parametrize(
    ("rate_class", "anonymous_rate", "retry_after"),
    [(RateClass.BUILD, 10, 6), (RateClass.WRITE, 20, 3)],
)
def test_the_contract_rate_admits_a_minute_of_requests_then_refuses_until_a_token_is_back(
    rate_class: RateClass, anonymous_rate: int, retry_after: int
) -> None:
    clock = _Clock()
    rates = CallerRates(clock=clock)
    for _ in range(anonymous_rate):
        rates.admit(_ANONYMOUS, rate_class)

    assert _refused(rates, _ANONYMOUS, rate_class).retry_after == retry_after
    rates.admit(_SIGNED_IN, rate_class)

    clock.now += (retry_after - 1) * _SECOND
    _refused(rates, _ANONYMOUS, rate_class)
    clock.now += _SECOND
    rates.admit(_ANONYMOUS, rate_class)
    _refused(rates, _ANONYMOUS, rate_class)


def test_a_bucket_refills_no_further_than_the_rate() -> None:
    clock = _Clock()
    rates = CallerRates(clock=clock)
    rates.admit(_ANONYMOUS, RateClass.BUILD)
    clock.now += 3_600 * _SECOND

    for _ in range(10):
        rates.admit(_ANONYMOUS, RateClass.BUILD)
    _refused(rates, _ANONYMOUS, RateClass.BUILD)


def test_the_map_keeps_max_buckets_and_evicts_the_least_recently_used() -> None:
    rates = CallerRates(
        rates={tier: dict.fromkeys(RateClass, 1) for tier in Tier},
        clock=_Clock(),
        max_buckets=2,
    )
    a, b, c = (V2Caller(tier=Tier.ANONYMOUS, key=key) for key in "abc")
    rates.admit(a, RateClass.BUILD)
    rates.admit(b, RateClass.BUILD)
    _refused(rates, a, RateClass.BUILD)

    rates.admit(c, RateClass.BUILD)

    assert len(rates) == 2
    _refused(rates, a, RateClass.BUILD)
    rates.admit(b, RateClass.BUILD)


@pytest.mark.parametrize("origin", [0, 1_000 * _SECOND, 100_000 * _SECOND, 7 * _SECOND + 1])
@pytest.mark.parametrize(
    ("tier", "rate_class"), [(tier, rate_class) for tier in Tier for rate_class in RateClass]
)
def test_a_full_bucket_admits_exactly_its_rate_at_any_clock_origin(
    tier: Tier, rate_class: RateClass, origin: int
) -> None:
    caller = V2Caller(tier=tier, key="k")
    capacity = minute_rates()[tier][rate_class]
    clock = _Clock(origin)
    rates = CallerRates(clock=clock)

    counts = [rates.admit(caller, rate_class) for _ in range(capacity)]

    assert [count.remaining for count in counts] == list(range(capacity - 1, -1, -1))
    _refused(rates, caller, rate_class)
    # A token is back a refill interval later, in whole nanoseconds, and not one before.
    back = -(-60 * _SECOND // capacity)
    clock.now += back - 1
    _refused(rates, caller, rate_class)
    clock.now += 1
    assert rates.admit(caller, rate_class).remaining == 0


def test_a_count_gives_the_limit_the_tokens_left_and_the_seconds_to_full() -> None:
    clock = _Clock()
    rates = CallerRates(clock=clock)

    assert rates.admit(_ANONYMOUS, RateClass.BUILD) == RateCount(limit=10, remaining=9, reset=6)
    assert rates.admit(_ANONYMOUS, RateClass.BUILD) == RateCount(limit=10, remaining=8, reset=12)
    clock.now += 7 * _SECOND
    assert rates.admit(_ANONYMOUS, RateClass.BUILD) == RateCount(limit=10, remaining=8, reset=11)
    for _ in range(8):
        rates.admit(_ANONYMOUS, RateClass.BUILD)

    refused = _refused(rates, _ANONYMOUS, RateClass.BUILD)

    assert refused.headers == {
        "X-RateLimit-Limit": "10",
        "X-RateLimit-Remaining": "0",
        "X-RateLimit-Reset": "59",
    }
    assert refused.retry_after == 5
