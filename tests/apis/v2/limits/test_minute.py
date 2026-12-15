"""The per-minute token buckets of `dfo_apis.v2.limits.minute`."""

from __future__ import annotations

import pytest

from dfo_apis.v2.callers import Tier, V2Caller
from dfo_apis.v2.limits.ledger import BUILD_CLASS, WRITE_CLASS
from dfo_apis.v2.limits.minute import MinuteBuckets, RateLimited

_ANONYMOUS = V2Caller(tier=Tier.ANONYMOUS, key="ip:" + "a" * 32)
_SIGNED_IN = V2Caller(tier=Tier.SIGNED_IN, key="user:" + "b" * 32)


class _Clock:
    def __init__(self) -> None:
        self.now = 1_000.0

    def __call__(self) -> float:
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

    clock.now += retry_after - 1
    _refused(buckets, _ANONYMOUS, metered_class)
    clock.now += 1
    buckets.take(_ANONYMOUS, metered_class)
    _refused(buckets, _ANONYMOUS, metered_class)


def test_a_bucket_refills_no_further_than_the_rate() -> None:
    clock = _Clock()
    buckets = MinuteBuckets(clock=clock)
    buckets.take(_ANONYMOUS, BUILD_CLASS)
    clock.now += 3_600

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
