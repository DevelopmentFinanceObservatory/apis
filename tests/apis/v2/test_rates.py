"""The per-minute token buckets of `dfo_apis.v2.rates`."""

from __future__ import annotations

import pytest

from dfo_apis.v2.callers import Tier, V2Caller
from dfo_apis.v2.problems import ProblemError
from dfo_apis.v2.rates import CallerRates, RateClass

_ANONYMOUS = V2Caller(tier=Tier.ANONYMOUS, key="ip:" + "a" * 32)
_SIGNED_IN = V2Caller(tier=Tier.SIGNED_IN, key="user:" + "b" * 32)


class _Clock:
    def __init__(self) -> None:
        self.now = 1_000.0

    def __call__(self) -> float:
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

    clock.now += retry_after - 1
    _refused(rates, _ANONYMOUS, rate_class)
    clock.now += 1
    rates.admit(_ANONYMOUS, rate_class)
    _refused(rates, _ANONYMOUS, rate_class)


def test_a_bucket_refills_no_further_than_the_rate() -> None:
    clock = _Clock()
    rates = CallerRates(clock=clock)
    rates.admit(_ANONYMOUS, RateClass.BUILD)
    clock.now += 3_600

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
