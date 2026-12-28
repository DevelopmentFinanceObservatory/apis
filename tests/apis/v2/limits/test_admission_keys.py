"""A request made with an API key is counted as a `call` beside its own class."""

import asyncio

import pytest
from starlette.requests import Request

from dfo_apis.v2.api_keys import KeyedAccount
from dfo_apis.v2.callers import Tier, V2Caller
from dfo_apis.v2.limits.admission import Admission
from dfo_apis.v2.limits.ledger import CALL_CLASS, READ_HEAVY_CLASS
from dfo_apis.v2.limits.minute import MinuteBuckets, RateLimited

_TOKEN = V2Caller(Tier.SIGNED_IN, "account", token=True)


class _Ledger:
    def __init__(self) -> None:
        self.counted: list[str] = []

    def count(self, caller, amount, *, metered_class):
        self.counted.append(metered_class)

    def count_call(self, caller):
        self.counted.append(CALL_CLASS)


def _keyed(rate_limit: int) -> V2Caller:
    keyed = KeyedAccount(key_id="k", account="account", rate_limit=rate_limit)
    return V2Caller(Tier.SIGNED_IN, "account", token=True, keyed=keyed)


def _admission(caller: V2Caller, ledger: _Ledger) -> Admission:
    return Admission(
        caller_of=lambda request: caller,
        address_of=lambda request: caller,
        buckets=MinuteBuckets(clock=lambda: 0),
        ledger=lambda: ledger,  # type: ignore[arg-type, return-value]
    )


def _request() -> Request:
    return Request({"type": "http", "method": "GET", "path": "/v2", "headers": []})


@pytest.mark.parametrize("count_daily", [True, False])
def test_each_admitted_request_of_a_key_is_one_call(count_daily):
    for caller, calls in ((_keyed(5), [CALL_CLASS]), (_TOKEN, [])):
        ledger = _Ledger()
        admission = _admission(caller, ledger)
        asyncio.run(admission.admit(_request(), READ_HEAVY_CLASS, count_daily=count_daily))
        assert ledger.counted == calls + [READ_HEAVY_CLASS] * count_daily


def test_an_account_at_its_rate_is_refused_and_keeps_its_other_buckets():
    ledger, caller = _Ledger(), _keyed(1)
    admission = _admission(caller, ledger)
    asyncio.run(admission.admit(_request(), READ_HEAVY_CLASS, count_daily=False))
    left = admission.buckets.check(caller, READ_HEAVY_CLASS).remaining

    with pytest.raises(RateLimited):
        admission.screen(_request(), READ_HEAVY_CLASS)
    with pytest.raises(RateLimited) as refused:
        asyncio.run(admission.admit(_request(), READ_HEAVY_CLASS))
    assert refused.value.window.limit == 1
    assert admission.buckets.check(caller, READ_HEAVY_CLASS).remaining == left
    assert ledger.counted == [CALL_CLASS]
