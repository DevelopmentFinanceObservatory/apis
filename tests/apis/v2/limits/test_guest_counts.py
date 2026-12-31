"""Guests share the anonymous address window, and component quotas use their own classes."""

import pytest

from dfo_apis.stores.database.component_counts import keyed_count_key
from dfo_apis.v2.api_keys import KeyedAccount
from dfo_apis.v2.callers import Tier, V2Caller
from dfo_apis.v2.limits import ledger as ledger_module
from dfo_apis.v2.limits.ledger import ANSWER_CLASS, component_count_keys, tier_limits
from dfo_apis.v2.limits.minute import MinuteBuckets, RateLimited
from tests.apis.v2.token_support import ADDRESS, GUEST

_GUEST = V2Caller(Tier.ANONYMOUS, GUEST, address_key=ADDRESS, token=True)
_OTHER_GUEST = V2Caller(Tier.ANONYMOUS, "guest_" + "b" * 26, address_key=ADDRESS, token=True)


def test_twenty_answers_from_two_guests_exhaust_the_shared_address_bucket():
    buckets = MinuteBuckets(clock=lambda: 0)
    for _ in range(10):
        buckets.take(_GUEST, ANSWER_CLASS)
        last = buckets.take(_OTHER_GUEST, ANSWER_CLASS)
    assert last.remaining == 0

    with pytest.raises(RateLimited) as refused:
        buckets.take(_GUEST, ANSWER_CLASS)
    assert refused.value.window.remaining == 0
    assert buckets.check(V2Caller(Tier.ANONYMOUS, GUEST), ANSWER_CLASS).remaining == 10
    with pytest.raises(RateLimited):
        buckets.take(V2Caller(Tier.ANONYMOUS, ADDRESS), ANSWER_CLASS)


def test_a_guest_whose_subject_is_empty_does_not_consume_a_new_address_bucket():
    buckets = MinuteBuckets(clock=lambda: 0)
    for _ in range(20):
        buckets.take(_GUEST, ANSWER_CLASS)
    second_address = "ip:" + "b" * 32
    moved = V2Caller(Tier.ANONYMOUS, GUEST, address_key=second_address, token=True)
    with pytest.raises(RateLimited):
        buckets.take(moved, ANSWER_CLASS)
    assert buckets.check(V2Caller(Tier.ANONYMOUS, second_address), ANSWER_CLASS).remaining == 20


def test_component_writes_have_the_limits_of_the_authenticated_writer():
    signed_in = V2Caller(Tier.SIGNED_IN, "account", token=True)
    first_party = V2Caller(Tier.FIRST_PARTY, "website", token=True)
    assert component_count_keys(signed_in, cite=True) == (
        ("account", "component", 500),
        ("account", "cite", 50),
    )
    assert component_count_keys(first_party, cite=True) == ()
    assert component_count_keys(_GUEST, cite=False) == (
        (GUEST, "component", 500),
        (ADDRESS, "component", 500),
    )
    tokenless = V2Caller(Tier.ANONYMOUS, ADDRESS)
    assert component_count_keys(tokenless, cite=False) == ((ADDRESS, "component-tokenless", 50),)


@pytest.mark.parametrize(
    ("daily_limit", "scale", "row", "components", "cites"),
    [
        (25_000, 1, keyed_count_key("account"), 1_250, 125),
        (25_000, 100, keyed_count_key("account"), 125_000, 12_500),
        (10_000, 1, "account", 500, 50),
        (None, 1, "account", 500, 50),
    ],
)
def test_an_account_with_more_calls_counts_its_keys_writes_apart_under_raised_limits(
    monkeypatch, request, daily_limit, scale, row, components, cites
):
    monkeypatch.setattr(ledger_module, "_daily_scale", lambda: scale)
    tier_limits.cache_clear()
    request.addfinalizer(tier_limits.cache_clear)
    keyed = KeyedAccount(key_id="k", account="account", daily_limit=daily_limit)
    caller = V2Caller(Tier.SIGNED_IN, "account", token=True, keyed=keyed)
    assert component_count_keys(caller, cite=True) == (
        (row, "component", components),
        (row, "cite", cites),
    )
