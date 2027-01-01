"""The keys and limits that count a caller, and what the visitors at one address share."""

import pytest

from dfo_apis.stores.database.component_counts import keyed_count_key
from dfo_apis.v2.api_keys import KeyedAccount
from dfo_apis.v2.callers import Credential, Tier, V2Caller
from dfo_apis.v2.limits import ledger as ledger_module
from dfo_apis.v2.limits.ledger import (
    ANSWER_CLASS,
    WRITE_CLASS,
    Window,
    caller_limits,
    component_count_keys,
    tier_limits,
)
from dfo_apis.v2.limits.minute import MinuteBuckets, RateLimited
from tests.apis.v2.token_support import ADDRESS, GUEST

_GUEST = V2Caller(Tier.ANONYMOUS, GUEST, address_key=ADDRESS, token=True)
_OTHER_GUEST = V2Caller(Tier.ANONYMOUS, "guest_" + "b" * 26, address_key=ADDRESS, token=True)


_COOKIELESS = V2Caller(Tier.ANONYMOUS, ADDRESS)
_MCP = V2Caller(Tier.ANONYMOUS, ADDRESS, credential=Credential.MCP_ADDRESS)


def _use(buckets: MinuteBuckets, caller: V2Caller, metered_class: str = ANSWER_CLASS) -> Window:
    """Take tokens until `caller` is refused, and return the refusing window."""
    for _ in range(1_000):
        try:
            buckets.take(caller, metered_class)
        except RateLimited as refused:
            return refused.window
    raise AssertionError("never refused")


def test_each_visitor_at_an_address_has_its_own_answers_up_to_the_addresss_total():
    buckets = MinuteBuckets(clock=lambda: 0)
    guests = [
        V2Caller(Tier.ANONYMOUS, f"guest_{n:026}", address_key=ADDRESS, token=True)
        for n in range(12)
    ]
    windows = [_use(buckets, guest) for guest in guests[:11]]
    assert {(window.limit, window.remaining) for window in windows} == {(20, 0)}
    # The guests used none of the cookieless caller's own limit.
    for _ in range(10):
        assert buckets.take(_COOKIELESS, ANSWER_CLASS).remaining >= 10
    nearest = buckets.take(guests[11], ANSWER_CLASS)
    assert (nearest.limit, nearest.remaining) == (240, 9)
    assert _use(buckets, guests[11]).limit == 240
    # A new guest token and a caller without one meet the same total.
    assert _use(buckets, _GUEST).limit == _use(buckets, _COOKIELESS).limit == 240
    assert buckets.take(_MCP, ANSWER_CLASS).remaining == 299


def test_visitors_at_an_address_share_one_limit_in_a_class_with_no_address_total():
    buckets = MinuteBuckets(clock=lambda: 0)
    assert _use(buckets, _GUEST, WRITE_CLASS).limit == 20
    for caller in (_OTHER_GUEST, _COOKIELESS, _MCP):
        with pytest.raises(RateLimited):
            buckets.take(caller, WRITE_CLASS)


def test_a_guest_whose_subject_is_empty_does_not_consume_a_new_address_bucket():
    buckets = MinuteBuckets(clock=lambda: 0)
    _use(buckets, _GUEST)
    second_address = "ip:" + "b" * 32
    moved = V2Caller(Tier.ANONYMOUS, GUEST, address_key=second_address, token=True)
    with pytest.raises(RateLimited):
        buckets.take(moved, ANSWER_CLASS)
    assert len(buckets) == 2


@pytest.mark.parametrize(
    ("caller", "minute", "day"),
    [
        (_GUEST, {GUEST: 20, ADDRESS: 240}, {GUEST: 1_000, ADDRESS: 5_000}),
        (
            _COOKIELESS,
            {f"visitor {ADDRESS}": 20, ADDRESS: 240},
            {f"visitor {ADDRESS}": 1_000, ADDRESS: 5_000},
        ),
        (_MCP, {f"mcp {ADDRESS}": 300}, {f"mcp {ADDRESS}": 5_000}),
        (
            V2Caller(Tier.ANONYMOUS, "conversation:c", credential=Credential.CONVERSATION),
            {"conversation:c": 20},
            {"conversation:c": 1_000},
        ),
        (V2Caller(Tier.SIGNED_IN, "account"), {"account": 60}, {"account": 10_000}),
        (
            V2Caller(Tier.SIGNED_IN, "account", keyed=KeyedAccount(key_id="k", account="account")),
            {"account": 60},
            {"account": 10_000},
        ),
    ],
    ids=["guest", "cookieless", "mcp", "conversation", "signed-in", "api-key"],
)
def test_the_keys_and_limits_that_count_a_callers_answers(caller, minute, day):
    assert dict(caller_limits(caller, ANSWER_CLASS, "minute")) == minute
    assert dict(caller_limits(caller, ANSWER_CLASS, "day")) == day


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
    assert component_count_keys(tokenless, cite=False) == ((ADDRESS, "component", 500),)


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
