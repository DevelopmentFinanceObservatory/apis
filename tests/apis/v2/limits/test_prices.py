"""The price table's cost arithmetic, the spend settings' split, and the /56 caller key."""

from __future__ import annotations

from decimal import Decimal

import pytest
from pydantic import ValidationError
from starlette.requests import Request

from dfo_apis.datasets.admission.principals import Principals
from dfo_apis.v2.callers import Tier, v2_caller
from dfo_apis.v2.limits.prices import (
    PRICES,
    SpendSettings,
    TokenPrice,
    UnpricedModel,
    cost_micros,
    max_cost_micros,
    price_of,
)
from dfo_data_tools.platform.runtime.config import CallerSettings

_PRICE = TokenPrice(
    input_usd_per_million=Decimal("0.10"),
    output_usd_per_million=Decimal("0.40"),
    call_usd=Decimal("0.0001"),
    max_output_tokens=1_000,
)


def test_a_cost_is_tokens_times_prices_plus_the_call_price_rounded_up():
    # 1,234 x 0.10 + 567 x 0.40 + 100 = 450.2 micro-USD.
    assert cost_micros(_PRICE, input_tokens=1_234, output_tokens=567) == 451


def test_the_most_a_call_costs_takes_its_output_limit_for_every_call():
    # Two attempts: 2 x (500 x 0.10 + 1,000 x 0.40 + 100).
    assert max_cost_micros(_PRICE, input_tokens=500, calls=2) == 1_100


def test_jev_bills_input_only_at_its_documented_price():
    """Jev's documented price is US$0.042 per million input tokens with output free, so a
    request at its documented 65,536-token maximum reserves 2,753 micro-USD whatever it
    answers."""
    from dfo_apis.search.runtime.clients.jev_split import JEV_REQUEST_TOKENS

    for model in ("jev-1.13.0", "jev-1.14.0"):
        price = PRICES[model]
        assert not price.bills_output
        assert max_cost_micros(price, input_tokens=JEV_REQUEST_TOKENS, calls=2) == 2 * 2_753
        assert cost_micros(price, input_tokens=JEV_REQUEST_TOKENS, output_tokens=10**9) == 2_753


@pytest.mark.parametrize(
    ("model", "input_usd", "output_usd"),
    [("gemini-3.5-flash-lite", "0.30", "2.50"), ("gemini-decision-1", "0.10", "0")],
)
def test_gemini_rows_carry_googles_list_prices(model, input_usd, output_usd):
    """Flash-Lite bills its thinking tokens as output, so a call at its 16,384-token cap
    reserves the cap at the output price: 1,000 x 0.30 + 16,384 x 2.50 = 41,260 micro-USD."""
    price = PRICES[model]
    assert (price.input_usd_per_million, price.output_usd_per_million) == (
        Decimal(input_usd),
        Decimal(output_usd),
    )
    if model == "gemini-3.5-flash-lite":
        assert max_cost_micros(price, input_tokens=1_000) == 41_260


def test_every_configured_model_has_a_price_and_an_unknown_one_refuses():
    from dfo_apis.search.runtime.config import SearchSettings

    fields = SearchSettings.model_fields
    for name in ("engine_model", "move_decision_model", "jev_model"):
        assert fields[name].default in PRICES
    with pytest.raises(UnpricedModel):
        price_of("unpriced-model")


def test_every_model_named_in_search_code_has_a_price():
    """A model id written as a literal, such as a setting's default, is priced too."""
    import re
    from pathlib import Path

    import dfo_apis.search

    root = Path(dfo_apis.search.__file__).parent
    named = {
        match
        for path in root.rglob("*.py")
        for match in re.findall(r'= ?"((?:jev|gemini)-[^"]+)"', path.read_text(encoding="utf-8"))
    }
    assert named, "the scan found no model literals"
    assert sorted(named - set(PRICES)) == []


def test_the_default_ceiling_splits_forty_sixty_with_a_sixth_an_hour(monkeypatch):
    for name in ("CEILING_USD", "ANONYMOUS_SHARE", "ANONYMOUS_HOURLY_FRACTION"):
        monkeypatch.delenv(f"DFO_SPEND_{name}", raising=False)
    settings = SpendSettings()
    assert settings.ceiling_micros == 10_000_000
    assert settings.anonymous_micros == 4_000_000
    assert settings.other_micros == 6_000_000
    assert settings.anonymous_hourly_micros == 666_666
    monkeypatch.setenv("DFO_SPEND_CEILING_USD", "2.5")
    assert SpendSettings().anonymous_micros == 1_000_000


@pytest.mark.parametrize(
    ("field", "share"),
    [
        ("caller_fraction", "0.1"),
        ("mcp_address_fraction", "0.5"),
        ("caller_hourly_fraction", "0.5"),
    ],
)
def test_a_callers_fraction_lies_above_zero_up_to_one(monkeypatch, field, share):
    name = f"DFO_SPEND_{field.upper()}"
    monkeypatch.delenv(name, raising=False)
    default = SpendSettings()
    assert getattr(default, field) == Decimal(share)
    monkeypatch.setenv(name, "1")
    assert getattr(SpendSettings(), field) == 1
    for outside in ("0", "-0.1", "1.01"):
        monkeypatch.setenv(name, outside)
        with pytest.raises(ValidationError):
            SpendSettings()


def _caller(address: str):
    request = Request(
        {"type": "http", "headers": [(b"x-forwarded-for", address.encode())], "client": None}
    )
    return v2_caller(
        request,
        principals=Principals(header="x-dfo-principal", secrets=()),
        caller=CallerSettings(caller_hmac_key="k", caller_principal="", trusted_proxy_hops=0),
    )


@pytest.mark.parametrize(
    ("first", "second", "shared"),
    [
        ("2001:db8:1:200::1", "2001:db8:1:2ff:ffff::9", True),
        ("2001:db8:1:200::1", "2001:db8:1:300::1", False),
        ("203.0.113.7", "203.0.113.8", False),
    ],
)
def test_an_anonymous_ipv6_caller_is_keyed_by_its_56(first, second, shared):
    one, two = _caller(first), _caller(second)
    assert one.tier is Tier.ANONYMOUS
    assert (one.key == two.key) is shared
