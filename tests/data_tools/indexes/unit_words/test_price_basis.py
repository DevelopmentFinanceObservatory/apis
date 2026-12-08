"""Tests the price basis the unit token states."""

from __future__ import annotations

import pytest

from dfo_data_tools.indexes.unit_words.price_basis import (
    US_DOLLARS,
    PriceBasis,
    price_basis,
    price_basis_phrase,
)
from dfo_data_tools.indexes.unit_words.unit_class import classify_unit

_USD = classify_unit(unit="CurrencyUSD", denominator=None, currency_units={"CurrencyUSD": "USD"})
_CHAINED = classify_unit(unit="ChainedUSDollarBaseYr2017", denominator=None, currency_units={})


@pytest.mark.parametrize(
    ("requested", "unit_class", "stated", "expected"),
    [
        pytest.param(None, _USD, "current", PriceBasis("current", None), id="stated-current"),
        pytest.param(None, _USD, "constant", PriceBasis("constant", None), id="stated-constant"),
        pytest.param(
            None, _CHAINED, None, PriceBasis("constant", 2017, chained=True), id="chained-unit"
        ),
        pytest.param(
            PriceBasis("constant", 2022),
            _USD,
            "current",
            PriceBasis("constant", 2022),
            id="request-converts-current",
        ),
        pytest.param(None, _USD, None, None, id="currency-unit-states-none"),
        pytest.param(None, None, None, None, id="nothing-states-one"),
    ],
)
def test_price_basis(requested, unit_class, stated, expected) -> None:
    assert price_basis(requested=requested, unit_class=unit_class, stated=stated) == expected


@pytest.mark.parametrize(
    ("basis", "expected"),
    [
        (PriceBasis("current", None), "current US dollars"),
        (PriceBasis("constant", 2022), "constant 2022 US dollars"),
        (PriceBasis("constant", None), "constant US dollars"),
        (
            PriceBasis("constant", 2024, deflated_by="donor"),
            "constant 2024 US dollars, donor prices",
        ),
        (PriceBasis("current", None, deflated_by="donor"), "current US dollars"),
        (None, "US dollars"),
    ],
)
def test_price_basis_phrase(basis: PriceBasis | None, expected: str) -> None:
    assert price_basis_phrase(basis, currency_noun=US_DOLLARS) == expected
