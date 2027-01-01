"""The plain-language price basis of a currency unit, one vocabulary for retrieval and analysis."""

from __future__ import annotations

_CURRENCY_NAMES = {"USD": "US dollars", "EUR": "euros", "GBP": "pounds sterling"}


def price_basis_reading(
    *,
    currency: str,
    prices: str,
    base_year: int | str | None,
    deflation_basis: str | None = None,
) -> str:
    """Such as "constant 2020 prices, euros". Any `deflation_basis` is named as given, so this never
    raises.
    """
    name = _CURRENCY_NAMES.get(currency, currency)
    if prices == "current":
        return f"current prices, {name}"
    basis = "constant prices" if base_year is None else f"constant {base_year} prices"
    if deflation_basis is None:
        return f"{basis}, {name}"
    return f"{basis}, {name}, {deflation_basis} prices"
