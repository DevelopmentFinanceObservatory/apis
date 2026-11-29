"""The plain-language price basis of a currency unit, such as "current prices,
US dollars", "constant 2020 prices, euros" or, for an amount a conversion deflated by
one party's prices, "constant 2024 prices, NGN, donor prices".

The `get_data` digest reads a recognised unit code this way, and the unit
refusals (`dfo_analysis_engine.refusal`) label a converted unit the same way, so a
model meets one vocabulary for units across retrieval and analysis.
"""

from __future__ import annotations

# Currencies named in words. Any other currency is named by its code.
_CURRENCY_NAMES = {"USD": "US dollars", "EUR": "euros", "GBP": "pounds sterling"}


def price_basis_reading(
    *,
    currency: str,
    prices: str,
    base_year: int | str | None,
    deflation_basis: str | None = None,
) -> str:
    """The price basis, then `currency`'s name, joined by a comma. `prices`
    is `current` or `constant`, and a constant basis names `base_year` when
    it has one: "current prices, US dollars", "constant 2020 prices, euros",
    "constant prices, JPY". A `deflation_basis` names whose prices deflated
    the amount and follows as its own phrase: "constant 2024 prices, NGN,
    donor prices". A current-price amount was deflated by no one, so its
    reading names no basis: "current prices, US dollars".

    The frame grammar admits only a basis in `DEFLATION_BASES` at constant
    prices (`validate_unit_request`), so a `UnitRequest` holds no other. A
    reading renders text, refusal wording among it, so it names any other
    basis as given and never raises.
    """
    name = _CURRENCY_NAMES.get(currency, currency)
    if prices == "current":
        return f"current prices, {name}"
    basis = "constant prices" if base_year is None else f"constant {base_year} prices"
    if deflation_basis is None:
        return f"{basis}, {name}"
    return f"{basis}, {name}, {deflation_basis} prices"
