"""The price basis of an indicator, current or constant prices, which belongs to its unit.

A measure noun states no price basis, so it reads "gross disbursements" whatever the prices. The
byline's unit token (`models.departure.UNIT_REF`) states it with the currency: "current US
dollars", "constant 2022 US dollars". Two measure partitions that differ only in price basis
are that token's options, so `measure_label` and the measure menu name neither.

The price basis follows this precedence:

1. A unit request on the identity, which can convert the answer to those prices.
2. The unit registry for a priced money unit (`UnitClass.prices`):
  `SDG_CU_USD` current, `CR_USD_K` constant, `ChainedUSDollarBaseYr2017` chained 2017;
3. The data stated for the served unit (Search's unit facet `stated_prices`), which a priced
   `measurementQualifier` states: `Nominal` current prices,
  `RealValue` constant prices. A currency unit no fact prices states no basis and reads as
  its currency noun alone ("US dollars").

A conversion to constant prices also names whose prices deflate the amount
(`dfo_data_tools.materialise.rates.recipes.deflation_basis`), since two recipes can deflate one currency and
base year by different parties: `"constant 2024 Nigerian naira, donor prices"` for aid
converted with the provider's deflator, and "constant 2024 Nigerian naira, recipient prices"
for debt converted with the recipient's deflator.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Literal

from dfo_frame_grammar import DeflationBasis

from dfo_data_tools.indexes.unit_words.unit_class import UnitClass

US_DOLLARS: Final = "US dollars"
"""The currency noun of a unit `UnitClass.currency` reads as USD."""


@dataclass(frozen=True, slots=True)
class PriceBasis:
    """Current or constant prices, with the base year of constant prices when known,
    whether constant prices are chain-linked, and whose prices deflated a conversion to
    constant prices (`deflated_by`), `None` when source prices were not converted."""

    prices: PricesKind
    base_year: int | None
    chained: bool = False
    deflated_by: DeflationBasis | None = None


def price_basis(
    *,
    requested: PriceBasis | None,
    unit_class: UnitClass | None,
    stated: PricesKind | None,
) -> PriceBasis | None:
    """The answer's price basis, or `None` when no fact states one.

    Args:
        requested: the prices and base year of the identity's unit request, when the request
            converts the answer.
        unit_class: the class of the served unit (`classify_unit`).
        stated: the price basis the data states for the served unit, None where it
            states none or the indicator reports different ones.
    """
    if requested is not None:
        return requested
    if unit_class is not None and unit_class.prices is not None:
        return PriceBasis(
            prices=unit_class.prices, base_year=unit_class.base_year, chained=unit_class.chained
        )
    return PriceBasis(prices=stated, base_year=None) if stated is not None else None


def price_basis_phrase(basis: PriceBasis | None, *, currency_noun: str) -> str:
    """The unit token's text: "current US dollars", "constant 2022 US dollars".

    Constant prices with no known base year read "constant US dollars", and chain-linked
    ones "chained 2017 US dollars". A conversion to constant prices adds whose prices
    deflated it: `"constant 2024 Nigerian naira, donor prices"`. No price basis reads the
    currency noun alone.
    """
    if basis is None:
        return currency_noun
    prices = "chained" if basis.chained else basis.prices
    if basis.prices == "constant" and basis.base_year is not None:
        phrase = f"{prices} {basis.base_year} {currency_noun}"
    else:
        phrase = f"{prices} {currency_noun}"
    if basis.prices == "constant" and basis.deflated_by is not None:
        return f"{phrase}, {deflation_phrase(basis.deflated_by)}"
    return phrase


def deflation_phrase(deflated_by: DeflationBasis) -> str:
    """Whose prices deflated a conversion to constant prices: `"donor prices"`, "recipient
    prices", or "national prices"."""
    return f"{deflated_by} prices"


def price_basis_option_label(prices: PricesKind) -> str:
    """The label of a unit option that switches to `prices`: "current prices" or
    "constant prices"."""
    return f"{prices} prices"


PricesKind = Literal["current", "constant"]
"""Current (nominal) or constant (real) prices."""
