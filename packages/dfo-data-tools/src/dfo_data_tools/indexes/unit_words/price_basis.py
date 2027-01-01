"""The price basis of an indicator, current or constant prices, which the byline's unit token states
with the currency.

Precedence: a unit request on the identity, then the unit registry, then the data's stated prices.
With none, no basis is stated. A conversion to constant prices also names whose prices deflate,
since two recipes can differ in that.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Literal

from dfo_frame_grammar import DeflationBasis

from dfo_data_tools.indexes.unit_words.unit_class import UnitClass

US_DOLLARS: Final = "US dollars"


@dataclass(frozen=True, slots=True)
class PriceBasis:
    """`deflated_by` is `None` when source prices were not converted."""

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
        stated: what the data states for the served unit, `None` if nothing or mixed.
    """
    if requested is not None:
        return requested
    if unit_class is not None and unit_class.prices is not None:
        return PriceBasis(
            prices=unit_class.prices, base_year=unit_class.base_year, chained=unit_class.chained
        )
    return PriceBasis(prices=stated, base_year=None) if stated is not None else None


def price_basis_phrase(basis: PriceBasis | None, *, currency_noun: str) -> str:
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
    return f"{deflated_by} prices"


def price_basis_option_label(prices: PricesKind) -> str:
    return f"{prices} prices"


PricesKind = Literal["current", "constant"]
