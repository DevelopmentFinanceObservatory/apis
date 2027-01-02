"""The `unit_label` a long download writes beside each split unit. Currency nouns come from Search,
so a download names a currency as the answer does.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

from dfo_frame_grammar.grammar import ComposedUnit

from dfo_analysis_engine.vocabulary.unit_refs import RELATIVE_CHANGE_UNIT
from dfo_data_tools.indexes.unit_words.currency_nouns import currency_noun
from dfo_data_tools.indexes.unit_words.price_basis import PriceBasis, PricesKind, price_basis_phrase
from dfo_data_tools.indexes.unit_words.unit_class import classify_unit
from dfo_data_tools.materialise.output.projection import NativeCurrency, UnitParts, split_unit

UNNAMED_UNIT_LABELS: Final[Mapping[str, str]] = MappingProxyType(
    {"Percent": "Percent", "SDG_PERCENT": "Percent", RELATIVE_CHANGE_UNIT: "Relative change"}
)
"""Units the graph leaves unnamed or lacks. A relative change stays a fraction of the start value.
"""


def unit_currency(unit: str) -> NativeCurrency | None:
    """The currency of a native unit node, with no graph read, or `None`."""
    unit_class = classify_unit(unit=unit, denominator=None, currency_units={})
    if unit_class.currency is None:
        return None
    return NativeCurrency(
        currency=unit_class.currency,
        prices=unit_class.prices,
        base_year=unit_class.base_year,
        chained=unit_class.chained,
    )


def unit_label(parts: UnitParts, name: str | None) -> str | None:
    if parts.currency is not None:
        noun = currency_noun(parts.currency, label=name)
        basis = (
            PriceBasis(
                prices=parts.price_basis,
                base_year=parts.base_year,
                chained=parts.chained,
                deflated_by=parts.deflated_by,
            )
            if parts.price_basis is not None
            else None
        )
        return _sentence_case(price_basis_phrase(basis, currency_noun=noun))
    return name or UNNAMED_UNIT_LABELS.get(parts.unit)


def composed_prices_label(unit: ComposedUnit, *, native_prices: PricesKind | None) -> str | None:
    """The prices both sides of a quotient of money are at, or `None` when they differ or a side is
    no money.
    """
    found = set()
    for side in (unit.numerator, unit.denominator):
        parts = split_unit(side, currency_of=unit_currency, native_price_basis=native_prices)
        if parts is None or parts.currency is None or parts.price_basis is None:
            return None
        prices = "chained" if parts.chained else parts.price_basis
        found.add((prices, parts.base_year, parts.deflated_by))
    if len(found) > 1:
        return None
    return f"In {' '.join(str(word) for word in found.pop() if word is not None)} prices"


def _sentence_case(text: str) -> str:
    return text[:1].upper() + text[1:]
