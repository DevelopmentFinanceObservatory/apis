"""The `unit_label` a long download writes beside each split unit (`dfo_data_tools.materialise.output.projection`).

A currency reads as its price basis and plural noun, the byline's unit token in sentence case:
"Current US dollars", "Constant 2023 US dollars", and a conversion to constant prices adds
whose prices deflated it, `"Constant 2024 Nigerian naira, donor prices"`. The nouns come from Search
(`dfo_data_tools.indexes.unit_words.currency_nouns`), so a download names a currency as the answer above it does.
Any other unit reads as its graph name, else as `UNNAMED_UNIT_LABELS` for the units the graph
leaves unnamed or never names, else stays empty.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

from dfo_analysis_engine.vocabulary.unit_refs import RELATIVE_CHANGE_UNIT
from dfo_data_tools.indexes.unit_words.currency_nouns import currency_noun
from dfo_data_tools.indexes.unit_words.price_basis import PriceBasis, price_basis_phrase
from dfo_data_tools.indexes.unit_words.unit_class import classify_unit
from dfo_data_tools.materialise.output.projection import NativeCurrency, UnitParts

UNNAMED_UNIT_LABELS: Final[Mapping[str, str]] = MappingProxyType(
    {"Percent": "Percent", "SDG_PERCENT": "Percent", RELATIVE_CHANGE_UNIT: "Relative change"}
)
"""Labels of the units the graph names nowhere: unit nodes with no graph `name`, and the unit
the analysis engine writes on a growth rate (`dfo_analysis_engine.vocabulary.unit_refs`), whose values a
download keeps as fractions of the start value."""


def unit_currency(unit: str) -> NativeCurrency | None:
    """The currency of a native unit node as the unit registry reads it (`classify_unit`,
    `dfo_spec_kit.units.parse_unit`), with no graph read: `Currency<ISO>`, a
    `CurrencyUnitOfMeasure` node (`USDollar`), a base Data Commons `Currency` node named by
    its code (`INR`), and the US-dollar units no graph node types, with the prices, base
    year and chaining a priced one states (`SDG_CU_USD` current, `CR_USD_K` constant,
    `ChainedUSDollarBaseYr2017` chained 2017). Any other unit returns `None`."""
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
    """The label of one split unit. `name` is the unit node's graph name, `None` when the
    node has none or the read did not answer."""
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


def _sentence_case(text: str) -> str:
    return text[:1].upper() + text[1:]
