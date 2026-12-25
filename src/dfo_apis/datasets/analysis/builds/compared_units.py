"""The unit of a side of a step, as a derived build compares it with the other side's.

An amount of money is one unit with another where both are in the same currency and at the same
prices: current, or constant with one base year and deflated by the same prices. A conversion states
all of it. A native unit names its currency, and its prices only sometimes. Its input's statistical
variables state the rest, and one that states none is at current prices, as a conversion takes it
(`candidates.nominal_currency`). `CurrencyUSD`, `USDollar` and an amount converted to current US
dollars are then one unit.
"""

from __future__ import annotations

from collections.abc import Collection

from dfo_frame_grammar.grammar import ComposedUnit, StatVarPart, UnitCell, UnitPart

from dfo_analysis_engine.kernel.compared_units import ComparedUnit
from dfo_apis.datasets.frames.groupby import bare_dcid
from dfo_apis.datasets.render.unit_labels import unit_currency
from dfo_data_tools.indexes.unit_words.unit_class import is_purchasing_power
from dfo_data_tools.materialise.output.projection import PriceBasis, split_unit


def compared_unit(unit: UnitCell, *, native_prices: Collection[PriceBasis | None]) -> ComparedUnit:
    """`unit` as it is compared, where the native units of its rows are at one of `native_prices`,
    `None` for prices that cannot be read.

    Where those are several, or one cannot be read, which one a native unit is at is not known, so
    it is one unit with no other amount of money. A side of a quotient is all the same at the prices
    of the side of another whose rows have the same several, since a count beside an amount states
    prices of its own. Purchasing-power dollars are money in a currency of their own."""
    if isinstance(unit, ComposedUnit):
        sides = (_part(side, native_prices) for side in (unit.numerator, unit.denominator))
        return ComparedUnit(key=tuple(sides))
    if isinstance(unit, str):
        unit = bare_dcid(unit)
    prices = next(iter(native_prices)) if len(native_prices) == 1 else None
    parts = split_unit(unit, currency_of=unit_currency, native_price_basis=prices)
    if isinstance(unit, str) and is_purchasing_power(unit):
        return _unpriced() if prices is None else ComparedUnit(key=(unit, prices), money=True)
    if parts is None or parts.currency is None:
        return ComparedUnit(key=unit)
    if parts.price_basis is None:
        return _unpriced()
    # Constant prices of no stated year are one unit only with themselves.
    of_no_year = parts.price_basis == "constant" and parts.base_year is None
    return ComparedUnit(
        key=(
            parts.currency,
            parts.price_basis,
            parts.base_year,
            parts.chained,
            parts.deflated_by,
            parts.unit if of_no_year else None,
        ),
        money=True,
    )


def _unpriced() -> ComparedUnit:
    """An amount of money at prices that are not known."""
    return ComparedUnit(key=object(), money=True, priced=False)


def _part(part: UnitPart, native_prices: Collection[PriceBasis | None]) -> object:
    if isinstance(part, StatVarPart):
        return part
    if isinstance(part, str) and len(native_prices) > 1 and None not in native_prices:
        return bare_dcid(part), frozenset(native_prices)
    return compared_unit(part, native_prices=native_prices).key


__all__ = ["compared_unit"]
