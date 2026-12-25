"""The unit of a side of a step, as a derived build compares it with the other side's.

An amount of money is one unit with another where both are in the same currency and at the same
prices: current, or constant with one base year and deflated by the same prices. A conversion states
all of it. A native unit names its currency, and its prices only sometimes, and its input says the
rest (`price_basis.native_prices`). `CurrencyUSD`, `USDollar` and an amount converted to current US
dollars are then one unit. Where a part is not known, the amount is one unit only with an amount of
the same series in the same cell.
"""

from __future__ import annotations

from dfo_frame_grammar.grammar import ComposedUnit, StatVarPart, UnitCell, UnitPart

from dfo_analysis_engine.kernel.compared_units import ComparedUnit
from dfo_apis.datasets.frames.groupby import bare_dcid
from dfo_apis.datasets.render.unit_labels import unit_currency
from dfo_apis.datasets.serving.builds.price_basis import NativePrices
from dfo_data_tools.indexes.unit_words.unit_class import is_purchasing_power, is_unnamed_currency
from dfo_data_tools.materialise.output.projection import split_unit


def compared_unit(unit: UnitCell | None, *, native: NativePrices) -> ComparedUnit:
    """`unit` as it is compared, where `native` says what the native units of its rows are.
    Purchasing-power dollars are money in a currency of their own, and an amount with no unit, or in
    a currency that has no name, is money at prices that are not known."""
    if isinstance(unit, ComposedUnit):
        sides = (_part(side, native) for side in (unit.numerator, unit.denominator))
        return ComparedUnit(key=tuple(sides))
    if isinstance(unit, str):
        unit = bare_dcid(unit)
    if (unit is None and native.unnamed) or (isinstance(unit, str) and is_unnamed_currency(unit)):
        return _of_its_series(unit, native, priced=False, convertible=False)
    if isinstance(unit, str) and is_purchasing_power(unit):
        if native.one == "current":
            return ComparedUnit(key=(unit, native.one), money=True, convertible=False)
        return _of_its_series(unit, native, priced=native.one is not None, convertible=False)
    parts = split_unit(unit, currency_of=unit_currency, native_price_basis=native.one)
    if parts is None or parts.currency is None:
        return ComparedUnit(key=unit)
    if parts.price_basis is None:
        return _of_its_series(unit, native, priced=False)
    convertible = parts.price_basis == "current" or not isinstance(unit, str)
    if parts.price_basis == "constant" and parts.base_year is None:
        return _of_its_series(unit, native, convertible=convertible)
    return ComparedUnit(
        key=(
            parts.currency,
            parts.price_basis,
            parts.base_year,
            parts.chained,
            parts.deflated_by,
        ),
        money=True,
        convertible=convertible,
    )


def _of_its_series(
    unit: UnitCell | None, native: NativePrices, *, priced: bool = True, convertible: bool = True
) -> ComparedUnit:
    """An amount of money whose currency, prices or base year is not known, which is one unit with
    another of the same series and with nothing else."""
    series = native.one_series
    key = object() if series is None else (unit, series)
    return ComparedUnit(key=key, money=True, priced=priced, convertible=convertible)


def _part(part: UnitPart, native: NativePrices) -> object:
    return part if isinstance(part, StatVarPart) else compared_unit(part, native=native).key


__all__ = ["compared_unit"]
