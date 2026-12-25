"""The unit of a side of a step, as a derived build compares it with the other side's.

An amount of money is one unit with another where both are in the same currency and at the same
prices: current, or constant with one base year and deflated by the same prices. A conversion states
all of it. A native unit names its currency, and its prices only sometimes, and its input says the
rest (`price_basis.native_prices`). `CurrencyUSD`, `USDollar` and an amount converted to current US
dollars are then one unit.

Where a part is not known, the amount is one unit only with an amount of the same series in the same
cell, or with one of the same declared collection, whose publisher keeps it at one base year
(`series_prices.SeriesAmount`). An amount in local currency is also one unit with another only at the
same place.
"""

from __future__ import annotations

from collections.abc import Hashable
from typing import Final

from dfo_frame_grammar.grammar import ComposedUnit, StatVarPart, UnitCell, UnitPart, UnitRequest

from dfo_analysis_engine.kernel.compared_units import ComparedUnit
from dfo_apis.datasets.frames.groupby import bare_dcid
from dfo_apis.datasets.render.unit_labels import unit_currency
from dfo_apis.datasets.serving.builds.price_basis import NativePrices
from dfo_data_tools.indexes.origin_catalogue.tables.series_prices import declared_amount
from dfo_data_tools.indexes.unit_words.unit_class import is_purchasing_power, unnamed_currency
from dfo_data_tools.materialise.output.projection import PriceBasis, split_unit

_DOLLARS: Final = "USDollar"


def compared_unit(unit: UnitCell | None, *, native: NativePrices) -> ComparedUnit:
    """`unit` as it is compared, where `native` says what the native units of its rows are. The
    currency declared for a series comes before its cell's: purchasing-power dollars, which some
    series state as US dollars, are a currency of their own, and an amount with no unit is money in
    the currency declared for it."""
    if isinstance(unit, ComposedUnit):
        sides = (unit.numerator, unit.denominator)
        return ComparedUnit(
            key=tuple(_part(side, native) for side in sides),
            # The currency of a place is in a quotient where one side alone is in it.
            by_place=sum(_varies_by_place(side, native) for side in sides) == 1,
            place=native.place,
        )
    if isinstance(unit, str):
        unit = bare_dcid(unit)
    declared = None if native.amount is None else native.amount.currency
    nameless = unit is None and native.unnamed
    kind = unnamed_currency(unit) if isinstance(unit, str) else declared if nameless else None
    if isinstance(unit, str) and is_purchasing_power(unit):
        kind = "international"
    elif declared == "international" and (unit == _DOLLARS or isinstance(unit, UnitRequest)):
        # Some purchasing-power amounts are served in US dollars, and a definition that states US
        # dollars for them converts nothing.
        kind = "international"
    if kind == "international":
        named = (
            isinstance(unit, str) and is_purchasing_power(unit) and native.shared != native.amount
        )
        if named and native.one == "current":
            return _amount((unit, native.one), native, currency=kind, prices=native.one)
        return _of_what_is_shared(kind, native, currency=kind)
    if kind == "USD":
        unit = _DOLLARS
    elif kind is not None or nameless:
        local = kind == "local"
        return _of_what_is_shared(unit, native, currency="local" if local else None, by_place=local)
    parts = split_unit(unit, currency_of=unit_currency, native_price_basis=native.one)
    if parts is None or parts.currency is None:
        return ComparedUnit(key=unit)
    currency, prices, year = parts.currency, parts.price_basis, parts.base_year
    if not isinstance(unit, str) and prices == "current" and native.prices == {"constant"}:
        # No conversion starts from constant prices, so the figures are the native ones.
        prices, year, unit = "constant", None, _DOLLARS
    if prices is None or (prices == "constant" and year is None):
        return _of_what_is_shared(
            unit, native, currency=currency, prices=prices, vouched=kind is None and prices is None
        )
    return _amount(
        (currency, prices, year, parts.chained, parts.deflated_by),
        native,
        currency=currency,
        prices=prices,
        base_year=year,
        convertible=kind is None and (prices == "current" or not isinstance(unit, str)),
    )


def _varies_by_place(part: UnitPart, native: NativePrices) -> bool:
    """Whether a side of a quotient is in the currency of each row's place. A side with no unit is
    named by its variable."""
    if isinstance(part, StatVarPart):
        declared = declared_amount([bare_dcid(part.stat_var)])
        return declared is not None and declared.varies_by_place
    return compared_unit(part, native=native).by_place


def _of_what_is_shared(
    cell: UnitCell | None,
    native: NativePrices,
    *,
    currency: str | None,
    prices: PriceBasis | None = None,
    by_place: bool = False,
    vouched: bool = False,
) -> ComparedUnit:
    """An amount of money whose currency, prices or base year is not known, which is one unit with
    another in the same `cell` that shares its collection or its series, and with nothing else."""
    shared = native.shared
    return _amount(
        object() if shared is None else (cell, shared),
        native,
        currency=currency,
        prices=prices or native.one,
        by_place=by_place,
        vouched=vouched and currency == "USD",
    )


def _amount(
    key: Hashable,
    native: NativePrices,
    *,
    currency: str | None,
    prices: PriceBasis | None,
    base_year: int | None = None,
    convertible: bool = False,
    by_place: bool = False,
    vouched: bool = False,
) -> ComparedUnit:
    """An amount of money, with what a refusal tells of it: its currency (`local`,
    `international`, a code, or `None`), the one place of its rows, its prices and base year,
    whether a definition can state another unit for it, or can state that it is in current US
    dollars, which the data does not say (`vouched`), the collection it matches, and the series of
    its measure in current US dollars."""
    collection = None if native.amount is None else native.amount.collection
    return ComparedUnit(
        key=key,
        money=True,
        by_place=by_place,
        place=native.place,
        about={
            "currency": currency,
            "place": native.place,
            "prices": prices,
            "base_year": base_year,
            "convertible": convertible,
            "vouched": vouched,
            "collection": collection,
            "in_dollars": native.dollars,
        },
    )


def _part(part: UnitPart, native: NativePrices) -> object:
    return part if isinstance(part, StatVarPart) else compared_unit(part, native=native).key


__all__ = ["compared_unit"]
