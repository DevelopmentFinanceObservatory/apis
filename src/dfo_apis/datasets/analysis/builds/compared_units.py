"""The unit of a side of a step, as a derived build compares it with the other side's.

An amount of money is one unit with another where both are in the same currency and at the same
prices: current, or constant with one base year and deflated by the same prices. A conversion states
all of it. A native unit names its currency, and its prices only sometimes, and its input says the
rest (`price_basis.native_prices`). `CurrencyUSD`, `USDollar` and an amount converted to current US
dollars are then one unit.

Where a part is not known, the amount is one unit only with an amount of the same series in the same
cell, or with one of the same declared collection, whose publisher keeps it at one base year
(`series_prices.SeriesAmount`). An amount in local currency is also one unit with another only at the
same place, or at places that share a currency (`series_prices.shared_currencies`), and one at constant prices only with its own series at a place whose series have no one
base year (`series_prices.no_one_base_year`). At a place where that cannot be checked
(`series_prices.base_year_not_checked`) two series are one unit, and the version says so
(`base_years`). The International Monetary Fund serves the euro amounts of every year at one rate for
each place, so those are one unit too, with the first year of the euro at each place, by which the
version warns (`currency_years`).
"""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import replace
from typing import Final

from dfo_frame_grammar.grammar import ComposedUnit, StatVarPart, UnitCell, UnitPart, UnitRequest

from dfo_analysis_engine.kernel.compared_units import ComparedUnit, PlaceCurrency
from dfo_analysis_engine.vocabulary.unit_refs import PERCENT_UNIT
from dfo_apis.datasets.frames.groupby import bare_dcid
from dfo_apis.datasets.render.unit_labels import unit_currency
from dfo_apis.datasets.serving.builds.price_basis import NativePrices
from dfo_data_tools.indexes.origin_catalogue.tables.series_prices import (
    SeriesAmount,
    declared_amount,
    euro_since,
    rate_currency,
    shared_currencies,
    without_constant_dollars,
)
from dfo_data_tools.indexes.unit_words.unit_class import is_purchasing_power, unnamed_currency
from dfo_data_tools.materialise.output.projection import PriceBasis, split_unit

_DOLLARS: Final = "USDollar"
_INTERNATIONAL: Final = "PPPInternationalDollar"
_EURO: Final = "CurrencyEUR"
_OUTLOOK: Final = "provenance/IMFWorldEconomicOutlook"


def compared_unit(unit: UnitCell | None, *, native: NativePrices) -> ComparedUnit:
    """`unit` as it is compared (`_compared`), with the places at which it is one unit only with an
    amount of the same series, or may be. A quotient of two amounts of one unit has no base year."""
    compared = _compared(unit, native=native)
    if _in_euros_of_the_imf(unit, compared, native):
        currencies = {place: PlaceCurrency(_EURO, since) for place, since in euro_since().items()}
        compared = replace(compared, currencies=currencies)
    apart_at, unsure_at = native.apart_at, native.unsure_at
    if not (apart_at or unsure_at):
        return compared
    if isinstance(unit, ComposedUnit):
        above, below = (_part(side, native) for side in (unit.numerator, unit.denominator))
        if above == below:
            return compared
    elif not compared.money:
        return compared
    dollars = native.constant_dollars
    about = {
        **compared.about,
        "in_constant_dollars": dollars,
        "without_constant_dollars": sorted(without_constant_dollars(dollars or "")),
    }
    return replace(
        compared, apart_at=apart_at, unsure_at=unsure_at, series=native.series, about=about
    )


def _compared(unit: UnitCell | None, *, native: NativePrices) -> ComparedUnit:
    """`unit` as it is compared, where `native` says what the native units of its rows are. The
    currency declared for a series comes before its cell's: purchasing-power dollars, which some
    series state as US dollars, are a currency of their own, and an amount with no unit is money in
    the currency declared for it."""
    if isinstance(unit, ComposedUnit):
        return _quotient(unit, native)
    if isinstance(unit, str):
        unit = bare_dcid(unit)
    declared = None if native.amount is None else native.amount.currency
    nameless = unit is None and native.unnamed
    if unit == bare_dcid(PERCENT_UNIT) and native.in_percent:
        unit, nameless = None, True
    kind = unnamed_currency(unit) if isinstance(unit, str) else declared if nameless else None
    if isinstance(unit, str) and is_purchasing_power(unit):
        kind = "international"
    elif declared == "international" and (unit == _DOLLARS or isinstance(unit, UnitRequest)):
        # Some purchasing-power amounts are served in US dollars, and a definition that states US
        # dollars for them converts nothing.
        kind = "international"
    if kind == "international":
        grouped = native.amount is not None and native.amount.collection is not None
        named = isinstance(unit, str) and is_purchasing_power(unit)
        if named and not grouped and native.one == "current":
            return _amount((unit, native.one), native, currency=kind, prices=native.one)
        return _of_what_is_shared(kind, native, currency=kind)
    if kind == "USD":
        unit = _DOLLARS
    elif kind is not None or nameless:
        local = kind == "local"
        shared = _of_what_is_shared(
            unit, native, currency="local" if local else None, by_place=local
        )
        return replace(shared, currencies=_place_currencies(native)) if local else shared
    parts = split_unit(unit, currency_of=unit_currency, native_price_basis=native.one)
    if parts is None or parts.currency is None:
        if not isinstance(unit, UnitRequest) and native.rate_in(unit) is not None:
            return ComparedUnit(
                key=unit,
                of_place=True,
                place=native.place,
                about={"place": native.place, "rate": True},
            )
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


def _in_euros_of_the_imf(
    unit: UnitCell | None, compared: ComparedUnit, native: NativePrices
) -> bool:
    """Whether `unit` is current euros as the World Economic Outlook serves them, or a quotient with
    those on one side alone. A quotient that is `compared` as money is converted into a currency."""
    if not any(isinstance(each, tuple) and _OUTLOOK in each[1] for each in native.series):
        return False
    if isinstance(unit, ComposedUnit):
        sides = (unit.numerator, unit.denominator)
        return not compared.money and sum(map(_is_euro, sides)) == 1
    return _is_euro(unit)


def _is_euro(part: object) -> bool:
    if isinstance(part, UnitRequest):
        return (part.currency, part.prices) == ("EUR", "current")
    return isinstance(part, str) and bare_dcid(part) == _EURO


def _place_currencies(native: NativePrices) -> dict[str, PlaceCurrency]:
    """The currency of each place that shares one with another, for amounts in current local
    currency. Empty for any other: at constant prices each place has a base year of its own."""
    listed = shared_currencies(native.declared)
    return {
        place: PlaceCurrency(unit, since)
        for unit, places in listed.items()
        for place, since in places.items()
    }


def _quotient(unit: ComposedUnit, native: NativePrices) -> ComparedUnit:
    """A quotient as it is compared: an amount in the currency of its exchange rate, or its two
    sides, which are in the currency of each place where one side alone is."""
    if (converted := _converted(unit, native)) is not None:
        return converted
    sides = (unit.numerator, unit.denominator)
    by_place = sum(_varies_by_place(side, native) for side in sides) == 1
    about = {
        "currency": "local",
        "prices": native.one,
        "place": native.place,
        "in_dollars": native.dollars,
        "quotient": True,
    }
    return ComparedUnit(
        key=tuple(_part(side, native) for side in sides),
        by_place=by_place,
        place=native.place,
        about=about if by_place else {},
    )


def _converted(unit: ComposedUnit, native: NativePrices) -> ComparedUnit | None:
    """An amount in a national currency divided by an exchange rate (`rate_currency`), `None` for
    any other quotient. At current prices it is one unit with every amount in the currency of the
    rate at current prices. A rate of each year turns constant prices into no known ones, so such an
    amount is one unit with the same quotient alone, and in local currency at one place alone, since
    each place has a base year of its own."""
    above, below = unit.numerator, unit.denominator
    if isinstance(below, StatVarPart):
        currency = rate_currency(bare_dcid(below.stat_var))
    else:
        currency = native.rate_in(bare_dcid(below)) if isinstance(below, str) else None
    if currency is None:
        return None
    collection = None
    if isinstance(above, StatVarPart):
        declared = declared_amount([bare_dcid(above.stat_var)])
        if declared is None or declared.currency != "local":
            return None
        prices, collection, by_place = declared.prices, declared.collection, True
    else:
        amount = compared_unit(above, native=native)
        if amount.about.get("currency") in (None, "USD", "international"):
            return None
        prices, by_place = amount.about["prices"], amount.by_place
        if native.amount is not None:
            collection = native.amount.collection
    if prices != "current":
        key = tuple(_part(side, native) for side in (above, below))
        by_place = by_place and prices == "constant"
        result = _amount(key, native, currency=currency, prices=None, by_place=by_place)
        return replace(result, about={**result.about, "of_each_base_year": by_place})
    shown = SeriesAmount(currency, prices, None if currency == "USD" else collection)
    result = compared_unit(
        _DOLLARS if currency == "USD" else _INTERNATIONAL,
        native=replace(
            native,
            prices=frozenset({prices}),
            amounts=frozenset({shown}),
            in_dollars=frozenset(),
            unsure_at=frozenset(),
            unnamed=False,
            in_percent=False,
        ),
    )
    return replace(result, about={**result.about, "convertible": False})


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
    its measure in current US dollars. A named currency of one country is `national`."""
    named = currency not in (None, "USD", "international", "local")
    collection = None if native.amount is None else native.amount.collection
    return ComparedUnit(
        key=key,
        money=True,
        by_place=by_place,
        national=named and (native.place or "").startswith("country/"),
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
    """A side of a quotient as it is compared. One with no unit is named by its variable, and is an
    amount of the collection of that series where it is declared in one."""
    if not isinstance(part, StatVarPart):
        return compared_unit(part, native=native).key
    series = bare_dcid(part.stat_var)
    declared = declared_amount([series])
    if declared is None or declared.collection is None:
        return part
    return compared_unit(
        None,
        native=NativePrices(
            prices=frozenset({None if declared.prices == "not_known" else declared.prices}),
            series=frozenset({series}),
            amounts=frozenset({declared}),
            unnamed=True,
        ),
    ).key


__all__ = ["compared_unit"]
