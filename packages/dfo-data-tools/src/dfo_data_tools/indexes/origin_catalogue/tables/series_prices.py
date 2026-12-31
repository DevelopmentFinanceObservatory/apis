"""What the amounts of a series of money are in, where its variables do not state it in the graph.

A variable states its prices in its `measurementQualifier`. The World Bank's and many UN variables
have none, some of the World Bank's have no unit either, and its purchasing-power amounts are served
in US dollars. `data/series_prices.toml` declares the currency and the prices of each such series
(`SeriesAmount`), and names the series that are of no amount though their titles name a currency.
The prices that the registry declares for a UN series come first.

The same file lists the series whose name in the graph states another base year than their amounts
are at, each with its publisher's name (`publisher_name`), and the places whose series in constant
local currency are not known to have one base year (`local_base_years`), each with the reason: they
have several (`no_one_base_year`), or it cannot be checked (`base_year_not_checked`). It lists the
places that share a currency too, with the first year of each (`shared_currencies`), and the figures
that the graph holds and their publisher does not (`known_wrong`), by series, place, and year.
"""

from __future__ import annotations

import hashlib
import importlib.resources
import json
import tomllib
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, replace
from functools import cache
from importlib.resources.abc import Traversable
from typing import Any, Final, Literal

from dfo_data_tools.indexes.origin_catalogue.tables.registry import load_registry

type SeriesPrices = Literal["current", "constant", "not_known"]
type SeriesCurrency = Literal["USD", "international", "local", "not_known"]
"""`international` is purchasing-power dollars, and `local` the currency of each row's place."""
type RateCurrency = Literal["USD", "international"]
type LocalBaseYears = Literal["differ", "not_checked"]
"""Of the series of a place in constant local currency: they have several base years, or it cannot be
checked whether they have one."""

type WrongTreatment = Literal["refuse", "caution"]
"""What is done with a figure known to be wrong: it is left out, or served with a caution."""

_FILENAME: Final = "series_prices.toml"
_BY_QUALIFIER: Final[dict[str, SeriesPrices]] = {"Nominal": "current", "RealValue": "constant"}


@dataclass(frozen=True, slots=True)
class SeriesAmount:
    """The `currency` and `prices` of a series. Series of one `collection` in one currency at
    constant prices have one `base_year`, which each place has of its own in local currency, and
    those in local currency are in one currency at each place, save at the places of
    `no_one_base_year`. A series that no other is known to share them with has no collection and no
    base year."""

    currency: SeriesCurrency
    prices: SeriesPrices
    collection: str | None = None
    base_year: int | None = None

    @property
    def varies_by_place(self) -> bool:
        """Whether each place has a currency of its own."""
        return self.currency == "local"


def packaged_series_prices() -> Traversable:
    """The packaged `data/series_prices.toml`, readable from an installed wheel."""
    return importlib.resources.files(__package__) / "data" / _FILENAME


@cache
def _listed() -> dict[str, Any]:
    return tomllib.loads(packaged_series_prices().read_text("utf-8"))


@cache
def _series_amounts() -> dict[str, SeriesAmount]:
    listed = _listed()
    found = {
        series: SeriesAmount(
            each["currency"], each["prices"], each.get("collection"), each.get("base_year")
        )
        for each in listed["amounts"]
        for series in each["series"]
    }
    for series, declared in load_registry().series_declarations().items():
        prices = _BY_QUALIFIER.get(declared.measurement_qualifier or "")
        # A share of output has the prices of the output, and is no amount.
        if prices and series not in listed["not_money"]:
            of_series = found.get(series, SeriesAmount("not_known", prices))
            found[series] = replace(of_series, prices=prices)
    return found


def declared_amount(names: Iterable[str]) -> SeriesAmount | None:
    """What is declared for a series by any of the `names` it goes by: its variable, its population
    type, its measure or its family's five-tuple. `None` for a series that is not listed."""
    declared = _series_amounts()
    return next((declared[name] for name in names if name in declared), None)


def declared_unit(names: Iterable[str]) -> dict[str, object] | None:
    """The unit that a series, by any of the `names` it goes by, is in as it is, in the form that a
    definition asks for one: US dollars at constant prices of one base year. `None` for any other
    series: a definition states no purchasing-power dollars, and a conversion gives current ones."""
    declared = declared_amount(names)
    if declared is None or declared.currency != "USD" or declared.base_year is None:
        return None
    return {"currency": "USD", "prices": declared.prices, "base_year": declared.base_year}


def in_current_dollars(series: str) -> str | None:
    """The series of the same measure in current US dollars, `None` where none is served."""
    return _listed()["in_current_dollars"].get(series)


def in_constant_dollars(series: str) -> str | None:
    """The series of the same measure in constant US dollars as `series`, in constant local
    currency. `None` for any other series, or where none is served."""
    return _listed()["in_constant_dollars"].get(series)


@cache
def no_one_base_year(amount: SeriesAmount) -> frozenset[str]:
    """The places at which the series of the collection of `amount`, in constant local currency, have
    no one base year, so that each is in one unit with itself alone."""
    return frozenset(
        place for place, each in _places_listed(amount).items() if each["base_years"] == "differ"
    )


def base_year_not_checked(names: Iterable[str]) -> frozenset[str]:
    """The places at which nothing served tells whether the series that goes by one of the `names`, in
    constant local currency, has the base year of the others of its collection."""
    names = frozenset(names)
    if (amount := declared_amount(names)) is None:
        return frozenset()
    return frozenset(
        place
        for place, each in _places_listed(amount).items()
        if each["base_years"] == "not_checked" and names.isdisjoint(each["checked"])
    )


def _places_listed(amount: SeriesAmount) -> Mapping[str, Mapping[str, Any]]:
    """What is listed for the places of the collection of `amount`, in constant local currency."""
    if (amount.currency, amount.prices) != ("local", "constant") or amount.collection is None:
        return {}
    return _listed()["local_base_years"].get(amount.collection, {})


def shared_currencies(amount: SeriesAmount | None) -> Mapping[str, Mapping[str, int]]:
    """The places whose amounts in the collection of `amount`, in current local currency, are in the
    same currency as another place's, by the unit of that currency, each with the first year in
    which it was the currency in use there. Empty for any other `amount`."""
    if amount is None or (amount.currency, amount.prices) != ("local", "current"):
        return {}
    return _listed()["shared_currencies"].get(amount.collection, {})


@cache
def euro_since() -> Mapping[str, int]:
    """The places whose amounts the World Economic Outlook has in euros, each with its first year of
    the euro: those of the World Development Indicators and its own."""
    listed = _listed()["shared_currencies"]
    sources = ("World Development Indicators", "World Economic Outlook")
    return {
        place: since for each in sources for place, since in listed[each]["CurrencyEUR"].items()
    }


@cache
def without_constant_dollars(series: str) -> frozenset[str]:
    """The places of `no_one_base_year` at which `series`, in constant US dollars, has no values."""
    return frozenset(
        place
        for places in _listed()["local_base_years"].values()
        for place, each in places.items()
        if series in each.get("without_constant_dollars", ())
    )


@cache
def _misnamed() -> dict[str, tuple[str, str]]:
    return {each["series"]: (each["name_in_graph"], each["name"]) for each in _listed()["misnamed"]}


def publisher_name(series: str) -> str | None:
    """The name of `series` by its publisher, `None` for a series whose name in the graph states no
    other base year than its amounts are at and leaves out nothing that they are measured
    against."""
    return names[1] if (names := _misnamed().get(series)) else None


def with_publisher_name(text: str, series: str) -> str:
    """`text`, written with the graph's name of `series`, with its publisher's own in its place."""
    names = _misnamed().get(series)
    return text.replace(*names) if names else text


@cache
def known_wrong(treatment: WrongTreatment) -> dict[str, dict[str, Collection[int]]]:
    """The years whose figures the graph has and their publisher does not, by series and place, of
    those listed for `treatment`. Every year is a `range`."""
    return {
        each["series"]: {
            place: range(10_000) if years == "every" else frozenset(years)
            for place, years in each["years"].items()
        }
        for each in _listed()["known_wrong"]
        if each["treatment"] == treatment
    }


def rate_currency(series: str) -> RateCurrency | None:
    """The currency that the exchange rate `series`, of local currency per unit of it, converts
    into. `None` for a series that is no such rate."""
    return _listed()["exchange_rates"].get(series)


@cache
def _entries() -> dict[str, list[object]]:
    """Every entry of the file by each series, collection or other key it is listed under, with what
    the registry declares of the prices of a series and the provenances it excludes one under."""
    found: dict[str, list[object]] = {}
    for section, held in _listed().items():
        if isinstance(held, Mapping):
            listed = [([name], each) for name, each in held.items()]
        else:
            rows = [{"series": each} if isinstance(each, str) else each for each in held]
            listed = [
                (
                    [row["series"]] if isinstance(row["series"], str) else row["series"],
                    {name: row[name] for name in row.keys() - {"series", "source", "checked"}},
                )
                for row in rows
            ]
        for names, entry in listed:
            for name in names:
                found.setdefault(name, []).append([section, entry])
    registry = load_registry()
    for series, declared in registry.series_declarations().items():
        found.setdefault(series, []).append(["registry", declared.measurement_qualifier])
    for series, provenances in registry.excluded_series().items():
        found.setdefault(series, []).append(["excluded", sorted(provenances)])
    return found


def declared_digest(names: Collection[str]) -> str:
    """A digest of everything declared for the series and the provenances `names`, and for the
    places of their collections in local currency. Empty where nothing is, as for most series."""
    found: dict[str, object] = {name: _entries()[name] for name in {*names} & _entries().keys()}
    for amount in [each for name in found if (each := declared_amount([name]))]:
        if places := _places_listed(amount) or shared_currencies(amount):
            found[f"{amount.collection}, {amount.prices}"] = places
    if "provenance/IMFWorldEconomicOutlook" in names:
        found["euro"] = euro_since()
    return (
        hashlib.sha256(json.dumps(found, sort_keys=True).encode()).hexdigest()[:16] if found else ""
    )


__all__ = [
    "LocalBaseYears",
    "RateCurrency",
    "SeriesAmount",
    "SeriesCurrency",
    "SeriesPrices",
    "WrongTreatment",
    "base_year_not_checked",
    "declared_amount",
    "declared_digest",
    "declared_unit",
    "euro_since",
    "in_constant_dollars",
    "in_current_dollars",
    "known_wrong",
    "no_one_base_year",
    "packaged_series_prices",
    "publisher_name",
    "rate_currency",
    "shared_currencies",
    "with_publisher_name",
    "without_constant_dollars",
]
