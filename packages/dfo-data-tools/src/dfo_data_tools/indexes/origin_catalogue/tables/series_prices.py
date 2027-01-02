"""The currency and prices of money series whose variables do not state them, from
`data/series_prices.toml`.

Many World Bank and UN variables have no `measurementQualifier`, and purchasing-power amounts are
served in US dollars. The file also records wrong base years in graph names, shared currencies and
figures known to be wrong. Prices the registry declares for a UN series come first.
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
type WrongTreatment = Literal["refuse", "caution"]
"""`refuse` leaves the figure out, `caution` serves it with a warning."""

_FILENAME: Final = "series_prices.toml"
_BY_QUALIFIER: Final[dict[str, SeriesPrices]] = {"Nominal": "current", "RealValue": "constant"}


@dataclass(frozen=True, slots=True)
class SeriesAmount:
    """Series of one `collection` at constant prices in one currency share a `base_year` (per place
    in local currency, except at `no_one_base_year`).
    """

    currency: SeriesCurrency
    prices: SeriesPrices
    collection: str | None = None
    base_year: int | None = None

    @property
    def varies_by_place(self) -> bool:
        return self.currency == "local"


def packaged_series_prices() -> Traversable:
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
        # A share of output has the output's prices but is no amount.
        if prices and series not in listed["not_money"]:
            of_series = found.get(series, SeriesAmount("not_known", prices))
            found[series] = replace(of_series, prices=prices)
    return found


def declared_amount(names: Iterable[str]) -> SeriesAmount | None:
    """Looks up any of a series' `names`: variable, population type, measure or family five-tuple."""
    declared = _series_amounts()
    return next((declared[name] for name in names if name in declared), None)


def declared_unit(names: Iterable[str]) -> dict[str, object] | None:
    """Only constant US dollars of one base year: a definition states no purchasing-power dollars,
    and a conversion gives current ones.
    """
    declared = declared_amount(names)
    if declared is None or declared.currency != "USD" or declared.base_year is None:
        return None
    return {"currency": "USD", "prices": declared.prices, "base_year": declared.base_year}


def in_current_dollars(series: str) -> str | None:
    return _listed()["in_current_dollars"].get(series)


def in_constant_dollars(series: str) -> str | None:
    return _listed()["in_constant_dollars"].get(series)


@cache
def no_one_base_year(amount: SeriesAmount) -> frozenset[str]:
    """Places where each series of the collection in constant local currency is in a unit with
    itself alone.
    """
    return frozenset(
        place for place, each in _places_listed(amount).items() if each["base_years"] == "differ"
    )


def base_year_not_checked(names: Iterable[str]) -> frozenset[str]:
    """Places where nothing served tells whether the series shares its collection's base year."""
    names = frozenset(names)
    if (amount := declared_amount(names)) is None:
        return frozenset()
    return frozenset(
        place
        for place, each in _places_listed(amount).items()
        if each["base_years"] == "not_checked" and names.isdisjoint(each["checked"])
    )


def _places_listed(amount: SeriesAmount) -> Mapping[str, Mapping[str, Any]]:
    if (amount.currency, amount.prices) != ("local", "constant") or amount.collection is None:
        return {}
    return _listed()["local_base_years"].get(amount.collection, {})


def shared_currencies(amount: SeriesAmount | None) -> Mapping[str, Mapping[str, int]]:
    """Places sharing a currency, by its unit, each with the first year it was in use there."""
    if amount is None or (amount.currency, amount.prices) != ("local", "current"):
        return {}
    return _listed()["shared_currencies"].get(amount.collection, {})


@cache
def euro_since() -> Mapping[str, int]:
    listed = _listed()["shared_currencies"]
    sources = ("World Development Indicators", "World Economic Outlook")
    return {
        place: since for each in sources for place, since in listed[each]["CurrencyEUR"].items()
    }


@cache
def without_constant_dollars(series: str) -> frozenset[str]:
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
    """`None` when the graph's name needs no correction."""
    return names[1] if (names := _misnamed().get(series)) else None


def with_publisher_name(text: str, series: str) -> str:
    names = _misnamed().get(series)
    return text.replace(*names) if names else text


@cache
def known_wrong(treatment: WrongTreatment) -> dict[str, dict[str, Collection[int]]]:
    """Figures the graph has and the publisher does not. Every year collection is a `range`."""
    return {
        each["series"]: {
            place: range(10_000) if years == "every" else frozenset(years)
            for place, years in each["years"].items()
        }
        for each in _listed()["known_wrong"]
        if each["treatment"] == treatment
    }


def rate_currency(series: str) -> RateCurrency | None:
    """The currency an exchange rate (local per unit) converts into."""
    return _listed()["exchange_rates"].get(series)


@cache
def _entries() -> dict[str, list[object]]:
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
    """Digest of everything declared for these series and provenances, empty where nothing is."""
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
