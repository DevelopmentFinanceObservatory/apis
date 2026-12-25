"""The prices of amounts of money whose variables state none in the graph.

A variable states its prices in its `measurementQualifier`. The World Bank's and many UN variables
have none, and some of the World Bank's have no unit either, so nothing in the graph says that they
are money. `data/series_prices.toml` lists such series by their prices, and those whose publisher
states none as `not_known`. The declarations of the registry for UN series come first.
"""

from __future__ import annotations

import importlib.resources
import tomllib
from collections.abc import Iterable
from functools import cache
from importlib.resources.abc import Traversable
from typing import Final, Literal, cast

from dfo_data_tools.indexes.origin_catalogue.tables.registry import load_registry

type SeriesPrices = Literal["current", "constant", "not_known"]

_FILENAME: Final = "series_prices.toml"
_BY_QUALIFIER: Final[dict[str, SeriesPrices]] = {"Nominal": "current", "RealValue": "constant"}


def packaged_series_prices() -> Traversable:
    """The packaged `data/series_prices.toml`, readable from an installed wheel."""
    return importlib.resources.files(__package__) / "data" / _FILENAME


@cache
def _series_prices() -> dict[str, SeriesPrices]:
    listed = cast(
        "dict[SeriesPrices, list[str]]",
        tomllib.loads(packaged_series_prices().read_text("utf-8")),
    )
    found = {series: prices for prices, every in listed.items() for series in every}
    for series, declared in load_registry().series_declarations().items():
        if prices := _BY_QUALIFIER.get(declared.measurement_qualifier or ""):
            found[series] = prices
    return found


def declared_prices(names: Iterable[str]) -> SeriesPrices | None:
    """The prices declared for a series by any of the `names` it goes by: its variable, its
    population type, its measure or its family's five-tuple. `not_known` for an amount of money
    whose prices no one states, and `None` for a series that is not listed."""
    declared = _series_prices()
    return next((declared[name] for name in names if name in declared), None)


__all__ = ["SeriesPrices", "declared_prices", "packaged_series_prices"]
