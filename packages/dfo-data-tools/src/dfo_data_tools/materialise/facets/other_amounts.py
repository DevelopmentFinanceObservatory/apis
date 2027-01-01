"""The unit that would only rename a series' figures, which every surface refuses or leaves empty."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

from dfo_data_tools.indexes.origin_catalogue.tables.series_prices import (
    declared_amount,
    declared_unit,
    in_current_dollars,
)
from dfo_data_tools.indexes.unit_words.currency_nouns import currency_noun
from dfo_data_tools.indexes.unit_words.price_basis import PriceBasis, price_basis_phrase
from dfo_data_tools.materialise.facets.candidates import UnitRequest
from dfo_data_tools.materialise.rates.recipes import RecipeNotDeclaredError

_CURRENCIES: Mapping[str, str] = {
    "USD": "US dollars",
    "international": "purchasing-power dollars",
    "local": "the currency of each place",
    "not_known": "a currency that its source does not name",
}


@dataclass(frozen=True, slots=True)
class OtherAmounts:
    """`are` is what the figures really are, if served. `met` means they are in the unit asked for."""

    series: str
    asked: str
    are: str
    in_dollars: str | None
    met: bool

    @property
    def refusal(self) -> RecipeNotDeclaredError:
        other = f", or read {self.in_dollars} for current US dollars" if self.in_dollars else ""
        return RecipeNotDeclaredError(
            f"{self.series} is in {self.are}, which no definition converts. "
            f"Leave out the unit{other}.",
            cause="nominal_undeclared",
        )


def other_amounts(
    units_asked: Iterable[tuple[Sequence[str], UnitRequest]],
) -> OtherAmounts | None:
    """The first series declared in purchasing-power dollars or at constant prices and asked for in
    a unit.

    No recipe converts either, and the graph serves some of them in the unit of current US dollars.
    """
    for names, unit in units_asked:
        series = declared_series(names)
        declared = None if series is None else declared_amount([series])
        if series is None or declared is None:
            continue
        if declared.currency != "international" and declared.prices != "constant":
            continue
        year = "" if declared.base_year is None else f"{declared.base_year} "
        prices = {"current": " at current prices", "constant": f" at constant {year}prices"}
        are = _CURRENCIES[declared.currency] + prices.get(declared.prices, "")
        own = declared_unit([series])
        met = own is not None and unit == UnitRequest(**cast("dict[str, Any]", own))
        return OtherAmounts(series, _in_the_unit(unit), are, in_current_dollars(series), met)
    return None


def declared_series(names: Sequence[str]) -> str | None:
    """`None` for a series declared by a five-tuple, which groups unlike series."""
    return next((name for name in names if "|" not in name and declared_amount([name])), None)


def _in_the_unit(unit: UnitRequest) -> str:
    noun = currency_noun(unit.currency, label=None) if unit.currency.isupper() else "local currency"
    return price_basis_phrase(PriceBasis(unit.prices, unit.base_year), currency_noun=noun)


__all__ = ["OtherAmounts", "declared_series", "other_amounts"]
