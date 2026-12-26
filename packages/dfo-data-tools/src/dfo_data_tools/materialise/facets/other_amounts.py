"""The unit that would only rename the figures of a series. The definition doors and the builds
refuse it (`dfo_apis.datasets.serving.reads.other_amounts`), and Search on `/v2` answers with none
(`search.engine.region.phase_shared.renamed_by_unit`)."""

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
    """A `series` `asked` for in a unit that no definition converts it to: what its figures `are`,
    the series of its measure in current US dollars, `None` where none is served, and whether its
    figures are in the unit asked for as they are (`met`)."""

    series: str
    asked: str
    are: str
    in_dollars: str | None
    met: bool

    @property
    def refusal(self) -> RecipeNotDeclaredError:
        """The refusal of the unit, `nominal_undeclared`, where it is not `met`."""
        other = f", or read {self.in_dollars} for current US dollars" if self.in_dollars else ""
        return RecipeNotDeclaredError(
            f"{self.series} is in {self.are}, which no definition converts. "
            f"Leave out the unit{other}.",
            cause="nominal_undeclared",
        )


def other_amounts(
    units_asked: Iterable[tuple[Sequence[str], UnitRequest]],
) -> OtherAmounts | None:
    """The first of `units_asked`, each the names that a series can be declared by and the unit
    asked of it, that is declared in purchasing-power dollars or at constant prices. No recipe
    converts either, and the graph serves some of them in the unit of current US dollars, so the
    request only renames their figures."""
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
    """The indicator that a series is declared as, by its variable, its population type or its
    measure. `None` for one that is declared by a five-tuple, which holds unlike series."""
    return next((name for name in names if "|" not in name and declared_amount([name])), None)


def _in_the_unit(unit: UnitRequest) -> str:
    """The words of a unit asked for, "constant 2015 US dollars". A role names the currency of each
    of its members."""
    noun = currency_noun(unit.currency, label=None) if unit.currency.isupper() else "local currency"
    return price_basis_phrase(PriceBasis(unit.prices, unit.base_year), currency_noun=noun)


__all__ = ["OtherAmounts", "declared_series", "other_amounts"]
