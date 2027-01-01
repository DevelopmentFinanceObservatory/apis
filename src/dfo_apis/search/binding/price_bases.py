"""The price bases a part's data can serve, and the route to each."""

from __future__ import annotations

from typing import Literal

from dfo_apis.search.models.spec.resolved_facts import PriceBasisRoute
from dfo_apis.search.models.spec.spec import Spec
from dfo_apis.search.models.terms.identity import IdentityFacetValueRequest
from dfo_data_tools.indexes.code_index.views.labels import (
    PRICE_BASIS_AXIS,
    PRICES_BY_QUALIFIER,
)
from dfo_data_tools.indexes.unit_words.price_basis import (
    PricesKind,
)

type Route = Literal["served", "alternative", "unit_request"]

_ORDER: tuple[PricesKind, ...] = ("current", "constant")


def servable_price_bases(spec: Spec) -> list[PriceBasisRoute] | None:
    """Routes to each price basis the part can serve, served ones first and duplicates left out.

    A per cent unit option is no price basis of money. `None` when the served bases are unknown,
    since the list would understate.
    """
    served = served_prices(spec)
    if served is None:
        return None
    if not served:
        return []
    resolved = spec.resolved
    alternatives = {
        PRICES_BY_QUALIFIER[value.value.ref]
        for alternative in resolved.alternative_measures or ()
        if alternative.axis == "unit"
        for value in alternative.measure_axis_values
        if value.axis == PRICE_BASIS_AXIS and value.value.ref in PRICES_BY_QUALIFIER
    }
    conversion = resolved.unit_conversion
    converted: set[PricesKind] = set()
    for currency in conversion.currencies if conversion is not None else ():
        if currency.current_years is not None:
            converted.add("current")
        if currency.constant_years is not None:
            converted.add("constant")
    routes: list[tuple[Route, set[PricesKind]]] = [
        ("served", set(served)),
        ("alternative", alternatives - set(served)),
        ("unit_request", converted - set(served)),
    ]
    return [
        PriceBasisRoute(prices=prices, via=via)
        for via, bases in routes
        for prices in _ORDER
        if prices in bases
    ]


def served_prices(spec: Spec) -> list[PricesKind] | None:
    """A bound unit request's prices, else the unit facet's. `None` when unknown."""
    unit_binding = (spec.definition.identity.facets or {}).get("unit")
    if isinstance(unit_binding, IdentityFacetValueRequest):
        return [unit_binding.request.prices]
    unit = spec.resolved.facets.get("unit")
    return None if unit is None else unit.prices


def with_price_bases(spec: Spec) -> Spec:
    resolved = spec.resolved.model_copy(update={"price_bases": servable_price_bases(spec)})
    return spec.model_copy(update={"resolved": resolved})
