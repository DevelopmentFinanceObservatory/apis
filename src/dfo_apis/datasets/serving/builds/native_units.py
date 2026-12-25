"""What a `unit` cell of a /v2 version states, for the label of its rows and for its cards."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Final

from dfo_apis.datasets.render.unit_labels import unit_currency
from dfo_data_tools.materialise.output.projection import PriceBasis, UnitParts, split_unit

_DOLLARS: Final = "USDollar"


@dataclass(frozen=True, slots=True)
class NativeBasis:
    """What is known of the native units of money of a row beyond its `unit` cell: the `prices` of a
    currency that states none, the `base_year` of constant prices, and whether a cell with no unit
    is an amount in US dollars at them (`dollars_unnamed`)."""

    prices: PriceBasis
    base_year: int | None = None
    dollars_unnamed: bool = False


def native_parts(cell: object, basis: NativeBasis | None) -> UnitParts | None:
    """The parts of one `unit` cell (`split_unit`), with what `basis` says of a native one. `None`
    for a cell with no unit that is not known to be in US dollars."""
    if not cell and basis is not None and basis.dollars_unnamed:
        cell = _DOLLARS
    parts = split_unit(
        cell,
        currency_of=unit_currency,
        native_price_basis=None if basis is None else basis.prices,
    )
    if (
        parts is None
        or basis is None
        or not isinstance(cell, str)
        or parts.price_basis != "constant"
        or parts.base_year is not None
        or parts.chained
    ):
        return parts
    return replace(parts, base_year=basis.base_year)


__all__ = ["NativeBasis", "native_parts"]
