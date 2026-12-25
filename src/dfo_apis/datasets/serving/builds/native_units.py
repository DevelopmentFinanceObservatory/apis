"""What a `unit` cell of a /v2 version states, for the label of its rows and for its cards."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Final

from dfo_frame_grammar.grammar import ComposedUnit, StatVarPart, UnitPart

from dfo_apis.datasets.frames.groupby import bare_dcid
from dfo_apis.datasets.render.unit_labels import unit_currency
from dfo_data_tools.indexes.origin_catalogue.tables.series_prices import declared_amount
from dfo_data_tools.materialise.output.projection import PriceBasis, UnitParts, split_unit

_DOLLARS: Final = "USDollar"

RATIO: Final = "Ratio"
"""The words for the unit of an amount of money divided by one in the same unit."""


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


def is_ratio(unit: ComposedUnit, basis: NativeBasis | None) -> bool:
    """Whether the quotient `unit` divides money by money in the same unit, so that its values have
    none: one currency at current prices, or at constant ones of one base year deflated by the same
    prices. A side whose prices or base year are not known is in no unit that is."""
    one, other = (_side(part, basis) for part in (unit.numerator, unit.denominator))
    return one is not None and one == other


def _side(part: UnitPart, basis: NativeBasis | None) -> tuple[object, ...] | None:
    """What makes one unit of a side of a quotient, `None` where it is no money or a part of it is
    not known. A side with no unit is an amount in what its series is declared in."""
    if isinstance(part, StatVarPart):
        declared = declared_amount([bare_dcid(part.stat_var)])
        if declared is None or declared.currency != "USD" or declared.prices == "not_known":
            return None
        part, basis = _DOLLARS, NativeBasis(declared.prices, base_year=declared.base_year)
    parts = native_parts(bare_dcid(part) if isinstance(part, str) else part, basis)
    if parts is None or parts.currency is None or parts.price_basis is None:
        return None
    if parts.price_basis == "constant" and parts.base_year is None:
        return None
    return parts.currency, parts.price_basis, parts.base_year, parts.chained, parts.deflated_by


__all__ = ["RATIO", "NativeBasis", "is_ratio", "native_parts"]
