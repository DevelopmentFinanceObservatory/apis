"""What a `unit` cell of a /v2 version states of its money. `unit_composer` words it."""

from __future__ import annotations

from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Final

from dfo_frame_grammar.grammar import (
    STAT_VAR_REF_PREFIX,
    ComposedUnit,
    StatVarPart,
    UnitCell,
    UnitPart,
    UnitRequest,
    unit_cell_to_json,
)

from dfo_apis.datasets.frames.groupby import bare_dcid
from dfo_apis.datasets.render.unit_labels import unit_currency
from dfo_data_tools.indexes.origin_catalogue.tables.series_prices import (
    SeriesCurrency,
    declared_amount,
)
from dfo_data_tools.indexes.unit_words import price_basis
from dfo_data_tools.indexes.unit_words.unit_class import is_purchasing_power
from dfo_data_tools.materialise.output.projection import PriceBasis, UnitParts, split_unit
from dfo_data_tools.materialise.output.unit_cells import unit_cell_text

_DOLLARS: Final = "USDollar"

_NOUNS: Final = MappingProxyType(
    {
        "international": "PPP international dollars",
        "local": "local currency",
        "not_known": "prices",
    }
)
RATIO: Final = "Ratio"
PERSON: Final = "person"
PER: Final = " per "
_PREFIXED_STAT_VAR = f'"stat_var":"{STAT_VAR_REF_PREFIX}'


def served_unit_text(cell: UnitCell | None) -> str | None:
    """The text a component's row gives a `unit` cell. The JCS has no whitespace and escapes quotes
    inside strings, so `"stat_var":"dcid:` occurs only where a `stat_var` member starts.
    """
    if cell is None:
        return None
    if isinstance(cell, str):
        return cell
    return unit_cell_text(cell).replace(_PREFIXED_STAT_VAR, '"stat_var":"')


@dataclass(frozen=True, slots=True)
class NativeBasis:
    """What is known of the money of a row beyond its `unit` cell.

    `unnamed` says a cell with no unit is an amount in the declared currency. `per` is what the
    values are divided by, which no cell states.
    """

    prices: PriceBasis | None
    base_year: int | None = None
    currency: SeriesCurrency | None = None
    unnamed: bool = False
    per: str | None = None


def native_parts(cell: object, basis: NativeBasis | None) -> UnitParts | None:
    """The parts of one `unit` cell with what `basis` says of a native one, `None` for a cell with
    no unit that is not known to be money.
    """
    if basis is not None and basis.currency is not None:
        asked = _only_asked_for(cell, basis)
        if asked or (not cell and basis.unnamed):
            cell = _DOLLARS
        in_dollars = isinstance(cell, str) and (cell == _DOLLARS or _names_dollars(cell))
        if (basis.currency == "international" and in_dollars) or (
            asked and basis.currency in _NOUNS
        ):
            return UnitParts(
                unit=basis.currency,
                currency=None,
                price_basis=basis.prices,
                base_year=basis.base_year,
            )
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


def declared_label(parts: UnitParts) -> str | None:
    if (noun := _NOUNS.get(parts.unit)) is None:
        return None
    prices = parts.price_basis
    stated = None if prices is None else price_basis.PriceBasis(prices, parts.base_year)
    text = price_basis.price_basis_phrase(stated, currency_noun=noun)
    return text[:1].upper() + text[1:]


def stated_unit(cell: object, basis: NativeBasis | None) -> dict[str, object] | str | None:
    """`cell` as a card states it. `None` for a cell stated as it is, which includes money whose
    prices are unknown or chained, as a unit request cannot state those.
    """
    if isinstance(cell, ComposedUnit):
        if is_ratio(cell, basis):
            return RATIO
        numerator, denominator = (restated(side, basis) for side in sides_of(cell))
        if numerator is None and denominator is None:
            return None
        return {
            "numerator": numerator or unit_cell_to_json(cell.numerator),
            "denominator": denominator or unit_cell_to_json(cell.denominator),
        }
    if isinstance(cell, UnitRequest) and not _only_asked_for(cell, basis):
        return None
    parts = native_parts(cell, basis)
    if parts is None:
        return None
    if (label := declared_label(parts)) is not None:
        return label
    if parts.currency is None or parts.price_basis is None or parts.chained:
        return None
    stated: dict[str, object] = {"currency": parts.currency, "prices": parts.price_basis}
    if parts.base_year is not None:
        stated["base_year"] = parts.base_year
    return stated


type MoneyParts = tuple[str | None, PriceBasis | None, int | None]
"""The currency of a value, the prices it is at and the year whose prices constant ones are in."""

_NO_MONEY: Final[MoneyParts] = (None, None, None)


def unit_code(cell: UnitCell | None, basis: NativeBasis | None) -> str | None:
    if cell is None:
        return None
    if isinstance(cell, ComposedUnit):
        return "/".join(_side_code(side) for side in sides_of(cell))
    if isinstance(cell, str):
        return cell
    parts = native_parts(cell, basis)
    return None if parts is None or parts.unit in _NOUNS else parts.unit


def _side_code(side: UnitPart) -> str:
    if isinstance(side, UnitRequest):
        return f"Currency{side.currency}"
    return bare_dcid(side.stat_var if isinstance(side, StatVarPart) else side)


def money_parts(
    cell: UnitCell | None, basis: NativeBasis | None, *, quotient_prices: PriceBasis | None
) -> MoneyParts:
    """What the value of a `unit` cell is in as money: a quotient's numerator, and nothing for a
    ratio.
    """
    unit: object = cell
    if isinstance(cell, ComposedUnit):
        if is_ratio(cell, basis) or isinstance(cell.numerator, StatVarPart):
            return _NO_MONEY
        if basis is None and quotient_prices is not None:
            basis = NativeBasis(quotient_prices)
        unit = bare_dcid(cell.numerator) if isinstance(cell.numerator, str) else cell.numerator
    parts = native_parts(unit, basis)
    return _NO_MONEY if parts is None else (parts.currency, parts.price_basis, parts.base_year)


def sides_of(cell: ComposedUnit) -> tuple[UnitPart, UnitPart]:
    """The numerator and the denominator of a quotient."""
    return cell.numerator, cell.denominator


def restated(side: UnitPart, basis: NativeBasis | None) -> dict[str, object] | str | None:
    if isinstance(side, StatVarPart):
        return None
    cell = bare_dcid(side) if isinstance(side, str) else side
    parts = native_parts(cell, basis)
    if _only_asked_for(cell, basis) or (parts is not None and parts.unit in _NOUNS):
        return stated_unit(cell, basis)
    return None


def names_another_unit(cell: object, basis: NativeBasis | None) -> bool:
    """Whether `basis` makes `cell` another unit than it names by itself. Prices or a base year that
    the cell leaves out do not count.
    """
    if isinstance(cell, StatVarPart):
        return False
    if isinstance(cell, ComposedUnit):
        return any(names_another_unit(side, basis) for side in sides_of(cell))
    if isinstance(cell, str):
        cell = bare_dcid(cell)
    named, known = native_parts(cell, None), native_parts(cell, basis)
    if named is None or known is None:
        return False
    return (
        _money_of(named) != _money_of(known)
        or named.price_basis not in (None, known.price_basis)
        or named.base_year not in (None, known.base_year)
    )


def _money_of(parts: UnitParts) -> str:
    return parts.currency or ("international" if is_purchasing_power(parts.unit) else parts.unit)


def is_ratio(unit: ComposedUnit, basis: NativeBasis | None) -> bool:
    """Whether the quotient divides money by money in the same unit. A side whose prices or base
    year are unknown is in no unit that is.
    """
    one, other = (_side(part, basis) for part in (unit.numerator, unit.denominator))
    return one is not None and one == other


def _only_asked_for(cell: object, basis: NativeBasis | None) -> bool:
    """Whether `cell` is a unit asked for that no conversion made. None converts an amount declared
    in purchasing-power dollars or at constant prices, so its figures are the declared ones.
    """
    return (
        isinstance(cell, UnitRequest)
        and basis is not None
        and basis.currency is not None
        and (basis.currency == "international" or basis.prices == "constant")
    )


def _names_dollars(unit: str) -> bool:
    currency = unit_currency(unit)
    return is_purchasing_power(unit) or (currency is not None and currency.currency == "USD")


def _side(part: UnitPart, basis: NativeBasis | None) -> tuple[object, ...] | None:
    cell: object = bare_dcid(part) if isinstance(part, str) else part
    if isinstance(part, StatVarPart):
        declared = declared_amount([bare_dcid(part.stat_var)])
        if declared is None or declared.currency not in ("USD", "international"):
            return None
        prices = None if declared.prices == "not_known" else declared.prices
        cell, basis = None, NativeBasis(prices, declared.base_year, declared.currency, unnamed=True)
    parts = native_parts(cell, basis)
    if parts is None or parts.price_basis is None:
        return None
    if parts.currency is None and parts.unit != "international":
        return None
    if parts.price_basis == "constant" and parts.base_year is None:
        return None
    currency = parts.currency or parts.unit
    return currency, parts.price_basis, parts.base_year, parts.chained, parts.deflated_by


__all__ = [
    "PER",
    "PERSON",
    "RATIO",
    "NativeBasis",
    "declared_label",
    "is_ratio",
    "money_parts",
    "names_another_unit",
    "native_parts",
    "restated",
    "served_unit_text",
    "sides_of",
    "stated_unit",
    "unit_code",
]
