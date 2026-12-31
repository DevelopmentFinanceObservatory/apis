"""What a `unit` cell of a /v2 version states, for the label of its rows and for its cards."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Final

from dfo_frame_grammar.grammar import (
    ComposedUnit,
    StatVarPart,
    UnitCell,
    UnitPart,
    UnitRequest,
    unit_cell_to_json,
)
from dfo_spec_kit.units import Percent, Rate, RelativeChange, parse_unit

from dfo_apis.datasets.frames.groupby import bare_dcid
from dfo_apis.datasets.render.unit_labels import composed_prices_label, unit_currency, unit_label
from dfo_data_tools.description.records.card_facts import UnitWords
from dfo_data_tools.description.text.steps_text import mid_sentence, singular_label
from dfo_data_tools.indexes.origin_catalogue.tables.series_prices import (
    SeriesCurrency,
    declared_amount,
)
from dfo_data_tools.indexes.unit_words import price_basis
from dfo_data_tools.indexes.unit_words.unit_class import (
    is_per_head_denominator,
    is_purchasing_power,
)
from dfo_data_tools.materialise.output.projection import PriceBasis, UnitParts, split_unit

_DOLLARS: Final = "USDollar"

_NOUNS: Final = MappingProxyType(
    {
        "international": "PPP international dollars",
        "local": "local currency",
        "not_known": "prices",
    }
)
"""The words for an amount in a declared currency that has no code, by that currency, after its
prices: "Constant 2021 PPP international dollars", "Constant prices"."""

RATIO: Final = "Ratio"
"""The words for the unit of an amount of money divided by one in the same unit."""

PERSON: Final = "person"
"""The word for what an amount per head is divided by (`NativeBasis.per`)."""

PER: Final = " per "
"""What stands between the two sides in the label of a quotient (`quotient_label`)."""


@dataclass(frozen=True, slots=True)
class NativeBasis:
    """What is known of the money of a row beyond its `unit` cell: the `prices` of a currency that
    states none, the `base_year` of constant prices, the `currency` that its series is declared in,
    `None` where that is not known, and whether a cell with no unit is an amount in
    it (`unnamed`). `per` is what the values are divided by, which no cell states: `PERSON`, or the
    noun of the total that they are per cent of."""

    prices: PriceBasis | None
    base_year: int | None = None
    currency: SeriesCurrency | None = None
    unnamed: bool = False
    per: str | None = None


def native_parts(cell: object, basis: NativeBasis | None) -> UnitParts | None:
    """The parts of one `unit` cell (`split_unit`), with what `basis` says of a native one. An
    amount in a declared currency that has no code has that currency as its `unit` (`_NOUNS`). A
    unit asked for that no conversion made (`_only_asked_for`) gives way to the declared one. `None`
    for a cell with no unit that is not known to be money."""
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


def native_label(cell: object, basis: NativeBasis | None, name: str | None) -> str | None:
    """The label of one `unit` cell that is no quotient, as v1's long download names it
    (`unit_label`), with what `basis` says of it: "Current US dollars per person", "Percent of
    GNI". `name` is the graph name of its node."""
    label = _undivided_label(cell, basis, name)
    if label is None or PER in label:
        return label
    return f"{label}{divided_by(cell, basis)}"


def divided_by(cell: object, basis: NativeBasis | None) -> str:
    """What follows the label of a `unit` cell whose values are divided by what `basis` says, by the
    classes of `unit_class.classify_unit`: " of GNI" for a per cent, " per person" for any other
    unit but a rate or a relative change, which state what they are of."""
    if basis is None or basis.per is None or cell is None:
        return ""
    unit = parse_unit(cell) if isinstance(cell, str) else None
    if isinstance(unit, Percent):
        return "" if basis.per == PERSON else f" of {basis.per}"
    if basis.per != PERSON or isinstance(unit, Rate | RelativeChange):
        return ""
    return f"{PER}{PERSON}"


def _undivided_label(cell: object, basis: NativeBasis | None, name: str | None) -> str | None:
    parts = native_parts(cell, basis)
    if parts is None:
        return None
    if (noun := _NOUNS.get(parts.unit)) is None:
        return unit_label(parts, name)
    prices = parts.price_basis
    stated = None if prices is None else price_basis.PriceBasis(prices, parts.base_year)
    text = price_basis.price_basis_phrase(stated, currency_noun=noun)
    return text[:1].upper() + text[1:]


def stated_unit(cell: object, basis: NativeBasis | None) -> dict[str, object] | str | None:
    """`cell` as a card states it: money in a currency with a code as a unit request does,
    `{currency, prices}` with the `base_year` of constant prices where it is known, a declared
    currency that has none in words (`native_label`), a quotient of money in one unit as `RATIO`, and
    any other with each side that is in another unit than it names (`_restated`) as that one. `None` for a cell that is stated as it is: no money, money whose prices are not known or are
    chained, which a unit request cannot state, a converted unit, and any other quotient."""
    if isinstance(cell, ComposedUnit):
        if is_ratio(cell, basis):
            return RATIO
        numerator, denominator = (_restated(side, basis) for side in _sides(cell))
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
    if parts.unit in _NOUNS:
        return _undivided_label(cell, basis, None)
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
    """The code of a `unit` cell: that of its node, of the currency of a converted unit, or of both
    sides of a quotient with a slash between. `None` for a currency that has none."""
    if cell is None:
        return None
    if isinstance(cell, ComposedUnit):
        return "/".join(_side_code(side) for side in _sides(cell))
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
    """What the value of a `unit` cell is in as money, of a quotient what its numerator is in, and
    nothing of one that is a ratio."""
    unit: object = cell
    if isinstance(cell, ComposedUnit):
        if is_ratio(cell, basis) or isinstance(cell.numerator, StatVarPart):
            return _NO_MONEY
        if basis is None and quotient_prices is not None:
            basis = NativeBasis(quotient_prices)
        unit = bare_dcid(cell.numerator) if isinstance(cell.numerator, str) else cell.numerator
    parts = native_parts(unit, basis)
    return _NO_MONEY if parts is None else (parts.currency, parts.price_basis, parts.base_year)


def unit_words(
    cell: UnitCell | None,
    basis: NativeBasis | None,
    name_of: Callable[[str], str | None],
    *,
    quotient_prices: PriceBasis | None,
) -> UnitWords | None:
    """The words that a row has for its `unit` cell, as v1's long download names it
    (`native_label`): a currency by its price basis and noun, with the base year its series is
    declared at, any other native unit by its graph name, which `name_of` gives. A quotient has
    those of `quotient_words`, else the prices that both its sides are at, where a native side is
    at `quotient_prices`. `None` for any other composed unit, whose cell states both sides."""
    if isinstance(cell, ComposedUnit):
        if (words := quotient_words(cell, basis, name_of)) is not None:
            return words
        label = composed_prices_label(cell, native_prices=quotient_prices)
    else:
        label = native_label(cell, basis, name_of(cell) if isinstance(cell, str) else None)
    return UnitWords(label) if label else None


def quotient_label(
    cell: ComposedUnit, basis: NativeBasis | None, name_of: Callable[[str], str | None]
) -> str | None:
    """The label of `quotient_words`."""
    words = quotient_words(cell, basis, name_of)
    return None if words is None else words.label


def quotient_words(
    cell: ComposedUnit, basis: NativeBasis | None, name_of: Callable[[str], str | None]
) -> UnitWords | None:
    """The words of a quotient of which `basis` says more than its cell does: `RATIO`, or both sides
    by name, "Current US dollars per person", where a side is money at known prices divided by
    something else, or is in another unit than it names (`_restated`). `name_of` gives the graph's
    name of a node. `None` for any other."""
    if is_ratio(cell, basis):
        return UnitWords(RATIO, ratio=True)
    sides = _sides(cell)
    if not any(_restated(side, basis) for side in sides):
        of_money = [_side_prices(side, basis) for side in sides]
        if not any(of_money) or all(of_money):
            return None
    return quotient_sides(cell, basis, name_of)


def quotient_sides(
    cell: ComposedUnit, basis: NativeBasis | None, name_of: Callable[[str], str | None]
) -> UnitWords:
    """Both sides of the quotient `cell` by name, "Metric tons per person"."""
    sides = _sides(cell)

    def words(side: UnitPart) -> str:
        if isinstance(side, StatVarPart):
            ref = bare_dcid(side.stat_var)
            return PERSON if is_per_head_denominator(ref) else name_of(ref) or ref
        if isinstance(side, UnitRequest):
            return native_label(side, basis, None) or side.currency
        ref = bare_dcid(side)
        name = name_of(ref)
        return native_label(ref, basis, name) or name or ref

    numerator, denominator = map(words, sides)
    denominator = singular_label(denominator)
    if _side_prices(sides[1], basis) is None:
        denominator = mid_sentence(denominator)
    return UnitWords(f"{numerator}{PER}{denominator}", sides=(numerator, denominator))


def _side_prices(side: UnitPart, basis: NativeBasis | None) -> str | None:
    """The prices of a side of a quotient, `None` where it is no money or they are not known."""
    if isinstance(side, StatVarPart):
        return None
    parts = native_parts(bare_dcid(side) if isinstance(side, str) else side, basis)
    return None if parts is None or parts.currency is None else parts.price_basis


def _sides(cell: ComposedUnit) -> tuple[UnitPart, UnitPart]:
    return cell.numerator, cell.denominator


def _restated(side: UnitPart, basis: NativeBasis | None) -> dict[str, object] | str | None:
    """What a side of a quotient is in (`stated_unit`) where it names another unit: an amount in a
    declared currency that has no code, or a unit that no conversion made. `None` for any other."""
    if isinstance(side, StatVarPart):
        return None
    cell = bare_dcid(side) if isinstance(side, str) else side
    parts = native_parts(cell, basis)
    if _only_asked_for(cell, basis) or (parts is not None and parts.unit in _NOUNS):
        return stated_unit(cell, basis)
    return None


def names_another_unit(cell: object, basis: NativeBasis | None) -> bool:
    """Whether `basis` makes of `cell` another unit than the cell names by itself: another
    currency, or other prices or another base year than it states. Prices or a base year that the
    cell leaves out are none, nor is the unit of a cell that has none. A quotient names another
    unit where one of its sides does."""
    if isinstance(cell, StatVarPart):
        return False
    if isinstance(cell, ComposedUnit):
        return any(names_another_unit(side, basis) for side in _sides(cell))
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
    """The currency of `parts`, one word for every unit of purchasing-power dollars, and the unit
    itself where it is of no currency."""
    return parts.currency or ("international" if is_purchasing_power(parts.unit) else parts.unit)


def is_ratio(unit: ComposedUnit, basis: NativeBasis | None) -> bool:
    """Whether the quotient `unit` divides money by money in the same unit, so that its values have
    none: one currency at current prices, or at constant ones of one base year deflated by the same
    prices. A side whose prices or base year are not known is in no unit that is."""
    one, other = (_side(part, basis) for part in (unit.numerator, unit.denominator))
    return one is not None and one == other


def _only_asked_for(cell: object, basis: NativeBasis | None) -> bool:
    """Whether `cell` is a unit that a definition asked for and no conversion made. None converts
    an amount declared in purchasing-power dollars or at constant prices
    (`other_amounts.refuse_other_amounts`), so its figures are the declared ones."""
    return (
        isinstance(cell, UnitRequest)
        and basis is not None
        and basis.currency is not None
        and (basis.currency == "international" or basis.prices == "constant")
    )


def _names_dollars(unit: str) -> bool:
    """Whether the native `unit` is of US dollars, in which some purchasing-power amounts are
    served, or of purchasing-power ones."""
    currency = unit_currency(unit)
    return is_purchasing_power(unit) or (currency is not None and currency.currency == "USD")


def _side(part: UnitPart, basis: NativeBasis | None) -> tuple[object, ...] | None:
    """What makes one unit of a side of a quotient, `None` where it is no money or a part of it is
    not known. A side with no unit is an amount in what its series is declared in."""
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
    "divided_by",
    "is_ratio",
    "money_parts",
    "names_another_unit",
    "native_label",
    "native_parts",
    "quotient_label",
    "quotient_sides",
    "quotient_words",
    "stated_unit",
    "unit_code",
    "unit_words",
]
