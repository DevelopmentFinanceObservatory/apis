"""Composes the label of a `unit` cell. The build of a version does so once for each unit of its rows
and stores what it made (`version_units.built_units`), and every reader prints that. Units that a
version does not store go through it as they are read (`version_units.VersionUnits.words`)."""

from __future__ import annotations

from collections.abc import Callable

from dfo_frame_grammar.grammar import (
    ComposedUnit,
    StatVarPart,
    UnitCell,
    UnitPart,
    UnitRequest,
)
from dfo_spec_kit.units import Percent, Rate, RelativeChange, parse_unit

from dfo_apis.datasets.frames.groupby import bare_dcid
from dfo_apis.datasets.render.unit_labels import composed_prices_label, unit_label
from dfo_apis.datasets.serving.builds.native_units import (
    PER,
    PERSON,
    RATIO,
    NativeBasis,
    declared_label,
    is_ratio,
    native_parts,
    restated,
    sides_of,
)
from dfo_data_tools.description.records.card_facts import UnitWords
from dfo_data_tools.description.text.steps_text import mid_sentence, singular_label
from dfo_data_tools.indexes.unit_words.unit_class import is_per_head_denominator
from dfo_data_tools.materialise.output.projection import PriceBasis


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
    return declared_label(parts) or unit_label(parts, name)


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
    something else, or is in another unit than it names (`restated`). `name_of` gives the graph's
    name of a node. `None` for any other."""
    if is_ratio(cell, basis):
        return UnitWords(RATIO, ratio=True)
    sides = sides_of(cell)
    if not any(restated(side, basis) for side in sides):
        of_money = [_side_prices(side, basis) for side in sides]
        if not any(of_money) or all(of_money):
            return None
    return quotient_sides(cell, basis, name_of)


def quotient_sides(
    cell: ComposedUnit, basis: NativeBasis | None, name_of: Callable[[str], str | None]
) -> UnitWords:
    """Both sides of the quotient `cell` by name, "Metric tons per person"."""
    sides = sides_of(cell)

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


__all__ = [
    "divided_by",
    "native_label",
    "quotient_label",
    "quotient_sides",
    "quotient_words",
    "unit_words",
]
