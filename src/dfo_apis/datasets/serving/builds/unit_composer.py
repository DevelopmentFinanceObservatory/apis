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

from dfo_apis.datasets.frames.groupby import bare_dcid
from dfo_apis.datasets.render.unit_labels import composed_prices_label, unit_label
from dfo_apis.datasets.serving.builds.native_units import (
    PER,
    RATIO,
    NativeBasis,
    declared_label,
    is_ratio,
    native_parts,
    restated,
    sides_of,
)
from dfo_data_tools.description.records.card_facts import UnitWords
from dfo_data_tools.description.text.steps_text import singular_label
from dfo_data_tools.materialise.output.projection import PriceBasis


def native_label(cell: object, basis: NativeBasis | None, name: str | None) -> str | None:
    """The label of one `unit` cell that is no quotient, as v1's long download names it
    (`unit_label`), with what `basis` says of it. `name` is the graph name of its node."""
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
    """The words of a quotient that names its units otherwise than its cell does: `RATIO`, or
    "Current PPP international dollars per person" where a side is in another unit than it names
    (`restated`), with `name_of` the graph's name of a node. `None` for any other."""
    if is_ratio(cell, basis):
        return UnitWords(RATIO, ratio=True)
    if not any(restated(side, basis) for side in sides_of(cell)):
        return None

    def words(side: UnitPart) -> str:
        if isinstance(side, StatVarPart):
            ref = bare_dcid(side.stat_var)
            return name_of(ref) or ref
        if isinstance(side, UnitRequest):
            return native_label(side, basis, None) or side.currency
        ref = bare_dcid(side)
        name = name_of(ref)
        return native_label(ref, basis, name) or name or ref

    numerator, denominator = map(words, sides_of(cell))
    denominator = singular_label(denominator)
    return UnitWords(f"{numerator}{PER}{denominator}", sides=(numerator, denominator))


__all__ = ["native_label", "quotient_label", "quotient_words", "unit_words"]
