"""How a unit reads in model-facing text and in stored JSON, for digests, traces and refusals alike."""

from __future__ import annotations

from dfo_frame_grammar.grammar import (
    ComposedUnit,
    UnitCell,
    UnitPart,
    UnitRequest,
    unit_cell_to_json,
)

from dfo_analysis_engine.vocabulary.price_basis import price_basis_reading


def _price_basis(unit: UnitRequest) -> str:
    return price_basis_reading(
        currency=unit.currency,
        prices=unit.prices,
        base_year=unit.base_year,
        deflation_basis=unit.deflation_basis,
    )


def converted_unit_label(unit: UnitRequest) -> str:
    return f"converted to {_price_basis(unit)}"


def _part_name(part: UnitPart) -> str:
    if isinstance(part, str):
        return part
    if isinstance(part, UnitRequest):
        return _price_basis(part)
    return part.stat_var.removeprefix("dcid:")


def unit_name(unit: UnitCell) -> str:
    if isinstance(unit, str):
        return unit
    if isinstance(unit, ComposedUnit):
        return f"{_part_name(unit.numerator)} per {_part_name(unit.denominator)}"
    return converted_unit_label(unit)


def unit_json(unit: UnitCell | None) -> str | dict[str, object] | None:
    return unit_cell_to_json(unit)
