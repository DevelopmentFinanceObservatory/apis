"""Whether a frame's values add across its entities, and whether its unit is a pure number.

Both read arcs already in hand, so neither costs a graph read.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from typing import Literal, cast

from dfo_frame_grammar.grammar import ComposedUnit, UnitCell, UnitRequest
from dfo_spec_kit.units import Count, parse_unit

from dfo_data_tools.indexes.code_index.model.five_tuples import row_five_tuple
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.statvar_members.member_groups import five_tuple_from_identity
from dfo_data_tools.indexes.statvar_members.types import FiveTuple
from dfo_data_tools.indexes.unit_words.unit_class import RATIO_KINDS, classify_unit

__all__ = ["additive_across_entities", "dimensionless", "is_ratio", "stat_var_five_tuples"]

_STAT_VAR_PREFIX = "dcid:"
_DESCRIBED_SHAPE = "statvar_schema"
_MEASURED_VALUE = "measuredValue"

# `amount` adds (a currency, purchasing power or a count).
type _UnitReading = Literal["amount", "percent", "rate", "quotient", "unknown"]

_INTENSIVE: frozenset[_UnitReading] = frozenset({"percent", "rate", "quotient"})
_DIMENSIONLESS: frozenset[_UnitReading] = frozenset({"percent", "rate"})


def stat_var_five_tuples(
    index: CodeIndex,
    stat_var_refs: Iterable[str],
    *,
    identity: object,
    stated: Mapping[str, FiveTuple],
) -> tuple[FiveTuple | None, ...]:
    """Each `StatVar`'s five-tuple from its index row, else `stated`, else a described `identity`,
    whose members all include it, else `None` (unknown).
    """
    shape = identity.get("shape") if isinstance(identity, Mapping) else None
    described = (
        five_tuple_from_identity(cast("Mapping[str, object]", shape))
        if isinstance(shape, Mapping) and shape.get("kind") == _DESCRIBED_SHAPE
        else None
    )
    five_tuples: list[FiveTuple | None] = []
    for ref in stat_var_refs:
        row = index.statvar_by_dcid(ref.removeprefix(_STAT_VAR_PREFIX))
        five_tuples.append(row_five_tuple(row) if row is not None else stated.get(ref, described))
    return tuple(five_tuples)


def _unit_reading(cell: UnitCell) -> _UnitReading:
    if isinstance(cell, ComposedUnit):
        return "quotient"
    if isinstance(cell, UnitRequest):
        # A converted cell names the currency it was converted to.
        return "amount"
    unit_class = classify_unit(unit=cell, denominator=None, currency_units={})
    if unit_class.kind in ("currency", "purchasing_power") or isinstance(parse_unit(cell), Count):
        return "amount"
    if unit_class.kind in RATIO_KINDS:
        return "percent"
    if unit_class.rate is not None:
        return "rate"
    return "unknown"


def additive_across_entities(
    five_tuples: Collection[FiveTuple | None], *, units: Collection[UnitCell]
) -> bool | None:
    """Whether a sum over places or parties is a total of the same measure.

    False for a `statType` other than `measuredValue`, any denominator, or a per cent, rate or
    quotient unit. Else None when a fact is unknown. A known non-additive `StatVar` outranks an
    unknown one. The rule reads the unit and two arcs alone, so a dollar price or index with no
    denominator reads as additive.
    """
    readings = {_unit_reading(cell) for cell in units}
    if readings & _INTENSIVE:
        return False
    for five_tuple in five_tuples:
        if five_tuple is None:
            continue
        if five_tuple.measurement_denominator is not None or five_tuple.denominator_unresolved:
            return False
        if five_tuple.stat_type is not None and five_tuple.stat_type != _MEASURED_VALUE:
            return False
    if not five_tuples or not readings or readings != {"amount"}:
        return None
    if any(five_tuple is None or five_tuple.stat_type is None for five_tuple in five_tuples):
        return None
    return True


def is_ratio(unit: UnitCell) -> bool:
    return isinstance(unit, ComposedUnit) or dimensionless((unit,)) is True


def dimensionless(units: Collection[UnitCell]) -> bool | None:
    """True for per cents and counts per count, False for amounts, None otherwise, including a mix."""
    readings = {_unit_reading(cell) for cell in units}
    if readings and readings <= _DIMENSIONLESS:
        return True
    if readings == {"amount"}:
        return False
    return None
