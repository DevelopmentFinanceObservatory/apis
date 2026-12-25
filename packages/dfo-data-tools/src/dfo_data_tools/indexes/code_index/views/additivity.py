"""Whether a frame's values add across its entities (`additive_across_entities`), and whether
its unit is a pure number (`dimensionless`), from its statistical variables' `statType` and
`measurementDenominator` arcs and its `unit` cells.

The arcs are ones already in hand, so neither fact costs a graph read: a `StatVar`'s code
index row (`CodeIndex.statvar_by_dcid`), else the arcs its mint's trace states, which the
graph read of a pinned `dcid:` shape gives (`dfo_data_tools.materialise.vocabulary.trace.stated_five_tuples`), else the
five-tuple of the described identity whose members the frame has, which every member
includes exactly (`dfo_data_tools.indexes.statvar_members.role_elections.five_tuple_arcs_match`). A `StatVar` none of them states,
such as a pinned `StatVar` off the index whose trace entry has no arcs, has unknown arcs.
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

# How a `unit` cell reads: an amount that adds (a currency, purchasing power or a count), a
# per cent or a growth rate (`unit_class.RATIO_KINDS`), a rate over a stated count, a quotient
# of two measures, or none of these.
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
    """The five-tuple of each `StatVar` of `stat_var_refs` (`dcid:` refs): its index row's,
    else the one `stated` gives for its ref (the arcs its trace entry states), else the
    five-tuple of `identity` when it is a described identity, whose members all include it, else
    `None`, unknown."""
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
    """Whether a frame's values add across its entities: whether a sum over its places or
    parties is a total of the same measure.

    True only when every `StatVar`'s `statType` is `measuredValue` and it includes no
    `measurementDenominator`, and every unit is a currency, purchasing power or a count.
    False when any `StatVar` has another `statType` (`meanValue`, `medianValue`) or any
    denominator, resolved or not, or when any unit is a per cent, a rate over a stated count
    or a quotient of two measures. A denominator alone decides False, so the `per_head` and
    `ratio_denominator` classes of `classify_unit` do not need any unit. Returns None when no false condition applies
    and a fact is unknown: a `StatVar` of unknown arcs (`None`) or with no `statType`, a unit
    no class above takes (a currency only the graph's `currency_units()` names among them),
    or no `StatVar` or unit at all. A known non-additive `StatVar` outranks an unknown one, since
    a sum containing it is no total either way.

    The rule reads the unit and the two arcs alone, so a dollar price or an index with no
    denominator reads as additive.

    Args:
        five_tuples: one per `StatVar` of the frame (`stat_var_five_tuples`), `None` when its
            arcs are unknown.
        units: the frame's distinct non-null `unit` cells.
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
    """Whether the values in `unit` are ratios: a per cent, a rate over a stated count, or a
    quotient of two measures."""
    return isinstance(unit, ComposedUnit) or dimensionless((unit,)) is True


def dimensionless(units: Collection[UnitCell]) -> bool | None:
    """Whether a frame's values are pure numbers: True when every unit is a per cent or a rate
    over a stated count (a count per count), False when every unit is a currency, purchasing
    power or a count, None otherwise, a quotient of two measures and a mix of the two
    classes among them."""
    readings = {_unit_reading(cell) for cell in units}
    if readings and readings <= _DIMENSIONLESS:
        return True
    if readings == {"amount"}:
        return False
    return None
