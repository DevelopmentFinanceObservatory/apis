"""The unit a mint states for a row whose facet states none, from its `StatVar`'s graph `statType`.

Every reader of a facet or row unit sees the stated one, while reads still name the upstream facet
id. Only empty cells are filled, so a variable stating another unit keeps it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, Literal

import pyarrow as pa
import pyarrow.compute as pc

from dfo_data_tools.datacommons.sdmx.results import VARIABLE_COLUMN
from dfo_data_tools.indexes.origin_catalogue.serving.stat_type_units import unit_for_stat_type

# The graph labels `Percent` "Percent", which reads as a code in a sentence.
_UNIT_LABELS: Final[Mapping[str, str]] = MappingProxyType({"Percent": "per cent"})

StatedUnitReason = Literal["source_unstated_for_stat_type"]
SOURCE_UNSTATED_FOR_STAT_TYPE: Final[StatedUnitReason] = "source_unstated_for_stat_type"

_UNIT_COLUMN: Final = "unit"


@dataclass(frozen=True)
class StatedUnit:
    unit: str
    stat_type: str
    reason: StatedUnitReason = SOURCE_UNSTATED_FOR_STAT_TYPE

    def as_trace_entry(self, stat_var: str) -> dict[str, object]:
        return {
            "stat_var": stat_var,
            "unit": self.unit,
            "reason": self.reason,
            "stat_type": self.stat_type,
        }


def stated_unit_of(stat_type: str | None) -> StatedUnit | None:
    """`None` when the `statType` is unread or fixes no unit."""
    unit = unit_for_stat_type(stat_type)
    return None if unit is None or stat_type is None else StatedUnit(unit=unit, stat_type=stat_type)


def stated_unit_label(unit: str) -> str | None:
    return _UNIT_LABELS.get(unit)


def fill_stated_units(
    batch: pa.RecordBatch, units: Mapping[str, str], *, filled: set[str] | None = None
) -> pa.RecordBatch:
    """Fills null `unit` cells and records each filled variable in `filled`."""
    index = batch.schema.get_field_index(_UNIT_COLUMN)
    if not units or index < 0 or batch.num_rows == 0:
        return batch
    column = batch.column(index)
    if column.null_count == 0 or pa.types.is_struct(column.type):
        return batch
    variables = batch.column(VARIABLE_COLUMN)
    cells = column.cast(pa.string())
    unstated = pc.is_null(cells)
    changed = False
    for variable, unit in units.items():
        rows = pc.and_(unstated, pc.equal(variables, pa.scalar(variable, type=variables.type)))
        if not pc.any(rows).as_py():
            continue
        cells = pc.if_else(rows, pa.scalar(unit, type=pa.string()), cells)
        changed = True
        if filled is not None:
            filled.add(variable)
    if not changed:
        return batch
    return batch.set_column(index, batch.schema.field(index).with_type(pa.string()), cells)
