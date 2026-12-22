"""The unit a mint states for a row whose facet states none, read from its `StatVar`'s graph
`statType` (`dfo_data_tools.indexes.origin_catalogue.serving.stat_type_units`, the one rule every reader of a facet's unit
takes).

The `statType` is the one the graph states for the `StatVar` (`stated_unit_of`'s argument): a
mint takes it from the resolved shape (`dfo_apis.datasets.identities.shape.StatVarShape`), read with a pinned
`StatVar` or stated by the described identity its members match, and a Search preview from the member's
facts. The stated unit is part of what every
reader sees as the facet's and the row's unit: a facet stating none takes it as it is read
(`dfo_data_tools.indexes.origin_catalogue.serving.graph_reads.admit_facets`, and a mint's probe in `served_rows.admitted`), and so
does each row's null `unit` cell as SDMX returns it (`fill_stated_units`), so an election, a
bound unit, a filter and the frame all see it, while the read still names the upstream facet
id. Only empty cells are filled: a `growthRate` indicator that states another unit, such as
the index points of BLS price-index indicators, keeps it. A mint records each `StatVar` whose
rows it filled in the trace (`StatedUnit.as_trace_entry`), and the version's description
states it as a `state_unit` step (`dfo_apis.datasets.versions.manifests.description_steps.mint_steps`).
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

# The words a description uses for each unit of `UNIT_BY_STAT_TYPE`. The graph labels
# `Percent` "Percent", which reads as a code in a sentence.
_UNIT_LABELS: Final[Mapping[str, str]] = MappingProxyType({"Percent": "per cent"})

# Why a mint states a unit: the source states none for a row of a `statType` that fixes one.
StatedUnitReason = Literal["source_unstated_for_stat_type"]
SOURCE_UNSTATED_FOR_STAT_TYPE: Final[StatedUnitReason] = "source_unstated_for_stat_type"

_UNIT_COLUMN: Final = "unit"


@dataclass(frozen=True)
class StatedUnit:
    """The unit (`unit`, a bare dcid) a mint writes into the rows of a `StatVar` of
    `stat_type` whose facet states none, and why (`reason`)."""

    unit: str
    stat_type: str
    reason: StatedUnitReason = SOURCE_UNSTATED_FOR_STAT_TYPE

    def as_trace_entry(self, stat_var: str) -> dict[str, object]:
        """The trace's `stated_units` entry for `stat_var`'s rows."""
        return {
            "stat_var": stat_var,
            "unit": self.unit,
            "reason": self.reason,
            "stat_type": self.stat_type,
        }


def stated_unit_of(stat_type: str | None) -> StatedUnit | None:
    """The unit a row of a `StatVar` whose graph `statType` is `stat_type` is in when its
    source states none (`dfo_data_tools.indexes.origin_catalogue.serving.stat_type_units.unit_for_stat_type`), `None` when
    the `statType` is unread or fixes no unit."""
    unit = unit_for_stat_type(stat_type)
    return None if unit is None or stat_type is None else StatedUnit(unit=unit, stat_type=stat_type)


def stated_unit_label(unit: str) -> str | None:
    """The words a description names `unit`, a unit a mint states, by; `None` for a unit
    `stated_unit_of` never states."""
    return _UNIT_LABELS.get(unit)


def fill_stated_units(
    batch: pa.RecordBatch, units: Mapping[str, str], *, filled: set[str] | None = None
) -> pa.RecordBatch:
    """`batch`, SDMX observation rows, with each null `unit` cell of a row whose
    `variableMeasured` is a key of `units` (bare dcids) filled with that variable's unit, and the
    batch as it is with nothing to fill. A converted table's struct cells always state one.
    Each variable whose cells it filled joins `filled`, the record a mint's trace reads."""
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
