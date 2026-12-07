"""The unit a mint states for a row whose facet states none, read from its `StatVar`'s
`statType`.

Data Commons serves some indicators with no unit although the measure fixes one. The World Bank's
growth rates (`GrowthRate_Amount_EconomicActivity_GrossDomesticProduction`, from
`NY.GDP.MKTP.KD.ZG`, "annual percentage growth rate") are the case in hand: a row of a
`growthRate` `StatVar` with no unit reads as per cent, so it is in `Percent`. Some `growthRate`
indicators state another unit, such as the index points of BLS price-index indicators; those rows keep
it, because only empty cells are filled. The mint writes the stated unit into the row's `unit`
cell (`frame_build`), records it in the trace (`StatedUnit.as_trace_entry`), and the version's
description states it as a `state_unit` step (`datasets_api.description_record.mint_steps`).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, Literal

import pyarrow as pa
import pyarrow.compute as pc

# The `statType` of each measure whose unit is fixed by what it measures, and that unit.
_UNIT_BY_STAT_TYPE: Final[Mapping[str, str]] = MappingProxyType({"growthRate": "Percent"})

# The words a description uses for each unit of `_UNIT_BY_STAT_TYPE`. The graph labels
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


def stated_unit_for(stat_type: str | None) -> StatedUnit | None:
    """The unit a row of a `StatVar` of `stat_type` with no unit is in, `None` when its
    `statType` is unknown or fixes no unit."""
    if stat_type is None or stat_type not in _UNIT_BY_STAT_TYPE:
        return None
    return StatedUnit(unit=_UNIT_BY_STAT_TYPE[stat_type], stat_type=stat_type)


def first_stated_unit(stat_types: Iterable[str | None]) -> StatedUnit | None:
    """The unit `stated_unit_for` gives the first `statType` stated among `stat_types`, its
    sources in the order a reader trusts them: the code index row of the `StatVar`, then a
    graph read of it, then the identity that describes it. An empty or `None` entry falls
    through to the next."""
    return stated_unit_for(next((kind for kind in stat_types if kind), None))


def stated_unit_label(unit: str) -> str | None:
    """The words a description names `unit`, a unit a mint states, by; `None` for a unit
    `stated_unit_for` never states."""
    return _UNIT_LABELS.get(unit)


def leaves_unit_unstated(table: pa.Table) -> bool:
    """Whether a row of `table`, an observation table, has no unit, so a `StatedUnit` fills
    its cell. A converted table's struct cells always state one."""
    if _UNIT_COLUMN not in table.column_names:
        return False
    column = table[_UNIT_COLUMN]
    return not pa.types.is_struct(column.type) and column.null_count > 0


def with_stated_unit(column: pa.ChunkedArray | pa.Array, unit: str | None) -> object:
    """`column`, an observation table's `unit` column, with `unit` in each null cell. The
    column as it is when `unit` is `None` or no cell is null."""
    if unit is None or column.null_count == 0 or pa.types.is_struct(column.type):
        return column
    return pc.fill_null(column.cast(pa.string()), pa.scalar(unit, type=pa.string()))
