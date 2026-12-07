"""The unit a `StatVar`'s graph `statType` fixes for a facet whose source states none.

Data Commons serves some indicators with no unit although the measure fixes one. The World
Bank's growth rates (`GrowthRate_Amount_EconomicActivity_GrossDomesticProduction`, from
`NY.GDP.MKTP.KD.ZG`, "annual percentage growth rate") are the case in hand: a facet of a
`growthRate` `StatVar` with no unit reads as per cent, so it is in `Percent`. A facet that
states a unit keeps it.

This is the one rule every reader of a facet's unit takes it from: the origin client as it
admits facets (`graph_reads.admit_facets`), with the `statType` from the catalogue's arc tables,
and a mint or a Search preview from the `statType` it read with the variable's shape or facts
(`dfo_data_tools.materialise.frames.stated_unit`), so an election, a bound unit and a filter agree on the unit.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import replace
from types import MappingProxyType
from typing import Final

from dfo_data_tools.datacommons.graph.wire.facets import Facet

# The `statType` of each measure whose unit is fixed by what it measures, and that unit.
UNIT_BY_STAT_TYPE: Final[Mapping[str, str]] = MappingProxyType({"growthRate": "Percent"})


def unit_for_stat_type(stat_type: str | None) -> str | None:
    """The unit (a bare dcid) a facet of a `StatVar` whose `statType` is `stat_type` is in when
    its source states none, `None` when the `statType` is unread or fixes no unit."""
    return None if stat_type is None else UNIT_BY_STAT_TYPE.get(stat_type)


def with_stated_unit[F: Facet](facets: Iterable[F], unit: str | None) -> list[F]:
    """`facets`, each one stating no unit given `unit`, a unit `unit_for_stat_type` gives, all
    of them as they are when `unit` is `None`. The facet keeps its upstream id, so a read of it
    names the facet the source serves."""
    if unit is None:
        return list(facets)
    return [facet if facet.unit is not None else replace(facet, unit=unit) for facet in facets]
