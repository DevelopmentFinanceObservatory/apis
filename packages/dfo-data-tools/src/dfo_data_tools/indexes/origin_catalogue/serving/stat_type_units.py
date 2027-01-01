"""The unit a `StatVar`'s graph `statType` fixes for a facet stating none: Data Commons serves some
growth rates with no unit.

Every reader of a facet's unit takes it from here, so elections, bound units and filters agree.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import replace
from types import MappingProxyType
from typing import Final

from dfo_data_tools.datacommons.graph.wire.facets import Facet

UNIT_BY_STAT_TYPE: Final[Mapping[str, str]] = MappingProxyType({"growthRate": "Percent"})


def unit_for_stat_type(stat_type: str | None) -> str | None:
    return None if stat_type is None else UNIT_BY_STAT_TYPE.get(stat_type)


def with_stated_unit[F: Facet](facets: Iterable[F], unit: str | None) -> list[F]:
    """The facet keeps its upstream id, so a read of it names the facet the source serves."""
    if unit is None:
        return list(facets)
    return [facet if facet.unit is not None else replace(facet, unit=unit) for facet in facets]
