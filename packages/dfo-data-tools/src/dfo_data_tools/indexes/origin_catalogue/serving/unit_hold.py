"""A unit binding applied at facet admission (`Catalogue.unit_hold`).

It affects only the variables in `stat_vars`; all others keep their admitted facets.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from dfo_data_tools.datacommons.graph.wire.facets import Facet


class UnitHold(Protocol):
    @property
    def stat_vars(self) -> frozenset[str]: ...

    @property
    def key(self) -> str:
        """The filter's memo key: equal keys select the same facets in one graph generation."""
        ...

    def admit(self, stat_var: str, entity: str, facets: Sequence[Facet]) -> list[Facet]: ...


@dataclass(frozen=True, slots=True)
class UnitRefHold:
    units: frozenset[str]
    stat_vars: frozenset[str]

    @property
    def key(self) -> str:
        return f"unit:{','.join(sorted(self.units))}:{','.join(sorted(self.stat_vars))}"

    def admit(self, stat_var: str, entity: str, facets: Sequence[Facet]) -> list[Facet]:
        return [facet for facet in facets if facet.unit in self.units]


__all__ = ["UnitHold", "UnitRefHold"]
