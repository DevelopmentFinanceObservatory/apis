"""A unit binding applied at facet admission.

A catalogue's `Catalogue.unit_hold` filters the facets its provenance admission allows
(`dfo_data_tools.indexes.origin_catalogue.serving.graph_reads.admit_facets`) for each (`StatVar`, entity) pair in scope
(`UnitHold.stat_vars`). The filter applies to availability, window gaps, year spans,
coverage and variable election. Variables outside its scope keep all admitted facets.
The facet filter can select a set of unit dcids
(`UnitRefHold`), each place's national currency
(`dfo_data_tools.materialise.facets.national_currency.NationalCurrencyHold`), or one currency whatever its ref
(`dfo_apis.search.resolve.facets.filters.CurrencyHold`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from dfo_data_tools.datacommons.graph.wire.facets import Facet


class UnitHold(Protocol):
    """The facets of one `StatVar` at one place that a unit binding keeps."""

    @property
    def stat_vars(self) -> frozenset[str]:
        """Variables in scope. All other variables keep their admitted facets."""
        ...

    @property
    def key(self) -> str:
        """The filter's memo key. Filters with the same key select the same facets in the
        same graph generation. The catalogue's scope key includes it."""
        ...

    def admit(self, stat_var: str, entity: str, facets: Sequence[Facet]) -> list[Facet]:
        """The facets of `facets`, read for `stat_var` (one of `stat_vars`) at `entity`, the
        binding keeps, in input order."""
        ...


@dataclass(frozen=True, slots=True)
class UnitRefHold:
    """A binding to a set of unit dcids (`units`) over `stat_vars`: a facet whose unit is
    one of `units` is kept."""

    units: frozenset[str]
    stat_vars: frozenset[str]

    @property
    def key(self) -> str:
        return f"unit:{','.join(sorted(self.units))}:{','.join(sorted(self.stat_vars))}"

    def admit(self, stat_var: str, entity: str, facets: Sequence[Facet]) -> list[Facet]:
        return [facet for facet in facets if facet.unit in self.units]


__all__ = ["UnitHold", "UnitRefHold"]
