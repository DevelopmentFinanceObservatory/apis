"""A series code's unit pin, held at facet admission.

A catalogue holding a unit (`Catalogue.unit_hold`) admits, at each (StatVar, entity) pair,
only the facets the hold keeps of those its provenance admission keeps
(`origin_catalogue.graph.admit_facets`). Every read that decides availability, window gaps,
year spans, coverage and the election then sees only facets in the pinned unit. A hold
either keeps one unit dcid (`UnitRefHold`) or each place's national currency
(`materialise.national_currency.NationalCurrencyHold`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from dc_graph import Facet


class UnitHold(Protocol):
    """The facets of one StatVar at one place that a unit pin keeps."""

    @property
    def key(self) -> str:
        """The hold's memo key: two holds with one key keep the same facets wherever the
        graph generation is the same. A memo keyed on the catalogue's scope keys on it too."""
        ...

    def admit(self, stat_var: str, entity: str, facets: Sequence[Facet]) -> list[Facet]:
        """The facets of `facets`, read for `stat_var` at `entity`, the pin keeps, in input
        order."""
        ...


@dataclass(frozen=True, slots=True)
class UnitRefHold:
    """A pin to one unit dcid (`unit`): a facet whose unit is `unit` is kept."""

    unit: str

    @property
    def key(self) -> str:
        return f"unit:{self.unit}"

    def admit(self, stat_var: str, entity: str, facets: Sequence[Facet]) -> list[Facet]:
        return [facet for facet in facets if facet.unit == self.unit]


__all__ = ["UnitHold", "UnitRefHold"]
