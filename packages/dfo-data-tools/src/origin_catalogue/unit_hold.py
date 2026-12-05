"""A unit binding, held at facet admission.

A catalogue with a unit (`Catalogue.unit_hold`) admits, at each (`StatVar`, entity) pair of
a `StatVar` the hold scopes (`UnitHold.stat_vars`), only the facets the hold keeps of those
its provenance admission keeps (`origin_catalogue.graph.admit_facets`). Every read that
decides availability, window gaps, year spans, coverage and the election of those statistical variables
then sees only facets in the bound unit, and every other `StatVar` read under the hold, a
related measure's among them, sees all of its facets. A hold keeps a set of unit dcids
(`UnitRefHold`), each place's national currency
(`materialise.national_currency.NationalCurrencyHold`), or one currency whatever its ref
(`search.engine.region.facets.CurrencyHold`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from dc_graph import Facet


class UnitHold(Protocol):
    """The facets of one `StatVar` at one place that a unit binding keeps."""

    @property
    def stat_vars(self) -> frozenset[str]:
        """The statistical variables the hold narrows. Every other `StatVar` keeps all of its facets."""
        ...

    @property
    def key(self) -> str:
        """The hold's memo key: two holds with one key keep the same facets wherever the
        graph generation is the same. A memo keyed on the catalogue's scope keys on it too."""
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
