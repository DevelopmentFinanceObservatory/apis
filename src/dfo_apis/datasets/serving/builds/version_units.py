"""The label of each unit of a version's rows, which its build composes and stores and every reader
prints. The words of a unit that the build could not settle, one whose node had no name yet or a
quotient that names a variable of a calculation, are composed as it is read (`VersionUnits.words`)."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field

from dfo_frame_grammar.grammar import STAT_VAR_REF_PREFIX, ComposedUnit, UnitCell

from dfo_apis.datasets.frames.groupby import bare_dcid
from dfo_apis.datasets.serving.builds.native_units import RATIO, NativeBasis, served_unit_text
from dfo_apis.datasets.serving.builds.price_basis import quotient_prices, version_price_basis
from dfo_apis.datasets.serving.builds.unit_composer import unit_words
from dfo_apis.stores.database.stored_facts import UnitFacts, build_facts
from dfo_apis.stores.database.v2_versions import Version
from dfo_data_tools.description.records.card_facts import UnitWords
from dfo_data_tools.materialise.output.projection import PriceBasis


@dataclass(frozen=True, slots=True)
class VersionUnits:
    """The words for the units of a version's rows.

    `stored` has those its build stored, by the bare `stat_var` and the text of the unit
    (`served_unit_text`). `basis_of` says what is known of a native unit beyond its cell, by the
    `stat_var` of its row, and `quotient_prices` the prices of the native sides of a quotient. The
    words of a unit that is not stored are composed from the two."""

    basis_of: Callable[[object], NativeBasis | None] = lambda _stat_var: None
    quotient_prices: PriceBasis | None = None
    stored: Mapping[tuple[str, str | None], UnitFacts] = field(default_factory=dict)

    def words(
        self, stat_var: str, cell: UnitCell | None, name_of: Callable[[str], str | None]
    ) -> UnitWords | None:
        """The words of the unit `cell` of a row of `stat_var`, `None` where it has none. `name_of`
        gives the graph's name of a node, which only a unit that is not stored needs."""
        variable = bare_dcid(stat_var)
        found = self.stored.get((variable, served_unit_text(cell)))
        if found is None:
            return unit_words(
                cell,
                self.basis_of(f"{STAT_VAR_REF_PREFIX}{variable}"),
                name_of,
                quotient_prices=self.quotient_prices,
            )
        if found.label is None:
            return None
        ratio = isinstance(cell, ComposedUnit) and found.label == RATIO
        return UnitWords(found.label, sides=found.sides, ratio=ratio)


_A_LATER_NAME = "\0"
"""Stands for the name that the graph may give a node after the build."""

FROM_CELLS = VersionUnits()
"""The words that the cells alone tell, for rows of which nothing else is known."""


def built_units(
    cells: Iterable[tuple[str, UnitCell | None]],
    *,
    fields: Mapping[str, Mapping[str, str]],
    basis_of: Callable[[object], NativeBasis | None],
    quotient_prices: PriceBasis | None = None,
) -> VersionUnits:
    """The words that a build stores for the units `cells` of its rows, each with its `stat_var`.
    `fields` has the names of their nodes, and the rest is as `VersionUnits` has it. A unit whose
    words would be others if a node that has no name yet had one is left out, so that they change
    once the graph names it."""
    composed = VersionUnits(basis_of=basis_of, quotient_prices=quotient_prices)

    def name_of(ref: str) -> str | None:
        name = fields.get(ref, {}).get("label")
        return None if name == ref else name

    def once_named(ref: str) -> str | None:
        return name_of(ref) if fields.get(ref, {}).get("label") else _A_LATER_NAME

    stored: dict[tuple[str, str | None], UnitFacts] = {}
    for stat_var, cell in cells:
        words = composed.words(stat_var, cell, name_of)
        if words != composed.words(stat_var, cell, once_named):
            continue
        variable, unit = bare_dcid(stat_var), served_unit_text(cell)
        stored[variable, unit] = UnitFacts(
            stat_var=variable,
            unit=unit,
            label=None if words is None else words.label,
            sides=None if words is None else words.sides,
        )
    return VersionUnits(basis_of=basis_of, quotient_prices=quotient_prices, stored=stored)


def version_units(version: Version | None) -> VersionUnits:
    """The words for the units of the rows of `version`. Those of a version that stores none are
    composed from what its build knew of their money, and those of no version from their cells."""
    if version is None:
        return FROM_CELLS
    return VersionUnits(
        basis_of=version_price_basis(version),
        quotient_prices=quotient_prices(version),
        stored={
            (each.stat_var, each.unit): each for each in build_facts(version.facts).units or ()
        },
    )


__all__ = ["FROM_CELLS", "VersionUnits", "built_units", "version_units"]
