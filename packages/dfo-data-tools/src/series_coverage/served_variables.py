"""The StatVars Search serves, by origin group, and one row per StatVar with its label, origins
and datasets, read from the origin catalogue, the coverage index and the code index in memory.

`served_variables` is the set `search.catalogue.counts.catalogue_counts` counts as
`indicators`. Each origin group holds the variables the catalogue lists under that origin and
the coverage variables with a row, one with an observation, on a facet of an admitted provenance
of that origin, less the catalogue's `withheld_variables`:

- `dfo`: `CatalogueTables.dfo_variables`, and the coverage variables on a DFO facet;
- `data_commons`: the keys of `CatalogueTables.base_variables`, and the coverage variables on
  a base facet;
- `un`: the variables of the UN tables (`UnMirror.variables`), none with the UN origin off, and
  the coverage variables on a UN facet.

A coverage facet with no provenance, or one the catalogue does not admit, adds to no group. A
StatVar in two groups is one StatVar of the union.

`variable_rows` gives one `VariableRow` per StatVar of the union, sorted by dcid. `origins`
names the groups holding it, in `ORIGIN_GROUPS` order. `datasets` names, sorted and once each,
the source-index entries (`origin_catalogue.entry_ref`, a provenance's parent Dataset, else the
provenance) that hold it:

- a base variable's admitted provenances (`BaseVariable.provenances`);
- a UN variable's admitted provenance rows (`Catalogue.variable_provenances`), read once per
  agency id segment;
- for a variable the code index lists under a dataset (`CodeIndex.variables_by_provenance`),
  each member provenance of that dataset (`CodeIndex.provenances_of`) the catalogue holds, or
  the code index's dataset id itself where the catalogue holds none of them. This is the map
  `GET /api/graph/node/{dcid}/members?relation=variables` reads, so each Dataset's members
  appear among the rows naming it;
- the admitted provenance of each coverage facet holding it, where its group serves it.

`label` is the `dc_graph.display_name` of the variable's `name` arcs, read from memory as
`graph_api.origin_usage` reads them: `UnVariable.arcs` for a UN variable, else
`Catalogue.held_arcs`, the bound graph release's arcs for a DFO variable it holds and the arc
tables' for a base variable. A variable neither holds, such as a build's DFO variable the
release does not hold or a coverage variable no table holds, has a null label and counts in
`VariableRows.unlabelled`, since only a graph read could name it. A held variable with no name
has a null label and does not count there.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Final, Literal, cast

import pyarrow as pa

from code_index.query import CodeIndex
from dc_graph import display_name
from origin_catalogue.catalogue import CatalogueSnapshot, entry_ref
from origin_catalogue.origins import BASE, DFO, UN_ID_PREFIX, UN_SYSTEM, OriginId
from series_coverage.index import CoverageIndex
from series_coverage.schema import FACET_COLUMN, VARIABLE_COLUMN

type OriginGroup = Literal["dfo", "data_commons", "un"]
"""One origin's group of served StatVars, as `search.catalogue.artifact.OriginCounts` names it."""

ORIGIN_GROUPS: Final[tuple[OriginGroup, ...]] = ("dfo", "data_commons", "un")

GROUP_OF: Final[Mapping[OriginId, OriginGroup]] = {
    DFO.id: "dfo",
    BASE.id: "data_commons",
    UN_SYSTEM.id: "un",
}
"""The group of each origin."""


@dataclass(frozen=True, slots=True)
class VariableRow:
    """One served StatVar: its dcid, its label (`None` where memory holds no name), the groups
    serving it and the source-index entries holding it."""

    ref: str
    label: str | None
    origins: tuple[OriginGroup, ...]
    datasets: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class VariableRows:
    """Every served StatVar's row, sorted by `ref`. `unlabelled` counts the rows whose variable
    no in-memory table holds, so whose label only a graph read could give."""

    rows: tuple[VariableRow, ...]
    unlabelled: int


def served_variables(
    catalogue: CatalogueSnapshot, coverage: CoverageIndex
) -> dict[OriginGroup, frozenset[str]]:
    """The StatVars Search serves from `catalogue` and `coverage`, by origin group. Their
    union is the catalogue's `indicators`."""
    return _served(catalogue, _covered_provenances(catalogue, coverage))


def variable_rows(
    *, catalogue: CatalogueSnapshot, coverage: CoverageIndex, index: CodeIndex
) -> VariableRows:
    """One row per StatVar `served_variables` serves, sorted by dcid, with its label, origins
    and datasets. `index` is the code index of the release `coverage` comes from. Reads the
    bound graph release (`Catalogue.held_arcs`), and raises
    `graph_release.context.ReleaseNotBound` with none bound."""
    covered = _covered_provenances(catalogue, coverage)
    served = _served(catalogue, covered)
    datasets: dict[str, set[str]] = defaultdict(set)
    for dcid, variable in catalogue.tables.base_variables.items():
        datasets[dcid].update(_entries(catalogue, variable.provenances))
    for dcid, refs in _un_datasets(catalogue).items():
        datasets[dcid].update(refs)
    for dataset, dcids in index.variables_by_provenance.items():
        refs = _entries(catalogue, index.provenances_of(dataset)) or {dataset}
        for dcid in dcids:
            datasets[dcid].update(refs)
    tables = catalogue.tables
    for dcid, provenances in covered.items():
        for provenance in provenances:
            row = tables.provenances[provenance]
            if dcid in served[GROUP_OF[row.data_commons.id]]:
                datasets[dcid].add(entry_ref(row))

    rows: list[VariableRow] = []
    unlabelled = 0
    for dcid in sorted(set().union(*served.values())):
        un = catalogue.un_variable(dcid)
        arcs = un.arcs if un is not None else catalogue.held_arcs(dcid)
        if arcs is None:
            unlabelled += 1
        rows.append(
            VariableRow(
                ref=dcid,
                label=None
                if arcs is None
                else display_name(
                    (arc.value for arc in arcs if arc.property == "name" and arc.value), dcid
                ),
                origins=tuple(group for group in ORIGIN_GROUPS if dcid in served[group]),
                datasets=tuple(sorted(datasets.get(dcid, ()))),
            )
        )
    return VariableRows(rows=tuple(rows), unlabelled=unlabelled)


def _covered_provenances(
    catalogue: CatalogueSnapshot, coverage: CoverageIndex
) -> dict[str, set[str]]:
    """Each coverage variable with a row on a facet of an admitted provenance, mapped to those
    provenances, from one grouped pass over the index."""
    provenance_of = {
        facet_id: meta.provenance_id for facet_id, meta in coverage.facet_metadata.items()
    }
    covered: dict[str, set[str]] = defaultdict(set)
    by_variable_facet = coverage.grouped(by=("variable", "facet_id"))
    for variable, facet in zip(
        _strings(by_variable_facet[VARIABLE_COLUMN]),
        _strings(by_variable_facet[FACET_COLUMN]),
        strict=True,
    ):
        provenance = provenance_of.get(facet)
        if provenance is not None and catalogue.is_admitted(provenance):
            covered[variable].add(provenance)
    return covered


def _served(
    catalogue: CatalogueSnapshot, covered: Mapping[str, Iterable[str]]
) -> dict[OriginGroup, frozenset[str]]:
    tables = catalogue.tables
    by_group: dict[OriginGroup, set[str]] = {group: set() for group in ORIGIN_GROUPS}
    for variable, provenances in covered.items():
        if variable in tables.withheld_variables:
            continue
        for provenance in provenances:
            by_group[GROUP_OF[tables.provenances[provenance].data_commons.id]].add(variable)
    un_variables = catalogue.un.mirror.variables.keys() if catalogue.un_system_enabled else ()
    by_group["dfo"].update(tables.dfo_variables)
    by_group["data_commons"].update(tables.base_variables)
    by_group["un"].update(un_variables)
    return {group: frozenset(by_group[group]) for group in ORIGIN_GROUPS}


def _entries(catalogue: CatalogueSnapshot, provenances: Iterable[str]) -> set[str]:
    """The source-index entries of the admitted provenances among `provenances`."""
    return {
        entry_ref(row)
        for provenance in provenances
        if catalogue.is_admitted(provenance)
        and (row := catalogue.provenance(provenance)) is not None
    }


def _un_datasets(catalogue: CatalogueSnapshot) -> dict[str, set[str]]:
    """Each UN variable's entries. `variable_provenances` scans every provenance row and
    answers alike for every variable of one id segment, so it is read once per segment."""
    if not catalogue.un_system_enabled:
        return {}
    by_segment: dict[str, set[str]] = {}
    found: dict[str, set[str]] = {}
    for dcid in catalogue.un.mirror.variables:
        segment = dcid.removeprefix(UN_ID_PREFIX).split("/", 1)[0]
        refs = by_segment.get(segment)
        if refs is None:
            refs = by_segment[segment] = _entries(
                catalogue, (row.id for row in catalogue.variable_provenances(dcid))
            )
        found[dcid] = refs
    return found


def _strings(column: pa.ChunkedArray) -> list[str]:
    return cast("list[str]", column.cast(pa.string()).to_pylist())


__all__ = [
    "GROUP_OF",
    "ORIGIN_GROUPS",
    "OriginGroup",
    "VariableRow",
    "VariableRows",
    "served_variables",
    "variable_rows",
]
