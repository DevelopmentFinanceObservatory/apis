"""The statistical variables Search serves, by origin group, and one row per `StatVar` with its label, origins,
datasets and sources, read from the origin catalogue, the coverage index and the code index in memory.

`served_variables` is the set `dfo_apis.search.service.catalogue.counts.catalogue_counts` counts as
`indicators`. Each origin group has the variables the catalogue lists under that origin and
the coverage variables with a row, one with an observation, on a facet of an admitted provenance
of that origin, less the catalogue's `withheld_variables`:

- `dfo`: `CatalogueTables.dfo_variables`, and the coverage variables on a DFO facet;
- `data_commons`: the keys of `CatalogueTables.base_variables`, and the coverage variables on
  a base facet.
- `un`: the variables of the UN tables (`UnMirror.variables`), none with the UN origin off, and
  the coverage variables on a UN facet.

A coverage facet with no provenance, or one the catalogue does not admit, adds to no group. A
`StatVar` in two groups is one `StatVar` of the union.

`variable_rows` gives one `VariableRow` per `StatVar` of the union, sorted by dcid. `origins`
names the groups that include it, in `ORIGIN_GROUPS` order. `datasets` names, sorted and once each,
the Dataset refs that have it. A provenance's ref is its source-index entry
(`dfo_data_tools.indexes.origin_catalogue.serving.catalogue.entry_ref`, its parent Dataset, else the provenance), unless that entry
has some member provenances of a declared code index dataset and not all of them
(`split_dataset`). Such an entry is no Dataset ref, since the code index records variables by
dataset and not by member, and `GET /api/graph/node/{dcid}/members?relation=variables` refuses
it naming the declared dataset. A provenance under it takes the declared dataset it is a member
of (`CodeIndex.dataset_of`), or itself. `VariableRows.split_entries` maps each such entry to its
declared dataset. `VariableRows.dataset_refs` has every Dataset ref a row can name, whether or
not a served variable names it. The refs with a variable come from:

- a base variable's admitted provenances (`BaseVariable.provenances`).
- a UN variable's agency: the admitted UN provenance rows whose `segment` is its id segment,
  as `Catalogue.variable_provenances` maps a UN variable no base table has.
- for a variable the code index lists under a dataset (`CodeIndex.variables_by_provenance`),
  the one entry with every member provenance of that dataset (`CodeIndex.provenances_of`)
  where that entry is a ref, or else the code index's dataset id itself. This is the map
  `GET /api/graph/node/{dcid}/members?relation=variables` reads, so each Dataset's rows are
  the code index variables that route lists for it.
- the admitted provenance of each coverage facet containing it, where its group serves it.

`sources` names, sorted and once each, the sources the caller lists any of those entries under
(`dataset_sources`), so a row identifies a source exactly when the source's entries and the row's
share one. A ref that is no source-index entry, a code index dataset id or a provenance under
a split entry, takes the sources every one of its member provenances is under. That is, for
each member the sources of the entry containing it, intersected across the members, and none if
any member is unadmitted or sits under no source. A row names only a source `dataset_sources`
names.

`label` is the `dfo_data_tools.datacommons.graph.wire.arcs.display_name` of the variable's `name` arcs, read from memory as
`dfo_apis.graph.schema.origin_usage` reads them: `UnVariable.arcs` for a UN variable, else
`Catalogue.held_arcs`, the bound graph release's arcs for a DFO variable in the release and the arc
tables' for a base variable. A variable absent from memory, such as a build's DFO variable
absent from the release or a coverage variable no table has, has a null label and counts in
`VariableRows.unlabelled`, since only a graph read could name it. A variable present in memory
without a name also has a null label and does not count there.

The rows share their `origins`, `datasets` and `sources` tuples: one tuple object per distinct
value, so the 207,678 rows of the dfo-dev build have a few hundred tuples, and a writer can
encode each distinct value once.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final, Literal, cast

import pyarrow as pa

from dfo_data_tools.datacommons.graph.wire.arcs import display_name
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import (
    CatalogueSnapshot,
    ProvenanceRow,
    entry_ref,
)
from dfo_data_tools.indexes.origin_catalogue.tables.origins import (
    BASE,
    DFO,
    UN_ID_PREFIX,
    UN_SYSTEM,
    OriginId,
)
from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
from dfo_data_tools.indexes.series_coverage.schema import FACET_COLUMN, VARIABLE_COLUMN

type OriginGroup = Literal["dfo", "data_commons", "un"]
"""One origin's group of served StatVars, as `dfo_apis.search.service.catalogue.artifact.OriginCounts` names it."""

ORIGIN_GROUPS: Final[tuple[OriginGroup, ...]] = ("dfo", "data_commons", "un")

GROUP_OF: Final[Mapping[OriginId, OriginGroup]] = {
    DFO.id: "dfo",
    BASE.id: "data_commons",
    UN_SYSTEM.id: "un",
}
"""The group of each origin."""


@dataclass(frozen=True, slots=True)
class VariableRow:
    """One served `StatVar`: its dcid, its label (`None` where memory has no name), the groups
    serving it, the source-index entries containing it and the sources listing those entries."""

    ref: str
    label: str | None
    origins: tuple[OriginGroup, ...]
    datasets: tuple[str, ...]
    sources: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class VariableRows:
    """Every served `StatVar`'s row, sorted by `ref`. `unlabelled` counts the rows whose variable
    no in-memory table has, so only a graph read could give them a label. `split_entries`
    maps each source-index entry that is no Dataset ref (`split_dataset`) to the declared
    dataset it has some members of and not all. `dataset_refs` has every Dataset ref a row
    can name, built apart from the rows: each admitted provenance's ref (`provenance_ref`) and
    each ref of a dataset the code index lists variables under, so it has a ref whose
    variables Search serves none of."""

    rows: tuple[VariableRow, ...]
    unlabelled: int
    split_entries: Mapping[str, str]
    dataset_refs: frozenset[str]


def served_variables(
    catalogue: CatalogueSnapshot, coverage: CoverageIndex
) -> dict[OriginGroup, frozenset[str]]:
    """The statistical variables Search serves from `catalogue` and `coverage`, by origin group. Their
    union is the catalogue's `indicators`."""
    return _served(catalogue, _covered_provenances(catalogue, coverage))


# Each subset of `ORIGIN_GROUPS` by bit mask, bit `i` standing for `ORIGIN_GROUPS[i]`.
_ORIGIN_SUBSETS: Final[tuple[tuple[OriginGroup, ...], ...]] = tuple(
    tuple(group for bit, group in enumerate(ORIGIN_GROUPS) if mask >> bit & 1)
    for mask in range(1 << len(ORIGIN_GROUPS))
)


def split_dataset(index: CodeIndex, entry: str, provenances: Sequence[str]) -> str | None:
    """The declared dataset whose member provenances (`CodeIndex.provenances_of`) the
    source-index entry `entry` has some of and not all, with `provenances` listing the entry's members.
    Each provenance reads as the dataset it is a member of (`CodeIndex.dataset_of`), the first
    such dataset in `provenances` order answers, and a dataset with the entry's id never
    does. `None` where the entry has every member of each dataset it has one of. The code
    index records which variables a dataset has and not which member has each, so such an
    entry is no Dataset ref and its variables are listed under the declared dataset."""
    held = frozenset(provenances)
    for dataset in dict.fromkeys(index.dataset_of(provenance) for provenance in provenances):
        if dataset != entry and not held.issuperset(index.provenances_of(dataset)):
            return dataset
    return None


def provenance_ref(row: ProvenanceRow, index: CodeIndex, split_entries: Mapping[str, str]) -> str:
    """The Dataset ref of the provenance `row`: its source-index entry, unless `split_entries`
    names the entry, and then the declared dataset it is a member of, or itself."""
    entry = entry_ref(row)
    return entry if entry not in split_entries else index.dataset_of(row.id)


def variable_rows(
    *,
    catalogue: CatalogueSnapshot,
    coverage: CoverageIndex,
    index: CodeIndex,
    dataset_sources: Mapping[str, Iterable[str]],
) -> VariableRows:
    """One row per `StatVar` `served_variables` serves, sorted by dcid, with its label, origins,
    datasets and sources. `index` is the code index of the release `coverage` comes from.
    `dataset_sources` maps a source-index entry to the sources listing it. An entry it does not
    map does not add any source. Reads the bound graph release (`Catalogue.held_arcs`), and raises
    `dfo_data_tools.indexes.binding.release.ReleaseNotBound` with none bound."""
    covered = _covered_provenances(catalogue, coverage)
    served = _served(catalogue, covered)
    split = _split_entries(catalogue, index)
    code_index_refs = _code_index_refs(catalogue, index, split)
    datasets = _variable_datasets(catalogue, index, split, code_index_refs, covered, served)
    dataset_refs = frozenset(
        {provenance_ref(row, index, split) for row in catalogue.provenance_rows()}.union(
            *code_index_refs.values()
        )
    )

    dfo, data_commons, un = (served[group] for group in ORIGIN_GROUPS)
    un_variables = catalogue.un.mirror.variables if catalogue.un_system_enabled else {}
    held_arcs = catalogue.held_arcs
    # One sorted tuple, and one tuple of its sources, per distinct set of entries.
    entries_of: dict[frozenset[str], tuple[str, ...]] = {frozenset(): ()}
    sources_of: dict[tuple[str, ...], tuple[str, ...]] = {(): ()}
    no_entries: frozenset[str] = frozenset()
    entries = {entry_ref(row) for row in catalogue.provenance_rows()} - split.keys()
    named = set[str]().union(*set(datasets.values()))
    declared = _declared_sources(catalogue, index, named - entries, dataset_sources)
    rows: list[VariableRow] = []
    unlabelled = 0
    for dcid in sorted(dfo | data_commons | un):
        un_variable = un_variables.get(dcid)
        arcs = un_variable.arcs if un_variable is not None else held_arcs(dcid)
        if arcs is None:
            unlabelled += 1
            label = None
        else:
            label = display_name(
                [arc.value for arc in arcs if arc.property == "name" and arc.value], dcid
            )
        found = datasets.get(dcid, no_entries)
        entries = entries_of.get(found)
        if entries is None:
            entries = entries_of[found] = tuple(sorted(found))
        sources = sources_of.get(entries)
        if sources is None:
            sources = sources_of[entries] = tuple(
                sorted(
                    {
                        source
                        for entry in entries
                        for source in (*dataset_sources.get(entry, ()), *declared.get(entry, ()))
                    }
                )
            )
        rows.append(
            VariableRow(
                ref=dcid,
                label=label,
                origins=_ORIGIN_SUBSETS[
                    (dcid in dfo) | (dcid in data_commons) << 1 | (dcid in un) << 2
                ],
                datasets=entries,
                sources=sources,
            )
        )
    return VariableRows(
        rows=tuple(rows), unlabelled=unlabelled, split_entries=split, dataset_refs=dataset_refs
    )


def _split_entries(catalogue: CatalogueSnapshot, index: CodeIndex) -> dict[str, str]:
    """Each source-index entry with some members of a declared dataset and not all, mapped to
    that dataset (`split_dataset`), over the admitted provenance rows by entry."""
    provenances: dict[str, list[str]] = defaultdict(list)
    for row in catalogue.provenance_rows():
        provenances[entry_ref(row)].append(row.id)
    return {
        entry: declared
        for entry, ids in provenances.items()
        if (declared := split_dataset(index, entry, ids)) is not None
    }


def _code_index_refs(
    catalogue: CatalogueSnapshot, index: CodeIndex, split: Mapping[str, str]
) -> dict[str, frozenset[str]]:
    """The Dataset refs of each dataset the code index lists variables under
    (`CodeIndex.variables_by_provenance`): the one entry with every member provenance
    (`CodeIndex.provenances_of`) where that entry is a ref, else the dataset's id."""
    found: dict[str, frozenset[str]] = {}
    for dataset in index.variables_by_provenance:
        entry = _declared_entry(catalogue, index.provenances_of(dataset))
        found[dataset] = entry if entry and entry.isdisjoint(split) else frozenset((dataset,))
    return found


def _variable_datasets(
    catalogue: CatalogueSnapshot,
    index: CodeIndex,
    split: Mapping[str, str],
    code_index_refs: Mapping[str, frozenset[str]],
    covered: Mapping[str, Iterable[str]],
    served: Mapping[OriginGroup, frozenset[str]],
) -> dict[str, frozenset[str]]:
    """Each variable's Dataset refs. The variables of one base provenance tuple, one UN segment
    or one code index dataset share one frozenset, so a variable named once does not require another set."""
    found: dict[str, frozenset[str]] = {}

    def ref(row: ProvenanceRow) -> str:
        return provenance_ref(row, index, split)

    def hold(dcid: str, refs: frozenset[str]) -> None:
        held = found.get(dcid)
        if held is None:
            found[dcid] = refs
        elif not refs <= held:
            found[dcid] = held | refs

    by_provenances: dict[tuple[str, ...], frozenset[str]] = {}
    for dcid, variable in catalogue.tables.base_variables.items():
        refs = by_provenances.get(variable.provenances)
        if refs is None:
            refs = by_provenances[variable.provenances] = _refs(
                catalogue, variable.provenances, ref
            )
        hold(dcid, refs)
    for dcid, refs in _un_datasets(catalogue, ref).items():
        hold(dcid, refs)
    for dataset, dcids in index.variables_by_provenance.items():
        for dcid in dcids:
            hold(dcid, code_index_refs[dataset])
    provenances = catalogue.tables.provenances
    for dcid, held_by in covered.items():
        refs = frozenset(
            ref(row)
            for provenance in held_by
            if dcid in served[GROUP_OF[(row := provenances[provenance]).data_commons.id]]
        )
        if refs:
            hold(dcid, refs)
    return found


def _declared_sources(
    catalogue: CatalogueSnapshot,
    index: CodeIndex,
    refs: Iterable[str],
    dataset_sources: Mapping[str, Iterable[str]],
) -> dict[str, frozenset[str]]:
    """The sources of each of `refs`, the Dataset refs that are no source-index entry. They are
    the sources every member provenance (`CodeIndex.provenances_of`) sits under."""
    found: dict[str, frozenset[str]] = {}
    for dataset in refs:
        common: frozenset[str] | None = None
        for member in index.provenances_of(dataset):
            row = catalogue.provenance(member) if catalogue.is_admitted(member) else None
            held = frozenset(dataset_sources.get(entry_ref(row), ())) if row is not None else None
            common = (held or frozenset()) if common is None else common & (held or frozenset())
        if common:
            found[dataset] = common
    return found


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


def _refs(
    catalogue: CatalogueSnapshot,
    provenances: Iterable[str],
    ref: Callable[[ProvenanceRow], str],
) -> frozenset[str]:
    """The Dataset refs, by `ref`, of the admitted provenances among `provenances`."""
    return frozenset(
        ref(row)
        for provenance in provenances
        if catalogue.is_admitted(provenance)
        and (row := catalogue.provenance(provenance)) is not None
    )


def _declared_entry(catalogue: CatalogueSnapshot, members: Iterable[str]) -> frozenset[str]:
    """The one source-index entry that has every member provenance. It is none where a member
    is unadmitted or the members sit under more than one entry."""
    entries: set[str] = set()
    for member in members:
        row = catalogue.provenance(member) if catalogue.is_admitted(member) else None
        if row is None:
            return frozenset()
        entries.add(entry_ref(row))
    return frozenset(entries) if len(entries) == 1 else frozenset()


def _un_datasets(
    catalogue: CatalogueSnapshot, ref: Callable[[ProvenanceRow], str]
) -> dict[str, frozenset[str]]:
    """Each UN variable's Dataset refs, by `ref`, those of the admitted UN provenance rows of
    its id segment, built in one pass over the provenance rows."""
    if not catalogue.un_system_enabled:
        return {}
    rows_of: dict[str, list[str]] = defaultdict(list)
    for row in catalogue.tables.provenances.values():
        if row.segment is not None:
            rows_of[row.segment].append(row.id)
    by_segment = {segment: _refs(catalogue, ids, ref) for segment, ids in rows_of.items()}
    none: frozenset[str] = frozenset()
    return {
        dcid: by_segment.get(dcid.removeprefix(UN_ID_PREFIX).split("/", 1)[0], none)
        for dcid in catalogue.un.mirror.variables
    }


def _strings(column: pa.ChunkedArray) -> list[str]:
    return cast("list[str]", column.cast(pa.string()).to_pylist())


__all__ = [
    "GROUP_OF",
    "ORIGIN_GROUPS",
    "OriginGroup",
    "VariableRow",
    "VariableRows",
    "provenance_ref",
    "served_variables",
    "split_dataset",
    "variable_rows",
]
