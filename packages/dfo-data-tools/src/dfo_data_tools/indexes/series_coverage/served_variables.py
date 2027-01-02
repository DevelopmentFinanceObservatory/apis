"""The statistical variables Search serves by origin group, and one row per `StatVar`, read from the
catalogue, coverage and code indexes in memory.

A group has the variables the catalogue lists under the origin and the coverage variables with an
observation on an admitted facet of it, less `withheld_variables`. A source-index entry with only
some members of a declared code index dataset is no Dataset ref, since the code index records
variables by dataset and not by member (`split_dataset`). Dataset rows must match what `GET
/v2/graph/node/members?relation=variable` lists.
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
ORIGIN_GROUPS: Final[tuple[OriginGroup, ...]] = ("dfo", "data_commons", "un")

GROUP_OF: Final[Mapping[OriginId, OriginGroup]] = {
    DFO.id: "dfo",
    BASE.id: "data_commons",
    UN_SYSTEM.id: "un",
}


@dataclass(frozen=True, slots=True)
class VariableRow:
    ref: str
    label: str | None
    origins: tuple[OriginGroup, ...]
    datasets: tuple[str, ...]
    sources: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class VariableRows:
    """`unlabelled` counts variables absent from memory, which only a graph read could name.
    `split_entries` maps each split entry to its declared dataset. `dataset_refs` has every ref a
    row can name, including ones with no served variable.
    """

    rows: tuple[VariableRow, ...]
    unlabelled: int
    split_entries: Mapping[str, str]
    dataset_refs: frozenset[str]


def served_variables(
    catalogue: CatalogueSnapshot, coverage: CoverageIndex
) -> dict[OriginGroup, frozenset[str]]:
    return _served(catalogue, _covered_provenances(catalogue, coverage))


# Bit `i` of a mask stands for `ORIGIN_GROUPS[i]`.
_ORIGIN_SUBSETS: Final[tuple[tuple[OriginGroup, ...], ...]] = tuple(
    tuple(group for bit, group in enumerate(ORIGIN_GROUPS) if mask >> bit & 1)
    for mask in range(1 << len(ORIGIN_GROUPS))
)


def split_dataset(index: CodeIndex, entry: str, provenances: Sequence[str]) -> str | None:
    """The declared dataset of which `entry` has some member provenances and not all, else `None`.
    The first such dataset in `provenances` order wins, and one with the entry's id never counts.
    """
    held = frozenset(provenances)
    for dataset in dict.fromkeys(index.dataset_of(provenance) for provenance in provenances):
        if dataset != entry and not held.issuperset(index.provenances_of(dataset)):
            return dataset
    return None


def provenance_ref(row: ProvenanceRow, index: CodeIndex, split_entries: Mapping[str, str]) -> str:
    entry = entry_ref(row)
    return entry if entry not in split_entries else index.dataset_of(row.id)


def variable_rows(
    *,
    catalogue: CatalogueSnapshot,
    coverage: CoverageIndex,
    index: CodeIndex,
    dataset_sources: Mapping[str, Iterable[str]],
) -> VariableRows:
    """One row per served `StatVar`. `index` is the code index of `coverage`'s release.

    Raises `ReleaseNotBound` with no release bound.
    """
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
    """The one entry with every member provenance where that entry is a ref, else the dataset's id."""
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
    """Variables with the same origin of refs share one frozenset."""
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
    """For refs that are no source-index entry: the sources every member provenance sits under."""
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
    return frozenset(
        ref(row)
        for provenance in provenances
        if catalogue.is_admitted(provenance)
        and (row := catalogue.provenance(provenance)) is not None
    )


def _declared_entry(catalogue: CatalogueSnapshot, members: Iterable[str]) -> frozenset[str]:
    """Empty where a member is unadmitted or members sit under several entries."""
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
