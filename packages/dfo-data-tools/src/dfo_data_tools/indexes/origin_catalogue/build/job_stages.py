from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal
from urllib.parse import urlsplit

from dfo_data_tools.datacommons.graph.errors import GraphReadError
from dfo_data_tools.indexes.origin_catalogue.build.job_identity import (
    COUNTRY_PREFIX,
    PROVENANCE_PROPERTIES,
    UN_PROBE_VARIABLE,
    ArcsByDcid,
    CatalogueGraph,
    Refusal,
    UnGraph,
    citation_facts,
    first,
    provenance_dataset,
    title,
)
from dfo_data_tools.indexes.origin_catalogue.serving.card_facts import (
    node_label,
    without_unresolved,
)
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import (
    BaseTables,
    CardFacts,
    DatasetRef,
    ProvenanceRow,
    SourceDocumentation,
    SourceRef,
)
from dfo_data_tools.indexes.origin_catalogue.tables.origins import DFO, UN_SYSTEM, DataCommons
from dfo_data_tools.indexes.origin_catalogue.tables.registry import (
    BaseSource,
    Registry,
    UnSupersededProvenance,
)
from dfo_data_tools.indexes.origin_catalogue.tables.schema import UnCarryForward
from dfo_data_tools.indexes.origin_catalogue.tables.successors import Successors, unheld_successors
from dfo_data_tools.indexes.origin_catalogue.tables.un_mirror import (
    EMPTY_UN_MIRROR,
    UnGroupCounts,
    UnMirror,
    build_un_mirror,
    un_root_group,
)

__all__ = [
    "UnReadError",
    "UnStage",
    "probe_un_blocked_places",
    "read_un_stage",
    "sources_without_variables",
    "successor_refusals",
    "un_registry_refusals",
]


def _hostname(url: str) -> str | None:
    try:
        return urlsplit(url).hostname or None
    except ValueError:
        return None


def provenance_row(
    provenance: str,
    arcs: Mapping[str, tuple[str, ...]] | None,
    *,
    origin: DataCommons,
    source: SourceRef,
    name: str,
    refusals: list[Refusal],
    segment: str | None = None,
    dataset: DatasetRef | None = None,
) -> ProvenanceRow | None:
    """`None`, with a refusal, without a URL hostname, since the domain filter matches facets by it."""
    url = first(arcs, "url")
    if url is None or _hostname(url) is None:
        refusals.append(
            Refusal(
                kind="provenance_without_url",
                subject=provenance,
                detail=(
                    f"admitted provenance {provenance} has no url arc"
                    if url is None
                    else f"admitted provenance {provenance} has url {url!r}, which has no hostname"
                ),
            )
        )
        return None
    return ProvenanceRow(
        id=provenance,
        data_commons=origin,
        source=source,
        name=name,
        url=url,
        segment=segment,
        dataset=dataset,
    )


def dfo_rows(
    registry: Registry,
    dfo_provenances: frozenset[str],
    *,
    arcs: ArcsByDcid,
    parents: ArcsByDcid,
    graph: CatalogueGraph,
    refusals: list[Refusal],
) -> dict[str, ProvenanceRow]:
    """A DFO provenance under a registered source with no stated exclusions is refused, since its
    overlap with that source was not reviewed.
    """
    entries: dict[str, BaseSource] = {entry.source: entry for entry in registry.base}
    sources = {p: first(arcs.get(p), "source") for p in sorted(dfo_provenances)}
    unregistered = sorted({s for s in sources.values() if s is not None and s not in entries})
    names = graph.node_arcs_many(unregistered, properties=("name",)) if unregistered else {}
    rows: dict[str, ProvenanceRow] = {}
    for provenance, source in sources.items():
        if source is None:
            refusals.append(
                Refusal(
                    kind="dfo_provenance_without_source",
                    subject=provenance,
                    detail=f"DFO provenance {provenance} has no source arc",
                )
            )
            continue
        entry = entries.get(source)
        if entry is not None and entry.exclusions is None:
            refusals.append(
                Refusal(
                    kind="dfo_provenance_under_unreviewed_source",
                    subject=provenance,
                    detail=(
                        f"DFO provenance {provenance} is under {source}, whose registry entry "
                        "states no exclusions"
                    ),
                )
            )
        label = (
            entry.label if entry is not None else node_label(names.get(source), source) or source
        )
        dataset = provenance_dataset(arcs.get(provenance), parents)
        row = provenance_row(
            provenance,
            arcs.get(provenance),
            origin=DFO,
            source=SourceRef(ref=source, label=label),
            name=title(provenance, arcs.get(provenance), dataset, parents),
            refusals=refusals,
            dataset=dataset,
        )
        if row is not None:
            rows[provenance] = row
    return rows


def sources_without_variables(
    by_source: Mapping[str, tuple[str, ...]], base: BaseTables
) -> list[Refusal]:
    holding = {pid for entry in base.base_variables.values() for pid in entry.provenances}
    return [
        Refusal(
            kind="base_source_without_variables",
            subject=source,
            detail=(
                f"{source} has {len(provenances)} admitted provenance(s) and none holds an "
                "admitted variable"
            ),
        )
        for source, provenances in by_source.items()
        if holding.isdisjoint(provenances)
    ]


@dataclass(frozen=True, slots=True)
class UnStage:
    """`carried_forward` is set when everything comes from an earlier build. `incomplete` is set
    when an incomplete enumeration sits beside a registry fault, so each is a refusal.
    """

    rows: Mapping[str, ProvenanceRow]
    dataset_facts: Mapping[str, CardFacts]
    source_documentation: Mapping[str, SourceDocumentation]
    blocked_places: frozenset[str]
    mirror: UnMirror = EMPTY_UN_MIRROR
    mirror_source: Literal["enumerated", "copied", "carried"] = "enumerated"
    carried_forward: UnCarryForward | None = None
    incomplete: bool = False


class UnReadError(Exception):
    """A UN read failed or its enumeration is incomplete, so the stage has no result."""


def read_un_stage(
    registry: Registry,
    *,
    un_graph: UnGraph,
    un_group_counts: UnGroupCounts,
    scan_places: Sequence[str],
    refusals: list[Refusal],
    published_mirror: Callable[[], UnMirror | None] | None = None,
    deadline: float | None = None,
) -> UnStage:
    """Reads the UN rows, blocked places and tables.

    A registry fault is a refusal, and beside one every other fault is too, so one run names them
    all. Raises `UnReadError` when a read fails, `deadline` passes, or every fault is an incomplete
    enumeration.
    """
    try:
        found: list[Refusal] = []
        rows, dataset_facts, source_documentation = un_provenance_rows(
            registry, un_graph=un_graph, refusals=found
        )
        refusals.extend(found)
        if found:
            return UnStage(
                rows=rows,
                dataset_facts=dataset_facts,
                source_documentation=source_documentation,
                blocked_places=frozenset(),
            )
        blocked = probe_un_blocked_places(un_graph, scan_places)
        copied = published_mirror() if published_mirror is not None else None
        if copied is not None:
            return UnStage(
                rows=rows,
                dataset_facts=dataset_facts,
                source_documentation=source_documentation,
                blocked_places=blocked,
                mirror=copied,
                mirror_source="copied",
            )
        built = build_un_mirror(
            registry, graph=un_graph, group_counts=un_group_counts, deadline=deadline
        )
    except GraphReadError as exc:
        raise UnReadError(f"UN deployment read failed: {exc}") from exc
    if built.faults and all(fault.incomplete for fault in built.faults):
        faults = "; ".join(
            f"{fault.kind} at {fault.subject}: {fault.detail}" for fault in built.faults
        )
        raise UnReadError(f"UN enumeration incomplete: {faults}")
    refusals.extend(
        Refusal(kind=fault.kind, subject=fault.subject, detail=fault.detail)
        for fault in built.faults
    )
    return UnStage(
        rows=rows,
        dataset_facts=dataset_facts,
        source_documentation=source_documentation,
        blocked_places=blocked,
        mirror=built.mirror or EMPTY_UN_MIRROR,
        incomplete=any(fault.incomplete for fault in built.faults),
    )


def un_registry_refusals(
    registry: Registry, *, dfo_provenances: frozenset[str], un_rows: Mapping[str, ProvenanceRow]
) -> list[Refusal]:
    refusals = [
        Refusal(
            kind="un_exclusion_provenance_not_held",
            subject=exclusion.series,
            detail=(
                f"{agency.provenance} excludes {exclusion.series} as superseded by "
                f"{exclusion.dfo_provenance}, which DFO does not hold"
            ),
        )
        for agency in registry.un_system
        for exclusion in agency.exclusions
        if exclusion.dfo_provenance not in dfo_provenances
    ]
    refusals.extend(
        Refusal(
            kind="un_successor_not_served",
            subject=exclusion.provenance,
            detail=(
                f"{entry.source} excludes {exclusion.provenance} as superseded by "
                f"{exclusion.successor}, which has no row in this build"
            ),
        )
        for entry in registry.base
        for exclusion in entry.exclusions or ()
        if isinstance(exclusion, UnSupersededProvenance) and exclusion.successor not in un_rows
    )
    return refusals


def successor_refusals(successors: Successors, mirror: UnMirror) -> list[Refusal]:
    """Also refuses a superseded variable whose code and constraint pairs two UN variables share."""
    return [
        *(
            Refusal(
                kind="un_successor_ambiguous",
                subject=variable,
                detail=(
                    f"{len(matched)} variables of the successor agency hold {variable}'s "
                    f"series code and constraint pairs: {list(matched)!r}"
                ),
            )
            for variable, matched in successors.ambiguous.items()
        ),
        *(
            Refusal(
                kind="un_successor_not_held",
                subject=variable,
                detail=(
                    f"{variable} has successor {successors.rows[variable]}, which is not an "
                    "admitted variable of the build's UN tables"
                ),
            )
            for variable in unheld_successors(successors.rows, mirror)
        ),
    ]


def un_provenance_rows(
    registry: Registry, *, un_graph: CatalogueGraph, refusals: list[Refusal]
) -> tuple[dict[str, ProvenanceRow], dict[str, CardFacts], dict[str, SourceDocumentation]]:
    """Each agency is its entry, since the parent Dataset on the UN deployment is the Statistics
    Division for all. Facts are not read beside a refusal, so a failed read cannot hide it.
    """
    refused_before = len(refusals)
    groups = {agency.provenance: un_root_group(agency) for agency in registry.un_system}
    arcs = without_unresolved(
        un_graph.node_arcs_many([*groups, *groups.values()], properties=PROVENANCE_PROPERTIES)
    )
    rows: dict[str, ProvenanceRow] = {}
    for agency in registry.un_system:
        group = groups[agency.provenance]
        if arcs.get(group) is None:
            refusals.append(
                Refusal(
                    kind="un_agency_root_group_missing",
                    subject=agency.provenance,
                    detail=f"{agency.provenance}'s root group {group} is absent on the UN deployment",
                )
            )
        row = provenance_row(
            agency.provenance,
            arcs.get(agency.provenance),
            origin=UN_SYSTEM,
            source=SourceRef(ref=agency.provenance, label=agency.label),
            name=agency.label,
            refusals=refusals,
            segment=agency.segment,
        )
        if row is not None:
            rows[agency.provenance] = row
    if len(refusals) > refused_before:
        return rows, {}, {}
    return citation_facts(un_graph, rows, arcs, parents={})


def probe_un_blocked_places(un_graph: UnGraph, scan_places: Sequence[str]) -> frozenset[str]:
    """The scan-set countries the UN front door refuses in an observation GET.

    A refused place is read alone a second time and counts only if refused again, so a stray 403
    does not drop its UN data from a build.
    """
    countries = [place for place in scan_places if place.startswith(COUNTRY_PREFIX)]
    if not countries:
        return frozenset()
    un_graph.observation_facets_batch([UN_PROBE_VARIABLE], countries)
    found = un_graph.blocked_observation_entities() & frozenset(countries)
    if not found:
        return frozenset()
    un_graph.clear()
    for place in sorted(found):
        un_graph.observation_facets_batch([UN_PROBE_VARIABLE], [place])
    return un_graph.blocked_observation_entities() & found
