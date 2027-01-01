"""Reads `->*` arcs for the build's arc tables.

DFO arcs come from Spanner through BigQuery, base and schema arcs from our mixer. A variable Spanner
observes without declaring a node (`Count_Person`) reads its arcs from base. The resolver indexes
decide which other nodes the tables have, so every candidate `/v2/resolve` answers reads from them.
A subject admission refuses is left out of every table, or its arcs would reach the family
summaries. A base node that a batch read omits or empties is read again alone, since a batch can
drop one. Answers become rows as they land, so every answer is never in memory at once.
"""

from __future__ import annotations

import csv
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Protocol
from urllib.parse import urlsplit

import httpx

from dfo_data_tools.datacommons.graph.errors import GraphReadError
from dfo_data_tools.indexes.origin_catalogue.tables.arc_tables import (
    DENOMINATOR_PROPERTY,
    SCHEMA_CLOSED_PROPERTIES,
    ArcTables,
    ArcTablesBuilder,
    SpannerNode,
    WireArcs,
    spanner_wire_arcs,
)
from dfo_data_tools.indexes.origin_catalogue.tables.node_reads import (
    iter_node_arcs,
    iter_node_labels,
)
from dfo_data_tools.indexes.origin_catalogue.tables.origins import UN_ID_PREFIX
from dfo_data_tools.indexes.origin_catalogue.tables.schema import IndexPresence
from dfo_data_tools.indexes.origin_catalogue.tables.un_mirror import UnArc
from dfo_data_tools.platform.publication.jobs import BigQueryReader

DFO_VARIABLE_TYPE: Final[str] = "StatisticalVariable"
ROLE_LIST_PROPERTY: Final[str] = "observationProperties"
SUBJECT_ROLE_PROPERTY: Final[str] = "observationAbout"
_TARGET_PROPERTIES: Final[tuple[str, ...]] = ("name", "typeOf")
_TYPE_NODES_PER_REQUEST: Final[int] = 500
_BASE_INDEX_DCID_COLUMN: Final[str] = "dcid"


class ArcGraph(Protocol):
    def post(self, path: str, payload: dict, *, deadline: float | None = None) -> dict: ...

    def node_arcs_many(
        self,
        dcids: Sequence[str],
        *,
        properties: Sequence[str],
        individual_probe_budget: int | None = None,
        deadline: float | None = None,
    ) -> dict[str, dict[str, tuple[str, ...]] | None]: ...


def dfo_edges_sql(connection: str) -> str:
    """Every distinct `Edge` row of a DFO variable with its target's `Node` row, null where none.
    BigQuery does the join and dedupe, since Spanner refuses `DISTINCT`, `LIMIT`, `ORDER BY` or a
    join in a root-partitionable `EXTERNAL_QUERY`.
    """
    declared = (
        "SELECT e.subject_id, e.predicate, e.object_id FROM Edge AS e "
        "WHERE EXISTS (SELECT 1 FROM Edge AS t WHERE t.subject_id = e.subject_id "
        f"AND t.predicate = 'typeOf' AND t.object_id = '{DFO_VARIABLE_TYPE}')"
    )
    return (
        "WITH variable_edges AS (\n"
        "  SELECT DISTINCT subject_id, predicate, object_id\n"
        f'  FROM EXTERNAL_QUERY("{connection}", "{declared}")\n'
        ")\n"
        "SELECT e.subject_id, e.predicate, e.object_id, "
        "n.subject_id AS node_id, n.value, n.name, n.types\n"
        "FROM variable_edges AS e\n"
        f'LEFT JOIN EXTERNAL_QUERY("{connection}", '
        '"SELECT subject_id, value, name, types FROM Node") AS n\n'
        "ON n.subject_id = e.object_id"
    )


@dataclass(frozen=True, slots=True)
class DfoArcs:
    """`without_node` variables have their node, and arcs, in base Data Commons."""

    variables: frozenset[str]
    without_node: frozenset[str]
    base_targets: frozenset[str]


def read_dfo_arcs(
    bq: BigQueryReader,
    *,
    connection: str,
    observed: Iterable[str],
    graph: ArcGraph,
    into: ArcTablesBuilder,
) -> DfoArcs:
    """Writes each observed DFO variable's arcs to `into`'s `dfo` table. Raises `ArcTablesError` for
    a target that is no entity, literal or base node.

    BigQuery streams rows unordered, so targets are sorted by `object_id` as the mixer gives them:
    roles from `observationProperties` must order the same from tables and live reads.
    """
    observed_set = frozenset(observed)
    string = into.string
    edges: dict[str, dict[str, list[str]]] = {}
    nodes: dict[str, SpannerNode] = {}
    for row in bq.stream(dfo_edges_sql(connection)):
        subject = str(row["subject_id"])
        if subject not in observed_set:
            continue
        object_id = string(str(row["object_id"]))
        edges.setdefault(string(subject), {}).setdefault(string(str(row["predicate"])), []).append(
            object_id
        )
        if row["node_id"] is not None and object_id not in nodes:
            nodes[object_id] = SpannerNode(
                value=_text(row["value"]),
                name=_text(row["name"]),
                types=tuple(string(str(kind)) for kind in row["types"] or ()),
            )
    named = {
        object_id
        for properties in edges.values()
        for objects in properties.values()
        for object_id in objects
    }
    unrowed = sorted(named - nodes.keys())
    if unrowed:
        read = graph.node_arcs_many(unrowed, properties=_TARGET_PROPERTIES)
        for dcid in unrowed:
            arcs = read.get(dcid) or {}
            types = tuple(arcs.get("typeOf", ()))
            # A node with no types is answered by its dcid alone, as `->*` answers it.
            if types:
                nodes[dcid] = SpannerNode(value=dcid, name=_first(arcs.get("name")), types=types)
    variables = frozenset(edges)
    while edges:
        variable, properties = edges.popitem()
        into.add("dfo", variable, spanner_wire_arcs(properties, nodes))
    return DfoArcs(
        variables=variables,
        without_node=observed_set - variables,
        base_targets=frozenset(unrowed),
    )


def _text(value: object) -> str | None:
    return str(value) if value else None


def _first(values: Iterable[str] | None) -> str | None:
    return next((value for value in values or () if value), None)


def _targets(arcs: WireArcs | None, properties: Iterable[str]) -> Iterable[str]:
    for property in properties:
        for target in ((arcs or {}).get(property) or {}).get("nodes") or ():
            if dcid := target.get("dcid"):
                yield dcid


def schema_closure(
    variables: Iterable[Iterable[UnArc]],
    *,
    held: Iterable[str],
    read: Callable[[Sequence[str]], Mapping[str, WireArcs]],
) -> dict[str, WireArcs]:
    """The `->*` arcs of the schema nodes the tables need, following denominators, role ranges and
    `SCHEMA_CLOSED_PROPERTIES` until none is new.
    """
    held = set(held)
    seeds = {SUBJECT_ROLE_PROPERTY}
    for rows in variables:
        seeds.update(
            arc.dcid
            for arc in rows
            if arc.dcid is not None and arc.property in (DENOMINATOR_PROPERTY, ROLE_LIST_PROPERTY)
        )
    schema: dict[str, WireArcs] = {}
    frontier = sorted(seeds - held)
    while frontier:
        found = read(frontier)
        schema.update({node: found.get(node) or {} for node in frontier})
        frontier = sorted(
            {
                dcid
                for node in frontier
                for dcid in _targets(
                    schema[node], (DENOMINATOR_PROPERTY, *SCHEMA_CLOSED_PROPERTIES)
                )
            }
            - held
            - schema.keys()
        )
    return schema


def index_subjects_sql(connection: str) -> str:
    """Spanner answers `has_edges` by key, so no `Edge` row is exported, and BigQuery aggregates."""
    inner = (
        "SELECT n.subject_id, EXISTS (SELECT 1 FROM Edge AS e WHERE e.subject_id = n.subject_id) "
        "AS has_edges FROM NodeEmbedding AS n"
    )
    return f'SELECT DISTINCT subject_id, has_edges\nFROM EXTERNAL_QUERY("{connection}", "{inner}")'


@dataclass(frozen=True, slots=True)
class IndexSubjects:
    """`unedged` subjects have no `Edge` row, left behind by an import that dropped them."""

    subjects: frozenset[str]
    unedged: frozenset[str]


def read_index_subjects(bq: BigQueryReader, *, connection: str) -> IndexSubjects:
    subjects: set[str] = set()
    unedged: set[str] = set()
    for row in bq.stream(index_subjects_sql(connection)):
        subject = str(row["subject_id"])
        subjects.add(subject)
        if not row["has_edges"]:
            unedged.add(subject)
    return IndexSubjects(subjects=frozenset(subjects), unedged=frozenset(unedged))


def iter_base_index(uri: str) -> Iterator[str]:
    """The dcids the base embeddings index names, which base `/v2/resolve` answers from. Read a line
    at a time. Raises `GraphReadError` when the HTTP read fails.
    """
    if urlsplit(uri).scheme == "file":
        with Path(urlsplit(uri).path).open(newline="") as lines:
            yield from _index_dcids(lines)
        return
    try:
        with httpx.stream("GET", uri, timeout=120.0, follow_redirects=True) as response:
            response.raise_for_status()
            yield from _index_dcids(response.iter_lines())
    except httpx.HTTPError as exc:
        raise GraphReadError(f"base resolver index read {uri!r} failed: {exc}") from exc


def _index_dcids(lines: Iterable[str]) -> Iterator[str]:
    rows = csv.reader(lines)
    header = next(rows, None)
    if header is None or _BASE_INDEX_DCID_COLUMN not in header:
        raise GraphReadError(f"the base resolver index has no {_BASE_INDEX_DCID_COLUMN!r} column")
    column = header.index(_BASE_INDEX_DCID_COLUMN)
    for row in rows:
        for dcid in row[column].split(","):
            if dcid := dcid.strip():
                yield dcid


def resolver_base_variables(
    index: Iterable[str],
    *,
    topics: Mapping[str, Sequence[str]],
) -> frozenset[str]:
    """A topic is replaced by its leaves, and UN dcids are left out since the UN tables answer them."""
    found: set[str] = set()
    for dcid in index:
        found.update(topics.get(dcid, (dcid,)))
    return frozenset(dcid for dcid in found if not dcid.startswith(UN_ID_PREFIX))


@dataclass(frozen=True, slots=True)
class ResolverIndex:
    ours: frozenset[str]
    base: frozenset[str]
    unedged: frozenset[str] = frozenset()


EMPTY_RESOLVER_INDEX: Final = ResolverIndex(ours=frozenset(), base=frozenset())


def held_by_mixer(
    graph: ArcGraph,
    nodes: Sequence[str],
    *,
    reread_empty: bool = True,
    deadline: float | None = None,
) -> frozenset[str]:
    """The `nodes` the mixer answers with a type, since every node has one. A batch can drop or
    empty a node, so those are read again alone (empty ones unless `reread_empty` is false).
    Raises `GraphReadError`.
    """
    return frozenset(
        node
        for node, arcs in iter_node_arcs(
            graph,
            nodes,
            deadline=deadline,
            arc="->[typeOf]",
            per_request=_TYPE_NODES_PER_REQUEST,
            reread_empty=reread_empty,
        )
        if arcs.get("typeOf", {}).get("nodes")
    )


@dataclass(frozen=True, slots=True)
class CatalogueArcs:
    """`index_absent` are subjects of our index recorded empty."""

    tables: ArcTables
    dfo: DfoArcs
    base_read: int
    base_carried: int
    labels_read: int
    index_absent: int
    index_held_by_mixer: int
    index_base: int
    index_presence: IndexPresence


def read_catalogue_arcs(
    bq: BigQueryReader,
    *,
    connection: str,
    observed: Iterable[str],
    base_variables: Iterable[str],
    resolver_index: ResolverIndex,
    carried_base: Mapping[str, tuple[UnArc, ...]],
    carried_absent: frozenset[str] = frozenset(),
    withheld: frozenset[str] = frozenset(),
    graph: ArcGraph,
    deadline: float | None = None,
) -> CatalogueArcs:
    """The arc tables of the observed, base and resolver-index nodes and their schema closure.

    `carried_base` rows are reused and `carried_absent` subjects stay absent without a read. Labels
    are read afresh. A `withheld` subject outside `observed` is in no table. `deadline` is an
    absolute `time.monotonic()` bound. Raises `GraphReadError` and `ArcTablesError`.
    """
    builder = ArcTablesBuilder()
    dfo = read_dfo_arcs(bq, connection=connection, observed=observed, graph=graph, into=builder)
    # A DFO variable with no Spanner node is the base node.
    base_variables = set(base_variables) | dfo.without_node
    # Admission refuses a withheld variable DFO has no observations of.
    refused = withheld - dfo.variables - dfo.without_node
    unlisted = sorted(resolver_index.ours - refused - dfo.variables - base_variables)
    unknown = [subject for subject in unlisted if subject not in carried_absent]
    # Spanner having no `Edge` row agrees with a batch answering it untyped, so no reread.
    mixer_held = held_by_mixer(
        graph,
        [subject for subject in unknown if subject not in resolver_index.unedged],
        deadline=deadline,
    ) | held_by_mixer(
        graph,
        [subject for subject in unknown if subject in resolver_index.unedged],
        reread_empty=False,
        deadline=deadline,
    )
    absent = [subject for subject in unlisted if subject not in mixer_held]
    for subject in absent:
        builder.add("dfo", subject, None)
    index_base = (
        ((resolver_index.base - refused) | mixer_held)
        - base_variables
        - dfo.variables
        - set(absent)
    )
    listed = sorted((base_variables | index_base) - dfo.variables)
    carried = [variable for variable in listed if variable in carried_base]
    for variable in carried:
        builder.add_rows("base", variable, carried_base[variable])
    fresh = [variable for variable in listed if variable not in carried_base]
    for variable, arcs in iter_node_arcs(graph, fresh, deadline=deadline):
        builder.add("base", variable, arcs)
    schema = schema_closure(
        [*builder.table("dfo").values(), *builder.table("base").values()],
        held=[*dfo.variables, *absent, *listed],
        read=lambda nodes: dict(iter_node_arcs(graph, nodes, deadline=deadline)),
    )
    for node, arcs in schema.items():
        builder.add("schema", node, arcs)
    targets = builder.targets()
    labels = dict(iter_node_labels(graph, targets, deadline=deadline))
    return CatalogueArcs(
        tables=builder.build(labels=labels),
        dfo=dfo,
        base_read=len(fresh),
        base_carried=len(carried),
        labels_read=len(targets),
        index_absent=len(absent),
        index_held_by_mixer=len(mixer_held),
        index_base=len(index_base),
        index_presence=IndexPresence(carried=len(unlisted) - len(unknown), read=len(unknown)),
    )


__all__ = [
    "DFO_VARIABLE_TYPE",
    "EMPTY_RESOLVER_INDEX",
    "ROLE_LIST_PROPERTY",
    "SUBJECT_ROLE_PROPERTY",
    "ArcGraph",
    "CatalogueArcs",
    "DfoArcs",
    "IndexSubjects",
    "ResolverIndex",
    "dfo_edges_sql",
    "held_by_mixer",
    "index_subjects_sql",
    "iter_base_index",
    "read_catalogue_arcs",
    "read_dfo_arcs",
    "read_index_subjects",
    "resolver_base_variables",
    "schema_closure",
]
