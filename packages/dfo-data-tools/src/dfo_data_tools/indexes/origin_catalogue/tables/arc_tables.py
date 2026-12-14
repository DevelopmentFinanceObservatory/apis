"""The `->*` arcs of DFO variables, base variables and the schema nodes they name.

A build has three tables of arcs, each mapping a node to its arcs as shared
`UnArc` rows, the shape the UN tables use:

- `dfo`: every DFO variable the build lists in `dfo_variables` whose node
  is DFO's, and an empty entry for every other subject of our resolver index the
  graph has no node for.
- `base`: every base variable it lists in `base_variables`, every DFO
  variable whose node is base Data Commons', such as `Count_Person`, and
  every base node a resolver index names that admission can admit.
- `schema`: the nodes outside both lists that a stored node's arcs depend on:
  a `measurementDenominator` `StatVar` absent from both lists, each role property
  with its `rangeIncludes`, and each type they range over with its
  `subClassOf` chain.

A fourth table, `walk`, has the subjects of the member walk's largest base
families absent from all three, withheld variables included, with the
`measurementDenominator` statistical variables their arcs name
(`dfo_data_tools.indexes.origin_catalogue.build.walk_table`). It stays apart from the three: `ArcTables.arcs`
reads only them, so the family summaries, `Catalogue.held_arcs` and every
reader of a listed variable see the same tables with or without it.
`WalkPages` has the ordered first page of each of those families' reverse
reads.

A node with no arcs has an empty entry: the graph has no node for it, a
confirmed absence. A node none of the tables has is out of their scope and
reads from the graph.

Each node an arc names also has a label, the answer `GraphClient.node_label`
gives for it, read apart from its arcs. An arc includes the name the graph's
`->*` read gives the node, which is its first name, or its dcid when it has
none, and `node_label` gives its last name, or none. Search reads both.

`ArcTablesBuilder` builds the tables a node at a time from `->*` answers in
the shape `dfo_data_tools.datacommons.graph.client.GraphClient.node_arcs_batch` returns. `spanner_wire_target` turns the
target of a Spanner `Edge` row of DFO's graph into that shape.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final, Literal

from dfo_data_tools.indexes.origin_catalogue.tables.schema import WalkRequest
from dfo_data_tools.indexes.origin_catalogue.tables.un_mirror import UnArc
from dfo_data_tools.platform.publication.jobs import Ingestion

type WireArcs = Mapping[str, Mapping[str, Sequence[Mapping[str, Any]]]]
"""One node's `->*` arcs as `node_arcs_batch` returns them: each property's
`{"nodes": [...]}`, each target carrying `dcid` or `value`, and `name`,
`types` and `provenanceId` where the graph has them."""

DENOMINATOR_PROPERTY: Final[str] = "measurementDenominator"
"""A property whose every node target, on any held node, the tables hold,
so a denominator's arcs read locally."""

SCHEMA_CLOSED_PROPERTIES: Final[tuple[str, ...]] = ("rangeIncludes", "subClassOf")
"""Properties whose every node target, on a schema node, the tables hold, so
a role property's range and a type's superclasses read locally. Variables
are not held to them: 470 WHO base variables carry `rangeIncludes Number`."""


class ArcTablesError(ValueError):
    """Arc tables or the rows they are built from break an invariant.
    `subject` is the node at fault."""

    def __init__(self, message: str, *, subject: str) -> None:
        super().__init__(message)
        self.subject = subject


@dataclass(frozen=True, slots=True)
class ArcTables:
    """One build's arc tables: `dfo`, `base`, `schema` and `walk` each map a
    node to its arcs, ordered by property, one target per `dcid` or `value`
    within a property.

    `labels` maps each node some arc names to its label, `None` for a node
    with no name. `targets` maps each node an arc of `dfo`, `base` or
    `schema` names to one arc row naming it, which includes the node's name
    and types as the graph gave them on that arc: a row with a name where one
    exists, else the first. `walk_targets` does the same for the nodes only
    `walk` rows name, so a reader of `targets` sees the three tables alone.
    Both are derived on construction and counted in the tables' resident
    size.

    Construction refuses a node listed in two tables, a `DENOMINATOR_PROPERTY`
    target no table has, a `SCHEMA_CLOSED_PROPERTIES` target of a schema
    node no table has, and `labels` that leave out a node an arc names or
    label one no arc names. A `DENOMINATOR_PROPERTY` target of a `dfo`,
    `base` or `schema` node must appear in one of those three.
    """

    dfo: Mapping[str, tuple[UnArc, ...]]
    base: Mapping[str, tuple[UnArc, ...]]
    schema: Mapping[str, tuple[UnArc, ...]]
    labels: Mapping[str, str | None]
    walk: Mapping[str, tuple[UnArc, ...]] = field(default_factory=dict)
    targets: Mapping[str, UnArc] = field(init=False, compare=False, repr=False)
    walk_targets: Mapping[str, UnArc] = field(init=False, compare=False, repr=False)

    def __post_init__(self) -> None:
        for first, second in (
            (self.dfo, self.base),
            (self.dfo, self.schema),
            (self.dfo, self.walk),
            (self.base, self.schema),
            (self.base, self.walk),
            (self.schema, self.walk),
        ):
            if both := sorted(first.keys() & second.keys()):
                raise ArcTablesError(
                    f"{len(both)} node(s) are held by two arc tables, e.g. {both[:3]!r}",
                    subject=both[0],
                )
        variable_closed = (DENOMINATOR_PROPERTY,)
        schema_closed = (DENOMINATOR_PROPERTY, *SCHEMA_CLOSED_PROPERTIES)
        targets: dict[str, UnArc] = {}
        walk_targets: dict[str, UnArc] = {}
        for table, closed, walk in (
            (self.dfo, variable_closed, False),
            (self.base, variable_closed, False),
            (self.schema, schema_closed, False),
            (self.walk, variable_closed, True),
        ):
            named = walk_targets if walk else targets
            # Nodes share arc rows, so each row is checked once per table.
            seen: set[int] = set()
            for node, arcs in table.items():
                for arc in arcs:
                    if id(arc) in seen:
                        continue
                    seen.add(id(arc))
                    if arc.dcid is not None:
                        known = named.get(arc.dcid)
                        if known is None or (known.name is None and arc.name is not None):
                            named[arc.dcid] = arc
                    if (
                        arc.property in closed
                        and arc.dcid is not None
                        and self.arcs(arc.dcid) is None
                        and not (walk and arc.dcid in self.walk)
                    ):
                        raise ArcTablesError(
                            f"{node!r} has {arc.property} {arc.dcid!r}, which no arc table holds",
                            subject=node,
                        )
        for dcid in walk_targets.keys() & targets.keys():
            del walk_targets[dcid]
        named_keys = targets.keys() | walk_targets.keys()
        if self.labels.keys() != named_keys:
            unlabelled = sorted(named_keys - self.labels.keys())
            extra = sorted(self.labels.keys() - named_keys)
            raise ArcTablesError(
                f"{len(unlabelled)} arc target(s) have no label, e.g. {unlabelled[:3]!r}, and "
                f"{len(extra)} label(s) name no arc target, e.g. {extra[:3]!r}",
                subject=(unlabelled or extra)[0],
            )
        object.__setattr__(self, "targets", targets)
        object.__setattr__(self, "walk_targets", walk_targets)

    def arcs(self, dcid: str) -> tuple[UnArc, ...] | None:
        """The arcs for `dcid`, empty when a table records the node as absent. Return
        `None` when the node has no entry in `dfo`, `base` or `schema`. The `walk` table is read by
        `walk_arcs` alone."""
        for table in (self.dfo, self.base, self.schema):
            arcs = table.get(dcid)
            if arcs is not None:
                return arcs
        return None

    def walk_arcs(self, dcid: str) -> tuple[UnArc, ...] | None:
        """The arcs for `dcid` from `walk`, empty for an empty entry and `None`
        for a node without an entry."""
        return self.walk.get(dcid)


EMPTY_ARC_TABLES: Final = ArcTables(dfo={}, base={}, schema={}, labels={})
"""The arc tables of a build that holds none."""


type ArcTableName = Literal["dfo", "base", "schema", "walk"]
"""One of the four tables `ArcTables` holds."""


class ArcTablesBuilder:
    """Builds `ArcTables` a node at a time.

    Each node's `->*` answer becomes rows as it is added, with one string
    per distinct value and one `UnArc` per distinct row across the tables,
    so a build has the rows of the nodes added so far and drops each
    answer once it is added. `build` orders each table by node, so the
    tables are the same whatever order the nodes came in.
    """

    def __init__(self) -> None:
        self._strings: dict[str, str] = {}
        self._arcs: dict[UnArc, UnArc] = {}
        self._tables: dict[ArcTableName, dict[str, tuple[UnArc, ...]]] = {
            "dfo": {},
            "base": {},
            "schema": {},
            "walk": {},
        }

    def string(self, value: str) -> str:
        """`value`, shared with every equal string the tables have."""
        return self._strings.setdefault(value, value)

    def add(self, table: ArcTableName, node: str, arcs: WireArcs | None) -> None:
        """Has `node` in `table` with `arcs`, rows ordered by property. A
        target another provenance repeats is kept once, by its `dcid` or
        `value`, as `dfo_data_tools.datacommons.graph` keeps it. `None` or no arcs has the node
        empty, as `node_arcs_batch` answers a node the graph does not have."""
        arcs = arcs or {}
        rows: dict[UnArc, None] = {}
        for property in sorted(arcs):
            seen: set[str | None] = set()
            for target in arcs[property].get("nodes") or ():
                key = target.get("dcid") or target.get("value")
                if key not in seen:
                    seen.add(key)
                    rows[self._arc(property, target)] = None
        self._tables[table][self.string(node)] = tuple(rows)

    def add_rows(self, table: ArcTableName, node: str, rows: Iterable[UnArc]) -> None:
        """Has `node` in `table` with `rows`, rows from an earlier build,
        taken as they are and shared with equal rows."""
        self._tables[table][self.string(node)] = tuple(
            self._arcs.setdefault(arc, arc) for arc in rows
        )

    def remove(self, table: ArcTableName, node: str) -> None:
        """Lets go of `node` in `table`. Its rows stay shared with any other
        node with them."""
        del self._tables[table][node]

    def table(self, table: ArcTableName) -> Mapping[str, tuple[UnArc, ...]]:
        """The nodes `table` has so far, with their rows."""
        return self._tables[table]

    def targets(self) -> list[str]:
        """Every node named by the arcs stored so far, sorted."""
        return sorted(
            {
                arc.dcid
                for table in self._tables.values()
                for rows in table.values()
                for arc in rows
                if arc.dcid is not None
            }
        )

    def build(self, *, labels: Mapping[str, str | None]) -> ArcTables:
        """The tables, with `labels`, each node `targets` lists mapped to its
        `node_label` answer. Raises `ArcTablesError` for tables breaking
        `ArcTables`' invariants."""

        def ordered(name: ArcTableName) -> dict[str, tuple[UnArc, ...]]:
            table = self._tables[name]
            return {node: table[node] for node in sorted(table)}

        return ArcTables(
            dfo=ordered("dfo"),
            base=ordered("base"),
            schema=ordered("schema"),
            walk=ordered("walk"),
            labels={
                self.string(node): None if label is None else self.string(label)
                for node, label in sorted(labels.items())
            },
        )

    def _arc(self, property: str, target: Mapping[str, Any]) -> UnArc:
        dcid, value, name = target.get("dcid"), target.get("value"), target.get("name")
        arc = UnArc(
            property=self.string(property),
            dcid=self.string(dcid) if dcid else None,
            value=self.string(value) if value else None,
            name=self.string(name) if name else None,
            types=tuple(self.string(kind) for kind in target.get("types") or ()),
        )
        return self._arcs.setdefault(arc, arc)


# --- Walk pages --------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class WalkPage:
    """The first page of one walk request: its `subjects` in the graph's
    order, at most `cap` of them, and `truncated`, whether the read found
    more."""

    subjects: tuple[str, ...]
    truncated: bool
    cap: int


@dataclass(frozen=True, slots=True)
class WalkPages:
    """A build's walk pages, each walk request it stores mapped to its
    first page, and `ingestion`, the successful `IngestionHistory` row the
    build read, which the loader takes from the manifest; the pages list the
    DFO variables of that ingestion, so they answer for a graph release of
    the same ingestion alone."""

    pages: Mapping[WalkRequest, WalkPage] = field(default_factory=dict)
    ingestion: Ingestion | None = None

    def page(
        self, dcid: str, *, property: str, filters: Mapping[str, str] | None = None
    ) -> WalkPage | None:
        """The stored page of the walk request naming `dcid`, `property` and
        exactly `filters`, or `None` when the build stores none."""
        return self.pages.get(WalkRequest.of(dcid, property=property, filters=filters))


EMPTY_WALK_PAGES: Final = WalkPages()
"""The walk pages of a build that stores none."""


# --- Spanner -----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SpannerNode:
    """One Spanner `Node` row: `value`, `name` and `types`."""

    value: str | None
    name: str | None
    types: tuple[str, ...]


def spanner_wire_target(object_id: str, node: SpannerNode | None) -> dict[str, Any]:
    """The `->*` target an `Edge` row's `object_id` names, as the graph
    answers it.

    An entity's `Node` row has types and `value` equal to its id, and the
    target includes its `dcid`, `name` and `types`. A literal's row, with an
    id of the form `<prefix>:<hash>`, has no types and has the literal in
    `value`, and the target includes the `value`. A target with no `Node` row
    is a node of base Data Commons and includes its `dcid` alone. Raises
    `ArcTablesError` for a row that is neither."""
    if node is None:
        return {"dcid": object_id}
    if node.types and node.value == object_id:
        target: dict[str, Any] = {"dcid": object_id, "types": list(node.types)}
        if node.name:
            target["name"] = node.name
        return target
    if not node.types and node.value is not None and node.value != object_id:
        return {"value": node.value}
    raise ArcTablesError(
        f"Spanner node {object_id!r} is neither an entity (types, value equal to its id) nor a "
        f"literal (no types, another value): types {node.types!r}",
        subject=object_id,
    )


def spanner_wire_arcs(
    edges: Mapping[str, Iterable[str]], nodes: Mapping[str, SpannerNode]
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    """A DFO variable's `->*` answer from its `Edge` rows, `edges` mapping each predicate to
    its `object_id`s, and the `Node` rows of their targets, each target as
    `spanner_wire_target` gives it. Each property's targets are sorted by `object_id`, the
    order our mixer's `->*` read gives them, so the answer is the same whatever order the rows
    came in."""
    return {
        property: {
            "nodes": [
                spanner_wire_target(object_id, nodes.get(object_id))
                for object_id in sorted(objects)
            ]
        }
        for property, objects in edges.items()
    }


__all__ = [
    "DENOMINATOR_PROPERTY",
    "EMPTY_ARC_TABLES",
    "EMPTY_WALK_PAGES",
    "SCHEMA_CLOSED_PROPERTIES",
    "ArcTableName",
    "ArcTables",
    "ArcTablesBuilder",
    "ArcTablesError",
    "SpannerNode",
    "WalkPage",
    "WalkPages",
    "WireArcs",
    "spanner_wire_arcs",
    "spanner_wire_target",
]
