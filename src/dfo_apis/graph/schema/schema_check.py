"""Check candidate StatisticalVariable definitions against the deployment's schema.

`plan_reads` decides with no read how many rows one check takes, and `check_rows` reads every id the
document lacks in one call. A row gets the same findings whichever rows are checked with it.

A finding never rests on a failed or partial read: a failed read fails the check, an incomplete
`subClassOf` chain is not judged against a domain, and an open range gives a warning. Range and
domain rules apply only to properties DFO declares.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, Literal

from dfo_apis.graph.reader import GraphNodeReader
from dfo_apis.graph.schema.dataset_usage import SHAPE_FIELDS
from dfo_apis.graph.schema.schema_models import (
    CHECK_MAX_BODY_BYTES,
    CHECK_MAX_FINDINGS,
    CHECK_MAX_READ_IDS,
    CHECK_MAX_ROWS,
    ConstraintValue,
    FindingCode,
    FindingField,
    SchemaCheckResponse,
    SchemaCheckRow,
    SchemaDocument,
    SchemaFinding,
)
from dfo_apis.graph.wire.routing import DCID_PATTERN
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import StatVarRow
from dfo_data_tools.indexes.code_index.views.constraint_values import (
    ConstraintValueFault,
    constraint_value_fault,
)
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import Catalogue
from dfo_data_tools.indexes.origin_catalogue.serving.graph_reads import is_un_dcid
from dfo_data_tools.platform.vocabulary.arc_markers import UNRESOLVED_NODE

_CLASS: Final[str] = "Class"
_PROPERTY: Final[str] = "Property"
_READ_PROPERTIES: Final[tuple[str, ...]] = ("typeOf", "name")
_DCID: Final[re.Pattern[str]] = re.compile(rf"{DCID_PATTERN}")
_CONSTRAINT: Final = "constraint_properties"
_OBSERVATION: Final = "observation_properties"


@dataclass(frozen=True)
class _Node:
    """Each `unresolved_*` marks a target of that arc the graph cannot resolve, which the field
    for the arc leaves out."""

    types: frozenset[str]
    parents: tuple[str, ...] = ()
    unresolved_type: bool = False
    unresolved_parent: bool = False
    unresolved_range: bool = False
    unresolved_domain: bool = False
    dfo: bool = False
    domain: tuple[str, ...] = ()
    range: tuple[str, ...] = ()


@dataclass(frozen=True)
class SchemaLookup:
    """The document's nodes as the check reads them, with what `schema_document.Schema` records of
    the build."""

    nodes: Mapping[str, _Node]
    absent: frozenset[str]
    closed_ranges: frozenset[str]

    @classmethod
    def of(
        cls,
        document: SchemaDocument,
        *,
        unresolved_types: Collection[str],
        unresolved_parents: Collection[str],
        unresolved_ranges: Collection[str],
        unresolved_domains: Collection[str],
        absent: Collection[str],
        closed_ranges: Collection[str],
    ) -> SchemaLookup:
        nodes = {
            node.ref: _Node(
                types=frozenset(node.types),
                parents=tuple(node.sub_class_of),
                unresolved_type=node.ref in unresolved_types,
                unresolved_parent=node.ref in unresolved_parents,
                unresolved_range=node.ref in unresolved_ranges,
                unresolved_domain=node.ref in unresolved_domains,
                dfo=node.declared_by == "dfo",
                domain=tuple(node.domain_includes),
                range=tuple(node.range_includes),
            )
            for node in document.nodes
        }
        return cls(
            nodes=MappingProxyType(nodes),
            absent=frozenset(absent),
            closed_ranges=frozenset(closed_ranges),
        )

    def ancestry(self, dcid: str) -> tuple[set[str], bool]:
        """`dcid` and its `subClassOf` ancestors in the document, and whether those are all of them:
        no parent is unresolved, and each parent outside the document is in `absent`."""
        seen: set[str] = set()
        complete = True
        stack = [dcid]
        while stack:
            current = stack.pop()
            if current in seen:
                continue
            seen.add(current)
            node = self.nodes[current]
            complete = complete and not node.unresolved_parent
            for parent in node.parents:
                if parent in self.nodes:
                    stack.append(parent)
                else:
                    complete = complete and parent in self.absent
        return seen, complete


@dataclass(frozen=True)
class _Unread:
    """Decides the cells no read can: an id outside dcid syntax, and a UN id on a deployment that
    does not serve the UN origin."""

    lookup: SchemaLookup
    un_served: bool

    def fault(self, dcid: str) -> FindingCode | None:
        if _DCID.fullmatch(dcid) is None:
            return "not_a_node"
        if not self.un_served and dcid not in self.lookup.nodes and is_un_dcid(dcid):
            return "origin_not_served"
        return None


@dataclass(frozen=True)
class ReadPlan:
    """How many rows from the first a check takes, and the ids it reads for them."""

    row_count: int
    ids: frozenset[str]


def plan_reads(
    rows: Sequence[SchemaCheckRow], *, lookup: SchemaLookup, un_served: bool
) -> ReadPlan:
    """Take rows from the first while the distinct ids they read stay within `CHECK_MAX_READ_IDS`.
    The first row is always taken."""
    unread = _Unread(lookup, un_served)
    ids: set[str] = set()
    for count, row in enumerate(rows):
        taken = ids | _row_reads(row, unread)
        if count and len(taken) > CHECK_MAX_READ_IDS:
            return ReadPlan(row_count=count, ids=frozenset(ids))
        ids = taken
    return ReadPlan(row_count=len(rows), ids=frozenset(ids))


def _row_reads(row: SchemaCheckRow, unread: _Unread) -> set[str]:
    named = [value for field in SHAPE_FIELDS if (value := getattr(row, field)) is not None]
    named.extend(row.observation_properties)
    for prop, value in row.constraint_properties.items():
        named.append(prop)
        if unread.fault(prop) is None and (read := _read_value(prop, value, unread)) is not None:
            named.append(read)
    return {
        dcid for dcid in named if dcid not in unread.lookup.nodes and unread.fault(dcid) is None
    }


class _Nodes:
    """The nodes the rows name, from the document or read once."""

    def __init__(self, lookup: SchemaLookup, *, reader: GraphNodeReader, deadline: float) -> None:
        self.lookup = lookup
        self._read: dict[str, _Node | None] = {}
        self._reader = reader
        self._deadline = deadline

    def read(self, dcids: Iterable[str]) -> None:
        """Each empty answer is confirmed alone."""
        unknown = sorted(set(dcids))
        if not unknown:
            return
        arcs = self._reader.node_arcs_many(
            unknown,
            properties=_READ_PROPERTIES,
            individual_probe_budget=None,
            deadline=self._deadline,
        )
        for dcid in unknown:
            self._read[dcid] = _held(arcs.get(dcid))

    def get(self, dcid: str) -> _Node | None:
        if (node := self.lookup.nodes.get(dcid)) is not None:
            return node
        return self._read[dcid]


def _resolved(arcs: Mapping[str, tuple[str, ...]], prop: str) -> tuple[str, ...]:
    return tuple(value for value in arcs[prop] if value != UNRESOLVED_NODE)


def _held(arcs: Mapping[str, tuple[str, ...]] | None) -> _Node | None:
    """`None` for a node with neither a type nor a name."""
    if arcs is None:
        return None
    types = frozenset(_resolved(arcs, "typeOf"))
    if not types and all(value == UNRESOLVED_NODE for value in arcs["name"]):
        return None
    return _Node(types=types, unresolved_type=UNRESOLVED_NODE in arcs["typeOf"])


@dataclass(frozen=True)
class CheckedRows:
    rows_checked: int
    findings: list[SchemaFinding]


def check_rows(
    rows: Sequence[SchemaCheckRow],
    *,
    reads: frozenset[str],
    lookup: SchemaLookup,
    reader: GraphNodeReader,
    code_index: CodeIndex,
    catalogue: Catalogue,
    un_served: bool,
    generation: str | None,
    deadline: float,
) -> CheckedRows:
    """Check `rows` from the first, stopping before the row that would take the response past
    `CHECK_MAX_FINDINGS` or `CHECK_MAX_BODY_BYTES`. The first row is always checked.

    Findings are in row order, then field order, with `definition_differs` last in each row. Raises
    `GraphReadError` when a read fails.
    """
    unread = _Unread(lookup, un_served)
    nodes = _Nodes(lookup, reader=reader, deadline=deadline)
    nodes.read(reads)

    findings: list[SchemaFinding] = []
    size = _envelope_bytes(generation)
    for index, row in enumerate(rows):
        found = _check_row(index, row, nodes, unread, catalogue)
        if row.dcid is not None and (served := code_index.statvar_by_dcid(row.dcid)) is not None:
            found.extend(_differences(index, row, served))
        found_size = sum(len(finding.model_dump_json().encode()) + 1 for finding in found)
        if index and (
            len(findings) + len(found) > CHECK_MAX_FINDINGS
            or size + found_size > CHECK_MAX_BODY_BYTES
        ):
            return CheckedRows(rows_checked=index, findings=findings)
        findings.extend(found)
        size += found_size
    return CheckedRows(rows_checked=len(rows), findings=findings)


def _envelope_bytes(generation: str | None) -> int:
    """The size of the response with no finding, at its widest `rows_checked`."""
    envelope = SchemaCheckResponse(generation=generation, rows_checked=CHECK_MAX_ROWS, findings=[])
    return len(envelope.model_dump_json().encode())


def _is_dcid(value: ConstraintValue) -> bool:
    return isinstance(value, str) and _DCID.fullmatch(value) is not None


def _read_value(prop: str, value: ConstraintValue, unread: _Unread) -> str | None:
    """`value` when a node decides it, `None` for a literal or a value under a document node that is
    no Property, which has a finding already."""
    if not isinstance(value, str) or not _is_dcid(value):
        return None
    nodes = unread.lookup.nodes
    if prop in nodes and not _is_property(nodes[prop]):
        return None
    return value


def _is_un_series(dcid: str, catalogue: Catalogue) -> bool:
    """A UN `StatVar`'s population type is its agency's `SERIES` node, which is no `Class`."""
    return is_un_dcid(dcid) and (
        bool(catalogue.un_series_members(dcid))
        or catalogue.un_excluded_series_name(dcid) is not None
    )


def _is_property(node: _Node | None) -> bool:
    return node is not None and _PROPERTY in node.types


def _ranged(node: _Node | None) -> bool:
    """Whether the range rule judges values under `node`."""
    return (
        node is not None
        and node.dfo
        and _is_property(node)
        and (bool(node.range) or node.unresolved_range)
    )


def _range_fault(value: _Node, prop: _Node, unread: _Unread) -> FindingCode | None:
    """In range when any type descends from a class of `prop.range`. Outside only when every type is
    known and every range class is closed, since an unlisted type could descend from an open one.

    A UN type is never known, because the build lists base ranges' descendants on the mixer alone.
    """
    lookup = unread.lookup
    unknown = value.unresolved_type
    for type_ in value.types:
        held = type_ in lookup.nodes
        if held and not lookup.ancestry(type_)[0].isdisjoint(prop.range):
            return None
        if is_un_dcid(type_) or (not held and unread.fault(type_) is not None):
            unknown = True
    closed = not prop.unresolved_range and lookup.closed_ranges.issuperset(prop.range)
    if not unknown and closed:
        return "value_outside_range"
    return "range_not_judged"


_NODE_FAULTS: Final[Mapping[ConstraintValueFault, FindingCode]] = MappingProxyType(
    {"not_held": "node_not_held", "untyped": "node_untyped", "provisional": "node_provisional"}
)


def _node_fault(node: _Node | None) -> FindingCode | None:
    fault = constraint_value_fault(None if node is None else node.types)
    return None if fault is None else _NODE_FAULTS[fault]


_WARNINGS: Final[frozenset[FindingCode]] = frozenset(
    {"range_not_judged", "property_outside_domain", "definition_differs"}
)


def _finding(
    index: int,
    field: FindingField,
    value: ConstraintValue | list[str],
    code: FindingCode,
    *,
    prop: str | None = None,
    subject: Literal["property", "value"] = "value",
    served: ConstraintValue | list[str] = None,
) -> SchemaFinding:
    return SchemaFinding(
        row=index,
        field=field,
        property=prop,
        subject=subject,
        value=value,
        served=served,
        code=code,
        severity="warning" if code in _WARNINGS else "error",
    )


def _check_row(
    index: int,
    row: SchemaCheckRow,
    nodes: _Nodes,
    unread: _Unread,
    catalogue: Catalogue,
) -> list[SchemaFinding]:
    findings: list[SchemaFinding] = []
    lookup = unread.lookup

    def find(
        field: FindingField,
        value: ConstraintValue,
        code: FindingCode,
        *,
        prop: str | None = None,
        subject: Literal["property", "value"] = "value",
    ) -> None:
        findings.append(_finding(index, field, value, code, prop=prop, subject=subject))

    if row.dcid is not None and _DCID.fullmatch(row.dcid) is None:
        find("dcid", row.dcid, "not_a_node")

    population: set[str] | None = None
    if row.population_type is not None:
        if fault := unread.fault(row.population_type):
            find("population_type", row.population_type, fault)
        elif (held := nodes.get(row.population_type)) is None:
            find("population_type", row.population_type, "node_not_held")
        elif _CLASS not in held.types and not _is_un_series(row.population_type, catalogue):
            find("population_type", row.population_type, "not_a_class")
        elif row.population_type in lookup.nodes:
            reached, complete = lookup.ancestry(row.population_type)
            population = reached if complete else None

    def check_property(field: FindingField, prop: str, *, cell: bool) -> bool:
        """Find the property's faults and return whether it is a stored Property. `cell` is true for
        a constraint property, which the finding names as its subject."""

        def find_property(code: FindingCode) -> None:
            if cell:
                find(field, prop, code, prop=prop, subject="property")
            else:
                find(field, prop, code)

        if fault := unread.fault(prop):
            find_property(fault)
            return False
        held = nodes.get(prop)
        if held is None:
            find_property("node_not_held")
            return False
        if not _is_property(held):
            find_property("not_a_property")
            return False
        if (
            population is not None
            and held.dfo
            and held.domain
            and not held.unresolved_domain
            and population.isdisjoint(held.domain)
        ):
            find_property("property_outside_domain")
        return True

    if row.measured_property is None:
        find("measured_property", None, "value_missing")
    else:
        check_property("measured_property", row.measured_property, cell=False)
    for field in ("stat_type", "measurement_qualifier", "measurement_denominator"):
        value = getattr(row, field)
        if value is None:
            continue
        if fault := unread.fault(value) or _node_fault(nodes.get(value)):
            find(field, value, fault)

    for prop, value in sorted(row.constraint_properties.items()):
        if not check_property(_CONSTRAINT, prop, cell=True):
            continue
        if value is None:
            find(_CONSTRAINT, value, "value_missing", prop=prop)
            continue
        if not isinstance(value, str):
            find(_CONSTRAINT, value, "not_a_node", prop=prop)
            continue
        if fault := unread.fault(value):
            find(_CONSTRAINT, value, fault, prop=prop)
            continue
        held = nodes.get(value)
        if (fault := _node_fault(held)) or (
            held is not None
            and _ranged(prop_node := nodes.get(prop))
            and prop_node is not None
            and (fault := _range_fault(held, prop_node, unread))
        ):
            find(_CONSTRAINT, value, fault, prop=prop)

    for prop in row.observation_properties:
        if (fault := unread.fault(prop)) is None:
            held = nodes.get(prop)
            if held is None:
                fault = "node_not_held"
            elif not _is_property(held):
                fault = "not_a_property"
        if fault is not None:
            find(_OBSERVATION, prop, fault, prop=prop, subject="property")
    return findings


def _differences(index: int, row: SchemaCheckRow, served: StatVarRow) -> list[SchemaFinding]:
    differs = [
        _finding(index, field, sent, "definition_differs", served=getattr(served, field))
        for field in SHAPE_FIELDS
        if (sent := getattr(row, field)) != getattr(served, field)
    ]
    sent_constraints = row.constraint_properties
    served_constraints = served.constraint_properties
    differs.extend(
        _finding(
            index,
            _CONSTRAINT,
            sent_constraints.get(prop),
            "definition_differs",
            prop=prop,
            served=served_constraints.get(prop),
        )
        for prop in sorted(sent_constraints.keys() | served_constraints.keys())
        if prop not in sent_constraints
        or prop not in served_constraints
        or sent_constraints[prop] != served_constraints[prop]
    )
    if set(row.observation_properties) != set(served.observation_properties):
        differs.append(
            _finding(
                index,
                _OBSERVATION,
                sorted(row.observation_properties),
                "definition_differs",
                served=sorted(served.observation_properties),
            )
        )
    return differs
