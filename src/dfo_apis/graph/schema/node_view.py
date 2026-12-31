"""Build one node's view of the graph: the node and its schema neighbours.

Every arc in the view is one the graph answered. Beside its direct neighbours, a Class gets the
classes below it, a value list its members, a Property the mark of which range classes are value
lists, and a value the list it belongs to.

`capped` names every listing the view cut, so no short list passes for a whole one. A read past its
byte cap fails the view, except an in-arc walk, which is marked capped.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import Executor, Future
from dataclasses import dataclass, field
from typing import Final, Protocol

from dfo_apis.graph.schema.node_view_models import CappedListing, SchemaNodeView
from dfo_apis.graph.schema.schema_document import (
    NODE_PROPERTIES,
    declared_by,
    node_other_properties,
    resolved_entry,
    schema_node,
)
from dfo_apis.graph.schema.schema_models import SchemaInstances, SchemaNode, SchemaNodeReference
from dfo_data_tools.datacommons.graph.errors import (
    GraphCapExceededError,
    GraphReadError,
)
from dfo_data_tools.datacommons.graph.wire.arcs import (
    display_name,
)
from dfo_data_tools.datacommons.graph.wire.records import ArcTarget, InArcs, InArcSubject
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import Catalogue
from dfo_data_tools.platform.runtime.executor import submit_with_context
from dfo_data_tools.platform.vocabulary.arc_markers import UNRESOLVED_NODE

logger = logging.getLogger(__name__)

IN_ARC_CAP: Final[int] = 1_000

MEMBER_CAP: Final[int] = 1_000

VALUE_TYPE_CAP: Final[int] = 3

RANGE_CLASS_CAP: Final[int] = 3

DESCENDANT_CAP: Final[int] = 1_000

DESCENDANT_LEVELS: Final[int] = 12
"""Each level is one read. The deepest chain on the dev graph, below `Thing`, has 11."""

RANGE_CLASS_LISTS: Final[str] = "rangeIncludes/subClassOf+"
"""The `capped` property for range classes past `RANGE_CLASS_CAP`."""

VALUE_TYPE_LISTS: Final[str] = "typeOf/rangeIncludes"
"""The `capped` property for type classes past `VALUE_TYPE_CAP`."""

READS_AT_ONCE: Final[int] = 3
"""The most reads a view runs at once, bar a value's second round of `1 + VALUE_TYPE_CAP`."""

NODE_VIEW_MAX_BYTES: Final[int] = 2 * 1024 * 1024
"""Decoded bytes per response, the centre's `->*` aside."""

CENTRE_MAX_BYTES: Final[int] = 8 * 1024 * 1024
"""Decoded bytes over all pages of the centre's `->*`. `country/USA` has 3.7 MB, nearly all of it
geoJson."""

LARGE_LITERAL_BYTES: Final[int] = 32 * 1024
"""A property of the centre is left out when its literals total more, as a place's geoJson does. The
largest other property seen on dev has 13.6 KB."""

RATE_LIMIT_WAITS_SECONDS: Final[tuple[float, ...]] = (1.0, 2.0)
"""One budget for the whole view."""

IN_ARCS: Final[tuple[str, ...]] = (
    "subClassOf",
    "subPropertyOf",
    "specializationOf",
    "rangeIncludes",
    "domainIncludes",
)

_FIELDS: Final[Mapping[str, str]] = {
    "subClassOf": "sub_class_of",
    "subPropertyOf": "sub_property_of",
    "specializationOf": "specialization_of",
    "rangeIncludes": "range_includes",
    "domainIncludes": "domain_includes",
}
_TYPE_OF: Final[str] = "typeOf"
_SUB_CLASS_OF: Final[str] = "subClassOf"
_RANGE_INCLUDES: Final[str] = "rangeIncludes"
_CLASS: Final[str] = "Class"
_PROPERTY: Final[str] = "Property"
_ENUMERATION: Final[str] = "Enumeration"
_THING: Final[str] = "Thing"
_DESCENDANTS: Final[str] = "subClassOf+"
_RATE_LIMITED: Final[int] = 429
_NO_IN_ARCS: Final[InArcs] = InArcs(subjects=(), capped=frozenset())

type _Targets = dict[str, dict[str, tuple[ArcTarget, ...]] | None]


class NodeViewReader(Protocol):
    def node_all_arc_targets_many(
        self,
        dcids: Sequence[str],
        *,
        max_bytes: int | None = None,
        deadline: float | None = None,
    ) -> _Targets:
        """`None` for a dcid with no arc."""
        ...

    def node_arc_targets_many(
        self,
        dcids: Sequence[str],
        *,
        properties: Sequence[str],
        individual_probe_budget: int | None = 0,
        max_bytes: int | None = None,
        deadline: float | None = None,
    ) -> _Targets:
        """`None` for an absent dcid. With `individual_probe_budget=None` an empty answer is read
        again alone."""
        ...

    def node_in_arcs(
        self,
        dcids: Sequence[str],
        *,
        properties: Sequence[str],
        max_results: int,
        max_total: int | None = None,
        max_bytes: int | None = None,
        deadline: float | None = None,
    ) -> Mapping[str, InArcs]:
        """Capped at `max_results` per node and property, and at `max_total` per property over every
        node."""
        ...

    def node_closure(
        self,
        dcid: str,
        *,
        property: str,
        max_bytes: int | None = None,
        deadline: float | None = None,
    ) -> Sequence[ArcTarget]: ...


class NodeNotHeldError(LookupError):
    """The graph answers the dcid with no arc."""

    def __init__(self, dcid: str) -> None:
        super().__init__(f"the graph holds no node {dcid!r}")
        self.dcid = dcid


def _done[R](value: R) -> Future[R]:
    future: Future[R] = Future()
    future.set_result(value)
    return future


class _Reads:
    """The reads of one view, sharing one 429 budget. Each runs in a copy of the caller's context,
    since the UN client needs the bound origin catalogue."""

    def __init__(self, reader: NodeViewReader, *, executor: Executor, deadline: float) -> None:
        self._reader = reader
        self._executor = executor
        self._deadline = deadline
        self._cancels: list[Callable[[], bool]] = []
        self._waits: Iterator[float] = iter(RATE_LIMIT_WAITS_SECONDS)
        self._waits_lock = threading.Lock()

    def out_arcs(self, dcid: str) -> Future[_Targets]:
        return self._submit(
            lambda: self._paced(
                lambda: self._reader.node_all_arc_targets_many(
                    [dcid], max_bytes=CENTRE_MAX_BYTES, deadline=self._deadline
                )
            )
        )

    def in_arcs(
        self,
        dcids: Sequence[str],
        *,
        properties: Sequence[str],
        cap: int,
        total: int | None = None,
    ) -> Future[Mapping[str, InArcs]]:
        """One walk per property, so a 429 repeats only that property's. A walk past
        `NODE_VIEW_MAX_BYTES` answers no subject and marks its property capped for every node."""
        if not dcids:
            return _done({})

        def walk(prop: str) -> Mapping[str, InArcs]:
            try:
                return self._paced(
                    lambda: self._reader.node_in_arcs(
                        dcids,
                        properties=(prop,),
                        max_results=cap,
                        max_total=total,
                        max_bytes=NODE_VIEW_MAX_BYTES,
                        deadline=self._deadline,
                    )
                )
            except GraphCapExceededError as exc:
                logger.info("node view: the %s in-arc walk passed its byte cap: %s", prop, exc)
                return {dcid: InArcs(subjects=(), capped=frozenset({prop})) for dcid in dcids}

        def read() -> Mapping[str, InArcs]:
            walks = [walk(prop) for prop in properties]
            return {
                dcid: InArcs(
                    subjects=tuple(
                        subject
                        for answer in walks
                        for subject in answer.get(dcid, _NO_IN_ARCS).subjects
                    ),
                    capped=frozenset(
                        prop for answer in walks for prop in answer.get(dcid, _NO_IN_ARCS).capped
                    ),
                )
                for dcid in dcids
            }

        return self._submit(read)

    def closure(self, dcid: str) -> Future[frozenset[str]]:
        return self._submit(
            lambda: frozenset(
                target.value
                for target in self._paced(
                    lambda: self._reader.node_closure(
                        dcid,
                        property=_SUB_CLASS_OF,
                        max_bytes=NODE_VIEW_MAX_BYTES,
                        deadline=self._deadline,
                    )
                )
            )
        )

    def edges(self, dcids: Sequence[str]) -> Future[_Targets]:
        """The direct `subClassOf` targets. Each empty answer is read again alone, since a batch can
        answer one wrongly."""
        if not dcids:
            return _done({})
        return self._submit(
            lambda: self._paced(
                lambda: self._reader.node_arc_targets_many(
                    dcids,
                    properties=(_SUB_CLASS_OF,),
                    individual_probe_budget=None,
                    max_bytes=NODE_VIEW_MAX_BYTES,
                    deadline=self._deadline,
                )
            )
        )

    def cancel(self) -> None:
        for cancel in self._cancels:
            cancel()

    def _submit[R](self, job: Callable[[], R]) -> Future[R]:
        future = submit_with_context(self._executor, job)
        self._cancels.append(future.cancel)
        return future

    def _paced[R](self, read: Callable[[], R]) -> R:
        """`read`, sent again after each wait of the shared budget while it answers 429."""
        while True:
            try:
                return read()
            except GraphReadError as exc:
                if exc.upstream_status != _RATE_LIMITED:
                    raise
                with self._waits_lock:
                    wait = next(self._waits, None)
                if wait is None or time.monotonic() + wait >= self._deadline:
                    raise
                logger.info("node view: a read answered 429, waiting %.0f s", wait)
                time.sleep(wait)


@dataclass
class _Neighbour:
    names: set[str] = field(default_factory=set)
    types: set[str] = field(default_factory=set)
    arcs: dict[str, set[str]] = field(default_factory=dict)
    provenances: set[str] = field(default_factory=set)
    instances: SchemaInstances | None = None


class Neighbours:
    """The view's neighbours, each merged over every answer that names it. The centre is left out."""

    def __init__(self, centre: str) -> None:
        self._centre = centre
        self.by_ref: dict[str, _Neighbour] = {}

    def add(
        self,
        ref: str,
        *,
        names: Iterable[str] = (),
        types: Iterable[str] = (),
        provenances: Iterable[str] = (),
    ) -> None:
        """`provenances` are those of arcs read from `ref` itself."""
        if ref == self._centre:
            return
        neighbour = self.by_ref.setdefault(ref, _Neighbour())
        neighbour.names.update(names)
        neighbour.types.update(types)
        neighbour.provenances.update(provenances)

    def add_target(self, target: ArcTarget) -> None:
        """Add a node target without its provenances, which name who declares the arc to it."""
        if target.literal or target.value == UNRESOLVED_NODE:
            return
        self.add(
            target.value, names=() if target.name is None else (target.name,), types=target.types
        )

    def add_subject(self, subject: InArcSubject) -> None:
        self.add(
            subject.dcid,
            names=() if subject.name is None else (subject.name,),
            types=subject.types,
            provenances=subject.provenances,
        )

    def link(self, ref: str, prop: str, target: str) -> None:
        if (neighbour := self.by_ref.get(ref)) is not None:
            neighbour.arcs.setdefault(_FIELDS[prop], set()).add(target)

    def mark_list(self, ref: str, instances: SchemaInstances) -> None:
        if (neighbour := self.by_ref.get(ref)) is not None:
            neighbour.instances = instances

    def nodes(self, catalogue: Catalogue) -> list[SchemaNode]:
        return [
            _neighbour_node(ref, neighbour, catalogue)
            for ref, neighbour in sorted(self.by_ref.items())
        ]


def build_node_view(
    dcid: str,
    *,
    reader: NodeViewReader,
    catalogue: Catalogue,
    generation: str | None,
    executor: Executor,
    deadline: float,
) -> SchemaNodeView:
    """Raises `NodeNotHeldError` when the graph has no arc of `dcid`, and `GraphReadError` when a
    read fails."""
    reads = _Reads(reader, executor=executor, deadline=deadline)
    try:
        return _build(dcid, reads=reads, catalogue=catalogue, generation=generation)
    finally:
        reads.cancel()


def _build(
    dcid: str, *, reads: _Reads, catalogue: Catalogue, generation: str | None
) -> SchemaNodeView:
    out_read = reads.out_arcs(dcid)
    in_read = reads.in_arcs([dcid], properties=IN_ARCS, cap=IN_ARC_CAP)
    closure_read = reads.closure(dcid)
    entry = resolved_entry(out_read.result().get(dcid))
    if entry is None:
        raise NodeNotHeldError(dcid)
    large = {
        prop
        for prop, targets in entry.items()
        if all(target.literal for target in targets)
        and _literal_bytes(targets) > LARGE_LITERAL_BYTES
    }
    entry = {prop: targets for prop, targets in entry.items() if prop not in large}
    in_arcs = in_read.result().get(dcid, _NO_IN_ARCS)
    closure = closure_read.result()

    arcs = {
        prop: tuple(dict.fromkeys(target.value for target in entry.get(prop, ())))
        for prop in NODE_PROPERTIES
    }
    left_out: dict[tuple[str, str], int] = {}
    other_properties = node_other_properties(dcid, entry, left_out)
    types = set(arcs[_TYPE_OF])
    neighbours = Neighbours(dcid)
    capped = set(left_out) | {(dcid, prop) for prop in large}
    for prop in (_TYPE_OF, *IN_ARCS):
        for target in entry.get(prop, ()):
            neighbours.add_target(target)
    for prop, values in other_properties.items():
        kept = {value.ref for value in values if isinstance(value, SchemaNodeReference)}
        for target in entry.get(prop, ()):
            if target.value in kept:
                neighbours.add_target(target)
    capped.update((dcid, prop) for prop in in_arcs.capped & set(_FIELDS))
    for subject in in_arcs.subjects:
        if subject.property in _FIELDS:
            neighbours.add_subject(subject)
            neighbours.link(subject.dcid, subject.property, dcid)

    instances: SchemaInstances | None = None
    value_list = (
        _start_value_list(dcid, parents=arcs[_SUB_CLASS_OF], closure=closure, reads=reads)
        if _CLASS in types and _ENUMERATION in closure
        else None
    )
    descendants = (
        _read_descendants(
            dcid,
            children=[s.dcid for s in in_arcs.subjects if s.property == _SUB_CLASS_OF],
            children_capped=_SUB_CLASS_OF in in_arcs.capped,
            reads=reads,
            neighbours=neighbours,
            capped=capped,
        )
        if _CLASS in types
        else set()
    )
    if value_list is not None:
        instances = _finish_value_list(
            dcid,
            value_list,
            parents=arcs[_SUB_CLASS_OF],
            descendants=descendants,
            neighbours=neighbours,
            capped=capped,
        )
    elif _PROPERTY in types:
        range_classes = sorted(set(arcs[_RANGE_INCLUDES]) - {_THING})
        if len(range_classes) > RANGE_CLASS_CAP:
            capped.add((dcid, RANGE_CLASS_LISTS))
        _read_range_lists(range_classes[:RANGE_CLASS_CAP], reads=reads, neighbours=neighbours)
    elif _CLASS not in types:
        type_classes = sorted(types - {_THING})
        if len(type_classes) > VALUE_TYPE_CAP:
            capped.add((dcid, VALUE_TYPE_LISTS))
        _read_value(
            dcid,
            type_classes=type_classes[:VALUE_TYPE_CAP],
            reads=reads,
            neighbours=neighbours,
            capped=capped,
        )

    provenances = {
        provenance for target in entry.get(_TYPE_OF, ()) for provenance in target.provenances
    }
    centre = schema_node(dcid, arcs, other_properties, provenances, instances, catalogue)
    return SchemaNodeView(
        generation=generation,
        centre=centre,
        nodes=neighbours.nodes(catalogue),
        capped=[CappedListing(ref=ref, property=prop) for ref, prop in sorted(capped)],
    )


def _literal_bytes(targets: Iterable[ArcTarget]) -> int:
    return sum(len(json.dumps(target.value, ensure_ascii=False).encode()) for target in targets)


def _read_descendants(
    dcid: str,
    *,
    children: Sequence[str],
    children_capped: bool,
    reads: _Reads,
    neighbours: Neighbours,
    capped: set[tuple[str, str]],
) -> set[str]:
    """Add the classes below `dcid` as neighbours and return them. A walk that stops with a class
    unread names `(dcid, "subClassOf+")` in `capped`.

    It reads level by level because the UN deployment answers `<-subClassOf+` without its classes.
    """
    seen = {dcid, *children}
    frontier = sorted(set(children))
    levels = 1
    cut = children_capped
    while frontier and not cut:
        room = DESCENDANT_CAP - (len(seen) - 1)
        last = levels >= DESCENDANT_LEVELS or room <= 0
        limit = 1 if last else room
        answer = reads.in_arcs(
            frontier, properties=(_SUB_CLASS_OF,), cap=limit, total=limit
        ).result()
        found: dict[str, list[tuple[str, InArcSubject]]] = {}
        for parent in frontier:
            listing = answer.get(parent, _NO_IN_ARCS)
            cut = cut or _SUB_CLASS_OF in listing.capped
            for subject in listing.subjects:
                if subject.property == _SUB_CLASS_OF:
                    found.setdefault(subject.dcid, []).append((parent, subject))
        new = sorted(ref for ref in found if ref not in seen)
        if last:
            cut = cut or bool(new)
            new = []
        elif len(new) > room:
            cut = True
            new = new[:room]
        seen.update(new)
        for ref, edges in found.items():
            if ref not in seen:
                continue
            for parent, subject in edges:
                neighbours.add_subject(subject)
                neighbours.link(ref, _SUB_CLASS_OF, parent)
        frontier = new
        levels += 1
    if cut:
        capped.add((dcid, _DESCENDANTS))
    return seen - {dcid}


@dataclass(frozen=True, slots=True)
class _ValueListReads:
    members: Future[Mapping[str, InArcs]]
    edges: Future[_Targets] | None


def _start_value_list(
    dcid: str, *, parents: Collection[str], closure: Collection[str], reads: _Reads
) -> _ValueListReads:
    """Submit the reads of the members, and of the chain to `Enumeration` when that is not a parent."""
    return _ValueListReads(
        members=reads.in_arcs([dcid], properties=(_TYPE_OF,), cap=MEMBER_CAP),
        edges=None
        if _ENUMERATION in parents
        else reads.edges(sorted(set(closure) - {_ENUMERATION})),
    )


def _finish_value_list(
    dcid: str,
    value_list: _ValueListReads,
    *,
    parents: Collection[str],
    descendants: Collection[str],
    neighbours: Neighbours,
    capped: set[tuple[str, str]],
) -> SchemaInstances:
    """Join the members and the chain, and return the centre's `instances`. They are complete only
    with no class below the centre, since the members of those are not read."""
    members = value_list.members.result().get(dcid, _NO_IN_ARCS)
    if value_list.edges is not None:
        edges = _join_chain(value_list.edges.result(), neighbours)
        edges[dcid] = set(parents)
        mark_chain(edges, exclude=dcid, neighbours=neighbours)

    member_subjects = [subject for subject in members.subjects if subject.property == _TYPE_OF]
    for subject in member_subjects:
        neighbours.add_subject(subject)
    if _TYPE_OF in members.capped:
        capped.add((dcid, _TYPE_OF))

    for ref in descendants:
        neighbours.mark_list(ref, SchemaInstances(refs=[], complete=False))
    return SchemaInstances(
        refs=sorted({subject.dcid for subject in member_subjects}),
        complete=not members.capped and not descendants,
    )


def _read_range_lists(
    range_classes: Sequence[str], *, reads: _Reads, neighbours: Neighbours
) -> None:
    """Mark each range class that descends from `Enumeration` as a value list."""
    closure_reads = {range_class: reads.closure(range_class) for range_class in range_classes}
    for range_class, closure_read in closure_reads.items():
        if _ENUMERATION in closure_read.result():
            neighbours.mark_list(range_class, SchemaInstances(refs=[], complete=False))


def _read_value(
    dcid: str,
    *,
    type_classes: Sequence[str],
    reads: _Reads,
    neighbours: Neighbours,
    capped: set[tuple[str, str]],
) -> None:
    """Add the properties that range on each type class, and mark the type classes that are value
    lists, with the chain of each."""
    range_read = reads.in_arcs(type_classes, properties=(_RANGE_INCLUDES,), cap=IN_ARC_CAP)
    closure_reads = [reads.closure(type_class) for type_class in type_classes]
    lists: list[str] = []
    chain: set[str] = set()
    ranges = range_read.result()
    for type_class, closure_read in zip(type_classes, closure_reads, strict=True):
        listing = ranges.get(type_class, _NO_IN_ARCS)
        if _RANGE_INCLUDES in listing.capped:
            capped.add((type_class, _RANGE_INCLUDES))
        for subject in listing.subjects:
            if subject.property == _RANGE_INCLUDES:
                neighbours.add_subject(subject)
                neighbours.link(subject.dcid, _RANGE_INCLUDES, type_class)
        closure = closure_read.result()
        if _ENUMERATION in closure:
            lists.append(type_class)
            chain |= {type_class, *closure} - {_ENUMERATION}
    if not lists:
        return

    edges = _join_chain(reads.edges(sorted(chain)).result(), neighbours)
    mark_chain(edges, exclude=dcid, neighbours=neighbours)
    for type_class in lists:
        neighbours.mark_list(type_class, SchemaInstances(refs=[dcid], complete=False))


def _join_chain(
    answer: Mapping[str, Mapping[str, Sequence[ArcTarget]] | None], neighbours: Neighbours
) -> dict[str, set[str]]:
    """Add the classes and edges of `answer`, and return each class's parents."""
    edges: dict[str, set[str]] = {}
    for ref, read in answer.items():
        targets = [
            target
            for target in (read or {}).get(_SUB_CLASS_OF, ())
            if not target.literal and target.value != UNRESOLVED_NODE
        ]
        edges[ref] = {target.value for target in targets}
        neighbours.add(
            ref, provenances=(provenance for target in targets for provenance in target.provenances)
        )
        for target in targets:
            neighbours.add_target(target)
            neighbours.link(ref, _SUB_CLASS_OF, target.value)
    return edges


def mark_chain(
    edges: Mapping[str, Collection[str]], *, exclude: str, neighbours: Neighbours
) -> None:
    """Mark each class whose edges reach `Enumeration`, `exclude` aside, as a value list with
    instances not listed."""
    narrower: dict[str, set[str]] = {}
    for ref, parents in edges.items():
        for parent in parents:
            narrower.setdefault(parent, set()).add(ref)
    reached: set[str] = set()
    stack = [_ENUMERATION]
    while stack:
        for ref in narrower.get(stack.pop(), ()):
            if ref not in reached:
                reached.add(ref)
                stack.append(ref)
    for ref in reached - {exclude, _ENUMERATION}:
        neighbours.mark_list(ref, SchemaInstances(refs=[], complete=False))


def _neighbour_node(ref: str, neighbour: _Neighbour, catalogue: Catalogue) -> SchemaNode:
    arcs = {name: sorted(neighbour.arcs.get(name, ())) for name in _FIELDS.values()}
    return SchemaNode(
        ref=ref,
        label=display_name(neighbour.names, ref),
        description=None,
        types=sorted(neighbour.types),
        alternate_name=[],
        sub_class_of=arcs["sub_class_of"],
        sub_property_of=arcs["sub_property_of"],
        specialization_of=arcs["specialization_of"],
        domain_includes=arcs["domain_includes"],
        range_includes=arcs["range_includes"],
        classification_code=[],
        other_properties={},
        provenances=sorted(neighbour.provenances),
        declared_by=(
            declared_by(neighbour.provenances, catalogue=catalogue)
            if neighbour.provenances
            else None
        ),
        instances=neighbour.instances,
    )
