"""Build the deployment's schema document and terms list from live graph reads.

The document has every term DFO declares and every node a `StatVar` row of the code index names,
closed over their types, ancestors and schema arcs, with the instances and subclasses of each value
list (`_instances`).

Every list is sorted and the order the reads land in changes nothing (`_Reads`), so two builds of
one graph serialise to the same bytes.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import defaultdict
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Executor, Future, wait
from dataclasses import dataclass, field
from functools import partial
from typing import Final, Literal

from dfo_apis.graph.reader import GraphNodeReader
from dfo_apis.graph.schema.dataset_usage import SHAPE_FIELDS
from dfo_apis.graph.schema.schema_models import (
    DeclaredBy,
    SchemaDocument,
    SchemaInstances,
    SchemaLiteral,
    SchemaNode,
    SchemaNodeReference,
    SchemaTerm,
    SchemaTerms,
)
from dfo_data_tools.datacommons.graph.errors import (
    GraphReadError,
)
from dfo_data_tools.datacommons.graph.wire.arcs import (
    display_name,
)
from dfo_data_tools.datacommons.graph.wire.records import (
    ArcSubject,
    ArcSubjectPage,
    ArcTarget,
    SubjectsCoverageFlag,
)
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import Catalogue
from dfo_data_tools.indexes.origin_catalogue.tables.origins import UN_ID_PREFIX, OriginId
from dfo_data_tools.platform.runtime.executor import ContextCarryingExecutor
from dfo_data_tools.platform.vocabulary.arc_markers import UNRESOLVED_NODE

logger = logging.getLogger(__name__)

TERM_LISTING_CAP: Final[int] = 20_000
"""The most subjects read of `Class` or `Property`. Reaching it fails the build."""

INSTANCE_LISTING_CAP: Final[int] = 5_000
"""The most instances read per DFO Class. A list past it has `complete: false`."""

OTHER_LITERAL_MAX_CHARS: Final[int] = 2_000
"""A longer literal, such as a geometry, is left out."""

OTHER_VALUES_MAX: Final[int] = 100

BUILD_CONCURRENCY: Final[int] = 24

NODE_READ_CHUNK: Final[int] = 12
"""`GraphClient`'s default `->*` chunk, so each node read is one request."""

RANGE_CLOSURE_CAP: Final[int] = 500
"""A base range with more descendants joins none of them and is not closed. It keeps out `Thing`,
with about 2,000 on dev, where every other range has under 200."""

SUBCLASS_LISTING_CAP: Final[int] = 1_000
"""The most subclasses read per class. A value list or range that covers a class past it is
incomplete."""

_TERM_LISTINGS: Final[str] = "term listings"
_SEED: Final[str] = "seed"
_INSTANCE_LISTINGS: Final[str] = "instance listings"
_INSTANCES: Final[str] = "instances"
_SUBCLASS_LISTINGS: Final[str] = "subclass listings"
_SUBCLASSES: Final[str] = "subclasses"
_RANGE_LISTINGS: Final[str] = "range listings"
_RANGE_CLASSES: Final[str] = "range classes"

_LOGGED_DCIDS: Final[int] = 10
_BASE_PREFIX: Final[str] = "dc/base/"
_CLASS: Final = "Class"
_PROPERTY: Final = "Property"
_ENUMERATION: Final[str] = "Enumeration"

_TYPE_OF: Final[str] = "typeOf"
_SUB_CLASS_OF: Final[str] = "subClassOf"
_RANGE_INCLUDES: Final[str] = "rangeIncludes"
_DOMAIN_INCLUDES: Final[str] = "domainIncludes"
_ANCESTOR_ARCS: Final[tuple[str, ...]] = ("subClassOf", "subPropertyOf")
_SCHEMA_ARCS: Final[tuple[str, ...]] = (*_ANCESTOR_ARCS, "domainIncludes", "rangeIncludes")
NODE_PROPERTIES: Final[tuple[str, ...]] = (
    _TYPE_OF,
    "name",
    "description",
    "alternateName",
    "subClassOf",
    "subPropertyOf",
    "specializationOf",
    "domainIncludes",
    "rangeIncludes",
    "classificationCode",
)
"""The properties `SchemaNode` has fields for. Every other is in `other_properties`."""

type _Arcs = dict[str, tuple[str, ...]]
type _OtherProperties = dict[str, list[SchemaNodeReference | SchemaLiteral]]
type TermKind = Literal["Class", "Property"]


class SchemaListingTruncatedError(GraphReadError):
    """A `Class` or `Property` listing reached `TERM_LISTING_CAP`, so the terms are incomplete."""


class SchemaNoDfoDeclarationError(GraphReadError):
    """No node of the document is declared by DFO, so a check would judge no range or domain."""

    def __init__(self, node_count: int) -> None:
        super().__init__(
            f"none of the {node_count} nodes of the schema document is declared by DFO"
        )
        self.node_count = node_count


@dataclass(frozen=True)
class Schema:
    """A build's document and terms, with what the check needs and neither body serves.

    Each `unresolved_*` names the nodes with a target of that arc the graph cannot resolve. `absent`
    has the ids the graph answered with nothing. `closed_ranges` has the range classes whose whole
    descendant tree is in the document, so a type outside the document is not in their range.
    """

    document: SchemaDocument
    terms: SchemaTerms
    unresolved_types: frozenset[str]
    unresolved_parents: frozenset[str]
    unresolved_ranges: frozenset[str]
    unresolved_domains: frozenset[str]
    absent: frozenset[str]
    closed_ranges: frozenset[str]


@dataclass
class ListedTerm:
    """One subject of the `Class` and `Property` listings, merged over its entries."""

    names: set[str] = field(default_factory=set)
    kinds: set[TermKind] = field(default_factory=set)
    provenances: set[str] = field(default_factory=set)


def fold_listings(
    listings: Iterable[tuple[TermKind, Iterable[ArcSubject]]],
) -> dict[str, ListedTerm]:
    """One `ListedTerm` per subject of `listings`, pairs of a kind and its subjects."""
    listed: dict[str, ListedTerm] = {}
    for kind, subjects in listings:
        for subject in subjects:
            term = listed.setdefault(subject.dcid, ListedTerm())
            term.names.update(subject.names)
            term.kinds.add(kind)
            term.provenances.update(subject.provenances)
    return listed


def schema_term(dcid: str, term: ListedTerm, *, declared_by: DeclaredBy | None) -> SchemaTerm:
    return SchemaTerm(
        ref=dcid,
        label=display_name(term.names, dcid),
        types=sorted(term.kinds),
        provenances=sorted(term.provenances),
        declared_by=declared_by,
    )


def provenance_origin(provenance: str, catalogue: Catalogue) -> OriginId:
    """The origin the catalogue's table gives `provenance`, else the one its prefix gives. The table
    does not list ontology provenances, such as `provenance/DFOOntology`, so those go by prefix."""
    if (row := catalogue.provenance(provenance)) is not None:
        return row.data_commons.id
    if provenance.startswith(_BASE_PREFIX):
        return "base"
    if provenance.startswith(UN_ID_PREFIX):
        return "un_system"
    return "dfo"


def declared_by(provenances: Collection[str], *, catalogue: Catalogue) -> DeclaredBy:
    """`"dfo"` when any provenance is DFO's, `"base"` when all are base Data Commons', else
    `"un_system"`. Raises `ValueError` when there is none."""
    if not provenances:
        raise ValueError("a term with no declaring provenance has no origin")
    origins = {provenance_origin(provenance, catalogue) for provenance in provenances}
    if "dfo" in origins:
        return "dfo"
    if origins == {"base"}:
        return "base"
    return "un_system"


def build_schema(
    *,
    reader: GraphNodeReader,
    code_index: CodeIndex,
    catalogue: Catalogue,
    generation: str | None,
    deadline: float,
) -> Schema:
    """Build the document and the terms list by `deadline`, a monotonic time.

    Raises `GraphReadError` for the first failed read, a truncated term listing
    (`SchemaListingTruncatedError`) or a document DFO declares nothing in
    (`SchemaNoDfoDeclarationError`).
    """
    started = time.monotonic()
    index_named = _index_named(code_index)
    executor = ContextCarryingExecutor(
        max_workers=BUILD_CONCURRENCY, thread_name_prefix="schema-build"
    )
    reads = _Reads(reader, executor=executor, catalogue=catalogue, deadline=deadline)
    try:
        reads.run(index_named)
    finally:
        # A failed read raises at once: the reads still in flight finish on their threads,
        # and their answers land nowhere, since only `run` lands them.
        executor.shutdown(wait=False, cancel_futures=True)
    read_at = time.monotonic()
    listed, arcs = reads.listed, reads.arcs

    instances = _instances(reads, index_named)

    unsourced_terms = sorted(dcid for dcid, term in listed.items() if not term.provenances)
    if unsourced_terms or reads.unsourced:
        logger.warning(
            "schema build read %d terms with no listed provenance, served with declared_by null, "
            "among them %s, and %d nodes with a typeOf target that carries no provenance, among "
            "them %s",
            len(unsourced_terms),
            unsourced_terms[:_LOGGED_DCIDS],
            len(reads.unsourced),
            sorted(reads.unsourced)[:_LOGGED_DCIDS],
        )
    if reads.left_out:
        logger.warning(
            "schema build left %d values out of other_properties, literals past %d characters "
            "or values past %d a property, among them on %s",
            sum(reads.left_out.values()),
            OTHER_LITERAL_MAX_CHARS,
            OTHER_VALUES_MAX,
            sorted(reads.left_out)[:_LOGGED_DCIDS],
        )
    nodes = [
        schema_node(
            dcid,
            arcs[dcid],
            reads.others[dcid],
            reads.provenances[dcid],
            instances.get(dcid),
            catalogue,
        )
        for dcid in sorted(arcs)
    ]
    if not any(node.declared_by == "dfo" for node in nodes):
        raise SchemaNoDfoDeclarationError(len(nodes))
    terms = [
        schema_term(
            dcid,
            term,
            declared_by=(
                declared_by(term.provenances, catalogue=catalogue) if term.provenances else None
            ),
        )
        for dcid, term in sorted(listed.items())
    ]
    schema = Schema(
        document=SchemaDocument(generation=generation, nodes=nodes),
        terms=SchemaTerms(generation=generation, terms=terms),
        unresolved_types=frozenset(reads.unresolved[_TYPE_OF]),
        unresolved_parents=frozenset(reads.unresolved[_SUB_CLASS_OF]),
        unresolved_ranges=frozenset(reads.unresolved[_RANGE_INCLUDES]),
        unresolved_domains=frozenset(reads.unresolved[_DOMAIN_INCLUDES]),
        absent=frozenset(reads.absent),
        closed_ranges=reads.closed_ranges(),
    )
    reads.log_timings(started=started, read_at=read_at, ended=time.monotonic())
    return schema


def _index_named(code_index: CodeIndex) -> set[str]:
    named: set[str] = set()
    for row in (*code_index.statvars, *code_index.listed_statvars):
        named.update(value for name in SHAPE_FIELDS if (value := getattr(row, name)))
        named.update(row.constraint_properties.keys())
        named.update(row.constraint_properties.values())
        named.update(row.observation_properties)
    return named


type _NodeEntries = Mapping[str, Mapping[str, Sequence[ArcTarget]] | None]
type _Landing = Callable[[], None]


@dataclass(slots=True)
class _PhaseTiming:
    reads: int = 0
    first_start: float = float("inf")
    last_end: float = 0.0
    longest: float = 0.0

    def add(self, started: float, ended: float) -> None:
        self.reads += 1
        self.first_start = min(self.first_start, started)
        self.last_end = max(self.last_end, ended)
        self.longest = max(self.longest, ended - started)


class _Reads:
    """The build's reads, each started as soon as what it depends on has landed.

    The nodes read and `closed_ranges` must not depend on the order reads land in. They do not,
    because what a node read leads to depends only on that read and the term listings,
    `lists_in_full` only ever turns true, and a base range's classes are read only once its whole
    closure is listed.
    """

    def __init__(
        self,
        reader: GraphNodeReader,
        *,
        executor: Executor,
        catalogue: Catalogue,
        deadline: float,
    ) -> None:
        self._reader = reader
        self._executor = executor
        self._catalogue = catalogue
        self._deadline = deadline
        self._term_pages: dict[str, ArcSubjectPage] = {}
        self._listed: dict[str, ListedTerm] | None = None
        self.dfo_terms: set[str] = set()
        self.arcs: dict[str, _Arcs] = {}
        self.others: dict[str, _OtherProperties] = {}
        self.left_out: dict[tuple[str, str], int] = {}
        self.provenances: dict[str, frozenset[str]] = {}
        self.absent: set[str] = set()
        # The nodes with a target the graph cannot resolve, by property.
        self.unresolved: dict[str, set[str]] = {
            prop: set() for prop in (_TYPE_OF, _SUB_CLASS_OF, _RANGE_INCLUDES, _DOMAIN_INCLUDES)
        }
        self.unsourced: set[str] = set()
        # Each class's subjects, and whether the listing read every one.
        self.instance_pages: dict[str, tuple[tuple[ArcSubject, ...], bool]] = {}
        self._instances_read: set[str] = set()
        self.subclass_pages: dict[str, tuple[tuple[str, ...], bool]] = {}
        self._subclasses_listed: set[str] = set()
        # The DFO value lists and every descendant found.
        self._dfo_closure: set[str] = set()
        self.ranges: set[str] = set()
        # The base ranges whose listing is over, and those whose closure joined the document.
        self._ranges_settled: set[str] = set()
        self._ranges_joined: set[str] = set()
        self._ranges_changed = False
        self._submitted: set[str] = set()
        self._unexpanded: list[tuple[set[str], str]] = []
        # Each answers with the landing to run on the build's thread.
        self._pending: set[Future[_Landing]] = set()
        self._phases: dict[str, _PhaseTiming] = {}
        self._phases_lock = threading.Lock()

    @property
    def listed(self) -> dict[str, ListedTerm]:
        if self._listed is None:
            raise RuntimeError("the term listings have not landed")
        return self._listed

    def run(self, index_named: Collection[str]) -> None:
        for kind in (_CLASS, _PROPERTY):
            self._list(kind, cap=TERM_LISTING_CAP, phase=_TERM_LISTINGS)
        self._read_nodes(index_named, phase=_SEED)
        try:
            while self._pending:
                done, self._pending = wait(self._pending, return_when=FIRST_COMPLETED)
                for future in done:
                    future.result()()
                if self._listed is not None:
                    self._read_value_lists()
                    self._list_base_ranges()
        except BaseException:
            for future in self._pending:
                future.cancel()
            raise

    def log_timings(self, *, started: float, read_at: float, ended: float) -> None:
        def ms(at: float) -> int:
            return round((at - started) * 1_000)

        phases = sorted(self._phases.items(), key=lambda item: item[1].first_start)
        logger.info(
            "schema build took %d ms, reads ended at %d ms: %s; assembly %d ms",
            ms(ended),
            ms(read_at),
            "; ".join(
                f"{name} {timing.reads} reads {ms(timing.first_start)}-{ms(timing.last_end)} ms "
                f"longest {round(timing.longest * 1_000)} ms"
                for name, timing in phases
            ),
            round((ended - read_at) * 1_000),
        )

    def _list(self, dcid: str, *, cap: int, phase: str) -> None:
        def read() -> _Landing:
            started = time.monotonic()
            page = self._reader.node_arc_subjects(
                dcid, property=_TYPE_OF, max_results=cap, deadline=self._deadline
            )
            self._record(phase, started)
            return partial(self._land_listing, page, phase=phase, dcid=dcid)

        self._pending.add(self._executor.submit(read))

    def _read_nodes(self, dcids: Iterable[str], *, phase: str) -> None:
        fresh = sorted(set(dcids) - self._submitted)
        self._submitted.update(fresh)
        for start in range(0, len(fresh), NODE_READ_CHUNK):
            chunk = tuple(fresh[start : start + NODE_READ_CHUNK])

            def read(chunk: tuple[str, ...] = chunk) -> _Landing:
                started = time.monotonic()
                entries = self._reader.node_all_arc_targets_many(chunk, deadline=self._deadline)
                self._record(phase, started)
                return partial(self._land_nodes, entries, dcids=chunk, phase=phase)

            self._pending.add(self._executor.submit(read))

    def _list_subclasses(self, dcids: Iterable[str], *, phase: str) -> None:
        fresh = sorted(set(dcids) - self._subclasses_listed)
        self._subclasses_listed.update(fresh)
        for start in range(0, len(fresh), NODE_READ_CHUNK):
            chunk = tuple(fresh[start : start + NODE_READ_CHUNK])

            def read(chunk: tuple[str, ...] = chunk) -> _Landing:
                started = time.monotonic()
                pages = self._reader.node_arc_subjects_many(
                    chunk,
                    property=_SUB_CLASS_OF,
                    max_results=SUBCLASS_LISTING_CAP,
                    deadline=self._deadline,
                )
                self._record(phase, started)
                return partial(self._land_subclasses, pages, dcids=chunk)

            self._pending.add(self._executor.submit(read))

    def _record(self, phase: str, started: float) -> None:
        with self._phases_lock:
            self._phases.setdefault(phase, _PhaseTiming()).add(started, time.monotonic())

    def _land_listing(self, page: ArcSubjectPage, *, phase: str, dcid: str) -> None:
        if phase == _INSTANCE_LISTINGS:
            self.instance_pages[dcid] = (page.subjects, not page.truncated)
            return
        if page.truncated:
            raise SchemaListingTruncatedError(
                f"{dcid} <-typeOf lists more than {TERM_LISTING_CAP} subjects"
            )
        self._term_pages[dcid] = page
        if len(self._term_pages) == 2:
            self._land_terms()

    def _land_subclasses(
        self,
        pages: Mapping[str, tuple[Sequence[ArcSubject], SubjectsCoverageFlag]],
        *,
        dcids: tuple[str, ...],
    ) -> None:
        found: set[str] = set()
        for dcid in dcids:
            subjects, coverage = pages[dcid]
            subclasses = tuple(sorted({subject.dcid for subject in subjects}))
            self.subclass_pages[dcid] = (subclasses, coverage == "complete")
            if dcid in self._dfo_closure:
                found.update(subclasses)
        self._ranges_changed = True
        self._read_nodes(found, phase=_SUBCLASSES)
        self._join_dfo_closure(found)

    def _land_terms(self) -> None:
        listed = fold_listings(
            (kind, self._term_pages[kind].subjects) for kind in (_CLASS, _PROPERTY)
        )
        self._listed = listed
        self.dfo_terms = {
            dcid
            for dcid, term in listed.items()
            if term.provenances
            and declared_by(term.provenances, catalogue=self._catalogue) == "dfo"
        }
        self._read_nodes(self.dfo_terms, phase=_SEED)
        for dcid in sorted(self.dfo_terms):
            if _CLASS in listed[dcid].kinds:
                self._list(dcid, cap=INSTANCE_LISTING_CAP, phase=_INSTANCE_LISTINGS)
        for held, phase in self._unexpanded:
            self._expand(held, phase=phase)
        self._unexpanded.clear()

    def _land_nodes(self, entries: _NodeEntries, *, dcids: tuple[str, ...], phase: str) -> None:
        """Keep what the read answered. A dcid answered with nothing is `absent`: the read confirms
        each empty answer alone. One answered only with unresolved targets may exist, so it is
        neither kept nor `absent`."""
        held: set[str] = set()
        for dcid in dcids:
            read = entries.get(dcid)
            if read is None:
                self.absent.add(dcid)
                continue
            for prop, marked in self.unresolved.items():
                if any(target.value == UNRESOLVED_NODE for target in read.get(prop, ())):
                    marked.add(dcid)
            if (entry := resolved_entry(read)) is None:
                continue
            types = entry.get(_TYPE_OF, ())
            self.arcs[dcid] = {
                prop: tuple(dict.fromkeys(target.value for target in entry.get(prop, ())))
                for prop in NODE_PROPERTIES
            }
            self.others[dcid] = node_other_properties(dcid, entry, self.left_out)
            if any(not target.provenances for target in types):
                self.unsourced.add(dcid)
            self.provenances[dcid] = frozenset(
                provenance for target in types for provenance in target.provenances
            )
            held.add(dcid)
        if self._listed is None:
            self._unexpanded.append((held, phase))
        else:
            self._expand(held, phase=phase)

    def _expand(self, held: set[str], *, phase: str) -> None:
        if ranges := _named(self.arcs, held & self.dfo_terms, ("rangeIncludes",)) - self.ranges:
            self.ranges |= ranges
            self._ranges_changed = True
        successors = _next_level(self.arcs, held, self.listed) | _named(
            self.arcs, held & self.dfo_terms, _SCHEMA_ARCS
        )
        self._read_nodes(successors, phase=_next_phase(phase))

    def lists_in_full(self, dcid: str) -> bool:
        """Whether DFO Class `dcid` is a value list, over the nodes read: it descends from
        `Enumeration`, or it or an ancestor is a DFO Class that a DFO property ranges on."""
        if _reaches_enumeration(dcid, self.arcs):
            return True
        return any(
            ancestor in self.ranges and ancestor in self.dfo_terms
            for ancestor in _ancestry(dcid, self.arcs)
        )

    def _join_dfo_closure(self, dcids: Iterable[str]) -> None:
        """Add `dcids` and their descendants to the value lists' closure, listing those not listed."""
        unlisted: set[str] = set()
        found: set[str] = set()
        stack = list(dcids)
        while stack:
            dcid = stack.pop()
            if dcid in self._dfo_closure:
                continue
            self._dfo_closure.add(dcid)
            if (page := self.subclass_pages.get(dcid)) is None:
                unlisted.add(dcid)
            else:
                found.update(page[0])
                stack.extend(page[0])
        self._read_nodes(found, phase=_SUBCLASSES)
        self._list_subclasses(unlisted, phase=_SUBCLASS_LISTINGS)

    def _closure(self, dcid: str) -> tuple[set[str], set[str], bool]:
        """`dcid` and its descendants, those of them not listed yet, and whether a listing was
        truncated."""
        members: set[str] = set()
        unlisted: set[str] = set()
        truncated = False
        stack = [dcid]
        while stack:
            current = stack.pop()
            if current in members:
                continue
            members.add(current)
            if (page := self.subclass_pages.get(current)) is None:
                unlisted.add(current)
                continue
            subclasses, read_all = page
            truncated = truncated or not read_all
            stack.extend(subclasses)
        return members, unlisted, truncated

    def _list_base_ranges(self) -> None:
        """Settle each base range: read its closure once all of it is listed, or drop it once a
        listing is truncated or it passes `RANGE_CLOSURE_CAP`."""
        if not self._ranges_changed:
            return
        self._ranges_changed = False
        to_list: set[str] = set()
        for dcid in sorted(self.ranges - self.dfo_terms - self._ranges_settled):
            members, unlisted, truncated = self._closure(dcid)
            if truncated or len(members) - 1 > RANGE_CLOSURE_CAP:
                self._ranges_settled.add(dcid)
            elif not unlisted:
                self._ranges_settled.add(dcid)
                self._ranges_joined.add(dcid)
                self._read_nodes(members, phase=_RANGE_CLASSES)
            else:
                to_list |= unlisted
        self._list_subclasses(to_list, phase=_RANGE_LISTINGS)

    def closed_ranges(self) -> frozenset[str]:
        """The range classes whose every descendant was listed and is in the document."""
        closed: set[str] = set()
        for dcid in self.ranges:
            if dcid not in self._dfo_closure and dcid not in self._ranges_joined:
                continue
            members, unlisted, truncated = self._closure(dcid)
            if not unlisted and not truncated and members <= self.arcs.keys():
                closed.add(dcid)
        return frozenset(closed)

    def _read_value_lists(self) -> None:
        """Any landing can make a Class a value list, so this runs after each one."""
        self._join_dfo_closure(
            dcid
            for dcid in self.dfo_terms - self._dfo_closure
            if _CLASS in self.listed[dcid].kinds and dcid in self.arcs and self.lists_in_full(dcid)
        )
        for dcid, (subjects, _) in sorted(self.instance_pages.items()):
            if dcid in self._instances_read or dcid not in self.arcs:
                continue
            if self.lists_in_full(dcid):
                self._instances_read.add(dcid)
                self._read_nodes((subject.dcid for subject in subjects), phase=_INSTANCES)


def resolved_entry(
    entry: Mapping[str, Sequence[ArcTarget]] | None,
) -> dict[str, tuple[ArcTarget, ...]] | None:
    """`entry` without its `UNRESOLVED_NODE` targets, or `None` when nothing is left."""
    if entry is None:
        return None
    resolved = {
        prop: kept
        for prop, targets in entry.items()
        if (kept := tuple(target for target in targets if target.value != UNRESOLVED_NODE))
    }
    return resolved or None


def _next_phase(phase: str) -> str:
    """The phase the reads that follow from `phase` are timed under."""
    if phase in (_INSTANCES, _SUBCLASSES, _RANGE_CLASSES):
        return phase
    if phase == _SEED:
        return "level 2"
    return f"level {int(phase.removeprefix('level ')) + 1}"


def _named(arcs: Mapping[str, _Arcs], dcids: Iterable[str], properties: Iterable[str]) -> set[str]:
    properties = tuple(properties)
    return {
        value for dcid in dcids if dcid in arcs for prop in properties for value in arcs[dcid][prop]
    }


def _next_level(
    arcs: Mapping[str, _Arcs], read: Collection[str], listed: Collection[str]
) -> set[str]:
    """The parents of each node of `read`, and the types of those that are no listed term."""
    values = [dcid for dcid in read if dcid not in listed]
    return _named(arcs, read, _ANCESTOR_ARCS) | _named(arcs, values, (_TYPE_OF,))


def _ancestry(dcid: str, arcs: Mapping[str, _Arcs]) -> set[str]:
    """`dcid` and its `subClassOf` ancestors among the nodes read."""
    seen: set[str] = set()
    stack = [dcid]
    while stack:
        current = stack.pop()
        if current in seen:
            continue
        seen.add(current)
        if current in arcs:
            stack.extend(arcs[current]["subClassOf"])
    return seen


def _reaches_enumeration(dcid: str, arcs: Mapping[str, _Arcs]) -> bool:
    return _ENUMERATION in _ancestry(dcid, arcs) - {dcid}


def _instances(reads: _Reads, index_named: Collection[str]) -> dict[str, SchemaInstances]:
    """Each value list's instances, by class: the DFO Classes `lists_in_full` names and every base
    Class that descends from `Enumeration`.

    A DFO list has the graph's instances of it and its descendants, and is `complete` when all of
    those are DFO Classes read in full. A base list has only the nodes `StatVar` rows use, so it is
    never `complete`. An empty list that is not complete is left out.
    """
    arcs, listed = reads.arcs, reads.listed
    classes = [dcid for dcid in sorted(arcs) if dcid in listed and _CLASS in listed[dcid].kinds]
    ancestry = {dcid: _ancestry(dcid, arcs) for dcid in classes}
    used_by_type: dict[str, set[str]] = defaultdict(set)
    for dcid in index_named:
        for type_ in arcs.get(dcid, {}).get(_TYPE_OF, ()):
            used_by_type[type_].add(dcid)

    instances: dict[str, SchemaInstances] = {}
    for dcid in classes:
        dfo = dcid in reads.dfo_terms
        if dfo and not reads.lists_in_full(dcid):
            continue
        if not dfo and not _reaches_enumeration(dcid, arcs):
            continue
        refs: set[str] = set()
        complete = dfo
        covered_classes = {sub for sub in classes if dcid in ancestry[sub]}
        if dfo:
            covered_classes |= _descendants(dcid, reads.subclass_pages)
        for covered in sorted(covered_classes):
            refs |= used_by_type[covered]
            if dfo and not reads.subclass_pages.get(covered, ((), False))[1]:
                complete = False
            if dfo and (page := reads.instance_pages.get(covered)) is not None:
                subjects, read_all = page
                refs.update(subject.dcid for subject in subjects)
                complete = complete and read_all
            else:
                complete = False
        if refs or complete:
            instances[dcid] = SchemaInstances(refs=sorted(refs), complete=complete)
    return instances


def _descendants(dcid: str, subclass_pages: Mapping[str, tuple[tuple[str, ...], bool]]) -> set[str]:
    seen: set[str] = set()
    stack = [dcid]
    while stack:
        current = stack.pop()
        if current not in seen:
            seen.add(current)
            stack.extend(subclass_pages.get(current, ((), True))[0])
    return seen


def node_other_properties(
    dcid: str, entry: Mapping[str, Sequence[ArcTarget]], left_out: dict[tuple[str, str], int]
) -> _OtherProperties:
    """The properties of `entry` outside `NODE_PROPERTIES`. Values the two caps leave out are
    counted in `left_out` under `(dcid, property)`."""
    others: _OtherProperties = {}
    for prop, targets in sorted(entry.items()):
        if prop in NODE_PROPERTIES:
            continue
        kept = sorted(
            (
                target
                for target in targets
                if not target.literal or len(target.value) <= OTHER_LITERAL_MAX_CHARS
            ),
            key=lambda target: (target.value, target.literal),
        )
        if dropped := len(targets) - min(len(kept), OTHER_VALUES_MAX):
            left_out[(dcid, prop)] = dropped
        if kept:
            others[prop] = [
                SchemaLiteral(value=target.value)
                if target.literal
                else SchemaNodeReference(ref=target.value)
                for target in kept[:OTHER_VALUES_MAX]
            ]
    return others


def schema_node(
    dcid: str,
    arcs: _Arcs,
    other_properties: _OtherProperties,
    provenances: Collection[str],
    instances: SchemaInstances | None,
    catalogue: Catalogue,
) -> SchemaNode:
    return SchemaNode(
        ref=dcid,
        label=display_name(arcs["name"], dcid),
        description=min(arcs["description"], default=None),
        types=sorted(arcs[_TYPE_OF]),
        alternate_name=sorted(arcs["alternateName"]),
        sub_class_of=sorted(arcs["subClassOf"]),
        sub_property_of=sorted(arcs["subPropertyOf"]),
        specialization_of=sorted(arcs["specializationOf"]),
        domain_includes=sorted(arcs["domainIncludes"]),
        range_includes=sorted(arcs["rangeIncludes"]),
        classification_code=sorted(arcs["classificationCode"]),
        other_properties=other_properties,
        provenances=sorted(provenances),
        declared_by=declared_by(provenances, catalogue=catalogue) if provenances else None,
        instances=instances,
    )
