"""Reads the member walk's table: the first page of the largest base families' reverse
reads and the `->*` arcs of the subjects on them that no other arc table holds.

The member walk (`statvar_members.enumerate`) of a base family reads the first
`CANDIDATE_CAP` subjects of its reverse request (`statvar_members.enumerate.reverse_request`
with no slot bound), then the `->*` arcs of each subject. Most subjects of the largest
families are variables the build does not list, withheld ones among them, so a cold walk
reads them from our mixer. This stage stores both reads in the build:

1. Families: the five-tuples of the `base` arc table's family summaries
   (`families.summarise_table`, the families serving computes as
   `CatalogueSnapshot.base_families`), role classes collapsed and those with no measured
   property left out, each as the walk's request for it.
2. Selection: a build that reads the base tables afresh reads every family's request (the
   sweep) and selects those whose page holds more than `SELECTED_UNLISTED` subjects no arc
   table holds, UN dcids aside. A build that carries the base tables takes the published
   build's selection (`read_walk_table`'s `selection`).
3. Pages: each selected request's page is read on every build, since an ingestion adds DFO
   variables to base families, and stored as read (`arc_tables.WalkPages`).
4. Arcs: each subject of a stored page that no arc table holds joins the `walk` arc table
   with its `->*` arcs, withheld variables included, then every `measurementDenominator`
   StatVar their arcs name that no table holds, until none is new, then the label of every
   node only `walk` rows name. Rows and labels the published build read by the same code
   carry forward, as the base arcs do, and only the rest is read.
5. Deadline: families are read in descending order of their unlisted subjects. A family
   whose page, arcs or labels fail to read or pass `deadline` is left out whole, page and
   rows, and the build publishes. A partial table is correct: a request or a dcid the build
   lacks reads live.

The `walk` table stays out of `ArcTables.arcs`, so it changes no family summary, no
`Catalogue.held_arcs` answer and no reader of a listed variable.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, Protocol

from dc_graph import GraphReadError, SubjectPage
from origin_catalogue.arc_tables import (
    DENOMINATOR_PROPERTY,
    ArcTables,
    ArcTablesBuilder,
    WalkPage,
    WalkPages,
)
from origin_catalogue.families import FamilyKey, summarise_table
from origin_catalogue.node_reads import READ_CONCURRENCY, iter_node_arcs, iter_node_labels
from origin_catalogue.origins import UN_ID_PREFIX
from origin_catalogue.schema import WalkRequest, WalkSelection
from origin_catalogue.un_mirror import UnArc
from statvar_members import CANDIDATE_CAP, FiveTuple, reverse_request

SELECTED_UNLISTED: Final[int] = 50
"""A family is selected when its page holds more subjects than this that no arc table
holds. The walk reads its subjects' arcs with `node_arcs_many`, which names 50 dcids a
request, so a selected family sends more than one of those reads. On dev the rule selects
37 of 3,966 base families, which make 36 distinct requests."""

_NO_ROWS: Final[Mapping[str, tuple[UnArc, ...]]] = MappingProxyType({})
_NO_LABELS: Final[Mapping[str, str | None]] = MappingProxyType({})


class WalkGraph(Protocol):
    """Our mixer's reads the stage makes, which `dc_graph.GraphClient` provides: the
    reverse read the walk sends and the `/v2/node` POST `node_reads` sends."""

    def post(self, path: str, payload: dict, *, deadline: float | None = None) -> dict: ...

    def node_subjects(
        self,
        dcid: str,
        *,
        property: str,
        filters: Mapping[str, str] | None = None,
        max_results: int,
        deadline: float | None = None,
    ) -> SubjectPage: ...


@dataclass(frozen=True, slots=True)
class WalkTable:
    """What `read_walk_table` read: `arcs`, the build's arc tables with the `walk` table
    and its labels, `pages`, the stored pages, and `selection`, the requests selected and
    whether a complete sweep chose them. `families` counts the distinct requests of the
    base families, `swept` the requests the sweep read (none when the selection carried),
    `left_out` the selected requests the stage did not finish, `rows_read` and
    `rows_carried` the `walk` nodes read from the mixer and taken from the published build,
    `labels_read` the labels read, `reverse_reads` and `node_requests` the reverse reads
    and `/v2/node` POSTs sent, and `seconds` the stage's time."""

    arcs: ArcTables
    pages: WalkPages
    selection: WalkSelection
    families: int
    swept: int
    left_out: int
    rows_read: int
    rows_carried: int
    labels_read: int
    reverse_reads: int
    node_requests: int
    seconds: float


def family_requests(base: Mapping[str, tuple[UnArc, ...]]) -> list[WalkRequest]:
    """The walk's request for each family of the `base` arc table, in family order, one per
    distinct request: role classes and families whose reverse read is the same collapse, and
    a family with no measured property, which the walk refuses, is left out."""
    requests: dict[WalkRequest, None] = {}
    for key in summarise_table(base):
        if not key.measured_property:
            continue
        request = reverse_request(_five_tuple(key), {})
        requests[
            WalkRequest.of(request.dcid, property=request.property, filters=request.filters)
        ] = None
    return list(requests)


def _five_tuple(key: FamilyKey) -> FiveTuple:
    """The five-tuple the walk is asked for a family by: an empty field is absent and an
    unresolved denominator names no value."""
    return FiveTuple(
        population_type=key.population_type or None,
        measured_property=key.measured_property or None,
        stat_type=key.stat_type or None,
        measurement_qualifier=key.measurement_qualifier,
        measurement_denominator=None if key.denominator_unresolved else key.measurement_denominator,
        denominator_unresolved=key.denominator_unresolved,
    )


def read_walk_table(
    graph: WalkGraph,
    *,
    tables: ArcTables,
    selection: Sequence[WalkRequest] | None = None,
    carried_rows: Mapping[str, tuple[UnArc, ...]] = _NO_ROWS,
    carried_labels: Mapping[str, str | None] = _NO_LABELS,
    deadline: float | None = None,
) -> WalkTable:
    """`tables` with the `walk` table, and the pages it serves, read as this module's
    docstring describes. `selection` is the published build's selection to carry, `None` to
    sweep every family of `tables.base`. `carried_rows` and `carried_labels` are the
    published build's `walk` rows and the labels of the nodes they alone name, taken in place
    of a read for every node still unlisted. `deadline` is an absolute `time.monotonic()`
    value bounding every read. Raises `ArcTablesError` for tables breaking `ArcTables`'
    invariants; a failed read leaves its family out."""
    started = time.monotonic()
    counted = _Counted(graph)
    families = family_requests(tables.base)
    if selection is None:
        pages, failed = _read_pages(
            counted, tables, families, least=SELECTED_UNLISTED + 1, deadline=deadline
        )
        chosen = WalkSelection(
            requests=tuple(sorted(pages, key=lambda request: (-len(pages[request][1]), request))),
            sweep_complete=not failed,
        )
    else:
        pages, _ = _read_pages(counted, tables, selection, least=0, deadline=deadline)
        chosen = WalkSelection(requests=tuple(selection), sweep_complete=True)
    reads = _WalkReads(
        counted,
        tables=tables,
        carried_rows=carried_rows,
        carried_labels=carried_labels,
        deadline=deadline,
    )
    stored: dict[WalkRequest, WalkPage] = {}
    for request in sorted(pages, key=lambda request: (-len(pages[request][1]), request)):
        page, unlisted = pages[request]
        if reads.hold(unlisted):
            stored[request] = WalkPage(
                subjects=tuple(page.dcids), truncated=page.truncated, cap=CANDIDATE_CAP
            )
    return WalkTable(
        arcs=reads.build(),
        pages=WalkPages(pages=stored),
        selection=chosen,
        families=len(families),
        swept=len(families) if selection is None else 0,
        left_out=len(chosen.requests) - len(stored),
        rows_read=reads.rows_read,
        rows_carried=reads.rows_carried,
        labels_read=reads.labels_read,
        reverse_reads=counted.reverse_reads,
        node_requests=counted.node_requests,
        seconds=time.monotonic() - started,
    )


def _unlisted(tables: ArcTables, page: SubjectPage) -> list[str]:
    """The subjects of `page` that `dfo`, `base` and `schema` do not hold, UN dcids aside."""
    return [
        subject
        for subject in page.dcids
        if not subject.startswith(UN_ID_PREFIX) and tables.arcs(subject) is None
    ]


def _read_pages(
    graph: _Counted,
    tables: ArcTables,
    requests: Sequence[WalkRequest],
    *,
    least: int,
    deadline: float | None,
) -> tuple[dict[WalkRequest, tuple[SubjectPage, list[str]]], int]:
    """Each request's first page, `CANDIDATE_CAP` subjects as the walk reads it, with its
    unlisted subjects (`_unlisted`), for each page holding at least `least` of them, and
    the count of reads that failed or passed `deadline`. `READ_CONCURRENCY` reads are in
    flight, and a page below `least` is let go as it lands."""

    def read(request: WalkRequest) -> tuple[SubjectPage, list[str]] | None:
        try:
            page = graph.node_subjects(
                request.dcid,
                property=request.property,
                filters=dict(request.filters),
                max_results=CANDIDATE_CAP,
                deadline=deadline,
            )
        except GraphReadError:
            return None
        return page, _unlisted(tables, page)

    pages: dict[WalkRequest, tuple[SubjectPage, list[str]]] = {}
    failed = 0
    with ThreadPoolExecutor(
        max_workers=READ_CONCURRENCY, thread_name_prefix="origin-catalogue-walk"
    ) as pool:
        for request, found in zip(requests, pool.map(read, requests), strict=True):
            if found is None:
                failed += 1
            elif len(found[1]) >= least:
                pages[request] = found
    return pages, failed


class _WalkReads:
    """The `walk` table as families are added to it (`hold`): the rows of every node held
    so far, sharing the rows of `tables`, and the labels of the nodes only they name."""

    def __init__(
        self,
        graph: _Counted,
        *,
        tables: ArcTables,
        carried_rows: Mapping[str, tuple[UnArc, ...]],
        carried_labels: Mapping[str, str | None],
        deadline: float | None,
    ) -> None:
        self._graph = graph
        self._tables = tables
        self._carried_rows = carried_rows
        self._carried_labels = carried_labels
        self._deadline = deadline
        self._builder = ArcTablesBuilder.holding(tables)
        self._walk = self._builder.table("walk")
        self._labels: dict[str, str | None] = {}
        self.rows_read = 0
        self.rows_carried = 0
        self.labels_read = 0

    def hold(self, subjects: Sequence[str]) -> bool:
        """Holds `subjects` in the `walk` table with the denominators their arcs name and
        the labels of the nodes only their rows name. Returns whether every read landed; a
        family whose read failed or passed the deadline holds nothing it added."""
        added: list[str] = []
        labelled: list[str] = []
        try:
            if self._deadline is not None and time.monotonic() >= self._deadline:
                return False
            frontier = [subject for subject in dict.fromkeys(subjects) if subject not in self._walk]
            while frontier:
                start = len(added)
                self._read(frontier, added)
                frontier = sorted(
                    {
                        arc.dcid
                        for node in added[start:]
                        for arc in self._walk[node]
                        if arc.property == DENOMINATOR_PROPERTY
                        and arc.dcid is not None
                        and self._tables.arcs(arc.dcid) is None
                        and arc.dcid not in self._walk
                    }
                )
            self._label(added, labelled)
        except GraphReadError:
            for node in added:
                self._builder.remove("walk", node)
            for target in labelled:
                del self._labels[target]
            return False
        return True

    def _read(self, nodes: Sequence[str], added: list[str]) -> None:
        fresh: list[str] = []
        for node in nodes:
            rows = self._carried_rows.get(node)
            if rows is None:
                fresh.append(node)
                continue
            self._builder.add_rows("walk", node, rows)
            added.append(node)
            self.rows_carried += 1
        for node, arcs in iter_node_arcs(self._graph, fresh, deadline=self._deadline):
            self._builder.add("walk", node, arcs)
            added.append(node)
            self.rows_read += 1

    def _label(self, nodes: Sequence[str], labelled: list[str]) -> None:
        targets = sorted(
            {
                arc.dcid
                for node in nodes
                for arc in self._walk[node]
                if arc.dcid is not None
                and arc.dcid not in self._tables.labels
                and arc.dcid not in self._labels
            }
        )
        fresh: list[str] = []
        for target in targets:
            if target in self._carried_labels:
                self._labels[target] = self._carried_labels[target]
                labelled.append(target)
            else:
                fresh.append(target)
        for target, label in iter_node_labels(self._graph, fresh, deadline=self._deadline):
            self._labels[target] = label
            labelled.append(target)
            self.labels_read += 1

    def build(self) -> ArcTables:
        """The arc tables with the `walk` table held so far."""
        return self._builder.build(labels={**self._tables.labels, **self._labels})


class _Counted:
    """`graph`, counting the reverse reads and `/v2/node` POSTs sent through it from every
    thread."""

    def __init__(self, graph: WalkGraph) -> None:
        self._graph = graph
        self._lock = threading.Lock()
        self.reverse_reads = 0
        self.node_requests = 0

    def post(self, path: str, payload: dict, *, deadline: float | None = None) -> dict:
        with self._lock:
            self.node_requests += 1
        return self._graph.post(path, payload, deadline=deadline)

    def node_subjects(
        self,
        dcid: str,
        *,
        property: str,
        filters: Mapping[str, str] | None = None,
        max_results: int,
        deadline: float | None = None,
    ) -> SubjectPage:
        with self._lock:
            self.reverse_reads += 1
        return self._graph.node_subjects(
            dcid, property=property, filters=filters, max_results=max_results, deadline=deadline
        )


__all__ = [
    "SELECTED_UNLISTED",
    "WalkGraph",
    "WalkTable",
    "family_requests",
    "read_walk_table",
]
