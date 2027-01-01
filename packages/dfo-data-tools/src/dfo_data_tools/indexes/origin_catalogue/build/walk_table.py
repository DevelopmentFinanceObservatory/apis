"""The member walk's table: the first page of large base families' reverse reads and the `->*` arcs
of their subjects that no other arc table has, so a cold walk does not read the mixer.

Pages are read every build, since an ingestion adds DFO variables to base families. A family that
fails or passes the deadline is left out whole and logged, which is safe because anything the build
lacks reads live. The `walk` table stays out of `ArcTables.arcs`, so it changes no family summary or
`held_arcs` answer. The public base graph publishes no revision, so its staleness is bounded by the
ISO week in the reuse key.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Collection, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, Protocol

from dfo_data_tools.datacommons.graph.errors import GraphReadError
from dfo_data_tools.datacommons.graph.wire.records import SubjectPage
from dfo_data_tools.indexes.origin_catalogue.tables.arc_tables import (
    DENOMINATOR_PROPERTY,
    ArcTables,
    ArcTablesBuilder,
    WalkPage,
    WalkPages,
)
from dfo_data_tools.indexes.origin_catalogue.tables.families import FamilyKey, summarise_table
from dfo_data_tools.indexes.origin_catalogue.tables.node_reads import (
    READ_CONCURRENCY,
    iter_node_arcs,
    iter_node_labels,
)
from dfo_data_tools.indexes.origin_catalogue.tables.origins import UN_ID_PREFIX
from dfo_data_tools.indexes.origin_catalogue.tables.schema import WalkRequest, WalkSelection
from dfo_data_tools.indexes.origin_catalogue.tables.un_mirror import UnArc
from dfo_data_tools.indexes.statvar_members.member_groups import CANDIDATE_CAP
from dfo_data_tools.indexes.statvar_members.reverse import reverse_request
from dfo_data_tools.indexes.statvar_members.types import FiveTuple

logger = logging.getLogger(__name__)

SELECTED_UNLISTED: Final[int] = 50
"""A family is selected when its page has more unlisted subjects than this, the most one
`node_arcs_many` read names, so its walk would send several reads.
"""

_NO_ROWS: Final[Mapping[str, tuple[UnArc, ...]]] = MappingProxyType({})
_NO_LABELS: Final[Mapping[str, str | None]] = MappingProxyType({})


class WalkGraph(Protocol):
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
    """`selection` records the requests chosen and whether a complete sweep chose them."""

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
    """One per distinct request. A family with no measured property, which the walk refuses, is left
    out.
    """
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
    """An empty field is absent, and an unresolved denominator names no value."""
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
    """`selection` is the published build's to reuse, `None` to sweep every family. Raises
    `ArcTablesError`. A failed read leaves its family out.
    """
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
        if reads.hold(request, unlisted):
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
    def read(request: WalkRequest) -> tuple[SubjectPage, list[str]] | None:
        try:
            page = graph.node_subjects(
                request.dcid,
                property=request.property,
                filters=dict(request.filters),
                max_results=CANDIDATE_CAP,
                deadline=deadline,
            )
        except GraphReadError as exc:
            _log_left_out(request, stage="page", error=exc)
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
        self._builder = ArcTablesBuilder()
        self._walk = self._builder.table("walk")
        self._labels: dict[str, str | None] = {}
        self.rows_read = 0
        self.rows_carried = 0
        self.labels_read = 0

    def hold(self, request: WalkRequest, subjects: Sequence[str]) -> bool:
        """A failed family adds and counts nothing."""
        if self._deadline is not None and time.monotonic() >= self._deadline:
            _log_left_out(request, stage="deadline", error=None)
            return False
        added: list[str] = []
        labelled: list[str] = []
        counts = _Counts()
        stage = "arcs"
        try:
            frontier = [subject for subject in dict.fromkeys(subjects) if subject not in self._walk]
            while frontier:
                start = len(added)
                self._read(frontier, added, counts)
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
            stage = "labels"
            self._label(added, labelled, counts)
        except GraphReadError as exc:
            for node in added:
                self._builder.remove("walk", node)
            for target in labelled:
                del self._labels[target]
            _log_left_out(request, stage=stage, error=exc)
            return False
        self.rows_read += counts.rows_read
        self.rows_carried += counts.rows_carried
        self.labels_read += counts.labels_read
        return True

    def _read(self, nodes: Sequence[str], added: list[str], counts: _Counts) -> None:
        fresh: list[str] = []
        for node in nodes:
            rows = self._carried_rows.get(node)
            if rows is None:
                fresh.append(node)
                continue
            self._builder.add_rows("walk", node, rows)
            added.append(node)
            counts.rows_carried += 1
        for node, arcs in iter_node_arcs(self._graph, fresh, deadline=self._deadline):
            self._builder.add("walk", node, arcs)
            added.append(node)
            counts.rows_read += 1

    def _label(self, nodes: Sequence[str], labelled: list[str], counts: _Counts) -> None:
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
            self._labels[target] = None if label is None else self._builder.string(label)
            labelled.append(target)
            counts.labels_read += 1

    def build(self) -> ArcTables:
        """Raises `ArcTablesError`."""
        walk = self._builder.table("walk")
        labels = {**self._tables.labels, **self._labels}
        return ArcTables(
            dfo=self._tables.dfo,
            base=self._tables.base,
            schema=self._tables.schema,
            walk={node: walk[node] for node in sorted(walk)},
            labels={node: labels[node] for node in sorted(labels)},
        )


@dataclass(slots=True)
class _Counts:
    rows_read: int = 0
    rows_carried: int = 0
    labels_read: int = 0


def _log_left_out(request: WalkRequest, *, stage: str, error: GraphReadError | None) -> None:
    logger.warning(
        "origin_catalogue_walk_family_left_out %s",
        json.dumps(
            {
                "dcid": request.dcid,
                "property": request.property,
                "filters": dict(request.filters),
                "stage": stage,
                "error_type": "DeadlinePassed" if error is None else type(error).__name__,
                "detail": "the walk stage's deadline passed" if error is None else str(error),
            }
        ),
    )


def budget_order(pages: WalkPages, arcs: ArcTables) -> list[WalkRequest]:
    """Removal order under the memory budget: fewest `walk` subjects first, so the family the table
    saves most goes last.
    """
    return sorted(
        pages.pages,
        key=lambda request: (
            sum(subject in arcs.walk for subject in pages.pages[request].subjects),
            request,
        ),
    )


def walk_without(
    arcs: ArcTables, pages: WalkPages, drop: Collection[WalkRequest]
) -> tuple[ArcTables, WalkPages]:
    """A kept family needs its page subjects, the denominators their arcs reach and their labels."""
    kept = {request: page for request, page in pages.pages.items() if request not in drop}
    needed: set[str] = set()
    frontier = [
        subject for page in kept.values() for subject in page.subjects if subject in arcs.walk
    ]
    while frontier:
        node = frontier.pop()
        if node in needed:
            continue
        needed.add(node)
        frontier.extend(
            arc.dcid
            for arc in arcs.walk[node]
            if arc.property == DENOMINATOR_PROPERTY
            and arc.dcid is not None
            and arc.dcid in arcs.walk
        )
    walk = {node: rows for node, rows in arcs.walk.items() if node in needed}
    named = {arc.dcid for rows in walk.values() for arc in rows if arc.dcid is not None}
    labels = {
        node: label for node, label in arcs.labels.items() if node in arcs.targets or node in named
    }
    return (
        ArcTables(dfo=arcs.dfo, base=arcs.base, schema=arcs.schema, walk=walk, labels=labels),
        WalkPages(pages=kept, ingestion=pages.ingestion),
    )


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
    "budget_order",
    "family_requests",
    "read_walk_table",
    "walk_without",
]
