"""Reads `/v2/node` arcs and subjects of many nodes, working round two upstream faults.

The UN front door refuses some POSTs by their text (an HTML 403), so a refused batch is read again
in halves. A read naming several nodes can omit one or answer it empty, so only a read naming one
node alone is trusted to say it has no arcs.

Faults raise `NodeReadFault`; the mixer reads (`iter_node_arcs`, `iter_node_labels`) raise
`GraphReadError`.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Final, Literal, Protocol

from dfo_data_tools.datacommons.graph.errors import (
    GraphReadError,
)
from dfo_data_tools.datacommons.graph.transport import (
    FrontDoorRefused,
)
from dfo_data_tools.datacommons.graph.wire.arc_spec import (
    NAME_ARC,
)
from dfo_data_tools.datacommons.graph.wire.arcs import (
    label_or_self_name,
)

READ_CONCURRENCY: Final[int] = 4
NODES_PER_REQUEST: Final[int] = 25
"""A `->*` answer pages at about 500 arc targets, and a variable has up to about 15."""

_NODE_PATH: Final[str] = "/v2/node"

_LABEL_NODES_PER_REQUEST: Final[int] = 500
MAX_PAGES: Final[int] = 400
STALLED_PAGE_LIMIT: Final[int] = 3
"""Consecutive pages that add nothing before a read counts as stalled."""

REPEATED_PAGE_WAITS_SECONDS: Final[tuple[float, ...]] = (1.0, 2.0, 4.0)
"""The graph sometimes repeats a page token and answers correctly a moment later."""

_RATE_LIMITED: Final[int] = 429
_RATE_LIMIT_WAITS_SECONDS: Final[tuple[float, ...]] = (10.0, 30.0, 60.0)
"""The UN front door answers HTTP 429 after tens of thousands of requests in an hour."""

type NodeReadFaultKind = Literal["un_enumeration_stalled", "un_node_omitted", "un_read_refused"]


class NodeGraph(Protocol):
    def post(self, path: str, payload: dict, *, deadline: float | None = None) -> dict: ...


class NodeReadFault(Exception):
    """A read that cannot be answered whole: `subject` is the node at fault."""

    def __init__(self, kind: NodeReadFaultKind, subject: str, detail: str) -> None:
        super().__init__(detail)
        self.kind: NodeReadFaultKind = kind
        self.subject = subject
        self.detail = detail


class _NotAdvancing(Exception):
    """A paged read stopped advancing or passed `MAX_PAGES`."""


class _Refused(Exception):
    """The UN front door refused a `/v2/node` POST by its text."""


@dataclass
class NodeRun:
    graph: NodeGraph
    pool: ThreadPoolExecutor
    deadline: float | None
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _requests: int = 0
    _page_retries: int = 0
    _strings: dict[str, str] = field(default_factory=dict)

    def post(self, payload: dict) -> dict:
        """One `/v2/node` read, retrying HTTP 429. Raises `_Refused` for a front door refusal."""
        waits = iter(_RATE_LIMIT_WAITS_SECONDS)
        while True:
            with self._lock:
                self._requests += 1
            try:
                return self.graph.post(_NODE_PATH, payload, deadline=self.deadline)
            except GraphReadError as exc:
                if isinstance(exc.__cause__, FrontDoorRefused):
                    raise _Refused from exc
                wait = next(waits, None)
                if exc.upstream_status != _RATE_LIMITED or wait is None:
                    raise
            time.sleep(wait)

    def page(self, payload: dict, given: set[str]) -> dict:
        """One page, requested again while it repeats a token in `given`. Raises `_NotAdvancing`."""
        waits = iter(REPEATED_PAGE_WAITS_SECONDS)
        while True:
            body = self.post(payload)
            if body.get("nextToken") not in given:
                return body
            wait = next(waits, None)
            if wait is None or (
                self.deadline is not None and time.monotonic() + wait >= self.deadline
            ):
                raise _NotAdvancing
            with self._lock:
                self._page_retries += 1
            time.sleep(wait)

    def requests(self) -> int:
        with self._lock:
            return self._requests

    def page_retries(self) -> int:
        with self._lock:
            return self._page_retries

    def map[T, R](self, read: Callable[[T], R], items: Sequence[T]) -> Iterator[R]:
        """In input order. Each result is released once yielded, and a failure cancels unstarted
        reads.
        """
        futures = deque(self.pool.submit(read, item) for item in items)
        try:
            while futures:
                yield futures.popleft().result()
        finally:
            for future in futures:
                future.cancel()

    def string(self, value: str) -> str:
        return self._strings.setdefault(value, value)


def chunks[T](items: Sequence[T], size: int = NODES_PER_REQUEST) -> list[Sequence[T]]:
    return [items[i : i + size] for i in range(0, len(items), size)]


def _halving[R](
    read: Callable[[Sequence[str]], dict[str, R]], nodes: Sequence[str], arc: str
) -> dict[str, R]:
    """`read(nodes)`, reading in halves when the front door refuses. The halves run in the calling
    worker, since waiting on the pool from inside it can take every worker.
    """
    try:
        return read(nodes)
    except _Refused:
        if len(nodes) == 1:
            raise NodeReadFault(
                "un_read_refused",
                nodes[0],
                f"the UN front door refused a {_NODE_PATH} read of {arc} of {nodes[0]}",
            ) from None
    middle = len(nodes) // 2
    return {**_halving(read, nodes[:middle], arc), **_halving(read, nodes[middle:], arc)}


def _stalled(node: str, arc: str) -> NodeReadFault:
    return NodeReadFault(
        "un_enumeration_stalled",
        node,
        f"the graph stopped advancing while paging {arc} of {node}",
    )


def _omitted(node: str, arc: str) -> NodeReadFault:
    return NodeReadFault(
        "un_node_omitted",
        node,
        f"the graph left {node} out of a {_NODE_PATH} read of {arc} naming it alone",
    )


def _subjects_paged(
    run: NodeRun, nodes: Sequence[str], property: str
) -> dict[str, dict[str, None]]:
    found: dict[str, dict[str, None]] = {node: {} for node in nodes}
    tokens: set[str] = set()
    token: str | None = None
    idle_pages = 0
    for _ in range(MAX_PAGES):
        payload: dict = {"nodes": list(nodes), "property": f"<-{property}"}
        if token is not None:
            payload["nextToken"] = token
        body = run.page(payload, tokens)
        before = sum(len(subjects) for subjects in found.values())
        data = body.get("data") or {}
        for node in nodes:
            arcs = (data.get(node) or {}).get("arcs") or {}
            for entry in (arcs.get(property) or {}).get("nodes", []):
                if entry.get("dcid"):
                    found[node][run.string(entry["dcid"])] = None
        token = body.get("nextToken")
        if token is None:
            return found
        idle_pages = (
            idle_pages + 1 if sum(len(subjects) for subjects in found.values()) == before else 0
        )
        if idle_pages >= STALLED_PAGE_LIMIT:
            raise _NotAdvancing
        tokens.add(token)
    raise _NotAdvancing


def read_subjects(run: NodeRun, nodes: Sequence[str], property: str) -> dict[str, tuple[str, ...]]:
    """Every `<-property` subject of each node. A batch that stops advancing is read again one node
    at a time.
    """
    arc = f"<-{property}"

    def read(chunk: Sequence[str]) -> dict[str, dict[str, None]]:
        try:
            return _subjects_paged(run, chunk, property)
        except _NotAdvancing:
            if len(chunk) == 1:
                raise _stalled(chunk[0], arc) from None
        found: dict[str, dict[str, None]] = {}
        for node in chunk:
            try:
                found.update(_subjects_paged(run, [node], property))
            except _NotAdvancing:
                raise _stalled(node, arc) from None
        return found

    subjects: dict[str, tuple[str, ...]] = {}
    for found in run.map(lambda chunk: _halving(read, chunk, arc), chunks(nodes)):
        subjects.update({node: tuple(dcids) for node, dcids in found.items()})
    return subjects


def _arc_pages(run: NodeRun, node: str, first: dict, arc: str) -> dict[str, list[dict]]:
    merged: dict[str, list[dict]] = {}
    tokens: set[str] = set()
    body = first
    for _ in range(MAX_PAGES):
        arcs = ((body.get("data") or {}).get(node) or {}).get("arcs") or {}
        for property, targets in arcs.items():
            merged.setdefault(property, []).extend(targets.get("nodes", []))
        token = body.get("nextToken")
        if token is None:
            return merged
        tokens.add(token)
        try:
            body = run.page({"nodes": [node], "property": arc, "nextToken": token}, tokens)
        except _NotAdvancing:
            break
    raise _stalled(node, arc)


def read_arcs(
    run: NodeRun, nodes: Sequence[str], arc: str = "->*", *, reread_empty: bool = True
) -> dict[str, dict[str, list[dict]]]:
    """Each node's `arc` targets by property.

    A node that a batch omits, or answers empty unless `reread_empty` is false, is read again alone.
    """
    return _halving(lambda chunk: _arcs_read(run, chunk, arc, reread_empty), nodes, arc)


def _arcs_read(
    run: NodeRun, nodes: Sequence[str], arc: str, reread_empty: bool
) -> dict[str, dict[str, list[dict]]]:
    body = run.post({"nodes": list(nodes), "property": arc})
    if body.get("nextToken") is not None:
        if len(nodes) == 1:
            return {nodes[0]: _arc_pages(run, nodes[0], body, arc)}
        middle = len(nodes) // 2
        return {
            **read_arcs(run, nodes[:middle], arc, reread_empty=reread_empty),
            **read_arcs(run, nodes[middle:], arc, reread_empty=reread_empty),
        }
    data = body.get("data") or {}
    if len(nodes) == 1 and nodes[0] not in data:
        raise _omitted(nodes[0], arc)
    found = {node: _answered_arcs(data.get(node)) for node in nodes}
    if len(nodes) > 1:
        for node in nodes:
            if node not in data or (reread_empty and not found[node]):
                found.update(read_arcs(run, [node], arc))
    return found


def _answered_arcs(answer: Mapping | None) -> dict[str, list[dict]]:
    return {
        property: targets.get("nodes", [])
        for property, targets in ((answer or {}).get("arcs") or {}).items()
    }


def _labels(run: NodeRun, nodes: Sequence[str]) -> dict[str, str | None]:
    found: dict[str, str | None] = {}
    for node, arcs in read_arcs(run, nodes, NAME_ARC).items():
        names = [value for entry in arcs.get("name", ()) if (value := entry.get("value"))]
        label = label_or_self_name(names, node)
        found[node] = None if label is None else run.string(label)
    return found


def iter_node_arcs(
    graph: NodeGraph,
    nodes: Sequence[str],
    *,
    deadline: float | None = None,
    arc: str = "->*",
    per_request: int = NODES_PER_REQUEST,
    reread_empty: bool = True,
) -> Iterator[tuple[str, dict[str, dict[str, list[dict]]]]]:
    """Each node with its arcs from our mixer, in order, `{}` for none, by `read_arcs`' rules.

    Raises:
        GraphReadError: a read fails, the deadline passes or a node cannot be read whole.
    """
    with ThreadPoolExecutor(max_workers=READ_CONCURRENCY) as pool:
        run = NodeRun(graph=graph, pool=pool, deadline=deadline)
        try:
            for read in run.map(
                lambda chunk: read_arcs(run, chunk, arc, reread_empty=reread_empty),
                chunks(list(nodes), per_request),
            ):
                for node, arcs in read.items():
                    yield node, {property: {"nodes": targets} for property, targets in arcs.items()}
        except NodeReadFault as exc:
            raise GraphReadError(exc.detail) from exc


def iter_node_labels(
    graph: NodeGraph, nodes: Sequence[str], *, deadline: float | None = None
) -> Iterator[tuple[str, str | None]]:
    """Each node with its label as `GraphClient.node_label` picks it, `None` for no name.

    Raises:
        GraphReadError: a read fails, the deadline passes or a node cannot be read whole.
    """
    with ThreadPoolExecutor(max_workers=READ_CONCURRENCY) as pool:
        run = NodeRun(graph=graph, pool=pool, deadline=deadline)
        try:
            for found in run.map(
                lambda chunk: _labels(run, chunk), chunks(list(nodes), _LABEL_NODES_PER_REQUEST)
            ):
                yield from found.items()
        except NodeReadFault as exc:
            raise GraphReadError(exc.detail) from exc


__all__ = [
    "MAX_PAGES",
    "NODES_PER_REQUEST",
    "READ_CONCURRENCY",
    "REPEATED_PAGE_WAITS_SECONDS",
    "STALLED_PAGE_LIMIT",
    "NodeGraph",
    "NodeReadFault",
    "NodeReadFaultKind",
    "NodeRun",
    "chunks",
    "iter_node_arcs",
    "iter_node_labels",
    "read_arcs",
    "read_subjects",
]
