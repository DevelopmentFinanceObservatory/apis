"""The observation facets one request has read, kept until the request ends.

A client's observation cache is small and shared by the process, so a later step of one request can
miss pairs an earlier step read.
"""

from __future__ import annotations

import contextvars
from collections.abc import Generator, Hashable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from threading import RLock
from typing import Final

from dfo_data_tools.datacommons.graph.wire.facets import Facet

REQUEST_FACETS_MAX_BYTES: Final[int] = 64 * 1024 * 1024
"""Bytes of facets one request keeps, enough for a question of ordinary breadth."""

PROCESS_FACETS_MAX_BYTES: Final[int] = 256 * 1024 * 1024
"""Bytes of facets all open requests of a process keep together."""

_PAIR_BYTES: Final[int] = 320
_FACET_BYTES: Final[int] = 480
_OBSERVATION_BYTES: Final[int] = 96
type Pair = tuple[str, str]


def _pair_bytes(facets: list[Facet]) -> int:
    """An upper estimate of one kept pair's memory."""
    return (
        _PAIR_BYTES
        + _FACET_BYTES * len(facets)
        + _OBSERVATION_BYTES * sum(len(facet.dates) for facet in facets)
    )


@dataclass
class FacetBudget:
    """Bytes of all open records together.

    `lock` is reentrant because the garbage collector can close a record on a thread that already
    has it.
    """

    max_bytes: int = PROCESS_FACETS_MAX_BYTES
    held: int = 0
    lock: RLock = field(default_factory=RLock, repr=False)


_PROCESS: Final = FacetBudget()


class RequestFacets:
    """One request's facets per pair, within `max_bytes` and the shared `budget`.

    A pair over a limit is left out. Once closed it keeps nothing, so work that outlives the request
    does not keep its facets.
    """

    def __init__(
        self, max_bytes: int = REQUEST_FACETS_MAX_BYTES, budget: FacetBudget = _PROCESS
    ) -> None:
        self._max_bytes = max_bytes
        self._budget = budget
        self._bytes = 0
        self._closed = False
        self._by_scope: dict[Hashable, dict[Pair, list[Facet]]] = {}

    @property
    def held_bytes(self) -> int:
        return self._bytes

    def get(self, scope: Hashable, pair: Pair) -> list[Facet] | None:
        """`None` when not kept. An empty list is a pair the graph answered with no facet."""
        return self._by_scope.get(scope, {}).get(pair)

    def keep(self, scope: Hashable, pairs: Mapping[Pair, list[Facet]]) -> None:
        sizes = {pair: _pair_bytes(facets) for pair, facets in pairs.items()}
        with self._budget.lock:
            if self._closed or not pairs:
                return
            kept = self._by_scope.setdefault(scope, {})
            for pair, facets in pairs.items():
                size = sizes[pair]
                if (
                    pair in kept
                    or self._bytes + size > self._max_bytes
                    or self._budget.held + size > self._budget.max_bytes
                ):
                    continue
                kept[pair] = facets
                self._bytes += size
                self._budget.held += size

    def close(self) -> None:
        with self._budget.lock:
            self._closed = True
            self._by_scope.clear()
            self._budget.held -= self._bytes
            self._bytes = 0


_bound: contextvars.ContextVar[RequestFacets | None] = contextvars.ContextVar(
    "dc_graph_request_facets", default=None
)


def request_facets() -> RequestFacets | None:
    return _bound.get()


@contextmanager
def keeping_request_facets() -> Generator[RequestFacets]:
    kept = RequestFacets()
    token = _bound.set(kept)
    try:
        yield kept
    finally:
        kept.close()
        _bound.reset(token)


__all__ = [
    "PROCESS_FACETS_MAX_BYTES",
    "REQUEST_FACETS_MAX_BYTES",
    "FacetBudget",
    "RequestFacets",
    "keeping_request_facets",
    "request_facets",
]
