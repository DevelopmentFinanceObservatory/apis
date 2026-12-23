"""The observation facets one request has read, kept until the request ends.

A client's observation cache has 512 pairs, shared by every request of the process, and one
question can read tens of thousands, so a step can ask again for a pair an earlier step of
the same request read. Search binds a `RequestFacets` for each request with
`keeping_request_facets`, and the `reads.observations.ObservationReads` of a client with an
observation cache keeps in it every pair it returns. The record is found through the reading
thread's context, as `read_tally` describes.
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
"""The bytes of facets one request keeps, as `_pair_bytes` counts them. A question reading
two variable families at every country with every date keeps 37 MiB, so a question of ordinary
breadth fits."""

PROCESS_FACETS_MAX_BYTES: Final[int] = 256 * 1024 * 1024
"""The bytes of facets all open requests of a process keep together, about seven questions
of 37 MiB at once."""

_PAIR_BYTES: Final[int] = 320
"""One pair's key, its table slot and its list."""

_FACET_BYTES: Final[int] = 480
"""One facet without its dates and values."""

_OBSERVATION_BYTES: Final[int] = 96
"""One date and one value, with their slots in the facet's tuples."""

type Pair = tuple[str, str]
"""A `StatVar` and an entity."""


def _pair_bytes(facets: list[Facet]) -> int:
    """An upper estimate of the memory one kept pair takes, from the lengths of its lists.
    The constants are about 15% over what `tracemalloc` measures on parsed facets."""
    return (
        _PAIR_BYTES
        + _FACET_BYTES * len(facets)
        + _OBSERVATION_BYTES * sum(len(facet.dates) for facet in facets)
    )


@dataclass
class FacetBudget:
    """The bytes every open record of a process holds together, at most `max_bytes`. `lock`
    guards `held` and each record that draws on it. It is reentrant because the garbage
    collector can close a record on a thread that already holds it."""

    max_bytes: int = PROCESS_FACETS_MAX_BYTES
    held: int = 0
    lock: RLock = field(default_factory=RLock, repr=False)


_PROCESS: Final = FacetBudget()


class RequestFacets:
    """The facets of each pair one request has read, by the scope that read them, at most
    `max_bytes` in all and within what `budget` has left. A pair over either limit is
    left out, and a later step reads it from the graph. Any thread may use it. Once closed it
    is empty and keeps nothing, so work that outlives the request does not hold its facets."""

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
        """The bytes kept so far, at most `max_bytes`."""
        return self._bytes

    def get(self, scope: Hashable, pair: Pair) -> list[Facet] | None:
        """The facets kept for `pair` under `scope`, `None` when it has none kept. An empty
        list is a pair the graph answered with no facet."""
        return self._by_scope.get(scope, {}).get(pair)

    def keep(self, scope: Hashable, pairs: Mapping[Pair, list[Facet]]) -> None:
        """Keep the pairs not yet kept under `scope`, in order, each while it fits."""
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
        """Drop every pair, give its bytes back to the budget, and keep no more."""
        with self._budget.lock:
            self._closed = True
            self._by_scope.clear()
            self._budget.held -= self._bytes
            self._bytes = 0


_bound: contextvars.ContextVar[RequestFacets | None] = contextvars.ContextVar(
    "dc_graph_request_facets", default=None
)


def request_facets() -> RequestFacets | None:
    """The record bound to the current request, `None` outside one."""
    return _bound.get()


@contextmanager
def keeping_request_facets() -> Generator[RequestFacets]:
    """Bind a fresh record for the block and every task and thread its context reaches, and
    close it when the block ends, however it ends."""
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
