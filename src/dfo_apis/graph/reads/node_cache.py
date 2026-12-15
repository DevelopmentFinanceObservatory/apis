"""Built node envelopes kept across requests, so a repeated node read skips the graph reads.

An entry keys on the generation stamp key, the build of every table a node can read and the
dcid (`NodeKey`). A request looks an entry up under the builds it sees before its read. An entry
is stored under the builds its `built_from` names, and the request's builds for the tables
it did not read, so a table swapped while the entry was built stores it where only a request
that sees the new build finds it. `put` stores nothing when the generation's current stamp key is
different from the cache key, so lookups under the new stamp cannot reach that entry. Entries expire
with their stamp's lifetime (`dfo_data_tools.platform.generation.stamp.ttu_from_stamp_key`).

Requests call `get` and `put` on the event loop, and the generation provider calls `stats` and
`clear` on its refresh thread. `TLRUCache.__len__` expires entries, so a read of the size
mutates the cache; one lock covers every operation on the entries and the counters, so any
thread may call any of them. The graph lifespan registers the cache with the provider as
`graph_api.node_entries`.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Mapping
from typing import NamedTuple

from cachetools import TLRUCache

from dfo_apis.graph.config import GRAPH_NODE_ENTRY_CACHE_SIZE
from dfo_apis.graph.nodes.node_models import NodeResponse
from dfo_data_tools.platform.generation.protocol import GenerationProvider
from dfo_data_tools.platform.generation.provider import UNKNOWN_GENERATION
from dfo_data_tools.platform.generation.stamp import ttu_from_stamp_key


class NodeKey(NamedTuple):
    """The generation stamp key, the build of each table a node can read, and the dcid.
    `membership` is the version of the membership authority that has the dcid, `None` where
    none does. `dfo_data_tools.indexes.origin_catalogue` and `coverage_index` are `None` where the surface serves none.
    The table fields include the names `built_from` gives them."""

    stamp: str
    code_index: str
    origin_catalogue: str | None
    coverage_index: str | None
    membership: str | None
    dcid: str


class NodeEntryCache:
    """At most `maxsize` built node envelopes, each expiring with its generation stamp.
    `generation` supplies the current stamp key that `put` compares with the key's."""

    def __init__(
        self,
        *,
        generation: GenerationProvider = UNKNOWN_GENERATION,
        maxsize: int = GRAPH_NODE_ENTRY_CACHE_SIZE,
        timer: Callable[[], float] = time.monotonic,
    ) -> None:
        self._entries: TLRUCache[NodeKey, NodeResponse] = TLRUCache(
            maxsize=maxsize, ttu=ttu_from_stamp_key, timer=timer
        )
        self._generation = generation
        self._hits = 0
        self._misses = 0
        self._lock = threading.Lock()

    def get(self, key: NodeKey) -> NodeResponse | None:
        """The live envelope under `key`, counting a hit, or `None`, counting a miss."""
        with self._lock:
            node = self._entries.get(key)
            if node is None:
                self._misses += 1
            else:
                self._hits += 1
            return node

    def put(self, key: NodeKey, node: NodeResponse) -> None:
        """Store `node`, looked up under `key`, with each build its `built_from` names in place
        of `key`'s. Store nothing when the generation's stamp differs from `key.stamp`."""
        # The provider asks callers to read the stamp outside their locks.
        if self._generation.stamp().key != key.stamp:
            return
        built = node.built_from
        stored = key._replace(
            code_index=built.get("code_index", key.code_index),
            origin_catalogue=built.get("origin_catalogue", key.origin_catalogue),
            coverage_index=built.get("coverage_index", key.coverage_index),
            membership=built.get("membership", key.membership),
        )
        with self._lock:
            self._entries[stored] = node

    def stats(self) -> Mapping[str, int]:
        """Hit and miss counters and the current entry count."""
        with self._lock:
            return {"hits": self._hits, "misses": self._misses, "entries": len(self._entries)}

    def clear(self) -> None:
        """Drop every entry. Counters keep running."""
        with self._lock:
            self._entries.clear()
