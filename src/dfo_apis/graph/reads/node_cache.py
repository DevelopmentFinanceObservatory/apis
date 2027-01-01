"""Built node envelopes kept across requests.

A key names the generation stamp and every table build a node can read, and an entry is stored under
the builds its `built_from` names, so a table swapped during the build is not served as the old one.
One lock covers every operation, since `len` expires entries and the generation provider calls in
from its refresh thread.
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
    """`membership` is `None` where no membership authority has the dcid."""

    stamp: str
    code_index: str
    origin_catalogue: str | None
    coverage_index: str | None
    membership: str | None
    dcid: str


class NodeEntryCache:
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
        with self._lock:
            node = self._entries.get(key)
            if node is None:
                self._misses += 1
            else:
                self._hits += 1
            return node

    def put(self, key: NodeKey, node: NodeResponse) -> None:
        """Store nothing when the generation's stamp differs from `key.stamp`, since no lookup could
        reach it.
        """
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
        with self._lock:
            return {"hits": self._hits, "misses": self._misses, "entries": len(self._entries)}

    def clear(self) -> None:
        """Counters keep running."""
        with self._lock:
            self._entries.clear()
