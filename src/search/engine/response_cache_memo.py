"""Bounded in-process memo of resubmitted identities' regions, the response cache's part memo.

A `dataset_resubmit` request re-resolves every part of an answer, so on a website edit each
untouched identity part repeats the resolution it ran on the request before. The memo stores
each identity entry's region under `response_cache_keys.part_memo_key`, and a hit costs a
lookup. Stored regions have no task and no relaunch closure
(`result.without_relaunches`). A hit binds the closures over the request it serves.
The memo keeps the in-memory objects, so private attributes on a Spec survive a hit.

Each entry is weighed once, when it is stored, by the heap occupied by its region (`region_bytes`),
and entries expire with the generation stamp they were resolved under. Requests call `get` and
`put` on the event loop, and the generation provider calls `stats` on its refresh thread.
`TLRUCache.__len__` and `currsize` expire entries, so reading the size mutates the store; one
lock covers every operation on the store and the counters.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import BuiltinFunctionType, FunctionType, MethodType, ModuleType

import cachetools

import dfo_apis.search.runtime.config as config  # module-attribute access for runtime-resolved values
from dfo_apis.search.runtime.budgets.heap_weight import heap_bytes
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import MeasureIndex
from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
from dfo_data_tools.materialise.facets.facet_profile import FacetProfileCache
from dfo_data_tools.platform.generation.stamp import ttu_from_stamp_key
from search.engine.region.result import RegionResult

# Objects a region refers to that the process references independently of it: classes, modules and
# functions, the process-wide code, measure and coverage indexes, and the process's facet
# profile cache. A region reaches the coverage index through `RegionResult.served_filter`.
# The memo key includes the coverage stamp, so a hit reads the same index. A plan at one
# place reaches the profile cache through its probes' `PendingBreadth`, and the cache leads
# to the source catalogue. A profile an election has read is weighed with the region, since
# the cache can evict it first.
_SHARED = (
    type,
    ModuleType,
    FunctionType,
    BuiltinFunctionType,
    MethodType,
    CodeIndex,
    MeasureIndex,
    CoverageIndex,
    FacetProfileCache,
)


def region_bytes(region: RegionResult, *, limit: int | None = None) -> int:
    """The memory reachable from `region`, measured as `sys.getsizeof` summed over every object reachable from
    it once, through `gc.get_referents`, apart from the objects shared with the process independently of it
    (`_SHARED`). It counts the Specs and everything kept beside them for a hit and a
    same-shape fold, such as the served members, read plans, member population and
    `promote_relaunch`. Any other object the region shares, such as a string also
    referenced by an index, counts in full, so the weight errs high. The walk stops once the total passes
    `limit`, returning a total over it, so weighing a region the memo refuses does not cost any more
    than weighing one it keeps.

    A plan keeps the groups and dates it reads after the region is stored (`PairPlan.held`,
    `PlanSeries.point_dates`, `PlanSeries.group_dates`), which this weight leaves out.
    Weighed before and after a region of one plan of 100 one-facet series is read under its
    window and under every date, they add 43% where each series has 65 dates (0.47 to
    0.67 MB) and 156% where each has one (0.08 to 0.20 MB). Of that, `group_dates` is 664
    bytes a series. A bulk plan keeps its coverage rows (`PairRows`), whose lookup adds about
    140 bytes per variable and facet read, or 2.8 KB over the 20 groups of 20,000 rows, on a
    region of 1.86 MB."""
    return heap_bytes(region, shared=_SHARED, limit=limit)


@dataclass(frozen=True, slots=True)
class _Entry:
    region: RegionResult
    size: int


def _entry_bytes(entry: _Entry) -> int:
    return entry.size


class PartMemo:
    """Least-recently-used memo of stored regions, bounded by their weight in bytes.

    `max_bytes` bounds the total stored bytes and defaults to
    `SEARCH_RESPONSE_CACHE_MEMO_MAX_BYTES`. `0` turns the memo off. A region over
    `max_entry_bytes` (`SEARCH_RESPONSE_CACHE_MEMO_MAX_ENTRY_BYTES`) is served and not kept, so
    one large part cannot evict the rest. Keys are `(stamp key, memo key)`, so each entry
    expires with its generation stamp's lifetime (`ttu_from_stamp_key`)."""

    def __init__(
        self,
        *,
        max_bytes: int | None = None,
        max_entry_bytes: int | None = None,
        timer: Callable[[], float] = time.monotonic,
    ) -> None:
        settings = config.settings()
        self._max_bytes = settings.response_cache_memo_max_bytes if max_bytes is None else max_bytes
        self._max_entry_bytes = min(
            settings.response_cache_memo_max_entry_bytes
            if max_entry_bytes is None
            else max_entry_bytes,
            self._max_bytes,
        )
        self._store: cachetools.TLRUCache[tuple[str, str], _Entry] = cachetools.TLRUCache(
            maxsize=self._max_bytes, ttu=ttu_from_stamp_key, timer=timer, getsizeof=_entry_bytes
        )
        self._hits = 0
        self._misses = 0
        self._oversized = 0
        self._lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        return self._max_bytes > 0

    def get(self, stamp_key: str, key: str) -> RegionResult | None:
        """Return the live region under `key` or `None`. A hit becomes most recently used."""
        with self._lock:
            entry = self._store.get((stamp_key, key))
            if entry is None:
                self._misses += 1
                return None
            self._hits += 1
            return entry.region

    def put(self, stamp_key: str, key: str, region: RegionResult) -> None:
        """Store `region`, weighed once by `region_bytes`, unless it exceeds the per-entry
        cap."""
        size = region_bytes(region, limit=self._max_entry_bytes)
        with self._lock:
            if size > self._max_entry_bytes:
                self._oversized += 1
                return
            self._store[(stamp_key, key)] = _Entry(region=region, size=size)

    def stats(self) -> Mapping[str, int]:
        """Hit, miss and oversized counts, the entry count and the bytes stored."""
        with self._lock:
            return {
                "hits": self._hits,
                "misses": self._misses,
                "oversized": self._oversized,
                "entries": len(self._store),
                "bytes": int(self._store.currsize),
            }

    def clear(self) -> None:
        """Drop every entry. Run on the event loop, where a refresh thread schedules it."""
        with self._lock:
            self._store.clear()
