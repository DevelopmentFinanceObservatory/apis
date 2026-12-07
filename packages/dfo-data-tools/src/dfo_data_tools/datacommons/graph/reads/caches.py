from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import cachetools

from dfo_data_tools.platform.generation.stamp import ttu_from_stamp_key


@dataclass
class _CacheCounters:
    """Process-lifetime hit and miss counters for one cache. `clear()` leaves them unchanged."""

    hits: int = 0
    misses: int = 0


def stamped_cache(size: int, timer: Callable[[], float]) -> cachetools.TLRUCache | None:
    """A cache of `size` entries keyed by generation stamp, each entry living as long as its
    stamp's lifetime (`ttu_from_stamp_key`) on `timer`, or `None` when `size` is 0."""
    if size <= 0:
        return None
    return cachetools.TLRUCache(maxsize=size, ttu=ttu_from_stamp_key, timer=timer)
