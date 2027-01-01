from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import cachetools

from dfo_data_tools.platform.generation.stamp import ttu_from_stamp_key


@dataclass
class CacheCounters:
    hits: int = 0
    misses: int = 0


def stamped_cache(size: int, timer: Callable[[], float]) -> cachetools.TLRUCache | None:
    if size <= 0:
        return None
    return cachetools.TLRUCache(maxsize=size, ttu=ttu_from_stamp_key, timer=timer)
