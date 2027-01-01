"""Graph-generation snapshot for cache keys and lifetimes. Read once per computation, so a stale
result stays under a stale key.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from dfo_data_tools.platform.generation.config import (
    GRAPH_CACHE_MAX_AGE_SECONDS,
    GRAPH_CACHE_UNKNOWN_GENERATION_MAX_AGE_SECONDS,
)

UNKNOWN_KEY = "unknown"


@dataclass(frozen=True, slots=True)
class GenerationStamp:
    """`token` is `None` when unknown or stale."""

    token: str | None
    catalogue: str | None = None

    @property
    def key(self) -> str:
        """The catalogue joins an unknown token too, so requests on different builds never share an
        entry.
        """
        revision = self.token if self.token is not None else UNKNOWN_KEY
        return revision if self.catalogue is None else f"{revision}@{self.catalogue}"

    @property
    def max_age_s(self) -> float:
        return (
            float(GRAPH_CACHE_MAX_AGE_SECONDS)
            if self.token is not None
            else float(GRAPH_CACHE_UNKNOWN_GENERATION_MAX_AGE_SECONDS)
        )


UNKNOWN_STAMP = GenerationStamp(token=None)


def ttu_from_stamp_key(key: Any, value: Any, now: float) -> float:
    """`TLRUCache` expiry for keys starting with `stamp.key`, so lifetimes agree across caches."""
    stamp_key = key[0]
    unknown = stamp_key == UNKNOWN_KEY or stamp_key.startswith(f"{UNKNOWN_KEY}@")
    return now + GenerationStamp(token=None if unknown else stamp_key).max_age_s
