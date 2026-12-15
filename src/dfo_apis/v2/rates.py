"""The per-minute rate of `/v2`: a token bucket per caller and class, in process.

A caller's bucket for a class has room for as many tokens as that tier's per-minute rate of the
class (`x-limits`, read by `contract.minute_rates`), and refills continuously at that rate. A
request takes one token. With none left it answers `429 rate_limited`, whose `Retry-After` is
the whole seconds until a token is back. Route 8 takes from `build` and route 5 from `write`.

Buckets are keyed by the caller key (`callers.V2Caller.key`) and the class, so every anonymous
caller the service cannot name by address shares the `unresolved` bucket. Each instance counts
alone, so the contract's rates apply per instance.
"""

from __future__ import annotations

import math
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping
from enum import StrEnum

from dfo_apis.v2.callers import Tier, V2Caller
from dfo_apis.v2.contract import minute_rates
from dfo_apis.v2.problems import ProblemError

_MINUTE = 60.0
RATE_BUCKETS_MAX = 50_000
"""Buckets one instance keeps, evicting the least recently used beyond it. A bucket untouched
for a minute is full again, the same as no bucket, so an eviction loses a count only when
50,000 other caller and class pairs arrive within one minute, a flood the edge guard meets
first. A bucket and its key take about 280 bytes, so the map stays under 15 MiB."""


class RateClass(StrEnum):
    """The metered classes `/v2` counts per minute in process."""

    BUILD = "build"
    WRITE = "write"


class CallerRates:
    """The token buckets of one process, at most `max_buckets`.

    `rates` maps each tier to its per-minute rate of each class, the contract's by default.
    `clock` reads seconds on a monotonic clock.

    Raises:
        KeyError: `rates` gives some tier no per-minute rate of some `RateClass`.
    """

    def __init__(
        self,
        *,
        rates: Mapping[str, Mapping[str, int]] | None = None,
        clock: Callable[[], float] = time.monotonic,
        max_buckets: int = RATE_BUCKETS_MAX,
    ) -> None:
        source = minute_rates() if rates is None else rates
        self._per_minute = {
            (tier, rate_class): source[tier][rate_class]
            for tier in Tier
            for rate_class in RateClass
        }
        self._clock = clock
        self.max_buckets = max_buckets
        # Each bucket is kept as the moment it is full again: `interval` seconds past it for
        # each token taken, so it has tokens while that moment is less than a minute away.
        self._full_at: OrderedDict[tuple[str, RateClass], float] = OrderedDict()
        self._lock = threading.Lock()

    def admit(self, caller: V2Caller, rate_class: RateClass) -> None:
        """Take one token of `rate_class` from `caller`'s bucket.

        Raises:
            ProblemError: `429 rate_limited`, with `retry_after` the whole seconds until the
                bucket has a token, when it has none.
        """
        capacity = self._per_minute[caller.tier, rate_class]
        interval = _MINUTE / capacity
        key = (caller.key, rate_class)
        with self._lock:
            now = self._clock()
            full_at = self._full_at.get(key, now)
            after = max(full_at, now) + interval
            wait = after - now - _MINUTE
            if wait <= 0:
                self._full_at[key] = after
                self._full_at.move_to_end(key)
                if len(self._full_at) > self.max_buckets:
                    self._full_at.popitem(last=False)
                return
            self._full_at.move_to_end(key)
        raise ProblemError(
            "rate_limited",
            detail=f"The {caller.tier} rate of {rate_class} requests is {capacity} a minute.",
            retry_after=math.ceil(wait),
        )

    def __len__(self) -> int:
        return len(self._full_at)


__all__ = ["RATE_BUCKETS_MAX", "CallerRates", "RateClass"]
