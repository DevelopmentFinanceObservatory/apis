"""The per-minute rate of a metered class, a token bucket kept in each instance.

A caller's bucket for a class starts with the tier's per-minute limit in tokens (`x-limits` in
the contract) and refills at that many tokens a minute. A request takes one token. With none
left it answers `429 rate_limited`, with `Retry-After` until a token is back. Every answer
reports the bucket in the `X-RateLimit-*` headers: the limit, the whole tokens left, and the
whole seconds until the bucket is full again. During a scale-out a caller can briefly pass the
limit, since each instance keeps separate buckets.

Buckets are keyed by the caller key (`callers.V2Caller.key`) and the class, so every anonymous
caller the service cannot name by address shares the `unresolved` bucket.
"""

from __future__ import annotations

import math
import threading
import time
from collections import OrderedDict
from collections.abc import Callable

from dfo_apis.v2.callers import V2Caller
from dfo_apis.v2.contract import document
from dfo_apis.v2.limits.ledger import Window
from dfo_apis.v2.problems import ProblemError

RATE_BUCKETS_MAX = 50_000
"""Buckets one instance keeps, evicting the least recently used beyond it. A bucket untouched
for a minute is full again, the same as no bucket, so an eviction loses a count only when
50,000 other caller and class pairs arrive within one minute, a flood the edge guard meets
first. A bucket and its key take about 280 bytes, so the map stays under 15 MiB."""


def minute_limit(caller: V2Caller, metered_class: str) -> int:
    """The contract's per-minute limit of `metered_class` for the caller's tier."""
    return document()["x-limits"][caller.tier.value][metered_class]["minute"]


class RateLimited(ProblemError):
    """The caller's bucket for a class is empty."""

    def __init__(self, *, metered_class: str, window: Window, retry_after: int) -> None:
        self.window = window
        super().__init__(
            "rate_limited",
            detail=f"this caller has used this minute's {metered_class} allowance",
            retry_after=retry_after,
            headers=window.headers(),
        )


class MinuteBuckets:
    """Every caller's bucket of every metered class in this instance, at most `max_buckets`.
    `clock` reads seconds on a monotonic clock."""

    def __init__(
        self,
        *,
        clock: Callable[[], float] = time.monotonic,
        max_buckets: int = RATE_BUCKETS_MAX,
    ) -> None:
        self._clock = clock
        self.max_buckets = max_buckets
        self._buckets: OrderedDict[tuple[str, str], float] = OrderedDict()
        self._lock = threading.Lock()

    def take(self, caller: V2Caller, metered_class: str) -> Window:
        """Take one token from the caller's bucket of `metered_class` and return the bucket's
        window after it.

        Raises:
            RateLimited: the bucket is empty.
        """
        limit = minute_limit(caller, metered_class)
        interval = 60 / limit
        key = (caller.key, metered_class)
        with self._lock:
            now = self._clock()
            # Each bucket is kept as the moment it is full again: `interval` seconds past it
            # for each token taken, so it has a token while that moment is under a minute away.
            full_at = max(self._buckets.get(key, now), now)
            after = full_at + interval
            wait = after - now - 60
            self._buckets[key] = full_at
            self._buckets.move_to_end(key)
            if len(self._buckets) > self.max_buckets:
                self._buckets.popitem(last=False)
            if wait > 0:
                raise RateLimited(
                    metered_class=metered_class,
                    window=_window(limit, full_at - now, interval),
                    retry_after=max(1, math.ceil(wait)),
                )
            self._buckets[key] = after
            return _window(limit, after - now, interval)

    def __len__(self) -> int:
        return len(self._buckets)


def _window(limit: int, debt: float, interval: float) -> Window:
    """The window of a bucket `debt` seconds short of full, `interval` seconds a token."""
    return Window(limit=limit, used=math.ceil(debt / interval), reset_seconds=math.ceil(debt))


__all__ = ["RATE_BUCKETS_MAX", "MinuteBuckets", "RateLimited", "minute_limit"]
