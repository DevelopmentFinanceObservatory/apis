"""The per-minute rate of a metered class, a token bucket kept in every instance.

A request takes a token of each of its caller's buckets or none, and the headers report the one with
the least left. Every instance keeps separate buckets, so a caller can briefly pass the limit during
a scale-out.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from typing import NamedTuple

from dfo_apis.v2.callers import Tier, V2Caller
from dfo_apis.v2.limits.ledger import Window, caller_limits
from dfo_apis.v2.problems import ProblemError

_MINUTE_NS = 60 * 10**9
_SECOND_NS = 10**9
RATE_BUCKETS_MAX = 50_000
"""A bucket untouched for a minute is full again, the same as none, so an eviction loses a count
only when this many other buckets are used within one minute.
"""


class _Bucket(NamedTuple):
    key: str
    metered_class: str
    tier: Tier
    limit: int


class RateLimited(ProblemError):
    """The caller's bucket for a class is empty."""

    def __init__(self, *, metered_class: str, window: Window, retry_after: int) -> None:
        self.window = window
        super().__init__(
            "rate_limited",
            detail=f"this minute's {metered_class} allowance of {window.limit} is used",
            retry_after=retry_after,
            headers=window.headers(),
        )


class MinuteBuckets:
    """A bucket counts in nanoseconds scaled by its limit, which its key includes, so that a refill
    interval is exact.
    """

    def __init__(
        self,
        *,
        clock: Callable[[], int] = time.monotonic_ns,
        max_buckets: int = RATE_BUCKETS_MAX,
    ) -> None:
        self._clock = clock
        self.max_buckets = max_buckets
        self._buckets: OrderedDict[_Bucket, int] = OrderedDict()
        self._lock = threading.Lock()

    def take(self, caller: V2Caller, metered_class: str) -> Window:
        """Raises `RateLimited`."""
        return self._window(caller, metered_class, take=True)

    def check(self, caller: V2Caller, metered_class: str) -> Window:
        """Refuses as `take` would but takes no token. Raises `RateLimited`."""
        return self._window(caller, metered_class, take=False)

    def give_back(self, caller: V2Caller, metered_class: str) -> None:
        """A bucket that has refilled meanwhile stays full, and an evicted one is full already."""
        with self._lock:
            for bucket in _buckets(caller, metered_class):
                # A time already past reads as a full bucket (`_window`), so no token is added above
                # the limit.
                if (full_at := self._buckets.get(bucket)) is not None:
                    self._buckets[bucket] = full_at - _MINUTE_NS

    def _window(self, caller: V2Caller, metered_class: str, *, take: bool) -> Window:
        buckets = _buckets(caller, metered_class)
        with self._lock:
            clock = self._clock()
            # A bucket stores when it is full again, as nanoseconds scaled by its limit.
            # A token's cost is one minute's nanoseconds.
            filling = {
                bucket: max(self._buckets.get(bucket, 0) - clock * bucket.limit, 0)
                for bucket in buckets
            }
            short = {
                bucket: wait
                for bucket, left in filling.items()
                if (wait := left + _MINUTE_NS - _MINUTE_NS * bucket.limit) > 0
            }
            if take and not short:
                for bucket in buckets:
                    filling[bucket] += _MINUTE_NS
                    self._buckets[bucket] = clock * bucket.limit + filling[bucket]
            if take:
                for bucket in buckets:
                    if bucket in self._buckets:
                        self._buckets.move_to_end(bucket)
                while len(self._buckets) > self.max_buckets:
                    self._buckets.popitem(last=False)
        if short:
            # The bucket that is longest without a token is the one the caller waits for.
            tightest = max(short, key=lambda bucket: short[bucket] / bucket.limit)
            raise RateLimited(
                metered_class=metered_class,
                window=_counted(tightest, filling[tightest]),
                retry_after=_whole_seconds(short[tightest], tightest.limit),
            )
        windows = [_counted(bucket, left) for bucket, left in filling.items()]
        return min(windows, key=lambda window: (window.remaining, -window.reset_seconds))

    def __len__(self) -> int:
        return len(self._buckets)


def _buckets(caller: V2Caller, metered_class: str) -> list[_Bucket]:
    return [
        _Bucket(key, metered_class, caller.tier, limit)
        for key, limit in caller_limits(caller, metered_class, "minute")
        if limit is not None
    ]


def _counted(bucket: _Bucket, filling: int) -> Window:
    remaining = bucket.limit - -(-filling // _MINUTE_NS)
    return Window(
        limit=bucket.limit,
        used=bucket.limit - remaining,
        reset_seconds=_whole_seconds(filling, bucket.limit),
    )


def _whole_seconds(scaled: int, limit: int) -> int:
    """Rounded up."""
    return -(-scaled // (limit * _SECOND_NS))


__all__ = ["RATE_BUCKETS_MAX", "MinuteBuckets", "RateLimited"]
