"""The per-minute rate of a metered class, a token bucket kept in every instance.

A caller's bucket for a class starts with the tier's per-minute limit in tokens (`x-limits` in
the contract) and refills at that many tokens a minute. A request takes one token of its class,
and a version request that starts a build one of `build` too, given back when it writes no job
(`admission.Admission.take_build`). With none
left it answers `429 rate_limited`, with `Retry-After` until a token is back. The
`X-RateLimit-*` headers report a bucket: the limit, the whole tokens left, and the
whole seconds until the bucket is full again. During a scale-out a caller can briefly pass the
limit, since every instance keeps separate buckets.

Buckets are keyed by the keys of `ledger.caller_limits`, class, tier and limit. A request takes a
token of each of its caller's buckets or none, and the headers report the one with the least left.
A subject that calls in two tiers has the limit of each, and neither reads the other's bucket. Every
anonymous caller the service cannot name by address shares the `unresolved` bucket.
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
"""Buckets one instance keeps, evicting the least recently used beyond it. A bucket untouched
for a minute is full again, the same as no bucket, so an eviction loses a count only when
50,000 other buckets are used within one minute, a flood the edge guard meets
first. A bucket and its key take about 290 bytes, so the map stays under 15 MiB."""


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
    """Every caller's bucket of every metered class in this instance, at most `max_buckets`.
    `clock` reads integer nanoseconds on a monotonic clock.

    A bucket counts in nanoseconds scaled by its limit, so its key includes the limit. So a refill
    interval of a minute over the limit is exact and the boundary of a full bucket does not
    depend on the clock's origin."""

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
        """Take one token from the caller's bucket of `metered_class` and return the bucket's
        window after it.

        Raises:
            RateLimited: the bucket is empty.
        """
        return self._window(caller, metered_class, take=True)

    def check(self, caller: V2Caller, metered_class: str) -> Window:
        """The caller's window of `metered_class` as it stands, refusing as `take` would but
        taking no token, so a route can refuse an empty bucket before it takes anything else.

        Raises:
            RateLimited: the bucket is empty.
        """
        return self._window(caller, metered_class, take=False)

    def give_back(self, caller: V2Caller, metered_class: str) -> None:
        """Return a token `take` took to each of the caller's buckets of `metered_class`. A
        bucket that has refilled meanwhile stays full, and an evicted one is full already."""
        with self._lock:
            for bucket in _buckets(caller, metered_class):
                # A time already past reads as a full bucket (`_window`), so no token is added
                # above the limit.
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
    """The buckets that must each have a token for `caller`'s request of `metered_class`."""
    return [
        _Bucket(key, metered_class, caller.tier, limit)
        for key, limit in caller_limits(caller, metered_class, "minute")
        if limit is not None
    ]


def _counted(bucket: _Bucket, filling: int) -> Window:
    """The window of `bucket`, full again after `filling` scaled nanoseconds."""
    remaining = bucket.limit - -(-filling // _MINUTE_NS)
    return Window(
        limit=bucket.limit,
        used=bucket.limit - remaining,
        reset_seconds=_whole_seconds(filling, bucket.limit),
    )


def _whole_seconds(scaled: int, limit: int) -> int:
    """`scaled`, nanoseconds times `limit`, in whole seconds, rounded up."""
    return -(-scaled // (limit * _SECOND_NS))


__all__ = ["RATE_BUCKETS_MAX", "MinuteBuckets", "RateLimited"]
