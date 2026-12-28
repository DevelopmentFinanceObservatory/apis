"""The per-minute rate of a metered class, a token bucket kept in every instance.

A caller's bucket for a class starts with the tier's per-minute limit in tokens (`x-limits` in
the contract) and refills at that many tokens a minute. A request takes one token of its class,
and a version request that starts a build one of `build` too, given back when it writes no job
(`admission.Admission.take_build`). With none
left it answers `429 rate_limited`, with `Retry-After` until a token is back. The
`X-RateLimit-*` headers report a bucket: the limit, the whole tokens left, and the
whole seconds until the bucket is full again. During a scale-out a caller can briefly pass the
limit, since every instance keeps separate buckets.

Buckets are keyed by the caller keys (`callers.V2Caller.count_keys`), class, tier and limit. A
subject that calls in two tiers has the allowance of each, and neither reads the other's bucket. Every
anonymous caller the service cannot name by address shares the `unresolved` bucket.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from collections.abc import Callable

from dfo_apis.contract import document
from dfo_apis.v2.callers import Tier, V2Caller
from dfo_apis.v2.limits.ledger import CALL_CLASS, Window, account_limit
from dfo_apis.v2.problems import ProblemError

_MINUTE_NS = 60 * 10**9
_SECOND_NS = 10**9
RATE_BUCKETS_MAX = 50_000
"""Buckets one instance keeps, evicting the least recently used beyond it. A bucket untouched
for a minute is full again, the same as no bucket, so an eviction loses a count only when
50,000 other buckets are used within one minute, a flood the edge guard meets
first. A bucket and its key take about 290 bytes, so the map stays under 15 MiB."""


def minute_limit(caller: V2Caller, metered_class: str) -> int:
    """The per-minute limit of `metered_class` for the caller: the contract's for its tier,
    raised for an account with a higher limit of its own (`ledger.account_limit`). `call` is
    the account's own limit, when it has one."""
    published = document()["x-limits"][caller.tier.value][metered_class]["minute"]
    if metered_class == CALL_CLASS and caller.keyed is not None:
        return caller.keyed.rate_limit or published
    return account_limit(caller, published, window="minute")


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
    `clock` reads integer nanoseconds on a monotonic clock.

    A bucket counts in nanoseconds scaled by its limit, so its key names the limit. So a refill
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
        self._buckets: OrderedDict[tuple[str, str, Tier, int], int] = OrderedDict()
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
        limit = minute_limit(caller, metered_class)
        with self._lock:
            for key in caller.count_keys:
                bucket = (key, metered_class, caller.tier, limit)
                # A time already past reads as a full bucket (`_window`), so no token is added
                # above the limit.
                if (full_at := self._buckets.get(bucket)) is not None:
                    self._buckets[bucket] = full_at - _MINUTE_NS

    def _window(self, caller: V2Caller, metered_class: str, *, take: bool) -> Window:
        limit = minute_limit(caller, metered_class)
        window = _MINUTE_NS * limit
        keys = [(key, metered_class, caller.tier, limit) for key in caller.count_keys]
        with self._lock:
            now = self._clock() * limit
            # A bucket stores when it is full again, as nanoseconds scaled by its limit.
            # Adding a token's cost extends that time by one minute's nanoseconds.
            full_times = {key: max(self._buckets.get(key, now), now) for key in keys}
            full_at = max(full_times.values())
            after = full_at + _MINUTE_NS
            admitted = after - now <= window
            if take and admitted:
                for key, when in full_times.items():
                    self._buckets[key] = when + _MINUTE_NS
                    self._buckets.move_to_end(key)
                while len(self._buckets) > self.max_buckets:
                    self._buckets.popitem(last=False)
                full_at = after
            elif take:
                for key in keys:
                    if key in self._buckets:
                        self._buckets.move_to_end(key)
        remaining = (window - (full_at - now)) // _MINUTE_NS
        counted = Window(
            limit=limit,
            used=limit - remaining,
            reset_seconds=_whole_seconds(full_at - now, limit),
        )
        if admitted:
            return counted
        raise RateLimited(
            metered_class=metered_class,
            window=counted,
            retry_after=_whole_seconds(after - now - window, limit),
        )

    def __len__(self) -> int:
        return len(self._buckets)


def _whole_seconds(scaled: int, limit: int) -> int:
    """`scaled`, nanoseconds times `limit`, in whole seconds, rounded up."""
    return -(-scaled // (limit * _SECOND_NS))


__all__ = ["RATE_BUCKETS_MAX", "MinuteBuckets", "RateLimited", "minute_limit"]
