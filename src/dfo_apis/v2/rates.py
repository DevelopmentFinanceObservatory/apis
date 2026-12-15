"""The per-minute rate of `/v2`: a token bucket per caller and class, in process.

A caller's bucket for a class has room for as many tokens as that tier's per-minute rate of the
class (`x-limits`, read by `contract.minute_rates`), and refills continuously at that rate. A
request takes one token. With none left it answers `429 rate_limited`, whose `Retry-After` is
the whole seconds until a token is back. Route 8 takes from `build` and route 5 from `write`.

Every response to a counted request, a 429 included, has `X-RateLimit-Limit`, the per-minute
rate, `X-RateLimit-Remaining`, the whole tokens left, and `X-RateLimit-Reset`, the whole seconds
until the bucket is full again (`RateCount`). `CallerRates.meter` records them on the request,
where the problem handlers (`problems.install_problem_handlers`) read them, and the route sets
them on its own response.

The bucket counts in integer nanoseconds of a monotonic clock, scaled by the rate, so a refill
interval of a minute over the rate is exact and the boundary of a full bucket does not depend on
the clock's origin.

Buckets are keyed by the caller key (`callers.V2Caller.key`) and the class, so every anonymous
caller the service cannot name by address shares the `unresolved` bucket. Each instance counts
alone, so the contract's rates apply per instance.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum

from fastapi import Request

from dfo_apis.v2.callers import Tier, V2Caller
from dfo_apis.v2.contract import minute_rates
from dfo_apis.v2.problems import ProblemError, record_rate_headers

_MINUTE_NS = 60 * 10**9
_SECOND_NS = 10**9
RATE_BUCKETS_MAX = 50_000
"""Buckets one instance keeps, evicting the least recently used beyond it. A bucket untouched
for a minute is full again, the same as no bucket, so an eviction loses a count only when
50,000 other caller and class pairs arrive within one minute, a flood the edge guard meets
first. A bucket and its key take about 280 bytes, so the map stays under 15 MiB."""


RATE_LIMIT_HEADERS = ("X-RateLimit-Limit", "X-RateLimit-Remaining", "X-RateLimit-Reset")
"""The headers of a count (`RateCount.headers`), which the composed app's CORS layer exposes to
browser scripts."""


class RateClass(StrEnum):
    """The metered classes `/v2` counts per minute in process."""

    BUILD = "build"
    WRITE = "write"


@dataclass(frozen=True, slots=True)
class RateCount:
    """A bucket after one request: its per-minute `limit`, the whole tokens `remaining`, and
    the whole seconds until it is full again, `reset`."""

    limit: int
    remaining: int
    reset: int

    @property
    def headers(self) -> dict[str, str]:
        """The `X-RateLimit-*` headers of the count."""
        limit, remaining, reset = RATE_LIMIT_HEADERS
        return {limit: str(self.limit), remaining: str(self.remaining), reset: str(self.reset)}


def _whole_seconds(scaled: int, capacity: int) -> int:
    """`scaled`, nanoseconds times `capacity`, in whole seconds, rounded up."""
    return -(-scaled // (capacity * _SECOND_NS))


class CallerRates:
    """The token buckets of one process, at most `max_buckets`.

    `rates` maps each tier to its per-minute rate of each class, the contract's by default.
    `clock` reads integer nanoseconds on a monotonic clock.

    Raises:
        KeyError: `rates` gives some tier no per-minute rate of some `RateClass`.
    """

    def __init__(
        self,
        *,
        rates: Mapping[str, Mapping[str, int]] | None = None,
        clock: Callable[[], int] = time.monotonic_ns,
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
        # Each bucket is kept as the moment it is full again, in nanoseconds times the bucket's
        # rate: a minute's nanoseconds past it for each token taken, so a token costs a whole
        # number of units and the bucket has tokens while that moment is less than a minute
        # away.
        self._full_at: OrderedDict[tuple[str, RateClass], int] = OrderedDict()
        self._lock = threading.Lock()

    def admit(self, caller: V2Caller, rate_class: RateClass) -> RateCount:
        """Take one token of `rate_class` from `caller`'s bucket and return the bucket's count.

        Raises:
            ProblemError: `429 rate_limited`, with `retry_after` the whole seconds until the
                bucket has a token and the count's headers, when it has none.
        """
        capacity = self._per_minute[caller.tier, rate_class]
        window = _MINUTE_NS * capacity
        key = (caller.key, rate_class)
        with self._lock:
            now = self._clock() * capacity
            full_at = max(self._full_at.get(key, now), now)
            after = full_at + _MINUTE_NS
            admitted = after - now <= window
            if admitted:
                self._full_at[key] = after
                full_at = after
            self._full_at.move_to_end(key)
            if len(self._full_at) > self.max_buckets:
                self._full_at.popitem(last=False)
        count = RateCount(
            limit=capacity,
            remaining=(window - (full_at - now)) // _MINUTE_NS,
            reset=_whole_seconds(full_at - now, capacity),
        )
        if admitted:
            return count
        raise ProblemError(
            "rate_limited",
            detail=f"The {caller.tier} rate of {rate_class} requests is {capacity} a minute.",
            retry_after=_whole_seconds(after - now - window, capacity),
            headers=count.headers,
        )

    def meter(self, request: Request, caller: V2Caller, rate_class: RateClass) -> RateCount:
        """`admit`, with the count's headers recorded on `request` for its problem response
        (`problems.record_rate_headers`), the 429 of a refusal included.

        Raises:
            ProblemError: as `admit` raises.
        """
        try:
            count = self.admit(caller, rate_class)
        except ProblemError as refused:
            record_rate_headers(request, refused.headers or {})
            raise
        record_rate_headers(request, count.headers)
        return count

    def __len__(self) -> int:
        return len(self._full_at)


__all__ = ["RATE_BUCKETS_MAX", "RATE_LIMIT_HEADERS", "CallerRates", "RateClass", "RateCount"]
