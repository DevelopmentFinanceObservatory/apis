"""The per-minute rate of a metered class, a token bucket kept in each instance.

A caller's bucket for a class starts with the tier's per-minute limit in tokens (`x-limits` in
the contract) and refills at that many tokens a minute. A request takes one token. With none
left it answers `429 rate_limited`, with `Retry-After` until a token is back. Every answer
reports the bucket in the `X-RateLimit-*` headers: the limit, the whole tokens left, and the
whole seconds until the bucket is full again. During a scale-out a caller can briefly pass the
limit, since each instance keeps separate buckets.
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from dfo_apis.v2.callers import V2Caller
from dfo_apis.v2.contract import document
from dfo_apis.v2.limits.ledger import Window
from dfo_apis.v2.problems import ProblemError

PRUNE_AT = 10_000
"""Buckets an instance keeps before it drops those idle for a minute, which are full."""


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


@dataclass(slots=True)
class _Bucket:
    tokens: float
    at: float


class MinuteBuckets:
    """Every caller's bucket of every metered class in this instance."""

    def __init__(self, *, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._buckets: dict[tuple[str, str], _Bucket] = {}
        self._lock = threading.Lock()

    def take(self, caller: V2Caller, metered_class: str) -> Window:
        """Take one token from the caller's bucket of `metered_class` and return the bucket's
        window after it.

        Raises:
            RateLimited: the bucket is empty.
        """
        limit = minute_limit(caller, metered_class)
        rate = limit / 60
        now = self._clock()
        with self._lock:
            if len(self._buckets) >= PRUNE_AT:
                self._prune(now)
            bucket = self._buckets.setdefault(
                (caller.key, metered_class), _Bucket(tokens=limit, at=now)
            )
            bucket.tokens = min(limit, bucket.tokens + (now - bucket.at) * rate)
            bucket.at = now
            if bucket.tokens < 1:
                window = _window(limit, bucket.tokens, rate)
                retry_after = max(1, math.ceil((1 - bucket.tokens) / rate))
                raise RateLimited(
                    metered_class=metered_class, window=window, retry_after=retry_after
                )
            bucket.tokens -= 1
            return _window(limit, bucket.tokens, rate)

    def _prune(self, now: float) -> None:
        for key, bucket in list(self._buckets.items()):
            if now - bucket.at >= 60:
                del self._buckets[key]


def _window(limit: int, tokens: float, rate: float) -> Window:
    return Window(
        limit=limit,
        used=limit - math.floor(tokens),
        reset_seconds=math.ceil((limit - tokens) / rate),
    )


__all__ = ["MinuteBuckets", "RateLimited", "minute_limit"]
