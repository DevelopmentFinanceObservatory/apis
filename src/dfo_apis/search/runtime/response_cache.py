"""Bounded async cache of finished responses with per-key single-flight.

The lock guards bookkeeping only; pipeline work runs outside it.
"""

from __future__ import annotations

import time
from asyncio import Event, Lock
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import NamedTuple

import dfo_apis.search.runtime.config as config  # module-attribute access for runtime-resolved values
import dfo_data_tools.platform.generation.config as generation_config  # the constructor's unknown-generation TTL default


@dataclass
class Lease:
    """A cache miss claim: leader or follower."""

    key: str
    is_leader: bool
    _waiter: _Waiter | None = field(default=None, repr=False, compare=False)
    _left: bool = field(default=False, repr=False, compare=False)

    @property
    def rejoin(self) -> bool:
        """Whether followers must acquire the key again, as when the failure was the leader's alone."""
        return self._waiter is not None and self._waiter.rejoin


@dataclass
class ResponseCacheStats:
    hits: int
    misses: int
    evictions: int
    entries: int
    total_bytes: int
    oversized: int
    follower_waits: int


@dataclass
class _Entry:
    value: bytes
    size: int
    expires_at: float


class LeaderAnswer(NamedTuple):
    value: bytes
    timed_out: bool
    degraded_leg: bool
    storable: bool


@dataclass
class _Waiter:
    event: Event = field(default_factory=Event)
    value: bytes | None = None
    timed_out: bool = False
    degraded_leg: bool = False
    storable: bool = True
    rejoin: bool = False
    interest: int = 1
    on_orphaned: Callable[[], object] | None = None


class ResponseCache:
    """Byte-bounded, single-flight cache. Size limits count bytes as published."""

    def __init__(
        self,
        *,
        max_bytes: int | None = None,
        max_entry_bytes: int | None = None,
        ttl_s: float | None = None,
    ) -> None:
        # Whether entries store source row identities, which `/v2` and the withdrawn-dataset check
        # read.
        self.row_identities = False
        self._max_bytes = (
            config.settings().response_cache_max_bytes if max_bytes is None else max_bytes
        )
        self._max_entry_bytes = (
            config.settings().response_cache_max_entry_bytes
            if max_entry_bytes is None
            else max_entry_bytes
        )
        self._ttl_s = (
            generation_config.GRAPH_CACHE_UNKNOWN_GENERATION_MAX_AGE_SECONDS
            if ttl_s is None
            else ttl_s
        )
        self._lock = Lock()
        self._store: OrderedDict[str, _Entry] = OrderedDict()
        self._inflight: dict[str, _Waiter] = {}
        # One bytes object under several keys is charged once.
        self._holders: dict[int, int] = {}
        self._bytes = 0
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._oversized = 0
        self._follower_waits = 0

    async def get(self, key: str) -> bytes | None:
        async with self._lock:
            value = self._get_locked(key)
            if value is None:
                self._misses += 1
            else:
                self._hits += 1
            return value

    async def acquire(self, key: str) -> tuple[bytes | None, Lease | None]:
        async with self._lock:
            value = self._get_locked(key)
            if value is not None:
                self._hits += 1
                return value, None

            self._misses += 1
            waiter = self._inflight.get(key)
            if waiter is not None:
                waiter.interest += 1
                self._follower_waits += 1
                return None, Lease(key=key, is_leader=False, _waiter=waiter)
            waiter = _Waiter()
            self._inflight[key] = waiter
            return None, Lease(key=key, is_leader=True, _waiter=waiter)

    def _get_locked(self, key: str) -> bytes | None:
        entry = self._store.get(key)
        if entry is None:
            return None
        if entry.expires_at <= time.monotonic():
            self._drop_locked(key, entry)
            return None
        self._store.move_to_end(key)
        return entry.value

    async def await_leader(self, lease: Lease) -> LeaderAnswer | None:
        """Wait for the leader, None if abandoned. Unbounded, so callers enforce deadlines.

        Raises:
            ValueError: a leader lease.
        """
        if lease.is_leader:
            raise ValueError(
                "await_leader() called on a leader lease; the leader runs the "
                "fetch itself and calls publish() or abandon(), never await_leader()"
            )
        assert lease._waiter is not None  # every lease acquire() returns includes one
        await lease._waiter.event.wait()
        waiter = lease._waiter
        if waiter.value is None:
            return None
        return LeaderAnswer(waiter.value, waiter.timed_out, waiter.degraded_leg, waiter.storable)

    def on_orphaned(self, lease: Lease, callback: Callable[[], object]) -> None:
        """Synchronous, so the leader installs it before any caller can leave."""
        if not lease.is_leader:
            raise ValueError("on_orphaned() called on a non-leader lease")
        assert lease._waiter is not None  # every lease acquire() returns includes one
        lease._waiter.on_orphaned = callback

    def leave(self, lease: Lease) -> None:
        """Release this lease once; the last caller abandons an unsettled flight.

        Synchronous and lock-free on the event loop, so safe in a cancellation `finally`.
        """
        if lease._left:
            return
        lease._left = True
        waiter = lease._waiter
        assert waiter is not None  # every lease acquire() returns includes one
        waiter.interest -= 1
        if waiter.interest > 0 or self._inflight.get(lease.key) is not waiter:
            return
        del self._inflight[lease.key]
        waiter.value = None
        waiter.event.set()
        if waiter.on_orphaned is not None:
            waiter.on_orphaned()

    async def publish(
        self,
        lease: Lease,
        value: bytes,
        size: int,
        *,
        also: Sequence[str] = (),
        storable: bool = True,
        oversized: bool = False,
        timed_out: bool = False,
        degraded_leg: bool = False,
        max_age_s: float | None = None,
    ) -> bool:
        """Wake followers and store `value` under `lease` and `also` keys; return whether it is
        kept.

        `storable=False` still reaches followers. A detached lease may store but wakes nobody.
        `oversized` is the caller's size refusal.

        Raises:
            ValueError: not a leader lease.
        """
        if not lease.is_leader:
            raise ValueError(
                "publish() called on a non-leader lease; only the leader that "
                "owns the fetch may publish its result"
            )
        now = time.monotonic()
        stored = False
        async with self._lock:
            if storable:
                if size <= self._max_entry_bytes and not oversized:
                    for k in (lease.key, *also):
                        self._set_locked(k, value, size, now, max_age_s)
                    stored = lease.key in self._store
                else:
                    self._oversized += 1
            waiter = lease._waiter
            if waiter is not None and self._inflight.get(lease.key) is waiter:
                del self._inflight[lease.key]
                waiter.value = value
                waiter.timed_out = timed_out
                waiter.degraded_leg = degraded_leg
                waiter.storable = storable
                waiter.event.set()
        return stored

    async def abandon(self, lease: Lease, *, rejoin: bool = False) -> None:
        """End this flight without storing. A detached lease leaves a newer leader's entry
        untouched.
        """
        if not lease.is_leader:
            raise ValueError(
                "abandon() called on a non-leader lease; only the leader that "
                "owns the fetch may abandon it"
            )
        async with self._lock:
            waiter = lease._waiter
            if waiter is not None and self._inflight.get(lease.key) is waiter:
                del self._inflight[lease.key]
                waiter.value = None
                waiter.rejoin = rejoin
                waiter.event.set()

    def stats(self) -> ResponseCacheStats:
        return ResponseCacheStats(
            hits=self._hits,
            misses=self._misses,
            evictions=self._evictions,
            entries=len(self._store),
            total_bytes=self._bytes,
            oversized=self._oversized,
            follower_waits=self._follower_waits,
        )

    def clear_sync(self) -> None:
        """Clear stored entries, not in-flight work. Run on the store's event-loop thread, which is
        why no lock is taken.
        """
        self._store.clear()
        self._holders.clear()
        self._bytes = 0

    def _drop_locked(self, key: str, entry: _Entry) -> None:
        del self._store[key]
        self._release_bytes_locked(entry)

    def _release_bytes_locked(self, entry: _Entry) -> None:
        holders = self._holders[id(entry.value)] - 1
        if holders:
            self._holders[id(entry.value)] = holders
            return
        del self._holders[id(entry.value)]
        self._bytes -= entry.size

    def _set_locked(
        self, key: str, value: bytes, size: int, now: float, max_age_s: float | None
    ) -> None:
        existing = self._store.pop(key, None)
        if existing is not None:
            self._release_bytes_locked(existing)
        lifetime = self._ttl_s if max_age_s is None else max_age_s
        self._store[key] = _Entry(value=value, size=size, expires_at=now + lifetime)
        # A stored entry keeps `value` alive, so its id names no other object meanwhile.
        holders = self._holders.get(id(value), 0)
        if not holders:
            self._bytes += size
        self._holders[id(value)] = holders + 1
        while self._bytes > self._max_bytes and self._store:
            _evicted_key, evicted = self._store.popitem(last=False)
            self._release_bytes_locked(evicted)
            self._evictions += 1
