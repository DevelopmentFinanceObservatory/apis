"""Bounded async cache of finished search responses with per-key single-flight.

The lock guards cache bookkeeping only; callers run pipeline work outside it,
and followers wait on a per-key event. Different keys never block one another.
`leave()` can cancel a flight with no interested callers. The search cache does
not use it, while the LLM memo does.
"""

from __future__ import annotations

import time
from asyncio import Event, Lock
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Literal, NamedTuple

from pydantic import ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

import dfo_apis.search.runtime.config as config  # module-attribute access for runtime-resolved values
import dfo_data_tools.platform.generation.config as generation_config  # the constructor's unknown-generation TTL default
from dfo_apis.search.runtime.durable_memo import Memo


@dataclass
class Lease:
    """A cache miss claim. Leaders fetch and publish. Followers await the leader.

    `_waiter` survives removal of the in-flight entry, and `_left` makes
    `leave()` idempotent.
    """

    key: str
    is_leader: bool
    _waiter: _Waiter | None = field(default=None, repr=False, compare=False)
    _left: bool = field(default=False, repr=False, compare=False)

    @property
    def rejoin(self) -> bool:
        """Whether the leader abandoned the flight asking its followers to acquire the key
        again (`ResponseCache.abandon`), as when the failure belongs to the leader alone."""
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
    """What a follower receives from its leader: the published value and the verdicts the
    bytes cannot show. An oversized result can still have `storable=True`."""

    value: bytes
    timed_out: bool
    degraded_leg: bool
    storable: bool


@dataclass
class _Waiter:
    """Shared signal and result for one in-flight key.

    `event` wakes all followers. `value=None` means abandonment, and `rejoin` that the
    followers acquire the key again; otherwise `timed_out`, `degraded_leg` and `storable`
    include the leader's verdict. `interest` counts leases not yet released. `on_orphaned`
    runs when that count reaches zero.
    """

    event: Event = field(default_factory=Event)
    value: bytes | None = None
    timed_out: bool = False
    degraded_leg: bool = False
    storable: bool = True
    rejoin: bool = False
    interest: int = 1
    on_orphaned: Callable[[], object] | None = None


class ResponseCache:
    """Byte-bounded, single-flight cache with per-entry lifetimes.

    Size limits default to `SEARCH_RESPONSE_CACHE_*` settings and count the bytes as
    published: the search cache publishes compressed answers, the LLM memo plain ones. `ttl_s` defaults
    to the unknown-generation lifetime and applies when `publish()` omits
    `max_age_s`. The search cache passes its generation lifetime. The LLM memo
    supplies its `ttl_s` and does not use `max_age_s`.
    """

    def __init__(
        self,
        *,
        max_bytes: int | None = None,
        max_entry_bytes: int | None = None,
        ttl_s: float | None = None,
        reduced_layers: bool | None = None,
    ) -> None:
        self.durable: Memo | None = None
        # Whether this cache runs reduced cache layers (`reduced_cache_layers`), read once.
        self.reduced_layers = reduced_cache_layers() if reduced_layers is None else reduced_layers
        # Whether a search entry stores its source rows' identities and ids, which `/v2` and the
        # check for withdrawn datasets read. Set at startup by the cell that gives `/v2` this
        # cache (`SearchDepsCell.set`) and where the check is on (`deps.search_deps`).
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
        # Count of cache keys referencing each stored bytes object, by identity. A value stored under
        # several keys is charged once, and its bytes are freed when the last of them goes.
        self._holders: dict[int, int] = {}
        self._bytes = 0
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._oversized = 0
        self._follower_waits = 0

    async def get(self, key: str) -> bytes | None:
        """Return a live value or `None`. A hit becomes most-recently-used."""
        async with self._lock:
            value = self._get_locked(key)
            if value is None:
                self._misses += 1
            else:
                self._hits += 1
            return value

    async def retain_for_recovery(
        self, key: str, value: bytes, size: int, *, max_age_s: float | None
    ) -> None:
        """Keep a fallback under a verified-generation key without joining a healthy flight."""
        async with self._lock:
            if key in self._inflight or size > self._max_entry_bytes:
                return
            now = time.monotonic()
            existing = self._store.get(key)
            if existing is not None:
                if existing.expires_at > now:
                    return
                self._drop_locked(key, existing)
            # Speculative entries must not evict answers that are usable now.
            if self._bytes + size <= self._max_bytes:
                self._set_locked(key, value, size, now, max_age_s)
                self._store.move_to_end(key, last=False)  # A verified hit earns normal priority.

    async def acquire(self, key: str) -> tuple[bytes | None, Lease | None]:
        """Return a live hit, or a leader/follower lease for the miss."""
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
        """Return a live value and update LRU order. Drop expired entries.

        Callers update hit and miss counters themselves.
        """
        entry = self._store.get(key)
        if entry is None:
            return None
        if entry.expires_at <= time.monotonic():
            self._drop_locked(key, entry)
            return None
        self._store.move_to_end(key)
        return entry.value

    async def await_leader(self, lease: Lease) -> LeaderAnswer | None:
        """Wait for a follower's leader. Return its `LeaderAnswer` or `None` on abandon.

        Calling this with a leader lease raises `ValueError`. The wait is unbounded.
        callers enforce their deadlines.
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
        """Register the leader's orphan callback. Non-leader leases raise `ValueError`.

        Synchronous registration lets the leader install it before any caller can leave.
        """
        if not lease.is_leader:
            raise ValueError("on_orphaned() called on a non-leader lease")
        assert lease._waiter is not None  # every lease acquire() returns includes one
        lease._waiter.on_orphaned = callback

    def leave(self, lease: Lease) -> None:
        """Release this lease once. The last caller detaches an unsettled flight,
        wakes followers with `None`, and runs the orphan callback. A settled
        flight only loses interest.

        Synchronous and lock-free on the event-loop thread, so it is safe in a
        cancellation `finally` block.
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
        """Wake followers and optionally store `value` under this and `also` keys. Return
        whether the cache keeps it.

        A detached lease may still store its correct result, but wakes no
        waiters. Any in-flight entry then belongs to a newer leader. `max_age_s`
        sets the lifetime for all keys, while `None` uses the cache's `ttl_s`.

        `storable=False` still publishes the value to followers. They also
        receive the leader's `timed_out`, `degraded_leg` and `storable` verdicts, which
        the response bytes cannot show. Oversized storable values are not stored
        and increment the `oversized` count. Non-storable values do not. A value is oversized
        when `size` is over the entry cap or the caller's own bound refuses it (`oversized`).

        Retained bytes count each stored bytes object once, however many keys
        contain it: the `also` keys, and a second lease published with the same
        object, do not add any bytes. Only a leader lease may publish. Others raise
        `ValueError`.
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
        """Wake followers with `None` and end this flight without storing. With `rejoin`
        the followers' leases report `Lease.rejoin`, so they acquire the key again.

        A detached lease leaves any newer leader's entry untouched.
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
        """Counters and current size. `follower_waits` counts the misses that joined
        another caller's in-flight computation."""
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
        """Clear stored entries and byte accounting. In-flight work is untouched.

        Run on the store's event-loop thread. A background refresh thread must
        schedule this callback with `loop.call_soon_threadsafe()`. No lock is
        needed because the callback runs to completion without coroutine interleaving.
        """
        self._store.clear()
        self._holders.clear()
        self._bytes = 0

    def _drop_locked(self, key: str, entry: _Entry) -> None:
        del self._store[key]
        self._release_bytes_locked(entry)

    def _release_bytes_locked(self, entry: _Entry) -> None:
        """Release one key's reference to `entry.value`. The final release frees its byte budget."""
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


class _CacheLayerSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DFO_SEARCH_")

    cache_layers: Literal["all", "reduced"] = "all"


def reduced_cache_layers() -> bool:
    """Whether `DFO_SEARCH_CACHE_LAYERS` is `reduced`.

    `all`, the default, runs every layer. `reduced` builds no part memo and skips the
    layer 2 of a raw_text query (`CacheScope.lookup_interpreted`). Layer 1 and the parsed-input
    layer 2 (`CacheScope.lookup_parsed_input`) keep serving, since the parsed-input layer
    is the only cache a parsed request has. Search's startup reads it once, into
    `ResponseCache.reduced_layers`, which both the part memo and layer 2 follow.

    Raises:
        ValueError: the setting is neither `all` nor `reduced`.
    """
    try:
        layers = _CacheLayerSettings().cache_layers
    except ValidationError as exc:
        raise ValueError(
            f"DFO_SEARCH_CACHE_LAYERS must be 'all' or 'reduced': {exc.errors()[0]['input']!r}"
        ) from exc
    return layers == "reduced"
