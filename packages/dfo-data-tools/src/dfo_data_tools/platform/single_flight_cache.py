"""Bounded cache keyed by generation stamp that coalesces concurrent fetches per key.

A flight belongs to no caller: it has its deadline, queue time included, and runs in
`detached_context`, so no caller's request deadline reaches it. Each caller waits until the earlier
of the flight's deadline and its own. The executor for sync flights must be a pool no caller of the
cache runs on. A fetch ending after its deadline publishes nothing, as its key may belong to a newer
flight. Failures reach every waiter and are never stored. Sync flights and `aget_or_fetch` tasks
never join each other.
"""

from __future__ import annotations

import asyncio
import contextlib
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Coroutine, Mapping, Sequence
from concurrent.futures import CancelledError, Executor, Future
from dataclasses import dataclass, field

from dfo_data_tools.platform.generation.protocol import (
    GenerationProvider,
)
from dfo_data_tools.platform.generation.provider import (
    UNKNOWN_GENERATION,
)
from dfo_data_tools.platform.generation.stamp import (
    GenerationStamp,
)
from dfo_data_tools.platform.runtime.executor import run_in_executor_with_context
from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline, detached_context

_DEFAULT_TIMEOUT_MESSAGE = (
    "single-flight cache: deadline elapsed while the leader was still running"
)
_FLIGHT_EXPIRED_MESSAGE = "single-flight cache: the flight's deadline passed before it ended"


def _flight_expired() -> TimeoutError:
    return TimeoutError(_FLIGHT_EXPIRED_MESSAGE)


def _raise_if_flight_expired(flight_deadline: float) -> None:
    if time.monotonic() >= flight_deadline:
        raise _flight_expired()


def _default_ttl_for_stamp(stamp: GenerationStamp) -> float:
    return stamp.max_age_s


class WaitTimeout(TimeoutError):
    """The flight runs on. A `TimeoutError` from the flight, expiry included, is not this type."""


@dataclass(eq=False)
class _SyncFlight[K, V]:
    """Filled under the lock by its starter and never gains slots afterwards."""

    deadline: float
    ttl: float
    is_cacheable: Callable[[V], bool] | None = None
    value_ttl: Callable[[V], float | None] | None = None
    owned: dict[K, tuple[tuple[str, K], _SyncSlot[K, V]]] = field(default_factory=dict)
    job: Future[dict[K, V]] | None = None


@dataclass(eq=False)
class _SyncSlot[K, V]:
    """A resolved slot is never written again. `_MISS` tells a stored `None` from unset. `wakers`
    are called under the lock.
    """

    flight: _SyncFlight[K, V]
    ready: threading.Event = field(default_factory=threading.Event)
    value: V | _Miss = field(default_factory=lambda: _MISS)
    error: BaseException | None = None
    wakers: list[Callable[[], None]] = field(default_factory=list)


def _cancel_job[K, V](flight: _SyncFlight[K, V]) -> None:
    """Called without the lock, since a successful cancel runs the done callback, which takes it."""
    if flight.job is not None:
        flight.job.cancel()


def _retrieve_exception[V](task: asyncio.Task[V]) -> None:
    """Stops asyncio's warning when every caller has detached."""
    if not task.cancelled():
        task.exception()


class SingleFlightCache[K, V]:
    """`maxsize=0` calls `fetch` directly on the caller's thread. `executor` is required for sync
    fetches on an enabled cache. Give both `weigh` and `max_weight` or neither.
    """

    def __init__(
        self,
        *,
        maxsize: int,
        flight_timeout_s: float,
        executor: Executor | None = None,
        generation: GenerationProvider = UNKNOWN_GENERATION,
        clock: Callable[[], float] = time.monotonic,
        ttl_for_stamp: Callable[[GenerationStamp], float] = _default_ttl_for_stamp,
        timeout_message: str = _DEFAULT_TIMEOUT_MESSAGE,
        weigh: Callable[[V], int] | None = None,
        max_weight: int | None = None,
    ) -> None:
        if flight_timeout_s <= 0:
            raise ValueError(f"flight_timeout_s must be positive, got {flight_timeout_s!r}")
        if (weigh is None) != (max_weight is None):
            raise ValueError("weigh and max_weight are given together")
        self._maxsize = maxsize
        self._weigh = weigh
        self._max_weight = max_weight
        self._weights: dict[tuple[str, K], int] = {}
        self._weight = 0
        self._flight_timeout_s = flight_timeout_s
        self._executor = executor
        self._generation = generation
        self._clock = clock
        self._ttl_for_stamp = ttl_for_stamp
        self._timeout_message = timeout_message
        self._lock = threading.Lock()
        self._store: OrderedDict[tuple[str, K], tuple[float, V]] = OrderedDict()
        self._sync_inflight: dict[tuple[str, K], _SyncSlot[K, V]] = {}
        # The deadline stops a caller joining an expired flight.
        self._async_inflight: dict[tuple[str, K], tuple[asyncio.Task[V], float]] = {}
        self._hits = 0
        self._misses = 0
        self._evictions = 0

    @property
    def enabled(self) -> bool:
        return self._maxsize > 0

    def _direct_deadline(self, deadline: float | None) -> float:
        bound = bounded_deadline(deadline)
        return bound if bound is not None else time.monotonic() + self._flight_timeout_s

    def _new_flight_deadline(self) -> float:
        return time.monotonic() + self._flight_timeout_s

    # Sync entry points.

    def get_or_fetch(
        self,
        key: K,
        fetch: Callable[[float], V],
        *,
        deadline: float | None = None,
    ) -> V:
        """The flight's deadline raises its `TimeoutError`; `deadline` raises `WaitTimeout` and
        leaves the flight running.
        """
        if not self.enabled:
            return fetch(self._direct_deadline(deadline))

        stamp = self._generation.stamp()
        full_key = (stamp.key, key)
        is_owner, slot, cached = self._claim_sync(key, full_key, ttl=self._ttl_for_stamp(stamp))
        if not isinstance(cached, _Miss):
            return cached
        assert slot is not None  # every non-hit path claims or joins a slot

        if is_owner:
            self._start_sync_flight(
                slot.flight, lambda _keys, flight_deadline: {key: fetch(flight_deadline)}
            )
        return self._slot_result(slot, deadline=deadline)

    def get_or_fetch_many(
        self,
        keys: Sequence[K],
        fetch: Callable[[list[K], float], dict[K, V]],
        *,
        deadline: float | None = None,
        copy_result: Callable[[V], V] | None = None,
        is_cacheable: Callable[[V], bool] | None = None,
        value_ttl: Callable[[V], float | None] | None = None,
        flight_per_key: bool = False,
        on_error: Callable[[K, Exception], V] | None = None,
    ) -> dict[K, V]:
        """Resolve unique keys in input order, sharing and starting flights.

        `value_ttl` can only shorten the TTL, and it and `is_cacheable` come from the flight's
        starter. With `on_error`, a failing key resolves to its result, unstored, and the rest
        resolve independently. `copy_result` copies hits and fetched values.
        """
        unique_keys = list(dict.fromkeys(keys))
        if not self.enabled:
            return fetch(unique_keys, self._direct_deadline(deadline))

        hits, waiting = self._claim_many(
            unique_keys,
            fetch,
            is_cacheable=is_cacheable,
            value_ttl=value_ttl,
            flight_per_key=flight_per_key,
        )
        for key, slot in waiting:
            try:
                hits[key] = self._slot_result(slot, deadline=deadline)
            except Exception as exc:
                if on_error is None:
                    raise
                hits[key] = on_error(key, exc)
        return _ordered(hits, unique_keys, copy_result)

    async def aget_or_fetch_many(
        self,
        keys: Sequence[K],
        fetch: Callable[[list[K], float], dict[K, V]],
        *,
        deadline: float | None = None,
        copy_result: Callable[[V], V] | None = None,
        is_cacheable: Callable[[V], bool] | None = None,
        value_ttl: Callable[[V], float | None] | None = None,
        flight_per_key: bool = False,
        on_error: Callable[[K, Exception], V] | None = None,
    ) -> dict[K, V]:
        """Joins and starts the same sync flights. A disabled cache runs `fetch` in
        `asyncio.to_thread`.
        """
        unique_keys = list(dict.fromkeys(keys))
        if not self.enabled:
            return await asyncio.to_thread(fetch, unique_keys, self._direct_deadline(deadline))

        hits, waiting = self._claim_many(
            unique_keys,
            fetch,
            is_cacheable=is_cacheable,
            value_ttl=value_ttl,
            flight_per_key=flight_per_key,
        )
        for key, slot in waiting:
            try:
                hits[key] = await self._aslot_result(slot, deadline=deadline)
            except Exception as exc:
                if on_error is None:
                    raise
                hits[key] = on_error(key, exc)
        return _ordered(hits, unique_keys, copy_result)

    def _claim_many(
        self,
        unique_keys: list[K],
        fetch: Callable[[list[K], float], dict[K, V]],
        *,
        is_cacheable: Callable[[V], bool] | None,
        value_ttl: Callable[[V], float | None] | None,
        flight_per_key: bool,
    ) -> tuple[dict[K, V], list[tuple[K, _SyncSlot[K, V]]]]:
        stamp = self._generation.stamp()
        ttl = self._ttl_for_stamp(stamp)

        def new_flight() -> _SyncFlight[K, V]:
            return _SyncFlight(
                deadline=self._new_flight_deadline(),
                ttl=ttl,
                is_cacheable=is_cacheable,
                value_ttl=value_ttl,
            )

        flights: list[_SyncFlight[K, V]] = []
        hits: dict[K, V] = {}
        waiting: list[tuple[K, _SyncSlot[K, V]]] = []
        expired: list[_SyncFlight[K, V]] = []
        with self._lock:
            now = self._clock()
            for key in unique_keys:
                full_key = (stamp.key, key)
                value = self._lookup_locked(full_key, now=now)
                if not isinstance(value, _Miss):
                    hits[key] = value
                    continue
                slot = self._live_slot_locked(full_key, expired=expired)
                if slot is None:
                    if flight_per_key or not flights:
                        flights.append(new_flight())
                    slot = self._own_slot_locked(flights[-1], key, full_key)
                waiting.append((key, slot))
        for stale in expired:
            _cancel_job(stale)

        for flight in flights:
            self._start_sync_flight(flight, fetch)
        return hits, waiting

    def cached_many(self, keys: Sequence[K]) -> dict[K, V]:
        """A miss counts nothing, since a caller that fetches it next counts it there."""
        if not self.enabled:
            return {}
        stamp = self._generation.stamp()
        found: dict[K, V] = {}
        with self._lock:
            now = self._clock()
            for key in dict.fromkeys(keys):
                full_key = (stamp.key, key)
                entry = self._store.get(full_key)
                if entry is None or entry[0] <= now:
                    continue
                self._store.move_to_end(full_key)
                self._hits += 1
                found[key] = entry[1]
        return found

    def stamp_key(self) -> str:
        return self._generation.stamp().key

    def offer(self, key: K, value: V, *, stamp_key: str) -> bool:
        """Stores only if the stamp key is still `stamp_key`, read before `value` was computed, and
        no live entry has `key`.
        """
        if not self.enabled:
            return False
        stamp = self._generation.stamp()
        if stamp.key != stamp_key:
            return False
        full_key = (stamp_key, key)
        with self._lock:
            now = self._clock()
            entry = self._store.get(full_key)
            if entry is not None and entry[0] > now:
                return False
            self._publish_locked(full_key, value, ttl=self._ttl_for_stamp(stamp), now=now)
        return True

    def _claim_sync(
        self, key: K, full_key: tuple[str, K], *, ttl: float
    ) -> tuple[bool, _SyncSlot[K, V] | None, V | _Miss]:
        """`(False, None, value)` for a hit, else the slot and whether the caller owns a new flight."""
        expired: list[_SyncFlight[K, V]] = []
        with self._lock:
            now = self._clock()
            value = self._lookup_locked(full_key, now=now)
            if not isinstance(value, _Miss):
                return False, None, value
            slot = self._live_slot_locked(full_key, expired=expired)
            is_owner = slot is None
            if slot is None:
                flight: _SyncFlight[K, V] = _SyncFlight(
                    deadline=self._new_flight_deadline(), ttl=ttl
                )
                slot = self._own_slot_locked(flight, key, full_key)
        for stale in expired:
            _cancel_job(stale)
        return is_owner, slot, _MISS

    def _live_slot_locked(
        self, full_key: tuple[str, K], *, expired: list[_SyncFlight[K, V]]
    ) -> _SyncSlot[K, V] | None:
        """Appends an expired flight to `expired`, whose jobs the caller cancels after releasing the
        lock.
        """
        slot = self._sync_inflight.get(full_key)
        if slot is None:
            return None
        if time.monotonic() < slot.flight.deadline:
            return slot
        self._resolve_sync_flight_locked(slot.flight, {}, _flight_expired())
        expired.append(slot.flight)
        return None

    def _own_slot_locked(
        self, flight: _SyncFlight[K, V], key: K, full_key: tuple[str, K]
    ) -> _SyncSlot[K, V]:
        slot = _SyncSlot(flight=flight)
        flight.owned[key] = (full_key, slot)
        self._sync_inflight[full_key] = slot
        return slot

    def _start_sync_flight(
        self,
        flight: _SyncFlight[K, V],
        fetch: Callable[[list[K], float], dict[K, V]],
    ) -> None:
        """Called without the lock, so an executor that runs the job inline cannot deadlock."""
        keys = list(flight.owned)
        context = detached_context(deadline=flight.deadline)

        def fetch_unless_expired() -> dict[K, V]:
            _raise_if_flight_expired(flight.deadline)
            return fetch(keys, flight.deadline)

        def run() -> dict[K, V]:
            return context.run(fetch_unless_expired)

        try:
            if self._executor is None:
                raise RuntimeError("SingleFlightCache: sync flights need an executor")
            job = self._executor.submit(run)
        except BaseException as exc:
            self._resolve_sync_flight(flight, {}, exc)
            return
        flight.job = job
        job.add_done_callback(lambda done: self._settle_sync_flight(flight, done))

    def _settle_sync_flight(self, flight: _SyncFlight[K, V], done: Future[dict[K, V]]) -> None:
        """A done callback that raises is only logged, so a failure here resolves the slots with
        that error.
        """
        try:
            fetched, error = self._job_outcome(flight, done)
            self._resolve_sync_flight(flight, fetched, error)
        except BaseException as exc:
            self._resolve_sync_flight(flight, {}, exc)

    @staticmethod
    def _job_outcome(
        flight: _SyncFlight[K, V], done: Future[dict[K, V]]
    ) -> tuple[Mapping[K, V], BaseException | None]:
        """A job ending at or after the deadline expires the flight, whatever its outcome."""
        if time.monotonic() >= flight.deadline:
            return {}, _flight_expired()
        if done.cancelled():
            return {}, CancelledError("single-flight cache: flight cancelled")
        error = done.exception()
        fetched = done.result() if error is None else {}
        missing = [key for key in flight.owned if key not in fetched]
        if error is None and missing:
            error = KeyError(f"single-flight cache: fetch returned no value for {missing!r}")
        return fetched, error

    def _expire_sync_flight(self, flight: _SyncFlight[K, V]) -> None:
        with self._lock:
            self._resolve_sync_flight_locked(flight, {}, _flight_expired())
        _cancel_job(flight)

    def _resolve_sync_flight(
        self,
        flight: _SyncFlight[K, V],
        fetched: Mapping[K, V],
        error: BaseException | None,
    ) -> None:
        with self._lock:
            self._resolve_sync_flight_locked(flight, fetched, error)

    def _resolve_sync_flight_locked(
        self,
        flight: _SyncFlight[K, V],
        fetched: Mapping[K, V],
        error: BaseException | None,
    ) -> None:
        """The first end of a flight wins. Removes only a registry entry that is still this slot."""
        now = self._clock()
        for key, (full_key, slot) in flight.owned.items():
            if slot.ready.is_set():
                continue
            if self._sync_inflight.get(full_key) is slot:
                del self._sync_inflight[full_key]
            if error is None:
                slot.value = fetched[key]
                if flight.is_cacheable is None or flight.is_cacheable(fetched[key]):
                    ttl = flight.ttl
                    if (
                        flight.value_ttl is not None
                        and (lifetime := flight.value_ttl(fetched[key])) is not None
                    ):
                        ttl = min(ttl, lifetime)
                    self._publish_locked(full_key, fetched[key], ttl=ttl, now=now)
            else:
                slot.error = error
            slot.ready.set()
            for wake in slot.wakers:
                wake()
            slot.wakers.clear()

    def _slot_result(self, slot: _SyncSlot[K, V], *, deadline: float | None) -> V:
        bound, wait_until = _wait_bounds(slot, deadline)
        ready = slot.ready.wait(timeout=max(0.0, wait_until - time.monotonic()))
        return self._slot_outcome(slot, ready=ready, bound=bound)

    async def _aslot_result(self, slot: _SyncSlot[K, V], *, deadline: float | None) -> V:
        bound, wait_until = _wait_bounds(slot, deadline)
        loop = asyncio.get_running_loop()
        woken: asyncio.Future[None] = loop.create_future()

        def wake() -> None:
            # A closed loop has no one left to wake.
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(_set_done, woken)

        with self._lock:
            ready = slot.ready.is_set()
            if not ready:
                slot.wakers.append(wake)
        if not ready:
            try:
                with contextlib.suppress(TimeoutError):
                    async with asyncio.timeout(max(0.0, wait_until - time.monotonic())):
                        await woken
            finally:
                with self._lock:
                    if wake in slot.wakers:
                        slot.wakers.remove(wake)
            ready = slot.ready.is_set()
        return self._slot_outcome(slot, ready=ready, bound=bound)

    def _slot_outcome(self, slot: _SyncSlot[K, V], *, ready: bool, bound: float | None) -> V:
        if not ready:
            if bound is not None and bound < slot.flight.deadline:
                raise WaitTimeout(self._timeout_message)
            self._expire_sync_flight(slot.flight)
        if slot.error is not None:
            raise slot.error
        assert not isinstance(slot.value, _Miss)  # a slot with no error always has a value
        return slot.value

    # Async entry point.

    async def aget_or_fetch(
        self,
        key: K,
        fetch: Callable[[float], V],
        *,
        deadline: float,
        is_cacheable: Callable[[V], bool] | None = None,
    ) -> V:
        """Callers share one shielded task, so a cancellation or deadline detaches only that caller."""
        if not self.enabled:
            return await self._await_bounded(
                self._off_loop(fetch, self._direct_deadline(deadline)), deadline=deadline
            )

        stamp = self._generation.stamp()
        full_key = (stamp.key, key)
        ttl = self._ttl_for_stamp(stamp)
        task, cached = self._claim_task(full_key, fetch, ttl=ttl, is_cacheable=is_cacheable)
        if not isinstance(cached, _Miss):
            return cached
        assert task is not None  # every non-hit path claims or joins a task

        return await self._await_bounded(self._await_shielded(task), deadline=deadline)

    def _off_loop[*Ts](self, fn: Callable[[*Ts], V], /, *args: *Ts) -> Coroutine[object, object, V]:
        if self._executor is None:
            return asyncio.to_thread(fn, *args)
        return run_in_executor_with_context(self._executor, fn, *args)

    @staticmethod
    async def _await_shielded(task: asyncio.Task[V]) -> V:
        return await asyncio.shield(task)

    async def _await_bounded(self, coro: Coroutine[object, object, V], *, deadline: float) -> V:
        bound = bounded_deadline(deadline)
        assert bound is not None  # `deadline` is set, so the narrowed bound is too
        remaining = bound - time.monotonic()
        if remaining <= 0:
            coro.close()  # Close the unawaited coroutine to avoid an asyncio warning.
            raise TimeoutError(self._timeout_message)
        return await asyncio.wait_for(coro, timeout=remaining)

    def _claim_task(
        self,
        full_key: tuple[str, K],
        fetch: Callable[[float], V],
        *,
        ttl: float,
        is_cacheable: Callable[[V], bool] | None,
    ) -> tuple[asyncio.Task[V] | None, V | _Miss]:
        """A task past its flight deadline is replaced, never joined."""
        with self._lock:
            now = self._clock()
            value = self._lookup_locked(full_key, now=now)
            if not isinstance(value, _Miss):
                return None, value
            existing = self._async_inflight.get(full_key)
            if existing is not None and time.monotonic() < existing[1]:
                return existing[0], _MISS
            flight_deadline = self._new_flight_deadline()
            task = asyncio.create_task(
                self._run_and_store(
                    full_key, fetch, flight_deadline, ttl=ttl, is_cacheable=is_cacheable
                ),
                context=detached_context(deadline=flight_deadline),
            )
            task.add_done_callback(_retrieve_exception)
            self._async_inflight[full_key] = (task, flight_deadline)
            return task, _MISS

    async def _run_and_store(
        self,
        full_key: tuple[str, K],
        fetch: Callable[[float], V],
        flight_deadline: float,
        *,
        ttl: float,
        is_cacheable: Callable[[V], bool] | None,
    ) -> V:
        """A thread already running at the deadline finishes independently."""
        this_task = asyncio.current_task()

        def fetch_unless_expired() -> V:
            _raise_if_flight_expired(flight_deadline)
            return fetch(flight_deadline)

        scope = asyncio.timeout(flight_deadline - time.monotonic())
        try:
            async with scope:
                value = await self._off_loop(fetch_unless_expired)
        except BaseException as exc:
            with self._lock:
                self._forget_task_locked(full_key, this_task)
            if isinstance(exc, TimeoutError) and scope.expired():
                raise _flight_expired() from None
            raise
        with self._lock:
            self._forget_task_locked(full_key, this_task)
            if time.monotonic() >= flight_deadline:  # its key may belong to a newer flight
                raise _flight_expired()
            if is_cacheable is None or is_cacheable(value):
                self._publish_locked(full_key, value, ttl=ttl, now=self._clock())
        return value

    def _forget_task_locked(
        self, full_key: tuple[str, K], task: asyncio.Task[object] | None
    ) -> None:
        entry = self._async_inflight.get(full_key)
        if entry is not None and entry[0] is task:
            del self._async_inflight[full_key]

    # Shared store, accessed under `self._lock`.

    def _lookup_locked(self, full_key: tuple[str, K], *, now: float) -> V | _Miss:
        entry = self._store.get(full_key)
        if entry is not None:
            expires_at, value = entry
            if expires_at > now:
                self._store.move_to_end(full_key)
                self._hits += 1
                return value
            self._drop_locked(full_key)  # expired: fall through, treat as a miss
        self._misses += 1
        return _MISS

    def _drop_locked(self, full_key: tuple[str, K]) -> None:
        del self._store[full_key]
        self._weight -= self._weights.pop(full_key, 0)

    def _publish_locked(self, full_key: tuple[str, K], value: V, *, ttl: float, now: float) -> None:
        if full_key in self._store:
            self._drop_locked(full_key)
        if self._weigh is not None and self._max_weight is not None:
            weight = self._weigh(value)
            if weight > self._max_weight:
                return
            self._weights[full_key] = weight
            self._weight += weight
        self._store[full_key] = (now + ttl, value)
        while len(self._store) > self._maxsize or (
            self._max_weight is not None and self._weight > self._max_weight
        ):
            evicted, _ = self._store.popitem(last=False)
            self._weight -= self._weights.pop(evicted, 0)
            self._evictions += 1

    # Observability.

    def stats(self) -> Mapping[str, int]:
        with self._lock:
            counts = {
                "hits": self._hits,
                "misses": self._misses,
                "evictions": self._evictions,
                "entries": len(self._store),
            }
            if self._weigh is not None:
                counts["weight"] = self._weight
            return counts

    def clear(self) -> None:
        """Active flights run to completion."""
        with self._lock:
            self._store.clear()
            self._weights.clear()
            self._weight = 0
            self._sync_inflight.clear()
            self._async_inflight.clear()


def _ordered[K, V](
    hits: Mapping[K, V], keys: list[K], copy_result: Callable[[V], V] | None
) -> dict[K, V]:
    if copy_result is None:
        return {key: hits[key] for key in keys}
    return {key: copy_result(hits[key]) for key in keys}


def _wait_bounds[K, V](slot: _SyncSlot[K, V], deadline: float | None) -> tuple[float | None, float]:
    bound = bounded_deadline(deadline)
    flight_deadline = slot.flight.deadline
    return bound, flight_deadline if bound is None else min(bound, flight_deadline)


def _set_done(future: asyncio.Future[None]) -> None:
    if not future.done():
        future.set_result(None)


class _Miss:
    """Distinct from `None`, a legitimate cached value."""


_MISS = _Miss()
