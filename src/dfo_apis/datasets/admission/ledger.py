"""The byte ledger that admits work with a whole frame, and the caller class it charges.

Studio may have the whole budget. Outside and background callers together leave the Studio reserve
free, and background callers also have a cap, never wait and are refused while anyone is queued. A
context has at most one reservation, so a holder never grows.

A give-back never blocks, never raises and never runs ledger code inside ledger code, because
garbage collection can run one between any two bytecodes on any thread: it queues itself, and the
queue is applied when no thread is inside the ledger.
"""

from __future__ import annotations

import logging
import os
import queue
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from enum import StrEnum
from types import TracebackType
from typing import Self

from dfo_data_tools.materialise.vocabulary.errors import OverCeilingError
from dfo_data_tools.platform.telemetry.cloud_logging import JSON_FIELDS_ATTR
from dfo_data_tools.platform.wire.caller import (
    CALLER_KEY_PREFIXES,
    CONVERSATION_KEY_PREFIX,
    current_delivery_identity,
)

logger = logging.getLogger(__name__)

LEDGER_RETURN_FAILED = "datasets_ledger_return_failed"
LEDGER_RELEASED_TWICE = "datasets_ledger_released_twice"


class Tier(StrEnum):
    """The verified request tier used for both counters and class admission."""

    ANONYMOUS = "anonymous"
    SIGNED_IN = "signed-in"
    FIRST_PARTY = "first-party"


class CallerClass(StrEnum):
    """Who a reservation or a work seat is charged to (see the module docstring)."""

    studio = "studio"
    outside = "outside"
    background = "background"


_bound_class: ContextVar[CallerClass | None] = ContextVar("datasets_caller_class", default=None)
_class_seating: ContextVar[bool] = ContextVar("class_seating", default=False)


@contextmanager
def class_seating() -> Generator[None]:
    token = _class_seating.set(True)
    try:
        yield
    finally:
        _class_seating.reset(token)


def class_for_tier(tier: Tier) -> CallerClass:
    return CallerClass.outside if tier is Tier.ANONYMOUS else CallerClass.studio


def caller_class() -> CallerClass:
    bound = _bound_class.get()
    if bound is not None:
        return bound
    identity = current_delivery_identity()
    if identity.caller_source == "vouched" and identity.caller is not None:
        if identity.caller.startswith(CONVERSATION_KEY_PREFIX):
            return CallerClass.studio
        if _class_seating.get() and identity.caller.startswith(CALLER_KEY_PREFIXES["account"]):
            return class_for_tier(Tier.SIGNED_IN)
    return CallerClass.outside


@contextmanager
def admitting_as(caller: CallerClass) -> Generator[None]:
    token = _bound_class.set(caller)
    try:
        yield
    finally:
        _bound_class.reset(token)


class CapacityOverCeiling(OverCeilingError):
    """`too_many_rows` refused for capacity: the requested bytes exceed the class cap on this instance (`ByteLedger.cap`), as a price (`pricing`) finds, or pass what
    the holder reserved, or pass a
    bound the instance derives from its memory, as a frame1 document past the decode bound
    does (`render.Frame1PastDecodeBound`). The instance and its settings decide it, never the
    content of the work alone, so a comparison lets it propagate and records no verdict from
    it (`analysis.verify_analysis`, `recipe_replay.replay_recipe`). It answers as any
    `OverCeilingError` does."""


class AskAboveCap(ValueError):
    """A fault in the caller, which must price its work and refuse it before asking."""


def held_reservation() -> Reservation | None:
    return held_reservation_var.get()


held_reservation_var: ContextVar[Reservation | None] = ContextVar(
    "datasets_ledger_reservation", default=None
)


@dataclass(eq=False)
class Waiter:
    ask: int
    caller: CallerClass
    exclusive: bool
    granted: bool = False
    wake: queue.SimpleQueue[bool] = field(default_factory=queue.SimpleQueue)


class _ReturnKind(StrEnum):
    """What a give-back returns (`_Return`)."""

    release = "release"
    swap = "swap"


@dataclass(eq=False)
class _Return:
    """Built before it is given back, so the give-back itself only queues it."""

    kind: _ReturnKind
    reservation: Reservation


class _Depth(threading.local):
    """Above zero from before this thread takes the lock until after it releases it."""

    n = 0


@dataclass(eq=False)
class Reservation:
    """Bytes granted to one operation. Entering it binds it to the context, and exiting gives the
    bytes back.
    """

    ledger: ByteLedger
    ask: int
    caller: CallerClass
    exclusive: bool
    kind: str = "bytes"
    _released: bool = field(default=False, init=False)
    _token: Token[Reservation | None] | None = field(default=None, init=False)

    def _release_item(self) -> _Return:
        return _Return(_ReturnKind.swap if self.exclusive else _ReturnKind.release, self)

    @property
    def released(self) -> bool:
        with self.ledger._section():
            return self._released

    def release(self) -> None:
        """Never blocks or raises. A second release is skipped and logged."""
        self.ledger._give_back(self._release_item())

    def __enter__(self) -> Self:
        self._token = held_reservation_var.set(self)
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        try:
            if self._token is not None:
                held_reservation_var.reset(self._token)
        finally:
            self.release()


def holding() -> bool:
    return held_reservation_var.get() is not None


class ByteLedger:
    """The process's budget of resident bytes for frame holders.

    One plain lock guards the balances and the queue. A give-back takes no lock and changes no
    balance: it queues on `_returns` and pumps. Each critical section applies the queue as it starts
    and ends, grants once, releases the lock and only then emits its log lines.
    """

    def __init__(
        self,
        *,
        budget_bytes: int,
        studio_reserve_bytes: int,
        background_cap_bytes: int,
        build_charge: int,
        flat_charge: int,
    ) -> None:
        if not 0 <= studio_reserve_bytes < budget_bytes:
            raise ValueError("the Studio reserve must leave outside callers part of the budget")
        self.budget = budget_bytes
        self.build_charge = build_charge
        self.flat_charge = flat_charge
        self._non_studio_holder_cap = budget_bytes // min(build_charge, flat_charge)
        self._studio_holders = 1 if studio_reserve_bytes else 0
        outside_cap = budget_bytes - studio_reserve_bytes
        self._caps = {
            CallerClass.studio: budget_bytes,
            CallerClass.outside: outside_cap,
            CallerClass.background: min(background_cap_bytes, outside_cap),
        }
        self._lock = threading.Lock()
        self._depth = _Depth()
        self._returns: queue.SimpleQueue[_Return] = queue.SimpleQueue()
        # Log lines a critical section collected, emitted once it releases the lock.
        self._lines: list[tuple[int, str, dict[str, object]]] = []
        self._held = dict.fromkeys(CallerClass, 0)
        self._holders = 0
        self._non_studio_holders = 0
        self._exclusive_held = False
        self._queue: deque[Waiter] = deque()
        self._swaps = 0

    @classmethod
    def single(cls, charge: int) -> ByteLedger:
        """For a process that builds one frame at a time."""
        return cls(
            budget_bytes=charge,
            studio_reserve_bytes=0,
            background_cap_bytes=charge,
            build_charge=charge,
            flat_charge=charge,
        )

    @property
    def most_holders(self) -> int:
        """The holder count is bounded too, so that the store pool covers every holder. One more is
        kept for Studio when there is a Studio reserve.
        """
        return self._non_studio_holder_cap + self._studio_holders

    def cap(self, caller: CallerClass) -> int:
        return self._caps[caller]

    def held_by_class(self) -> dict[CallerClass, int]:
        """An exclusive reservation counts as the whole budget."""
        with self._section():
            return dict(self._held)

    def queued(self) -> int:
        with self._section():
            return len(self._queue)

    def swapping(self) -> bool:
        with self._section():
            return self._swaps > 0

    @contextmanager
    def _section(self) -> Generator[None]:
        """Raises:
        RuntimeError: The thread is inside the ledger already, which only a bug in the caller can
            cause.
        """
        depth = self._depth
        if depth.n:
            raise RuntimeError("a ledger operation that takes the lock ran inside the ledger")
        depth.n += 1
        try:
            self._lock.acquire()
        except BaseException:
            depth.n -= 1
            raise
        try:
            self._drain()
            yield
        finally:
            self._leave()

    def _give_back(self, item: _Return) -> None:
        """Never blocks, raises or takes a lock, so garbage collection may run it anywhere."""
        self._returns.put(item)
        self._pump()

    def _pump(self) -> None:
        depth = self._depth
        while not depth.n:
            depth.n += 1
            if not self._lock.acquire(blocking=False):
                depth.n -= 1
                return
            self._unlock()
            if self._returns.empty():
                return

    def _leave(self) -> None:
        """Pump again while give-backs are queued: one queued while this thread had the lock is this
        thread's to apply.
        """
        self._unlock()
        if not self._returns.empty():
            self._pump()

    def _unlock(self) -> None:
        try:
            self._drain()
            self._grant()
        finally:
            lines, self._lines = self._lines, []
            self._lock.release()
            self._depth.n -= 1
        for level, message, fields in lines:
            logger.log(level, message, extra={JSON_FIELDS_ATTR: fields})

    def _drain(self) -> None:
        """A give-back that fails changes no balance and is logged, and the rest still apply."""
        while True:
            try:
                item = self._returns.get_nowait()
            except queue.Empty:
                return
            try:
                self._apply(item)
            except Exception as exc:
                reservation = item.reservation
                returned = reservation.ask
                self._lines.append(
                    (
                        logging.ERROR,
                        f"ledger return failed kind={item.kind.value} bytes={returned}: {exc}",
                        {
                            "event": LEDGER_RETURN_FAILED,
                            "kind": item.kind.value,
                            "bytes": returned,
                            "caller_class": reservation.caller.value,
                            "holder_kind": reservation.kind,
                        },
                    )
                )

    def _apply(self, item: _Return) -> None:
        """The balance moves before the reservation is marked released.

        Raises:
            ValueError: The give-back exceeds the class reservation. Nothing changes.
        """
        reservation = item.reservation
        if reservation._released:
            self._lines.append(
                (
                    logging.WARNING,
                    f"ledger reservation released twice kind={reservation.kind}",
                    {
                        "event": LEDGER_RELEASED_TWICE,
                        "kind": item.kind.value,
                        "bytes": reservation.ask,
                        "holder_kind": reservation.kind,
                    },
                )
            )
            return
        self._give(reservation.ask, caller=reservation.caller, exclusive=reservation.exclusive)
        if item.kind is _ReturnKind.swap:
            # After the give-back, so one that raises leaves the swap counted.
            self._swaps -= 1
        reservation._released = True

    def _fits(self, waiter: Waiter) -> bool:
        if self._exclusive_held or self._holders >= self.most_holders:
            return False
        if waiter.exclusive:
            return self._holders == 0
        if (
            waiter.caller is not CallerClass.studio
            and self._non_studio_holders >= self._non_studio_holder_cap
        ):
            return False
        return self._bytes_fit(waiter.ask, waiter.caller)

    def _bytes_fit(self, ask: int, caller: CallerClass) -> bool:
        if self.budget - sum(self._held.values()) < ask:
            return False
        if caller is CallerClass.studio:
            return True
        non_studio = self._held[CallerClass.outside] + self._held[CallerClass.background]
        if non_studio + ask > self._caps[CallerClass.outside]:
            return False
        return caller is CallerClass.outside or (
            self._held[CallerClass.background] + ask <= self._caps[CallerClass.background]
        )

    def _take(self, waiter: Waiter) -> None:
        waiter.granted = True
        self._holders += 1
        if waiter.caller is not CallerClass.studio:
            self._non_studio_holders += 1
        if waiter.exclusive:
            self._exclusive_held = True
            self._held[waiter.caller] += self.budget
        else:
            self._held[waiter.caller] += waiter.ask

    def _grant(self) -> None:
        """Waiters are granted in arrival order within their class. An outside waiter that does not
        fit blocks only outside asks, and a Studio waiter blocks every ask behind it.
        """
        outside_blocked = False
        for waiter in list(self._queue):
            studio = waiter.caller is CallerClass.studio
            if not studio and outside_blocked:
                continue
            if self._fits(waiter):
                self._queue.remove(waiter)
                self._take(waiter)
                waiter.wake.put(True)
            elif studio:
                break
            else:
                outside_blocked = True

    def _give(self, ask: int, *, caller: CallerClass, exclusive: bool) -> None:
        """Raises:
        ValueError: The return exceeds what is reserved. Nothing changes.
        """
        returned = self.budget if exclusive else ask
        if returned > self._held[caller] or (exclusive and not self._exclusive_held):
            raise ValueError("the ledger was given back more than it granted")
        if exclusive:
            self._exclusive_held = False
        self._held[caller] -= returned
        self._holders -= 1
        if caller is not CallerClass.studio:
            self._non_studio_holders -= 1

    def _waiter(self, ask: int, caller: CallerClass) -> Waiter:
        held = held_reservation_var.get()
        if held is not None and held.ledger is self:
            # The ledger does not track owners by thread, so this ask could wait forever for the
            # current reservation's bytes.
            raise RuntimeError("this context already holds a reservation on this ledger")
        if ask > self._caps[caller]:
            raise AskAboveCap(
                f"an ask of {ask} bytes is above the {caller} class's cap of "
                f"{self._caps[caller]} bytes"
            )
        return Waiter(ask=ask, caller=caller, exclusive=False)

    def _reservation(self, waiter: Waiter) -> Reservation:
        return Reservation(
            ledger=self,
            ask=waiter.ask,
            caller=waiter.caller,
            exclusive=waiter.exclusive,
        )

    def try_reserve(self, ask: int, *, caller: CallerClass) -> Reservation | None:
        """Reserve without waiting, only while no ask is queued.

        Raises:
            AskAboveCap: `ask` is above `caller`'s class's cap.
            RuntimeError: The context already has a reservation, or the thread is inside the ledger.
        """
        waiter = self._waiter(ask, caller)
        with self._section():
            if self._queue or not self._fits(waiter):
                return None
            self._take(waiter)
        return self._reservation(waiter)

    def reserve(
        self,
        ask: int,
        *,
        caller: CallerClass,
        timeout: float | None,
        keep_waiting: Callable[[], bool] | None = None,
        poll_seconds: float = 0.1,
    ) -> Reservation | None:
        """Reserve `ask` bytes, waiting up to `timeout` seconds (`None` for ever), or return `None`.

        A background caller only tries. `keep_waiting` is asked outside the ledger's lock, since it
        may read a store or take another lock, and a false answer ends the wait.

        Raises:
            AskAboveCap: `ask` is above `caller`'s class's cap.
            RuntimeError: The context already has a reservation, or the thread is inside the ledger.
        """
        if caller is CallerClass.background:
            return self.try_reserve(ask, caller=caller)
        waiter = self._waiter(ask, caller)
        if keep_waiting is not None and not keep_waiting():
            return None
        ends = None if timeout is None else time.monotonic() + timeout
        with self._section():
            self._queue.append(waiter)
        try:
            while True:
                remaining = None if ends is None else ends - time.monotonic()
                if remaining is not None and remaining <= 0:
                    break
                wait = remaining
                if keep_waiting is not None:
                    wait = poll_seconds if remaining is None else min(remaining, poll_seconds)
                if self._await_grant(waiter, wait):
                    break
                if keep_waiting is not None and not keep_waiting():
                    self._withdraw(waiter)
                    return None
        except BaseException:
            # A raising `keep_waiting` or an interrupted wait leaves no ask queued and no bytes
            # granted to nobody.
            self._withdraw(waiter)
            raise
        return self._reservation(waiter) if self._settle(waiter) else None

    @staticmethod
    def _await_grant(waiter: Waiter, timeout: float | None) -> bool:
        try:
            waiter.wake.get(timeout=timeout)
        except queue.Empty:
            return False
        return True

    def _settle(self, waiter: Waiter) -> bool:
        """A waiter not granted leaves the queue, which may unblock the asks behind it."""
        with self._section():
            if waiter.granted:
                return True
            self._queue.remove(waiter)
            return False

    def _withdraw(self, waiter: Waiter) -> None:
        with self._section():
            if not waiter.granted:
                if waiter in self._queue:
                    self._queue.remove(waiter)
                    if waiter.exclusive:
                        self._swaps -= 1
                return
            granted = Reservation(
                ledger=self, ask=waiter.ask, caller=waiter.caller, exclusive=waiter.exclusive
            )
            self._returns.put(granted._release_item())

    @contextmanager
    def exclusive(self) -> Generator[None]:
        """Wait until the ledger is empty, then reserve its whole budget for the block.

        A graph release swap runs under it, since the old and new views are both resident while the
        new one loads. It is charged to Studio, so it blocks every ask queued behind it.

        Raises:
            RuntimeError: The thread is inside the ledger.
        """
        waiter = Waiter(ask=self.budget, caller=CallerClass.studio, exclusive=True)
        with self._section():
            self._swaps += 1
            self._queue.append(waiter)
        try:
            self._await_grant(waiter, None)
        except BaseException:
            self._withdraw(waiter)
            raise
        # Built before the block, so ending it only queues the give-back.
        hold = Reservation(ledger=self, ask=self.budget, caller=CallerClass.studio, exclusive=True)
        end = hold._release_item()
        try:
            yield
        finally:
            self._give_back(end)


def rss_bytes() -> int:
    if sys.platform == "darwin":
        return _darwin_rss_bytes()
    with open("/proc/self/statm", encoding="ascii") as statm:
        return int(statm.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")


def _darwin_rss_bytes() -> int:
    import ctypes
    import ctypes.util

    class _BasicInfo(ctypes.Structure):
        _fields_ = [
            ("virtual_size", ctypes.c_uint64),
            ("resident_size", ctypes.c_uint64),
            ("resident_size_max", ctypes.c_uint64),
            ("user_time", ctypes.c_uint32 * 2),
            ("system_time", ctypes.c_uint32 * 2),
            ("policy", ctypes.c_int),
            ("suspend_count", ctypes.c_int),
        ]

    libc = ctypes.CDLL(ctypes.util.find_library("c"))
    info = _BasicInfo()
    count = ctypes.c_uint(ctypes.sizeof(info) // 4)
    task = ctypes.c_uint.in_dll(libc, "mach_task_self_")
    libc.task_info(task, 20, ctypes.byref(info), ctypes.byref(count))
    return info.resident_size


__all__ = [
    "AskAboveCap",
    "ByteLedger",
    "CallerClass",
    "CapacityOverCeiling",
    "Reservation",
    "admitting_as",
    "caller_class",
    "holding",
    "rss_bytes",
]
