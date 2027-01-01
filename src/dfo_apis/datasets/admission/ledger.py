"""The byte ledger that admits work with a whole frame, and the caller class it charges.

`ByteLedger` has a budget of resident bytes. A frame holder reserves bytes before it touches
frame bytes (`admission.bounded_materialise_slot`) and gives them back when its work ends. A
reservation is granted when the ledger has the bytes free and the caller's class stays within
its cap:

- `CallerClass.studio`, a Studio conversation's request, may have the whole budget;
- `CallerClass.outside`, every other foreground request, and `CallerClass.background` together
  have at most the budget less the Studio reserve, so a Studio request finds one build's bytes
  free whenever no exclusive holder runs.
- `CallerClass.background`, a background mint, has at most its cap, never waits, and is
  refused while any caller is queued.

Waiters are granted in arrival order within their class, and a grant stays in its class until the
caller returns it. An outside waiter that cannot have its bytes blocks only the outside asks behind
it, so a Studio ask passes it. A Studio waiter blocks every ask behind it, since any later grant
would take from the bytes it waits on. An ask above its class's cap raises `AskAboveCap`: no holder
may have more than its class may, so a caller prices its work (`pricing`) and refuses it past the
cap before it asks. A holder has the bytes live now and never grows: a context has at most one
reservation on a ledger, and a slot entered while it has one raises
(`admission.bounded_materialise_slot`). The settings keep every configured charge within each class
cap (`config.DatasetsBuildSettings`). The settings keep a render that folds a frame at the fold
ceiling to one group within the outside class's cap (`config.fold_rows_fitting`), and a frame1
document's decode within the flat charge (`config.frame1_decode_fitting`). A fold that keeps more
groups refuses on its price (`pricing.render`). A release swap is the only exclusive reservation
(`ByteLedger.exclusive`): it is charged to Studio, waits for an empty ledger, has all of it, and
blocks every ask behind it.

An ask has the bytes it names, a small publish's few kilobytes included. Beside the bytes the
ledger counts its holders and admits at most `ByteLedger.most_holders` at once, whatever each
asks, so the store pool check (`config.check_pool_covers_holders`) covers every holder. Outside
and background callers together have at most the budget over the smaller configured charge. A
ledger with a Studio reserve keeps one holder more for Studio, as it keeps bytes, and Studio
may take any holder free, so a Studio ask that finds its bytes free also finds a holder, beside
outside holders of a few kilobytes each.

A reservation lasts as long as the bytes it prices, which the block that reserved them frees.
A release swap waits for the holders granted before it, each of which waits only on the store
reads and writes it prices, and the requests queued behind the swap also wait for the swap to
finish.

A give-back never blocks, never raises into its caller and never runs ledger code inside ledger
code. Garbage collection can close an abandoned slot or end an abandoned coroutine
between any two bytecodes on any thread, so every operation that returns
bytes (a release, the end of an exclusive reservation) only queues itself and applies the queue when
no thread is inside the ledger. When one is, that thread applies it as it leaves (`ByteLedger._give_back`). A give-back that returns more than
the class reserved changes nothing and logs `LEDGER_RETURN_FAILED`, and a second release of one
reservation is skipped and logs `LEDGER_RELEASED_TWICE`. A waiter blocks outside the ledger's
lock until a grant wakes it, so no give-back waits on a timer to reach it.

`caller_class` names the class of the request in context. Work admitted under a separate class binds that class (`admitting_as`). A class executor binds the class of each job it seats
(`class_executor.ClassExecutor.run_seated`, which `run` calls), a background mint binds the
background class, and a verification the outside class. With none bound, a request is
`studio` when its delivery identity's caller is a vouched `conversation:` caller
(`dfo_data_tools.platform.wire.caller.CONVERSATION_KEY_PREFIX`), and `outside` otherwise. A vouched `ip:` or
`user:` caller that names the Studio surface in `x-dfo-surface` is `outside`.

`rss_bytes` reads the process's resident set for the grant log, which records reserved and resident bytes separately. If resident bytes exceed
reserved bytes, the reservation underestimates the memory used.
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
"""The event of the ERROR line the ledger logs for a give-back it could not apply, a return of
more than a class holds, which leaves every balance as it was (`ByteLedger._drain`)."""

LEDGER_RELEASED_TWICE = "datasets_ledger_released_twice"
"""The event of the WARNING line the ledger logs for a second release of one reservation, which
it skips (`Reservation.release`)."""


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
    """Apply verified account tiers to v1 requests using the shared class executors."""
    token = _class_seating.set(True)
    try:
        yield
    finally:
        _class_seating.reset(token)


def class_for_tier(tier: Tier) -> CallerClass:
    """The byte ledger's caller class for a verified foreground tier."""
    return CallerClass.outside if tier is Tier.ANONYMOUS else CallerClass.studio


def caller_class() -> CallerClass:
    """The bound class, otherwise the eligible tier of the vouched v1 delivery identity."""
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
    """Bind `caller` as the class of the work started in the block."""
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
    """A request above its class cap, which cannot be granted without
    breaking the class's cap. A caller that asks one has priced its work past what the ledger
    admits, a fault in the caller."""


def held_reservation() -> Reservation | None:
    """The reservation in the current context, or `None`."""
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
    # `_grant` puts to it once it grants the waiter, which blocks on it outside the lock.
    wake: queue.SimpleQueue[bool] = field(default_factory=queue.SimpleQueue)


class _ReturnKind(StrEnum):
    """What a give-back returns (`_Return`)."""

    release = "release"
    """A reservation's bytes and holder."""
    swap = "swap"
    """The whole ledger an exclusive hold held (`ByteLedger.exclusive`)."""


@dataclass(eq=False)
class _Return:
    """One give-back on the ledger's queue (`ByteLedger._give_back`). It is built before it is
    given back, so the give-back itself only queues it."""

    kind: _ReturnKind
    # A release reads the reservation's bytes when it applies.
    reservation: Reservation


class _Depth(threading.local):
    """How deep in the ledger this thread is: one from before it takes the lock until after it
    releases it, so above zero covers every moment it keeps the lock."""

    n = 0


@dataclass(eq=False)
class Reservation:
    """Bytes the ledger granted one operation. Entering it associates the reservation with the current context, so
    a slot entered inside it raises (`admission.bounded_materialise_slot`). Exiting it gives
    the bytes back.

    `ask` is the granted byte count. `kind` names
    the holder it was priced for (`pricing.PriceKind`), as the slot that took it records it
    (`admission.bounded_materialise_slot`), for the log.

    Every change to the reserved bytes or the holder count runs under the ledger's lock."""

    ledger: ByteLedger
    ask: int
    caller: CallerClass
    exclusive: bool
    kind: str = "bytes"
    _released: bool = field(default=False, init=False)
    _token: Token[Reservation | None] | None = field(default=None, init=False)

    def _release_item(self) -> _Return:
        """The give-back that releases it (`ByteLedger._give_back`)."""
        return _Return(_ReturnKind.swap if self.exclusive else _ReturnKind.release, self)

    @property
    def released(self) -> bool:
        """Whether the bytes were given back."""
        with self.ledger._section():
            return self._released

    def release(self) -> None:
        """Give the bytes back. It never blocks and never raises: it queues the release, which
        the ledger applies at once or as the thread inside it leaves (`ByteLedger._give_back`).
        A second release is skipped and logged (`LEDGER_RELEASED_TWICE`)."""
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
    """Whether the current context has a ledger reservation."""
    return held_reservation_var.get() is not None


class ByteLedger:
    """The process's budget of resident bytes for frame holders (see the module docstring).

    `build_charge` is what an inline build, rebuild or refresh reserves (`pricing.build`), and
    `flat_charge` the bytes the frame1 decode bound fits (`config.frame1_decode_fitting`). The
    smaller of the two sizes the holder count (`most_holders`).

    One plain lock guards the balances and the queue, and every critical section takes it
    through `_section` or `_pump`. Garbage collection can run a finaliser, a collected
    generator's exit or an abandoned coroutine's `finally` between any two bytecodes on any
    thread, one inside a critical section included, so a give-back acquires no lock and changes no
    balance: it queues on `_returns` and pumps (`_give_back`). Each critical section applies the
    queued give-backs as it starts and as it ends, grants once, then releases the lock, and a
    thread that leaves one with give-backs still queued pumps again. A critical section acquires only the ledger lock. It emits its buffered log lines after releasing the lock.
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
        # The release swaps queued or with the ledger (`exclusive`).
        self._swaps = 0

    @classmethod
    def single(cls, charge: int) -> ByteLedger:
        """A ledger that admits one holder of `charge` at a time, for a process that builds one
        frame at a time (the worker, maintenance runs)."""
        return cls(
            budget_bytes=charge,
            studio_reserve_bytes=0,
            background_cap_bytes=charge,
            build_charge=charge,
            flat_charge=charge,
        )

    @property
    def most_holders(self) -> int:
        """The most holders the ledger admits at once, whatever each asks: the budget over the
        smaller configured charge, as many as could have a charge each, which bounds callers
        other than Studio, and one more kept for Studio when the ledger has a Studio reserve."""
        return self._non_studio_holder_cap + self._studio_holders

    def cap(self, caller: CallerClass) -> int:
        """The byte cap for `caller`'s class. An ask above it raises `AskAboveCap`."""
        return self._caps[caller]

    def held_by_class(self) -> dict[CallerClass, int]:
        """The current byte reservations by class. An exclusive reservation counts for the whole budget."""
        with self._section():
            return dict(self._held)

    def queued(self) -> int:
        """The asks waiting now."""
        with self._section():
            return len(self._queue)

    def swapping(self) -> bool:
        """Whether a release swap waits for the ledger or has it (`exclusive`)."""
        with self._section():
            return self._swaps > 0

    @contextmanager
    def _section(self) -> Generator[None]:
        """A critical section that may wait for the lock: every operation but a give-back.

        Raises:
            RuntimeError: The thread is inside the ledger already, as code that garbage
                collection runs inside a critical section is. No give-back path reaches an
                operation that waits for the lock, so this is a bug in the caller.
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
        """Queue `item` and pump. Every give-back enters here, whoever calls it: a release and the
        end of an exclusive reservation. It never blocks and never raises, and it acquires no lock,
        so garbage collection may run it anywhere, inside a critical section included."""
        self._returns.put(item)
        self._pump()

    def _pump(self) -> None:
        """Apply the queued give-backs, unless this thread is inside the ledger, which applies
        them as it leaves, or another thread keeps the lock, which applies them as it leaves
        (`_leave`)."""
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
        """End a critical section (`_unlock`), and pump while give-backs are queued: one queued
        while another thread had the lock was queued before that thread released it, and that
        thread looks after the release."""
        self._unlock()
        if not self._returns.empty():
            self._pump()

    def _unlock(self) -> None:
        """Apply the queued give-backs, grant once, release the lock, lower the depth, and emit
        the lines the section collected."""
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
        """Apply each queued give-back, each in its `try`: one that fails leaves every
        balance as it was and logs `LEDGER_RETURN_FAILED`, and the rest still apply. Called
        with the lock."""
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
        """Apply one give-back: move the balance, then mark the reservation released. Called
        with the lock.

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
        """Whether `waiter` can be granted now. Called with the lock already acquired."""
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
        """Whether `ask` more bytes for `caller` fit the budget and the class caps now. Called
        with the lock."""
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
        """Grant queued waiters in arrival order (module docstring) and wake each one granted.
        Called with the lock, once as each critical section ends."""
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
        """Take `ask` (the whole budget when `exclusive`) off `caller`'s reserved bytes, and its
        holder off the holders. Called with the lock (`_apply`), which grants the waiters it
        frees as the section ends.

        Raises:
            ValueError: A return exceeding the class reservation, or an exclusive return with no
                active exclusive reservation. Nothing changes.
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
            # The ledger does not track owners by thread, so this ask could wait forever
            # for the current reservation to release its bytes. A holder never grows (`admission.bounded_materialise_slot`).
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
        """Reserve `ask` bytes without waiting, only while no ask is queued, and return the
        reservation or `None`.

        Raises:
            AskAboveCap: `ask` is above `caller`'s class's cap.
            RuntimeError: The context already has a reservation on this ledger, or the
                thread is inside the ledger (`reserve`).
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
        """Reserve `ask` bytes for `caller`, waiting in arrival order up to `timeout` seconds
        (`None` waits as long as it takes), and return the reservation, or `None` when the wait
        ended first. A background caller only tries (`try_reserve`). The wait blocks outside
        the ledger's lock until a grant wakes it, so a give-back on any thread grants it at
        once.

        `keep_waiting` is asked before the wait and every `poll_seconds` of it, outside the
        ledger's lock, since it may read a store or take another lock. A false answer ends the
        wait with nothing reserved. Without it, the wait looks at nothing until its deadline.

        Raises:
            AskAboveCap: `ask` is above `caller`'s class's cap.
            RuntimeError: The context already has a reservation on this ledger, or the
                thread is inside the ledger, as code that garbage collection runs inside a
                critical section is.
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
            # A raising `keep_waiting` or an interrupted wait does not leave any ask queued and no
            # bytes granted to nobody.
            self._withdraw(waiter)
            raise
        return self._reservation(waiter) if self._settle(waiter) else None

    @staticmethod
    def _await_grant(waiter: Waiter, timeout: float | None) -> bool:
        """Block outside the lock until `waiter` is granted or `timeout` seconds pass (`None`
        waits as long as it takes), and return whether it was granted."""
        try:
            waiter.wake.get(timeout=timeout)
        except queue.Empty:
            return False
        return True

    def _settle(self, waiter: Waiter) -> bool:
        """Whether `waiter` ends its wait granted. One that was not leaves the queue, and the
        asks it blocked may go."""
        with self._section():
            if waiter.granted:
                return True
            self._queue.remove(waiter)
            return False

    def _withdraw(self, waiter: Waiter) -> None:
        """Take `waiter` out of the queue, giving back the bytes it was granted meanwhile."""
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
        """Wait until the ledger is empty, then reserve its full budget for the block. The
        block runs without any frame holders. A graph release
        swap runs under it, since the old and new release's views are both resident while the
        new one loads, and the budget is the room they load in.
        It is charged to Studio, so it blocks every ask queued behind it.

        It waits as long as the holders granted before it take to finish, and the asks behind
        it for those holders and the block to finish.

        Raises:
            RuntimeError: The thread is inside the ledger (`reserve`).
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
    """This process's resident set size now, in bytes."""
    if sys.platform == "darwin":
        return _darwin_rss_bytes()
    with open("/proc/self/statm", encoding="ascii") as statm:
        return int(statm.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")


def _darwin_rss_bytes() -> int:
    """`resident_size` of `task_info(MACH_TASK_BASIC_INFO)`, for local runs."""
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
