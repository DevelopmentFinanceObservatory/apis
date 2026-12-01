"""The byte ledger that admits work holding a whole frame, and the caller class it charges.

`ByteLedger` holds a budget of resident bytes. A frame holder reserves bytes before it touches
frame bytes (`admission.bounded_materialise_slot`) and gives them back when its work ends. A
reservation is granted when the ledger has the bytes free and the caller's class stays within
its cap:

- `CallerClass.studio`, a Studio conversation's request, may hold the whole budget;
- `CallerClass.outside`, every other foreground request, and `CallerClass.background` together
  hold at most the budget less the Studio reserve, so a Studio request finds one build's bytes
  free whenever no exclusive holder runs;
- `CallerClass.background`, a background mint, holds at most its own cap, never waits, and is
  refused while any caller is queued.

Waiters are granted in arrival order within their class. A waiting ask can move to the Studio class
in its place while its `lift` answers true, and back once it answers false
(`ByteLedger.reserve`), as a shared rebuild does while a Studio caller waits on it
(`admission.RebuildFlights.turn`). The class an ask is granted in holds until it is given
back, except that a lifted ask granted as Studio moves back to its own class once its lift
lapses, when its bytes fit there then (`Reservation.unlift`); one that does not fit keeps
Studio's bytes until it ends. An outside waiter that cannot have its bytes blocks only the
outside asks behind it, so a Studio ask passes it. A Studio waiter blocks every ask behind it, since
any later grant would take from the bytes it waits on. An ask above its class's cap raises
`AskAboveCap`: no holder may hold more than its class may, so a caller prices its work
(`pricing`) and refuses it past the cap before it asks. A holder holds the bytes live now. It adds bytes only inside
a scope that gives them back when it ends and never waits for them (`Reservation.beside`), as a
publish does for a stored frame it reads beside its own (`doors.publish.publish_built_frame`),
and it hands back bytes it no longer keeps (`Reservation.shrink_to`). The settings keep every configured charge within each
class cap (`config.DatasetsBuildSettings`), and the publish door bounds each publish's ask by its class's cap
(`doors.publish.publish_decoded_cap`). The settings keep a render that folds a frame at the fold
ceiling to one group within the outside class's cap (`config.fold_rows_fitting`), and a frame1
document's decode within the flat charge (`config.frame1_decode_fitting`). A fold that keeps more
groups refuses on its price (`pricing.render`). A release swap is the one exclusive hold
(`ByteLedger.exclusive`): it is charged to Studio, waits for an empty ledger, holds all of it, and
blocks every ask behind it.

An ask holds the bytes it names, a small publish's few kilobytes included. Beside the bytes the
ledger counts its holders and admits at most `ByteLedger.most_holders` at once, whatever each
asks, so the store pool check (`config.check_pool_covers_holders`) covers every holder. Outside
and background callers together hold at most the budget over the smaller configured charge. A
ledger with a Studio reserve keeps one holder more for Studio, as it keeps bytes, and Studio
may take any holder free, so a Studio ask that finds its bytes free also finds a holder, beside
outside holders of a few kilobytes each.

A reservation is held for as long as the bytes it prices live. A holder whose bytes outlive
the block that reserved them, as a file sent after its render ends, hands the reservation to
the code that frees them (`Reservation.hand_over`), which gives the bytes back when it frees
them. The hand-over shrinks the reservation to the bytes that code keeps and takes it out of
the holders `most_holders` counts, since that code reads no store, so a client that reads
slowly holds its bytes and no holder. A release swap waits on holders alone, never on a client:
its exclusive ask cuts off at once every hand-over made before it queued
(`HandedBytes.on_cut_off`), whose code stops and gives its bytes back, and a hand-over while it
waits or holds refuses retryably (`MintBackpressure`). So the swap waits for the holders
granted before it, each of which waits only on the store reads and writes it prices, and the
asks queued behind it wait no longer than that and the swap.

A give-back never blocks, never raises into its caller and never runs ledger code inside ledger
code. Garbage collection can free a handed-over owner, close an abandoned scope or end an
abandoned coroutine between any two bytecodes on any thread, so every operation that returns
bytes (a release, the end of a scope beside a reservation, the end of an exclusive hold) only
queues itself and applies the queue when no thread is inside the ledger. When one is, that
thread applies it as it leaves (`ByteLedger._give_back`). A give-back that returns more than
its class holds changes nothing and logs `LEDGER_RETURN_FAILED`, and a second release of one
reservation is skipped and logs `LEDGER_RELEASED_TWICE`. A waiter blocks outside the ledger's
lock until a grant wakes it, so no give-back waits on a timer to reach it.

`caller_class` names the class of the request in context. Work that is admitted as a class of
its own binds it (`admitting_as`). The work executor binds the class of each job it seats
(`door_executor.DoorExecutor.run_seated`, which `run` calls), a background mint binds the
background class, and a verification the outside class. With none bound, a request is
`studio` when its delivery identity's caller is a vouched `conversation:` caller
(`dfo_platform.caller.CONVERSATION_KEY_PREFIX`), and `outside` otherwise. A vouched `ip:` or
`user:` caller that names the Studio surface in `x-dfo-surface` is `outside`.

`rss_bytes` reads the process's resident set for the grant line, which logs held and resident
bytes side by side, so a line whose resident bytes outgrow its held bytes names a charge that
under-weighs its holder.
"""

from __future__ import annotations

import logging
import os
import queue
import sys
import threading
import time
import weakref
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from enum import StrEnum
from types import TracebackType
from typing import Self

from datasets_api.doors.mint_errors import MintBackpressure
from dfo_platform.caller import CONVERSATION_KEY_PREFIX, current_delivery_identity
from dfo_platform.cloud_logging import JSON_FIELDS_ATTR
from materialise.errors import OverCeilingError

logger = logging.getLogger(__name__)

LEDGER_RETURN_FAILED = "datasets_ledger_return_failed"
"""The event of the ERROR line the ledger logs for a give-back it could not apply, a return of
more than a class holds, which leaves every balance as it was (`ByteLedger._drain`)."""

LEDGER_RELEASED_TWICE = "datasets_ledger_released_twice"
"""The event of the WARNING line the ledger logs for a second release of one reservation, which
it skips, as when an explicit release races its owner's finalizer (`Reservation.release`)."""


class CallerClass(StrEnum):
    """Who a reservation or a work seat is charged to (see the module docstring)."""

    studio = "studio"
    outside = "outside"
    background = "background"


_bound_class: ContextVar[CallerClass | None] = ContextVar("datasets_caller_class", default=None)


def caller_class() -> CallerClass:
    """The class of the request in context: the one `admitting_as` bound, else `studio` for a
    vouched `conversation:` caller and `outside` for any other, a vouched `ip:` or `user:`
    caller that names the Studio surface included."""
    bound = _bound_class.get()
    if bound is not None:
        return bound
    identity = current_delivery_identity()
    if (
        identity.caller_source == "vouched"
        and identity.caller is not None
        and identity.caller.startswith(CONVERSATION_KEY_PREFIX)
    ):
        return CallerClass.studio
    return CallerClass.outside


@contextmanager
def admitting_as(caller: CallerClass) -> Iterator[None]:
    """Bind `caller` as the class of the work started in the block."""
    token = _bound_class.set(caller)
    try:
        yield
    finally:
        _bound_class.reset(token)


class CapacityOverCeiling(OverCeilingError):
    """`over_ceiling` refused for capacity: the bytes a holder would hold pass what its class
    may hold on this instance (`ByteLedger.cap`), as a price (`pricing`) or a scope beside a
    held reservation (`Reservation.beside`) finds, or pass what the holder reserved, or pass a
    bound the instance derives from its memory, as a frame1 document past the decode bound
    does (`render.Frame1PastDecodeBound`). The instance and its settings decide it, never the
    content of the work alone, so a comparison lets it propagate and records no verdict from
    it (`analysis.verify_analysis`, `recipe_replay.replay_recipe`). It answers as any
    `OverCeilingError` does."""


class AskAboveCap(ValueError):
    """An ask of more bytes than its class may hold, which no grant could serve without
    breaking the class's cap. A caller that asks one has priced its work past what the ledger
    admits, a fault in the caller."""


def held_reservation() -> Reservation | None:
    """The reservation the context holds, `None` when it holds none."""
    return _held.get()


_held: ContextVar[Reservation | None] = ContextVar("datasets_ledger_reservation", default=None)


@dataclass(eq=False)
class _Waiter:
    ask: int
    caller: CallerClass
    exclusive: bool
    granted: bool = False
    # The class a lifted waiter returns to when its lift lapses (`ByteLedger._set_lift`).
    lifted_from: CallerClass | None = None
    # `_grant` puts to it once it grants the waiter, which blocks on it outside the lock.
    wake: queue.SimpleQueue[bool] = field(default_factory=queue.SimpleQueue)


class _ReturnKind(StrEnum):
    """What a give-back returns (`_Return`)."""

    release = "release"
    """A reservation's bytes and holder, or a handed-over reservation's kept bytes."""
    beside = "beside"
    """The bytes of a scope beside a reservation (`Reservation.beside`)."""
    swap = "swap"
    """The whole ledger an exclusive hold held (`ByteLedger.exclusive`)."""


@dataclass(eq=False)
class _Return:
    """One give-back on the ledger's queue (`ByteLedger._give_back`). It is built before it is
    given back, so the give-back itself only queues it."""

    kind: _ReturnKind
    reservation: Reservation
    # A scope's bytes. A release reads the reservation's bytes when it applies, since a move
    # between classes (`Reservation.unlift`) may change them until then.
    extra: int = 0


class _Depth(threading.local):
    """How deep in the ledger this thread is: one from before it takes the lock until after it
    releases it, so above zero covers every moment it holds the lock."""

    n = 0


class HandedBytes:
    """The bytes a reservation handed over to the code that frees them
    (`Reservation.hand_over`). Calling it gives them back, once. A release swap cuts them off
    (`ByteLedger.exclusive`): the code holding them registers what stops it
    (`on_cut_off`), and that call gives the bytes back as it stops."""

    def __init__(self, give_back: Callable[[], object] = lambda: None) -> None:
        self._give_back = give_back
        self._lock = threading.Lock()
        self._cut = False
        self._on_cut: Callable[[], object] | None = None

    def __call__(self) -> None:
        self._give_back()

    @property
    def cut(self) -> bool:
        """Whether a release swap cut the bytes off."""
        return self._cut

    def on_cut_off(self, cut_off: Callable[[], object]) -> None:
        """Call `cut_off` once a release swap cuts these bytes off, at once when one already
        has, from the thread that cuts them off. It must not wait."""
        with self._lock:
            self._on_cut = cut_off
            cut = self._cut
        if cut:
            cut_off()

    def cut_off(self) -> None:
        """Cut the bytes off: call what `on_cut_off` registered, once."""
        with self._lock:
            if self._cut:
                return
            self._cut = True
            on_cut = self._on_cut
        if on_cut is not None:
            on_cut()


@dataclass(eq=False)
class Reservation:
    """Bytes the ledger granted one operation. Entering it marks the context as holding it, so
    a slot entered inside it opens a scope beside it (`admission.bounded_materialise_slot`).
    Exiting it gives the bytes back, unless they were handed over (`hand_over`).

    `ask` is the bytes it holds outside any scope: what it was granted, less what it shrank by
    (`shrink_to`). The scopes open beside it (`beside`) hold `beside_bytes` more. `kind` names
    the holder it was priced for (`pricing.PriceKind`), as the slot that took it records it
    (`admission.bounded_materialise_slot`), for the log. `lifted_from` is the class a lifted
    ask was asked as, while it holds Studio's bytes in its place (`unlift`).

    A move between classes (`unlift`) runs on another thread than the holder's, so every change
    to the class, the bytes held or the holder count runs under the ledger's lock."""

    ledger: ByteLedger
    ask: int
    caller: CallerClass
    exclusive: bool
    kind: str = "bytes"
    lifted_from: CallerClass | None = None
    beside_bytes: int = field(default=0, init=False)
    _released: bool = field(default=False, init=False)
    _token: Token[Reservation | None] | None = field(default=None, init=False)
    # Set once handed over, when the reservation leaves the holders `most_holders` counts.
    _handed: HandedBytes | None = field(default=None, init=False)

    def _release_item(self) -> _Return:
        """The give-back that releases it (`ByteLedger._give_back`)."""
        return _Return(_ReturnKind.swap if self.exclusive else _ReturnKind.release, self)

    def hand_over(self, owner: object, *, keep: int) -> HandedBytes:
        """Keep `keep` of the bytes held outside any scope past the block that entered the
        reservation, for bytes the block hands on, as a response body sent after the work ends,
        and give the rest back now (`shrink_to`, never growing). The reservation then leaves
        the holders the ledger counts (`ByteLedger.most_holders`): the code it hands to frees
        bytes and reads no store, so a client that reads slowly pins no holder. The bytes kept
        are given back once: by the returned call, by `owner`, the object that holds them,
        being freed, or by the block ending on an error, whichever comes first. An owner freed
        by garbage collection gives them back from its finalizer, which only queues the
        release (`ByteLedger._give_back`). A release swap cuts them off
        (`HandedBytes.on_cut_off`). A second hand-over returns the first one's bytes and
        changes nothing.

        Raises:
            MintBackpressure: A release swap waits for the ledger or holds it, so the bytes
                could not outlive the block without stalling it. Nothing changes.
            ValueError: As `shrink_to`, for a reservation that is exclusive or released, or a
                negative `keep`.
            RuntimeError: Called inside the ledger, as `ByteLedger.reserve`.
        """
        ledger = self.ledger
        with ledger._section():
            if self._handed is None:
                if self.exclusive or self._released or keep < 0:
                    raise ValueError("a held, shared reservation shrinks to at most what it holds")
                if ledger._swaps:
                    raise MintBackpressure()
                finalizer = weakref.finalize(owner, ledger._give_back, self._release_item())
                handed = HandedBytes(finalizer)
                ledger._hand_over(handed, self, kept=min(keep, self.ask))
                self._handed = handed
            return self._handed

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

    def unlift(self) -> bool:
        """Move a reservation granted as Studio for a lifted ask back to the class it was asked
        as (`lifted_from`), its bytes, those of its scopes and its holder with it, when they
        fit that class now beside what is held (`ByteLedger.reserve`'s `lift`), and return
        whether it holds its own class's bytes now. One that does not fit keeps Studio's bytes
        and its work runs on: nothing is taken from a running holder. A reservation never
        lifted, or released, answers true and changes nothing."""
        return self.ledger._unlift(self)

    @contextmanager
    def beside(self, extra: int) -> Iterator[None]:
        """Hold `extra` bytes more for the block, beside the bytes held, and give them back when
        it ends, however it ends. It never waits: a holder waiting on more bytes could wait on
        bytes another waiter needs it to give back. It stays one holder, and scopes nest.

        Raises:
            CapacityOverCeiling: `bytes`, when the reservation with `extra` more passes its
                class's cap, so the block cannot run beside what is held on this instance.
            MintBackpressure: The bytes are not free now, or another ask is queued.
            ValueError: The reservation is exclusive or released, or `extra` is negative.
            RuntimeError: Called inside the ledger, as `ByteLedger.reserve`.
        """
        ledger = self.ledger
        with ledger._section():
            if self.exclusive or self._released or extra < 0:
                raise ValueError("only a held, shared reservation opens a scope beside it")
            cap = ledger.cap(self.caller)
            total = self.ask + self.beside_bytes + extra
            if total > cap:
                detail = (
                    f"holding {extra} bytes beside the {total - extra} held takes {total} "
                    f"bytes, more than the {cap} this caller may hold on this instance"
                )
                raise CapacityOverCeiling(
                    detail, detail=detail, ceiling_kind="bytes", count=total, cap=cap
                )
            if not ledger._add(extra, caller=self.caller):
                raise MintBackpressure()
            self.beside_bytes += extra
        scope_end = _Return(_ReturnKind.beside, self, extra)
        try:
            yield
        finally:
            ledger._give_back(scope_end)

    def shrink_to(self, kept: int) -> None:
        """Keep `kept` of the bytes held outside any scope and give the rest back now, granting
        the waiters they free, for a holder whose work freed bytes before it ends.

        Raises:
            ValueError: The reservation is exclusive or released, or `kept` is negative or more
                than it holds outside any scope.
            RuntimeError: Called inside the ledger, as `ByteLedger.reserve`.
        """
        with self.ledger._section():
            if self.exclusive or self._released or not 0 <= kept <= self.ask:
                raise ValueError("a held, shared reservation shrinks to at most what it holds")
            self.ledger._shrink(self, kept)

    def __enter__(self) -> Self:
        self._token = _held.set(self)
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        try:
            if self._token is not None:
                _held.reset(self._token)
        finally:
            if self._handed is None:
                self.release()
            elif exc_type is not None:
                self._handed()


def hand_over_held(owner: object, *, keep: int) -> HandedBytes:
    """`Reservation.hand_over` of the reservation the context holds, keeping `keep` bytes, or
    bytes that give back nothing and are never cut off where it holds none, as on a process
    with no ledger."""
    reservation = _held.get()
    if reservation is None:
        return HandedBytes()
    return reservation.hand_over(owner, keep=keep)


def shrink_held(kept: int) -> int:
    """`Reservation.shrink_to` of the reservation the context holds, to `kept` bytes when it
    holds more outside any scope, for a holder about to wait on what it does not price, a
    graph read or a client, keeping only the bytes that outlive the wait. Return the bytes it
    gave back, which a holder that must compute again after the wait holds beside the
    reservation for that work (`Reservation.beside`).

    It gives back nothing where the context holds no reservation, as on a process with no
    ledger, holds no more than `kept`, or holds a scope open beside the reservation
    (`Reservation.beside`): code inside a scope is a nested holder, which knows the bytes it
    keeps of its own work and none of the outer holder's.

    Raises:
        ValueError: `kept` is negative.
    """
    if kept < 0:
        raise ValueError("a reservation shrinks to a count of bytes")
    reservation = _held.get()
    if reservation is None:
        return 0
    with reservation.ledger._section():
        if (
            reservation.exclusive
            or reservation._released
            or reservation.beside_bytes
            or kept >= reservation.ask
        ):
            return 0
        given_back = reservation.ask - kept
        reservation.ledger._shrink(reservation, kept)
        return given_back


def holding() -> bool:
    """Whether the context holds a ledger reservation."""
    return _held.get() is not None


class ByteLedger:
    """The process's budget of resident bytes for frame holders (see the module docstring).

    `build_charge` is what an inline build, rebuild or refresh reserves (`pricing.build`), and
    `flat_charge` the bytes the frame1 decode bound fits (`config.frame1_decode_fitting`). The
    smaller of the two sizes the holder count (`most_holders`).

    One plain lock guards the balances and the queue, and every critical section takes it
    through `_section` or `_pump`. Garbage collection can run a finalizer, a collected
    generator's exit or an abandoned coroutine's `finally` between any two bytecodes on any
    thread, one inside a critical section included, so a give-back takes no lock and changes no
    balance: it queues on `_returns` and pumps (`_give_back`). Each critical section applies the
    queued give-backs as it starts and as it ends, grants once, then releases the lock, and a
    thread that leaves one with give-backs still queued pumps again. A critical section takes no
    other lock: it collects its log lines and emits them after the release.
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
        self._queue: deque[_Waiter] = deque()
        # Bytes handed over and not given back (`Reservation.hand_over`), and the release
        # swaps queued or holding the ledger (`exclusive`).
        self._handing: set[HandedBytes] = set()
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
        smaller configured charge, as many as could hold a charge each, which bounds callers
        other than Studio, and one more kept for Studio when the ledger has a Studio reserve."""
        return self._non_studio_holder_cap + self._studio_holders

    def cap(self, caller: CallerClass) -> int:
        """The bytes `caller`'s class may hold. An ask above it raises `AskAboveCap`."""
        return self._caps[caller]

    def held_by_class(self) -> dict[CallerClass, int]:
        """The bytes each class holds now, an exclusive holder counted at the whole budget."""
        with self._section():
            return dict(self._held)

    def queued(self) -> int:
        """The asks waiting now."""
        with self._section():
            return len(self._queue)

    @contextmanager
    def _section(self) -> Iterator[None]:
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
        """Queue `item` and pump. Every give-back enters here, whoever calls it: a release, a
        handed-over reservation's finalizer, the end of a scope beside a reservation and the
        end of an exclusive hold. It never blocks and never raises, and it takes no lock, so
        garbage collection may run it anywhere, inside a critical section included."""
        self._returns.put(item)
        self._pump()

    def _pump(self) -> None:
        """Apply the queued give-backs, unless this thread is inside the ledger, which applies
        them as it leaves, or another thread holds the lock, which applies them as it leaves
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
        while another thread held the lock was queued before that thread released it, and that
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
        """Apply each queued give-back, each in its own `try`: one that fails leaves every
        balance as it was and logs `LEDGER_RETURN_FAILED`, and the rest still apply. Called
        holding the lock."""
        while True:
            try:
                item = self._returns.get_nowait()
            except queue.Empty:
                return
            try:
                self._apply(item)
            except Exception as exc:
                reservation = item.reservation
                returned = item.extra if item.kind is _ReturnKind.beside else reservation.ask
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
        holding the lock.

        Raises:
            ValueError: The give-back returns more than its class holds, or a scope's bytes
                past what the reservation holds beside it. Nothing changes.
        """
        reservation = item.reservation
        if item.kind is _ReturnKind.beside:
            if item.extra > reservation.beside_bytes:
                raise ValueError("a scope gave back more than it held beside its reservation")
            self._return(item.extra, caller=reservation.caller)
            reservation.beside_bytes -= item.extra
            return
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
        if reservation._handed is None:
            self._give(reservation.ask, caller=reservation.caller, exclusive=reservation.exclusive)
        else:
            # A handed-over reservation left the holders when it was handed over.
            self._return(reservation.ask, caller=reservation.caller, handed=reservation._handed)
        if item.kind is _ReturnKind.swap:
            # After the give-back, so one that raises leaves the swap counted.
            self._swaps -= 1
        reservation._released = True

    def _fits(self, waiter: _Waiter) -> bool:
        """Whether `waiter` can be granted now. Called holding the lock."""
        if self._exclusive_held or self._holders >= self.most_holders:
            return False
        if waiter.exclusive:
            # A handed-over reservation holds bytes and no holder (`Reservation.hand_over`).
            return self._holders == 0 and not any(self._held.values())
        if (
            waiter.caller is not CallerClass.studio
            and self._non_studio_holders >= self._non_studio_holder_cap
        ):
            return False
        return self._bytes_fit(waiter.ask, waiter.caller)

    def _bytes_fit(self, ask: int, caller: CallerClass) -> bool:
        """Whether `ask` more bytes for `caller` fit the budget and the class caps now. Called
        holding the lock."""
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

    def _take(self, waiter: _Waiter) -> None:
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
        Called holding the lock, once as each critical section ends."""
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
        """Take `ask` (the whole budget when `exclusive`) off `caller`'s held bytes, and its
        holder off the holders. Called holding the lock (`_apply`), which grants the waiters it
        frees as the section ends.

        Raises:
            ValueError: A return of more than the class holds, or of an exclusive hold the
                ledger does not hold. Nothing changes.
        """
        returned = self.budget if exclusive else ask
        if returned > self._held[caller] or (exclusive and not self._exclusive_held):
            raise ValueError("the ledger was given back more than it granted")
        if exclusive:
            self._exclusive_held = False
        self._held[caller] -= returned
        self._drop_holder(caller)

    def _drop_holder(self, caller: CallerClass) -> None:
        """Take one holder of `caller`'s class off the holders. Called holding the lock."""
        self._holders -= 1
        if caller is not CallerClass.studio:
            self._non_studio_holders -= 1

    def _hand_over(self, handed: HandedBytes, reservation: Reservation, *, kept: int) -> None:
        """Shrink `reservation` to `kept` and take it off the holders, its kept bytes still
        held until `handed` gives them back (`Reservation.hand_over`). Called holding the
        lock."""
        self._held[reservation.caller] -= reservation.ask - kept
        reservation.ask = kept
        self._drop_holder(reservation.caller)
        self._handing.add(handed)

    def _shrink(self, reservation: Reservation, kept: int) -> None:
        """Shrink `reservation` to `kept`, at most what it holds outside any scope. Called
        holding the lock."""
        self._held[reservation.caller] -= reservation.ask - kept
        reservation.ask = kept

    def _add(self, extra: int, *, caller: CallerClass) -> bool:
        """Add `extra` bytes to `caller`'s held bytes, for a scope beside a held reservation, and
        return whether it did: only while no ask is queued and the bytes fit beside what is held
        as an ask of its class would (`Reservation.beside`). Called holding the lock."""
        if self._queue or not self._bytes_fit(extra, caller):
            return False
        self._held[caller] += extra
        return True

    def _return(
        self, returned: int, *, caller: CallerClass, handed: HandedBytes | None = None
    ) -> None:
        """Take `returned` bytes off `caller`'s held bytes, leaving the holder count
        (`Reservation.beside`, and the release of a reservation handed over, `handed`, which
        left the holders then). Called holding the lock (`_apply`).

        Raises:
            ValueError: A return of more than the class holds. Nothing changes.
        """
        if returned > self._held[caller]:
            raise ValueError("the ledger was given back more than it granted")
        self._held[caller] -= returned
        if handed is not None:
            self._handing.discard(handed)

    def _waiter(self, ask: int, caller: CallerClass) -> _Waiter:
        held = _held.get()
        if held is not None and held.ledger is self:
            # The ledger keeps no owner per thread, so this ask could wait forever on the held
            # one's bytes. A slot opens a scope beside the held reservation in its place.
            raise RuntimeError("this context already holds a reservation on this ledger")
        if ask > self._caps[caller]:
            raise AskAboveCap(
                f"an ask of {ask} bytes is above the {caller} class's cap of "
                f"{self._caps[caller]} bytes"
            )
        return _Waiter(ask=ask, caller=caller, exclusive=False)

    def _reservation(self, waiter: _Waiter) -> Reservation:
        return Reservation(
            ledger=self,
            ask=waiter.ask,
            caller=waiter.caller,
            exclusive=waiter.exclusive,
            lifted_from=waiter.lifted_from,
        )

    def _unlift(self, reservation: Reservation) -> bool:
        """`Reservation.unlift`: move `reservation`'s bytes and holder from Studio back to the
        class it was asked as when they fit there as a grant of that class would
        (`_bytes_fit`, the holders other than Studio's). The move frees no byte."""
        with self._section():
            own = reservation.lifted_from
            if own is None or reservation._released:
                return True
            held = reservation.ask + reservation.beside_bytes
            self._held[CallerClass.studio] -= held
            fits = self._bytes_fit(held, own) and (
                reservation._handed is not None
                or self._non_studio_holders < self._non_studio_holder_cap
            )
            if not fits:
                self._held[CallerClass.studio] += held
                return False
            self._held[own] += held
            if reservation._handed is None:
                self._non_studio_holders += 1
            reservation.caller, reservation.lifted_from = own, None
            return True

    def try_reserve(self, ask: int, *, caller: CallerClass) -> Reservation | None:
        """Reserve `ask` bytes without waiting, only while no ask is queued, and return the
        reservation or `None`.

        Raises:
            AskAboveCap: `ask` is above `caller`'s class's cap.
            RuntimeError: The context already holds a reservation on this ledger, or the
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
        lift: Callable[[], bool] | None = None,
        poll_seconds: float = 0.1,
    ) -> Reservation | None:
        """Reserve `ask` bytes for `caller`, waiting in arrival order up to `timeout` seconds
        (`None` waits as long as it takes), and return the reservation, or `None` when the wait
        ended first. A background caller only tries (`try_reserve`). The wait blocks outside
        the ledger's lock until a grant wakes it, so a give-back on any thread grants it at
        once.

        `keep_waiting` is asked before the wait and every `poll_seconds` of it, outside the
        ledger's lock, since it may read a store or take another lock. A false answer ends the
        wait with nothing reserved. `lift` is asked before the ask is queued and every
        `poll_seconds` of the wait, after `keep_waiting`. A true answer moves the waiting ask to
        the Studio class in its place in the queue and a false one moves it back to `caller`
        (`_set_lift`), so the reservation is charged to Studio when `lift` answered true at the
        last look before the grant. With neither, the wait looks at nothing until its deadline.

        Raises:
            AskAboveCap: `ask` is above `caller`'s class's cap.
            RuntimeError: The context already holds a reservation on this ledger, or the
                thread is inside the ledger, as code that garbage collection runs inside a
                critical section is.
        """
        if caller is CallerClass.background:
            return self.try_reserve(ask, caller=caller)
        waiter = self._waiter(ask, caller)
        if keep_waiting is not None and not keep_waiting():
            return None
        if lift is not None and lift():
            self._lift_class(waiter, lifted=True)
        looks = keep_waiting is not None or lift is not None
        ends = None if timeout is None else time.monotonic() + timeout
        with self._section():
            self._queue.append(waiter)
        try:
            while True:
                remaining = None if ends is None else ends - time.monotonic()
                if remaining is not None and remaining <= 0:
                    break
                wait = remaining
                if looks:
                    wait = poll_seconds if remaining is None else min(remaining, poll_seconds)
                if self._await_grant(waiter, wait):
                    break
                if keep_waiting is not None and not keep_waiting():
                    self._withdraw(waiter)
                    return None
                if lift is not None:
                    self._set_lift(waiter, lifted=lift())
        except BaseException:
            # A raising `keep_waiting` or an interrupted wait leaves no ask queued and no
            # bytes granted to nobody.
            self._withdraw(waiter)
            raise
        return self._reservation(waiter) if self._settle(waiter) else None

    @staticmethod
    def _await_grant(waiter: _Waiter, timeout: float | None) -> bool:
        """Block outside the lock until `waiter` is granted or `timeout` seconds pass (`None`
        waits as long as it takes), and return whether it was granted."""
        try:
            waiter.wake.get(timeout=timeout)
        except queue.Empty:
            return False
        return True

    def _set_lift(self, waiter: _Waiter, *, lifted: bool) -> None:
        """Move `waiter`, still waiting, to the Studio class in its place in the queue, or back
        to its own class, and grant what that frees as the section ends. Its ask is within its
        own class's cap, so within Studio's, the whole budget. A granted waiter keeps its
        class."""
        with self._section():
            if waiter.granted or lifted is (waiter.lifted_from is not None):
                return
            self._lift_class(waiter, lifted=lifted)

    @staticmethod
    def _lift_class(waiter: _Waiter, *, lifted: bool) -> None:
        """Charge `waiter` to Studio, or back to the class it asked as. Called holding the lock
        or before `waiter` is queued."""
        if lifted:
            if waiter.caller is CallerClass.studio:
                return
            waiter.lifted_from, waiter.caller = waiter.caller, CallerClass.studio
        elif waiter.lifted_from is not None:
            waiter.caller, waiter.lifted_from = waiter.lifted_from, None

    def _settle(self, waiter: _Waiter) -> bool:
        """Whether `waiter` ends its wait granted. One that was not leaves the queue, and the
        asks it blocked may go."""
        with self._section():
            if waiter.granted:
                return True
            self._queue.remove(waiter)
            return False

    def _withdraw(self, waiter: _Waiter) -> None:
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
    def exclusive(self) -> Iterator[None]:
        """Hold the whole ledger empty, so no frame holder and no byte handed over overlaps
        the block. A graph release swap runs under it, since the old and new release's views
        are both resident while the new one loads, and the budget is the room they load in.
        It is charged to Studio, so it blocks every ask queued behind it.

        It waits on holders alone, never on a client: when it queues it cuts off every
        hand-over made before (`HandedBytes.cut_off`), whose code gives its bytes back as it
        stops, and a hand-over while it waits or holds refuses (`Reservation.hand_over`). So
        it waits as long as the holders granted before it take to finish, and the asks behind
        it no longer than that and the block.

        Raises:
            RuntimeError: The thread is inside the ledger (`reserve`).
        """
        waiter = _Waiter(ask=self.budget, caller=CallerClass.studio, exclusive=True)
        with self._section():
            self._swaps += 1
            self._queue.append(waiter)
            handed = list(self._handing)
        try:
            for bytes_ in handed:
                try:
                    bytes_.cut_off()
                except Exception:
                    logger.exception("ledger: cutting off handed-over bytes for a swap failed")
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
    "HandedBytes",
    "Reservation",
    "admitting_as",
    "caller_class",
    "hand_over_held",
    "holding",
    "rss_bytes",
    "shrink_held",
]
