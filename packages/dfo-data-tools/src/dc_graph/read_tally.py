"""Count and time the graph requests one caller's work sends, by the phase that sent them.

A caller binds a `ReadTally` with `tallying_reads` and names its phases with
`set_read_phase`. `GraphClient`'s request and response hooks find the tally and phase in the
sending thread's context (`note_sent`, `note_answered`), so a read reaches the tally on any
thread its context was carried to: `asyncio.to_thread`, `submit_with_context`,
`ContextCarryingExecutor` and `request_deadline.submit_detached` carry it, while a bare
`Executor.submit` or `loop.run_in_executor` drops it. A read sent with no phase named counts
under `UNPHASED`.

Each request counts once when it is sent, retries included. Its time runs from sending it to
its response headers, as the response log line measures it, and is summed per phase: reads
running at once each add their own time, so a phase's figure can exceed its wall time. A
request that ends in a transport error counts with no time. A read of one dcid that confirms
an empty answer from a batch, a probe or a group retry of one dcid, also counts once as a
probe (`note_probe`), across phases. A dcid a read answers `None` without confirming the
empty answer alone, past its probe budget or with none, is held as unread (`note_unread`), so a
caller can tell the dcids a read left unconfirmed from those whose `None` answers the graph
confirmed.

A tally bound inside another adds every request, time, probe and unread dcid to the outer
tally too, so an inner tally hides nothing from its caller's.
"""

from __future__ import annotations

import contextvars
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from threading import Lock
from typing import Final

UNPHASED: Final[str] = "unphased"
"""The phase a read sent with no phase named counts under."""

_tally: contextvars.ContextVar[ReadTally | None] = contextvars.ContextVar(
    "dc_graph_read_tally", default=None
)
_phase: contextvars.ContextVar[str] = contextvars.ContextVar(
    "dc_graph_read_phase", default=UNPHASED
)


@dataclass(frozen=True, slots=True)
class PhaseReads:
    """The requests a phase sent and their summed milliseconds to response headers."""

    requests: int
    ms: float


@dataclass
class ReadTally:
    """Graph requests and their summed time by phase, written from any thread."""

    _lock: Lock = field(default_factory=Lock, repr=False, compare=False)
    _requests: dict[str, int] = field(default_factory=dict)
    _ms: dict[str, float] = field(default_factory=dict)
    _probes: int = 0
    _unread: set[str] = field(default_factory=set)
    _outer: ReadTally | None = field(default=None, repr=False, compare=False)

    def sent(self, phase: str) -> None:
        """Count one request sent under `phase`."""
        with self._lock:
            self._requests[phase] = self._requests.get(phase, 0) + 1
        if self._outer is not None:
            self._outer.sent(phase)

    def answered(self, phase: str, ms: float) -> None:
        """Add `ms`, one request's time to its response headers, to `phase`."""
        with self._lock:
            self._ms[phase] = self._ms.get(phase, 0.0) + ms
        if self._outer is not None:
            self._outer.answered(phase, ms)

    def probed(self) -> None:
        """Count one probe."""
        with self._lock:
            self._probes += 1
        if self._outer is not None:
            self._outer.probed()

    @property
    def probes(self) -> int:
        """The probes counted so far."""
        with self._lock:
            return self._probes

    def left_unread(self, dcids: Iterable[str]) -> None:
        """Hold `dcids`, which a read answered `None` unconfirmed, as unread."""
        dcids = tuple(dcids)
        with self._lock:
            self._unread.update(dcids)
        if self._outer is not None:
            self._outer.left_unread(dcids)

    @property
    def unread(self) -> frozenset[str]:
        """The dcids held as unread so far."""
        with self._lock:
            return frozenset(self._unread)

    def by_phase(self) -> dict[str, PhaseReads]:
        """Each phase's reads so far, in the order its first request was sent."""
        with self._lock:
            return {
                phase: PhaseReads(requests=n, ms=self._ms.get(phase, 0.0))
                for phase, n in self._requests.items()
            }


@contextmanager
def tallying_reads() -> Iterator[ReadTally]:
    """Bind a fresh tally for the block and every task and thread its context reaches. A
    tally already bound keeps counting what the fresh one counts."""
    tally = ReadTally(_outer=_tally.get())
    token = _tally.set(tally)
    try:
        yield tally
    finally:
        _tally.reset(token)


def set_read_phase(phase: str) -> None:
    """Name the phase the current context's reads count under, until it names another. Tasks
    and threads started afterwards keep the phase current when they started."""
    _phase.set(phase)


def note_sent() -> tuple[ReadTally, str] | None:
    """Count a request about to be sent on the bound tally, and return the tally and phase
    its answer adds to, None when no tally is bound."""
    tally = _tally.get()
    if tally is None:
        return None
    phase = _phase.get()
    tally.sent(phase)
    return tally, phase


def note_probe() -> None:
    """Count a probe on the bound tally, if one is bound."""
    if (tally := _tally.get()) is not None:
        tally.probed()


def note_unread(dcids: Iterable[str]) -> None:
    """Hold `dcids`, which a read answered `None` unconfirmed, as unread on the bound tally, if
    one is bound and `dcids` holds any."""
    dcids = tuple(dcids)
    if dcids and (tally := _tally.get()) is not None:
        tally.left_unread(dcids)


def note_answered(sent: tuple[ReadTally, str], ms: float) -> None:
    """Add a request's `ms` to the tally and phase `note_sent` counted it on."""
    tally, phase = sent
    tally.answered(phase, ms)


__all__ = [
    "UNPHASED",
    "PhaseReads",
    "ReadTally",
    "note_answered",
    "note_probe",
    "note_sent",
    "note_unread",
    "set_read_phase",
    "tallying_reads",
]
