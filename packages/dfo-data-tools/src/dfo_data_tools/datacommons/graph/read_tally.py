"""Count and time the graph requests one caller's work sends, by phase.

The tally follows the thread context: `asyncio.to_thread` and `submit_with_context` keep it, a bare
`Executor.submit` or `loop.run_in_executor` drops it. Request times are summed per phase, so a phase
can exceed its wall time. An inner tally also adds to the outer one.
"""

from __future__ import annotations

import contextvars
from collections.abc import Generator, Iterable
from contextlib import contextmanager
from dataclasses import dataclass, field
from threading import Lock
from typing import Final

UNPHASED: Final[str] = "unphased"
_tally: contextvars.ContextVar[ReadTally | None] = contextvars.ContextVar(
    "dc_graph_read_tally", default=None
)
_phase: contextvars.ContextVar[str] = contextvars.ContextVar(
    "dc_graph_read_phase", default=UNPHASED
)


@dataclass(frozen=True, slots=True)
class PhaseReads:
    requests: int
    ms: float


@dataclass
class ReadTally:
    _lock: Lock = field(default_factory=Lock, repr=False, compare=False)
    _requests: dict[str, int] = field(default_factory=dict)
    _ms: dict[str, float] = field(default_factory=dict)
    _probes: int = 0
    _unread: set[str] = field(default_factory=set)
    _outer: ReadTally | None = field(default=None, repr=False, compare=False)

    def sent(self, phase: str) -> None:
        with self._lock:
            self._requests[phase] = self._requests.get(phase, 0) + 1
        if self._outer is not None:
            self._outer.sent(phase)

    def answered(self, phase: str, ms: float) -> None:
        with self._lock:
            self._ms[phase] = self._ms.get(phase, 0.0) + ms
        if self._outer is not None:
            self._outer.answered(phase, ms)

    def probed(self) -> None:
        with self._lock:
            self._probes += 1
        if self._outer is not None:
            self._outer.probed()

    @property
    def probes(self) -> int:
        with self._lock:
            return self._probes

    def left_unread(self, dcids: Iterable[str]) -> None:
        """Record as unread, on this tally alone, dcids a read answered `None` without confirming."""
        with self._lock:
            self._unread.update(dcids)

    @property
    def unread(self) -> frozenset[str]:
        with self._lock:
            return frozenset(self._unread)

    def by_phase(self) -> dict[str, PhaseReads]:
        with self._lock:
            return {
                phase: PhaseReads(requests=n, ms=self._ms.get(phase, 0.0))
                for phase, n in self._requests.items()
            }


@contextmanager
def tallying_reads() -> Generator[ReadTally]:
    tally = ReadTally(_outer=_tally.get())
    token = _tally.set(tally)
    try:
        yield tally
    finally:
        _tally.reset(token)


def set_read_phase(phase: str) -> None:
    """Name the phase for this context. Tasks and threads started later keep the phase of that time."""
    _phase.set(phase)


def note_sent() -> tuple[ReadTally, str] | None:
    tally = _tally.get()
    if tally is None:
        return None
    phase = _phase.get()
    tally.sent(phase)
    return tally, phase


def note_probe() -> None:
    if (tally := _tally.get()) is not None:
        tally.probed()


def note_unread(dcids: Iterable[str]) -> None:
    dcids = tuple(dcids)
    if dcids and (tally := _tally.get()) is not None:
        tally.left_unread(dcids)


def note_answered(sent: tuple[ReadTally, str], ms: float) -> None:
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
