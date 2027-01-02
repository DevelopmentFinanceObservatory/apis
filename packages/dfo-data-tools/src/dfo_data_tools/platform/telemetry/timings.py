"""Named phase timings, labels and counts for one API call, through a context variable.

Overlapping phases accumulate by name and can exceed the call's wall-clock total.
"""

from __future__ import annotations

import contextvars
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from threading import Lock

current: contextvars.ContextVar[PhaseTimings | None] = contextvars.ContextVar(
    "dfo_phase_timings", default=None
)


@dataclass
class PhaseTimings:
    """Safe across worker and event-loop threads."""

    _lock: Lock = field(default_factory=Lock, repr=False, compare=False)
    _totals: dict[str, float] = field(default_factory=dict)
    _labels: dict[str, str] = field(default_factory=dict)
    _counts: dict[str, int] = field(default_factory=dict)

    def record(self, name: str, milliseconds: float) -> None:
        with self._lock:
            self._totals[name] = self._totals.get(name, 0.0) + milliseconds

    def label(self, name: str, value: str) -> None:
        with self._lock:
            self._labels[name] = value

    def count(self, name: str, n: int = 1) -> None:
        """`n` 0 makes the count appear."""
        with self._lock:
            self._counts[name] = self._counts.get(name, 0) + n

    def snapshot(self) -> dict[str, float]:
        with self._lock:
            return dict(self._totals)

    def count_snapshot(self) -> dict[str, int]:
        with self._lock:
            return dict(self._counts)

    def server_timing(self, *, total_ms: float) -> str:
        """`total` comes first."""
        metrics = [f"total;dur={total_ms:.1f}"]
        for name, ms in self.snapshot().items():
            metrics.append(f"{name};dur={ms:.1f}")
        return ", ".join(metrics)

    def as_log_field(self) -> str:
        """Labels and counts stay out of `Server-Timing`."""
        with self._lock:
            labels = dict(self._labels)
            counts = dict(self._counts)
        return " ".join(
            [
                *(f"{name}={value}" for name, value in labels.items()),
                *(f"{name}={n}" for name, n in counts.items()),
                *(f"{name}={ms:.1f}" for name, ms in self.snapshot().items()),
            ]
        )


@contextmanager
def phase(name: str) -> Generator[None]:
    timings = current.get()
    if timings is None:
        yield
        return
    start = time.perf_counter()
    try:
        yield
    finally:
        timings.record(name, (time.perf_counter() - start) * 1000)


def record_elapsed(name: str, seconds: float) -> None:
    """For a span measured elsewhere."""
    timings = current.get()
    if timings is None:
        return
    timings.record(name, seconds * 1000)


def label(name: str, value: str) -> None:
    timings = current.get()
    if timings is None:
        return
    timings.label(name, value)


def count(name: str, n: int = 1) -> None:
    timings = current.get()
    if timings is None:
        return
    timings.count(name, n)


def carrying_timings[**P, R](fn: Callable[P, R]) -> Callable[P, R]:
    timings = current.get()
    if timings is None:
        return fn

    def run(*args: P.args, **kwargs: P.kwargs) -> R:
        with collecting(timings):
            return fn(*args, **kwargs)

    return run


@contextmanager
def collecting(timings: PhaseTimings) -> Generator[None]:
    """Pooled threads are reused, so this resets on exit."""
    token = current.set(timings)
    try:
        yield
    finally:
        current.reset(token)


def run_with_timings[T](fn: Callable[..., T], timings: PhaseTimings, /, **kwargs: object) -> T:
    with collecting(timings):
        return fn(**kwargs)


__all__ = [
    "PhaseTimings",
    "carrying_timings",
    "collecting",
    "count",
    "label",
    "phase",
    "record_elapsed",
    "run_with_timings",
]
