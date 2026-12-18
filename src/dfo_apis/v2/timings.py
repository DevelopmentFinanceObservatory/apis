"""The phases one `/v2` request spends its time in.

The `/v2` request line (`mount.RequestLine`) opens a collection for each request (`collecting`),
and code on the request's path adds the milliseconds a phase took (`record`, `timed`). A
collection is one mutable mapping in a context variable, so a phase recorded on a worker thread
that copied the request's context counts too. Outside a request, recording does nothing.
"""

from __future__ import annotations

import time
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar

_PHASES: ContextVar[dict[str, float] | None] = ContextVar("v2_phases", default=None)


@contextmanager
def collecting() -> Generator[dict[str, float]]:
    """Collect the phases recorded in the block, in milliseconds by phase name."""
    phases: dict[str, float] = {}
    token = _PHASES.set(phases)
    try:
        yield phases
    finally:
        _PHASES.reset(token)


def record(phase: str, ms: float) -> None:
    """Add `ms` milliseconds to `phase` of the request being collected."""
    phases = _PHASES.get()
    if phases is not None:
        phases[phase] = phases.get(phase, 0.0) + ms


@contextmanager
def timed(phase: str) -> Generator[None]:
    """Record the block's wall time under `phase`, whether it raises or not."""
    started = time.perf_counter()
    try:
        yield
    finally:
        record(phase, (time.perf_counter() - started) * 1000)


__all__ = ["collecting", "record", "timed"]
