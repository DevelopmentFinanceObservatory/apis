"""Book phase time its steps left out, so `by_step` accounts for the whole resolve."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from typing import Protocol

from search.engine.conjoin import NESTED_SHAPE_STEPS
from search.engine.envelope import now_ms


class Timed(Protocol):
    timing: dict[str, int]


def booked_ms(state: Timed) -> int:
    """Booked ms, leaving out `conjoin.NESTED_SHAPE_STEPS`, which `shape` already spans."""
    return sum(ms for step, ms in state.timing.items() if step not in NESTED_SHAPE_STEPS)


def book_unbooked_time(
    state: Timed,
    unbooked: dict[str, int],
    step: str,
    *,
    elapsed: int,
    booked: int,
) -> None:
    """Book the unbooked part of a phase under `step` without counting any millisecond twice.

    A step that began before its phase books more than the phase ran, and the excess comes off
    earlier phases.
    """
    excess = booked - elapsed
    for earlier in reversed(unbooked):
        if excess <= 0:
            break
        taken = min(unbooked[earlier], excess)
        unbooked[earlier] -= taken
        state.timing[earlier] -= taken
        excess -= taken
    unbooked[step] = state.timing[step] = max(0, elapsed - booked)


@contextmanager
def timed_step(state: Timed, step: str) -> Generator[None]:
    t0 = now_ms()
    try:
        yield
    finally:
        state.timing[step] = now_ms() - t0
