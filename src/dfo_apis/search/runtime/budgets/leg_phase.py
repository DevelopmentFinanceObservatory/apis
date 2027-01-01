"""The pipeline phase each fan-out leg is in, for the soft-deadline log and graph read counts."""

from __future__ import annotations

import contextvars
from dataclasses import dataclass

from dfo_data_tools.datacommons.graph.read_tally import set_read_phase


@dataclass(slots=True)
class LegPhase:
    name: str = "queued"


_current: contextvars.ContextVar[LegPhase | None] = contextvars.ContextVar(
    "search_leg_phase", default=None
)


def track_leg_phase(phase: LegPhase) -> None:
    _current.set(phase)


def enter_phase(name: str, *, pool: str | None = None) -> None:
    """Record that the current leg entered step `name`. Does nothing outside a tracked leg."""
    phase = _current.get()
    if phase is not None:
        phase.name = name if pool is None else f"{pool}:{name}"
        set_read_phase(name)
