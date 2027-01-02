"""Renders a door call's phase timings and counts as `Server-Timing` and a log line."""

from __future__ import annotations

import logging
import time
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass

from dfo_data_tools.platform.telemetry.request_metrics import current_metrics
from dfo_data_tools.platform.telemetry.timings import (
    PhaseTimings,
    collecting,
    count,
    label,
    phase,
    record_elapsed,
    run_with_timings,
)
from dfo_data_tools.platform.telemetry.trace import get_trace_id


@dataclass
class DoorCall:
    """`server_timing` is set on exit, once the total is known."""

    door: str
    timings: PhaseTimings
    server_timing: str = ""


@contextmanager
def door_call(door: str, *, logger: logging.Logger) -> Generator[DoorCall]:
    """Read `call.server_timing` only after the block."""
    trace_id = get_trace_id()
    call = DoorCall(door=door, timings=PhaseTimings())
    start = time.perf_counter()
    outcome = "ok"
    try:
        yield call
    except BaseException as exc:
        outcome = type(exc).__name__
        raise
    finally:
        total_ms = (time.perf_counter() - start) * 1000
        if (metrics := current_metrics.get()) is not None:
            metrics.fields.update(
                door=door, door_ms=round(total_ms), phases_ms=call.timings.snapshot()
            )
        logger.info(
            "datasets.timings door=%s trace_id=%s outcome=%s total_ms=%.1f %s",
            door,
            trace_id,
            outcome,
            total_ms,
            call.timings.as_log_field(),
        )
        call.server_timing = ", ".join(
            [
                call.timings.server_timing(total_ms=total_ms),
                *(f"{name};desc={n}" for name, n in call.timings.count_snapshot().items()),
            ]
        )


__all__ = [
    "DoorCall",
    "PhaseTimings",
    "collecting",
    "count",
    "door_call",
    "label",
    "phase",
    "record_elapsed",
    "run_with_timings",
]
