"""One drain deadline shared across a surface's executors, which drain one after another."""

from __future__ import annotations

import time

SHUTDOWN_BUDGET_SECONDS = 5.0


class ShutdownBudget:
    """The first `remaining()` call arms the deadline."""

    def __init__(self, *, total_seconds: float = SHUTDOWN_BUDGET_SECONDS) -> None:
        self._total_seconds = total_seconds
        self._deadline: float | None = None

    def remaining(self) -> float:
        if self._deadline is None:
            self._deadline = time.monotonic() + self._total_seconds
        return max(0.0, self._deadline - time.monotonic())
