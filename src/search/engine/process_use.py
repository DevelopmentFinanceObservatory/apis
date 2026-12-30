"""The processor time this process uses while a search runs, and the searches beside it.

Python cannot split processor time between searches. Searches share the event loop's thread,
and each hands work to pools whose threads serve the others too. `ProcessUse` therefore
measures the whole process over one search's wall time and counts the other searches that
overlapped it, so a reader can tell a figure that is mostly one search's from a shared one.
"""

from __future__ import annotations

import time
from collections.abc import Generator
from contextlib import contextmanager
from threading import Lock


class _Searches:
    """How many searches run now, and how many have started, in this process."""

    def __init__(self) -> None:
        self.lock = Lock()
        self.running = 0
        self.started = 0


_searches = _Searches()


class ProcessUse:
    """One search's span: `cpu_ms` and `other_searches`, both None until it ends.

    `cpu_ms` is the processor time every thread of the process used during the span
    (`time.process_time`, user and system), whatever the work was for: this search, other
    searches and requests, background jobs and garbage collection. It can exceed the wall time
    when threads run at once. A thread the search started that goes on after the span, as a
    read cut by a deadline does, is measured up to the span's end only.

    `other_searches` counts the other searches that ran during any part of the span. At 0 no
    other search shares `cpu_ms`, though other work of the process still may.
    """

    def __init__(self) -> None:
        self.cpu_ms: float | None = None
        self.other_searches: int | None = None


@contextmanager
def measuring_process_use() -> Generator[ProcessUse]:
    """Measure the process from entering the block to leaving it, however it ends."""
    use = ProcessUse()
    with _searches.lock:
        others = _searches.running
        _searches.running += 1
        _searches.started += 1
        started = _searches.started
    cpu_started = time.process_time()
    try:
        yield use
    finally:
        use.cpu_ms = (time.process_time() - cpu_started) * 1000
        with _searches.lock:
            _searches.running -= 1
            use.other_searches = others + _searches.started - started


__all__ = ["ProcessUse", "measuring_process_use"]
