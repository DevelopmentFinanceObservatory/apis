"""The processor time this process uses while a search runs.

Python cannot split processor time between searches, which share the event loop's thread and pools,
so the whole process is measured and overlapping searches are counted.
"""

from __future__ import annotations

import time
from collections.abc import Generator
from contextlib import contextmanager
from threading import Lock


class _Searches:
    def __init__(self) -> None:
        self.lock = Lock()
        self.running = 0
        self.started = 0


_searches = _Searches()


class ProcessUse:
    """One search's span: `cpu_ms` and `other_searches`, both None until it ends.

    `cpu_ms` is every thread's processor time during the span, whatever the work was for, so it can
    exceed wall time. Work that outlasts the span is measured only to the span's end.
    """

    def __init__(self) -> None:
        self.cpu_ms: float | None = None
        self.other_searches: int | None = None


@contextmanager
def measuring_process_use() -> Generator[ProcessUse]:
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
