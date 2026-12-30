"""What one search's process measurement covers when others overlap it."""

from __future__ import annotations

import threading
import time

from search.engine.process_use import measuring_process_use


def _burn(ms: float) -> None:
    """Use `ms` of this thread's processor time."""
    end = time.thread_time() + ms / 1000
    while time.thread_time() < end:
        pass


def test_a_span_measures_every_thread_and_counts_the_searches_that_overlap_it():
    with measuring_process_use() as long:
        worker = threading.Thread(target=_burn, args=(20,))
        worker.start()
        worker.join()
        with measuring_process_use() as first:
            pass
        with measuring_process_use() as second:
            pass
        assert (long.cpu_ms, long.other_searches) == (None, None)
    with measuring_process_use() as alone:
        pass

    assert long.cpu_ms is not None
    assert long.cpu_ms >= 20
    assert [use.other_searches for use in (long, first, second, alone)] == [2, 1, 1, 0]
