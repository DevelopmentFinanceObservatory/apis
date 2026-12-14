"""Swap preparation needs a new, successful read even within a poll interval."""

from __future__ import annotations

import threading

from dfo_data_tools.platform.generation.provider import GraphGeneration
from dfo_data_tools.platform.generation.source import GenerationReadResult


def test_swap_timeout_joins_existing_read_and_never_uses_retained_token():
    blocked = threading.Event()
    resume = threading.Event()
    calls = 0

    class Source:
        def read(self) -> GenerationReadResult:
            nonlocal calls
            calls += 1
            if calls == 1:
                return GenerationReadResult(token="rev-a")
            blocked.set()
            assert resume.wait(5)
            raise RuntimeError("unavailable")

    generation = GraphGeneration(source=Source())
    generation.refresh_now()
    try:
        assert not generation.refresh_for_swap(timeout_s=0.01)
        assert blocked.wait(5)
        assert not generation.refresh_for_swap(timeout_s=0.01)
        assert calls == 2
    finally:
        resume.set()
    assert not generation.refresh_for_swap()
    assert generation.stamp().token == "rev-a"
