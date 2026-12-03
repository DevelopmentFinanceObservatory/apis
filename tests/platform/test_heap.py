"""Tests the heap freeze's request count, its collection outside the request lock, its
periodic refreeze and its configuration (`dfo_platform.heap`)."""

from __future__ import annotations

import gc
import logging
import threading
import time
import types
import weakref
from collections.abc import Callable, Iterator

import pytest

import dfo_platform.heap as heap


class _Node:
    """A tracked object that can sit in a reference cycle and be weakly referenced."""

    cycle: object = None


def _heap_frozen() -> bool:
    """Whether the heap is frozen: the frozen generation outnumbers the tracked objects the
    collector still walks. A collection moves immortal objects into the frozen generation on
    Python 3.12, so a count above zero does not tell."""
    return gc.get_freeze_count() > len(gc.get_objects())


def _wait_until(predicate: Callable[[], bool]) -> None:
    deadline = time.monotonic() + 5
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("the condition did not hold within 5 s")
        time.sleep(0.01)


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[float]]:
    """Fresh heap state on a clock the test sets, unfrozen again afterwards."""
    now = [0.0]
    monkeypatch.setattr(heap, "_clock", lambda: now[0])
    for name, value in {
        "_frozen": False,
        "_in_flight": 0,
        "_epoch": 0,
        "_pending": False,
        "_scheduled": False,
        "_last_freeze": 0.0,
        "_retry_after": 0.0,
    }.items():
        monkeypatch.setattr(heap, name, value)
    yield now
    _wait_until(lambda: not heap._scheduled)
    heap.unfreeze_heap()


@pytest.mark.parametrize(
    ("value", "enabled"),
    [
        (None, True),
        ("true", True),
        ("1", True),
        ("false", False),
        ("FALSE", False),
        (" 0 ", False),
        ("no", False),
        ("Off", False),
    ],
)
def test_the_startup_freeze_is_off_for_any_usual_false_value(
    monkeypatch: pytest.MonkeyPatch, value: str | None, enabled: bool
) -> None:
    if value is None:
        monkeypatch.delenv(heap.FREEZE_HEAP_ENV, raising=False)
    else:
        monkeypatch.setenv(heap.FREEZE_HEAP_ENV, value)
    assert heap.heap_freeze_enabled() is enabled


@pytest.mark.usefixtures("clock")
def test_a_finaliser_that_ends_a_request_during_the_collection_does_not_deadlock() -> None:
    """A dropped request coroutine whose `finally` counts the request out may be finalised
    by the refreeze's own collection, on the collecting thread."""

    class _EndsRequest:
        cycle: object = None

        def __del__(self) -> None:
            heap.request_finished()

    heap.freeze_heap()
    heap.request_started()
    gc.disable()
    try:
        node = _EndsRequest()
        node.cycle = node
        del node
        swap = threading.Thread(target=heap.refreeze_heap, daemon=True)
        swap.start()
        swap.join(10)
    finally:
        gc.enable()

    assert not swap.is_alive()
    assert heap.requests_in_flight() == 0
    # A request was in flight as the collection began, so the freeze waits for idle.
    assert not _heap_frozen()
    heap.refreeze_if_due()
    assert _heap_frozen()


class _BlockingGc:
    """Stands in for `gc`: `collect` blocks until the test lets it finish."""

    def __init__(self) -> None:
        self.collecting = threading.Event()
        self.finish = threading.Event()
        self.freezes = 0

    def unfreeze(self) -> None:
        pass

    def collect(self) -> int:
        self.collecting.set()
        self.finish.wait(10)
        return 0

    def freeze(self) -> None:
        self.freezes += 1


def test_a_request_never_waits_on_a_collection_and_one_that_starts_during_it_stops_the_freeze(
    clock: list[float], monkeypatch: pytest.MonkeyPatch
) -> None:
    stub = _BlockingGc()
    monkeypatch.setattr(heap, "gc", stub)
    monkeypatch.setattr(heap, "_frozen", True)
    swap = threading.Thread(target=heap.refreeze_heap, daemon=True)
    swap.start()
    assert stub.collecting.wait(5)

    entered = threading.Thread(target=heap.request_started, daemon=True)
    entered.start()
    entered.join(1)
    try:
        assert not entered.is_alive()
    finally:
        stub.finish.set()
        swap.join(5)
    heap.request_finished()

    assert stub.freezes == 0
    # The interrupted refreeze waits out the retry interval before the next idle attempt.
    heap.refreeze_if_due()
    assert stub.freezes == 0
    clock[0] = heap._RETRY_SECONDS
    heap.refreeze_if_due()
    assert stub.freezes == 1


@pytest.mark.parametrize("trigger", ["recheck_tick", "last_request_out"])
def test_a_cycle_a_cache_evicts_after_a_freeze_is_freed_once_the_period_passes(
    clock: list[float], trigger: str
) -> None:
    cache: dict[str, _Node] = {"entry": _Node()}
    cache["entry"].cycle = cache["entry"]
    evicted = weakref.ref(cache["entry"])
    heap.freeze_heap()
    del cache["entry"]

    def run_trigger() -> None:
        if trigger == "recheck_tick":
            heap.refreeze_if_due()
        else:
            heap.request_started()
            heap.request_finished()
            _wait_until(lambda: not heap._scheduled)

    clock[0] = heap.REFREEZE_SECONDS - 1
    run_trigger()
    gc.collect()
    assert evicted() is not None

    clock[0] = heap.REFREEZE_SECONDS
    run_trigger()
    assert evicted() is None
    assert _heap_frozen()


def test_a_refreeze_thread_that_cannot_start_is_logged_and_retried_by_the_next_request(
    clock: list[float], monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    class _Refuses:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def start(self) -> None:
            raise RuntimeError("can't start new thread")

    heap.freeze_heap()
    heap.defer_refreeze()
    monkeypatch.setattr(heap, "threading", types.SimpleNamespace(Thread=_Refuses))
    heap.request_started()
    with caplog.at_level(logging.ERROR, logger=heap.__name__):
        heap.request_finished()
    assert [record.levelname for record in caplog.records] == ["ERROR"]

    monkeypatch.setattr(heap, "threading", threading)
    heap.request_started()
    heap.request_finished()
    _wait_until(lambda: not heap._pending)
    assert _heap_frozen()
