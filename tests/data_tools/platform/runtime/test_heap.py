"""Tests the heap freeze's configuration, its freeze count, its due and periodic
refreezes, and the collector's pause (`dfo_data_tools.platform.runtime.heap`). `tests/conftest.py` resets the heap state around each
test."""

from __future__ import annotations

import gc
import weakref
from collections.abc import Iterator

import pytest

import dfo_data_tools.platform.runtime.heap as heap


class _Node:
    """A tracked object that can sit in a reference cycle and be weakly referenced."""

    cycle: object = None


def _heap_frozen() -> bool:
    """Whether the heap is frozen: the frozen generation outnumbers the tracked objects the
    collector still walks. A collection moves immortal objects into the frozen generation on
    Python 3.12, so a count above zero does not tell."""
    return gc.get_freeze_count() > len(gc.get_objects())


def _frozen_garbage() -> weakref.ref[_Node]:
    """Freezes the heap with a cyclic cache entry in it, then evicts the entry, so only a
    refreeze can collect it."""
    cache = {"entry": _Node()}
    cache["entry"].cycle = cache["entry"]
    evicted = weakref.ref(cache["entry"])
    heap.freeze_heap()
    cache.clear()
    gc.collect()
    assert evicted() is not None
    return evicted


@pytest.fixture
def _own_thresholds() -> Iterator[None]:
    """Give the collector its thresholds back after a test that sets them."""
    own = gc.get_threshold()
    yield
    gc.set_threshold(*own)


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    now = [0.0]
    monkeypatch.setattr(heap, "clock", lambda: now[0])
    return now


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


@pytest.mark.parametrize("third", [10, 1000])
@pytest.mark.usefixtures("_own_thresholds")
def test_the_heap_stays_frozen_until_every_freeze_is_released(third: int) -> None:
    """Full collections are rarer for as long, unless the process had made them rarer still,
    and the collector's own thresholds come back."""
    before = (*gc.get_threshold()[:2], third)
    gc.set_threshold(*before)
    heap.freeze_heap()
    heap.freeze_heap()

    heap.unfreeze_heap()
    assert _heap_frozen()
    assert gc.get_threshold()[:2] == before[:2]
    assert gc.get_threshold()[2] == max(third, heap.YOUNGER_BEFORE_FULL)
    heap.unfreeze_heap()
    assert not _heap_frozen()
    assert gc.get_threshold() == before


def test_a_tick_refreezes_once_the_period_passes(clock: list[float]) -> None:
    evicted = _frozen_garbage()

    clock[0] = heap.REFREEZE_SECONDS - 1
    heap.refreeze_if_due()
    gc.collect()
    assert evicted() is not None

    clock[0] = heap.REFREEZE_SECONDS
    heap.refreeze_if_due()
    assert evicted() is None
    assert _heap_frozen()


@pytest.mark.usefixtures("clock")
def test_a_tick_runs_a_refreeze_marked_due_before_the_period() -> None:
    evicted = _frozen_garbage()

    heap.mark_refreeze_due()
    heap.refreeze_if_due()

    assert evicted() is None
    assert _heap_frozen()


@pytest.fixture
def _collector_restored() -> Iterator[None]:
    was_on = gc.isenabled()
    yield
    (gc.enable if was_on else gc.disable)()


@pytest.mark.usefixtures("_collector_restored")
@pytest.mark.parametrize("was_on", [True, False])
def test_a_pause_gives_back_the_collector_as_it_found_it(was_on: bool) -> None:
    """Nested pauses end with the outer one, and an exception ends one as a return does."""
    (gc.enable if was_on else gc.disable)()

    with heap.collection_paused():
        with pytest.raises(ValueError, match="inner"), heap.collection_paused():
            raise ValueError("inner")
        assert not gc.isenabled()
    assert gc.isenabled() is was_on

    with pytest.raises(ValueError, match="outer"), heap.collection_paused():
        raise ValueError("outer")
    assert gc.isenabled() is was_on
