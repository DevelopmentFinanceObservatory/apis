"""The Graph variable cache retains active builds and releases failed work."""

from __future__ import annotations

import asyncio
import gc
import threading
import weakref
from collections.abc import Callable
from typing import Any

import pytest

from dfo_apis.graph.operations import variables


def _key(catalogue: str) -> variables.ListingKey:
    return variables.ListingKey(
        catalogue=catalogue, release="r", coverage="c", code_index="i", un_system_enabled=True
    )


def _returning(value: Any) -> Callable[[], Any]:
    """A build answering `value`, which stands in for the rows."""
    return lambda: value


def test_a_request_bound_to_older_builds_never_evicts_a_newer_running_build():
    """During a swap, requests bound to the old builds and to the new ones each share their
    own build; a third key drops the oldest finished build and keeps the running one."""
    latest = variables.Latest()
    old, new, third = _key("old"), _key("new"), _key("third")
    built: list[str] = []
    release = threading.Event()

    def build(name: str, *, wait: bool = False) -> Callable[[], Any]:
        def run() -> Any:
            built.append(name)
            if wait:
                release.wait(5)
            return name

        return run

    async def swap() -> None:
        assert await latest.get(old, build("old")) == "old"
        running = asyncio.ensure_future(latest.get(new, build("new", wait=True)))
        await asyncio.sleep(0)
        assert await latest.get(old, build("old")) == "old"
        assert await latest.get(third, build("third")) == "third"
        joined = asyncio.ensure_future(latest.get(new, build("new")))
        release.set()
        assert await running == await joined == "new"

    asyncio.run(swap())

    assert built == ["old", "new", "third"]
    assert latest.peek(old) is None


def test_a_build_whose_thread_does_not_start_fails_and_is_not_kept(monkeypatch):
    latest = variables.Latest()
    start = threading.Thread.start
    starts: list[int] = []

    def refuse_once(self: threading.Thread) -> None:
        starts.append(1)
        if len(starts) == 1:
            raise RuntimeError("can't start new thread")
        start(self)

    monkeypatch.setattr(threading.Thread, "start", refuse_once)

    async def twice() -> Any:
        with pytest.raises(RuntimeError, match="can't start new thread"):
            await asyncio.wait_for(latest.get(_key("a"), _returning("a")), 2)
        return await asyncio.wait_for(latest.get(_key("a"), _returning("a")), 2)

    assert asyncio.run(twice()) == "a"


def test_a_failed_build_holds_none_of_its_locals():
    """A caller keeping the exception, as a log record does, keeps no rows the build made."""
    latest = variables.Latest()
    made: list[weakref.ref[Any]] = []

    class _Rows:
        pass

    def failing() -> Any:
        rows = _Rows()
        made.append(weakref.ref(rows))
        raise RuntimeError("build failed")

    async def fail() -> pytest.ExceptionInfo[RuntimeError]:
        with pytest.raises(RuntimeError) as raised:
            await latest.get(_key("a"), failing)
        return raised

    raised = asyncio.run(fail())
    gc.collect()

    assert raised.value.__traceback__ is not None
    assert made[0]() is None
    assert latest.peek(_key("a")) is None


def test_running_builds_never_evict_the_newest_finished_build():
    """With one build finished and two running, the finished build stays until two builds
    finish after it, and the build finished first among them is kept with the newest."""
    latest = variables.Latest()
    first, second, third = _key("first"), _key("second"), _key("third")
    gates = {name: threading.Event() for name in ("second", "third")}

    def build(name: str) -> Callable[[], Any]:
        def run() -> Any:
            if name in gates:
                gates[name].wait(5)
            return name

        return run

    async def order() -> None:
        assert await latest.get(first, build("first")) == "first"
        second_build = asyncio.ensure_future(latest.get(second, build("second")))
        third_build = asyncio.ensure_future(latest.get(third, build("third")))
        await asyncio.sleep(0)
        assert latest.peek(first) == "first"
        gates["third"].set()
        assert await third_build == "third"
        assert (latest.peek(first), latest.peek(third)) == ("first", "third")
        gates["second"].set()
        assert await second_build == "second"

    asyncio.run(order())

    assert (latest.peek(first), latest.peek(third), latest.peek(second)) == (
        None,
        "third",
        "second",
    )
