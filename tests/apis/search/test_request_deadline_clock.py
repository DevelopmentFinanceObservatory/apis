"""Pins request deadline arithmetic and elapsed-deadline handling with an injected monotonic clock."""

from __future__ import annotations

import asyncio
import threading
import time
import types

import pytest

from dfo_apis.search.models.doors.request import (
    DatasetResubmitInput,
    ParsedEntity,
    ParsedPart,
    ResolveRequest,
    ResubmitParsedEntry,
)
from dfo_apis.search.runtime.budgets import deadline as deadline_mod
from dfo_apis.search.runtime.budgets.deadline import await_bounded, await_read
from search.engine import core as core_mod
from search.engine import envelope as envelope_mod
from search.engine.entry import dataset_resubmit as dataset_resubmit_mod
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.fixtures import FakeGraph, FakeLLM, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_TIMEOUT_S = 7.5


class _FakeClock:
    """A settable monotonic clock for deterministic deadline tests."""

    def __init__(self, start: float) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now


class _ReachedTheDoor(Exception):
    """Stops the request after the door records its deadline inputs."""


def test_request_deadline_is_start_plus_the_configured_timeout(monkeypatch, search_settings):
    """The door receives `start_ms / 1000 + SEARCH_REQUEST_TIMEOUT_S`."""
    clock = _FakeClock(4321.25)
    fake_time = types.SimpleNamespace(monotonic=clock)
    # `now_ms` stamps the start; `deadline` checks bounded awaits.
    monkeypatch.setattr(envelope_mod, "time", fake_time)
    monkeypatch.setattr(deadline_mod, "time", fake_time)
    search_settings(request_timeout_s=_TIMEOUT_S)

    captured: dict[str, float] = {}

    async def _door_stub(inp, **kwargs):
        captured["start_ms"] = kwargs["start_ms"]
        captured["deadline"] = kwargs["params"].deadline
        raise _ReachedTheDoor
        yield  # pragma: no cover -- the raise above is the only exit

    monkeypatch.setattr(dataset_resubmit_mod, "handle", _door_stub)

    request = ResolveRequest(
        input=DatasetResubmitInput(
            entries=[
                ResubmitParsedEntry(
                    part=ParsedPart(
                        variable_text="fertility rate", entities=[ParsedEntity(text="Kenya")]
                    )
                )
            ]
        )
    )

    async def _drive() -> None:
        graph = FakeGraph()
        with pytest.raises(_ReachedTheDoor):
            async for _ev in core_mod.resolve_events(
                request,
                graph=graph,
                resolver=make_resolver(graph),
                llm=FakeLLM(),
                sdmx=FakeSdmxClient(),
            ):
                pass

    asyncio.run(_drive())

    expected_start_ms = int(clock.now * 1000)
    assert captured["start_ms"] == expected_start_ms
    assert captured["deadline"] == expected_start_ms / 1000.0 + _TIMEOUT_S


def test_await_bounded_refuses_an_elapsed_deadline_without_starting_the_awaitable(monkeypatch):
    """An elapsed deadline raises before the awaitable runs or reaches the task factory."""
    clock = _FakeClock(1000.0)
    monkeypatch.setattr(deadline_mod, "time", types.SimpleNamespace(monotonic=clock))

    started: list[str] = []
    scheduled: list[object] = []

    async def _never_run() -> None:
        started.append("started")

    async def _drive() -> None:
        loop = asyncio.get_running_loop()
        target_code = _never_run.__code__

        def _factory(loop, coro, **kwargs):
            # Exclude asyncio.run's shutdown tasks.
            if getattr(coro, "cr_code", None) is target_code:
                scheduled.append(coro)
            return asyncio.Task(coro, loop=loop, **kwargs)

        loop.set_task_factory(_factory)
        with pytest.raises(asyncio.TimeoutError):
            await await_bounded(_never_run(), deadline=clock.now - 1.0)

    asyncio.run(_drive())

    assert started == [], "an awaitable past the deadline must never be given a first step"
    assert scheduled == [], "an awaitable past the deadline must never be handed to the loop"


def test_await_read_drops_a_read_still_running_at_the_deadline():
    """The await ends at the deadline with the thread still running, so an answer never waits
    longer than the read's budget."""
    release, returned = threading.Event(), threading.Event()

    def _read() -> None:
        release.wait(30)
        returned.set()

    async def _drive() -> None:
        try:
            with pytest.raises(TimeoutError):
                await await_read(_read, deadline=time.monotonic() + 0.05)
            assert not returned.is_set(), "the await waited for the thread"
        finally:
            release.set()

    asyncio.run(_drive())


def test_await_read_never_starts_a_read_past_its_deadline():
    started: list[str] = []

    async def _drive() -> None:
        with pytest.raises(TimeoutError):
            await await_read(lambda: started.append("started"), deadline=time.monotonic() - 1.0)

    asyncio.run(_drive())

    assert started == []


def test_await_read_raises_the_error_of_a_read_that_failed_while_the_loop_was_held(held_loop):
    error = ValueError("a malformed page")

    def _read() -> None:
        raise error

    async def _drive() -> None:
        with pytest.raises(ValueError) as raised:
            await await_read(_read, deadline=time.monotonic() + 600.0)
        assert raised.value is error

    asyncio.run(_drive())


def test_await_read_takes_no_result_from_a_read_that_raises_cancelled_error(held_loop):
    """Such a read has no outcome, so the await raises: the error itself, or `TimeoutError`
    where the held loop runs the timer first."""

    def _read() -> None:
        raise asyncio.CancelledError

    async def _drive() -> type[BaseException]:
        with pytest.raises((asyncio.CancelledError, TimeoutError)) as raised:
            await await_read(_read, deadline=time.monotonic() + 600.0)
        return raised.type

    raised = asyncio.run(_drive())

    timer_first = held_loop.loops == ["uvloop"]
    assert raised is (TimeoutError if timer_first else asyncio.CancelledError)


def test_await_read_cancelled_from_outside_ends_before_its_thread():
    started, release, returned = threading.Event(), threading.Event(), threading.Event()

    def _read() -> None:
        started.set()
        release.wait(30)
        returned.set()

    async def _drive() -> None:
        task = asyncio.create_task(await_read(_read, deadline=time.monotonic() + 600.0))
        try:
            assert await asyncio.to_thread(started.wait, 30)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert not returned.is_set(), "the cancellation waited for the thread"
        finally:
            release.set()

    asyncio.run(_drive())
