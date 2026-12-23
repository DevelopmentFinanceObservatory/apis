"""Shared engine-test fixtures. The pinned date keeps FakeLLM prompts deterministic."""

from __future__ import annotations

import asyncio
import contextvars
import copy
import functools
import sys
from collections.abc import Callable
from concurrent.futures import Future
from datetime import date
from typing import Any
from unittest.mock import patch

import pytest
import uvloop

from dfo_apis.search.families.values import walked_members
from dfo_apis.search.runtime.budgets import deadline as deadline_mod
from dfo_data_tools.indexes.code_index.model import shared as code_index_shared
from dfo_data_tools.platform.telemetry import trace as _trace_mod
from search.engine.region import grounding, related_read
from tests import fixtures
from tests.apis.search.support._held_loop import HeldLoop
from tests.apis.search.support._reading import COMMON_READINGS, script_readings
from tests.apis.search.support._request_log import checked_requests
from tests.fixtures import PINNED_DATE


@pytest.fixture
def common_readings(monkeypatch):
    """Read the queries of `COMMON_READINGS` as scripted, and any other through the real
    fallback on the request's LLM."""
    script_readings(monkeypatch, COMMON_READINGS)


@pytest.fixture
def _pin_extract_date():
    """Pin the year a raw_text reading is asked in (`read_plan.current_year`), the one its
    message names and relative dates resolve against, and the clock a mint's open-ended
    election ends at (`dfo_data_tools.materialise.vocabulary.window.current_year`) with it."""
    with (
        patch("dfo_apis.search.retrieval.plans.read_plan.date") as mock_date,
        patch("dfo_data_tools.materialise.vocabulary.window.date") as election_date,
    ):
        mock_date.today.return_value = PINNED_DATE
        election_date.today.return_value = PINNED_DATE
        # Keep date(year, month, day) construction backed by the real class.
        mock_date.side_effect = lambda *args, **kwargs: date(*args, **kwargs)
        yield


@pytest.fixture
def _reset_trace_id():
    """Clear the trace ContextVar before direct-call tests."""
    token = _trace_mod.current.set(None)
    try:
        yield
    finally:
        _trace_mod.current.reset(token)


@pytest.fixture
def _held_families_read_off_the_loop(monkeypatch: pytest.MonkeyPatch):
    """Fail a test whose code reads a held family's member arcs (`bound_values.held_members`)
    on a thread running an event loop, where a family of 8,248 members holds the loop for
    about 200 ms. The phases read them off it first (`bound_values.read_held_families`). A
    read is recorded and failed at teardown, so no handler on the way out can swallow it."""
    read = walked_members.mirrored_arcs
    on_loop: list[str] = []

    def guarded(dcid: str, *, catalogue: Any) -> dict | None:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            on_loop.append(dcid)
        return read(dcid, catalogue=catalogue)

    monkeypatch.setattr(walked_members, "mirrored_arcs", guarded)
    yield
    assert not on_loop, f"held family members read on the event loop: {on_loop[:5]}"


@pytest.fixture
def declare_regions(
    monkeypatch: pytest.MonkeyPatch,
) -> Callable[..., None]:
    """Declare regions to the membership policy for one test (`tests.fixtures.declare_regions`)."""
    return functools.partial(fixtures.declare_regions, monkeypatch)


@pytest.fixture
def unlisted_index(monkeypatch: pytest.MonkeyPatch):
    """Serve the fixture code index without its listed rows (`CodeIndex.listed_statvars`), so
    a test's fake graph decides an IDS family through the member walk."""
    packaged = code_index_shared.get_index
    index = copy.copy(packaged())
    index.listed_statvars = ()
    index.listed_by_five_tuple = {}
    for module in list(sys.modules.values()):
        if vars(module).get("get_index") is packaged:
            monkeypatch.setattr(module, "get_index", lambda: index)
    return index


@pytest.fixture
def request_log(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch):
    """Fail the test unless it makes the graph and SDMX requests stored for it
    (`tests.apis.search.support._request_log`)."""
    yield from checked_requests(request, monkeypatch)


class _InlineReads:
    """Runs each related read on the thread that starts it, under a copy of its context, and
    returns it settled."""

    def start(self, read: Callable[[], Any], *, deadline: float) -> asyncio.Future[Any]:
        return _settled(asyncio.get_running_loop().create_future(), read)

    def submit(self, read: Callable[[], Any]) -> Future[Any]:
        return _settled(Future(), read)


def _settled[F: Future | asyncio.Future](future: F, read: Callable[[], Any]) -> F:
    try:
        future.set_result(contextvars.copy_context().run(read))
    except Exception as exc:
        future.set_exception(exc)
    return future


class _InlinePool:
    """Runs each job on the thread that submits it and returns it settled."""

    def submit(self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Future[Any]:
        return _settled(Future(), functools.partial(fn, *args, **kwargs))


@pytest.fixture
def _label_reads_inline(monkeypatch: pytest.MonkeyPatch):
    """Run an answer's label read (`grounding._LABEL_POOL`) as it is submitted, before the
    types read beside it, so the doubles see the two in one order on every run."""
    monkeypatch.setattr(grounding, "_LABEL_POOL", _InlinePool())


@pytest.fixture
def _related_reads_inline(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch):
    """Run each related-measures read on the thread that starts it, so it has ended when the
    answer takes it and the answer states it however long the machine stalls. On its own
    thread a read the doubles serve in milliseconds can miss its 1 s wall-clock deadline when
    a garbage collection pauses the worker. A test marked `related_read_threads` keeps the
    threads, as one of the deadline or of the wait for the read does."""
    if request.node.get_closest_marker("related_read_threads") is None:
        monkeypatch.setattr(related_read, "read_runner", _InlineReads())


@pytest.fixture(params=["asyncio", "uvloop"])
def held_loop(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> HeldLoop:
    """The loop held in every `await_read` of the test, on the standard event loop and on
    uvloop, which uvicorn runs the service on and which runs due timers before queued
    callbacks. `asyncio.run` starts the loop named."""
    held = HeldLoop()
    monkeypatch.setattr(deadline_mod, "asyncio", held)
    monkeypatch.setattr(asyncio, "to_thread", held.to_thread)
    if request.param == "uvloop":
        run = functools.partial(asyncio.run, loop_factory=uvloop.new_event_loop)
        monkeypatch.setattr(asyncio, "run", run)
    return held
