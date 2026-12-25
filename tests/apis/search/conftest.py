"""Shared engine-test fixtures. The pinned date keeps FakeLLM prompts deterministic."""

from __future__ import annotations

import asyncio
import copy
import dataclasses
import functools
import sys
from collections.abc import Callable
from concurrent.futures import Future
from typing import Any, cast
from unittest.mock import patch

import pytest
import uvloop

from dfo_apis.search.families.values import bound_values, walked_members
from dfo_apis.search.runtime.budgets import deadline as deadline_mod
from dfo_apis.search.runtime.clients.spend import unmetered
from dfo_data_tools.indexes.code_index.model import shared as code_index_shared
from dfo_data_tools.indexes.code_index.model.declarations import DAC1
from dfo_data_tools.materialise.reads import default_presence, place_scope
from dfo_data_tools.platform.telemetry import trace as _trace_mod
from search.engine.region import grounding
from search.eval.bank_cli import JOINED_READS
from tests import fixtures
from tests.apis._inline_reads import settled
from tests.apis.search.support._held_loop import HeldLoop
from tests.apis.search.support._reading import COMMON_READINGS, script_readings
from tests.apis.search.support._request_log import checked_requests
from tests.fixtures import PINNED_DATE, PinnedDatetime


@pytest.fixture(autouse=True)
def _unmetered():
    """Search's tests call the engine and its model clients as a script does, `UNMETERED`
    (`clients.spend.unmetered`). A test of a spend scope sets its own, and a test of a call
    outside every scope runs in an empty context."""
    with unmetered():
        yield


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
        patch("dfo_apis.search.runtime.durable_memo.datetime", PinnedDatetime),
        patch("dfo_data_tools.materialise.vocabulary.window.date") as election_date,
    ):
        election_date.today.return_value = PINNED_DATE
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
def day_long_reads(monkeypatch: pytest.MonkeyPatch, search_settings: Callable[..., Any]) -> None:
    """Give the engine's reads the eval bank's time budgets (`JOINED_READS`), and its member walk,
    its reads of default place scopes and its wait for a preview permit a day too, so a loaded
    machine cuts no read of a test that is about what the reads answer."""
    day = 86400
    search_settings(**JOINED_READS, graph_timeout_s=day)
    monkeypatch.setattr(bound_values, "ROLE_CLASS_WALK_BUDGET_S", day)
    monkeypatch.setattr(default_presence, "SETTLE_DEADLINE_SECONDS", day)
    monkeypatch.setattr(place_scope, "PLACE_CHECK_SECONDS", day)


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
def subjects_declared(monkeypatch: pytest.MonkeyPatch) -> None:
    """Serve the fixture code index as an export with `DatasetDeclaration.subject_axis`."""
    datasets = cast(dict, code_index_shared.get_index().datasets)
    declared = dataclasses.replace(datasets[DAC1], subject_axis="origin")
    monkeypatch.setitem(datasets, DAC1, declared)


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


class _InlinePool:
    """Runs each job on the thread that submits it and returns it settled."""

    def submit(self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Future[Any]:
        return settled(Future(), functools.partial(fn, *args, **kwargs))


@pytest.fixture
def _label_reads_inline(monkeypatch: pytest.MonkeyPatch):
    """Run an answer's label read (`grounding._LABEL_POOL`) as it is submitted, before the
    types read beside it, so the doubles see the two in one order on every run."""
    monkeypatch.setattr(grounding, "_LABEL_POOL", _InlinePool())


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
