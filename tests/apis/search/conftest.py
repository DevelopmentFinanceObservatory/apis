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
from search.engine.region import refs
from search.eval.bank_cli import JOINED_READS
from tests import fixtures
from tests.apis._inline_reads import settled
from tests.apis.search.support._held_loop import HeldLoop
from tests.apis.search.support._reading import COMMON_READINGS, script_readings
from tests.apis.search.support._request_log import checked_requests
from tests.fixtures import PINNED_DATE, PinnedDatetime


@pytest.fixture(autouse=True)
def _unmetered():
    with unmetered():
        yield


@pytest.fixture
def common_readings(monkeypatch):
    script_readings(monkeypatch, COMMON_READINGS)


@pytest.fixture
def _pin_extract_date():
    with (
        patch("dfo_apis.search.runtime.request_clock.datetime", PinnedDatetime),
        patch("dfo_data_tools.materialise.vocabulary.window.date") as election_date,
    ):
        election_date.today.return_value = PINNED_DATE
        yield


@pytest.fixture
def _reset_trace_id():
    token = _trace_mod.current.set(None)
    try:
        yield
    finally:
        _trace_mod.current.reset(token)


@pytest.fixture
def day_long_reads(monkeypatch: pytest.MonkeyPatch, search_settings: Callable[..., Any]) -> None:
    """So a loaded machine cuts no read of a test that is about what the reads answer."""
    day = 86400
    search_settings(**JOINED_READS, graph_timeout_s=day)
    monkeypatch.setattr(bound_values, "ROLE_CLASS_WALK_BUDGET_S", day)
    monkeypatch.setattr(default_presence, "SETTLE_DEADLINE_SECONDS", day)
    monkeypatch.setattr(place_scope, "PLACE_CHECK_SECONDS", day)


@pytest.fixture
def _held_families_read_off_the_loop(monkeypatch: pytest.MonkeyPatch):
    """A held family of 8,248 members read on an event loop blocks it for about 200 ms. The failure
    is recorded and raised at teardown, so no handler can swallow it.
    """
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
    return functools.partial(fixtures.declare_regions, monkeypatch)


@pytest.fixture
def subjects_declared(monkeypatch: pytest.MonkeyPatch) -> None:
    datasets = cast(dict, code_index_shared.get_index().datasets)
    declared = dataclasses.replace(datasets[DAC1], subject_axis="origin")
    monkeypatch.setitem(datasets, DAC1, declared)


@pytest.fixture
def unlisted_index(monkeypatch: pytest.MonkeyPatch):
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
    yield from checked_requests(request, monkeypatch)


class _InlinePool:
    def submit(self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Future[Any]:
        return settled(Future(), functools.partial(fn, *args, **kwargs))


@pytest.fixture
def _label_reads_inline(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(refs, "_LABEL_POOL", _InlinePool())


@pytest.fixture(params=["asyncio", "uvloop"])
def held_loop(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> HeldLoop:
    """uvloop, which uvicorn runs the service on, runs due timers before queued callbacks."""
    held = HeldLoop()
    monkeypatch.setattr(deadline_mod, "asyncio", held)
    monkeypatch.setattr(asyncio, "to_thread", held.to_thread)
    if request.param == "uvloop":
        run = functools.partial(asyncio.run, loop_factory=uvloop.new_event_loop)
        monkeypatch.setattr(asyncio, "run", run)
    return held
