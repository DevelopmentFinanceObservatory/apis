"""Shared engine-test fixtures. The pinned date keeps FakeLLM prompts deterministic."""

from __future__ import annotations

import asyncio
import contextvars
import copy
import dataclasses
import functools
import sys
from collections.abc import Callable
from concurrent.futures import Future
from typing import Any, cast
from unittest.mock import patch

import pytest

from dfo_apis.search.families.values import walked_members
from dfo_apis.search.runtime.clients.spend import unmetered
from dfo_data_tools.indexes.code_index.model import shared as code_index_shared
from dfo_data_tools.indexes.code_index.model.declarations import DAC1
from dfo_data_tools.platform.telemetry import trace as _trace_mod
from search.engine.region import grounding, related_read
from tests import fixtures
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


class _InlineReads:
    """Runs each related read on the thread that starts it, under a copy of its context, and
    returns it settled."""

    def start(self, read: Callable[[], Any]) -> asyncio.Future[Any]:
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
