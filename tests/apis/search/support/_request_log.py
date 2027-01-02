"""Record the graph and SDMX requests a test makes and compare them with a stored list.

Collection arguments are sorted, since callers build dcid lists from sets and string hashing varies
between processes. With `SEARCH_RECORD_REQUESTS=1` the list is stored, which is refused under xdist
so one process writes each file. Teardown joins the related-read threads first: a resubmit answering
no data returns without joining them.
"""

from __future__ import annotations

import dataclasses
import enum
import functools
import inspect
import json
import os
import threading
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline
from search.engine.region.related_read import RELATED_THREAD_PREFIX
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.data_tools.materialise.conftest import FakeGraphReader
from tests.fixtures import FakeGraph

_RECORD_ENV = "SEARCH_RECORD_REQUESTS"
_REQUESTS_DIR = Path(__file__).parents[3] / "fixtures" / "requests"
_RECORDED_CLASSES: tuple[type, ...] = (FakeGraph, FakeSdmxClient, FakeGraphReader)
# Methods that make no request: `member_arcs` is a test-side builder, and `observation_read_groups`
# plans a facet read whose read is recorded.
UNRECORDED_METHODS = frozenset({"member_arcs", "observation_read_groups"})
_RELATED_JOIN_TIMEOUT_S = 10.0


def plain(value: object) -> Any:
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, enum.Enum):
        return plain(value.value)
    if isinstance(value, BaseModel):
        return plain(value.model_dump(mode="json"))
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            "__type__": type(value).__qualname__,
            **{f.name: plain(getattr(value, f.name)) for f in dataclasses.fields(value)},
        }
    if isinstance(value, Mapping):
        return {str(key): plain(item) for key, item in sorted(value.items(), key=_key_text)}
    if isinstance(value, set | frozenset | list | tuple):
        return sorted((plain(item) for item in value), key=json.dumps)
    return f"<{type(value).__qualname__}>"


def _key_text(item: tuple[object, object]) -> str:
    return str(item[0])


class RequestLog:
    def __init__(self) -> None:
        self.calls: list[list[Any]] = []
        self._lock = threading.Lock()
        self._depth = threading.local()

    def wrap(self, owner: type, name: str, method: Callable[..., Any]) -> Callable[..., Any]:
        signature = inspect.signature(method)

        @functools.wraps(method)
        def recorded(double: object, *args: Any, **kwargs: Any) -> Any:
            depth = getattr(self._depth, "value", 0)
            if depth == 0:
                bound = signature.bind(double, *args, **kwargs).arguments
                # A deadline is a `time.monotonic()` instant, so only whether one is set (the read's
                # or the ambient one) is kept.
                arguments = {
                    key: ("set" if bounded_deadline(value) is not None else None)
                    if key == "deadline"
                    else plain(value)
                    for key, value in list(bound.items())[1:]
                }
                with self._lock:
                    self.calls.append([f"{owner.__name__}.{name}", arguments])
            self._depth.value = depth + 1
            try:
                return method(double, *args, **kwargs)
            finally:
                self._depth.value = depth

        return recorded


def _dump(stored: Mapping[str, list[Any]]) -> str:
    tests = [
        f"  {json.dumps(node_id)}: [\n"
        + ",\n".join(f"    {json.dumps(call, separators=(',', ':'))}" for call in calls)
        + "\n  ]"
        if calls
        else f"  {json.dumps(node_id)}: []"
        for node_id, calls in sorted(stored.items())
    ]
    return "{\n" + ",\n".join(tests) + "\n}\n"


def _first_difference(expected: list[Any], actual: list[Any]) -> str:
    for index, (want, got) in enumerate(zip(expected, actual, strict=False)):
        if want != got:
            return f"call {index}: expected {want!r}, got {got!r}"
    return f"expected {len(expected)} calls, got {len(actual)}"


def _set_difference(expected: list[Any], actual: list[Any]) -> str:
    want = {json.dumps(call) for call in expected}
    got = {json.dumps(call) for call in actual}
    return f"missing {sorted(want - got)[:3]}, unexpected {sorted(got - want)[:3]}"


def checked_requests(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> Iterator[None]:
    """Fail the test unless it makes the graph and SDMX requests stored for it, in order.

    `unordered_requests` compares distinct calls, since concurrent parts interleave and repeat reads
    differently between runs. `unordered_runs(*names)` sorts each run of those calls.
    `unrecorded_requests` is not checked, since it races a cancellation against its reads.
    """
    if request.node.get_closest_marker("unrecorded_requests") is not None:
        yield
        return
    log = RequestLog()
    for owner in _RECORDED_CLASSES:
        for name, method in list(vars(owner).items()):
            if (
                not name.startswith("_")
                and name not in UNRECORDED_METHODS
                and inspect.isfunction(method)
            ):
                monkeypatch.setattr(owner, name, log.wrap(owner, name, method))
    before = set(threading.enumerate())
    yield
    _join_related_reads(before)

    path = _REQUESTS_DIR / f"{Path(str(request.node.fspath)).stem}.json"
    stored: dict[str, list[Any]] = json.loads(path.read_text()) if path.exists() else {}
    node_id = request.node.nodeid.split("::", 1)[1]
    actual = json.loads(json.dumps(log.calls))
    if os.environ.get(_RECORD_ENV) == "1":
        if os.environ.get("PYTEST_XDIST_WORKER"):
            pytest.fail(f"{_RECORD_ENV}=1 records requests only without xdist (-p no:xdist)")
        stored[node_id] = actual
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(_dump(stored))
        return
    if node_id not in stored:
        pytest.fail(f"no stored requests for {node_id} in {path}; record with {_RECORD_ENV}=1")
    expected = stored[node_id]
    if request.node.get_closest_marker("unordered_requests") is not None:
        if {json.dumps(call) for call in expected} != {json.dumps(call) for call in actual}:
            pytest.fail(
                f"distinct requests differ from {path.name}: {_set_difference(expected, actual)}"
            )
    else:
        if (runs := request.node.get_closest_marker("unordered_runs")) is not None:
            expected = _sorted_runs(expected, frozenset(runs.args))
            actual = _sorted_runs(actual, frozenset(runs.args))
        if expected != actual:
            pytest.fail(f"requests differ from {path.name}: {_first_difference(expected, actual)}")


def _sorted_runs(calls: list[Any], names: frozenset[str]) -> list[Any]:
    result: list[Any] = []
    run: list[Any] = []
    for call in [*calls, None]:
        if call is not None and call[0] in names:
            run.append(call)
            continue
        result.extend(sorted(run, key=json.dumps))
        run = []
        if call is not None:
            result.append(call)
    return result


def _join_related_reads(before: set[threading.Thread]) -> None:
    for thread in set(threading.enumerate()) - before:
        if thread.name.startswith(RELATED_THREAD_PREFIX):
            thread.join(_RELATED_JOIN_TIMEOUT_S)
            if thread.is_alive():
                pytest.fail(f"{thread.name} still runs {_RELATED_JOIN_TIMEOUT_S}s after the test")
