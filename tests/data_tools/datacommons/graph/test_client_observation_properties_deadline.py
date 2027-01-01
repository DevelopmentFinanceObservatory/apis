"""The shared read stops at its flight deadline; a caller's `declared_role_refresh_deadline` bounds
only that caller's wait.
"""

from __future__ import annotations

import contextlib
import threading
import time as _real_time

import pytest

import dfo_data_tools.datacommons.graph.client as graph_module
import dfo_data_tools.platform.single_flight_cache as single_flight_module
from dfo_data_tools.datacommons.graph import transport
from dfo_data_tools.datacommons.graph.client import (
    GraphClient,
)
from dfo_data_tools.datacommons.graph.errors import (
    GraphReadError,
)
from dfo_data_tools.datacommons.graph.reads import node_arcs
from dfo_data_tools.datacommons.graph.reads.node_arcs import (
    declared_role_refresh_deadline,
)
from dfo_data_tools.datacommons.graph.transport import (
    GraphTransport,
)
from dfo_data_tools.platform.runtime.request_deadline import request_deadline

_CHUNK_SIZE = graph_module.DEFAULT_NODE_ARC_BATCH_CHUNK_SIZE


def _fake_post_body(dcids: list[str]) -> dict:
    return {
        "data": {
            d: {"arcs": {"observationProperties": {"nodes": [{"dcid": "observationAbout"}]}}}
            for d in dcids
        }
    }


class _FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self.now = start

    def monotonic(self) -> float:
        return self.now


class _PatchedTime:
    def __init__(self, clock: _FakeClock) -> None:
        self._clock = clock

    def monotonic(self) -> float:
        return self._clock.now

    def __getattr__(self, name: str):
        return getattr(_real_time, name)


def _use_clock(monkeypatch: pytest.MonkeyPatch, clock: _FakeClock) -> None:
    patched = _PatchedTime(clock)
    monkeypatch.setattr(graph_module, "time", patched)
    monkeypatch.setattr(node_arcs, "time", patched)
    monkeypatch.setattr(transport, "time", patched)
    monkeypatch.setattr(single_flight_module, "time", patched)


def _client(
    *, call_concurrency: int | None = None, flight_timeout_s: float | None = None
) -> GraphClient:
    kwargs = {} if call_concurrency is None else {"node_arc_call_concurrency": call_concurrency}
    if flight_timeout_s is not None:
        kwargs["observation_properties_flight_timeout_s"] = flight_timeout_s
    client = GraphClient(base_url="http://fake/core/api", **kwargs)
    # Leave the total bound open so only the per-call scheduler is under test.
    client._nodes._node_arc_semaphore = threading.BoundedSemaphore(100)
    return client


def test_chunk_scheduling_stops_issuing_new_posts_once_the_deadline_elapses(monkeypatch) -> None:
    """A barrier starts both first-wave POSTs, of 6 chunks at concurrency 2."""
    clock = _FakeClock(start=0.0)
    _use_clock(monkeypatch, clock)
    deadline = 100.0
    client = _client(call_concurrency=2, flight_timeout_s=deadline)

    dcids = [f"dcid/{i}" for i in range(6 * _CHUNK_SIZE)]
    barrier = threading.Barrier(2, timeout=5.0)
    lock = threading.Lock()
    posted_chunks: list[list[str]] = []

    def fake_post(self, path, payload, *, deadline=None):
        chunk = list(payload["nodes"])
        with lock:
            posted_chunks.append(chunk)
        # Neither POST may advance the clock before both are dispatched.
        barrier.wait(timeout=5.0)
        with lock:
            clock.now = deadline + 1.0
        return _fake_post_body(chunk)

    monkeypatch.setattr(GraphTransport, "post", fake_post)

    with pytest.raises(TimeoutError):
        client.node_observation_properties_batch(dcids)

    assert len(posted_chunks) == 2, (
        f"expected exactly the first 2-chunk wave to be dispatched before scheduling "
        f"stopped; got {len(posted_chunks)} POST(s)"
    )


def test_the_flights_own_timeout_reaches_a_caller_inside_a_live_request(monkeypatch) -> None:
    """The caller's request deadline is still live, so it sees the flight's `TimeoutError`."""
    clock = _FakeClock(start=0.0)
    _use_clock(monkeypatch, clock)
    client = _client(call_concurrency=1, flight_timeout_s=100.0)

    def fake_post(self, path, payload, *, deadline=None):
        clock.now = 101.0
        return _fake_post_body(list(payload["nodes"]))

    monkeypatch.setattr(GraphTransport, "post", fake_post)

    with request_deadline(1_000.0), pytest.raises(TimeoutError):
        client.node_observation_properties_batch([f"dcid/{i}" for i in range(2 * _CHUNK_SIZE)])


def test_a_deadline_already_elapsed_issues_no_post_at_all(monkeypatch) -> None:
    clock = _FakeClock(start=200.0)
    _use_clock(monkeypatch, clock)
    client = _client()

    dcids = [f"dcid/{i}" for i in range(3 * _CHUNK_SIZE)]
    posted_chunks: list[list[str]] = []

    def fake_post(self, path, payload, *, deadline=None):
        posted_chunks.append(list(payload["nodes"]))
        return _fake_post_body(list(payload["nodes"]))

    monkeypatch.setattr(GraphTransport, "post", fake_post)

    with pytest.raises(TimeoutError):
        client._nodes._fetch_observation_property_chunks(dcids, deadline=100.0)

    assert posted_chunks == []


def test_the_starters_deadline_does_not_stop_the_shared_read(monkeypatch) -> None:
    """The caller stops waiting at its deadline and the read runs on."""
    clock = _FakeClock(start=0.0)
    _use_clock(monkeypatch, clock)
    client = _client(call_concurrency=2, flight_timeout_s=1_000.0)

    dcids = [f"dcid/{i}" for i in range(6 * _CHUNK_SIZE)]
    posted_chunks: list[list[str]] = []
    lock = threading.Lock()
    all_posted = threading.Event()

    def fake_post(self, path, payload, *, deadline=None):
        chunk = list(payload["nodes"])
        with lock:
            posted_chunks.append(chunk)
            # Past the starter's deadline, within the flight's.
            clock.now = 150.0
            if len(posted_chunks) == 6:
                all_posted.set()
        return _fake_post_body(chunk)

    monkeypatch.setattr(GraphTransport, "post", fake_post)

    # The starter may stop waiting first.
    with declared_role_refresh_deadline(100.0), contextlib.suppress(TimeoutError):
        client.node_observation_properties_batch(dcids)

    assert all_posted.wait(timeout=5.0), (
        f"the shared read stopped at the starter's deadline; posted {len(posted_chunks)} chunk(s)"
    )


class _AnnouncingSemaphore:
    """Lets the test expire the deadline while a worker waits in `acquire`."""

    def __init__(self, value: int, about_to_block: threading.Event) -> None:
        self._sem = threading.Semaphore(value)
        self._about_to_block = about_to_block

    def acquire(self, *args, **kwargs):
        self._about_to_block.set()
        return self._sem.acquire(*args, **kwargs)

    def release(self, *args, **kwargs):
        return self._sem.release(*args, **kwargs)


def test_chunk_that_clears_the_semaphore_after_the_deadline_is_never_posted(monkeypatch) -> None:
    """A worker queued on a held semaphore must check its deadline before posting."""
    clock = _FakeClock(start=0.0)
    _use_clock(monkeypatch, clock)
    deadline = 50.0
    client = GraphClient(
        base_url="http://fake/core/api",
        node_arc_call_concurrency=1,
        observation_properties_flight_timeout_s=deadline,
    )

    about_to_block = threading.Event()
    semaphore = _AnnouncingSemaphore(1, about_to_block)
    semaphore.acquire()
    about_to_block.clear()
    client._nodes._node_arc_semaphore = semaphore

    posted_chunks: list[list[str]] = []
    lock = threading.Lock()

    def fake_post(self, path, payload, *, deadline=None):
        with lock:
            posted_chunks.append(list(payload["nodes"]))
        return _fake_post_body(list(payload["nodes"]))

    monkeypatch.setattr(GraphTransport, "post", fake_post)

    dcids = [f"dcid/{i}" for i in range(2 * _CHUNK_SIZE)]
    outcome: dict[str, object] = {}

    def _run() -> None:
        try:
            outcome["result"] = client.node_observation_properties_batch(dcids)
        except BaseException as exc:
            outcome["error"] = exc

    thread = threading.Thread(target=_run)
    thread.start()

    assert about_to_block.wait(timeout=5.0), (
        "worker never reached the semaphore queue -- test setup did not "
        "exercise the race under test"
    )
    with lock:
        clock.now = deadline + 1.0
    semaphore.release()

    thread.join(timeout=5.0)
    assert not thread.is_alive(), "worker thread hung past the join timeout"

    assert posted_chunks == [], (
        f"a chunk whose worker reached the semaphore only after the deadline "
        f"must never POST; got {posted_chunks!r}"
    )
    assert isinstance(outcome.get("error"), TimeoutError), f"expected TimeoutError, got {outcome!r}"


def test_multi_chunk_read_completes_unchanged_when_deadline_never_elapses(monkeypatch) -> None:
    clock = _FakeClock(start=0.0)
    _use_clock(monkeypatch, clock)
    client = _client(call_concurrency=2)

    dcids = [f"dcid/{i}" for i in range(6 * _CHUNK_SIZE)]
    posted_chunks: list[list[str]] = []
    lock = threading.Lock()

    def fake_post(self, path, payload, *, deadline=None):
        chunk = list(payload["nodes"])
        with lock:
            posted_chunks.append(chunk)
        return _fake_post_body(chunk)

    monkeypatch.setattr(GraphTransport, "post", fake_post)

    with declared_role_refresh_deadline(10_000.0):
        result = client.node_observation_properties_batch(dcids)

    assert set(result.keys()) == set(dcids)
    for dcid in dcids:
        assert result[dcid] == ("observationAbout",)
    assert len(posted_chunks) == 6


def test_call_returns_without_waiting_for_a_still_running_chunk(monkeypatch) -> None:
    """The call must not wait on a chunk still running past the deadline. Real time, and a bounded
    join so a regression fails this test instead of hanging the suite.
    """
    client = GraphClient(
        base_url="http://fake/core/api",
        node_arc_call_concurrency=2,
        observation_properties_flight_timeout_s=0.1,
    )
    client._nodes._node_arc_semaphore = threading.BoundedSemaphore(100)

    release_worker = threading.Event()
    post_started = threading.Event()
    post_finished = threading.Event()

    def fake_post(self, path, payload, *, deadline=None):
        post_started.set()
        released = release_worker.wait(timeout=10.0)
        assert released, "test failed to release the blocked worker before its own timeout"
        post_finished.set()
        return _fake_post_body(list(payload["nodes"]))

    monkeypatch.setattr(GraphTransport, "post", fake_post)

    # Two chunks take the executor path, not the inline single-chunk one.
    dcids = [f"dcid/{i}" for i in range(2 * _CHUNK_SIZE)]
    outcome: dict[str, object] = {}

    def _run() -> None:
        try:
            outcome["result"] = client.node_observation_properties_batch(dcids)
        except BaseException as exc:
            outcome["error"] = exc

    driver = threading.Thread(target=_run)
    driver.start()

    assert post_started.wait(timeout=5.0), "worker never started its POST"
    # The call must return while the worker is still blocked.
    driver.join(timeout=3.0)
    assert not driver.is_alive(), (
        "node_observation_properties_batch blocked on a still-running chunk "
        "instead of returning once the deadline elapsed"
    )
    assert isinstance(outcome.get("error"), TimeoutError), f"expected TimeoutError, got {outcome!r}"
    assert not post_finished.is_set(), (
        "the blocked worker had already finished -- this run never actually "
        "proved the call returned ahead of it"
    )

    release_worker.set()
    assert post_finished.wait(timeout=5.0), "blocked worker never drained after being released"


def test_single_chunk_past_deadline_raises_without_posting(monkeypatch) -> None:
    """The single-chunk path runs inline and checks the deadline too."""
    clock = _FakeClock(start=500.0)
    _use_clock(monkeypatch, clock)
    client = _client()

    dcids = [f"dcid/{i}" for i in range(3)]
    posted_chunks: list[list[str]] = []

    def fake_post(self, path, payload, *, deadline=None):
        posted_chunks.append(list(payload["nodes"]))
        return _fake_post_body(list(payload["nodes"]))

    monkeypatch.setattr(GraphTransport, "post", fake_post)

    with pytest.raises(TimeoutError):
        client._nodes._fetch_observation_property_chunks(dcids, deadline=100.0)

    assert posted_chunks == []


def test_single_chunk_returns_at_the_deadline_not_after_full_contention(monkeypatch) -> None:
    """Uses real time."""
    deadline_headroom = 0.3
    client = GraphClient(
        base_url="http://fake/core/api",
        observation_properties_flight_timeout_s=deadline_headroom,
    )
    semaphore = threading.BoundedSemaphore(1)
    semaphore.acquire()  # simulate another request's traffic already holding the one slot
    client._nodes._node_arc_semaphore = semaphore

    hold_seconds = 2.0

    def _release_later() -> None:
        _real_time.sleep(hold_seconds)
        semaphore.release()

    threading.Thread(target=_release_later, daemon=True).start()

    posted_chunks: list[list[str]] = []

    def fake_post(self, path, payload, *, deadline=None):
        posted_chunks.append(list(payload["nodes"]))
        return _fake_post_body(list(payload["nodes"]))

    monkeypatch.setattr(GraphTransport, "post", fake_post)

    dcids = [f"dcid/{i}" for i in range(3)]  # well under chunk size: single-chunk path
    start = _real_time.monotonic()
    with pytest.raises(TimeoutError):
        client.node_observation_properties_batch(dcids)
    elapsed = _real_time.monotonic() - start

    assert posted_chunks == [], "the withheld chunk must never be POSTed"
    assert elapsed < hold_seconds * 0.5, (
        f"expected the call to return near the {deadline_headroom:.1f}s deadline, not "
        f"wait out the full {hold_seconds:.1f}s of contention; measured {elapsed:.2f}s"
    )


class _AnnouncingSemaphoreForSingleChunk:
    def __init__(self, value: int, about_to_block: threading.Event) -> None:
        self._sem = threading.Semaphore(value)
        self._about_to_block = about_to_block

    def acquire(self, *args, **kwargs):
        self._about_to_block.set()
        return self._sem.acquire(*args, **kwargs)

    def release(self, *args, **kwargs):
        return self._sem.release(*args, **kwargs)


def test_single_chunk_that_clears_the_semaphore_after_the_deadline_raises_timeouterror(
    monkeypatch,
) -> None:
    """The inline path turns an expired semaphore wait into `TimeoutError`."""
    clock = _FakeClock(start=0.0)
    _use_clock(monkeypatch, clock)
    deadline = 50.0
    client = GraphClient(
        base_url="http://fake/core/api", observation_properties_flight_timeout_s=deadline
    )

    about_to_block = threading.Event()
    semaphore = _AnnouncingSemaphoreForSingleChunk(1, about_to_block)
    semaphore.acquire()
    about_to_block.clear()
    client._nodes._node_arc_semaphore = semaphore

    posted_chunks: list[list[str]] = []
    lock = threading.Lock()

    def fake_post(self, path, payload, *, deadline=None):
        with lock:
            posted_chunks.append(list(payload["nodes"]))
        return _fake_post_body(list(payload["nodes"]))

    monkeypatch.setattr(GraphTransport, "post", fake_post)

    dcids = [f"dcid/{i}" for i in range(3)]  # well under chunk size: single-chunk path
    outcome: dict[str, object] = {}

    def _run() -> None:
        try:
            outcome["result"] = client.node_observation_properties_batch(dcids)
        except BaseException as exc:
            outcome["error"] = exc

    thread = threading.Thread(target=_run)
    thread.start()

    assert about_to_block.wait(timeout=5.0), (
        "worker never reached the semaphore queue -- test setup did not exercise the race"
    )
    with lock:
        clock.now = deadline + 1.0
    semaphore.release()

    thread.join(timeout=5.0)
    assert not thread.is_alive(), "worker thread hung past the join timeout"

    assert posted_chunks == [], (
        f"a single chunk whose worker reached the semaphore only after the deadline "
        f"must never POST; got {posted_chunks!r}"
    )
    assert isinstance(outcome.get("error"), TimeoutError), f"expected TimeoutError, got {outcome!r}"


def test_exceptional_path_returns_promptly_without_waiting_for_slow_siblings(monkeypatch) -> None:
    """A failed chunk must not wait on running siblings. A bounded join, so a regression fails this
    test instead of hanging the suite.
    """
    client = GraphClient(
        base_url="http://fake/core/api", node_arc_call_concurrency=4, node_arc_batch_chunk_size=1
    )
    client._nodes._node_arc_semaphore = threading.BoundedSemaphore(100)

    release_siblings = threading.Event()
    failing_chunk_started = threading.Event()

    def fake_post(self, path, payload, *, deadline=None):
        chunk = list(payload["nodes"])
        if chunk[0] == "dcid/0":
            failing_chunk_started.set()
            raise GraphReadError("simulated transport failure")
        released = release_siblings.wait(timeout=10.0)
        assert released, "test failed to release sibling chunks before its own timeout"
        return _fake_post_body(chunk)

    monkeypatch.setattr(GraphTransport, "post", fake_post)

    dcids = [f"dcid/{i}" for i in range(4)]
    outcome: dict[str, object] = {}

    def _run() -> None:
        try:
            outcome["result"] = client.node_observation_properties_batch(dcids)
        except BaseException as exc:
            outcome["error"] = exc

    driver = threading.Thread(target=_run)
    driver.start()

    assert failing_chunk_started.wait(timeout=5.0), "the failing chunk never started"
    driver.join(timeout=3.0)
    assert not driver.is_alive(), (
        "node_observation_properties_batch blocked on still-running siblings after "
        "another chunk had already failed"
    )
    assert isinstance(outcome.get("error"), GraphReadError), (
        f"expected GraphReadError, got {outcome!r}"
    )

    release_siblings.set()
