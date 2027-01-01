"""Per-pair observation fetch concurrency, proved by events and barriers, not elapsed time."""

from __future__ import annotations

import contextvars
import threading
import time
from unittest.mock import patch

import pytest

import search.engine.region.observations.fetch as region_fetch
from dfo_apis.search.models.parts.warning_codes import (
    OBSERVATIONS_PROBE_FAILED,
    OBSERVATIONS_TIMED_OUT,
)
from dfo_data_tools.materialise.vocabulary.errors import (
    MaterialisationUsageError,
)
from dfo_data_tools.platform.runtime.request_deadline import request_deadline
from tests.apis.search.support._fake_coverage import empty_coverage_snapshot
from tests.apis.search.support._harness import (
    build_observations_planned,
    harness_reader,
    sdmx_double,
    stub_preview_result,
)
from tests.fixtures import FakeGraph

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


def test_build_observations_preview_series_stay_in_pair_order_under_inverted_completion():
    """Equal values force the StatVar and role-tuple tie-breaks."""
    entities = ["country/AAA", "country/BBB", "country/CCC"]
    later_entities_answered = threading.Event()

    def _spy(
        request,
        *,
        sdmx,
        graph,
        limit,
        ceiling,
        deadline=None,
        rate_cache=None,
        coverage=None,
        precomputed=None,
        series_roles=(),
        series_limit=None,
        refuse_when_every_row_omitted=True,
        span=None,
    ):
        entity = next(iter(request.role_bindings["observationAbout"]))
        if entity == entities[0]:
            assert later_entities_answered.wait(timeout=5.0), (
                "the later entities never answered ahead of the first"
            )
        result = stub_preview_result(sv="Count_Person", entity=entity)
        if entity == entities[-1]:
            later_entities_answered.set()
        return result

    with patch.object(region_fetch, "materialise_preview", _spy):
        observations, warn = build_observations_planned(
            ["Count_Person"],
            {"observationAbout": entities},
            graph=FakeGraph(),
            materialise_graph=harness_reader(entities),
            materialise_sdmx=sdmx_double(),
            coverage=empty_coverage_snapshot(),
        )

    assert warn is None
    assert observations is not None
    assert [s.entities[0].ref for s in observations.series] == entities


def test_build_observations_preview_concurrency_is_bounded_and_saturated(search_settings):
    cap = 3
    search_settings(obs_preview_concurrency=cap)
    entities = [f"country/E{i}" for i in range(cap + 2)]
    barrier_entities = frozenset(entities[:cap])
    barrier = threading.Barrier(cap, timeout=5.0)
    lock = threading.Lock()
    in_flight = 0
    max_in_flight = 0

    def _spy(
        request,
        *,
        sdmx,
        graph,
        limit,
        ceiling,
        deadline=None,
        rate_cache=None,
        coverage=None,
        precomputed=None,
        series_roles=(),
        series_limit=None,
        refuse_when_every_row_omitted=True,
        span=None,
    ):
        nonlocal in_flight, max_in_flight
        entity = next(iter(request.role_bindings["observationAbout"]))
        with lock:
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
        if entity in barrier_entities:
            barrier.wait(timeout=5.0)
        result = stub_preview_result(sv="Count_Person", entity=entity)
        with lock:
            in_flight -= 1
        return result

    with patch.object(region_fetch, "materialise_preview", _spy):
        observations, warn = build_observations_planned(
            ["Count_Person"],
            {"observationAbout": entities},
            graph=FakeGraph(),
            materialise_graph=harness_reader(entities),
            materialise_sdmx=sdmx_double(),
            coverage=empty_coverage_snapshot(),
        )

    assert warn is None
    assert observations is not None
    assert len(observations.series) == len(entities)
    assert max_in_flight <= cap


def test_build_observations_total_preview_concurrency_is_process_wide_bounded(
    monkeypatch, search_settings
):
    total_cap = 4
    search_settings(obs_preview_concurrency=8)
    monkeypatch.setattr(
        region_fetch, "_OBS_PREVIEW_TOTAL_SEMAPHORE", threading.BoundedSemaphore(total_cap)
    )
    lock = threading.Lock()
    in_flight = 0
    max_in_flight = 0
    never_set = threading.Event()

    def _spy(
        request,
        *,
        sdmx,
        graph,
        limit,
        ceiling,
        deadline=None,
        rate_cache=None,
        coverage=None,
        precomputed=None,
        series_roles=(),
        series_limit=None,
        refuse_when_every_row_omitted=True,
        span=None,
    ):
        nonlocal in_flight, max_in_flight
        entity = next(iter(request.role_bindings["observationAbout"]))
        with lock:
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
        never_set.wait(timeout=0.3)
        with lock:
            in_flight -= 1
        return stub_preview_result(sv="Count_Person", entity=entity)

    monkeypatch.setattr(region_fetch, "materialise_preview", _spy)

    results: list[tuple] = [None, None, None]  # type: ignore[list-item]

    def _worker(call_index: int) -> None:
        entities = [f"country/C{call_index}_{i}" for i in range(5)]
        results[call_index] = build_observations_planned(
            ["Count_Person"],
            {"observationAbout": entities},
            graph=FakeGraph(),
            materialise_graph=harness_reader(entities),
            materialise_sdmx=sdmx_double(),
            coverage=empty_coverage_snapshot(),
        )

    # Each worker runs under a copy of the test's context, which binds the catalogue.
    threads = [
        threading.Thread(target=contextvars.copy_context().run, args=(_worker, i)) for i in range(3)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10.0)
    for i, thread in enumerate(threads):
        assert not thread.is_alive(), f"worker thread {i} hung past the join timeout"

    for observations, warn in results:
        assert warn is None
        assert observations is not None
        assert len(observations.series) == 5
    assert max_in_flight <= total_cap


def test_build_observations_single_call_fanout_not_serialized_by_total_gate(search_settings):
    cap = 3
    search_settings(obs_preview_concurrency=cap)
    entities = [f"country/E{i}" for i in range(cap + 2)]
    barrier_entities = frozenset(entities[:cap])
    barrier = threading.Barrier(cap, timeout=5.0)
    lock = threading.Lock()
    in_flight = 0
    max_in_flight = 0

    def _spy(
        request,
        *,
        sdmx,
        graph,
        limit,
        ceiling,
        deadline=None,
        rate_cache=None,
        coverage=None,
        precomputed=None,
        series_roles=(),
        series_limit=None,
        refuse_when_every_row_omitted=True,
        span=None,
    ):
        nonlocal in_flight, max_in_flight
        entity = next(iter(request.role_bindings["observationAbout"]))
        with lock:
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
        if entity in barrier_entities:
            barrier.wait(timeout=5.0)
        result = stub_preview_result(sv="Count_Person", entity=entity)
        with lock:
            in_flight -= 1
        return result

    with patch.object(region_fetch, "materialise_preview", _spy):
        observations, warn = build_observations_planned(
            ["Count_Person"],
            {"observationAbout": entities},
            graph=FakeGraph(),
            materialise_graph=harness_reader(entities),
            materialise_sdmx=sdmx_double(),
            coverage=empty_coverage_snapshot(),
        )

    assert warn is None
    assert observations is not None
    assert len(observations.series) == len(entities)
    assert max_in_flight == cap


def test_build_observations_pair_degrades_when_total_semaphore_wait_times_out(
    monkeypatch, search_settings
):
    search_settings(graph_timeout_s=0.05)
    held_semaphore = threading.BoundedSemaphore(1)
    held_semaphore.acquire()  # the process-wide permit is already held elsewhere
    monkeypatch.setattr(region_fetch, "_OBS_PREVIEW_TOTAL_SEMAPHORE", held_semaphore)

    def _unreached(
        request, *, sdmx, graph, limit, ceiling, deadline=None, rate_cache=None, precomputed=None
    ):
        raise AssertionError("materialise_preview must not run: the permit wait times out first")

    monkeypatch.setattr(region_fetch, "materialise_preview", _unreached)

    observations, warn = build_observations_planned(
        ["Count_Person"],
        {"observationAbout": ["country/KEN"]},
        graph=FakeGraph(),
        materialise_graph=harness_reader(["country/KEN"]),
        materialise_sdmx=sdmx_double(),
        coverage=empty_coverage_snapshot(),
    )

    assert observations.series == []
    assert observations.omitted is not None
    assert observations.omitted.reason == OBSERVATIONS_PROBE_FAILED
    assert warn is not None
    assert warn.code == OBSERVATIONS_PROBE_FAILED


class _HeldPermits:
    """Records the longest each acquire would wait and refuses at once, so no test waits."""

    def __init__(self) -> None:
        self.timeouts: list[float | None] = []

    def acquire(self, blocking: bool = True, timeout: float | None = None) -> bool:
        self.timeouts.append(timeout)
        return False

    def release(self) -> None:
        raise AssertionError("no permit was acquired")


def test_build_observations_permit_wait_ends_at_the_bound_request_deadline(
    monkeypatch, search_settings
):
    search_settings(graph_timeout_s=30)
    permits = _HeldPermits()
    monkeypatch.setattr(region_fetch, "_OBS_PREVIEW_TOTAL_SEMAPHORE", permits)

    with request_deadline(time.monotonic() - 1):
        observations, warn = build_observations_planned(
            ["Count_Person"],
            {"observationAbout": ["country/KEN"]},
            graph=FakeGraph(),
            materialise_graph=harness_reader(["country/KEN"]),
            materialise_sdmx=sdmx_double(),
            coverage=empty_coverage_snapshot(),
        )

    assert permits.timeouts == [0.0]
    assert observations.series == []
    assert observations.omitted is not None
    assert observations.omitted.reason == OBSERVATIONS_TIMED_OUT
    assert warn is not None
    assert warn.code == OBSERVATIONS_TIMED_OUT


def test_build_observations_materialisation_usage_error_from_pooled_worker_propagates_uncaught():
    entities = ["country/AAA", "country/BBB", "country/CCC"]

    def _spy(
        request,
        *,
        sdmx,
        graph,
        limit,
        ceiling,
        deadline=None,
        rate_cache=None,
        coverage=None,
        precomputed=None,
        series_roles=(),
        series_limit=None,
        refuse_when_every_row_omitted=True,
        span=None,
    ):
        entity = next(iter(request.role_bindings["observationAbout"]))
        if entity == "country/BBB":
            raise MaterialisationUsageError("malformed request")
        return stub_preview_result(sv="Count_Person", entity=entity)

    with (
        patch.object(region_fetch, "materialise_preview", _spy),
        pytest.raises(MaterialisationUsageError),
    ):
        build_observations_planned(
            ["Count_Person"],
            {"observationAbout": entities},
            graph=FakeGraph(),
            materialise_graph=harness_reader(entities),
            materialise_sdmx=sdmx_double(),
            coverage=empty_coverage_snapshot(),
        )


def test_build_observations_output_byte_identical_at_concurrency_one_and_eight(search_settings):
    entities = [f"country/E{i}" for i in range(5)]

    def _spy(
        request,
        *,
        sdmx,
        graph,
        limit,
        ceiling,
        deadline=None,
        rate_cache=None,
        coverage=None,
        precomputed=None,
        series_roles=(),
        series_limit=None,
        refuse_when_every_row_omitted=True,
        span=None,
    ):
        entity = next(iter(request.role_bindings["observationAbout"]))
        return stub_preview_result(sv="Count_Person", entity=entity)

    def _fetch() -> dict:
        with patch.object(region_fetch, "materialise_preview", _spy):
            observations, warn = build_observations_planned(
                ["Count_Person"],
                {"observationAbout": entities},
                graph=FakeGraph(),
                materialise_graph=harness_reader(entities),
                materialise_sdmx=sdmx_double(),
                coverage=empty_coverage_snapshot(),
            )
        assert warn is None
        assert observations is not None
        return observations.model_dump()

    search_settings(obs_preview_concurrency=1)
    sequential = _fetch()
    search_settings(obs_preview_concurrency=8)
    pooled = _fetch()

    assert sequential == pooled
