"""Tests work-executor permit accounting when mint calls outlive request timeouts.
A work executor of one and a blocked graph read make backpressure observable.
"""

from __future__ import annotations

import contextvars
import logging
import threading
import time
from collections.abc import Iterator

import httpx
import pytest

from dfo_apis.datasets.admission import class_executor
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.serving.operations.store import NullOperationStore
from dfo_apis.stores.specs.reader import LiveSpecReader
from dfo_apis.stores.specs.registry import LiveSpecRegistry
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from dfo_data_tools.indexes.series_coverage.schema import ABSENT_ENTITY, FacetMetadata, RoleNames
from tests.apis.datasets._app_factories import make_client
from tests.apis.datasets._artifact_doubles import FakeArtifactStore
from tests.apis.datasets._executor_doubles import BrokenSubmitExecutor
from tests.apis.datasets._graph_doubles import BlockingFakeMintGraphReader, FakeMintGraphReader
from tests.apis.datasets._snapshot_doubles import FakeSnapshotReader
from tests.apis.datasets.doors.stored.test_pin_door import FakeArtifactReferenceWriter
from tests.apis.datasets.support.fixtures import FakeDatasetStore
from tests.apis.search.support._fake_coverage import FakeCoverageService, build_coverage_index

_STAT_VAR = "MalariaGrantDisbursements"
_STAT_VAR_REF = f"dcid:{_STAT_VAR}"
_BASE_URL = "https://datacommons.one.org/core/api"

# Required by the composed app lifespan, including tests that enter `TestClient`.
_SETTINGS_ENV = {
    "DATASETS_GRAPH_BASE_URL": "https://graph.example.org",
    "DATASETS_SDMX_BASE_URL": "https://sdmx.example.org",
    "DATASETS_ARTIFACT_BUCKET_WORKING": "working-bucket",
    "DATASETS_ARTIFACT_BUCKET_PINNED": "pinned-bucket",
}

_CSV_HEADER = (
    "STRUCTURE,STRUCTURE_ID,ACTION,variableMeasured,recipient,unit,measurementMethod,"
    "observationPeriod,provenance,TIME_PERIOD,OBS_VALUE,scalingFactor,facetId\r\n"
)
_CSV_ROW = (
    f"dataflow,DC:DF_OBS(1.0.0),I,{_STAT_VAR},country/KEN,USD,GrantEquivalent,"
    "NotApplicable,OECD_DAC2A,2015,1000,,facet1\r\n"
)

_FACET = Facet(
    facet_id="facet1",
    provenance_id="OECD_DAC2A",
    measurement_method="GrantEquivalent",
    unit="USD",
    obs_count=1,
    earliest_date="2015",
    latest_date="2015",
)

_SHAPE_ARCS = {
    _STAT_VAR: {
        "typeOf": ("StatisticalVariable",),
        "observationProperties": ("recipient",),
        "measuredProperty": ("amount",),
    },
}

_SCOPE = {
    "entities": {"recipient": ["country/KEN"]},
    "facets": {
        "provenance": {"ref": "OECD_DAC2A"},
        "measurementMethod": {"ref": "GrantEquivalent"},
        "unit": {"ref": "USD"},
    },
}

_BODY = {
    "schema_version": 1,
    "input": {"kind": "statvar_set", "statvars": [_STAT_VAR_REF], "scope": _SCOPE},
    "options": {"bundle": False},
}


def _sdmx_transport() -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text=_CSV_HEADER + _CSV_ROW,
            headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"},
        )

    return httpx.MockTransport(handler)


class _SlowStreamingTransport(httpx.BaseTransport):
    """Produces continuous chunks for absolute-deadline tests."""

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"},
            content=self._chunks(),
        )

    def _chunks(self) -> Iterator[bytes]:
        yield _CSV_HEADER.encode()
        while True:
            time.sleep(0.01)
            yield _CSV_ROW.encode()


def _coverage_service() -> FakeCoverageService:
    """One-facet coverage matching `_FACET` and the 2015 SDMX row."""
    index = build_coverage_index(
        [(_STAT_VAR, "facet1", ABSENT_ENTITY, "country/KEN", [2015])],
        role_names={_STAT_VAR: RoleNames(donor=None, recipient="recipient")},
        facet_metadata={
            "facet1": FacetMetadata(
                provenance_id="OECD_DAC2A", measurement_method="GrantEquivalent", unit="USD"
            )
        },
    )
    return FakeCoverageService(index)


def _client(
    *,
    graph,
    work_max_concurrency: int | None = 2,
    sdmx: SdmxClient | None = None,
    settings: DatasetsBuildSettings | None = None,
):
    store = FakeDatasetStore()
    return make_client(
        registry=LiveSpecRegistry(store=store),
        settings=settings,
        spec_reader=LiveSpecReader(store=store),
        graph=graph,
        sdmx=sdmx or SdmxClient(base_url=_BASE_URL, transport=_sdmx_transport()),
        artifact_store=FakeArtifactStore(),
        # The composed app starts snapshot and pin doors too, so inject their dependencies.
        snapshot_reader=FakeSnapshotReader(),
        reference_writer=FakeArtifactReferenceWriter(),
        work_max_concurrency=work_max_concurrency,
        # The meta door requires an operation store independently of these dependencies.
        operation_store=NullOperationStore(),
        coverage=_coverage_service(),
    )


def _default_graph() -> FakeMintGraphReader:
    return FakeMintGraphReader(
        arcs=_SHAPE_ARCS,
        facets={(_STAT_VAR, "country/KEN"): [_FACET]},
        labels={"OECD_DAC2A": "OECD DAC2a"},
    )


def test_timed_out_call_keeps_its_permit_held_until_it_actually_finishes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With one outside work seat, a timed-out call keeps its permit until its executor work
    finishes."""
    for var, value in _SETTINGS_ENV.items():
        monkeypatch.setenv(var, value)
    graph = BlockingFakeMintGraphReader(_default_graph())
    client = _client(
        graph=graph,
        work_max_concurrency=2,
        settings=DatasetsBuildSettings(mint_timeout_seconds=0.05),
    )

    # Keep both requests on the same portal loop while the worker thread is blocked.
    with client:
        first_response: list = []
        first_thread = threading.Thread(
            target=contextvars.copy_context().run,
            args=(lambda: first_response.append(client.post("/api/datasets", json=_BODY)),),
        )
        first_thread.start()
        assert graph.entered.wait(timeout=5.0), (
            "first request never reached the blocking graph read"
        )

        second_response = client.post("/api/datasets", json=_BODY)

        first_thread.join(timeout=5.0)
        assert first_response, "first request never returned"
        assert first_response[0].status_code == 504, first_response[0].text
        first_problem = first_response[0].json()
        assert first_problem["code"] == "timeout"
        assert first_problem["retryable"] is True

        assert second_response.status_code == 503, second_response.text
        assert second_response.headers["retry-after"] == "1"
        second_problem = second_response.json()
        assert second_problem["code"] == "service_unavailable"
        assert second_problem["retryable"] is True

        graph.release.set()


def test_permit_frees_once_the_background_call_finishes(monkeypatch: pytest.MonkeyPatch) -> None:
    """After the blocked executor call finishes, a later request can acquire its permit."""
    for var, value in _SETTINGS_ENV.items():
        monkeypatch.setenv(var, value)
    graph = BlockingFakeMintGraphReader(_default_graph())
    # The app holds this settings object itself (no concurrency keyword, so `make_client`
    # makes no copy), so restoring the timeout below reaches every later request.
    # Two threads seat one outside caller (`DatasetsBuildSettings.work_outside_seats`).
    settings = DatasetsBuildSettings(mint_timeout_seconds=0.05, work_max_concurrency=2)
    client = _client(graph=graph, work_max_concurrency=None, settings=settings)

    # Keep both requests on the same portal loop while the worker thread is blocked.
    with client:
        first_thread = threading.Thread(
            target=contextvars.copy_context().run,
            args=(lambda: client.post("/api/datasets", json=_BODY),),
        )
        first_thread.start()
        assert graph.entered.wait(timeout=5.0), (
            "first request never reached the blocking graph read"
        )

        timed_out = client.post("/api/datasets", json=_BODY)
        assert timed_out.status_code == 503, timed_out.text
        assert timed_out.headers["retry-after"] == "1"

        # Restore the normal timeout before polling after the blocked call releases.
        settings.mint_timeout_seconds = 30.0

        graph.release.set()
        first_thread.join(timeout=5.0)

        # The request thread returned at 504 before its worker finished.
        # Poll until the permit frees.
        deadline = time.monotonic() + 5.0
        while True:
            resp = client.post("/api/datasets", json=_BODY)
            if resp.status_code == 200 or time.monotonic() > deadline:
                break
            assert resp.status_code == 503, resp.text

        assert resp.status_code == 200, resp.text


def test_pool_of_one_handles_more_sequential_mints_than_its_own_size() -> None:
    """Two sequential mints both succeed with one outside work seat, showing each permit is
    released."""
    client = _client(
        graph=_default_graph(),
        work_max_concurrency=2,
        settings=DatasetsBuildSettings(mint_timeout_seconds=30),
    )

    for _ in range(2):
        resp = client.post("/api/datasets", json=_BODY)
        assert resp.status_code == 200, resp.text


def test_sdmx_deadline_finishes_worker_before_outer_timeout_releases_slot() -> None:
    door_timeout = 0.2
    sdmx_timeout = 10.0
    client = _client(
        graph=_default_graph(),
        work_max_concurrency=2,
        sdmx=SdmxClient(
            base_url=_BASE_URL,
            timeout=sdmx_timeout,
            transport=_SlowStreamingTransport(),
        ),
        settings=DatasetsBuildSettings(mint_timeout_seconds=door_timeout),
    )

    started = time.monotonic()
    first = client.post("/api/datasets", json=_BODY)
    first_elapsed = time.monotonic() - started

    assert first.status_code == 504, first.text
    assert first.json()["code"] == "timeout"
    # The bound distinguishes the 0.2 s door timeout from the 10 s SDMX timeout.
    assert first_elapsed < sdmx_timeout / 2

    # The SDMX deadline releases the permit before the next request, which also times out.
    second = client.post("/api/datasets", json=_BODY)
    assert second.status_code == 504, second.text


def test_request_after_lifespan_shutdown_gets_backpressure_not_a_bare_500(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A post-shutdown submit failure maps to retryable backpressure."""
    # The composed lifespan validates these settings even when mint dependencies are injected.
    monkeypatch.setenv("DATASETS_GRAPH_BASE_URL", "https://graph.example.org")
    monkeypatch.setenv("DATASETS_SDMX_BASE_URL", "https://sdmx.example.org")
    monkeypatch.setenv("DATASETS_ARTIFACT_BUCKET_WORKING", "working-bucket")
    monkeypatch.setenv("DATASETS_ARTIFACT_BUCKET_PINNED", "pinned-bucket")
    client = _client(graph=_default_graph(), work_max_concurrency=2)

    with client:
        pass  # stops the surface's lifespan, with nothing in flight

    resp = client.post("/api/datasets", json=_BODY)

    assert resp.status_code == 503, resp.text
    assert resp.headers["retry-after"] == "1"
    problem = resp.json()
    assert problem["code"] == "service_unavailable"
    assert problem["retryable"] is True


def test_broken_thread_pool_surfaces_as_internal_error_not_backpressure(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A broken executor returns a logged, non-retryable 500."""
    monkeypatch.setattr(class_executor, "ContextCarryingExecutor", BrokenSubmitExecutor)
    client = _client(graph=_default_graph(), work_max_concurrency=2)

    with caplog.at_level(logging.ERROR):
        resp = client.post("/api/datasets", json=_BODY)

    assert resp.status_code == 500, resp.text
    problem = resp.json()
    assert problem["code"] == "internal_error"
    assert problem["retryable"] is False
    assert "permanently broken" in caplog.text
