"""Definition-door concurrency tests cover admission, timeout permits, deadlines, shutdown,
and broken-pool handling on `GET /api/datasets/{id}`.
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
_RECIPIENT = "country/KEN"

# Mirrors `test_materialise_semaphore.py`'s own `_SETTINGS_ENV`: the four
# `DATASETS_*` settings `datasets_surface()`'s own composed `lifespan` reads
# unconditionally through `DatasetsSettings.from_env()`, needed by every
# test below that enters the client (`with client:`) to keep its concurrent
# thread's own request on the same shared portal loop.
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
    f"dataflow,DC:DF_OBS(1.0.0),I,{_STAT_VAR},{_RECIPIENT},USD,GrantEquivalent,"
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

_SCOPE = {
    "entities": {"recipient": [_RECIPIENT]},
    "facets": {
        "provenance": {"ref": "OECD_DAC2A"},
        "measurementMethod": {"ref": "GrantEquivalent"},
        "unit": {"ref": "USD"},
    },
}

_MINT_BODY = {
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


def _default_graph() -> FakeMintGraphReader:
    return FakeMintGraphReader(
        arcs={
            _STAT_VAR: {
                "typeOf": ("StatisticalVariable",),
                "observationProperties": ("recipient",),
                "measuredProperty": ("amount",),
            }
        },
        # Role-bearing candidates come from coverage, not these facets.
        facets={(_STAT_VAR, _RECIPIENT): [_FACET]},
        labels={"OECD_DAC2A": "OECD DAC2a"},
    )


def _coverage_service() -> FakeCoverageService:
    """A one-facet `CoverageIndex` for `_STAT_VAR`, shaped to reproduce
    `_FACET`: same facet_id/provenance/measurement_method/unit, and
    `n_obs`/`last_year` from the one 2015 row `_CSV_ROW` carries.
    """
    index = build_coverage_index(
        [(_STAT_VAR, "facet1", ABSENT_ENTITY, _RECIPIENT, [2015])],
        role_names={_STAT_VAR: RoleNames(donor=None, recipient="recipient")},
        facet_metadata={
            "facet1": FacetMetadata(
                provenance_id="OECD_DAC2A", measurement_method="GrantEquivalent", unit="USD"
            )
        },
    )
    return FakeCoverageService(index)


class _SlowStreamingTransport(httpx.BaseTransport):
    """Streams a row every 0.01 s so the worker deadline expires during a live SDMX read.

    The deadline guard compares `time.monotonic()` instants, so real time must pass.
    """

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


def _client(
    *,
    graph,
    store=None,
    work_max_concurrency: int | None = 2,
    sdmx: SdmxClient | None = None,
    settings: DatasetsBuildSettings | None = None,
):
    store = store if store is not None else FakeDatasetStore()
    return make_client(
        registry=LiveSpecRegistry(store=store),
        settings=settings,
        spec_reader=LiveSpecReader(store=store),
        graph=graph,
        sdmx=sdmx or SdmxClient(base_url=_BASE_URL, transport=_sdmx_transport()),
        artifact_store=FakeArtifactStore(),
        # The composed lifespan starts snapshot and pin doors too.
        snapshot_reader=FakeSnapshotReader(),
        reference_writer=FakeArtifactReferenceWriter(),
        work_max_concurrency=work_max_concurrency,
        # The composed lifespan also requires the meta door's operation store.
        operation_store=NullOperationStore(),
        coverage=_coverage_service(),
    )


class _SlowAfterBlockGraphReader(BlockingFakeMintGraphReader):
    """A blocking reader whose `node_arc_values` also takes `read_seconds` once released."""

    read_seconds = 0.0

    def node_arc_values(self, dcid, *, properties):
        arcs = super().node_arc_values(dcid, properties=properties)
        time.sleep(self.read_seconds)
        return arcs


def _mint_one_spec(client) -> str:
    resp = client.post("/api/datasets", json=_MINT_BODY)
    assert resp.status_code == 200, resp.text
    return resp.json()["definition"]["spec_id"]


def test_over_admission_at_pool_size_one_refuses_definition_backpressure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A full one-worker pool refuses the second retrieval with backpressure."""
    for var, value in _SETTINGS_ENV.items():
        monkeypatch.setenv(var, value)
    graph = BlockingFakeMintGraphReader(_default_graph())
    graph.release.set()  # let the mint below (and its own node_arcs calls) through unblocked
    client = _client(graph=graph, work_max_concurrency=2)

    with client:
        spec_id = _mint_one_spec(client)
        graph.entered.clear()
        graph.release.clear()  # Block the retrieval's graph read.

        first_response: list = []
        first_thread = threading.Thread(
            target=contextvars.copy_context().run,
            args=(lambda: first_response.append(client.get(f"/api/datasets/{spec_id}")),),
        )
        first_thread.start()
        assert graph.entered.wait(timeout=5.0), (
            "first request never reached the blocking graph read"
        )

        second_response = client.get(f"/api/datasets/{spec_id}")

        assert second_response.status_code == 503, second_response.text
        assert second_response.headers["retry-after"] == "1"
        second_problem = second_response.json()
        assert second_problem["code"] == "service_unavailable"
        assert second_problem["retryable"] is True

        graph.release.set()
        first_thread.join(timeout=5.0)
        assert first_response, "first request never returned"
        assert first_response[0].status_code == 200, first_response[0].text


def test_timed_out_call_keeps_its_permit_held_until_it_actually_finishes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A timeout does not release the permit while the worker runs. The next request gets
    backpressure until that worker finishes."""
    for var, value in _SETTINGS_ENV.items():
        monkeypatch.setenv(var, value)
    graph = BlockingFakeMintGraphReader(_default_graph())
    graph.release.set()
    client = _client(
        graph=graph,
        work_max_concurrency=2,
        settings=DatasetsBuildSettings(definition_timeout_seconds=0.05),
    )

    # The client context keeps both requests on one portal loop.
    with client:
        spec_id = _mint_one_spec(client)
        graph.entered.clear()
        graph.release.clear()

        first_response: list = []
        first_thread = threading.Thread(
            target=contextvars.copy_context().run,
            args=(lambda: first_response.append(client.get(f"/api/datasets/{spec_id}")),),
        )
        first_thread.start()
        assert graph.entered.wait(timeout=5.0), (
            "first request never reached the blocking graph read"
        )

        second_response = client.get(f"/api/datasets/{spec_id}")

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
    """Same timed-out-then-still-running setup, but this time the blocked
    call is released and allowed to finish: a request arriving afterward
    succeeds, proving the permit frees on the executor call's own
    completion.
    """
    for var, value in _SETTINGS_ENV.items():
        monkeypatch.setenv(var, value)
    graph = _SlowAfterBlockGraphReader(_default_graph())
    graph.release.set()
    # The door reads this value per request from the settings object it was built with.
    # `make_app` copies the settings when given a pool size, so the size is set here and the
    # test changes the timeout on the object the door holds.
    # Two threads seat one outside caller (`DatasetsBuildSettings.work_outside_seats`).
    settings = DatasetsBuildSettings(definition_timeout_seconds=0.05, work_max_concurrency=2)
    client = _client(graph=graph, work_max_concurrency=None, settings=settings)

    # The client context keeps both requests on one portal loop.
    with client:
        spec_id = _mint_one_spec(client)
        graph.entered.clear()
        graph.release.clear()

        first_thread = threading.Thread(
            target=contextvars.copy_context().run,
            args=(lambda: client.get(f"/api/datasets/{spec_id}"),),
        )
        first_thread.start()
        assert graph.entered.wait(timeout=5.0), (
            "first request never reached the blocking graph read"
        )

        timed_out = client.get(f"/api/datasets/{spec_id}")
        assert timed_out.status_code == 503, timed_out.text
        assert timed_out.headers["retry-after"] == "1"

        # Restore the normal timeout before polling an unblocked request, whose graph reads
        # outlast the short timeout, so only a request under the restored one answers 200.
        settings.definition_timeout_seconds = 30.0
        graph.read_seconds = 0.1

        graph.release.set()
        first_thread.join(timeout=5.0)

        # `join` waits for the response, not the worker that holds the permit.
        deadline = time.monotonic() + 5.0
        while True:
            resp = client.get(f"/api/datasets/{spec_id}")
            if resp.status_code == 200 or time.monotonic() > deadline:
                break
            assert resp.status_code == 503, resp.text

        assert resp.status_code == 200, resp.text


@pytest.mark.parametrize("suffix", ["", "/options"])
def test_sdmx_deadline_finishes_definition_worker_before_outer_timeout(suffix: str) -> None:
    store = FakeDatasetStore()
    graph = _default_graph()
    spec_id = _mint_one_spec(_client(graph=graph, store=store))
    client = _client(
        graph=graph,
        store=store,
        work_max_concurrency=2,
        sdmx=SdmxClient(
            base_url=_BASE_URL,
            timeout=10,
            transport=_SlowStreamingTransport(),
        ),
        settings=DatasetsBuildSettings(definition_timeout_seconds=0.2),
    )

    started = time.monotonic()
    first = client.get(f"/api/datasets/{spec_id}{suffix}")
    first_elapsed = time.monotonic() - started

    assert first.status_code == 504, first.text
    assert first.json()["code"] == "timeout"
    # The stream never ends, so a request that waited on the read would not answer. The bound
    # leaves room for a loaded CI runner, where the 0.2 s timeout answers in up to 1.34 s.
    assert first_elapsed < 5.0

    # The SDMX deadline releases the sole permit before the next request: a held permit
    # answers 503.
    second = client.get(f"/api/datasets/{spec_id}{suffix}")
    assert second.status_code == 504, second.text


def test_request_after_lifespan_shutdown_gets_backpressure_not_a_bare_500(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Once the surface's lifespan has exited, `executor.submit` raises a
    bare post-shutdown `RuntimeError` that no classifier arm recognizes on
    its own. Without `_run_retrieval`'s own translation, that reaches the
    platform's catch-all as a non-retryable 500. During a graceful drain
    the honest word is the same retryable backpressure a full pool gives.
    """
    monkeypatch.setenv("DATASETS_GRAPH_BASE_URL", "https://graph.example.org")
    monkeypatch.setenv("DATASETS_SDMX_BASE_URL", "https://sdmx.example.org")
    monkeypatch.setenv("DATASETS_ARTIFACT_BUCKET_WORKING", "working-bucket")
    monkeypatch.setenv("DATASETS_ARTIFACT_BUCKET_PINNED", "pinned-bucket")
    client = _client(graph=_default_graph(), work_max_concurrency=2)

    with client:
        pass  # stops the surface's lifespan, with nothing in flight

    resp = client.get("/api/datasets/spec_never_minted")

    assert resp.status_code == 503, resp.text
    assert resp.headers["retry-after"] == "1"
    problem = resp.json()
    assert problem["code"] == "service_unavailable"
    assert problem["retryable"] is True


def test_broken_thread_pool_surfaces_as_internal_error_not_backpressure(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A permanently broken pool maps to the platform's non-retryable 500 and logs the failure."""
    store = FakeDatasetStore()
    graph = _default_graph()
    spec_id = _mint_one_spec(_client(graph=graph, store=store, work_max_concurrency=2))

    monkeypatch.setattr(class_executor, "ContextCarryingExecutor", BrokenSubmitExecutor)
    client = _client(graph=graph, store=store, work_max_concurrency=2)

    with caplog.at_level(logging.ERROR):
        resp = client.get(f"/api/datasets/{spec_id}")

    assert resp.status_code == 500, resp.text
    problem = resp.json()
    assert problem["code"] == "internal_error"
    assert problem["retryable"] is False
    assert "permanently broken" in caplog.text


def test_concurrent_posts_of_one_unregistered_definition_register_it_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two options calls posting the same unregistered definition at once both answer with one
    content version, and the registry holds the one row both registrations wrote."""
    for var, value in _SETTINGS_ENV.items():
        monkeypatch.setenv(var, value)
    graph = _default_graph()
    definition = _client(graph=graph).post("/api/datasets", json=_MINT_BODY).json()["definition"]
    spec_id = definition["spec_id"]
    store = FakeDatasetStore()
    # Four work threads seat two outside callers (`DatasetsBuildSettings.work_outside_seats`).
    client = _client(graph=graph, store=store, work_max_concurrency=4)
    barrier = threading.Barrier(2)
    responses: list[httpx.Response] = []

    def _post() -> None:
        barrier.wait(timeout=5.0)
        responses.append(
            client.post(f"/api/datasets/{spec_id}/options", json={"definition": definition})
        )

    with client:
        threads = [
            threading.Thread(target=contextvars.copy_context().run, args=(_post,)) for _ in range(2)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10.0)

    assert [response.status_code for response in responses] == [200, 200], [
        response.text for response in responses
    ]
    assert len({response.json()["content_version"] for response in responses}) == 1
    assert set(store.state.spec_registry) == {spec_id}
