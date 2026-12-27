"""Rollback coverage for the version 1 Dataset and Presentation doors."""

from __future__ import annotations

import contextvars
import threading
import time

import httpx
import pytest

from dfo_apis.datasets.admission.ledger import (
    CallerClass,
    caller_class,
)
from dfo_apis.datasets.execution.deps import DepsCell
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.serving.operations.store import NullOperationStore
from dfo_apis.datasets.versions.storage.head_store import LiveHeadStore
from dfo_apis.stores.specs.reader import LiveSpecReader
from dfo_apis.stores.specs.registry import LiveSpecRegistry
from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from dfo_data_tools.indexes.series_coverage.schema import ABSENT_ENTITY, FacetMetadata, RoleNames
from tests.apis.datasets._app_factories import make_client
from tests.apis.datasets._artifact_doubles import FakeArtifactStore
from tests.apis.datasets._graph_doubles import FakeMintGraphReader
from tests.apis.datasets._materialise_doubles import _CSV_HEADER, _FACET, _csv_row, _scope
from tests.apis.datasets._reference_doubles import FakeArtifactReferenceWriter
from tests.apis.datasets._snapshot_doubles import FakeSnapshotReader
from tests.apis.datasets._version_record_store import FakeVersionRecordDatasetStore
from tests.apis.datasets.admission.test_ledger import (
    _BACKGROUND,
    _OUTSIDE,
    _STUDIO,
    _within,
)
from tests.apis.datasets.support.fixtures import FakeDatasetStore
from tests.apis.search.support._fake_coverage import FakeCoverageService, build_coverage_index

_MINTS = 6


_STAT_VARS = [f"LedgerGrant{letter}" for letter in "ABCDEFG"[: _MINTS + 1]]


_BASE_URL = "https://datacommons.one.org/core/api"


_PRINCIPAL = "website-secret"


_STUDIO_HEADERS = {
    "x-dfo-caller-principal": _PRINCIPAL,
    "x-dfo-caller": "conversation:" + "ab" * 16,
}


class _HeldBuilds:
    """An SDMX transport that holds every build in its fetch until released, recording the
    caller class each fetch runs as."""

    def __init__(self) -> None:
        self.release = threading.Event()
        self.lock = threading.Lock()
        self.entered: list[CallerClass] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        with self.lock:
            self.entered.append(caller_class())
        assert self.release.wait(timeout=10), "the test never released the builds"
        variable_param = request.url.params.get("c[variableMeasured]", "")
        stat_var = next(sv for sv in _STAT_VARS if sv in variable_param)
        return httpx.Response(
            200,
            text=_CSV_HEADER + _csv_row(stat_var=stat_var),
            headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"},
        )

    def classes(self) -> list[CallerClass]:
        with self.lock:
            return list(self.entered)


def _graph() -> FakeMintGraphReader:
    arcs = {
        "typeOf": ("StatisticalVariable",),
        "observationProperties": ("recipient",),
        "measuredProperty": ("amount",),
    }
    return FakeMintGraphReader(
        arcs=dict.fromkeys(_STAT_VARS, arcs),
        facets={(sv, "country/KEN"): [_FACET] for sv in _STAT_VARS},
        labels={"OECD_DAC2A": "OECD DAC2a"},
    )


def _coverage() -> FakeCoverageService:
    return FakeCoverageService(
        build_coverage_index(
            [(sv, "facet1", ABSENT_ENTITY, "country/KEN", [2015]) for sv in _STAT_VARS],
            role_names={sv: RoleNames(donor=None, recipient="recipient") for sv in _STAT_VARS},
            facet_metadata={
                "facet1": FacetMetadata(
                    provenance_id="OECD_DAC2A", measurement_method="GrantEquivalent", unit="USD"
                )
            },
        )
    )


def test_a_studio_mint_builds_at_once_beside_six_outside_mints_on_default_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On default settings six outside mints arrive at once: four take the outside seats, two
    are refused 503, two of the seated build and two wait for ledger bytes. A Studio mint then
    takes a seat Studio keeps and the build Studio keeps, and builds while the outside builds
    still hold theirs."""
    monkeypatch.setenv("DFO_CALLER_PRINCIPAL", _PRINCIPAL)
    settings = DatasetsBuildSettings.from_env()
    assert (settings.work_max_concurrency, settings.work_outside_seats) == (6, 4)
    assert settings.materialise_budget_bytes == 3 * settings.materialise_build_charge_bytes
    assert settings.materialise_studio_reserve_bytes == settings.materialise_build_charge_bytes
    builds = _HeldBuilds()
    store = FakeDatasetStore()
    client = make_client(
        registry=LiveSpecRegistry(store=store),
        spec_reader=LiveSpecReader(store=store),
        graph=_graph(),
        sdmx=SdmxClient(base_url=_BASE_URL, transport=httpx.MockTransport(builds)),
        artifact_store=FakeArtifactStore(),
        snapshot_reader=FakeSnapshotReader(),
        reference_writer=FakeArtifactReferenceWriter(),
        operation_store=NullOperationStore(),
        coverage=_coverage(),
        settings=settings,
    )
    statuses: dict[str, int] = {}

    def mint(stat_var: str, headers: dict[str, str] | None) -> threading.Thread:
        def post() -> None:
            response = client.post(
                "/api/datasets", json=_scope(statvar=f"dcid:{stat_var}"), headers=headers
            )
            statuses[stat_var] = response.status_code

        thread = threading.Thread(target=contextvars.copy_context().run, args=(post,))
        thread.start()
        return thread

    try:
        outside = [mint(sv, None) for sv in _STAT_VARS[:_MINTS]]
        assert _within(lambda: sorted(statuses.values()) == [503, 503], seconds=10), statuses
        assert _within(lambda: len(builds.classes()) == 2, seconds=10)
        time.sleep(0.2)
        assert builds.classes() == [_OUTSIDE, _OUTSIDE], "an outside mint built past the cap"

        studio = mint(_STAT_VARS[_MINTS], _STUDIO_HEADERS)
        assert _within(lambda: len(builds.classes()) == 3, seconds=10)
        assert builds.classes()[-1] is _STUDIO
    finally:
        builds.release.set()
        for thread in [*outside, studio]:
            thread.join(timeout=20)
        client.__exit__(None, None, None)

    assert sorted(statuses.values()) == [200] * 5 + [503] * 2, statuses
    assert statuses[_STAT_VARS[_MINTS]] == 200
    assert builds.classes().count(_OUTSIDE) == 4


def test_a_studio_mint_joining_a_queued_outside_rebuild_moves_it_to_the_studio_reserve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On default settings six outside mints arrive one after another: two build, two wait for
    ledger bytes and two are refused 503. A Studio mint of the scope the first waiting mint
    rebuilds joins that rebuild, which then reserves from the Studio class: it builds while the
    two outside builds still hold theirs, and the Studio mint answers once it ends."""
    monkeypatch.setenv("DFO_CALLER_PRINCIPAL", _PRINCIPAL)
    settings = DatasetsBuildSettings.from_env()
    builds = _HeldBuilds()
    store = FakeDatasetStore()
    cell = DepsCell()
    client = make_client(
        registry=LiveSpecRegistry(store=store),
        spec_reader=LiveSpecReader(store=store),
        graph=_graph(),
        sdmx=SdmxClient(base_url=_BASE_URL, transport=httpx.MockTransport(builds)),
        artifact_store=FakeArtifactStore(),
        snapshot_reader=FakeSnapshotReader(),
        reference_writer=FakeArtifactReferenceWriter(),
        operation_store=NullOperationStore(),
        coverage=_coverage(),
        settings=settings,
        deps_cell=cell,
    )
    ledger = cell.get().materialise_ledger
    statuses: dict[str, int] = {}
    threads: list[threading.Thread] = []

    def mint(key: str, stat_var: str, headers: dict[str, str] | None) -> None:
        def post() -> None:
            response = client.post(
                "/api/datasets", json=_scope(statvar=f"dcid:{stat_var}"), headers=headers
            )
            statuses[key] = response.status_code

        thread = threading.Thread(target=contextvars.copy_context().run, args=(post,))
        thread.start()
        threads.append(thread)

    try:
        for position, stat_var in enumerate(_STAT_VARS[:2]):
            mint(stat_var, stat_var, None)
            assert _within(lambda n=position + 1: len(builds.classes()) == n, seconds=10)
        for position, stat_var in enumerate(_STAT_VARS[2:4]):
            mint(stat_var, stat_var, None)
            assert _within(lambda n=position + 1: ledger.queued() == n, seconds=10)
        for stat_var in _STAT_VARS[4:_MINTS]:
            mint(stat_var, stat_var, None)
        assert _within(lambda: sorted(statuses.values()) == [503, 503], seconds=10), statuses

        mint("studio", _STAT_VARS[2], _STUDIO_HEADERS)
        # Well inside the ten seconds the held builds wait before they fail.
        assert _within(lambda: len(builds.classes()) == 3, seconds=3), ledger.held_by_class()
        assert ledger.held_by_class() == {
            _STUDIO: settings.materialise_build_charge_bytes,
            _OUTSIDE: 2 * settings.materialise_build_charge_bytes,
            _BACKGROUND: 0,
        }
    finally:
        builds.release.set()
        for thread in threads:
            thread.join(timeout=20)
        client.__exit__(None, None, None)

    assert statuses == {
        **dict.fromkeys(_STAT_VARS[:4], 200),
        **dict.fromkeys(_STAT_VARS[4:_MINTS], 503),
        "studio": 200,
    }


def test_a_studio_mint_joining_an_outside_build_that_holds_its_bytes_shares_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An outside mint builds, holding outside bytes. A Studio mint of the same scope waits for
    that build under its own deadline and reserves nothing: the build keeps its outside
    charge, no second build starts, and both mints answer once it ends."""
    monkeypatch.setenv("DFO_CALLER_PRINCIPAL", _PRINCIPAL)
    settings = DatasetsBuildSettings.from_env()
    builds = _HeldBuilds()
    store = FakeDatasetStore()
    cell = DepsCell()
    client = make_client(
        registry=LiveSpecRegistry(store=store),
        spec_reader=LiveSpecReader(store=store),
        graph=_graph(),
        sdmx=SdmxClient(base_url=_BASE_URL, transport=httpx.MockTransport(builds)),
        artifact_store=FakeArtifactStore(),
        head_writer=LiveHeadStore(store=FakeVersionRecordDatasetStore()),
        snapshot_reader=FakeSnapshotReader(),
        reference_writer=FakeArtifactReferenceWriter(),
        operation_store=NullOperationStore(),
        coverage=_coverage(),
        settings=settings,
        deps_cell=cell,
    )
    ledger = cell.get().materialise_ledger
    statuses: dict[str, int] = {}
    threads: list[threading.Thread] = []

    def mint(key: str, headers: dict[str, str] | None) -> None:
        def post() -> None:
            response = client.post(
                "/api/datasets", json=_scope(statvar=f"dcid:{_STAT_VARS[0]}"), headers=headers
            )
            statuses[key] = response.status_code

        thread = threading.Thread(target=contextvars.copy_context().run, args=(post,))
        thread.start()
        threads.append(thread)

    try:
        mint("outside", None)
        assert _within(lambda: builds.classes() == [_OUTSIDE], seconds=10)
        mint("studio", _STUDIO_HEADERS)
        time.sleep(0.3)
        assert builds.classes() == [_OUTSIDE]
        assert statuses == {}
        assert ledger.queued() == 0
        assert ledger.held_by_class() == {
            _STUDIO: 0,
            _OUTSIDE: settings.materialise_build_charge_bytes,
            _BACKGROUND: 0,
        }
    finally:
        builds.release.set()
        for thread in threads:
            thread.join(timeout=20)
        client.__exit__(None, None, None)

    assert statuses == {"outside": 200, "studio": 200}
    assert builds.classes() == [_OUTSIDE]
