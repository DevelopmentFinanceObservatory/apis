"""Rollback coverage for the version 1 Dataset and Presentation doors."""

from __future__ import annotations

import contextvars
import dataclasses
import itertools
import os
import threading
import time
from collections.abc import Callable
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from unittest import mock

import httpx
import pytest
from fastapi.testclient import TestClient

from dfo_apis.datasets.doors.surface import datasets_surface
from dfo_apis.datasets.execution import deps as deps_module
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.serving.operations.store import NullOperationStore
from dfo_apis.datasets.serving.operations.task_client import NullTaskClient
from dfo_apis.datasets.serving.reads import serve as serve_module
from dfo_apis.datasets.wire.records.versions import NullHeadWriter, SubjectHead
from dfo_apis.stores.artifacts.store import StoredArtifact, Tier
from dfo_apis.stores.specs.reader import LiveSpecReader
from dfo_apis.stores.specs.registry import LiveSpecRegistry
from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from dfo_data_tools.materialise.vocabulary.trace import RecordedFamily
from dfo_data_tools.platform.web.app import create_app
from dfo_data_tools.release.serving.service import ReleaseService
from tests.apis.datasets._app_factories import (
    ledger_sized,
    offline_allowances,
    offline_recipe_stores,
)
from tests.apis.datasets._artifact_doubles import FakeArtifactStore
from tests.apis.datasets._deps_doubles import settings_with
from tests.apis.datasets._graph_doubles import FakeMintGraphReader
from tests.apis.datasets._materialise_doubles import (
    _CSV_HEADER,
    _FACET,
    _STAT_VAR_A,
    _STAT_VAR_B,
    _CountedLedger,
    _coverage_index,
    _csv_row,
    _FrameTrackingLedger,
    _PermitLog,
    _scope,
    _SwapBeforePermit,
    _swapping_release,
)
from tests.apis.datasets._reference_doubles import FakeArtifactReferenceWriter
from tests.apis.datasets._snapshot_doubles import offline_version_pair
from tests.apis.datasets.support.fixtures import FakeDatasetStore
from tests.apis.datasets.test_materialise_semaphore import (
    _CHARGE,
    _ledger,
)
from tests.apis.search.support._fake_coverage import FakeCoverageService

_REF_A = f"dcid:{_STAT_VAR_A}"


_REF_B = f"dcid:{_STAT_VAR_B}"


_BASE_URL = "https://datacommons.one.org/core/api"


_SETTINGS_ENV = {
    "DATASETS_GRAPH_BASE_URL": "https://graph.example.org",
    "DATASETS_SDMX_BASE_URL": "https://sdmx.example.org",
    "DATASETS_ARTIFACT_BUCKET_WORKING": "working-bucket",
    "DATASETS_ARTIFACT_BUCKET_PINNED": "pinned-bucket",
}


_CSV_BY_STAT_VAR = {
    _STAT_VAR_A: _CSV_HEADER + _csv_row(stat_var=_STAT_VAR_A),
    _STAT_VAR_B: _CSV_HEADER + _csv_row(stat_var=_STAT_VAR_B),
}


class _OverlapTrackingTransport:
    """Records concurrent SDMX requests and blocks on an event to make overlap deterministic."""

    def __init__(self, *, release: threading.Event | None = None) -> None:
        self._release = release
        self._lock = threading.Lock()
        self._current = 0
        self.max_concurrent = 0
        self.requests: list[httpx.Request] = []
        self.first_entered = threading.Event()
        self.reached_two = threading.Event()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        with self._lock:
            self.requests.append(request)
            self._current += 1
            self.max_concurrent = max(self.max_concurrent, self._current)
            if self._current >= 2:
                self.reached_two.set()
        self.first_entered.set()
        try:
            if self._release is not None:
                assert self._release.wait(timeout=5), "the test never released the transport"
            variable_param = request.url.params.get("c[variableMeasured]", "")
            body = next(csv for ref, csv in _CSV_BY_STAT_VAR.items() if ref in variable_param)
            return httpx.Response(
                200,
                text=body,
                headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"},
            )
        finally:
            with self._lock:
                self._current -= 1


def _default_graph() -> FakeMintGraphReader:
    return FakeMintGraphReader(
        arcs={
            _STAT_VAR_A: {
                "typeOf": ("StatisticalVariable",),
                "observationProperties": ("recipient",),
                "measuredProperty": ("amount",),
            },
            _STAT_VAR_B: {
                "typeOf": ("StatisticalVariable",),
                "observationProperties": ("recipient",),
                "measuredProperty": ("amount",),
            },
        },
        facets={
            (_STAT_VAR_A, "country/KEN"): [_FACET],
            (_STAT_VAR_B, "country/KEN"): [_FACET],
        },
        labels={"OECD_DAC2A": "OECD DAC2a"},
    )


def _coverage_service() -> FakeCoverageService:
    """Coverage for both StatVars, matching `_FACET` and their 2015 rows."""
    return FakeCoverageService(_coverage_index())


@contextmanager
def _client(
    *,
    materialise_builds: int,
    transport: Callable[[httpx.Request], httpx.Response],
    store: FakeDatasetStore | None = None,
    graph: FakeMintGraphReader | None = None,
    head_writer=None,
    materialise_wait_seconds: float | None = None,
    artifact_store: FakeArtifactStore | None = None,
    coverage: object | None = None,
    timeout_seconds: float | None = None,
    release: ReleaseService | None = None,
):
    """Builds a client under `TestClient` lifespan with one portal for threaded requests.
    Every store is injected, so the lifespan opens no pool. `timeout_seconds` sets both the
    mint and the definition timeout. `release` is the graph release service each request
    binds from."""
    store = store if store is not None else FakeDatasetStore()
    graph = graph if graph is not None else _default_graph()
    sdmx = SdmxClient(base_url=_BASE_URL, transport=httpx.MockTransport(transport))
    surface = datasets_surface(
        settings=settings_with(
            DatasetsBuildSettings(),
            update={
                **ledger_sized(materialise_builds),
                "work_max_concurrency": 4,
                **(
                    {"materialise_wait_seconds": materialise_wait_seconds}
                    if materialise_wait_seconds is not None
                    else {}
                ),
                **(
                    {
                        "mint_timeout_seconds": timeout_seconds,
                        "definition_timeout_seconds": timeout_seconds,
                    }
                    if timeout_seconds is not None
                    else {}
                ),
            },
        ),
        registry=LiveSpecRegistry(store=store),
        spec_reader=LiveSpecReader(store=store),
        graph=graph,
        sdmx=sdmx,
        artifact_store=artifact_store if artifact_store is not None else FakeArtifactStore(),
        **offline_version_pair(version_writer=None, snapshot_reader=None),
        reference_writer=FakeArtifactReferenceWriter(),
        head_writer=head_writer if head_writer is not None else NullHeadWriter(),
        operation_store=NullOperationStore(),
        task_client=NullTaskClient(),
        coverage=coverage if coverage is not None else _coverage_service(),
        release=release,
        allowances=offline_allowances(),
        **offline_recipe_stores(),
    )
    with (
        mock.patch.dict(os.environ, _SETTINGS_ENV),
        TestClient(create_app([surface]), raise_server_exceptions=False) as client,
    ):
        yield client


def test_materialise_ledger_of_one_serialises_two_concurrent_mints():
    release = threading.Event()
    transport = _OverlapTrackingTransport(release=release)
    results: list[int] = []

    with _client(materialise_builds=1, transport=transport) as client:

        def _mint(statvar_ref: str) -> None:
            resp = client.post("/api/datasets", json=_scope(statvar=statvar_ref))
            results.append(resp.status_code)

        first = threading.Thread(target=contextvars.copy_context().run, args=(_mint, _REF_A))
        second = threading.Thread(target=contextvars.copy_context().run, args=(_mint, _REF_B))
        first.start()
        assert transport.first_entered.wait(timeout=5)
        second.start()
        # The second mint must stay out of the transport while the first holds the slot.
        assert len(transport.requests) == 1
        assert not transport.reached_two.wait(timeout=0.3)
        assert len(transport.requests) == 1

        release.set()
        for thread in (first, second):
            thread.join(timeout=10)
        assert not first.is_alive() and not second.is_alive()

    assert results == [200, 200]
    # Both mints finish without overlapping inside the transport.
    assert transport.max_concurrent == 1
    assert len(transport.requests) > 1


def test_materialise_ledger_of_two_lets_two_concurrent_mints_overlap():
    release = threading.Event()
    transport = _OverlapTrackingTransport(release=release)
    results: list[int] = []

    with _client(materialise_builds=2, transport=transport) as client:

        def _mint(statvar_ref: str) -> None:
            resp = client.post("/api/datasets", json=_scope(statvar=statvar_ref))
            results.append(resp.status_code)

        threads = [
            threading.Thread(target=contextvars.copy_context().run, args=(_mint, _REF_A)),
            threading.Thread(target=contextvars.copy_context().run, args=(_mint, _REF_B)),
        ]
        for thread in threads:
            thread.start()
        # Both slots let the requests reach the blocked transport together.
        assert transport.reached_two.wait(timeout=5)
        assert transport.max_concurrent == 2
        release.set()
        for thread in threads:
            thread.join(timeout=10)

    assert results == [200, 200]
    assert transport.max_concurrent == 2


def test_options_route_re_materialise_counts_against_the_semaphore():
    """Two options requests for distinct definitions share the semaphore.
    With `head_writer` unset, each request rematerialises.
    """
    store = FakeDatasetStore()
    mint_transport = _OverlapTrackingTransport()
    spec_ids: dict[str, str] = {}
    with _client(materialise_builds=4, transport=mint_transport, store=store) as mint_client:
        for ref in (_REF_A, _REF_B):
            resp = mint_client.post("/api/datasets", json=_scope(statvar=ref))
            assert resp.status_code == 200, resp.text
            spec_ids[ref] = resp.json()["definition"]["spec_id"]

    release = threading.Event()
    transport = _OverlapTrackingTransport(release=release)
    results: list[int] = []

    with _client(materialise_builds=1, transport=transport, store=store) as client:

        def _options(spec_id: str) -> None:
            resp = client.get(f"/api/datasets/{spec_id}/options")
            results.append(resp.status_code)

        first = threading.Thread(
            target=contextvars.copy_context().run, args=(_options, spec_ids[_REF_A])
        )
        second = threading.Thread(
            target=contextvars.copy_context().run, args=(_options, spec_ids[_REF_B])
        )
        first.start()
        assert transport.first_entered.wait(timeout=5)
        second.start()
        # The second options call must stay out of the transport while the first holds the slot.
        assert len(transport.requests) == 1
        assert not transport.reached_two.wait(timeout=0.3)
        assert len(transport.requests) == 1

        release.set()
        for thread in (first, second):
            thread.join(timeout=10)
        assert not first.is_alive() and not second.is_alive()

    assert results == [200, 200]
    assert transport.max_concurrent == 1
    assert len(transport.requests) > 1


class _FakeHeadStore:
    """In-memory head store with compare-and-set writes and direct timestamp aging.
    `advance_head` updates both timestamps. `confirm_head` updates `confirmed_at` only.
    """

    def __init__(self) -> None:
        self._heads: dict[str, SubjectHead] = {}
        self._runs = itertools.count(1)

    def read_head(self, subject_id: str) -> SubjectHead | None:
        return self._heads.get(subject_id)

    def advance_head(
        self,
        *,
        materialisation,
        family,
        basis,
        expected_materialisation_id: int | None,
        fence=None,
    ) -> SubjectHead | None:
        subject_id = materialisation.subject_id
        content_version = materialisation.content_version
        existing = self._heads.get(subject_id)
        stored_run = existing.materialisation_id if existing is not None else None
        if stored_run != expected_materialisation_id:
            return None
        now = datetime.now(UTC)
        written = SubjectHead(
            subject_id=subject_id,
            content_version=content_version,
            confirmed_at=now,
            materialised_at=now,
            materialisation_id=next(self._runs),
            dependencies=materialisation.dependencies,
            family=RecordedFamily(stated=family, confirmed_at=now, basis=basis),
        )
        self._heads[subject_id] = written
        return written

    def confirm_head(
        self, *, subject_id: str, content_version: str, family, basis
    ) -> SubjectHead | None:
        existing = self._heads.get(subject_id)
        if existing is None or existing.content_version != content_version:
            return None
        confirmed_at = datetime.now(UTC)
        written = SubjectHead(
            subject_id=existing.subject_id,
            content_version=existing.content_version,
            confirmed_at=confirmed_at,
            materialised_at=existing.materialised_at,
            materialisation_id=existing.materialisation_id,
            dependencies=existing.dependencies,
            family=RecordedFamily(stated=family, confirmed_at=confirmed_at, basis=basis),
        )
        self._heads[subject_id] = written
        return written

    def age_head(
        self, subject_id: str, *, age: timedelta, materialised_age: timedelta | None = None
    ) -> None:
        resolved_materialised_age = age if materialised_age is None else materialised_age
        existing = self._heads[subject_id]
        confirmed_at = datetime.now(UTC) - age
        self._heads[subject_id] = SubjectHead(
            subject_id=existing.subject_id,
            content_version=existing.content_version,
            confirmed_at=confirmed_at,
            materialised_at=datetime.now(UTC) - resolved_materialised_age,
            materialisation_id=existing.materialisation_id,
            dependencies=existing.dependencies,
            family=(
                dataclasses.replace(existing.family, confirmed_at=confirmed_at)
                if existing.family is not None
                else None
            ),
        )


_PAST_INTERVAL = timedelta(
    seconds=DatasetsBuildSettings().head_serve_stale_max_age_seconds
) + timedelta(days=1)


def test_stale_head_rebuild_waits_for_a_materialise_slot_and_times_out_as_503(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A GET of a head past the serve-stale ceiling returns retryable 503 after the 0.1 s wait bound
    while spec A holds the slot. Spec B fetches after release. Role-bearing probes read
    coverage.
    """
    graph = _default_graph()
    store = FakeDatasetStore()
    head_store = _FakeHeadStore()

    setup_transport = _OverlapTrackingTransport()
    with _client(
        materialise_builds=4,
        transport=setup_transport,
        store=store,
        graph=graph,
        head_writer=head_store,
    ) as setup_client:
        resp_b = setup_client.post("/api/datasets", json=_scope(statvar=_REF_B))
        assert resp_b.status_code == 200, resp_b.text
        spec_b = resp_b.json()["definition"]["spec_id"]
    head_store.age_head(spec_b, age=_PAST_INTERVAL)

    started = threading.Event()
    hold_a = threading.Event()
    # Role-bearing probes read coverage. This count tracks spec B's fetch while A holds the slot.
    fetch_calls_b = {"n": 0}

    def _slow_transport(request: httpx.Request) -> httpx.Response:
        # Only spec A's fetch parks and signals `started`.
        variable_param = request.url.params.get("c[variableMeasured]", "")
        body = next(csv for ref, csv in _CSV_BY_STAT_VAR.items() if ref in variable_param)
        if _STAT_VAR_A in variable_param:
            started.set()
            assert hold_a.wait(timeout=5), "the test never released spec A's fetch"
        elif _STAT_VAR_B in variable_param:
            fetch_calls_b["n"] += 1
        return httpx.Response(
            200,
            text=body,
            headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"},
        )

    results: dict[str, int] = {}

    with _client(
        materialise_builds=1,
        transport=_slow_transport,
        store=store,
        graph=graph,
        head_writer=head_store,
        materialise_wait_seconds=0.1,
    ) as client:

        def _mint_a() -> None:
            resp = client.post("/api/datasets", json=_scope(statvar=_REF_A))
            results["mint_a"] = resp.status_code

        mint_thread = threading.Thread(target=contextvars.copy_context().run, args=(_mint_a,))
        mint_thread.start()
        assert started.wait(timeout=5)
        # A's probe reads coverage. B's fetch must wait for release.
        fetch_calls_while_held = fetch_calls_b["n"]

        blocked = client.get(f"/api/datasets/{spec_b}")

        # Spec A holds the slot, so the 503 marks the wait bound expiring.
        assert not hold_a.is_set()
        assert blocked.status_code == 503, blocked.text
        body = blocked.json()
        assert body["code"] == "service_unavailable"
        assert body["retryable"] is True
        assert fetch_calls_b["n"] == fetch_calls_while_held

        hold_a.set()
        mint_thread.join(timeout=10)
        assert not mint_thread.is_alive()
        assert results["mint_a"] == 200

        third = client.get(f"/api/datasets/{spec_b}")
        assert third.status_code == 200, third.text
        assert fetch_calls_b["n"] == fetch_calls_while_held + 1


def test_materialise_wait_expires_returns_retryable_503_and_frees_the_pool_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The 0.1 s materialisation wait bound returns retryable 503 while spec A holds the slot.
    After release, a third GET for spec B succeeds, showing the pool thread and permit are free.
    """
    started = threading.Event()
    hold_a = threading.Event()

    def _slow_transport(request: httpx.Request) -> httpx.Response:
        # Route rows by variable. Only spec A's fetch blocks.
        # This lets spec B's later GET use its own row.
        variable_param = request.url.params.get("c[variableMeasured]", "")
        body = next(csv for ref, csv in _CSV_BY_STAT_VAR.items() if ref in variable_param)
        if _STAT_VAR_A in variable_param:
            started.set()
            assert hold_a.wait(timeout=5), "the test never released spec A's fetch"
        return httpx.Response(
            200,
            text=body,
            headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"},
        )

    store = FakeDatasetStore()
    setup_transport = _OverlapTrackingTransport()
    with _client(materialise_builds=4, transport=setup_transport, store=store) as setup_client:
        resp_b = setup_client.post("/api/datasets", json=_scope(statvar=_REF_B))
        assert resp_b.status_code == 200, resp_b.text
        spec_b = resp_b.json()["definition"]["spec_id"]

    results: dict[str, int] = {}

    with _client(
        materialise_builds=1,
        transport=_slow_transport,
        store=store,
        materialise_wait_seconds=0.1,
    ) as client:

        def _mint_a() -> None:
            resp = client.post("/api/datasets", json=_scope(statvar=_REF_A))
            results["mint_a"] = resp.status_code

        mint_thread = threading.Thread(target=contextvars.copy_context().run, args=(_mint_a,))
        mint_thread.start()
        assert started.wait(timeout=5)

        blocked = client.get(f"/api/datasets/{spec_b}")

        assert not hold_a.is_set()
        assert blocked.status_code == 503, blocked.text
        body = blocked.json()
        assert body["code"] == "service_unavailable"
        assert body["retryable"] is True

        # The 503 frees the definition thread while spec A holds the slot.
        hold_a.set()
        mint_thread.join(timeout=10)
        assert not mint_thread.is_alive()
        assert results["mint_a"] == 200

        third = client.get(f"/api/datasets/{spec_b}")
        assert third.status_code == 200, third.text


def test_mint_facet_probe_waits_for_a_materialise_slot_and_times_out_as_503(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A mint probe returns retryable 503 at the 0.1 s wait bound while spec A holds the slot.
    Spec B succeeds after release. Both role-bearing probes read coverage.
    """
    graph = _default_graph()
    store = FakeDatasetStore()

    started = threading.Event()
    hold_a = threading.Event()
    # Role-bearing probes read coverage. This counter tracks spec B's fetch while the slot is held.
    fetch_calls_b = {"n": 0}

    def _slow_transport(request: httpx.Request) -> httpx.Response:
        # Only spec A's fetch parks and signals `started`.
        variable_param = request.url.params.get("c[variableMeasured]", "")
        body = next(csv for ref, csv in _CSV_BY_STAT_VAR.items() if ref in variable_param)
        if _STAT_VAR_A in variable_param:
            started.set()
            assert hold_a.wait(timeout=5), "the test never released spec A's fetch"
        elif _STAT_VAR_B in variable_param:
            fetch_calls_b["n"] += 1
        return httpx.Response(
            200,
            text=body,
            headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"},
        )

    results: dict[str, int] = {}

    with _client(
        materialise_builds=1,
        transport=_slow_transport,
        store=store,
        graph=graph,
        materialise_wait_seconds=0.1,
    ) as client:

        def _mint_a() -> None:
            resp = client.post("/api/datasets", json=_scope(statvar=_REF_A))
            results["mint_a"] = resp.status_code

        mint_thread = threading.Thread(target=contextvars.copy_context().run, args=(_mint_a,))
        mint_thread.start()
        assert started.wait(timeout=5)
        # A's fetch holds the slot. Its probe reads coverage, so B's fetch must wait.
        fetch_calls_while_held = fetch_calls_b["n"]

        blocked = client.post("/api/datasets", json=_scope(statvar=_REF_B))

        # Spec A holds the slot, so the 503 marks the wait bound expiring.
        assert not hold_a.is_set()
        assert blocked.status_code == 503, blocked.text
        body = blocked.json()
        assert body["code"] == "service_unavailable"
        assert body["retryable"] is True
        assert fetch_calls_b["n"] == fetch_calls_while_held

        hold_a.set()
        mint_thread.join(timeout=10)
        assert not mint_thread.is_alive()
        assert results["mint_a"] == 200

        third = client.post("/api/datasets", json=_scope(statvar=_REF_B))
        assert third.status_code == 200, third.text
        assert fetch_calls_b["n"] == fetch_calls_while_held + 1


def test_posted_definition_options_wait_for_the_slot_a_mint_holds_and_refuse_retryably() -> None:
    """B's definition is posted to the options route of a deployment that never registered it.
    While A's mint holds the only slot, the call fetches nothing and returns the retryable 503
    `MintBackpressure` maps to after the 0.1 s wait bound. After release, it answers. The slot
    refusal comes after the call registered B, so B's registry row stays, as a mint's does."""
    with _client(materialise_builds=1, transport=_OverlapTrackingTransport()) as minting:
        minted_b = minting.post("/api/datasets", json=_scope(statvar=_REF_B))
        assert minted_b.status_code == 200, minted_b.text
    definition_b = minted_b.json()["definition"]
    options_b = f"/api/datasets/{definition_b['spec_id']}/options"

    started = threading.Event()
    hold_a = threading.Event()
    fetch_calls_b = {"n": 0}

    def _slow_transport(request: httpx.Request) -> httpx.Response:
        variable_param = request.url.params.get("c[variableMeasured]", "")
        body = next(csv for ref, csv in _CSV_BY_STAT_VAR.items() if ref in variable_param)
        if _STAT_VAR_A in variable_param:
            started.set()
            assert hold_a.wait(timeout=5), "the test never released spec A's fetch"
        elif _STAT_VAR_B in variable_param:
            fetch_calls_b["n"] += 1
        return httpx.Response(
            200,
            text=body,
            headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"},
        )

    store = FakeDatasetStore()
    results: dict[str, int] = {}

    with _client(
        materialise_builds=1,
        transport=_slow_transport,
        store=store,
        materialise_wait_seconds=0.1,
    ) as client:

        def _mint_a() -> None:
            resp = client.post("/api/datasets", json=_scope(statvar=_REF_A))
            results["mint_a"] = resp.status_code

        mint_thread = threading.Thread(target=contextvars.copy_context().run, args=(_mint_a,))
        mint_thread.start()
        assert started.wait(timeout=5)

        blocked_options = client.post(options_b, json={"definition": definition_b})

        assert not hold_a.is_set()
        assert blocked_options.status_code == 503, blocked_options.text
        assert blocked_options.json()["code"] == "service_unavailable"
        assert blocked_options.json()["retryable"] is True
        assert fetch_calls_b["n"] == 0

        hold_a.set()
        mint_thread.join(timeout=10)
        assert not mint_thread.is_alive()
        assert results["mint_a"] == 200
        registered = set(store.state.spec_registry)
        assert definition_b["spec_id"] in registered

        answered = client.post(options_b, json={"definition": definition_b})
        assert answered.status_code == 200, answered.text
        assert fetch_calls_b["n"] == 1
        assert set(store.state.spec_registry) == registered


class _LoggedArtifactStore(FakeArtifactStore):
    def __init__(self, log: _PermitLog) -> None:
        super().__init__()
        self._log = log

    def put(self, data: bytes, *, tier: Tier) -> StoredArtifact:
        self._log.record("write")
        return super().put(data, tier=tier)


def _count_permits(monkeypatch: pytest.MonkeyPatch, log: _PermitLog) -> None:
    """Build the surface's ledger as a `_CountedLedger` over `log`, sized as the settings say."""
    monkeypatch.setattr(
        deps_module,
        "build_ledger",
        lambda settings: _ledger(
            settings.materialise_budget_bytes // _CHARGE, _CountedLedger, log=log
        ),
    )


def _logged_transport(log: _PermitLog, *, release: threading.Event | None = None):
    entered = threading.Event()

    def transport(request: httpx.Request) -> httpx.Response:
        log.record("sdmx")
        entered.set()
        if release is not None:
            assert release.wait(timeout=5), "the test never released the transport"
        variable_param = request.url.params.get("c[variableMeasured]", "")
        body = next(csv for ref, csv in _CSV_BY_STAT_VAR.items() if ref in variable_param)
        return httpx.Response(
            200,
            text=body,
            headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"},
        )

    return transport, entered


def test_a_mint_holds_one_permit_for_its_build_and_one_for_its_render(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A mint holds one materialise permit across its build: taken before its first SDMX
    request and released only after its canonical frame and statistics are written. Its
    requested rendering renders from the stored frame under a permit of its own, taken after
    the build's is released."""
    log = _PermitLog()
    _count_permits(monkeypatch, log)
    transport, _ = _logged_transport(log)
    with _client(
        materialise_builds=2,
        transport=transport,
        artifact_store=_LoggedArtifactStore(log),
    ) as client:
        resp = client.post("/api/datasets", json=_scope(statvar=_REF_A))

    assert resp.status_code == 200, resp.text
    kinds = log.kinds()
    assert kinds.count("acquire") == kinds.count("release") == 2
    built = kinds.index("release")
    rendering = kinds.index("acquire", built)
    assert kinds.index("acquire") < kinds.index("sdmx")
    assert kinds[:built].count("write") == 2
    assert "sdmx" not in kinds[built:]
    assert kinds[rendering:].count("write") == 1
    assert log.held_at("sdmx") == log.held_at("write") == {1}


@pytest.mark.parametrize("route", ["mint", "get"])
def test_a_materialisation_past_its_deadline_refuses_timeout_at_the_timeout(route: str) -> None:
    """A mint or GET whose SDMX read outlasts the 1 s timeout answers the retryable `timeout`
    refusal at the timeout, with no wait added past it. The transport stays blocked for up to
    4 s, so an answer later than 3 s means the door waited past its timeout."""
    store = FakeDatasetStore()
    spec_id = ""
    if route == "get":
        with _client(
            materialise_builds=1, transport=_OverlapTrackingTransport(), store=store
        ) as minting:
            minted = minting.post("/api/datasets", json=_scope(statvar=_REF_A))
            assert minted.status_code == 200, minted.text
            spec_id = minted.json()["definition"]["spec_id"]
    release = threading.Event()

    def stalled(request: httpx.Request) -> httpx.Response:
        release.wait(timeout=4)
        variable_param = request.url.params.get("c[variableMeasured]", "")
        body = next(csv for ref, csv in _CSV_BY_STAT_VAR.items() if ref in variable_param)
        return httpx.Response(
            200,
            text=body,
            headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"},
        )

    with _client(
        materialise_builds=1,
        transport=stalled,
        store=store,
        timeout_seconds=1.0,
    ) as client:
        started = time.monotonic()
        if route == "mint":
            resp = client.post("/api/datasets", json=_scope(statvar=_REF_A))
        else:
            resp = client.get(f"/api/datasets/{spec_id}")
        elapsed = time.monotonic() - started
        release.set()

    assert resp.status_code == 504, resp.text
    assert resp.json()["code"] == "timeout"
    assert resp.json()["retryable"] is True
    assert elapsed < 3.0


def test_a_mint_bound_to_a_swapped_out_release_refuses_backpressure_without_a_permit(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """The mint bound the first release at entry, and the service swapped to the second
    before the mint's permit. The mint resolved its members from the first release's code
    index, so it cannot start again on the second: it answers the retryable backpressure
    refusal having taken no permit and fetched nothing. The next mint binds the second
    release and is served."""
    log = _PermitLog()
    permit = _ledger(1, _SwapBeforePermit, log=log)
    monkeypatch.setattr(deps_module, "build_ledger", lambda _settings: permit)
    release, swap = _swapping_release(monkeypatch, tmp_path)
    transport, _ = _logged_transport(log)
    with _client(materialise_builds=1, transport=transport, release=release) as client:
        permit.before_acquire = swap
        refused = client.post("/api/datasets", json=_scope(statvar=_REF_A))
        refused_kinds = log.kinds()
        served = client.post("/api/datasets", json=_scope(statvar=_REF_A))

    assert refused.status_code == 503, refused.text
    assert refused.json()["code"] == "service_unavailable"
    assert refused.json()["retryable"] is True
    assert refused_kinds == ["swap"]
    assert served.status_code == 200, served.text
    assert "acquire" in log.kinds()


@pytest.mark.parametrize("route", ["mint", "options"])
def test_a_materialisation_frees_its_frame_before_its_permit_is_released(
    route: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A mint, and a definition posted to the options route of a deployment that never
    registered it, each materialise a frame under one permit. When the request gives the
    permit back, nothing references the materialisation that holds the frame, nor when the mint
    gives back the permit its rendering took after it."""
    with _client(materialise_builds=1, transport=_OverlapTrackingTransport()) as minting:
        minted = minting.post("/api/datasets", json=_scope(statvar=_REF_B))
        assert minted.status_code == 200, minted.text
    definition = minted.json()["definition"]
    permits = _ledger(1, _FrameTrackingLedger)
    monkeypatch.setattr(deps_module, "build_ledger", lambda _settings: permits)
    real_materialise = serve_module.materialise_group

    def watched_materialise(*args, **kwargs):
        result = real_materialise(*args, **kwargs)
        permits.watch(result)
        return result

    monkeypatch.setattr(serve_module, "materialise_group", watched_materialise)
    with _client(materialise_builds=1, transport=_OverlapTrackingTransport()) as client:
        if route == "mint":
            resp = client.post("/api/datasets", json=_scope(statvar=_REF_B))
        else:
            resp = client.post(
                f"/api/datasets/{definition['spec_id']}/options", json={"definition": definition}
            )

    assert resp.status_code == 200, resp.text
    assert len(permits.read) == 1
    assert permits.freed_at_release == ([True, True] if route == "mint" else [True])
