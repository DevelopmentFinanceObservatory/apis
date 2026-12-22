"""`GET /internal/refresh` drives the served release's and catalogue's rechecks."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import dfo_apis.app as service
from dfo_apis import serving_refresh
from dfo_apis.serving_refresh import install_serving_refresh
from dfo_data_tools.indexes.origin_catalogue.serving import service as catalogue_serving
from dfo_data_tools.indexes.origin_catalogue.serving.artifact import load_catalogue
from dfo_data_tools.indexes.origin_catalogue.serving.service import CatalogueService
from dfo_data_tools.release.serving import service as release_serving
from dfo_data_tools.release.serving.service import ReleaseService
from tests.apis.app.test_warm_before_ready import skills as skills
from tests.data_tools.indexes.origin_catalogue.support import publish_sample
from tests.data_tools.release.support import build_view_release

PATH = "/internal/refresh"


class _Service:
    """Records its calls in `log` and answers `refresh` from `finished`, then with `True`."""

    def __init__(self, name: str, log: list[str], *finished: bool | Exception) -> None:
        self._name, self._log, self._finished = name, log, list(finished)

    @contextmanager
    def hold_rechecks(self) -> Iterator[None]:
        self._log.append(f"hold {self._name}")
        yield
        self._log.append(f"free {self._name}")

    def refresh(self, *, timeout: float) -> bool:
        assert 0 <= timeout <= 50
        self._log.append(self._name)
        answer = self._finished.pop(0) if self._finished else True
        if isinstance(answer, Exception):
            raise answer
        return answer


@pytest.fixture
def nothing_served() -> Iterator[None]:
    with release_serving.singleton.isolated(), catalogue_serving.singleton.isolated():
        yield


@pytest.fixture
def client(nothing_served: None) -> Iterator[TestClient]:
    app = FastAPI()
    install_serving_refresh(app)
    with TestClient(app) as client:
        yield client


def _refreshes(client: TestClient, *, release, catalogue, log: list[str]) -> list[str]:
    log.clear()
    with (
        release_serving.singleton.poisoned_for_test(release),
        catalogue_serving.singleton.poisoned_for_test(catalogue),
    ):
        assert client.get(PATH).status_code == 200
    return log.copy()


@pytest.mark.parametrize("v2", [False, True], ids=["v1", "v2-classes"])
def test_the_api_app_answers_with_no_service_and_builds_none(skills, monkeypatch, v2) -> None:
    def build() -> None:
        pytest.fail("the route built a service")

    if v2:
        monkeypatch.setenv("DFO_V2_MOUNT_SERVICE", "true")
        monkeypatch.setenv("DFO_ADMISSION", "classes")
    app = service.create_app()
    assert PATH not in app.openapi()["paths"]
    if v2:
        assert PATH not in TestClient(app).get("/v2/openapi.json").json()["paths"]
    monkeypatch.setenv("DFO_WORKER_SURFACE", "true")
    assert TestClient(service.create_app()).get(PATH).status_code == 404

    monkeypatch.setattr(release_serving.singleton, "_build", build)
    monkeypatch.setattr(catalogue_serving.singleton, "_build", build)
    with release_serving.singleton.isolated(), catalogue_serving.singleton.isolated():
        # Outside a lifespan, as before startup finishes.
        response = TestClient(app).get(PATH)
    assert (response.status_code, response.content) == (200, b"")
    assert response.headers["cache-control"] == "no-store"


def test_the_two_rechecks_never_overlap(client) -> None:
    log: list[str] = []
    release = _Service("release", log, False, True, True)
    catalogue = _Service("catalogue", log, False, False, True)

    def refreshes() -> list[str]:
        return _refreshes(client, release=release, catalogue=catalogue, log=log)

    # The release's outlasts the call, so the catalogue's does not start.
    assert refreshes() == ["hold catalogue", "release", "free catalogue"]
    # The catalogue's outlasts two calls, and the release's waits for it.
    assert refreshes() == ["hold catalogue", "release", "free catalogue", "catalogue"]
    assert refreshes() == ["hold catalogue", "catalogue", "free catalogue"]
    assert refreshes() == [
        "hold catalogue",
        "catalogue",
        "release",
        "free catalogue",
        "catalogue",
    ]


def test_a_refresh_that_raises_still_answers_200(client) -> None:
    log: list[str] = []
    release = _Service("release", log, RuntimeError("no"))
    assert _refreshes(client, release=release, catalogue=None, log=log) == ["release"]
    assert _refreshes(client, release=release, catalogue=None, log=log) == ["release"]


def test_a_second_call_joins_the_wait_and_the_loop_stays_free(nothing_served) -> None:
    app = FastAPI()
    install_serving_refresh(app)
    waiting, proceed = threading.Event(), threading.Event()
    calls: list[str] = []
    arrivals = threading.Semaphore(0)

    class Slow:
        def refresh(self, *, timeout: float) -> bool:
            calls.append(threading.current_thread().name)
            waiting.set()
            return proceed.wait(10)

    @app.middleware("http")
    async def count(request, call_next):
        arrivals.release()
        return await call_next(request)

    @app.get("/ping")
    async def ping() -> str:
        return "pong"

    with (
        TestClient(app) as client,
        release_serving.singleton.poisoned_for_test(Slow()),
        ThreadPoolExecutor(2) as pool,
    ):
        try:
            first = pool.submit(client.get, PATH)
            assert waiting.wait(5)
            second = pool.submit(client.get, PATH)
            assert arrivals.acquire(timeout=5) and arrivals.acquire(timeout=5)
            assert client.get("/ping").json() == "pong"
            assert not first.done() and not second.done()
        finally:
            proceed.set()
        assert first.result(5).status_code == second.result(5).status_code == 200
    assert len(calls) == 1


def test_calls_answer_at_the_cap_while_the_wait_runs_on(nothing_served, monkeypatch) -> None:
    monkeypatch.setattr(serving_refresh, "REFRESH_TIMEOUT_SECONDS", 0.05)
    app = FastAPI()
    install_serving_refresh(app)
    proceed = threading.Event()
    calls: list[float] = []

    class Stuck:
        def refresh(self, *, timeout: float) -> bool:
            calls.append(timeout)
            return proceed.wait(5)

    with TestClient(app) as client, release_serving.singleton.poisoned_for_test(Stuck()):
        try:
            assert [client.get(PATH).status_code for _ in range(2)] == [200, 200]
            assert not proceed.is_set() and len(calls) == 1
        finally:
            proceed.set()


def test_a_release_swaps_beside_a_due_catalogue_under_the_graph_guard(client, tmp_path) -> None:
    """The Graph surface reads the catalogue while it stages a swap, then pins it. A catalogue
    load started by that read would fail the swap."""
    now = 0.0
    swapped = threading.Event()
    uri, root = (tmp_path / "catalogue").as_uri(), (tmp_path / "release").as_uri()
    publish_sample(uri)
    build_view_release(root, dc_serving_revision="rev-a")

    def load(artifact_uri: str):
        if now:
            swapped.wait(2)
        return load_catalogue(artifact_uri)

    catalogue = CatalogueService(
        artifact_uri=uri, recheck_seconds=10, clock=lambda: now, loader=load
    )
    release = ReleaseService(
        uri=root, local_dir=tmp_path / "local", recheck_seconds=10, clock=lambda: now
    )
    old = release.snapshot().release_id

    def stage(_manifest):
        catalogue.snapshot()
        return lambda _candidate: None

    release.stage_swap(stage)
    release.register_swap_guard(catalogue.hold_for_release_swap)
    release.on_swap(lambda _release: swapped.set())
    publish_sample(uri, build_id="build-b")
    build_view_release(root, dc_serving_revision="rev-b")
    now = 11.0
    with (
        release_serving.singleton.poisoned_for_test(release),
        catalogue_serving.singleton.poisoned_for_test(catalogue),
    ):
        assert client.get(PATH).status_code == 200
    assert release.snapshot().release_id != old
    assert catalogue.loaded_build_id() == "build-b"
