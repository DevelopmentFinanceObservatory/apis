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
from graph_release import service as release_serving
from origin_catalogue import service as catalogue_serving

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
    with release_serving._singleton.isolated(), catalogue_serving._singleton.isolated():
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
        release_serving._singleton.poisoned_for_test(release),
        catalogue_serving._singleton.poisoned_for_test(catalogue),
    ):
        assert client.get(PATH).status_code == 200
    return log.copy()


def test_the_api_app_answers_with_no_service_and_builds_none(monkeypatch) -> None:
    def build() -> None:
        pytest.fail("the route built a service")

    app = service.create_app()
    assert PATH not in app.openapi()["paths"]
    monkeypatch.setenv("DFO_WORKER_SURFACE", "true")
    assert TestClient(service.create_app()).get(PATH).status_code == 404

    monkeypatch.setattr(release_serving._singleton, "_build", build)
    monkeypatch.setattr(catalogue_serving._singleton, "_build", build)
    with release_serving._singleton.isolated(), catalogue_serving._singleton.isolated():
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
        release_serving._singleton.poisoned_for_test(Slow()),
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

    with TestClient(app) as client, release_serving._singleton.poisoned_for_test(Stuck()):
        try:
            assert [client.get(PATH).status_code for _ in range(2)] == [200, 200]
            assert not proceed.is_set() and len(calls) == 1
        finally:
            proceed.set()
