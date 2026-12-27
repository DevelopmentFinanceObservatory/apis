"""`GET /internal/refresh` drives the served release's and catalogue's rechecks."""

from __future__ import annotations

import asyncio
import re
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time
from collections.abc import AsyncIterator, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path

import httpx
import pytest
import uvloop
from fastapi import FastAPI
from fastapi.testclient import TestClient

import dfo_apis.app as service
from dfo_apis import serving_refresh
from dfo_apis.serving_refresh import install_serving_refresh
from dfo_data_tools.indexes.origin_catalogue.serving import service as catalogue_serving
from dfo_data_tools.indexes.origin_catalogue.serving.artifact import load_catalogue
from dfo_data_tools.indexes.origin_catalogue.serving.service import CatalogueService
from dfo_data_tools.indexes.skills_index import shared as skills_serving
from dfo_data_tools.platform.web.state import STARTUP_BUILD_SLOT
from dfo_data_tools.release.serving import service as release_serving
from dfo_data_tools.release.serving.service import ReleaseService
from tests.apis.app.test_warm_before_ready import skills as skills
from tests.apis.graph.conftest import wait_until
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
    with (
        release_serving.singleton.isolated(),
        catalogue_serving.singleton.isolated(),
        skills_serving.singleton.isolated(),
    ):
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


class _Starting:
    """An app whose skills index and Graph builds run beside serving until the test ends them.
    The index's build fails, as it does while the graph is down."""

    def __init__(self) -> None:
        self.skills, self.graph = threading.Event(), threading.Event()
        self.warming: asyncio.Task[None] | None = None
        self.app = FastAPI(lifespan=self._lifespan)
        install_serving_refresh(self.app)

    def node_subjects_many(self, *_args: object, **_kwargs: object) -> None:
        self.skills.wait(20)
        raise RuntimeError("the graph is down")

    async def _graph_builds(self) -> None:
        while not self.graph.is_set():
            await asyncio.sleep(0.01)

    @asynccontextmanager
    async def _lifespan(self, app: FastAPI) -> AsyncIterator[None]:
        index = await skills_serving.acquire_shared_index(graph=self, wait_for_first_build=False)
        self.warming = asyncio.create_task(self._graph_builds())
        STARTUP_BUILD_SLOT.set(app, self.warming)
        try:
            yield
        finally:
            STARTUP_BUILD_SLOT.clear(app)
            self.warming.cancel()
            await skills_serving.release_shared_index(index)


@pytest.fixture(params=[False, True], ids=["asyncio", "uvloop"])
def starting(request, nothing_served) -> Iterator[tuple[_Starting, TestClient]]:
    builds = _Starting()
    try:
        yield builds, TestClient(builds.app, backend_options={"use_uvloop": request.param})
    finally:
        builds.skills.set()
        builds.graph.set()


@pytest.mark.parametrize("last", ["skills", "graph"])
def test_the_first_call_alone_stays_open_for_the_startup_builds(starting, last) -> None:
    builds, client = starting
    log: list[str] = []
    ends = {"skills": builds.skills, "graph": builds.graph}
    with (
        client,
        release_serving.singleton.poisoned_for_test(_Service("release", log)),
        ThreadPoolExecutor(1) as pool,
    ):
        first = pool.submit(client.get, PATH)
        wait_until(lambda: log)
        # The rechecks run beside the builds, and a later call waits for the rechecks alone.
        assert client.get(PATH).status_code == 200
        assert log == ["release", "release"]
        ends.pop(last).set()
        time.sleep(0.2)
        assert not first.done()
        ends.popitem()[1].set()
        assert first.result(5).status_code == 200


@pytest.mark.parametrize("held_by", ["skills", "graph"])
def test_the_first_call_answers_at_the_cap_and_leaves_the_builds_running(
    starting, monkeypatch, held_by
) -> None:
    monkeypatch.setattr(serving_refresh, "REFRESH_TIMEOUT_SECONDS", 0.1)
    builds, client = starting
    proceed = threading.Event()

    class Stuck:
        def refresh(self, *, timeout: float) -> bool:
            return proceed.wait(5)

    with client, release_serving.singleton.poisoned_for_test(Stuck()):
        assert client.portal is not None
        if held_by == "graph":
            builds.skills.set()
            index = skills_serving.singleton.current
            assert index is not None
            client.portal.call(index.wait_for_first_build_attempt)
        started = time.monotonic()
        try:
            assert client.get(PATH).status_code == 200
            # One cap covers a stuck swap and the builds together.
            assert 0.09 <= time.monotonic() - started < 2
        finally:
            proceed.set()
        # A cancel the call passed on would reach the builds on the loop's next turns.
        client.portal.call(asyncio.sleep, 0.05)
        assert builds.warming is not None and not builds.warming.done()
        # The loop joins the build's thread as it closes.
        builds.skills.set()


@pytest.mark.parametrize("new_loop", [asyncio.new_event_loop, uvloop.new_event_loop])
def test_a_shutdown_ends_the_held_call(nothing_served, new_loop) -> None:
    builds = _Starting()

    async def shut_down_while_held() -> int:
        transport = httpx.ASGITransport(builds.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            async with builds.app.router.lifespan_context(builds.app):
                held = asyncio.create_task(client.get(PATH))
                await asyncio.sleep(0.1)
                assert not held.done()
            async with asyncio.timeout(5):
                return (await held).status_code

    with asyncio.Runner(loop_factory=new_loop) as runner:
        try:
            assert runner.run(shut_down_while_held()) == 200
        finally:
            builds.skills.set()


@pytest.mark.parametrize("new_loop", [asyncio.new_event_loop, uvloop.new_event_loop])
def test_a_sigterm_ends_open_calls_and_leaves_the_work_running(nothing_served, new_loop) -> None:
    builds = _Starting()
    proceed = threading.Event()
    calls: list[float] = []
    received: list[int] = []

    class Stuck:
        def refresh(self, *, timeout: float) -> bool:
            calls.append(timeout)
            return proceed.wait(10)

    def servers(signum: int, _frame: object) -> None:
        received.append(signum)

    async def terminate_while_held() -> None:
        transport = httpx.ASGITransport(builds.app)
        async with (
            httpx.AsyncClient(transport=transport, base_url="http://test") as client,
            builds.app.router.lifespan_context(builds.app),
        ):
            held = [asyncio.create_task(client.get(PATH)) for _ in range(2)]
            await asyncio.sleep(0.1)
            assert not any(call.done() for call in held)
            signal.raise_signal(signal.SIGTERM)
            async with asyncio.timeout(1):
                assert [(await call).status_code for call in held] == [200, 200]
                assert (await client.get(PATH)).status_code == 200
            await asyncio.sleep(0.05)
            assert builds.warming is not None and not builds.warming.done()
            assert len(calls) == 1 and not proceed.is_set()

    before = signal.signal(signal.SIGTERM, servers)
    try:
        with (
            release_serving.singleton.poisoned_for_test(Stuck()),
            asyncio.Runner(loop_factory=new_loop) as runner,
        ):
            try:
                runner.run(terminate_while_held())
            finally:
                proceed.set()
                builds.skills.set()
        assert received == [signal.SIGTERM]
        assert signal.getsignal(signal.SIGTERM) is servers
    finally:
        signal.signal(signal.SIGTERM, before)


_SERVER = """
import asyncio, time
from tests.apis.app import test_serving_refresh as support

app = support._Starting().app
lifespan = app.router.lifespan_context

@support.asynccontextmanager
async def logged(app):
    print("loop", type(asyncio.get_running_loop()).__module__, flush=True)
    async with lifespan(app):
        yield
        print("cleanup started", time.time(), flush=True)

app.router.lifespan_context = logged

@app.get("/slow")
async def slow():
    print("slow started", flush=True)
    await asyncio.sleep(5)
    return "whole"

def create_app():
    return app
"""


def _get(port: int, path: str) -> socket.socket:
    """An open connection that has sent a GET. The offline guard refuses httpx."""
    connection = socket.create_connection(("127.0.0.1", port), timeout=10)
    connection.sendall(f"GET {path} HTTP/1.1\r\nHost: test\r\n\r\n".encode())
    return connection


def _read(connection: socket.socket) -> bytes:
    """What the connection sends before the server closes it."""
    return b"".join(iter(lambda: connection.recv(4096), b""))


@pytest.mark.parametrize("slow_request", [False, True], ids=["held-alone", "beside-a-request"])
def test_a_sigterm_lets_the_held_call_go_and_a_request_finish(tmp_path, slow_request) -> None:
    """The image's own command, with this app. The slow request still needs over 4 s at
    the signal, a usual time for an answer, so a shutdown limit that cuts such requests fails here."""
    root = Path(__file__).parents[3]
    (tmp_path / "held.py").write_text(_SERVER)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    dockerfile = (root / "Dockerfile").read_text().replace("\\\n", " ")
    match = re.search(r"^CMD exec uvicorn (.+)$", dockerfile, re.MULTILINE)
    assert match is not None
    command = shlex.split(match[1].replace("${PORT}", str(port)))
    factory = command.index("--factory") + 1
    assert command[factory] in {"dfo_apis.app:create_app", "dfo_apis.app:create_v2_app"}
    command[factory] = "held:create_app"
    command[command.index("/app/log-config.json")] = str(root / "log-config.json")
    log = tmp_path / "server.log"
    with log.open("w") as output:
        server = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", *command, "--app-dir", str(tmp_path)],
            stdout=output,
            stderr=subprocess.STDOUT,
            cwd=root,
        )
        try:
            wait_until(lambda: "Uvicorn running" in log.read_text(), timeout=60)
            slow = _get(port, "/slow") if slow_request else None
            if slow is not None:
                wait_until(lambda: "slow started" in log.read_text())
            with _get(port, PATH) as held:
                time.sleep(0.3)
                held.setblocking(False)
                with pytest.raises(BlockingIOError):
                    held.recv(1)
                held.settimeout(10)
                sent = time.time()
                server.send_signal(signal.SIGTERM)
                assert _read(held).startswith(b"HTTP/1.1 200 ")
                assert time.time() - sent < 3
            if slow is not None:
                with slow:
                    answer = _read(slow)
                assert answer.startswith(b"HTTP/1.1 200 ") and answer.endswith(b'"whole"')
            assert server.wait(timeout=10) == -signal.SIGTERM
        finally:
            server.kill()
            server.wait()
    lines = log.read_text()
    assert "loop uvloop" in lines
    cleanup = re.search(r"cleanup started ([\d.]+)", lines)
    assert cleanup is not None
    waited = float(cleanup[1]) - sent
    print(f"cleanup started {waited:.2f} s after SIGTERM")
    assert waited < (8 if slow_request else 3)
