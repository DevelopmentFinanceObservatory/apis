"""Tests the search surface's startup loads of the origin catalogue and the graph release."""

from __future__ import annotations

import asyncio
import contextvars
import gc
import logging
import threading
import weakref
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import dfo_data_tools.indexes.origin_catalogue.serving.service as catalogue_service
import dfo_data_tools.release.serving.service as release_service
import search.engine.app as app_module
from dfo_apis.search.retrieval.units.conversion_catalogue import (
    ConversionCatalogue,
    ConversionCatalogueService,
)
from dfo_data_tools.indexes.origin_catalogue.serving.service import CatalogueUriMissingError
from dfo_data_tools.indexes.statvar_members.cache import shared_enumerator
from dfo_data_tools.platform.telemetry.cloud_logging import JSON_FIELDS_ATTR
from dfo_data_tools.platform.web.app import create_app
from dfo_data_tools.release.serving.service import ReleaseService
from search.engine.deps import SearchDepsCell
from tests.apis.search.support._harness import EMPTY_SDMX
from tests.data_tools.release.support import build_view_release
from tests.fixtures import FakeGraph, FakeLLM

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_BOUND: contextvars.ContextVar[str | None] = contextvars.ContextVar("_BOUND", default=None)


def _events(caplog: pytest.LogCaptureFixture, event: str) -> list[tuple[int, dict]]:
    return [
        (record.levelno, fields)
        for record in caplog.records
        if (fields := getattr(record, JSON_FIELDS_ATTR, {})).get("event") == event
    ]


def test_the_release_loads_beside_the_catalogue_under_the_callers_context(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Each load waits at a barrier the two share, so the call returns only when they run
    at once."""
    barrier = threading.Barrier(2, timeout=5)
    seen: list[str | None] = []
    catalogue, release = object(), object()

    def load_catalogue() -> object:
        barrier.wait()
        return catalogue

    def load_release() -> object:
        seen.append(_BOUND.get())
        barrier.wait()
        return release

    monkeypatch.setattr(app_module, "get_catalogue_service", load_catalogue)
    monkeypatch.setattr(app_module, "get_release_service", load_release)
    context = contextvars.copy_context()
    context.run(_BOUND.set, "bound")

    with caplog.at_level(logging.INFO, logger=app_module.__name__):
        loaded = context.run(app_module._load_catalogue_and_release)

    assert loaded == (catalogue, release)
    assert seen == ["bound"]
    stages = _events(caplog, "search_startup_stage")
    assert sorted((level, fields["stage"]) for level, fields in stages) == [
        (logging.INFO, "graph_release"),
        (logging.INFO, "origin_catalogue"),
    ]
    assert all(isinstance(fields["duration_ms"], int) for _, fields in stages)


# A release load can take over five seconds on a loaded runner. A join that gives up early
# lets the test leave the singletons' `isolated()` before the load's callback gives back
# its service, so the release raises `RuntimeError` and the service stays alive.
_RELEASE_LOAD_JOIN_SECONDS = 120


def _join_release_load() -> None:
    """Wait for every release load thread to finish, its done-callbacks included."""
    for thread in threading.enumerate():
        if thread.name == "graph-release-load":
            thread.join(timeout=_RELEASE_LOAD_JOIN_SECONDS)
            assert not thread.is_alive(), "the release load did not finish"


@pytest.mark.parametrize("release_fails", [True, False])
def test_an_unset_catalogue_uri_raises_before_the_release_loads(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, release_fails: bool
) -> None:
    """The release load waits until the catalogue's error has reached the caller. Once it
    finishes, the abandoned load gives back the service it acquired or logs its error."""
    raised = threading.Event()
    waited: list[bool] = []
    released: list[object] = []
    release_error = FileNotFoundError("no release")
    service = object()

    def load_release() -> object:
        waited.append(raised.wait(timeout=5))
        if release_fails:
            raise release_error
        return service

    monkeypatch.delenv(catalogue_service.ARTIFACT_URI_ENV_VAR, raising=False)
    monkeypatch.setattr(app_module, "get_release_service", load_release)
    monkeypatch.setattr(app_module, "release_release_service", released.append)

    with (
        catalogue_service.singleton.isolated(),
        caplog.at_level(logging.INFO, logger=app_module.__name__),
    ):
        with pytest.raises(CatalogueUriMissingError):
            app_module._load_catalogue_and_release()
        raised.set()
        _join_release_load()

    assert waited == [True]
    failed = _events(caplog, "search_startup_stage_failed")
    loaded = [fields["stage"] for _, fields in _events(caplog, "search_startup_stage")]
    if release_fails:
        assert [(level, fields["stage"], fields["error"]) for level, fields in failed] == [
            (logging.ERROR, "graph_release", "FileNotFoundError")
        ]
        record = next(r for r in caplog.records if r.getMessage() == "search_startup_stage_failed")
        assert record.exc_info is not None
        assert record.exc_info[1] is release_error
        assert (loaded, released) == ([], [])
    else:
        assert failed == []
        assert (loaded, released) == (["graph_release"], [service])


def test_an_interrupted_catalogue_load_gives_back_the_release_service(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A `KeyboardInterrupt` in the catalogue load abandons the release load as an error
    does, so a process that stays alive and retries startup holds no stray release lease."""
    released: list[object] = []
    service = object()

    def interrupted() -> object:
        raise KeyboardInterrupt

    monkeypatch.setattr(app_module, "get_catalogue_service", interrupted)
    monkeypatch.setattr(app_module, "get_release_service", lambda: service)
    monkeypatch.setattr(app_module, "release_release_service", released.append)

    with pytest.raises(KeyboardInterrupt):
        app_module._load_catalogue_and_release()
    _join_release_load()

    assert released == [service]


@pytest.mark.unbound_release
def test_an_abandoned_release_load_frees_the_release_service(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The release service a failed start abandoned dies once its load finishes: its last
    lease gives back the shared member enumerator's swap subscription with it."""
    root = (tmp_path / "releases").as_uri()
    build_view_release(root)
    loaded: list[weakref.ref[ReleaseService]] = []

    def load_release() -> ReleaseService:
        service = release_service.get_release_service()
        loaded.append(weakref.ref(service))
        return service

    monkeypatch.setenv("GRAPH_RELEASE_URI", root)
    monkeypatch.delenv(catalogue_service.ARTIFACT_URI_ENV_VAR, raising=False)
    monkeypatch.setattr(app_module, "get_release_service", load_release)
    try:
        with catalogue_service.singleton.isolated(), release_service.singleton.isolated():
            with pytest.raises(CatalogueUriMissingError):
                app_module._load_catalogue_and_release()
            _join_release_load()
        gc.collect()
        assert len(loaded) == 1
        assert loaded[0]() is None
    finally:
        shared_enumerator().close()


def test_a_failed_release_load_gives_back_the_catalogue_lease(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The release's error reaches the caller, and the catalogue service the start acquired
    is given back, so the next start builds a fresh one."""
    built: list[object] = []

    def build() -> object:
        built.append(object())
        return built[-1]

    def load_release() -> object:
        raise FileNotFoundError("no release")

    monkeypatch.setattr(catalogue_service.singleton, "_build", build)
    monkeypatch.setattr(app_module, "get_release_service", load_release)
    with catalogue_service.singleton.isolated():
        for _ in range(2):
            with pytest.raises(FileNotFoundError):
                app_module._load_catalogue_and_release()

    assert len(built) == 2


class _OwnGraph(FakeGraph):
    """The graph client the lifespan builds, on `FakeGraph`'s answers."""

    @classmethod
    def from_search_settings(cls, *_args: object, **_kwargs: object) -> _OwnGraph:
        return cls()

    def close(self) -> None: ...

    def stats(self) -> dict[str, int]:
        return {}

    def clear(self) -> None: ...


@pytest.fixture
def own_clients(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let the lifespan build its own graph and model clients, as a deployed server does."""
    monkeypatch.setattr(app_module, "LiveGraphClient", _OwnGraph)
    monkeypatch.setattr(app_module._llm_mod, "warm", AsyncMock())
    monkeypatch.setattr(app_module, "LLM", lambda **_kwargs: FakeLLM())


def _app(*, graph_answered: bool = True, **clients: object) -> FastAPI:
    """Search alone, with the conversion catalogue a startup that `graph_answered` loads."""
    conversions = ConversionCatalogueService()
    if graph_answered:
        conversions._catalogue = ConversionCatalogue({}, {}, {}, 2024)
    surface = app_module.search_surface(
        sdmx=EMPTY_SDMX, conversion_catalogue=conversions, **clients
    )
    return create_app([surface])


@pytest.mark.usefixtures("own_clients")
@pytest.mark.parametrize("outcome", ["answers", "fails", "outlasts the limit"])
def test_startup_asks_one_search_and_serves_whatever_its_outcome(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, outcome: str
) -> None:
    asked: list[dict] = []

    async def resolve(_body: object, **deps: object) -> None:
        asked.append(deps)
        if outcome == "fails":
            raise RuntimeError("the graph is down")
        if outcome == "outlasts the limit":
            await asyncio.Event().wait()

    monkeypatch.setattr(app_module, "resolve_async", resolve)
    if outcome == "outlasts the limit":
        monkeypatch.setattr(app_module, "_FIRST_SEARCH_TIMEOUT_S", 0.05)
    app = _app()

    with caplog.at_level(logging.INFO, logger=app_module.__name__), TestClient(app) as client:
        assert len(asked) == 1
        assert client.get("/api/search/healthz").status_code == 200

    assert len(asked) == 1
    lines = [
        (level, event, fields.get("error"))
        for event in ("search_startup_stage", "search_startup_stage_failed")
        for level, fields in _events(caplog, event)
        if fields["stage"] == "first_search"
    ]
    assert (
        lines
        == {
            "answers": [(logging.INFO, "search_startup_stage", None)],
            "fails": [(logging.WARNING, "search_startup_stage_failed", "RuntimeError")],
            "outlasts the limit": [
                (logging.WARNING, "search_startup_stage_failed", "TimeoutError")
            ],
        }[outcome]
    )


@pytest.mark.usefixtures("own_clients", "common_readings")
def test_the_first_search_stores_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Startup leaves the response cache, the part memo and the definition rows untouched,
    and the same question from a caller then misses the cache and stores its answer."""
    question = "health ODA grants from USA to Ethiopia"
    monkeypatch.setattr(app_module, "_FIRST_SEARCH", question)
    asked = AsyncMock(wraps=app_module.resolve_async)
    monkeypatch.setattr(app_module, "resolve_async", asked)
    cell = SearchDepsCell()

    with TestClient(_app(deps_cell=cell)) as client:
        asked.assert_awaited_once()
        deps = cell.get()
        assert deps.response_cache is not None
        assert deps.part_memo is not None
        before = deps.response_cache.stats()
        assert (before.entries, before.hits, before.misses) == (0, 0, 0)
        assert deps.part_memo.stats()["entries"] == 0
        assert asked.await_args.kwargs.get("definition_rows") is None

        body = {"input": {"kind": "raw_text", "query": question}}
        assert client.post("/api/search/resolve", json=body).status_code == 200
        after = deps.response_cache.stats()
        assert after.entries > 0
        assert after.hits == 0


@pytest.mark.usefixtures("own_clients")
@pytest.mark.parametrize("clients", [{}, {"graph": FakeGraph()}, {"llm": FakeLLM()}])
def test_startup_asks_no_search_without_its_own_clients_and_an_answering_graph(
    monkeypatch: pytest.MonkeyPatch, clients: dict
) -> None:
    resolve = AsyncMock()
    monkeypatch.setattr(app_module, "resolve_async", resolve)
    app = _app(graph_answered=bool(clients), **clients)
    with TestClient(app):
        pass
    resolve.assert_not_awaited()
