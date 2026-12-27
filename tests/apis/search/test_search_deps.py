"""The lifespan publishes and clears `SearchDeps`, then releases acquired resources in order."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import search.engine.app as app_module
from dfo_apis.search.runtime.config import SearchSettings
from dfo_apis.search.runtime.errors import LLMInfraError
from dfo_data_tools.platform.generation.fake import FakeGeneration
from search.engine import response_cache_flow
from search.engine.deps import SEARCH_DEPS_SLOT
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.fixtures import FakeGraph, FakeLLM, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


# Registrations close first, then skills index, place-options pool, graph
# client, SDMX client, materialise SDMX client, resolvekit, generation.
_RELEASE_ORDER = [
    "registrations",
    "skills_index",
    "place_options_pool",
    "graph",
    "sdmx",
    "materialise_sdmx",
    "resolvekit",
    "generation",
]


def test_request_before_the_lifespan_refuses_503():
    """No lifespan entered and nothing injected: the same refusal a request
    reaching the graph client's absence gets."""
    client = TestClient(app_module.create_app(), raise_server_exceptions=False)

    resp = client.post("/api/search/resolve", json={"input": {"kind": "raw_text", "query": "gdp"}})

    assert resp.status_code == 503
    body = resp.json()
    assert body["code"] == "service_unavailable"
    assert body["retryable"] is True


def test_two_sequential_lifespan_entries_each_publish_and_clear_the_bundle():
    graph = FakeGraph()
    app = app_module.create_app(
        graph=graph,
        resolver=make_resolver(graph),
        llm=FakeLLM(),
        sdmx=FakeSdmxClient(),
        skills_index=object(),  # type: ignore[arg-type]  # never read by /json-schema
        generation=FakeGeneration(),
    )
    for _ in range(2):
        with TestClient(app, raise_server_exceptions=False) as client:
            assert hasattr(app.state, SEARCH_DEPS_SLOT.name)
            assert client.get("/api/search/json-schema").status_code == 200
        assert not hasattr(app.state, SEARCH_DEPS_SLOT.name)


def _record_releases(monkeypatch: pytest.MonkeyPatch) -> tuple[list[str], FakeGeneration]:
    events: list[str] = []
    generation = FakeGeneration()

    real_register = generation.register

    def _register(name, *, stats, clear):
        handle = real_register(name, stats=stats, clear=clear)
        real_close = handle.close

        class _Handle:
            def close(self) -> None:
                if not events or events[-1] != "registrations":
                    events.append("registrations")
                real_close()

        return _Handle()

    monkeypatch.setattr(generation, "register", _register)
    monkeypatch.setattr(app_module, "acquire_shared_generation", lambda **_: generation)
    monkeypatch.setattr(
        app_module, "release_shared_generation", lambda _g: events.append("generation")
    )

    real_release_shared = app_module.release_shared

    def _release_shared(shared) -> None:
        events.append("resolvekit")
        real_release_shared(shared)

    monkeypatch.setattr(app_module, "release_shared", _release_shared)

    class _MaterialiseSdmx:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def close(self) -> None:
            events.append("materialise_sdmx")

        def stats(self) -> dict[str, int]:
            return {}

        def clear(self) -> None:
            pass

    monkeypatch.setattr(app_module, "build_materialise_sdmx_client", _MaterialiseSdmx)

    class _LiveSdmx(FakeSdmxClient):
        def close(self) -> None:
            events.append("sdmx")

    monkeypatch.setattr(app_module, "LiveSdmxClient", _LiveSdmx)

    class _LiveGraph(FakeGraph):
        @classmethod
        def from_search_settings(cls, *_args, **_kwargs):
            return cls()

        def close(self) -> None:
            events.append("graph")

        def stats(self) -> dict[str, int]:
            return {}

        def clear(self) -> None:
            pass

    monkeypatch.setattr(app_module, "LiveGraphClient", _LiveGraph)

    class _Pool:
        @classmethod
        def build(cls, *, max_workers: int, options_cache: object = None):
            return cls()

        def shutdown(self) -> None:
            events.append("place_options_pool")

    monkeypatch.setattr(app_module, "PlaceOptionsPool", _Pool)

    async def _acquire_index(*, graph, catalogue, release, wait_for_first_build):
        return object()

    async def _release_index(_index) -> None:
        events.append("skills_index")

    monkeypatch.setattr(app_module, "acquire_shared_index", _acquire_index)
    monkeypatch.setattr(app_module, "release_shared_index", _release_index)
    return events, generation


def test_shutdown_releases_what_the_lifespan_built_in_order(monkeypatch):
    events, generation = _record_releases(monkeypatch)
    lifespan = app_module.search_surface(llm=FakeLLM()).lifespan
    assert lifespan is not None

    async def _body() -> None:
        async with lifespan(FastAPI()):
            assert events == []
            assert generation.registered_names()

    asyncio.run(_body())

    assert events == _RELEASE_ORDER
    assert generation.registered_names() == ()


def test_startup_failure_releases_what_was_built_in_order(monkeypatch):
    events, generation = _record_releases(monkeypatch)

    async def _fail() -> None:
        raise LLMInfraError("no key")

    monkeypatch.setattr(app_module._llm_mod, "warm", _fail)
    lifespan = app_module.search_surface().lifespan
    assert lifespan is not None

    async def _body() -> None:
        async with lifespan(FastAPI()):
            pytest.fail("the lifespan must not yield after a startup failure")

    with pytest.raises(LLMInfraError):
        asyncio.run(_body())

    assert events == _RELEASE_ORDER
    assert generation.registered_names() == ()


def _with_measure_loader(monkeypatch: pytest.MonkeyPatch, load) -> None:
    module = ModuleType("lookup")
    module.load_measure_list = load  # ty: ignore[unresolved-attribute]
    monkeypatch.setitem(sys.modules, "dfo_apis.search.retrieval.measure_list.lookup", module)


def _measure_app() -> FastAPI:
    return app_module.create_app(
        graph=FakeGraph(),
        resolver=make_resolver(FakeGraph()),
        llm=FakeLLM(),
        sdmx=FakeSdmxClient(),
        skills_index=SimpleNamespace(index=None),  # type: ignore[arg-type]  # holds no skill
        generation=FakeGeneration(),
    )


def _published_measure_lookup() -> object:
    app = _measure_app()
    with TestClient(app):
        return getattr(app.state, SEARCH_DEPS_SLOT.name).measure_lookup


@pytest.mark.parametrize("directory", [None, Path("/measures")], ids=["unset", "set"])
def test_the_lifespan_loads_the_measure_list_only_where_the_setting_names_one(
    monkeypatch, search_settings, directory: Path | None
):
    loads: list[Path] = []
    lookup = object()

    def load(path: Path) -> object:
        loads.append(path)
        return lookup

    _with_measure_loader(monkeypatch, load)
    search_settings(measure_list_dir=directory)

    published = _published_measure_lookup()

    assert loads == ([] if directory is None else [directory])
    assert published is (None if directory is None else lookup)


def test_an_unreadable_measure_list_fails_startup(monkeypatch, search_settings):
    def load(path: Path) -> object:
        raise FileNotFoundError(path)

    _with_measure_loader(monkeypatch, load)
    search_settings(measure_list_dir=Path("/absent"))

    with pytest.raises(FileNotFoundError):
        _published_measure_lookup()


def test_an_empty_measure_list_directory_reads_as_unset(monkeypatch):
    monkeypatch.setenv("SEARCH_MEASURE_LIST_DIR", "")

    assert SearchSettings().measure_list_dir is None


@pytest.mark.parametrize(
    ("posted", "keyed"),
    [
        ({"kind": "parsed", "parts": [{"variable_text": "grown-ups able to read"}]}, True),
        (
            {
                "kind": "dataset_resubmit",
                "entries": [
                    {"entry_kind": "parsed", "part": {"variable_text": "grown-ups able to read"}}
                ],
            },
            False,
        ),
    ],
    ids=["parsed", "resubmit"],
)
def test_a_request_is_read_and_cached_with_the_measure_list(
    monkeypatch, search_settings, posted: dict, keyed: bool
):
    """The route passes the loaded list to the resolve, through either door. A parsed
    request's cache key names it, and no cache stores a resubmit."""
    asked: list[str] = []
    scopes: list[dict] = []

    def lookup(phrase: str, *, places) -> tuple[()]:
        asked.append(phrase)
        return ()

    document = response_cache_flow.scope_document

    def recording(**values) -> dict:
        scopes.append(document(**values))
        return scopes[-1]

    _with_measure_loader(monkeypatch, lambda path: lookup)
    monkeypatch.setattr(response_cache_flow, "scope_document", recording)
    search_settings(measure_list_dir=Path("/measures"))
    app = _measure_app()

    with TestClient(app) as client:
        response = client.post(
            "/api/search/resolve",
            json={"input": posted},
        )

    assert response.status_code == 200
    assert asked == ["grown-ups able to read"]
    assert [scope["measure_list"] for scope in scopes] == (["/measures"] if keyed else [])
