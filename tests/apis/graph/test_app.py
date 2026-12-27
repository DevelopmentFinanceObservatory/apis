"""Construction, lifespan ownership, and OpenAPI schema tests for `graph_surface`."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

from dfo_apis.graph import app as app_module
from dfo_apis.graph.app import graph_surface
from dfo_apis.graph.reads.deps import GRAPH_DEPS_SLOT
from dfo_data_tools.indexes.entity_resolution.pack.membership import MembershipPolicy
from dfo_data_tools.indexes.series_coverage.shared import get_coverage_service
from dfo_data_tools.platform.generation.fake import FakeGeneration
from dfo_data_tools.platform.web.app import create_app
from tests.apis.graph.conftest import FakeGraphNodeReader, native_graph_app

pytestmark = pytest.mark.usefixtures("_register_dfo_graph_pack")

_GENERATION_ENV_VARS = ("DFO_GRAPH_GENERATION", "DFO_GRAPH_GENERATION_SERVICE")

_GRAPH_ENV_VARS = (
    "GRAPH_DCP_BASE_URL",
    "GRAPH_DCP_TOKEN",
    "GRAPH_NODE_POOL_SIZE",
    "GRAPH_RESOLVE_TIMEOUT_SECONDS",
    "GRAPH_NODE_TIMEOUT_SECONDS",
)


def test_graph_surface_constructs_under_an_empty_environment(monkeypatch: pytest.MonkeyPatch):
    """Surface construction needs no `GRAPH_*` settings; the lifespan reads them."""
    for var in _GRAPH_ENV_VARS:
        monkeypatch.delenv(var, raising=False)

    surface = graph_surface(with_doors=False, graph=FakeGraphNodeReader())

    assert surface.name == "graph"
    assert surface.prefix == "/api/graph"


def test_lifespan_closes_owned_reader_when_dcp_executor_construction_fails(
    monkeypatch: pytest.MonkeyPatch,
):
    """If executor construction fails, the lifespan closes its owned reader.

    `node_pool_size=0` raises `ValueError` after reader construction and
    before resolver acquisition or executor creation.
    """
    monkeypatch.setenv("GRAPH_DCP_BASE_URL", "https://graph.example.org/core/api")
    close_calls: list[None] = []
    acquire_calls: list[None] = []

    class _SpyGraphClient:
        def __init__(self, **_options: object) -> None:
            pass

        def close(self) -> None:
            close_calls.append(None)

    def _spy_acquire_shared():
        acquire_calls.append(None)
        raise AssertionError("acquire_shared must not run when dcp_executor construction failed")

    monkeypatch.setattr(app_module, "build_graph_client", _SpyGraphClient)
    monkeypatch.setattr(app_module, "acquire_shared", _spy_acquire_shared)

    surface = graph_surface(with_doors=False, node_pool_size=0)
    app = create_app([surface])

    with pytest.raises(ValueError), TestClient(app, raise_server_exceptions=True):
        pass  # startup should raise before reaching here

    assert close_calls == [None]
    assert acquire_calls == []


def test_lifespan_shuts_down_dcp_executor_and_closes_reader_when_resolver_acquisition_fails(
    monkeypatch: pytest.MonkeyPatch,
):
    """Resolver acquisition failure shuts down the executor, then closes the reader."""
    monkeypatch.setenv("GRAPH_DCP_BASE_URL", "https://graph.example.org/core/api")
    reader_close_calls: list[None] = []
    built_executors: list[object] = []

    class _SpyGraphClient:
        def __init__(self, **_options: object) -> None:
            pass

        def close(self) -> None:
            reader_close_calls.append(None)

    def _raising_acquire_shared():
        raise RuntimeError("shared resolver acquisition failed")

    real_executor_cls = app_module.DcpReadExecutor

    class _SpyThreadPoolExecutor(real_executor_cls):
        def __init__(self, *args: object, **kwargs: object) -> None:
            super().__init__(*args, **kwargs)
            self.shutdown_called = False
            built_executors.append(self)

        def shutdown(self, *args: object, **kwargs: object) -> None:
            self.shutdown_called = True
            super().shutdown(*args, **kwargs)

    monkeypatch.setattr(app_module, "build_graph_client", _SpyGraphClient)
    monkeypatch.setattr(app_module, "acquire_shared", _raising_acquire_shared)
    monkeypatch.setattr(app_module, "DcpReadExecutor", _SpyThreadPoolExecutor)

    surface = graph_surface(with_doors=False)
    app = create_app([surface])

    with (
        pytest.raises(RuntimeError, match="shared resolver acquisition failed"),
        TestClient(app, raise_server_exceptions=True),
    ):
        pass  # startup should raise before reaching here

    assert reader_close_calls == [None]
    assert len(built_executors) == 1
    assert built_executors[0].shutdown_called is True


class _InertResolver:
    """Stand-in for an injected resolver, which the lifespan does not own."""


class _InertShared:
    """Stand-in for the shared resolver: the lifespan publishes its membership policy and
    follows release swaps."""

    policy = MembershipPolicy([])

    def prepare(self, release: object) -> None:
        pass


def test_lifespan_reentry_with_injected_deps_keeps_serving(monkeypatch: pytest.MonkeyPatch):
    """Re-entering the lifespan leaves injected dependencies open and serving."""
    for var in _GRAPH_ENV_VARS:
        monkeypatch.delenv(var, raising=False)

    graph = FakeGraphNodeReader(nodes={"country/KEN": {"typeOf": ("Country",)}})
    app = native_graph_app(graph=graph, resolver=_InertResolver())

    with TestClient(app) as client:
        first = client.get("/v2/graph/node", params={"id": "country/KEN"})
    with TestClient(app) as client:
        second = client.get("/v2/graph/node", params={"id": "country/KEN"})

    assert first.status_code == 200, first.text
    assert first.json()["items"][0]["id"] == "country/KEN"
    assert second.status_code == 200, second.text
    assert second.json()["items"][0]["id"] == "country/KEN"
    assert second.json() == first.json()


def test_lifespan_reentry_rebuilds_and_closes_owned_deps(monkeypatch: pytest.MonkeyPatch):
    """Each lifespan entry builds and closes a reader and acquires and releases
    the shared resolver once. Spies avoid rebuilding resolvekit here.
    """
    monkeypatch.setenv("GRAPH_DCP_BASE_URL", "https://graph.example.org/core/api")

    reader_constructions: list[None] = []
    reader_closes: list[None] = []

    class _SpyGraphClient(FakeGraphNodeReader):
        def __init__(self, **_options: object) -> None:
            super().__init__(nodes={"country/KEN": {"typeOf": ("Country",)}})
            reader_constructions.append(None)

        def close(self) -> None:
            reader_closes.append(None)

        def observation_facets_batch(self, *args, **kwargs):
            raise AssertionError("the lifecycle test asks for no observations")

        def mixer_graph(self) -> FakeGraphNodeReader:
            return FakeGraphNodeReader()

        def un_graph(self) -> FakeGraphNodeReader:
            return FakeGraphNodeReader()

    acquire_calls: list[None] = []
    release_calls: list[object] = []
    sentinel_shared = _InertShared()

    def _spy_acquire_shared():
        acquire_calls.append(None)
        return sentinel_shared

    def _spy_release_shared(shared: object) -> None:
        assert shared is sentinel_shared
        release_calls.append(shared)

    monkeypatch.setattr(app_module, "build_graph_client", _SpyGraphClient)
    monkeypatch.setattr(app_module, "acquire_shared", _spy_acquire_shared)
    monkeypatch.setattr(app_module, "release_shared", _spy_release_shared)

    app = native_graph_app()

    with TestClient(app, raise_server_exceptions=True) as client:
        first = client.get("/v2/graph/node", params={"id": "country/KEN"})
    assert first.status_code == 200, first.text
    assert first.json()["items"][0]["id"] == "country/KEN"
    assert len(reader_constructions) == 1
    assert len(reader_closes) == 1
    assert len(acquire_calls) == 1
    assert len(release_calls) == 1

    with TestClient(app, raise_server_exceptions=True) as client:
        second = client.get("/v2/graph/node", params={"id": "country/KEN"})
    assert second.status_code == 200, second.text
    assert second.json()["items"][0]["id"] == "country/KEN"
    assert second.json() == first.json()
    assert len(reader_constructions) == 2
    assert len(reader_closes) == 2
    assert len(acquire_calls) == 2
    assert len(release_calls) == 2


def test_lifespan_builds_the_real_shared_resolver_covering_both_packs(
    monkeypatch: pytest.MonkeyPatch,
):
    """The lifespan resolver resolves Kenya from the geo pack and AfDB from `dfo_graph`."""
    for var in _GRAPH_ENV_VARS:
        monkeypatch.delenv(var, raising=False)

    graph = FakeGraphNodeReader(
        nodes={
            "country/KEN": {"typeOf": ("Country",)},
            "AfricanDevelopmentBank": {"typeOf": ("Organization",)},
        }
    )
    app = native_graph_app(graph=graph)

    with TestClient(app, raise_server_exceptions=True) as client:
        resp = client.get("/v2/graph/node", params=[("name", "Kenya"), ("name", "AfDB")])

    assert resp.status_code == 200, resp.text
    results = resp.json()["items"]
    assert results[0]["status"] == "found"
    assert results[0]["node"]["id"] == "country/KEN"
    assert results[1]["status"] == "found"
    assert results[1]["node"]["id"] == "AfricanDevelopmentBank"


def test_lifespan_passes_the_shared_generation_provider_to_the_entity_resolver_and_registers_it(
    monkeypatch: pytest.MonkeyPatch,
):
    """The lifespan registers the resolver cache and the source document cache with its shared
    generation provider."""
    for var in _GRAPH_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    for var in _GENERATION_ENV_VARS:
        monkeypatch.delenv(var, raising=False)

    sentinel_generation = FakeGeneration(token="gen-a")
    acquire_calls: list[str | None] = []
    release_calls: list[object] = []

    def _spy_acquire_shared_generation(*, catalogue, release, expected_graph_base):
        acquire_calls.append(expected_graph_base)
        return sentinel_generation

    def _spy_release_shared_generation(shared):
        assert shared is sentinel_generation
        release_calls.append(shared)

    monkeypatch.setattr(app_module, "acquire_shared_generation", _spy_acquire_shared_generation)
    monkeypatch.setattr(app_module, "release_shared_generation", _spy_release_shared_generation)

    real_entity_resolver_cls = app_module.EntityResolver
    captured_resolvers: list[object] = []

    class _SpyEntityResolver(real_entity_resolver_cls):
        def __init__(self, **kwargs: object) -> None:
            super().__init__(**kwargs)
            captured_resolvers.append(self)

    monkeypatch.setattr(app_module, "EntityResolver", _SpyEntityResolver)

    graph = FakeGraphNodeReader(nodes={"country/KEN": {"typeOf": ("Country",)}})
    app = native_graph_app(graph=graph)

    with TestClient(app, raise_server_exceptions=True) as client:
        resp = client.get("/v2/graph/node", params={"id": "country/KEN"})
        assert resp.status_code == 200, resp.text

        assert len(captured_resolvers) == 1
        resolver = captured_resolvers[0]
        assert resolver._generation is sentinel_generation
        assert sentinel_generation.registered_names() == (
            "graph_api.dataset_usage",
            "graph_api.entity_resolver",
            "graph_api.node_entries",
            "graph_api.provenance_docs",
            "graph_api.schema",
            "graph_api.schema_search",
        )

    # `graph` is injected here, so there is no real DCP base URL to
    # cross-check the generation source's own service urls against.
    assert acquire_calls == [None]
    assert release_calls == [sentinel_generation]
    assert sentinel_generation.registered_names() == ()


def test_unconfigured_generation_environment_still_serves_resolve_normally(
    monkeypatch: pytest.MonkeyPatch,
):
    """With neither generation setting, the provider is unknown and resolve serves."""
    for var in _GRAPH_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    for var in _GENERATION_ENV_VARS:
        monkeypatch.delenv(var, raising=False)

    graph = FakeGraphNodeReader(nodes={"country/KEN": {"typeOf": ("Country",)}})
    app = native_graph_app(graph=graph)

    with TestClient(app, raise_server_exceptions=True) as client:
        resp = client.get("/v2/graph/node", params={"name": "Kenya"})

    assert resp.status_code == 200, resp.text
    result = resp.json()["items"][0]
    assert result["status"] == "found"
    assert result["node"]["id"] == "country/KEN"


class TestCoverage:
    def test_the_surface_serves_the_bound_release_s_coverage(self):
        app = native_graph_app(graph=FakeGraphNodeReader(), resolver=_InertResolver())
        with TestClient(app):
            deps = getattr(app.state, GRAPH_DEPS_SLOT.name)
            assert deps.coverage is get_coverage_service()


class TestProfileWiring:
    def test_live_lifespan_keys_the_reader_on_the_generation_and_acquires_the_shared_profiles(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        """The generation is acquired before the reader, which is keyed on it and reads UN
        availability from the UN root. The surface reads facet profiles from the process's
        shared cache, acquired over the DCP root for graph and SDMX reads, the UN root, the
        DCP token and the generation. Teardown releases the cache, then closes the reader."""
        monkeypatch.setenv("GRAPH_DCP_BASE_URL", "https://mixer.example.org/core/api")
        monkeypatch.setenv("GRAPH_DCP_TOKEN", "secret")
        monkeypatch.setenv("UN_GRAPH_BASE_URL", "https://un.example.org/core/api")
        events: list[str] = []
        generation = FakeGeneration(token="gen-a")
        built: list[_SpyGraphClient] = []
        profiles = object()

        class _SpyGraphClient:
            def __init__(self, **options: Any) -> None:
                events.append("build_graph_client")
                self.options = options
                built.append(self)

            def close(self) -> None:
                events.append("close_graph_client")

            def observation_facets_batch(self, *args, **kwargs):
                raise AssertionError("the lifecycle test asks for no observations")

            def mixer_graph(self) -> FakeGraphNodeReader:
                return FakeGraphNodeReader()

            def un_graph(self) -> FakeGraphNodeReader:
                return FakeGraphNodeReader()

        class _SpySdmxClient(app_module.SdmxClient):
            def __init__(self, **options: object) -> None:
                super().__init__(**options)  # ty: ignore[invalid-argument-type]
                self.options = options

        class _SharedProfiles:
            cache = profiles

        def _acquire_generation(*, catalogue, release, expected_graph_base):
            events.append(f"acquire_generation {expected_graph_base}")
            return generation

        def _acquire_profiles(*, source, generation):
            events.append(f"acquire_profiles {source} {generation.stamp().token}")
            return _SharedProfiles

        monkeypatch.setattr(app_module, "build_graph_client", _SpyGraphClient)
        monkeypatch.setattr(app_module, "SdmxClient", _SpySdmxClient)
        monkeypatch.setattr(app_module, "acquire_shared_generation", _acquire_generation)
        monkeypatch.setattr(app_module, "release_shared_generation", lambda shared: None)
        monkeypatch.setattr(app_module, "acquire_shared_profiles", _acquire_profiles)
        monkeypatch.setattr(
            app_module,
            "release_shared_profiles",
            lambda shared: events.append(f"release_profiles {shared is _SharedProfiles}"),
        )
        monkeypatch.setattr(app_module, "acquire_shared", _InertShared)
        monkeypatch.setattr(app_module, "release_shared", lambda shared: None)
        monkeypatch.setattr(app_module, "EntityResolver", lambda **_kwargs: _InertResolverStats())

        source = app_module.ProfileSource(
            graph_base_url="https://mixer.example.org/core/api",
            sdmx_base_url="https://mixer.example.org/core/api",
            un_base_url="https://un.example.org/core/api",
            token="secret",
        )
        app = native_graph_app()
        with TestClient(app, raise_server_exceptions=True):
            deps = getattr(app.state, GRAPH_DEPS_SLOT.name)
            (client,) = built
            un_availability = client.options["un_availability"]

            assert events == [
                "acquire_generation https://mixer.example.org/core/api",
                "build_graph_client",
                f"acquire_profiles {source} gen-a",
            ]
            assert client.options["generation"] is generation
            assert client.options["un_base_url"] == "https://un.example.org/core/api"
            assert isinstance(un_availability, _SpySdmxClient)
            assert un_availability.options["base_url"] == "https://un.example.org/core/api"
            assert all(client.options[key] > 0 for key in _CACHE_OPTIONS)
            assert deps.generation is generation
            assert deps.profile_cache is profiles

        assert events[3:] == ["release_profiles True", "close_graph_client"]

    def test_injected_surface_reads_profiles_through_its_own_cache_and_executor(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        for var in _GRAPH_ENV_VARS:
            monkeypatch.delenv(var, raising=False)
        monkeypatch.setattr(app_module, "acquire_shared_profiles", _refuse_shared_profiles)
        profile_graph = object()
        availability = object()

        app = native_graph_app(
            graph=FakeGraphNodeReader(),
            resolver=_InertResolver(),
            profile_graph=profile_graph,
            availability=availability,
        )
        with TestClient(app):
            profile_cache = getattr(app.state, GRAPH_DEPS_SLOT.name).profile_cache
            assert profile_cache._graph is profile_graph
            assert profile_cache._availability is availability
            profile_executor = profile_cache._cache._executor
            assert profile_executor.submit(lambda: "ran").result(timeout=5) == "ran"

        with pytest.raises(RuntimeError):
            profile_executor.submit(lambda: None)


def _refuse_shared_profiles(**_kwargs: object) -> None:
    raise AssertionError("an injected graph must not acquire the shared profile cache")


_CACHE_OPTIONS = (
    "label_cache_size",
    "type_cache_size",
    "arcs_cache_size",
    "obs_properties_cache_size",
    "obs_cache_size",
)


class _InertResolverStats:
    """Stand-in for the live resolver: registration needs its stats and clear hooks."""

    def stats(self) -> dict[str, int]:
        return {}

    def clear(self) -> None:
        pass
