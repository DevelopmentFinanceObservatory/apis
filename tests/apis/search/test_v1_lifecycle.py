"""Legacy HTTP assertions retained for rollback."""

import pytest
from fastapi.testclient import TestClient

import tests.apis.search.test_lifecycle as shared
from dfo_apis.search.runtime.config import settings
from dfo_data_tools.platform.generation.fake import FakeGeneration
from search.engine.app import create_app
from tests.apis.search.support._harness import EMPTY_SDMX
from tests.apis.search.support._options_fixtures import options_request
from tests.apis.search.test_lifecycle import (
    _stand_in_resolution,
)
from tests.fixtures import FakeGraph, FakeLLM

pytestmark = shared.pytestmark


class TestGenerationRefreshBeforeCacheLookup:
    """`resolve`/`list_options` both call `deps.generation.
    refresh_if_stale()` once at their own entry, ahead of any cache lookup.
    Asserted here as call order against a spy provider, not merely that it
    is called at all.
    """

    def test_resolve_endpoint_refreshes_before_resolve_async_runs(self, monkeypatch):
        order: list[str] = []

        class _SpyGeneration(FakeGeneration):
            async def refresh_if_stale(self, *, timeout_s: float = 1.0) -> None:
                order.append("refresh_if_stale")

        async def _fake_resolve_async(request, **_kwargs):
            order.append("resolve_async")
            return _stand_in_resolution()

        app = create_app(
            graph=FakeGraph(), llm=FakeLLM(), sdmx=EMPTY_SDMX, generation=_SpyGeneration()
        )
        with TestClient(app, raise_server_exceptions=True) as client:
            monkeypatch.setattr("search.engine.v1.routes.resolve_async", _fake_resolve_async)
            resp = client.post(
                "/api/search/resolve", json={"input": {"kind": "raw_text", "query": "x"}}
            )

        assert resp.status_code == 200, resp.text
        assert order == ["refresh_if_stale", "resolve_async"]

    @pytest.mark.parametrize(
        ("include_skills", "expected"),
        [(True, ["ready", "resolve_async"]), (False, ["resolve_async"])],
        ids=["skills", "no-skills"],
    )
    def test_resolve_asking_for_skills_waits_for_the_first_index_build(
        self, monkeypatch, include_skills, expected
    ):
        """The lifespan does not wait for the skills index's first build, so a resolve that
        asks for skills waits for it, within half its soft deadline, before the pipeline."""
        order: list[str] = []
        waits: list[float] = []

        class _PendingIndex:
            index = None

            async def ready(self, *, timeout_s: float) -> None:
                order.append("ready")
                waits.append(timeout_s)

        async def _fake_resolve_async(request, **_kwargs):
            order.append("resolve_async")
            return _stand_in_resolution()

        app = create_app(
            graph=FakeGraph(),
            llm=FakeLLM(),
            sdmx=EMPTY_SDMX,
            generation=FakeGeneration(),
            skills_index=_PendingIndex(),  # ty: ignore[invalid-argument-type]
        )
        with TestClient(app, raise_server_exceptions=True) as client:
            monkeypatch.setattr("search.engine.v1.routes.resolve_async", _fake_resolve_async)
            resp = client.post(
                "/api/search/resolve",
                json={
                    "input": {"kind": "raw_text", "query": "x"},
                    "response_options": {"include_skills": include_skills},
                },
            )

        assert resp.status_code == 200, resp.text
        assert order == expected
        assert all(0 < wait <= settings().request_timeout_s / 2 for wait in waits)

    def test_options_endpoint_refreshes_before_resolve_options_target_runs(self, monkeypatch):
        order: list[str] = []

        class _SpyGeneration(FakeGeneration):
            async def refresh_if_stale(self, *, timeout_s: float = 1.0) -> None:
                order.append("refresh_if_stale")

        def _fake_resolve_options_target(*_args, **_kwargs):
            # Short-circuits before any real population derivation. This
            # test is only about call ORDER, not about building a valid
            # options target (tests/apis/search/test_options_response_cache.py
            # and test_options_surface.py already cover that pipeline).
            order.append("resolve_options_target")
            raise RuntimeError("stand-in: this test asserts call order, never a real response")

        monkeypatch.setattr(
            "search.engine.role_options.resolve_options_target", _fake_resolve_options_target
        )
        app = create_app(
            graph=FakeGraph(),
            llm=FakeLLM(),
            sdmx=EMPTY_SDMX,
            generation=_SpyGeneration(),
            # list_options refuses without a materialise_graph, so this call-order-only test injects one to reach
            # resolve_options_target rather than refusing earlier at that guard.
            materialise_graph=FakeGraph(),
        )
        body = options_request(entities={"observationAbout": ["country/KEN"]}).model_dump(
            by_alias=True, mode="json"
        )
        with TestClient(app, raise_server_exceptions=False) as client:
            client.post("/api/search/options", json=body)

        assert order == ["refresh_if_stale", "resolve_options_target"]


class TestV1GenerationLifespanWiring(shared.TestGenerationLifespanWiring):
    test_a_bad_cache_layers_value_stops_startup = None
    test_injected_generation_reaches_every_lifespan_built_cache_and_registers_it = None

    def test_unconfigured_generation_environment_still_serves_normally(self, monkeypatch):
        """Neither `DFO_GRAPH_GENERATION` nor `DFO_GRAPH_GENERATION_SERVICE`
        set (the common case before the `infra` repository's own grant lands) must never
        fail a request. The real, unmocked shared provider degrades to
        "unknown" and the surface serves normally, mirroring dfo_apis.graph.app's
        own identical test for the resolve door.
        """
        for var in ("DFO_GRAPH_GENERATION", "DFO_GRAPH_GENERATION_SERVICE"):
            monkeypatch.delenv(var, raising=False)

        app = create_app(graph=FakeGraph(), llm=FakeLLM(), sdmx=EMPTY_SDMX)
        with TestClient(app, raise_server_exceptions=True) as client:
            resp = client.get("/api/search/healthz")
        assert resp.status_code == 200, resp.text
