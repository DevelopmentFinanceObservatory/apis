"""Tests client ownership, app lifespan cleanup, offline guards, and generation wiring."""

from __future__ import annotations

import asyncio
import logging
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from google.genai import errors as genai_errors

import dfo_apis.search as dfo_apis_search_package
import dfo_apis.search.retrieval.clients.graph_client as graph_module
import dfo_apis.search.runtime.clients.llm as llm_module
import dfo_data_tools.indexes.skills_index.shared as skills_shared_module
import search as search_package
from dfo_apis.search.models.request import RawTextInput, ResolveRequest
from dfo_apis.search.models.response import Resolution
from dfo_apis.search.retrieval.clients.graph_client import LiveGraphClient
from dfo_apis.search.retrieval.clients.sdmx import LiveSdmxClient
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.errors import LLMInfraError
from dfo_data_tools.indexes.entity_resolution.shared import release_shared
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from dfo_data_tools.platform.generation.fake import FakeGeneration
from search.engine.app import create_app, search_surface
from search.engine.assemble import build_unsupported_part
from search.engine.core import resolve, resolve_async
from search.engine.envelope import make_diagnostics, make_query_echo
from search.engine.spec_build import build_unsupported_definition
from tests.apis.search.binding.test_llm_transport import install_scripted_models
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import EMPTY_SDMX
from tests.apis.search.support._options_fixtures import options_request
from tests.conftest import OfflineContractViolation
from tests.fixtures import FakeGraph, FakeLLM, PinnedDatetime

pytestmark = pytest.mark.usefixtures(
    "common_readings",
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_FAKE_LLM = FakeLLM()

# Captured at import, before `_guard_live_client_construction` swaps it for its refusal.
_REAL_WARM = llm_module.warm


# These queries need the dev-finance fixtures to exercise the data path.
_DEFAULT_SDMX = FakeSdmxClient()


class TestLiveGraphClientToken:
    def test_no_token_sends_no_header(self):
        client = LiveGraphClient(base="http://localhost:9999", token="")
        try:
            assert "x-graph-token" not in client._client._ours._transport._client.headers
        finally:
            client.close()

    def test_token_sent_as_header(self):
        client = LiveGraphClient(base="http://localhost:9999", token="sekrit")
        try:
            assert client._client._ours._transport._client.headers["x-graph-token"] == "sekrit"
        finally:
            client.close()


class TestLiveGraphClientClose:
    def test_close_closes_httpx_client(self):
        client = LiveGraphClient(base="http://localhost:9999")
        httpx_client = client._client._ours._transport._client
        assert not httpx_client.is_closed
        client.close()
        assert httpx_client.is_closed

    def test_close_is_idempotent(self):
        client = LiveGraphClient(base="http://localhost:9999")
        client.close()
        client.close()


class _TrackingGraph(FakeGraph):
    """FakeGraph that records close() calls."""

    def __init__(self):
        super().__init__()
        self.close_count = 0

    def close(self) -> None:
        self.close_count += 1


def _run(query: str, graph=None, sdmx=_DEFAULT_SDMX):
    req = ResolveRequest(input=RawTextInput(query=query))
    with patch("dfo_apis.search.runtime.durable_memo.datetime", PinnedDatetime):
        return asyncio.run(
            resolve_async(req, identity_version="spec1", graph=graph, llm=_FAKE_LLM, sdmx=sdmx)
        )


class _TrackingSdmx(FakeSdmxClient):
    """FakeSdmxClient that records close() calls."""

    def __init__(self):
        super().__init__(observations={}, availability={})
        self.close_count = 0

    def close(self) -> None:
        self.close_count += 1


class TestResolveAsyncLifecycle:
    def test_injected_graph_is_not_closed(self):
        tracking = _TrackingGraph()
        _run("health ODA grants from USA to Ethiopia", graph=tracking)
        assert tracking.close_count == 0

    def test_self_built_graph_is_closed(self):
        closed_instances: list[bool] = []

        class _SpyClient(FakeGraph):
            def __init__(self_inner):
                super().__init__()

            def close(self_inner):
                closed_instances.append(True)

        class _FakeLiveGraphClientClass:
            @staticmethod
            def from_search_settings(*_args, **_kwargs):
                return _SpyClient()

        with patch("search.engine.core.LiveGraphClient", new=_FakeLiveGraphClientClass):
            _run("health ODA grants from USA to Ethiopia", graph=None)

        assert len(closed_instances) == 1

    def test_injected_sdmx_is_not_closed(self):
        tracking = _TrackingSdmx()
        _run("health ODA grants from USA to Ethiopia", graph=FakeGraph(), sdmx=tracking)
        assert tracking.close_count == 0

    def test_self_built_sdmx_is_closed(self):
        closed_instances: list[bool] = []

        class _SpyClient(FakeSdmxClient):
            def __init__(self_inner):
                super().__init__(observations={}, availability={})

            def close(self_inner):
                closed_instances.append(True)

        with patch("search.engine.core.LiveSdmxClient", return_value=_SpyClient()):
            _run("health ODA grants from USA to Ethiopia", graph=FakeGraph(), sdmx=None)

        assert len(closed_instances) == 1

    @pytest.mark.parametrize("raising", ["pipeline", "coverage_snapshot"])
    def test_both_self_built_clients_close_once_when_pipeline_raises(self, monkeypatch, raising):
        """Cleanup when both clients are self-built and the pipeline, or the coverage
        snapshot read before it, raises: the branch a reordering of the two close() calls,
        or an early return or read added ahead of them, would silently break. The shared
        resolvekit is released once too."""
        graph_closes: list[bool] = []
        sdmx_closes: list[bool] = []

        class _SpyGraph(FakeGraph):
            def close(self):
                graph_closes.append(True)

        class _SpySdmx(FakeSdmxClient):
            def __init__(self):
                super().__init__(observations={}, availability={})

            def close(self):
                sdmx_closes.append(True)

        async def _raising_pipeline(request, **_kwargs):
            raise RuntimeError("simulated pipeline failure")
            yield  # pragma: no cover — makes this an async generator function

        class _RaisingCoverage:
            def snapshot(self):
                raise RuntimeError("simulated pipeline failure")

        if raising == "pipeline":
            monkeypatch.setattr("search.engine.core._resolve_pipeline_events", _raising_pipeline)
        else:
            monkeypatch.setattr("search.engine.core.get_coverage_service", _RaisingCoverage)
        released: list[object] = []

        def _release(shared):
            released.append(shared)
            release_shared(shared)

        monkeypatch.setattr("search.engine.core.release_shared", _release)

        class _FakeLiveGraphClientClass:
            @staticmethod
            def from_search_settings(*_args, **_kwargs):
                return _SpyGraph()

        with (
            patch("search.engine.core.LiveGraphClient", new=_FakeLiveGraphClientClass),
            patch("search.engine.core.LiveSdmxClient", return_value=_SpySdmx()),
            pytest.raises(RuntimeError, match="simulated pipeline failure"),
        ):
            _run("health ODA grants from USA to Ethiopia", graph=None, sdmx=None)

        assert graph_closes == [True]
        assert sdmx_closes == [True]
        assert len(released) == 1

    def test_a_setup_failure_closes_the_graph_built_before_it(self):
        """Setup builds the clients one by one, so the first can outlive a failure in the next."""
        closes: list[bool] = []

        class _SpyGraph(FakeGraph):
            def close(self):
                closes.append(True)

        class _FakeLiveGraphClientClass:
            @staticmethod
            def from_search_settings(*_args, **_kwargs):
                return _SpyGraph()

        with (
            patch("search.engine.core.LiveGraphClient", new=_FakeLiveGraphClientClass),
            patch("search.engine.core.LiveSdmxClient", side_effect=RuntimeError("no sdmx")),
            pytest.raises(RuntimeError, match="no sdmx"),
        ):
            _run("health ODA grants from USA to Ethiopia", graph=None, sdmx=None)

        assert closes == [True]

    def test_a_client_that_fails_to_close_skips_no_cleanup_and_keeps_the_failure(self, monkeypatch):
        sdmx_closes: list[bool] = []
        released: list[object] = []

        class _FailingGraph(FakeGraph):
            def close(self):
                raise ValueError("close failed")

        class _SpySdmx(FakeSdmxClient):
            def __init__(self):
                super().__init__(observations={}, availability={})

            def close(self):
                sdmx_closes.append(True)

        class _FakeLiveGraphClientClass:
            @staticmethod
            def from_search_settings(*_args, **_kwargs):
                return _FailingGraph()

        async def _raising_pipeline(request, **_kwargs):
            raise RuntimeError("simulated pipeline failure")
            yield  # pragma: no cover — makes this an async generator function

        def _release(shared):
            released.append(shared)
            release_shared(shared)

        monkeypatch.setattr("search.engine.core._resolve_pipeline_events", _raising_pipeline)
        monkeypatch.setattr("search.engine.core.release_shared", _release)
        with (
            patch("search.engine.core.LiveGraphClient", new=_FakeLiveGraphClientClass),
            patch("search.engine.core.LiveSdmxClient", return_value=_SpySdmx()),
            pytest.raises(RuntimeError, match="simulated pipeline failure"),
        ):
            _run("health ODA grants from USA to Ethiopia", graph=None, sdmx=None)

        assert sdmx_closes == [True]
        assert len(released) == 1


def _stand_in_resolution() -> Resolution:
    """A one-part resolution standing in for `resolve_async`'s, for tests of what runs
    before it."""
    echo = make_query_echo("x", extract_skipped=True)
    diag = make_diagnostics("test-build", [], {}, 0)
    shape = {"kind": "statvar_schema", "population_type": "sh1"}
    definition = build_unsupported_definition(
        shape, [], identity_version="spec1", entities=None, requested_window=None
    )
    part = build_unsupported_part(
        "unit_request_unsupported",
        "/identity/facets/unit",
        "not reached: this response is a stand-in for ordering only",
        definition,
        variable_text="x",
        warnings=[],
    )
    return Resolution(query_echo=echo, diagnostics=diag, parts=[part])


@pytest.mark.parametrize(
    "root_logger",
    [search_package.__name__, dfo_apis_search_package.__name__],
    ids=lambda name: name,
)
def test_lifespan_leaves_the_search_logger_to_propagate_to_root(root_logger: str):
    """Records from both Search trees (`search.*` and `dfo_apis.search.*`) reach the root
    JSON handler that `log-config.json` installs; the config sets a level on both roots."""
    app = create_app(graph=FakeGraph(), llm=FakeLLM(), sdmx=EMPTY_SDMX)
    with TestClient(app):
        pass

    search_log = logging.getLogger(root_logger)
    assert not search_log.handlers
    assert search_log.propagate is True


@pytest.mark.parametrize(
    ("url", "warnings"), [("", 1), ("https://parser.example", 0)], ids=["unset", "set"]
)
def test_startup_warns_once_when_the_fallback_reads_every_query(
    monkeypatch, caplog, url: str, warnings: int
):
    monkeypatch.setattr(settings(), "parser_service_url", url)
    with (
        caplog.at_level(logging.WARNING),
        TestClient(create_app(graph=FakeGraph(), llm=FakeLLM(), sdmx=EMPTY_SDMX)),
    ):
        pass
    said = [r for r in caplog.records if "SEARCH_PARSER_SERVICE_URL" in r.getMessage()]
    assert [record.levelno for record in said] == [logging.WARNING] * warnings


class TestLifespanWarm:
    """Lifespan calls llm.warm() when no LLM is injected; re-raises on failure."""

    def test_warm_called_when_no_llm_injected(self):
        app = create_app(graph=FakeGraph(), sdmx=EMPTY_SDMX)  # llm=None triggers warm
        # The lifespan builds the process's own LLM(memo=...) right after
        # warm(); this test asserts on warm, so the constructor is stubbed
        # as well.
        with (
            patch("dfo_apis.search.runtime.clients.llm.warm", new_callable=AsyncMock) as mock_warm,
            patch("search.engine.app.LLM") as mock_llm,
            TestClient(app),
        ):
            mock_warm.assert_awaited_once()
        mock_llm.assert_called_once()

    def test_warm_not_called_when_llm_injected(self):
        app = create_app(graph=FakeGraph(), llm=FakeLLM(), sdmx=EMPTY_SDMX)
        with (
            patch("dfo_apis.search.runtime.clients.llm.warm", new_callable=AsyncMock) as mock_warm,
            TestClient(app),
        ):
            mock_warm.assert_not_called()

    def test_boot_fails_on_missing_gemini_key(self):
        app = create_app(graph=FakeGraph(), sdmx=EMPTY_SDMX)  # llm=None triggers warm
        with (
            patch(
                "dfo_apis.search.runtime.clients.llm.warm",
                new_callable=AsyncMock,
                side_effect=LLMInfraError("GEMINI_API_KEY is required"),
            ),
            pytest.raises(LLMInfraError),
            TestClient(app, raise_server_exceptions=True),
        ):
            pass  # Startup should raise before reaching here

    @pytest.mark.parametrize(
        ("outcome", "starts"),
        [
            (genai_errors.ClientError(400, {"error": {"status": "INVALID_ARGUMENT"}}), False),
            (genai_errors.ServerError(503, {"error": {"status": "UNAVAILABLE"}}), True),
        ],
        ids=["rejected", "unavailable"],
    )
    def test_the_key_check_beside_startup_fails_only_a_rejected_key(
        self, monkeypatch: pytest.MonkeyPatch, outcome: Exception, starts: bool
    ):
        """The real check, run as a task beside startup, against a scripted Gemini."""
        monkeypatch.setattr(llm_module, "warm", _REAL_WARM)
        models = install_scripted_models(monkeypatch, outcome)
        app = create_app(graph=FakeGraph(), sdmx=EMPTY_SDMX)  # llm=None triggers warm
        with patch("search.engine.app.LLM") as mock_llm:
            if starts:
                with TestClient(app):
                    pass
            else:
                with pytest.raises(LLMInfraError), TestClient(app):
                    pass

        assert len(models.models) == 1
        assert mock_llm.called is starts


class TestLifespanClientOwnership:
    """The lifespan builds and closes only clients the caller does not inject."""

    def test_self_built_sdmx_is_built_once_and_closed_once(self):
        built: list[bool] = []
        closed: list[bool] = []

        class _SpySdmx:
            def __init__(self):
                built.append(True)

            def close(self):
                closed.append(True)

        with (
            patch("search.engine.app.LiveSdmxClient", side_effect=_SpySdmx),
            TestClient(create_app(graph=FakeGraph(), llm=FakeLLM())),
        ):
            pass

        assert built == [True]
        assert closed == [True]

    def test_injected_sdmx_is_never_built_or_closed(self):
        with (
            patch("search.engine.app.LiveSdmxClient") as mock_sdmx,
            TestClient(create_app(graph=FakeGraph(), llm=FakeLLM(), sdmx=EMPTY_SDMX)),
        ):
            pass

        mock_sdmx.assert_not_called()

    def test_self_built_graph_is_built_once_and_closed_once(self):
        built: list[bool] = []
        closed: list[bool] = []

        class _SpyGraph:
            def __init__(self, **kwargs):
                built.append(True)

            def close(self):
                closed.append(True)

            def stats(self):
                return {}

            def clear(self):
                pass

        class _FakeLiveGraphClientClass:
            """Stands in for the real `LiveGraphClient` name, exposing only
            the one classmethod `search.engine.app`'s lifespan calls, so a
            `patch(..., side_effect=...)` on the bare constructor (never
            called directly) cannot intercept it."""

            @staticmethod
            def from_search_settings(*_args, **_kwargs):
                return _SpyGraph()

        with (
            patch("search.engine.app.LiveGraphClient", new=_FakeLiveGraphClientClass),
            TestClient(create_app(llm=FakeLLM(), sdmx=EMPTY_SDMX)),
        ):
            pass

        assert built == [True]
        assert closed == [True]

    def test_injected_graph_is_never_built_or_closed(self):
        with (
            patch("search.engine.app.LiveGraphClient") as mock_graph,
            TestClient(create_app(graph=FakeGraph(), llm=FakeLLM(), sdmx=EMPTY_SDMX)),
        ):
            pass

        mock_graph.assert_not_called()

    def test_self_built_rate_cache_is_built_once_when_not_injected(self):
        built: list[bool] = []

        class _SpyRateCache:
            def __init__(self):
                built.append(True)

        with (
            patch("search.engine.app.RateTableCache", side_effect=_SpyRateCache),
            TestClient(create_app(graph=FakeGraph(), llm=FakeLLM(), sdmx=EMPTY_SDMX)),
        ):
            pass

        assert built == [True]

    def test_injected_rate_cache_is_never_built(self):
        with (
            patch("search.engine.app.RateTableCache") as mock_rate_cache,
            TestClient(
                create_app(
                    graph=FakeGraph(),
                    llm=FakeLLM(),
                    sdmx=EMPTY_SDMX,
                    rate_cache=RateTableCache(),
                )
            ),
        ):
            pass

        mock_rate_cache.assert_not_called()


@pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "_isolated_singleton",
)
class TestSkillsIndexLifespanOwnership:
    """The lifespan releases its shared skills index and refresh task; injected indexes stay caller-owned.

    Each test resets the process-wide singleton to isolate its reference count."""

    @pytest.fixture
    def _isolated_singleton(self):
        skills_shared_module.singleton.force_reset()

    def test_self_acquired_skills_index_releases_its_refresh_task_on_shutdown(self):
        import search.engine.app as app_module
        from dfo_data_tools.indexes.skills_index.shared import (
            acquire_shared_index as real_acquire_shared_index,
        )

        captured: dict = {}

        async def _spy_acquire_shared_index(*, graph, **kwargs):
            shared = await real_acquire_shared_index(graph=graph, **kwargs)
            captured["shared"] = shared
            return shared

        with (
            patch.object(app_module, "acquire_shared_index", _spy_acquire_shared_index),
            TestClient(create_app(graph=FakeGraph(), llm=FakeLLM(), sdmx=EMPTY_SDMX)),
        ):
            assert "shared" in captured

        # release_shared_index (the lifespan's own `finally`) cancelled and
        # awaited the background refresh task before this block exits -- it
        # must not be left pending after shutdown.
        assert captured["shared"]._task.done()

    def test_warm_failure_still_releases_the_skills_index(self):
        """A lifespan whose warm() raises still runs the `finally` that
        releases every resource acquired before the failure, the skills
        index included. Asserts on the released state directly (the
        singleton back at refcount 0, its background task done) rather than
        on a call count, since a release call that raced the task teardown
        would still leave a pending task undetected.
        """
        import search.engine.app as app_module
        from dfo_data_tools.indexes.skills_index.shared import (
            acquire_shared_index as real_acquire_shared_index,
        )

        captured: dict = {}

        async def _spy_acquire_shared_index(*, graph, **kwargs):
            shared = await real_acquire_shared_index(graph=graph, **kwargs)
            captured["shared"] = shared
            return shared

        app = create_app(graph=FakeGraph(), sdmx=EMPTY_SDMX)  # llm=None triggers warm
        with (
            patch.object(app_module, "acquire_shared_index", _spy_acquire_shared_index),
            patch(
                "dfo_apis.search.runtime.clients.llm.warm",
                new_callable=AsyncMock,
                side_effect=LLMInfraError("GEMINI_API_KEY is required"),
            ),
            pytest.raises(LLMInfraError),
            TestClient(app, raise_server_exceptions=True),
        ):
            pass  # Startup should raise before reaching here

        assert "shared" in captured
        assert captured["shared"]._task.done()
        assert skills_shared_module.singleton._instance is None
        assert skills_shared_module.singleton._refcount == 0

    def test_injected_skills_index_is_never_acquired_or_released(self):
        import search.engine.app as app_module

        def _fail_acquire(*_args, **_kwargs):
            raise AssertionError("acquire_shared_index must not run when skills_index is injected")

        def _fail_release(*_args, **_kwargs):
            raise AssertionError("release_shared_index must not run when skills_index is injected")

        sentinel = object()
        with (
            patch.object(app_module, "acquire_shared_index", _fail_acquire),
            patch.object(app_module, "release_shared_index", _fail_release),
            TestClient(
                create_app(
                    graph=FakeGraph(),
                    llm=FakeLLM(),
                    sdmx=EMPTY_SDMX,
                    skills_index=sentinel,  # type: ignore[arg-type]
                )
            ),
        ):
            pass


class TestResolveLoopSafe:
    """Pins sync `resolve()` both outside and inside an event loop."""

    def _patch_async(self, monkeypatch, sentinel):
        async def fake_resolve_async(request, *, identity_version):
            assert identity_version == "spec1"
            return sentinel

        monkeypatch.setattr("search.engine.core.resolve_async", fake_resolve_async)

    def test_standalone_call(self, monkeypatch):
        sentinel = object()
        self._patch_async(monkeypatch, sentinel)
        req = ResolveRequest(input=RawTextInput(query="x"))
        assert resolve(req) is sentinel

    def test_call_from_running_loop(self, monkeypatch):
        sentinel = object()
        self._patch_async(monkeypatch, sentinel)
        req = ResolveRequest(input=RawTextInput(query="x"))

        async def driver():
            # Mimics Langfuse calling the sync task from inside its loop.
            return resolve(req)

        assert asyncio.run(driver()) is sentinel


class TestOfflineContractGuardFires:
    """Control tests prove the offline guard raises when a live client is missing."""

    def test_missing_sdmx_injection_raises_offline_contract_violation(self):
        req = ResolveRequest(input=RawTextInput(query="health ODA grants from USA to Ethiopia"))
        with pytest.raises(OfflineContractViolation, match="LiveSdmxClient"):
            asyncio.run(
                resolve_async(req, identity_version="spec1", graph=FakeGraph(), llm=_FAKE_LLM)
            )

    def test_transport_guard_blocks_outbound_http(self):
        transport = httpx.HTTPTransport()
        with pytest.raises(OfflineContractViolation):
            transport.handle_request(httpx.Request("GET", "http://127.0.0.1:9/"))


class TestGenerationLifespanWiring:
    """The lifespan passes one generation provider to eight caches and unregisters them."""

    _EXPECTED_REGISTERED_NAMES = (
        "search.admission",
        "search.conversion_catalogue",
        "search.default_place_scope",
        "search.entity_resolver",
        "search.graph_client",
        "search.materialise_sdmx",
        "search.options_population_memo",
        "search.options_response_cache",
        "search.response_cache",
        "search.response_cache_memo",
        "search.sdmx",
    )

    def test_a_bad_cache_layers_value_stops_startup(self, monkeypatch):
        monkeypatch.setenv("DFO_SEARCH_CACHE_LAYERS", "Reduced")
        import search.engine.app as app_module

        monkeypatch.setattr(app_module, "LiveSdmxClient", LiveSdmxClient)
        lifespan = search_surface(
            llm=FakeLLM(),
            skills_index=object(),  # type: ignore[arg-type], startup stops before it is read
            generation=FakeGeneration(token="gen-a"),
        ).lifespan
        assert lifespan is not None

        async def _body() -> None:
            async with lifespan(FastAPI()):
                pass

        with pytest.raises(ValueError, match="DFO_SEARCH_CACHE_LAYERS"):
            asyncio.run(_body())

    @pytest.mark.parametrize("layers", ["all", "reduced"])
    def test_injected_generation_reaches_every_lifespan_built_cache_and_registers_it(
        self, monkeypatch, layers
    ):
        """Seven caches, the response cache, its part memo and the process's facet profile
        cache share the injected generation provider, and the default place scope's process-wide memo and the conversion
        catalogue's reload register on it. All eleven registrations clear when the lifespan
        exits. Reduced cache layers build no part memo, so it never registers."""
        monkeypatch.setenv("DFO_SEARCH_CACHE_LAYERS", layers)
        expected_names = tuple(
            name
            for name in self._EXPECTED_REGISTERED_NAMES
            if layers == "all" or name != "search.response_cache_memo"
        )
        fake = FakeGeneration(token="gen-a")
        captured: dict[str, object] = {}

        def _spy(name: str, real_cls: type):
            class _Spy(real_cls):  # type: ignore[misc,valid-type]
                def __init__(self, *args, **kwargs):
                    super().__init__(*args, **kwargs)
                    captured[name] = self

            return _Spy

        import search.engine.app as app_module

        monkeypatch.setattr(
            app_module, "LiveGraphClient", _spy("graph_client", graph_module.LiveGraphClient)
        )
        # CachingSdmxClient wraps LiveSdmxClient, so this overrides it from
        # the offline-guard's raiser back to the real class, letting the
        # wrapper it feeds actually construct.
        monkeypatch.setattr(app_module, "LiveSdmxClient", LiveSdmxClient)
        monkeypatch.setattr(
            app_module, "CachingSdmxClient", _spy("sdmx", app_module.CachingSdmxClient)
        )
        monkeypatch.setattr(
            app_module,
            "OptionsResponseCache",
            _spy("options_response_cache", app_module.OptionsResponseCache),
        )
        monkeypatch.setattr(
            app_module,
            "OptionsPopulationMemo",
            _spy("options_population_memo", app_module.OptionsPopulationMemo),
        )
        monkeypatch.setattr(
            app_module, "EntityResolver", _spy("entity_resolver", app_module.EntityResolver)
        )
        monkeypatch.setattr(app_module, "Admission", _spy("admission", app_module.Admission))
        build_materialise_sdmx_client = app_module.build_materialise_sdmx_client

        def _spy_materialise_sdmx(**kwargs):
            captured["materialise_sdmx"] = built = build_materialise_sdmx_client(**kwargs)
            return built

        monkeypatch.setattr(app_module, "build_materialise_sdmx_client", _spy_materialise_sdmx)
        acquire_shared_profiles = app_module.acquire_shared_profiles
        release_shared_profiles = app_module.release_shared_profiles
        released: list[object] = []

        def _spy_profiles(**kwargs):
            captured["profiles"] = held = acquire_shared_profiles(**kwargs)
            return held

        def _spy_release(held) -> None:
            released.append(held)
            release_shared_profiles(held)

        monkeypatch.setattr(app_module, "acquire_shared_profiles", _spy_profiles)
        monkeypatch.setattr(app_module, "release_shared_profiles", _spy_release)

        surface = search_surface(
            llm=FakeLLM(),
            skills_index=object(),  # type: ignore[arg-type], never acquired/built, see below
            generation=fake,
        )
        lifespan = surface.lifespan
        assert lifespan is not None  # search_surface() always sets one

        async def _body() -> None:
            async with lifespan(FastAPI()):
                assert set(captured) == {
                    "graph_client",
                    "sdmx",
                    "materialise_sdmx",
                    "options_response_cache",
                    "options_population_memo",
                    "entity_resolver",
                    "admission",
                    "profiles",
                }
                for name, built in captured.items():
                    if name == "sdmx":
                        # CachingSdmxClient itself holds no `_generation`.
                        # It threads the provider into its own inner
                        # `SingleFlightCache` store instead (sdmx_cache.py's
                        # own docstring).
                        assert built._series_cache._generation is fake, name
                        continue
                    if name in ("options_response_cache", "options_population_memo"):
                        # Same shape as sdmx above: the provider lives on
                        # the inner `SingleFlightCache` store.
                        assert built._cache._generation is fake, name
                        continue
                    if name == "profiles":
                        # The process's shared profile cache, acquired under this generation.
                        assert built.generation is fake, name
                        continue
                    assert built._generation is fake, name
                assert fake.registered_names() == expected_names
            # Every registration is closed on lifespan exit. A forgotten
            # unregister would leave a later, unrelated lifespan colliding
            # on these same stable names against this same shared fake.
            assert fake.registered_names() == ()
            assert released == [captured["profiles"]]

        asyncio.run(_body())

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
