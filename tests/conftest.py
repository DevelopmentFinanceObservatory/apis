"""Suite-wide fixtures."""

import asyncio
import contextlib
import importlib
import importlib.util
import os
import shutil
import sys
import tempfile
import time
from collections.abc import Callable, Iterator
from concurrent import futures
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import patch

import httpx
import pytest
import uvloop

import dfo_data_tools.indexes.binding.release as release_context_module
import dfo_data_tools.indexes.origin_catalogue.serving.service as catalogue_service_module
import dfo_data_tools.platform.runtime.heap as heap_module
from dfo_apis.stores.specs.issued import admitting
from dfo_data_tools.indexes.binding.catalogue import bind_catalogue as _bind
from dfo_data_tools.indexes.binding.catalogue import bound_catalogue, unbind_catalogue
from dfo_data_tools.indexes.binding.release import URI_ENV_VAR, bound_release, bound_served_release
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import Catalogue
from dfo_data_tools.indexes.statvar_members.cache import shared_enumerator
from dfo_data_tools.materialise.reads import place_scope
from dfo_data_tools.release.serving.service import (
    Release,
    get_release_service,
    reset_release_service,
)
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import (
    FakeCatalogue,
    fake_catalogue_service,
)
from tests.data_tools.release.support import build_session_release
from tests.file_shards import (  # noqa: F401  (hooks pytest collects here)
    pytest_addoption,
    pytest_collect_file,
    pytest_sessionstart,
)
from tests.llm_miss_guard import (  # noqa: F401  (hooks pytest collects here)
    pytest_runtest_makereport,
    pytest_runtest_setup,
)

if TYPE_CHECKING:
    from dfo_apis.search.runtime.config import SearchSettings
    from dfo_data_tools.indexes.entity_resolution.shared import SharedResolver

# Set at import time because tests build surfaces during collection, and unconditionally, so no test
# opens a release a developer's environment names.
_SESSION_RELEASE_DIR = Path(tempfile.mkdtemp(prefix="session-graph-release-"))
os.environ[URI_ENV_VAR] = (_SESSION_RELEASE_DIR / "releases").as_uri()
os.environ.setdefault("DFO_PUBLIC_SITE_URL", "https://site.example")
# The startup freeze's full collection is slow over a test worker's large heap. The freeze tests
# turn it on.
os.environ["DFO_FREEZE_HEAP"] = "false"
# The recorded bind fixtures are Gemini's and no test has a TypeSafe key. Set unconditionally, so a
# developer's SEARCH_BINDER does not reach the tests.
os.environ["SEARCH_BINDER"] = "gemini"

# Surfaces and test modules acquire these services and read the code index during collection, so
# they are in place for the whole session.
_session_services = ExitStack()
_session_release: Release | None = None


def _use_the_chosen_event_loop() -> None:
    """`DFO_TEST_LOOP` is `uvloop` (default, as the server runs) or `asyncio`."""
    chosen = os.environ.get("DFO_TEST_LOOP", "uvloop")
    if chosen == "uvloop":
        asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())
    elif chosen != "asyncio":
        raise pytest.UsageError(f"DFO_TEST_LOOP is {chosen!r}; it takes 'asyncio' or 'uvloop'")


def pytest_configure(config: pytest.Config) -> None:
    _use_the_chosen_event_loop()
    config.addinivalue_line(
        "markers",
        "unbound_release: runs with no graph release bound, opting out of "
        "`_bound_fixture_index_release`",
    )
    _session_services.enter_context(
        catalogue_service_module.singleton.poisoned_for_test(fake_catalogue_service())
    )
    build_session_release(os.environ[URI_ENV_VAR])
    _session_services.enter_context(admitting("spec1"))
    global _session_release
    _session_release = _session_services.enter_context(bound_served_release(get_release_service()))


def pytest_unconfigure(config: pytest.Config) -> None:
    _session_services.close()
    reset_release_service()
    shutil.rmtree(_SESSION_RELEASE_DIR, ignore_errors=True)


class OfflineContractViolation(RuntimeError):
    """A test reached real network transport or a live client. Not an `AssertionError`, so it is not
    taken for a failed expectation.
    """


def _refuse_sync_request(self: httpx.HTTPTransport, request: httpx.Request) -> httpx.Response:
    raise OfflineContractViolation(
        f"outbound request to {request.url} reached {type(self).__module__}."
        f"{type(self).__name__}.handle_request. "
        "Offline tests must not make real HTTP calls; use httpx.MockTransport, an ASGI "
        "TestClient, or an injected client double instead."
    )


async def _refuse_async_request(
    self: httpx.AsyncHTTPTransport, request: httpx.Request
) -> httpx.Response:
    raise OfflineContractViolation(
        f"outbound request to {request.url} reached {type(self).__module__}."
        f"{type(self).__name__}.handle_async_request. Offline tests must not make real HTTP calls; use "
        "httpx.MockTransport, an ASGI TestClient, or an injected client double instead."
    )


@pytest.fixture(autouse=True)
def _guard_outbound_http(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch):
    """Catches unknown clients and bare HTTP calls in every test not marked `live`. MockTransport
    and ASGITransport stay usable.
    """
    if request.node.get_closest_marker("live"):
        yield
        return
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", _refuse_sync_request)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", _refuse_async_request)
    # The TypeSafe SDK sends over httpx2, a separate package.
    with contextlib.suppress(ImportError):
        import httpx2

        monkeypatch.setattr(httpx2.HTTPTransport, "handle_request", _refuse_sync_request)
        monkeypatch.setattr(
            httpx2.AsyncHTTPTransport, "handle_async_request", _refuse_async_request
        )
    yield


# Modules whose fallback client constructors are patched.
_GUARDED_MODULES: tuple[str, ...] = ("search.engine.core", "search.engine.app")


_LIVE_CLIENT_TARGETS: list[tuple[str, str]] = [
    (
        "search.engine.core.LiveSdmxClient",
        "sdmx=FakeSdmxClient(observations={}, availability={})",
    ),
    ("search.engine.core.LiveGraphClient", "graph=FakeGraph()"),
    ("search.engine.core.LLM", "llm=FakeLLM()"),
    (
        "search.engine.app.LiveSdmxClient",
        "sdmx=FakeSdmxClient(observations={}, availability={})",
    ),
    ("search.engine.app.LiveGraphClient", "graph=FakeGraph()"),
    ("search.engine.app.LLM", "llm=FakeLLM()"),
    ("search.engine.app._llm_mod.warm", "llm=FakeLLM()"),
]


def _unimportable_guarded_modules() -> tuple[str, ...]:
    absent = []
    for module in _GUARDED_MODULES:
        try:
            importlib.import_module(module)
        except ImportError:
            absent.append(module)
    return tuple(absent)


# Settings are built at import and require SEARCH_GRAPH_BASE. The placeholder is removed again so
# the live tests' gate, read at their import, sees only the caller's environment.
_OFFLINE_GRAPH_BASE = "https://graph.offline.invalid"
_placeholder_graph_base = "SEARCH_GRAPH_BASE" not in os.environ
if _placeholder_graph_base:
    os.environ["SEARCH_GRAPH_BASE"] = _OFFLINE_GRAPH_BASE
try:
    _UNIMPORTABLE_GUARDED_MODULES = _unimportable_guarded_modules()
finally:
    if _placeholder_graph_base:
        del os.environ["SEARCH_GRAPH_BASE"]
_UNGUARDABLE_PREFIXES = tuple(f"{module}." for module in _UNIMPORTABLE_GUARDED_MODULES)


def _refuse(target: str, fix: str):
    """Also attached as `from_search_settings`, for factory-based construction."""

    def _raise(*_args, **_kwargs):
        raise OfflineContractViolation(
            f"{target} was reached with no client injected. Pass {fix} instead."
        )

    _raise.from_search_settings = _raise
    return _raise


@pytest.fixture(autouse=True)
def _offline_graph_base(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """A fresh `SearchSettings()` and a subprocess importing the engine both need the value."""
    if request.node.get_closest_marker("live") or "SEARCH_GRAPH_BASE" in os.environ:
        return
    monkeypatch.setenv("SEARCH_GRAPH_BASE", _OFFLINE_GRAPH_BASE)


_NO_MEMORY_LIMIT = Path("/nonexistent/dfo-apis-tests/memory-limit")


@pytest.fixture(autouse=True)
def _unknown_memory_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """No test reads the memory of the machine it runs on; one that wants a limit patches its own."""
    if importlib.util.find_spec("fastapi") is None:
        return
    monkeypatch.setattr(
        "dfo_apis.datasets.runtime.config.CGROUP_MEMORY_LIMITS", (_NO_MEMORY_LIMIT / "memory.max",)
    )
    monkeypatch.setattr("dfo_apis.datasets.runtime.config.MEMINFO", _NO_MEMORY_LIMIT / "meminfo")


@pytest.fixture(autouse=True)
def _offline_decision_model(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch):
    """Answers the house move's questions at 0.1 each, so the move stands. Tests marked `live` ask
    the Decisions API.
    """
    if request.node.get_closest_marker("live"):
        return
    try:
        from dfo_apis.search.binding.binders.gemini.decision import DecisionAnswers
        from search.engine.region import phase_rank_bind
    except ImportError:
        return

    async def decide(state, questions, *, settings, deadline=None) -> DecisionAnswers:
        return DecisionAnswers(nouls=dict.fromkeys(questions, 0.1), input_tokens=0, ms=0)

    monkeypatch.setattr(phase_rank_bind, "decide", decide)


@pytest.fixture(autouse=True)
def _guard_live_client_construction():
    """Make omitted live-client injections fail at construction. Nested patches must use `new=` or
    `return_value=`, not `autospec=True`, since the patched attribute is this guard.
    """
    with ExitStack() as stack:
        for target, fix in _LIVE_CLIENT_TARGETS:
            if target.startswith(_UNGUARDABLE_PREFIXES):
                continue
            stack.enter_context(patch(target, new=_refuse(target, fix)))
        yield


@pytest.fixture(autouse=True)
def _close_datasets_clients() -> Iterator[None]:
    yield
    factories = sys.modules.get("tests.apis.datasets._app_factories")
    if factories is not None:
        factories.close_open_clients()


@pytest.fixture(autouse=True)
def _pin_request_day(request: pytest.FixtureRequest) -> Iterator[None]:
    """The response cache keys hold the request day, so a run across midnight UTC would key one
    request twice.
    """
    if request.node.get_closest_marker("live") or "search.engine.core" not in sys.modules:
        yield
        return
    from tests.fixtures import PinnedDatetime

    with patch("dfo_apis.search.runtime.request_clock.datetime", PinnedDatetime):
        yield


@pytest.fixture(autouse=True)
def _fresh_family_memo() -> Iterator[None]:
    """Tests that replace `index_family` must read their own families."""
    measure_families = sys.modules.get("dfo_apis.search.families.values.measure_families")
    if measure_families is not None:
        measure_families.clear_family_memo()
    yield


@pytest.fixture(autouse=True)
def _fresh_parser_breaker() -> Iterator[None]:
    """No test may find the parser circuit breaker opened by another's failed calls."""
    parser_service = sys.modules.get("dfo_apis.search.runtime.clients.parser_service")
    if parser_service is None:
        yield
        return
    shared = parser_service.BREAKER
    parser_service.BREAKER = parser_service.ParserBreaker()
    try:
        yield
    finally:
        parser_service.BREAKER = shared


@pytest.fixture(autouse=True)
def _fresh_member_groups() -> Iterator[None]:
    """No test may read a member group another test's graph double resolved under the same stamp
    key.
    """
    shared_enumerator().clear()
    yield


@pytest.fixture(autouse=True)
def _fresh_heap() -> Iterator[None]:
    """So a freeze assertion does not depend on test order."""
    _release_heap()
    yield
    _release_heap()


def _release_heap() -> None:
    if heap_module.freezers:
        heap_module.freezers = 1
        heap_module.unfreeze_heap()
    heap_module.due = False
    heap_module.last_freeze = 0.0


@pytest.fixture(autouse=True)
def _release_route_functions() -> Iterator[None]:
    """FastAPI's classification caches key on the route function, whose closure holds the app's
    dependencies, so each app would stay in memory until the worker ends.
    """
    yield
    if importlib.util.find_spec("fastapi") is None:
        return
    import fastapi.dependencies.models as fastapi_models

    for cached in (
        fastapi_models._is_gen_callable_cached,
        fastapi_models._is_async_gen_callable_cached,
        fastapi_models._is_coroutine_callable_cached,
    ):
        cached.cache_clear()


@pytest.fixture(autouse=True)
def _fresh_default_scope_memo() -> Iterator[None]:
    """No test may read a default place scope another test settled."""
    _settle_default_scopes()
    yield
    _settle_default_scopes()


def _settle_default_scopes() -> None:
    """A flight leaves `place_scope.flights` before it resolves, so a finished one still listed is a
    leak.
    """
    deadline = time.monotonic() + 10
    while flights := list(place_scope.flights.values()):
        pending = [flight for flight in flights if not flight.done()]
        assert pending, f"finished flights left in place_scope._flights: {flights}"
        assert time.monotonic() < deadline, "availability reads in flight never ended"
        futures.wait(pending, timeout=1)
    place_scope.clear_memo()


@pytest.fixture(autouse=True)
def _bound_fake_catalogue() -> Iterator[None]:
    """`FakeCatalogue` admits everything."""
    with bound_catalogue(FakeCatalogue()):
        yield


@pytest.fixture(scope="session")
def _fixture_index_release() -> Release:
    assert _session_release is not None
    return _session_release


@pytest.fixture(autouse=True)
def _bound_fixture_index_release(request: pytest.FixtureRequest) -> Iterator[None]:
    """A surface's request scope binds over this one."""
    if request.node.get_closest_marker("unbound_release"):
        token = release_context_module.BOUND.set(None)
        try:
            yield
        finally:
            release_context_module.BOUND.reset(token)
        return
    with bound_release(request.getfixturevalue("_fixture_index_release")):
        yield


@pytest.fixture
def bind_catalogue() -> Iterator[Callable[[Catalogue], None]]:
    tokens = []

    def _install(catalogue: Catalogue) -> None:
        tokens.append(_bind(catalogue))

    yield _install
    for token in reversed(tokens):
        unbind_catalogue(token)


@pytest.fixture
def serve_catalogue() -> Iterator[Callable[[Catalogue], None]]:
    """A surface built afterwards binds the catalogue on every request."""
    with ExitStack() as stack:

        def install(catalogue: Catalogue) -> None:
            stack.enter_context(
                catalogue_service_module.singleton.poisoned_for_test(
                    fake_catalogue_service(catalogue)
                )
            )

        yield install


@pytest.fixture
def published_catalogue_uri(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """For code that builds its own catalogue service, such as a subprocess."""
    from tests.data_tools.indexes.origin_catalogue.support import publish_sample

    uri = f"file://{tmp_path / 'origin-catalogue'}"
    publish_sample(uri)
    monkeypatch.setenv("ORIGIN_CATALOGUE_URI", uri)
    return uri


@pytest.fixture
def search_settings(monkeypatch: pytest.MonkeyPatch) -> "Callable[..., SearchSettings]":
    """Each call layers onto current settings. Observation and scope window overrides are installed
    first, so the capability version sees them. The import is lazy for installs without the
    engine.
    """

    def _install(**overrides: object) -> "SearchSettings":
        from dfo_apis.search.models.terms import scope_window
        from dfo_apis.search.models.terms.scope_window import ScopeWindowSettings
        from dfo_apis.search.runtime import config, observation_settings
        from dfo_apis.search.runtime.config import SearchSettings
        from dfo_apis.search.runtime.observation_settings import ObservationSettings

        shared_overrides: set[str] = set()
        for module, cls, current in (
            (observation_settings, ObservationSettings, observation_settings.observation_settings),
            (scope_window, ScopeWindowSettings, scope_window.scope_window_settings),
        ):
            module_overrides = {k: v for k, v in overrides.items() if k in cls.model_fields}
            if module_overrides:
                monkeypatch.setattr(
                    module,
                    "SETTINGS",
                    cls.model_validate({**current().model_dump(), **module_overrides}),
                )
                shared_overrides.update(module_overrides)
        search_overrides = {k: v for k, v in overrides.items() if k not in shared_overrides}
        base = config.settings().model_dump(exclude={"capability_version_override", "jev_api_key"})
        updated = SearchSettings.model_validate({**base, **search_overrides})
        monkeypatch.setattr(config, "SETTINGS", updated)
        return updated

    return _install


@pytest.fixture(scope="session", autouse=True)
def _shared_resolvekit_pack(
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator["SharedResolver | None"]:
    """Yields None when resolvekit is absent; other import errors propagate."""
    try:
        from dfo_data_tools.indexes.entity_resolution.shared import acquire_shared, release_shared
    except ModuleNotFoundError as exc:
        if exc.name != "resolvekit" and not (exc.name or "").startswith("resolvekit."):
            raise
        yield None
        return
    cache_dir = tmp_path_factory.mktemp("entity_resolution_shared")
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setenv("RESOLVEKIT_CACHE_DIR", str(cache_dir))
    monkeypatch.setenv("RESOLVEKIT_OFFLINE", "1")
    shared = acquire_shared(cache_dir=cache_dir)
    yield shared
    release_shared(shared)
    monkeypatch.undo()


@pytest.fixture(scope="session", autouse=True)
def _loaded_identity_rules() -> None:
    """The load takes over a second, once a process, and would otherwise count inside the first
    test's time bound.
    """
    try:
        from dfo_apis.stores.specs.runtime import runtime_rules
    except ModuleNotFoundError as exc:
        if exc.name != "dfo_apis":
            raise
        return
    runtime_rules()


def minimal_spec(spec_id: str = "s1") -> dict:
    return {
        "spec_id": spec_id,
        "definition": {
            "schema_version": 1,
            "spec_id": spec_id,
            "identity": {
                "identity_version": "spec1",
                "shape": {"kind": "statvar_schema", "population_type": "sh1"},
                "slots": [],
                "entities": {},
                "requested_window": {"kind": "all"},
            },
        },
        "resolved": {
            "shape": {
                "shape_id": "sh1",
                "label": "test shape",
                "population_type": {"ref": "Pop", "label": "Pop"},
                "measured_property": {"ref": "Prop", "label": "Prop"},
                "stat_type": {"ref": "measuredValue", "label": "measured value"},
                "slot_keys": [],
                "member_count": 1,
            },
            "slots": [],
            "stat_vars": {"member_count": 0},
            "entities": [],
            "coverage": {"kind": "bare", "has_data": True},
            "trace": {
                "resolved_entities": [],
                "resolved_sources": [],
                "slot_filters": [],
            },
        },
    }


def base_response(**extra) -> dict:
    return {
        "schema_version": 1,
        "kind": "resolution",
        "query_echo": {
            "entry_path": "raw_text",
            "extract_skipped": False,
        },
        "diagnostics": {"engine_build": "test-build", "trace_id": "test-trace", "warnings": []},
        **extra,
    }


_ETH_REF = {"ref": "country/ETH", "label": "Ethiopia"}
_SCHEME_PROP = {"ref": "DevelopmentFinanceScheme", "label": "flow type"}
_PURPOSE_PROP = {"ref": "DevelopmentFinancePurpose", "label": "purpose"}
_RECIPIENT_PROP = {"ref": "DevelopmentFinanceRecipient", "label": "recipient"}
_ODA_GRANTS_REF = {"ref": "ODAGrants", "label": "ODA grants"}
_DAC_HEALTH_REF = {"ref": "DAC/Health", "label": "health (total)"}


def _minimal_resolution() -> dict:
    return {
        "resolved_entities": [_ETH_REF],
        "resolved_sources": [],
        "slot_filters": [
            {
                "key": {"axis": "what", "property": _SCHEME_PROP, "label": "flow type"},
                "binding_kind": "value",
                "refs": [_ODA_GRANTS_REF],
            },
            {
                "key": {"axis": "how", "property": _PURPOSE_PROP, "label": "purpose"},
                "binding_kind": "value",
                "refs": [_DAC_HEALTH_REF],
            },
            {
                "key": {"axis": "where", "property": _RECIPIENT_PROP, "label": "recipient"},
                "binding_kind": "value",
                "refs": [_ETH_REF],
            },
            {
                "key": {"axis": "when", "label": "period"},
                "binding_kind": "value",
                "refs": [],
            },
            {
                "key": {"axis": "source", "label": "source"},
                "binding_kind": "unbound",
                "refs": [],
            },
        ],
    }


def _build_worked_example_response() -> dict:
    return {
        "schema_version": 1,
        "kind": "resolution",
        "status": "definite",
        "query_echo": {
            "entry_path": "raw_text",
            "raw_query": "health ODA grants to Ethiopia since 2015",
            "normalized_query": "health ODA grants Ethiopia 2015",
            "extract_skipped": False,
        },
        "diagnostics": {
            "engine_build": "search-2026.06.18",
            "trace_id": "0" * 32,
            "warnings": [],
        },
        "parts": [
            {
                "status": "definite",
                "variable_text": "health ODA grants",
                "spec": {
                    "spec_id": "df-flow:ODAGrants:DAC/Health:country/ETH:2015:",
                    "definition": {
                        "schema_version": 1,
                        "spec_id": "df-flow:ODAGrants:DAC/Health:country/ETH:2015:",
                        "identity": {
                            "identity_version": "spec1",
                            "shape": {
                                "kind": "statvar_schema",
                                "population_type": "DevelopmentFinance",
                                "measured_property": "DevelopmentFinanceFlow",
                                "stat_type": "measuredValue",
                            },
                            "slots": [
                                {
                                    "property": "DevelopmentFinanceScheme",
                                    "binding": {"state": "value", "ref": "ODAGrants"},
                                },
                                {
                                    "property": "DevelopmentFinancePurpose",
                                    "binding": {"state": "value", "ref": "DAC/Health"},
                                },
                            ],
                            "entities": {"destination": ["country/ETH"]},
                            "requested_window": {"kind": "range", "start_year": 2015},
                        },
                    },
                    "resolved": {
                        "shape": {
                            "shape_id": "df-flow",
                            "label": "development finance flows",
                            "population_type": {
                                "ref": "DevelopmentFinance",
                                "label": "development finance",
                            },
                            "measured_property": {
                                "ref": "DevelopmentFinanceFlow",
                                "label": "development finance flow",
                            },
                            "stat_type": {"ref": "measuredValue", "label": "measured value"},
                            "slot_keys": [
                                {"axis": "what", "property": _SCHEME_PROP, "label": "flow type"},
                                {"axis": "how", "property": _PURPOSE_PROP, "label": "purpose"},
                                {
                                    "axis": "where",
                                    "property": _RECIPIENT_PROP,
                                    "label": "recipient",
                                },
                                {"axis": "when", "label": "period"},
                                {"axis": "source", "label": "source"},
                            ],
                            "member_count": 27,
                        },
                        "slots": [
                            {
                                "key": {
                                    "axis": "what",
                                    "property": _SCHEME_PROP,
                                    "label": "flow type",
                                },
                                "binding": {
                                    "kind": "value",
                                    "value": {"ref": _ODA_GRANTS_REF, "value_kind": "enum_value"},
                                },
                            },
                            {
                                "key": {
                                    "axis": "how",
                                    "property": _PURPOSE_PROP,
                                    "label": "purpose",
                                },
                                "binding": {
                                    "kind": "value",
                                    "value": {"ref": _DAC_HEALTH_REF, "value_kind": "enum_value"},
                                },
                            },
                            {
                                "key": {
                                    "axis": "where",
                                    "property": _RECIPIENT_PROP,
                                    "label": "recipient",
                                },
                                "binding": {
                                    "kind": "value",
                                    "value": {"ref": _ETH_REF, "value_kind": "entity"},
                                },
                            },
                            {
                                "key": {"axis": "when", "label": "period"},
                                "binding": {
                                    "kind": "value",
                                    "value": {
                                        "value_kind": "time_window",
                                        "time_window": {"start_year": 2015},
                                    },
                                },
                            },
                            {
                                "key": {"axis": "source", "label": "source"},
                                "binding": {"kind": "unbound"},
                            },
                        ],
                        "stat_vars": {"member_count": 1, "served_count": 1},
                        "entities": [
                            {
                                "ref": _ETH_REF["ref"],
                                "label": _ETH_REF["label"],
                                "entity_type": "Country",
                                "role": "destination",
                            }
                        ],
                        "coverage": {
                            "kind": "breadth",
                            "has_data": True,
                            "dimensions": [
                                {"label": "donors", "count": 32},
                                {"label": "years", "count": 9},
                            ],
                            "window": {"start_year": 2015, "end_year": 2023},
                        },
                        "trace": _minimal_resolution(),
                    },
                },
            }
        ],
    }


@pytest.fixture
def worked_example_response() -> dict:
    return _build_worked_example_response()


@pytest.fixture
def fresh_composite_reads() -> Iterator[None]:
    """Keeps caches built from patched `DECLARED_COMPOSITES`, `COMPOSITES` or `BILATERAL_SOURCES`
    from reaching another test.
    """
    from dfo_data_tools.indexes.code_index.model import types as code_index_types

    caches = (code_index_types.declared_composite_reads, code_index_types.component_tables)
    for cache in caches:
        cache.cache_clear()
    yield
    for cache in caches:
        cache.cache_clear()
