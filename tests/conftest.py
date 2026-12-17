"""Suite-wide fixtures: response contracts, offline clients, coverage, catalogue, graph
release, resolvekit, and a memory limit no test reads from its machine."""

import contextlib
import gc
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
from datetime import UTC, datetime, tzinfo
from pathlib import Path
from typing import TYPE_CHECKING, Self
from unittest.mock import patch

import httpx
import pytest

import dfo_data_tools.indexes.binding.release as release_context_module
import dfo_data_tools.indexes.origin_catalogue.serving.service as catalogue_service_module
import dfo_data_tools.platform.runtime.heap as heap_module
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

# Set defaults at import time because tests build surfaces during collection.
# Every surface serves the release `pytest_configure` publishes here, through the process's
# release service (`dfo_data_tools.release.serving.service.get_release_service`). Set unconditionally, so no
# test opens a release a developer's environment names.
_SESSION_RELEASE_DIR = Path(tempfile.mkdtemp(prefix="session-graph-release-"))
os.environ[URI_ENV_VAR] = (_SESSION_RELEASE_DIR / "releases").as_uri()
# Every bundle render links to the public website origin, which the surfaces require.
os.environ.setdefault("DFO_PUBLIC_SITE_URL", "https://site.example")
# A test worker starts thousands of apps over one large heap, and the startup freeze's full
# collection costs each of them 0.6 to 0.8 s there. The freeze tests turn it on.
os.environ["DFO_FREEZE_HEAP"] = "false"

# Surfaces acquire the catalogue and release services at construction, some during collection,
# so both are in place for the whole session. Tests of either service isolate its singleton.
# Surfaces and test modules also read the code index during collection, and `get_index()` reads
# the bound release's views, so the served release is bound for the whole session too.
_session_services = ExitStack()
_session_release: Release | None = None


def pytest_configure(config: pytest.Config) -> None:
    """Publishes the session release (`build_session_release`), opens it through
    `get_release_service()` as a surface does, and binds the release that service serves: the
    fixture code index, the recorded coverage slice and the recorded DFO variables."""
    config.addinivalue_line(
        "markers",
        "unbound_release: runs with no graph release bound, opting out of "
        "`_bound_fixture_index_release`",
    )
    config.addinivalue_line(
        "markers",
        "reads_exclusions: the raw-text door's exclusion read runs for real on every client, "
        "opting out of `_doubles_read_no_exclusion`",
    )
    _session_services.enter_context(
        catalogue_service_module.singleton.poisoned_for_test(fake_catalogue_service())
    )
    build_session_release(os.environ[URI_ENV_VAR])
    global _session_release
    _session_release = _session_services.enter_context(bound_served_release(get_release_service()))


def pytest_unconfigure(config: pytest.Config) -> None:
    _session_services.close()
    reset_release_service()
    shutil.rmtree(_SESSION_RELEASE_DIR, ignore_errors=True)


class OfflineContractViolation(RuntimeError):
    """A test reached real network transport or a live client constructor.

    Not an AssertionError, so a guard hit is not mistaken for a failed expectation.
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
def _edit_checks_without_a_datasets_runtime() -> Iterator[None]:
    """Give a `/v2` app built without a Datasets runtime that reads the graph, as most route
    4 and route 7 tests build one, the edit checks route 5 would use over the bound release's
    code index and an empty graph. An app over a runtime with `definition_deps` keeps that
    runtime's checks (`mount._edit_checks_of`). Nothing changes until a test imports the
    mount. The patch has its own `MonkeyPatch`, so the test's `monkeypatch` is set up after
    the suite's other autouse fixtures and undone before their teardown runs."""
    mount = sys.modules.get("dfo_apis.v2.mount")
    if mount is None:
        yield
        return
    real = mount._edit_checks_of

    def checks(cell):
        try:
            runtime = cell.get()
        except mount.RuntimeNotStarted:
            runtime = None
        if runtime is not None and hasattr(runtime, "definition_deps"):
            return real(cell)
        from dfo_apis.v2.edit_checks import edit_checks
        from dfo_data_tools.indexes.code_index.model.shared import get_index
        from tests.fixtures import FakeGraph

        return edit_checks(code_index=get_index(), graph=FakeGraph())

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(mount, "_edit_checks_of", checks)
        yield


@pytest.fixture(autouse=True)
def _guard_outbound_http(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch):
    """Block real HTTP transport during each non-live test across the suite.

    This catches unknown clients and bare HTTP calls. The construction guard catches un-injected
    live clients. MockTransport and ASGITransport remain available. Tests marked `live` are exempt.
    """
    if request.node.get_closest_marker("live"):
        yield
        return
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", _refuse_sync_request)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", _refuse_async_request)
    # The TypeSafe SDK sends over httpx2, a separate package, which the engine extra installs.
    with contextlib.suppress(ImportError):
        import httpx2

        monkeypatch.setattr(httpx2.HTTPTransport, "handle_request", _refuse_sync_request)
        monkeypatch.setattr(
            httpx2.AsyncHTTPTransport, "handle_async_request", _refuse_async_request
        )
    yield


# Modules whose fallback client constructors are patched.
_GUARDED_MODULES: tuple[str, ...] = ("search.engine.core", "search.engine.app")


# Patch targets and injection hints for clients that search builds by default.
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
    """Return guarded modules unavailable in this install.

    Missing modules have no constructors to patch. Stale attributes still fail during patching.
    """
    absent = []
    for module in _GUARDED_MODULES:
        try:
            importlib.import_module(module)
        except ImportError:
            absent.append(module)
    return tuple(absent)


# `dfo_apis.search.runtime.config` builds its settings at import and requires SEARCH_GRAPH_BASE, so the
# guarded modules import against an unroutable placeholder when the caller sets none. The
# placeholder is removed again so the live tests' SEARCH_GRAPH_BASE gate, read at their import,
# sees only the caller's environment. `_offline_graph_base` sets it again for each offline test.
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
    """Return a callable that names `target` and its injection fix in the error.

    Attach the same callable as `from_search_settings` for factory-based construction.
    """

    def _raise(*_args, **_kwargs):
        raise OfflineContractViolation(
            f"{target} was reached with no client injected. Pass {fix} instead."
        )

    _raise.from_search_settings = _raise
    return _raise


@pytest.fixture(autouse=True)
def _offline_graph_base(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Give each offline test the placeholder SEARCH_GRAPH_BASE when the caller sets none.

    A fresh `SearchSettings()` and a subprocess importing the engine both need the value.
    """
    if request.node.get_closest_marker("live") or "SEARCH_GRAPH_BASE" in os.environ:
        return
    monkeypatch.setenv("SEARCH_GRAPH_BASE", _OFFLINE_GRAPH_BASE)


_NO_MEMORY_LIMIT = Path("/nonexistent/dfo-apis-tests/memory-limit")
"""A directory no machine holds, for the memory limit's sources."""


@pytest.fixture(autouse=True)
def _unknown_memory_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Point the memory limit's sources (`dfo_apis.datasets.runtime.config.CGROUP_MEMORY_LIMITS` and
    `MEMINFO`) at files no machine holds, so no test that starts the live worker or a
    maintenance task reads the machine it runs on, and each reads the limit as unknown, as on
    a host without `/proc`. A test that wants a limit patches its own. An install without
    FastAPI, such as the SDMX live job's, has no `datasets_api` to patch."""
    if importlib.util.find_spec("fastapi") is None:
        return
    monkeypatch.setattr(
        "dfo_apis.datasets.runtime.config.CGROUP_MEMORY_LIMITS", (_NO_MEMORY_LIMIT / "memory.max",)
    )
    monkeypatch.setattr("dfo_apis.datasets.runtime.config.MEMINFO", _NO_MEMORY_LIMIT / "meminfo")


@pytest.fixture(autouse=True)
def _offline_decision_model(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch):
    """Answer the house move's questions on the Gemini route (`phase_rank_bind.decide`) at
    0.1 each in every offline test: no split and no narrowing, so the move to the house
    rule's dataset stands (`phase_rank_bind._move_verdict`). A test reading the answers
    patches `decide` itself; tests marked `live` ask the Decisions API."""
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
    """Make omitted live-client injections fail at construction in every test.

    Missing modules in reduced installs are skipped.
    Nested patches must use `new=` or `return_value=`, not `autospec=True`.
    The patched attribute is this guard, not the original class.
    """
    with ExitStack() as stack:
        for target, fix in _LIVE_CLIENT_TARGETS:
            if target.startswith(_UNGUARDABLE_PREFIXES):
                continue
            stack.enter_context(patch(target, new=_refuse(target, fix)))
        yield


@pytest.fixture(autouse=True)
def _close_datasets_clients() -> Iterator[None]:
    """Exit the Datasets test clients `make_client` entered, which stops each surface's
    lifespan. A run that never imported the factory module opened none."""
    yield
    factories = sys.modules.get("tests.apis.datasets._app_factories")
    if factories is not None:
        factories.close_open_clients()


class _PinnedDatetime(datetime):
    """`datetime` whose `now` is noon UTC on `tests.fixtures.PINNED_DATE`."""

    @classmethod
    def now(cls, tz: tzinfo | None = None) -> Self:
        from tests.fixtures import PINNED_DATE

        return cls(PINNED_DATE.year, PINNED_DATE.month, PINNED_DATE.day, 12, tzinfo=UTC)


@pytest.fixture(autouse=True)
def _pin_request_day(request: pytest.FixtureRequest) -> Iterator[None]:
    """Pin the day each search request runs on (`core._resolve_pipeline_events`), which the
    response cache and part memo keys hold, in every offline test. A test that sends one
    request twice then keys both under one day when it runs across midnight UTC. A run that
    never imported the engine reads no day, and installs without the engine extras cannot
    import it."""
    if request.node.get_closest_marker("live") or "search.engine.core" not in sys.modules:
        yield
        return
    with patch("search.engine.core.datetime", _PinnedDatetime):
        yield


@pytest.fixture(autouse=True)
def _fresh_family_memo() -> Iterator[None]:
    """Start each test with no index family memoised (`measure_families.resolved_family`), so a
    test that replaces `index_family` reads its own families. A run that never imported the
    module holds no memo, and installs without the engine extras cannot import it."""
    measure_families = sys.modules.get("dfo_apis.search.families.values.measure_families")
    if measure_families is not None:
        measure_families.clear_family_memo()
    yield


@pytest.fixture(autouse=True)
def _doubles_read_no_exclusion(request: pytest.FixtureRequest) -> Iterator[None]:
    """Read nothing left out on every LLM client but a `FakeLLM` replaying the recorded bank
    (`FakeLLM.recorded`). Other LLM doubles, a `FakeLLM` holding scripted responses among them,
    answer the calls their test scripts and assert on the schema they receive, so the door's
    extra call stays off them. A run that never imported the door has none to
    replace, and installs without the engine extras cannot import it.

    It patches by hand: an autouse fixture holding `monkeypatch` would undo a test's own patches
    (a scripted `time.monotonic`) only after the other autouse fixtures have torn down."""
    raw_text = sys.modules.get("search.engine.entry.raw_text")
    if raw_text is None or request.node.get_closest_marker("reads_exclusions"):
        yield
        return
    from dfo_apis.search.reading.model_reads.exclusion_read import ExclusionRead
    from dfo_apis.search.runtime.clients.llm_clients import AnyAgreement, FixedAgreement
    from tests.fixtures import FakeLLM

    read_exclusions = raw_text.read_exclusions

    async def read(
        query: str, *, llm: object, sources: object = None
    ) -> tuple[ExclusionRead, None, AnyAgreement]:
        if isinstance(llm, FakeLLM) and llm.recorded:
            return await read_exclusions(query, llm=llm, sources=sources)
        return ExclusionRead(exclusions=[]), None, FixedAgreement(True)

    raw_text.read_exclusions = read
    try:
        yield
    finally:
        raw_text.read_exclusions = read_exclusions


@pytest.fixture(autouse=True)
def _fresh_member_groups() -> Iterator[None]:
    """Start each test with no member group cached in the process's shared enumerator
    (`dfo_data_tools.indexes.statvar_members.cache.shared_enumerator`), so no test reads a group another test's graph
    double resolved under the same stamp key."""
    shared_enumerator().clear()
    yield


@pytest.fixture(autouse=True)
def _fresh_heap() -> Iterator[None]:
    """Start and end each test with no heap freeze held and no refreeze due
    (`dfo_data_tools.platform.runtime.heap`), so a freeze assertion does not depend on test order."""
    _release_heap()
    yield
    _release_heap()


def _release_heap() -> None:
    if heap_module.freezers:
        gc.unfreeze()
    heap_module.freezers = 0
    heap_module.due = False
    heap_module.last_freeze = 0.0


@pytest.fixture(autouse=True)
def _fresh_default_scope_memo() -> Iterator[None]:
    """Start and end each test with no default place scope memoised and no availability read
    in flight (`dfo_data_tools.materialise.reads.place_scope`), so no test reads a scope another test settled."""
    _settle_default_scopes()
    yield
    _settle_default_scopes()


def _settle_default_scopes() -> None:
    """Wait up to 10 s for every availability read in flight, those a read queued included, then
    clear the memo. A flight leaves `place_scope.flights` before it resolves, so a finished
    flight still listed is a leak and fails the test."""
    deadline = time.monotonic() + 10
    while flights := list(place_scope.flights.values()):
        pending = [flight for flight in flights if not flight.done()]
        assert pending, f"finished flights left in place_scope._flights: {flights}"
        assert time.monotonic() < deadline, "availability reads in flight never ended"
        futures.wait(pending, timeout=1)
    place_scope.clear_memo()


@pytest.fixture(autouse=True)
def _bound_fake_catalogue() -> Iterator[None]:
    """Bind a `FakeCatalogue`, which admits everything, for every test.

    Code that reads the request's origin catalogue then behaves as it did before admission.
    """
    with bound_catalogue(FakeCatalogue()):
        yield


@pytest.fixture(scope="session")
def _fixture_index_release() -> Release:
    """The session's served graph release (`pytest_configure`), whose code index is the
    recorded index document (`tests.data_tools.indexes.code_index.support.INDEX_FIXTURE`)."""
    assert _session_release is not None
    return _session_release


@pytest.fixture(autouse=True)
def _bound_fixture_index_release(request: pytest.FixtureRequest) -> Iterator[None]:
    """Bind `_fixture_index_release` for every test not marked `unbound_release`, as a
    request binds its served release, and bind none for a test that is. A surface's own
    request scope binds over it."""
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
    """Return a function that binds a catalogue for the rest of the test, over the fake one."""
    tokens = []

    def _install(catalogue: Catalogue) -> None:
        tokens.append(_bind(catalogue))

    yield _install
    for token in reversed(tokens):
        unbind_catalogue(token)


@pytest.fixture
def serve_catalogue() -> Iterator[Callable[[Catalogue], None]]:
    """Return a function that makes the process-wide catalogue service serve a catalogue, so a
    surface built afterwards binds it on every request."""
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
    """Publish the sample origin catalogue and point `ORIGIN_CATALOGUE_URI` at it.

    For code that builds its own catalogue service, such as a subprocess.
    """
    from tests.data_tools.indexes.origin_catalogue.support import publish_sample

    uri = f"file://{tmp_path / 'origin-catalogue'}"
    publish_sample(uri)
    monkeypatch.setenv("ORIGIN_CATALOGUE_URI", uri)
    return uri


@pytest.fixture
def search_settings(monkeypatch: pytest.MonkeyPatch) -> "Callable[..., SearchSettings]":
    """Return a factory for installing validated settings with keyword overrides.

    Each call layers onto current settings. `model_validate` recomputes derived fields.
    Overrides of the observation preview caps (`ObservationSettings` fields) and the scope
    window (`ScopeWindowSettings` fields) install a new `dfo_apis.search.render.observations` or
    `dfo_apis.search.models.terms.scope_window` settings object, ahead of the search settings so the capability
    version sees them. `monkeypatch` restores settings at teardown. Lazy import lets reduced
    installs collect this fixture without the engine extra.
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
        base = config.settings().model_dump(
            exclude={"capability_version_override", "jev_api_key", "max_entity_occurrences"}
        )
        updated = SearchSettings.model_validate({**base, **search_overrides})
        monkeypatch.setattr(config, "SETTINGS", updated)
        return updated

    return _install


@pytest.fixture(scope="session", autouse=True)
def _shared_resolvekit_pack(
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator["SharedResolver | None"]:
    """Build the shared resolver once per session with a temporary offline cache, then release it.

    Yield None when resolvekit is absent in a reduced install. Other import errors propagate.
    """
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


def minimal_spec(spec_id: str = "s1") -> dict:
    """A contract-valid minimal Spec dict, shared across the test suite."""
    return {
        "spec_id": spec_id,
        "definition": {
            "schema_version": 1,
            # The canonical definition carries the same spec ID as its enclosing row.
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
    """A minimal valid resolution envelope; pass status + body via kwargs."""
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
    """A contract-valid ResolutionTrace with all required fields populated."""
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
    """The contract's worked example as a valid, one-part resolution dict."""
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
    """Return the v1 worked example as a valid resolution dict."""
    return _build_worked_example_response()


@pytest.fixture
def fresh_composite_reads() -> Iterator[None]:
    """Clear the caches of `dfo_data_tools.indexes.code_index.model.types` that read the declared composites
    (`declared_composite_reads` and the component tables built from it) around a test that
    patches `DECLARED_COMPOSITES`, `COMPOSITES` or `BILATERAL_SOURCES`, so neither the test
    nor a later one reads a cache built from other declarations."""
    from dfo_data_tools.indexes.code_index.model import types as code_index_types

    caches = (code_index_types.declared_composite_reads, code_index_types.component_tables)
    for cache in caches:
        cache.cache_clear()
    yield
    for cache in caches:
        cache.cache_clear()
