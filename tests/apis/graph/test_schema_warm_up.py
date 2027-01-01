"""The build of the graph schema that a live surface starts beside serving."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from dfo_apis.graph import app as app_module
from dfo_apis.graph.app import graph_surface
from dfo_data_tools.indexes.binding.release import BOUND
from dfo_data_tools.indexes.entity_resolution.pack.membership import MembershipPolicy
from dfo_data_tools.platform.generation.fake import FakeGeneration
from dfo_data_tools.platform.web.app import create_app
from dfo_data_tools.platform.web.state import STARTUP_BUILD_SLOT
from tests.apis.graph.conftest import FakeUnGraph, wait_until
from tests.apis.graph.schema_fixture import SimpleSchemaReader


@pytest.mark.unbound_release
@pytest.mark.usefixtures("_register_dfo_graph_pack")
def test_an_ended_warm_build_keeps_no_release(monkeypatch: pytest.MonkeyPatch) -> None:
    graph = SimpleSchemaReader()
    warmed = []

    async def warm(_deps, **_options) -> None:
        warmed.append(BOUND.get())

    monkeypatch.setenv("GRAPH_DCP_BASE_URL", "https://mixer.example.org/core/api")
    monkeypatch.setattr(graph, "close", lambda: None, raising=False)
    monkeypatch.setattr(graph, "un_graph", lambda: FakeUnGraph({}), raising=False)
    monkeypatch.setattr(graph, "mixer_graph", lambda: graph, raising=False)
    shared = SimpleNamespace(cache=None, policy=MembershipPolicy([]), prepare=lambda release: None)
    for name, value in {
        "build_graph_client": lambda **_options: graph,
        "SdmxClient": lambda **_options: None,
        "acquire_shared_profiles": lambda **_options: shared,
        "release_shared_profiles": lambda _shared: None,
        "acquire_shared": lambda: shared,
        "release_shared": lambda _shared: None,
        "EntityResolver": lambda **_options: SimpleNamespace(stats=dict, clear=lambda: None),
        "acquire_shared_generation": lambda **_options: FakeGeneration(token="gen-a"),
        "release_shared_generation": lambda _shared: None,
        "_warm": warm,
    }.items():
        monkeypatch.setattr(app_module, name, value)

    with TestClient(create_app([graph_surface()])) as client:
        warming = getattr(client.app.state, STARTUP_BUILD_SLOT.name)  # ty: ignore[unresolved-attribute]
        wait_until(warming.done)
        context = warming.get_context()

    assert warmed and warmed[0] is not None
    assert context.get(BOUND) is None
