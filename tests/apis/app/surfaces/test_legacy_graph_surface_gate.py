"""Conformance of the rollback wire contract."""

from __future__ import annotations

import pytest

from dfo_apis.app import create_app
from tests.apis.app.surfaces.test_graph_surface_gate import (
    _clear_surface_flags as _clear_surface_flags,
)
from tests.apis.app.surfaces.test_graph_surface_gate import (
    _stub_search_surface as _stub_search_surface,
)


@pytest.mark.parametrize(
    "path",
    (
        pytest.param("/api/graph/healthz", id="healthz"),
        pytest.param("/api/graph/capabilities", id="capabilities"),
    ),
)
def test_flag_set_mounts_the_graph_route(monkeypatch: pytest.MonkeyPatch, path: str) -> None:
    monkeypatch.setenv("DFO_GRAPH_SURFACE", "1")

    # The graph client opens during lifespan, after route construction.
    app = create_app()

    assert path in app.openapi()["paths"]


def test_unset_omits_the_graph_capabilities_route():
    app = create_app()

    assert "/api/graph/capabilities" not in app.openapi()["paths"]
