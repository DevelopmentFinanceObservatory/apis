"""Conformance of the rollback wire contract."""

from __future__ import annotations

import pytest

from dfo_apis.app import create_app
from tests.apis.app.surfaces.test_datasets_surface_gate import (
    _clear_surface_flags as _clear_surface_flags,
)
from tests.apis.app.surfaces.test_datasets_surface_gate import (
    _stub_search_surface as _stub_search_surface,
)


def test_flag_set_mounts_the_register_door_route(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DFO_DATASETS_SURFACE", "1")

    # The store opens during lifespan, after route construction.
    app = create_app()

    assert "/api/datasets/register" in app.openapi()["paths"]
