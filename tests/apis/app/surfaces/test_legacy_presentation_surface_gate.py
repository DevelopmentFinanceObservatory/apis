"""Conformance of the rollback wire contract."""

from __future__ import annotations

import pytest

from dfo_apis.app import create_app
from tests.apis.app.surfaces.test_presentation_surface_gate import (
    _clear_other_surface_flags as _clear_other_surface_flags,
)
from tests.apis.app.surfaces.test_presentation_surface_gate import (
    _stub_search_surface as _stub_search_surface,
)


def test_flag_set_mounts_the_healthz_route(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DFO_PRESENTATION_SURFACE", "1")

    # The factory loads packaged catalogue data without opening the store.
    app = create_app()

    assert "/api/presentation/healthz" in app.openapi()["paths"]
