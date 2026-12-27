"""Tests for the health door: `GET /api/graph/healthz`."""

from __future__ import annotations

import pytest

from dfo_data_tools.platform.runtime.build import build_commit
from tests.apis.graph.doors.support import make_client

pytestmark = pytest.mark.usefixtures("_register_dfo_graph_pack")


def test_healthz_returns_ok_and_capability_version():
    client = make_client()

    resp = client.get("/api/graph/healthz")

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert isinstance(body["capability_version"], str) and body["capability_version"]


def test_healthz_carries_the_shared_build_field():
    client = make_client()

    resp = client.get("/api/graph/healthz")

    assert resp.status_code == 200
    assert resp.json()["build"] == build_commit()
