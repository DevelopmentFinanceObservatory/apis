"""Conformance of the rollback wire contract."""

from __future__ import annotations

from fastapi.testclient import TestClient

from tests.apis.app.openapi.test_code_registry import app as app
from tests.apis.app.openapi.test_code_registry import client as client


def test_a_graph_catalogue_code_resolves_with_the_registry_backed_body(client: TestClient):
    """`node_not_held` is Graph's own catalogue code and also a registry
    entry, mapped onto `graph.node`."""
    resp = client.get("/codes/node_not_held")
    assert resp.status_code == 200
    body = resp.json()
    assert body["classification"] == "refusal"
    assert body["title"]
    assert body["detail"]
    assert body["mappings"]
