"""Cloudflare dataset purge requests are scoped to one zone and bounded tag batches."""

from __future__ import annotations

import json

import httpx
import pytest
from pydantic import SecretStr

from dfo_apis.maintenance import edge, upkeep

_CONFIGURATION = edge.EdgePurge(zone_id="a" * 32, token=SecretStr("local-test-token"))


def test_purge_batches_tag_lists_and_uses_a_zone_token():
    requests = []

    def next_response(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"success": True})

    versions = [f"cv_{index:03d}" for index in range(201)]
    with httpx.Client(transport=httpx.MockTransport(next_response)) as client:
        assert (
            edge.purge_dataset_files([*versions, versions[0]], config=_CONFIGURATION, client=client)
            == 201
        )
    assert [len(json.loads(request.content)["tags"]) for request in requests] == [100, 100, 1]
    assert [tag for request in requests for tag in json.loads(request.content)["tags"]] == versions
    for request in requests:
        assert request.method == "POST"
        assert (
            request.url
            == f"https://api.cloudflare.com/client/v4/zones/{_CONFIGURATION.zone_id}/purge_cache"
        )
        assert request.headers["authorization"] == "Bearer local-test-token"


@pytest.mark.parametrize(
    "response", [httpx.Response(429), httpx.Response(200, json={"success": False})]
)
def test_bad_acknowledgement_fails_the_purge(response):
    with (
        httpx.Client(transport=httpx.MockTransport(lambda _: response)) as client,
        pytest.raises(edge.EdgePurgeFailed),
    ):
        edge.purge_dataset_files(["cv_one"], config=_CONFIGURATION, client=client)


def test_takedown_validates_the_purge_token_before_accessing_the_database(monkeypatch, capsys):
    monkeypatch.setenv("DFO_TAKEDOWN_COMPONENTS", "true")
    monkeypatch.setenv("DFO_EDGE_PURGE_DATASET_FILES", "true")
    monkeypatch.setenv("CLOUDFLARE_ZONE_ID", "a" * 32)
    monkeypatch.delenv("CLOUDFLARE_PURGE_API_TOKEN", raising=False)
    monkeypatch.setattr(upkeep, "MaintenanceSettings", object)

    def unexpected_pool():
        raise AssertionError("database opened without the required purge token")

    monkeypatch.setattr(upkeep, "shared_pool", unexpected_pool)
    assert (
        upkeep.takedown_command(
            version="cv_" + "a" * 32, reason="withdrawn", by="operator", replaced_by=None
        )
        == 1
    )
    assert "CLOUDFLARE_PURGE_API_TOKEN" in capsys.readouterr().out


def test_edge_can_be_disabled_without_production_credentials(monkeypatch):
    monkeypatch.setenv("DFO_EDGE_PURGE_DATASET_FILES", "false")
    monkeypatch.delenv("CLOUDFLARE_ZONE_ID", raising=False)
    monkeypatch.delenv("CLOUDFLARE_PURGE_API_TOKEN", raising=False)
    assert edge.configured_purge() is None
