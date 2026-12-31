"""Cloudflare dataset purge requests are scoped to one zone and bounded tag batches."""

from __future__ import annotations

import json

import httpx
import pytest
from pydantic import SecretStr

from dfo_apis.maintenance import cli, edge, takedown_command

_CONFIGURATION = edge.EdgePurge(zone_id="a" * 32, token=SecretStr("local-test-token"))
_COMMIT, _OTHER_COMMIT = "a" * 40, "b" * 40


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
    monkeypatch.setenv("DFO_BUILD_COMMIT", "a" * 40)
    monkeypatch.setenv("DFO_TAKEDOWN_COMPONENTS", "true")
    monkeypatch.setenv("DFO_EDGE_PURGE_DATASET_FILES", "true")
    monkeypatch.setenv("CLOUDFLARE_ZONE_ID", "a" * 32)
    monkeypatch.delenv("CLOUDFLARE_PURGE_API_TOKEN", raising=False)
    monkeypatch.setattr(takedown_command, "MaintenanceSettings", object)

    def unexpected_pool():
        raise AssertionError("database opened without the required purge token")

    monkeypatch.setattr(takedown_command, "shared_pool", unexpected_pool)
    assert (
        takedown_command.takedown_command(
            version="cv_" + "a" * 32,
            reason="withdrawn",
            by="operator",
            replaced_by=None,
            serving="a" * 40,
        )
        == 1
    )
    assert "CLOUDFLARE_PURGE_API_TOKEN" in capsys.readouterr().out


class _StoreOpened(Exception):
    pass


@pytest.mark.parametrize("dry_run", [False, True])
@pytest.mark.parametrize("version", ["cv_" + "a" * 32, f"spec_{'a' * 32}@cv_{'b' * 32}"])
@pytest.mark.parametrize(
    ("image", "serving", "accepted", "opens"),
    [
        pytest.param(_COMMIT, _COMMIT, False, True, id="equal"),
        pytest.param(_COMMIT, _OTHER_COMMIT, False, False, id="different"),
        pytest.param(_COMMIT, _OTHER_COMMIT, True, True, id="different-accepted"),
        pytest.param(None, _COMMIT, True, False, id="own-unknown"),
        pytest.param(_COMMIT, _COMMIT[:12], True, False, id="short"),
        pytest.param("unknown", "unknown", True, False, id="both-unknown"),
    ],
)
def test_a_takedown_opens_a_store_only_on_the_serving_image(
    monkeypatch, capsys, image, serving, accepted, opens, version, dry_run
):
    """An accepted difference is one between two known commits."""

    def opened():
        raise _StoreOpened

    if image is None:
        monkeypatch.delenv("DFO_BUILD_COMMIT", raising=False)
    else:
        monkeypatch.setenv("DFO_BUILD_COMMIT", image)
    monkeypatch.setattr(takedown_command, "shared_pool", opened)
    monkeypatch.setattr(takedown_command, "MaintenanceSettings", object)
    monkeypatch.setenv("DFO_TAKEDOWN_COMPONENTS", "false")

    def run():
        return takedown_command.takedown_command(
            version=version,
            reason="withdrawn",
            by="operator",
            replaced_by=None,
            serving=serving,
            accept_other_image=accepted,
            dry_run=dry_run,
        )

    if opens:
        with pytest.raises(_StoreOpened):
            run()
        return
    assert run() == 1
    [line] = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert line["event"] == "datasets_maintenance_failed"
    assert (line["image_commit"], line["serving_commit"]) == (image or "unknown", serving)
    assert line["other_image_accepted"] is accepted


def test_the_parser_needs_the_serving_commit():
    with pytest.raises(SystemExit) as refused:
        cli.build_parser().parse_args(["admin", "takedown", "cv_" + "a" * 32, "--reason", "test"])
    assert refused.value.code == 2


def test_edge_can_be_disabled_without_production_credentials(monkeypatch):
    monkeypatch.setenv("DFO_EDGE_PURGE_DATASET_FILES", "false")
    monkeypatch.delenv("CLOUDFLARE_ZONE_ID", raising=False)
    monkeypatch.delenv("CLOUDFLARE_PURGE_API_TOKEN", raising=False)
    assert edge.configured_purge() is None
