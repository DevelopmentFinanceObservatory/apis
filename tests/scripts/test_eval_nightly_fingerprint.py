"""`scripts/eval_nightly_fingerprint.py` against a stubbed service and local buckets."""

from __future__ import annotations

import json

import httpx
import pytest

import scripts.eval_nightly_fingerprint as m
from dfo_data_tools.indexes.origin_catalogue.tables.schema import FORMAT_ROOT
from tests.data_tools.release.support import build_fixture_index_release


def _client(headers: dict[str, str], status: int = 200) -> httpx.Client:
    def handle(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/search/capabilities"
        return httpx.Response(status, headers=headers, json={})

    return httpx.Client(transport=httpx.MockTransport(handle))


@pytest.mark.parametrize(
    ("headers", "commit"),
    [({"x-dfo-commit": "abc123"}, "abc123"), ({"x-dfo-commit": "unknown"}, None), ({}, None)],
    ids=["commit", "unknown build", "no header"],
)
def test_the_deployed_commit_is_the_commit_header(headers, commit):
    assert m.deployed_commit("https://apis.invalid/", client=_client(headers)) == commit


def test_every_reading_reads_its_own_source(tmp_path, monkeypatch):
    release_root = (tmp_path / "release-bucket").as_uri()
    release_id = build_fixture_index_release(release_root).release_id
    catalogue = tmp_path / "catalogue-bucket"
    (catalogue / FORMAT_ROOT).mkdir(parents=True)
    (catalogue / FORMAT_ROOT / "current.json").write_text(json.dumps({"build_id": "b-7"}))
    monkeypatch.setattr(m, "deployed_commit", lambda url: f"commit-of-{url}")

    readings = m.fingerprint(
        "https://apis.invalid", release_uri=release_root, catalogue_uri=catalogue.as_uri()
    )

    assert readings == {
        "deployed": "commit-of-https://apis.invalid",
        "release": release_id,
        "catalogue": "b-7",
    }


def test_a_reading_it_cannot_take_is_null_and_the_script_still_exits_0(
    tmp_path, monkeypatch, capsys
):
    def refused(url: str) -> str:
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(m, "deployed_commit", refused)
    monkeypatch.setenv(m.RELEASE_ENV, (tmp_path / "no-release").as_uri())
    monkeypatch.delenv(m.CATALOGUE_ENV, raising=False)

    assert m.main(["https://apis.invalid"]) == 0

    out = capsys.readouterr()
    assert json.loads(out.out) == {"deployed": None, "release": None, "catalogue": None}
    assert "could not read the deployed commit" in out.err
