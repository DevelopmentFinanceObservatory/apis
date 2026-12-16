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
    monkeypatch.setattr(
        m, "served_builds", lambda url: {"release": ["served-r"], "catalogue": ["served-b"]}
    )

    readings = m.fingerprint(
        "https://apis.invalid", release_uri=release_root, catalogue_uri=catalogue.as_uri()
    )

    assert readings == {
        "deployed": "commit-of-https://apis.invalid",
        "release": release_id,
        "catalogue": "b-7",
        "served_release": ["served-r"],
        "served_catalogue": ["served-b"],
    }


def test_a_reading_it_cannot_take_is_null_and_the_script_still_exits_0(
    tmp_path, monkeypatch, capsys
):
    def refused(url: str) -> str:
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(m, "deployed_commit", refused)
    monkeypatch.setattr(m, "served_builds", refused)
    monkeypatch.setenv(m.RELEASE_ENV, (tmp_path / "no-release").as_uri())
    monkeypatch.delenv(m.CATALOGUE_ENV, raising=False)

    assert m.main(["https://apis.invalid"]) == 0

    out = capsys.readouterr()
    assert json.loads(out.out) == {
        "deployed": None,
        "release": None,
        "catalogue": None,
        "served_release": None,
        "served_catalogue": None,
    }
    assert "could not read the deployed commit" in out.err
    assert "could not read the served builds" in out.err


def _capabilities(builds: list[dict[str, str | None]], status: int = 200) -> httpx.Client:
    """A client whose successive capabilities reads answer ``builds`` in turn."""
    answers = iter(builds)

    def handle(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/graph/capabilities"
        return httpx.Response(status, json={"data_builds": next(answers, {})})

    return httpx.Client(transport=httpx.MockTransport(handle))


_SERVED = {"coverage_index": "r-2", "origin_catalogue": "b-2"}


def test_the_served_builds_are_the_ids_the_reads_answer_with():
    client = _capabilities([_SERVED] * m.SERVED_READS)

    assert m.served_builds("https://apis.invalid/", client=client) == {
        "release": ["r-2"],
        "catalogue": ["b-2"],
    }


def test_reads_that_disagree_report_every_id_in_first_seen_order():
    # One instance still serves the old release; the catalogue agrees everywhere.
    lagging = {"coverage_index": "r-1", "origin_catalogue": "b-2"}
    client = _capabilities([_SERVED, lagging, _SERVED])

    assert m.served_builds("https://apis.invalid", client=client) == {
        "release": ["r-2", "r-1"],
        "catalogue": ["b-2"],
    }


def test_a_build_the_service_reports_as_null_is_left_out():
    client = _capabilities([{"coverage_index": None, "origin_catalogue": "b-2"}] * 3)

    assert m.served_builds("https://apis.invalid", client=client)["release"] == []


def test_a_refused_capabilities_read_raises_for_the_reading_to_record():
    with pytest.raises(httpx.HTTPStatusError):
        m.served_builds("https://apis.invalid", client=_capabilities([], status=403))


def test_one_failed_read_leaves_the_others(capsys):
    statuses = iter([503, 200, 200])

    def handle(request: httpx.Request) -> httpx.Response:
        return httpx.Response(next(statuses), json={"data_builds": _SERVED})

    client = httpx.Client(transport=httpx.MockTransport(handle))

    assert m.served_builds("https://apis.invalid", client=client) == {
        "release": ["r-2"],
        "catalogue": ["b-2"],
    }
    assert "could not read the served builds (read 1 failed)" in capsys.readouterr().err


def test_a_malformed_read_leaves_the_others():
    answers = iter([["not", "a", "mapping"], _SERVED, _SERVED])

    def handle(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data_builds": next(answers)})

    client = httpx.Client(transport=httpx.MockTransport(handle))

    assert m.served_builds("https://apis.invalid", client=client) == {
        "release": ["r-2"],
        "catalogue": ["b-2"],
    }
