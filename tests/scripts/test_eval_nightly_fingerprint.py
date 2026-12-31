"""`scripts/eval_nightly_fingerprint.py` against a stubbed service and local buckets."""

from __future__ import annotations

import json

import httpx
import pytest

import scripts.eval_nightly_fingerprint as m
from dfo_data_tools.indexes.origin_catalogue.tables.schema import FORMAT_ROOT
from tests.data_tools.release.support import build_fixture_index_release


def _client(headers: dict[str, str], path: str) -> httpx.Client:
    def handle(request: httpx.Request) -> httpx.Response:
        assert request.url.path == path
        return httpx.Response(200, headers=headers, json={})

    return httpx.Client(transport=httpx.MockTransport(handle))


@pytest.mark.parametrize(
    ("headers", "commit"),
    [({"x-dfo-commit": "abc123"}, "abc123"), ({"x-dfo-commit": "unknown"}, None), ({}, None)],
    ids=["commit", "unknown build", "no header"],
)
def test_the_deployed_commit_is_the_commit_header(headers, commit):
    with _client(headers, "/v2") as client:
        assert m.deployed_commit("https://apis.invalid/", client=client) == commit


def test_every_reading_reads_its_own_source(tmp_path, monkeypatch):
    release_root = (tmp_path / "release-bucket").as_uri()
    release_id = build_fixture_index_release(release_root).release_id
    catalogue = tmp_path / "catalogue-bucket"
    (catalogue / FORMAT_ROOT).mkdir(parents=True)
    (catalogue / FORMAT_ROOT / "current.json").write_text(json.dumps({"build_id": "b-7"}))
    monkeypatch.setattr(m, "deployed_commit", lambda url, **_: f"commit-of-{url}")
    monkeypatch.setattr(
        m, "served_builds", lambda url, **_: {"release": ["served-r"], "catalogue": ["served-b"]}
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


def _served(replies: list[tuple[int, object]]) -> dict[str, list[str]]:
    answers = iter(replies)

    def handle(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v2"
        status, body = next(answers)
        return httpx.Response(status, json=body)

    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        return m.served_builds("https://apis.invalid/", client=client)


def test_the_served_builds_are_the_ids_the_reads_answer_with():
    assert _served([(200, {"release": "r-2"})] * m.SERVED_READS) == {
        "release": ["r-2"],
        "catalogue": [],
    }


def test_reads_that_disagree_report_every_id_in_first_seen_order():
    assert _served([(200, {"release": r}) for r in ("r-2", "r-1", "r-2")]) == {
        "release": ["r-2", "r-1"],
        "catalogue": [],
    }


def test_a_build_the_service_reports_as_null_is_left_out():
    assert _served([(200, {"release": None})] * m.SERVED_READS) == {"release": [], "catalogue": []}


def test_a_refused_capabilities_read_raises_for_the_reading_to_record():
    with pytest.raises(httpx.HTTPStatusError):
        _served([(403, {})] * m.SERVED_READS)


def test_one_failed_read_leaves_the_others(capsys):
    assert _served([(503, {}), (200, {"release": "r-2"}), (200, {"release": "r-2"})]) == {
        "release": ["r-2"],
        "catalogue": [],
    }
    assert "could not read the served builds (read 1 failed)" in capsys.readouterr().err


def test_a_malformed_read_leaves_the_others():
    assert _served([(200, []), (200, {"release": "r-2"}), (200, {"release": "r-2"})]) == {
        "release": ["r-2"],
        "catalogue": [],
    }


@pytest.fixture
def mock_service(monkeypatch):
    """Use the real CLI and an HTTPX transport with redirect following enabled."""
    monkeypatch.delenv(m.RELEASE_ENV, raising=False)
    monkeypatch.delenv(m.CATALOGUE_ENV, raising=False)
    monkeypatch.setattr(m, "apis_auth", lambda: None)
    make_client = httpx.Client

    def install(handle):
        def client(**kwargs):
            return make_client(
                transport=httpx.MockTransport(handle), follow_redirects=True, **kwargs
            )

        monkeypatch.setattr(m.httpx, "Client", client)

    return install


@pytest.mark.parametrize("args", [[], ["--api-version", "2"]], ids=["default", "named"])
def test_the_command_probes_v2(args, mock_service, capsys):
    paths = []

    def handle(request):
        paths.append(request.url.path)
        return httpx.Response(200, headers={"x-dfo-commit": "abc123"}, json={"release": "r-2"})

    mock_service(handle)

    assert m.main(["https://apis.invalid", *args]) == 0

    assert paths == ["/v2"] * (m.SERVED_READS + 1)
    assert json.loads(capsys.readouterr().out) == {
        "deployed": "abc123",
        "release": None,
        "catalogue": None,
        "served_release": ["r-2"],
        "served_catalogue": [],
    }


@pytest.mark.parametrize("status", [302, 404, 503])
def test_a_failed_native_probe_cannot_follow_or_fall_back_to_legacy(status, mock_service, capsys):
    paths = []

    def handle(request):
        paths.append(request.url.path)
        assert request.url.path == "/v2"
        return httpx.Response(status, headers={"location": "/api/graph/capabilities"})

    mock_service(handle)

    assert m.main(["https://apis.invalid", "--api-version", "2"]) == 0

    assert paths == ["/v2"] * (m.SERVED_READS + 1)
    assert set(json.loads(capsys.readouterr().out).values()) == {None}
