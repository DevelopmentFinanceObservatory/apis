"""Rollback coverage for the version 1 Dataset and Presentation doors."""

from __future__ import annotations

import logging
from typing import Any

import pytest

from dfo_apis.datasets.doors.stored import snapshot
from tests.apis.datasets.doors.computed.test_exports import (
    _CALLER_HEADERS,
    _KENYA,
    _PLACE_STAT_VAR,
    _Rig,
    caller_key,  # noqa: F401 -- autouse: configures the caller digest key
)
from tests.apis.datasets.runtime.test_delivery import (
    _LOGGER,
    _lines,
)

_PRINCIPAL = "website-secret"
# No forwarded-for entry. A vouched conversation is keyed on itself.
_CONVERSATION = "conversation:" + "cd" * 16


_ACCOUNT = "user:" + "ef" * 16


_STUDIO_HEADERS = {
    "x-dfo-caller-principal": _PRINCIPAL,
    "x-dfo-caller": _CONVERSATION,
}


@pytest.fixture
def vouching(monkeypatch: pytest.MonkeyPatch) -> None:
    """Configure the principal that vouches for `x-dfo-caller`."""
    monkeypatch.setenv("DFO_CALLER_PRINCIPAL", _PRINCIPAL)


def _place_mint_body() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "input": {
            "kind": "statvar_set",
            "statvars": [f"dcid:{_PLACE_STAT_VAR}"],
            "scope": {
                "entities": {"observationAbout": [_KENYA]},
                "facets": {
                    "provenance": {"ref": "WorldBank"},
                    "measurementMethod": {"ref": "dc-aggregate"},
                    "unit": {"ref": "Years"},
                },
            },
        },
        "options": {"bundle": False},
    }


def test_a_mint_then_an_observations_read_serve_the_rows_once(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    with caplog.at_level(logging.INFO, logger=_LOGGER):
        rig = _Rig("fetched", monkeypatch, dataset="place")
        frame = rig.frame
        observations = rig.client.get(
            f"/api/datasets/{frame['spec_id']}/{frame['content_version']}/observations",
            headers=_CALLER_HEADERS,
        )

    assert observations.status_code == 200, observations.text
    points = sum(len(series["points"]) for series in observations.json()["series"])
    assert points == 2
    mint, read = _lines(caplog)
    assert (mint["door"], read["door"]) == ("mint", "observations")
    assert mint["measures"] == [_PLACE_STAT_VAR]
    assert read["measures"] is None
    for line in (mint, read):
        assert line["spec_id"] == frame["spec_id"]
        assert line["content_version"] == frame["content_version"]
        assert line["measure_count"] == 1
        assert line["rows_available"] == rig.coverage_rows
    assert mint["rows_served"] + read["rows_served"] == points


def test_a_background_mint_logs_admission_background(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    rig = _Rig("fetched", monkeypatch, dataset="place")

    with caplog.at_level(logging.INFO, logger=_LOGGER):
        resp = rig.client.post(
            "/api/datasets",
            json=_place_mint_body(),
            headers={**_CALLER_HEADERS, "X-DFO-Mint-Admission": "background"},
        )

    assert resp.status_code == 200, resp.text
    (line,) = _lines(caplog)
    assert line["door"] == "mint"
    assert line["admission"] == "background"


@pytest.mark.parametrize(
    ("headers", "surface", "caller", "source"),
    [
        pytest.param(
            {**_CALLER_HEADERS, "x-dfo-surface": "studio"},
            "direct",
            "address",
            "address",
            id="unvouched-studio-is-direct",
        ),
        pytest.param(
            {**_STUDIO_HEADERS, "x-dfo-surface": "api"},
            "studio",
            _CONVERSATION,
            "vouched",
            id="conversation-overrules-vouched-api",
        ),
        pytest.param(
            {
                "x-dfo-caller-principal": _PRINCIPAL,
                "x-dfo-caller": _ACCOUNT,
                "x-dfo-surface": "api",
            },
            "api",
            _ACCOUNT,
            "vouched",
            id="vouched-account",
        ),
    ],
)
@pytest.mark.usefixtures("vouching")
def test_the_surface_is_believed_only_beside_the_principal(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    caller_key: str,  # noqa: F811
    headers: dict[str, str],
    surface: str,
    caller: str,
    source: str,
):
    rig = _Rig("fetched", monkeypatch, dataset="place")
    frame = rig.frame

    with caplog.at_level(logging.INFO, logger=_LOGGER):
        resp = rig.client.get(
            f"/api/datasets/{frame['spec_id']}/{frame['content_version']}", headers=headers
        )

    assert resp.status_code == 200, resp.text
    (line,) = _lines(caplog)
    assert line["door"] == "snapshot"
    assert line["surface"] == surface
    assert line["caller"] == (caller_key if caller == "address" else caller)
    assert line["caller_source"] == source
    assert line["measures"] == [_PLACE_STAT_VAR]
    assert line["rows_served"] == 0


@pytest.mark.usefixtures("vouching")
def test_the_line_carries_the_turn_a_studio_caller_names(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    rig = _Rig("fetched", monkeypatch, dataset="place")
    frame = rig.frame
    turn = "tr_" + "0123456789abcdef"

    with caplog.at_level(logging.INFO, logger=_LOGGER):
        resp = rig.client.get(
            f"/api/datasets/{frame['spec_id']}/{frame['content_version']}",
            headers={**_STUDIO_HEADERS, "x-dfo-turn": turn},
        )

    assert resp.status_code == 200, resp.text
    (line,) = _lines(caplog)
    assert line["turn_id"] == turn
    assert line["turn_id"] != line["trace_id"]


@pytest.mark.parametrize(
    ("caller", "mcp_client"),
    [
        ("ip:" + "ab" * 16, "Anthropic/ClaudeAI"),
        (_ACCOUNT, "Anthropic/ClaudeAI"),
        (_CONVERSATION, None),
    ],
    ids=["public-caller", "account", "conversation"],
)
@pytest.mark.usefixtures("vouching")
def test_the_line_names_the_mcp_client_a_public_caller_used(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    caller: str,
    mcp_client: str | None,
):
    rig = _Rig("fetched", monkeypatch, dataset="place")
    frame = rig.frame

    with caplog.at_level(logging.INFO, logger=_LOGGER):
        resp = rig.client.get(
            f"/api/datasets/{frame['spec_id']}/{frame['content_version']}",
            headers={
                "x-dfo-caller-principal": _PRINCIPAL,
                "x-dfo-caller": caller,
                "x-dfo-mcp-client": "Anthropic/ClaudeAI",
            },
        )

    assert resp.status_code == 200, resp.text
    (line,) = _lines(caplog)
    assert line["mcp_client"] == mcp_client
    (record,) = [r for r in caplog.records if r.name == _LOGGER]
    assert "mcp_client" not in record.getMessage()


@pytest.mark.usefixtures("vouching")
def test_a_studio_caller_prepares_links_and_pins(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    """A vouched `conversation:` caller holds allowances keyed on the conversation, so the
    allowance doors serve it with no forwarded-for entry."""
    rig = _Rig("fetched", monkeypatch, dataset="place")
    frame = rig.frame
    path = f"/api/datasets/{frame['spec_id']}/{frame['content_version']}"
    [artifact] = rig.client.get(path).json()["artifacts"][:1]

    with caplog.at_level(logging.INFO, logger=_LOGGER):
        prepared = rig.client.post(
            "/api/datasets/exports",
            json={"frame": frame, "format": "csv", "bundle": False},
            headers=_STUDIO_HEADERS,
        )
        link = rig.client.get(
            f"/api/datasets/exports/{prepared.json()['export_id']}",
            headers=_STUDIO_HEADERS,
            follow_redirects=False,
        )
        pinned = rig.client.post(
            f"{path}/pin",
            json={"schema_version": 1, "artifact_digest": artifact["artifact_digest"]},
            headers=_STUDIO_HEADERS,
        )

    assert prepared.status_code == 200, prepared.text
    assert link.status_code == 302, link.text
    assert pinned.status_code == 200, pinned.text
    export, signed = _lines(caplog)
    assert (export["door"], signed["door"]) == ("export", "export_link")
    for line in (export, signed):
        assert line["export_id"] == prepared.json()["export_id"]
        assert line["caller"] == _CONVERSATION
        assert line["surface"] == "studio"
        assert line["rows_available"] == prepared.json()["rows"]
    assert (export["rows_served"], signed["rows_served"]) == (0, prepared.json()["rows"])


@pytest.mark.usefixtures("vouching")
def test_a_studio_caller_runs_an_analysis(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    rig = _Rig("derived", monkeypatch)

    with caplog.at_level(logging.INFO, logger=_LOGGER):
        resp = rig.client.post(
            "/api/datasets/analysis",
            json={"tree": rig.frame, "latest": True},
            headers=_STUDIO_HEADERS,
        )

    assert resp.status_code == 200, resp.text
    answer = resp.json()
    (line,) = _lines(caplog)
    member = answer["ref"]["members"][0]
    assert line["door"] == "analysis"
    assert (line["spec_id"], line["content_version"]) == (
        member["spec"]["spec_id"],
        member["content_version"],
    )
    assert line["spec_id"].startswith("ops_")
    assert (line["caller"], line["surface"], line["user_agent"]) == (_CONVERSATION, "studio", None)
    assert line["measures"] is None
    assert line["measure_count"] == answer["stat_var_count"]
    assert (line["rows_available"], line["rows_served"]) == (answer["rows"], 0)


def test_a_derived_file_serves_the_frames_rows(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    rig = _Rig("derived", monkeypatch)
    frame = rig.frame

    with caplog.at_level(logging.INFO, logger=_LOGGER):
        resp = rig.client.get(
            f"/api/datasets/derived/{frame['spec_id']}/{frame['content_version']}/file"
            "?format=csv&bundle=false",
            headers=_CALLER_HEADERS,
        )

    assert resp.status_code == 200, resp.text
    rows = len(resp.text.strip().splitlines()) - 1
    (line,) = _lines(caplog)
    assert line["door"] == "derived_file"
    assert (line["spec_id"], line["content_version"]) == (
        frame["spec_id"],
        frame["content_version"],
    )
    assert (line["rows_available"], line["rows_served"]) == (rows, rows)
    assert line["measures"] is None


def test_a_derived_manifest_read_logs_as_a_snapshot_read_does(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    rig = _Rig("derived", monkeypatch)
    frame = rig.frame

    with caplog.at_level(logging.INFO, logger=_LOGGER):
        resp = rig.client.get(
            f"/api/datasets/derived/{frame['spec_id']}/{frame['content_version']}",
            headers=_CALLER_HEADERS,
        )

    assert resp.status_code == 200, resp.text
    (line,) = _lines(caplog)
    assert line["door"] == "derived"
    assert (line["spec_id"], line["content_version"]) == (
        frame["spec_id"],
        frame["content_version"],
    )
    assert line["rows_served"] == 0


def test_a_response_that_fails_to_build_logs_no_line(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    """The snapshot door builds its response after the timed block, and logs the line only once
    the response exists."""
    rig = _Rig("fetched", monkeypatch, dataset="place")
    frame = rig.frame

    def unbuildable(*args: object, **kwargs: object) -> object:
        raise ValueError("the manifest does not encode")

    monkeypatch.setattr(snapshot, "linked_under", unbuildable)
    with caplog.at_level(logging.INFO, logger=_LOGGER):
        resp = rig.client.get(
            f"/api/datasets/{frame['spec_id']}/{frame['content_version']}",
            headers=_CALLER_HEADERS,
        )

    assert resp.status_code == 500
    assert _lines(caplog) == []


def test_a_file_selector_read_serves_the_versions_rows(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    rig = _Rig("fetched", monkeypatch, dataset="place")
    frame = rig.frame

    with caplog.at_level(logging.INFO, logger=_LOGGER):
        resp = rig.client.get(
            f"/api/datasets/{frame['spec_id']}/{frame['content_version']}/file"
            "?format=parquet&bundle=false",
            headers={
                **_CALLER_HEADERS,
                "X-DFO-Client": "dfo-python/0.1.0 (CPython 3.14)",
                "User-Agent": "dfo-python/0.1.0 (CPython 3.14)",
            },
            follow_redirects=False,
        )

    assert resp.status_code == 302, resp.text
    (line,) = _lines(caplog)
    assert line["door"] == "file_selector"
    assert line["client"] == "dfo-python/0.1.0"
    assert line["user_agent"] == "dfo-python/0.1.0 (CPython 3.14)"
    assert line["surface"] == "direct"
    assert line["rows_served"] == rig.coverage_rows
    assert line["measures"] is None
