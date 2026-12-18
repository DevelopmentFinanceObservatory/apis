"""The consumer copies checked outside the projection itself."""

import json
from pathlib import Path

import pytest

from scripts import check_consumer_fixtures as check
from scripts import project_consumer_fixtures as fixtures


def test_a_matching_manifest_cannot_hide_a_changed_contract_or_original(tmp_path: Path) -> None:
    for name in check._CONTRACTS:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((fixtures.REPO_ROOT / "src/dfo_apis/v2/openapi.json").read_bytes())
    ai = tmp_path / fixtures.DEFAULT_MANIFEST["consumers"]["ai"]["out"]
    (ai / "v1").mkdir(parents=True)
    rows = []
    for country in ("Kenya", "Ghana"):
        value = {"country": country}
        file = f"{country}.json"
        rows.append({"v2": file, "v1_sha256": fixtures.v1_sha256(value)})
        (ai / "v1" / file).write_text(json.dumps(value), encoding="utf-8")
    (ai / fixtures.MANIFEST_NAME).write_text(json.dumps({"rows": rows}), encoding="utf-8")
    originals = {row["v2"]: row["v1_sha256"] for row in rows}
    assert check._copy_errors(tmp_path, originals) == []

    (tmp_path / check._CONTRACTS[0]).write_bytes(b"{}")
    (ai / "orphan.json").write_bytes(b"{}")
    (ai / "v1/Kenya.json").rename(ai / "v1/other.json")
    (ai / "v1/Ghana.json").write_bytes(b'{"country":"Kenya"}')
    rows[1]["v1_sha256"] = originals["Kenya.json"]
    (ai / fixtures.MANIFEST_NAME).write_text(json.dumps({"rows": rows}), encoding="utf-8")
    assert check._copy_errors(tmp_path, originals) == [
        f"contract differs: {check._CONTRACTS[0]}",
        "Unlisted answer: services/data-mcp/tests/fixtures-v2/orphan.json",
        "AI original differs: Ghana.json",
        "AI original differs: Kenya.json",
        "AI original differs: other.json",
    ]


def test_website_dependencies_must_match_the_selected_revision(tmp_path: Path) -> None:
    repo = tmp_path / "website"
    modules = repo / "node_modules"
    (modules / "@developmentfinance/client").mkdir(parents=True)
    (modules / ".pnpm").mkdir()
    installed = modules / ".pnpm/lock.yaml"
    (tmp_path / "pnpm-lock.yaml").write_bytes(b"selected")
    installed.write_bytes(b"other")
    with pytest.raises(SystemExit, match="pnpm"):
        check._website_modules(repo, tmp_path)
    installed.write_bytes(b"selected")
    assert check._website_modules(repo, tmp_path) == modules
