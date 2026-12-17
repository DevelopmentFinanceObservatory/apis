"""The consumer copies checked outside the projection itself."""

import json
from pathlib import Path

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
    assert check._copy_errors(tmp_path) == []

    (tmp_path / check._CONTRACTS[0]).write_bytes(b"{}")
    (ai / "orphan.json").write_bytes(b"{}")
    (ai / "v1/Kenya.json").rename(ai / "v1/other.json")
    (ai / "v1/Ghana.json").write_bytes(b'{"country":"Kenya"}')
    assert check._copy_errors(tmp_path) == [
        f"contract differs: {check._CONTRACTS[0]}",
        "Unlisted answer: services/data-mcp/tests/fixtures-v2/orphan.json",
        "AI original differs: Ghana.json",
        "AI original differs: Kenya.json",
        "AI original differs: other.json",
    ]
