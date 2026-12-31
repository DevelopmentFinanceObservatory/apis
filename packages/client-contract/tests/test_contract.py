"""The accessors read the packaged contract, and a missing record set fails
loudly rather than reading as an empty suite."""

from __future__ import annotations

import re
from pathlib import Path

import jsonschema
import pytest

import dfo_client_contract
from dfo_client_contract import contract


def test_every_rule_file_is_listed() -> None:
    rules_dir = dfo_client_contract.contract_dir() / "rules"
    files = {p.stem for p in rules_dir.glob("*.json")} - {"rules.schema"}
    assert files == set(dfo_client_contract.RULES)


def test_the_served_document_names_its_commit() -> None:
    source = dfo_client_contract.served_source()
    assert dfo_client_contract.openapi()["openapi"].startswith("3.")
    assert len(source["commit"]) == 40


def test_website_route_tombstones_publish_disjoint_patterns_and_recovery_only_rows() -> (
    None
):
    rows = {
        row["path"]: row for row in dfo_client_contract.route_tombstones()["routes"]
    }
    patterns = dfo_client_contract.route_tombstones_schema()["x-segment-patterns"]
    assert re.fullmatch(patterns["dataset"], "spec_" + "a" * 32)
    assert not re.fullmatch(patterns["dataset"], "healthz")
    assert not re.fullmatch(patterns["version"], "versions")
    assert not re.fullmatch(patterns["dataset"], "operations")
    assert rows["/api/graph/schema/node/{ref+}"]["next"] == [
        {"method": "GET", "href": "/v2/graph/node/detail?id={ref}"}
    ]
    for path in ("/api/datasets/{dataset}", "/api/datasets/{dataset}/{version}"):
        assert rows[path]["redirect"] is True
    assert rows["/api/graph/variables/table"]["redirect"] is False
    for suffix in ("", "/file", "/files/{digest}"):
        row = rows[f"/api/datasets/derived/{{ops}}/{{ocv}}{suffix}"]
        assert row["next"] == [{"method": "GET", "href": "/v2/datasets/{ops}"}]


def test_records_load() -> None:
    assert dfo_client_contract.scenarios()
    assert dfo_client_contract.ref_examples()
    assert dfo_client_contract.saved_file_examples()
    assert dfo_client_contract.saved_file_schema()["title"] == "Saved file"
    assert dfo_client_contract.provenance_examples()
    assert dfo_client_contract.provenance_schema()["title"] == "Provenance"


@pytest.mark.parametrize(
    "load",
    [
        contract.scenarios,
        contract.ref_examples,
        contract.saved_file_examples,
        contract.provenance_examples,
    ],
)
def test_an_empty_record_set_is_a_hard_failure(
    load: object, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "scenarios").mkdir()
    (tmp_path / "refs").mkdir()
    (tmp_path / "saved-files").mkdir()
    (tmp_path / "provenance").mkdir()
    monkeypatch.setattr(contract, "contract_dir", lambda: tmp_path)
    assert callable(load)
    with pytest.raises(RuntimeError, match="no records found"):
        load()


def test_an_unknown_rule_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown rule"):
        dfo_client_contract.rule("cache")


def test_client_codes_are_sorted_and_listed_once() -> None:
    client = [row["code"] for row in dfo_client_contract.client_codes()["codes"]]
    assert client == sorted(set(client))
    assert dfo_client_contract.client_codes_schema()["title"] == "Client codes"


def test_client_code_tables_share_codes_only_with_the_refusal_codes() -> None:
    """A client or proxy code may share a refusal code's spelling, which the
    validator holds to the same meaning; no other two tables share a code."""
    tables = {
        name: {row["code"] for row in table["codes"]}
        for name, table in (
            ("client", dfo_client_contract.client_codes()),
            ("proxy", dfo_client_contract.proxy_codes()),
            ("warning", dfo_client_contract.warning_codes()),
        )
    }
    refusals = {row["code"] for row in dfo_client_contract.actions()["codes"]}
    assert not tables["client"] & tables["proxy"]
    assert not tables["warning"] & (tables["client"] | tables["proxy"] | refusals)
    assert dfo_client_contract.proxy_codes_schema()["title"] == "Proxy codes"
    assert dfo_client_contract.warning_codes_schema()["title"] == "Warning codes"


@pytest.mark.parametrize(
    ("format_version", "prefix", "valid"),
    [
        (1, "spec_", True),
        (1, "ops_", False),
        (2, "spec_", True),
        (2, "ops_", True),
        (3, "spec_", False),
    ],
)
def test_a_saved_check_names_a_calculation_only_in_format_2(
    format_version: int, prefix: str, valid: bool
) -> None:
    head = {"spec_id": prefix + "a" * 32, "content_version": "cv_" + "b" * 32}
    saved = {"format_version": format_version, "heads": [head]}
    schema = jsonschema.Draft202012Validator(contract.stored_versions_schema())
    assert schema.is_valid(saved) is valid
