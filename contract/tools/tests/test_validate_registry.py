"""Tests for tools/validate_registry.py and the schema it applies.

Run with: uv run --with jsonschema --with pyarrow --with pytest pytest contract/tools/tests -q
(importing tools/validate_registry.py imports jsonschema at module scope,
so a plain interpreter needs it on the path; `--with` provisions it for the
one invocation without a project-level dependency).
"""

from __future__ import annotations

import json
from typing import Any

import pytest
import validate_registry

_TAG = "v-test"
_PROBLEM = {"endpoint": "v2", "channel": "problem_details", "http_status": 422}
_MCP = {"endpoint": "mcp.tools", "channel": "mcp_refusal"}
_WARNING = {"endpoint": "v2", "channel": "warning"}


def _entry(*mappings: dict[str, Any], **overrides: Any) -> dict[str, Any]:
    return {
        "code": "widget_missing",
        "classification": "refusal",
        "definition": "The requested widget is not available.",
        "owning_contract": "search",
        "owner": "search-team",
        "introduced_in": "v1",
        "mappings": list(mappings),
        **overrides,
    }


def _document(codes: dict[str, Any], *warnings: str) -> dict[str, Any]:
    return {
        "x-problem-registry": {"description": "Statuses.", **codes},
        "x-warning-codes": {
            "description": "Warnings.",
            **{code: {"severity": "warn"} for code in warnings},
        },
    }


@pytest.mark.parametrize(
    ("entry", "valid"),
    [
        pytest.param(_entry(_PROBLEM, _MCP), True, id="problem-and-mcp"),
        pytest.param(_entry(_WARNING, classification="warning"), True, id="warning"),
        pytest.param(
            _entry({"endpoint": "v2", "channel": "answer_refusal"}), True, id="answer-refusal"
        ),
        pytest.param(_entry(), False, id="no-mapping"),
        pytest.param(_entry(_WARNING), False, id="refusal-on-the-warning-channel"),
        pytest.param(
            _entry(_PROBLEM, classification="warning"), False, id="warning-on-a-refusal-channel"
        ),
        pytest.param(
            _entry({"endpoint": "v2", "channel": "problem_details"}), False, id="no-status"
        ),
        pytest.param(_entry({**_MCP, "http_status": 422}), False, id="status-off-a-problem"),
        pytest.param(
            _entry({"endpoint": "v2", "channel": "mcp_refusal"}), False, id="mcp-refusal-on-http"
        ),
        pytest.param(
            _entry({**_PROBLEM, "endpoint": "mcp.tools"}), False, id="problem-on-mcp-tools"
        ),
        pytest.param(
            _entry({"endpoint": "platform.any", "channel": "answer_refusal"}),
            False,
            id="answer-refusal-on-the-platform",
        ),
        pytest.param(_entry({**_PROBLEM, "endpoint": "search.resolve"}), False, id="endpoint"),
        pytest.param(_entry({**_PROBLEM, "operations": ["GET /v2"]}), False, id="extra-member"),
        pytest.param(_entry(_PROBLEM, lifecycle="active"), False, id="extra-field"),
    ],
)
def test_the_schema_holds_an_entry_to_its_channels(entry: dict[str, Any], valid: bool) -> None:
    schema = json.loads(validate_registry.SCHEMA_PATH.read_text())
    problems = validate_registry.check_schema({"format_version": 3, "entries": [entry]}, schema)
    assert (problems == []) is valid, problems


@pytest.mark.parametrize(
    ("entries", "expected"),
    [
        pytest.param([_entry(_PROBLEM), _entry(_MCP)], "duplicate code", id="duplicate"),
        pytest.param(
            [_entry(_PROBLEM), _entry(_PROBLEM, code="a_code")], "not sorted", id="unsorted"
        ),
        pytest.param([_entry(_MCP, _MCP)], "repeated", id="mapping-repeated"),
        pytest.param(
            [_entry(_PROBLEM, {**_PROBLEM, "endpoint": "platform.any", "http_status": 404})],
            "a code has one",
            id="two-statuses",
        ),
    ],
)
def test_check_entries_refuses(entries: list[dict[str, Any]], expected: str) -> None:
    [problem] = validate_registry.check_entries(entries)
    assert expected in problem


@pytest.mark.parametrize(
    ("entries", "changed"),
    [
        pytest.param([_entry(_PROBLEM)], None, id="same"),
        pytest.param([_entry(_MCP, causes=["x_y"])], None, id="mappings-and-causes"),
        pytest.param([], None, id="deleted"),
        pytest.param([_entry(_PROBLEM, code="other")], None, id="new-code"),
        pytest.param([_entry(_PROBLEM, definition="Another.")], "definition", id="definition"),
        pytest.param([_entry(_PROBLEM, owner="ops")], "owner", id="owner"),
    ],
)
def test_a_published_code_keeps_its_meaning(
    entries: list[dict[str, Any]], changed: str | None
) -> None:
    problems = validate_registry.check_meanings(entries, [_entry(_PROBLEM)], baseline=_TAG)
    assert len(problems) == (changed is not None), problems
    assert all(f"['{changed}']" in problem for problem in problems)


def test_a_published_status_the_v2_document_does_not_give_is_fixed() -> None:
    platform = {"endpoint": "platform.any", "channel": "problem_details", "http_status": 504}
    changed = [_entry({**platform, "http_status": 408}, {**_PROBLEM, "http_status": 410})]

    (problem,) = validate_registry.check_meanings(
        changed, [_entry(platform, _PROBLEM)], baseline=_TAG
    )

    assert "('platform.any', 'problem_details') changed from 504 to 408" in problem


def test_a_v2_rewrite_takes_the_documents_mappings_and_causes() -> None:
    document = _document(
        {
            "derive_step_invalid": {"status": 422, "causes": ["join_collision", "gap_year"]},
            "out_of_scope": {"status": 200, "in_answer": True},
        },
        "loose_match",
    )
    entries = [
        _entry(_MCP, {**_PROBLEM, "http_status": 400}, code="derive_step_invalid", causes=["old"]),
        _entry(_WARNING, code="left_the_document"),
        _entry(_MCP, code="loose_match"),
        _entry(_MCP, code="mcp_only"),
        _entry(_MCP, code="out_of_scope"),
    ]
    assert validate_registry.check_v2_codes(entries, document)

    written = validate_registry.write_v2(entries, document)

    assert validate_registry.check_v2_codes(written, document) == []
    assert {entry["code"]: entry["mappings"] for entry in written} == {
        "derive_step_invalid": [_MCP, _PROBLEM],
        "loose_match": [_MCP, _WARNING],
        "mcp_only": [_MCP],
        "out_of_scope": [_MCP, {"endpoint": "v2", "channel": "answer_refusal"}],
    }
    assert {entry["code"]: entry["causes"] for entry in written if "causes" in entry} == {
        "derive_step_invalid": ["gap_year", "join_collision"]
    }


@pytest.mark.parametrize(
    ("document", "expected"),
    [
        pytest.param(
            _document({"widget_missing": {"status": 422}, "b_code": {"status": 404}}),
            "b_code: src/dfo_apis/v2/openapi.json registers it; add its entry",
            id="problem-without-an-entry",
        ),
        pytest.param(
            _document({"widget_missing": {"status": 422}}, "loose_match"),
            "loose_match: src/dfo_apis/v2/openapi.json registers it; add its entry",
            id="warning-without-an-entry",
        ),
        pytest.param(
            _document({"widget_missing": {"status": 400}}), "the document gives", id="status"
        ),
        pytest.param(_document({}), "the document gives []", id="code-left-the-document"),
        pytest.param(
            _document({"widget_missing": {"status": 422, "causes": ["x_y"]}}),
            "its causes are None",
            id="causes",
        ),
    ],
)
def test_check_v2_codes_refuses_a_registry_the_document_disagrees_with(
    document: dict[str, Any], expected: str
) -> None:
    [problem] = validate_registry.check_v2_codes([_entry(_PROBLEM)], document)
    assert expected in problem


def test_baseline_is_required_without_a_release_tag(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(validate_registry, "latest_release_tag", lambda: None)
    assert validate_registry.resolve_baseline("origin/main") == "origin/main"
    with pytest.raises(validate_registry.ValidationError, match="--baseline"):
        validate_registry.resolve_baseline(None)

    def _unreachable(ref: str) -> Any:
        raise AssertionError(f"read the registry at {ref!r} with no baseline")

    monkeypatch.setattr(validate_registry, "registry_at_ref", _unreachable)
    assert validate_registry.main([]) == 1
    assert "--baseline" in capsys.readouterr().err


def test_baseline_defaults_to_the_latest_release_tag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(validate_registry, "latest_release_tag", lambda: _TAG)
    assert validate_registry.resolve_baseline(None) == _TAG
