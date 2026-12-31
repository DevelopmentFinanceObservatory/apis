"""Tests for tools/validate_registry.py's check_immutability, specifically the
`mappings`-growth rule: mappings are matched against the baseline by `(endpoint,
channel)`, a matched pair may only add doors and must keep its `http_status`,
and a new key is permitted when its channel is legal for the entry's
classification. Every other field stays byte-equal to what the baseline
published, and reordering `mappings` changes nothing.

Also tests schema_legal_doors' retirement carve-out: a door dropped from the
schema's own doors enum (`spec_resubmit` is the real example) may disappear
from a published mapping's `doors`, or take its whole mapping with it if it was
the mapping's only door, without either counting as narrowing; a door still
in the enum may not shrink, even alongside a retired one in the same mapping.

Also tests check_entries' precondition for that matching: an entry's
`mappings` may not repeat an `(endpoint, channel)` pair.

Also tests the per-operation rules: a published mapping's `operations` only
grow, a published mapping from format version 1, which lists none, may be
narrowed once, and check_entries refuses operations out of order.

Also tests the schema's coupling of `mappings`: doors to endpoints,
operations to endpoints, and `mcp.tools` to `mcp_refusal` in both
directions.

Also tests the rules for a published operation leaving a mapping: allowed
when its route is gone from the schema's operation rule (the review's
retirement of `GET /api/presentation/share-sample`, replayed on the real
registry) or when the corrections file names it, refused otherwise; the
corrections file's own checks; the explicit baseline; and that every endpoint
in the schema's vocabulary has exactly one operation rule.

Run with: uv run --with jsonschema --with pyarrow --with pytest pytest contract/tools/tests -q
(importing tools/validate_registry.py imports jsonschema at module scope,
so a plain interpreter needs it on the path; `--with` provisions it for the
one invocation without a project-level dependency).
"""

from __future__ import annotations

import importlib.util
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator

CheckFn = Callable[..., list[str]]

_MODULE_PATH = Path(__file__).resolve().parent.parent / "validate_registry.py"
_spec = importlib.util.spec_from_file_location("validate_registry", _MODULE_PATH)
validate_registry = importlib.util.module_from_spec(_spec)
sys.modules["validate_registry"] = validate_registry
_spec.loader.exec_module(validate_registry)

_TAG = "v-test"
_SCHEMA_PATH = Path(__file__).resolve().parents[2] / "schemas/registry/code-registry.schema.json"

_OLD_MAPPINGS: list[dict[str, Any]] = [
    {
        "endpoint": "search.resolve",
        "channel": "no_data_reason",
        "doors": ["raw_text", "parsed"],
    },
    {
        "endpoint": "search.options",
        "channel": "problem_details",
        "http_status": 409,
        "doors": ["options"],
    },
]


def _entry(mappings: list[dict[str, Any]], **overrides: Any) -> dict[str, Any]:
    entry = {
        "code": "widget_missing",
        "classification": "refusal",
        "definition": "The requested widget is not available.",
        "owning_contract": "search",
        "owner": "search-team",
        "introduced_in": "v1",
        "mappings": mappings,
        "lifecycle": "active",
    }
    entry.update(overrides)
    return entry


def _legal_doors() -> frozenset[str]:
    """The real schema's current door vocabulary (see schema_legal_doors),
    read once so tests exercise the actual enum rather than a hand-rolled
    stand-in. `spec_resubmit` is absent from it -- it was retired from
    schemas/registry/code-registry.schema.json's own doors enum -- which is
    what lets the retirement tests below use it as a realistic example.
    """
    schema = json.loads(_SCHEMA_PATH.read_text())
    return validate_registry.schema_legal_doors(schema)


def _schema() -> Any:
    return json.loads(_SCHEMA_PATH.read_text())


@pytest.fixture
def check() -> CheckFn:
    """Run check_immutability against one fixed published entry, with no git
    involved: the baseline registry is a literal holding `old_entry`.
    `legal_doors` defaults to the real schema's current door enum, the
    operation rules to the real schema's, and the corrections to none.
    """

    def _run(
        new_entry: dict[str, Any],
        old_entry: dict[str, Any] | None = None,
        legal_doors: frozenset[str] | None = None,
        format_version: int = 2,
        corrections: frozenset[tuple[str, str, str, str]] = frozenset(),
    ) -> list[str]:
        old = old_entry if old_entry is not None else _entry(_OLD_MAPPINGS)
        return validate_registry.check_immutability(
            [new_entry],
            {"format_version": format_version, "entries": [old]},
            baseline=_TAG,
            legal_doors=legal_doors if legal_doors is not None else _legal_doors(),
            operation_rules=validate_registry.schema_operation_rules(_schema()),
            corrections=corrections,
        )

    return _run


def test_new_door_on_existing_mapping_passes(check: CheckFn) -> None:
    new_mappings = [
        {
            "endpoint": "search.resolve",
            "channel": "no_data_reason",
            "doors": ["raw_text", "parsed", "dataset_resubmit"],
        },
        _OLD_MAPPINGS[1],
    ]
    assert check(_entry(new_mappings)) == []


def test_new_mapping_with_matching_channel_passes(check: CheckFn) -> None:
    new_mappings = [
        *_OLD_MAPPINGS,
        {
            "endpoint": "search.options",
            "channel": "no_data_reason",
            "doors": ["options"],
        },
    ]
    assert check(_entry(new_mappings)) == []


def test_new_mapping_with_channel_outside_classification_fails(check: CheckFn) -> None:
    new_mappings = [
        *_OLD_MAPPINGS,
        {"endpoint": "search.resolve", "channel": "diagnostics_warning"},
    ]
    problems = check(_entry(new_mappings))
    assert len(problems) == 1
    assert "diagnostics_warning" in problems[0]
    assert "not permitted" in problems[0]


@pytest.mark.parametrize(
    ("endpoint", "channel", "classification", "expected"),
    [
        ("datasets.mint", "manifest_warning", "warning", []),
        ("datasets.mint", "manifest_warning", "refusal", ["manifest_warning"]),
        ("mcp.tools", "mcp_refusal", "refusal", []),
        ("mcp.tools", "mcp_refusal", "warning", ["mcp_refusal"]),
    ],
)
def test_new_mapping_channel_suits_classification(
    check: CheckFn,
    endpoint: str,
    channel: str,
    classification: str,
    expected: list[str],
) -> None:
    new_mappings = [
        *_OLD_MAPPINGS,
        {"endpoint": endpoint, "channel": channel},
    ]
    problems = check(
        _entry(new_mappings, classification=classification),
        old_entry=_entry(_OLD_MAPPINGS, classification=classification),
    )
    for fragment in expected:
        assert any(fragment in problem for problem in problems)
    if not expected:
        assert problems == []


def test_door_removed_fails(check: CheckFn) -> None:
    new_mappings = [
        {
            "endpoint": "search.resolve",
            "channel": "no_data_reason",
            "doors": ["raw_text"],
        },
        _OLD_MAPPINGS[1],
    ]
    problems = check(_entry(new_mappings))
    assert len(problems) == 1
    assert "dropped door(s) ['parsed']" in problems[0]


def test_retired_door_may_disappear_from_a_mapping_that_also_keeps_other_doors(
    check: CheckFn,
) -> None:
    """A door the schema no longer defines (`spec_resubmit`, retired from
    schemas/registry/code-registry.schema.json's own doors enum) may drop out
    of a matched mapping's `doors` without counting as narrowing -- the
    schema's own retirement released every mapping that named it."""
    old_mappings = [
        {
            "endpoint": "search.resolve",
            "channel": "no_data_reason",
            "doors": ["raw_text", "parsed", "spec_resubmit"],
        },
        _OLD_MAPPINGS[1],
    ]
    new_mappings = [
        {
            "endpoint": "search.resolve",
            "channel": "no_data_reason",
            "doors": ["raw_text", "parsed"],
        },
        _OLD_MAPPINGS[1],
    ]
    assert check(_entry(new_mappings), old_entry=_entry(old_mappings)) == []


def test_still_legal_door_may_not_shrink_even_alongside_a_retired_one(
    check: CheckFn,
) -> None:
    """Retirement excuses only the retired door itself; a still-legal door
    (`raw_text`) dropped from the same mapping is a real narrowing and still
    fails."""
    old_mappings = [
        {
            "endpoint": "search.resolve",
            "channel": "no_data_reason",
            "doors": ["raw_text", "parsed", "spec_resubmit"],
        },
        _OLD_MAPPINGS[1],
    ]
    new_mappings = [
        {
            "endpoint": "search.resolve",
            "channel": "no_data_reason",
            "doors": ["parsed"],
        },
        _OLD_MAPPINGS[1],
    ]
    problems = check(_entry(new_mappings), old_entry=_entry(old_mappings))
    assert len(problems) == 1
    assert "dropped door(s) ['raw_text']" in problems[0]


def test_mapping_whose_only_door_was_retired_may_be_removed(check: CheckFn) -> None:
    """A mapping whose only published door was `spec_resubmit` (e.g.
    `resolution_ambiguous`'s real registry history) may disappear entirely
    once that door retires -- under the current schema it never had a live
    door left to lose."""
    old_mappings = [
        {
            "endpoint": "search.resolve",
            "channel": "no_data_reason",
            "doors": ["spec_resubmit"],
        },
        _OLD_MAPPINGS[1],
    ]
    new_mappings = [_OLD_MAPPINGS[1]]
    assert check(_entry(new_mappings), old_entry=_entry(old_mappings)) == []


def test_channel_changed_fails_naming_removed_key(check: CheckFn) -> None:
    new_mappings = [
        {
            "endpoint": "search.resolve",
            "channel": "unsupported_code",
            "doors": ["raw_text", "parsed"],
        },
        _OLD_MAPPINGS[1],
    ]
    problems = check(_entry(new_mappings))
    assert len(problems) == 1
    assert "removed" in problems[0]
    assert "'search.resolve'" in problems[0]
    assert "'no_data_reason'" in problems[0]


@pytest.mark.parametrize("format_version", [1, 2])
def test_status_changed_fails(check: CheckFn, format_version: int) -> None:
    new_mappings = [
        _OLD_MAPPINGS[0],
        {**_OLD_MAPPINGS[1], "http_status": 422},
    ]
    problems = check(_entry(new_mappings), format_version=format_version)
    assert len(problems) == 1
    assert "http_status changed from 409 to 422" in problems[0]


_SHARE_READ = "GET /api/presentation/shares/{share_id}"
_SHARE_CREATE = "POST /api/presentation/shares"


@pytest.mark.parametrize(
    ("format_version", "old_operations", "new_operations", "expected"),
    [
        pytest.param(
            1,
            [_SHARE_CREATE, _SHARE_READ],
            [_SHARE_CREATE],
            [],
            id="format-1-narrows-once",
        ),
        pytest.param(2, [_SHARE_CREATE], [_SHARE_CREATE, _SHARE_READ], [], id="grows"),
        pytest.param(
            2,
            [_SHARE_CREATE, _SHARE_READ],
            [_SHARE_CREATE],
            [f"dropped operation(s) [{_SHARE_READ!r}]"],
            id="drops",
        ),
    ],
)
def test_operations_only_grow(
    check: CheckFn,
    format_version: int,
    old_operations: list[str],
    new_operations: list[str],
    expected: list[str],
) -> None:
    old_mapping: dict[str, Any] = {
        "endpoint": "presentation.shares",
        "operations": old_operations,
        "channel": "problem_details",
        "http_status": 413,
    }
    new_mapping = {**old_mapping, "operations": new_operations}
    problems = check(
        _entry([new_mapping]),
        old_entry=_entry([old_mapping]),
        format_version=format_version,
    )
    assert len(problems) == len(expected)
    for problem, fragment in zip(problems, expected, strict=True):
        assert fragment in problem


def test_check_entries_rejects_unsorted_operations() -> None:
    mapping = {
        "endpoint": "presentation.shares",
        "operations": [_SHARE_CREATE, _SHARE_READ],
        "channel": "problem_details",
        "http_status": 404,
    }
    assert validate_registry.check_entries([_entry([mapping])]) != []
    mapping["operations"].sort()
    assert validate_registry.check_entries([_entry([mapping])]) == []


def test_mappings_reordered_passes(check: CheckFn) -> None:
    assert check(_entry(list(reversed(_OLD_MAPPINGS)))) == []


@pytest.mark.parametrize("format_version", [1, 2])
def test_non_mapping_field_change_fails(check: CheckFn, format_version: int) -> None:
    problems = check(
        _entry(_OLD_MAPPINGS, definition="A different definition entirely."),
        format_version=format_version,
    )
    assert len(problems) == 1
    assert "['definition']" in problems[0]


def test_check_entries_rejects_duplicate_mapping_key() -> None:
    entry = _entry(
        [
            {
                "endpoint": "search.resolve",
                "channel": "no_data_reason",
                "doors": ["raw_text"],
            },
            {
                "endpoint": "search.resolve",
                "channel": "no_data_reason",
                "doors": ["parsed"],
            },
        ]
    )
    problems = validate_registry.check_entries([entry])
    assert len(problems) == 1
    assert entry["code"] in problems[0]
    assert "'search.resolve'" in problems[0]
    assert "'no_data_reason'" in problems[0]


@pytest.fixture
def schema_validator() -> Draft202012Validator:
    schema = json.loads(_SCHEMA_PATH.read_text())
    return Draft202012Validator(schema["$defs"]["mapping"])


def _required_members(endpoint: str) -> dict[str, Any]:
    """What the real schema requires of a mapping onto `endpoint` beside its channel:
    `documents` on `platform.any`, else every operation the schema gives the endpoint, or
    nothing for an endpoint that takes neither."""
    if endpoint == "platform.any":
        return {"documents": ["v1"]}
    schema = json.loads(_SCHEMA_PATH.read_text())
    for clause in schema["$defs"]["mapping"]["allOf"]:
        const = clause["if"].get("properties", {}).get("endpoint", {}).get("const")
        operations = clause["then"].get("properties", {}).get("operations")
        if const == endpoint and operations is not None:
            return {"operations": operations["items"]["enum"]}
    return {}


@pytest.mark.parametrize(
    "endpoint",
    [
        "presentation.write",
        "presentation.frames",
        "presentation.component_read",
        "presentation.component_data",
        "datasets.mint",
        "datasets.options",
        "platform.any",
        "skills.list",
        "skills.fetch",
        "skills.resource",
    ],
)
def test_schema_rejects_doors_on_non_search_endpoint(
    schema_validator: Draft202012Validator, endpoint: str
) -> None:
    mapping = {
        "endpoint": endpoint,
        **_required_members(endpoint),
        "channel": "problem_details",
        "http_status": 400,
    }
    assert schema_validator.is_valid(mapping)
    assert not schema_validator.is_valid({**mapping, "doors": ["raw_text"]})


@pytest.mark.parametrize(
    ("endpoint", "doors"),
    [
        ("search.resolve", ["options"]),
        ("search.options", ["raw_text"]),
        ("search.options", ["dataset_resubmit"]),
    ],
)
def test_schema_rejects_invalid_search_doors(
    schema_validator: Draft202012Validator, endpoint: str, doors: list[str]
) -> None:
    mapping = {
        "endpoint": endpoint,
        **_required_members(endpoint),
        "channel": "problem_details",
        "http_status": 400,
    }
    assert schema_validator.is_valid(mapping)
    assert not schema_validator.is_valid({**mapping, "doors": doors})


@pytest.mark.parametrize(
    ("mapping", "valid"),
    [
        pytest.param(
            {"endpoint": "presentation.shares", "operations": [_SHARE_CREATE]},
            True,
            id="own-operation",
        ),
        pytest.param({"endpoint": "presentation.shares"}, False, id="route-endpoint-names-none"),
        pytest.param(
            {"endpoint": "presentation.write", "operations": [_SHARE_CREATE]},
            False,
            id="another-endpoints-operation",
        ),
        pytest.param(
            {"endpoint": "platform.any", "documents": ["v1"]}, True, id="platform-any-names-none"
        ),
        pytest.param(
            {"endpoint": "platform.any", "operations": [_SHARE_CREATE]},
            False,
            id="platform-any-names-one",
        ),
        pytest.param(
            {
                "endpoint": "graph.schema_node",
                "operations": ["GET /api/graph/schema/node/{dcid}"],
            },
            True,
            id="schema-node-read",
        ),
    ],
)
def test_schema_couples_operations_to_their_endpoint(
    schema_validator: Draft202012Validator, mapping: dict[str, Any], valid: bool
) -> None:
    problem = {**mapping, "channel": "problem_details", "http_status": 404}
    assert schema_validator.is_valid(problem) is valid


@pytest.mark.parametrize(
    ("mapping", "valid"),
    [
        ({"endpoint": "mcp.tools", "channel": "mcp_refusal"}, True),
        (
            {
                "endpoint": "mcp.tools",
                "channel": "problem_details",
                "http_status": 400,
            },
            False,
        ),
        ({"endpoint": "mcp.tools", "channel": "no_data_reason"}, False),
        (
            {
                "endpoint": "datasets.mint",
                "operations": ["POST /api/datasets"],
                "channel": "mcp_refusal",
            },
            False,
        ),
    ],
)
def test_schema_couples_mcp_tools_and_mcp_refusal(
    schema_validator: Draft202012Validator, mapping: dict[str, Any], valid: bool
) -> None:
    assert schema_validator.is_valid(mapping) is valid


_SHARE_SAMPLE = "GET /api/presentation/share-sample"
_REGISTRY_PATH = _SCHEMA_PATH.parents[2] / "registries/codes.json"


def _without_operation(document: Any, operation: str) -> Any:
    """A copy of a registry with `operation` removed from every mapping, and a
    mapping that named only `operation` removed whole."""
    copy = json.loads(json.dumps(document))
    for entry in copy["entries"]:
        for mapping in entry["mappings"]:
            if operation in (mapping.get("operations") or ()):
                mapping["operations"].remove(operation)
        entry["mappings"] = [m for m in entry["mappings"] if m.get("operations") != []]
    return copy


def _listings(document: Any, operation: str) -> list[tuple[str, str, str, str]]:
    """Every (code, endpoint, channel, operation) whose mapping lists `operation`."""
    return [
        (entry["code"], mapping["endpoint"], mapping["channel"], operation)
        for entry in document["entries"]
        for mapping in entry["mappings"]
        if operation in (mapping.get("operations") or ())
    ]


def _codes_listing(document: Any, operation: str) -> list[str]:
    return sorted({code for code, *_ in _listings(document, operation)})


def _published() -> Any:
    return json.loads(_REGISTRY_PATH.read_text())


def _compare(
    schema: Any,
    working: Any,
    corrections: frozenset[tuple[str, str, str, str]] = frozenset(),
) -> list[str]:
    """Publish the real registry as the baseline, then validate `working`
    against `schema` and compare it with the baseline."""
    return validate_registry.check_schema(working, schema) + validate_registry.check_immutability(
        working["entries"],
        _published(),
        baseline=_TAG,
        legal_doors=validate_registry.schema_legal_doors(schema),
        operation_rules=validate_registry.schema_operation_rules(schema),
        corrections=corrections,
    )


def _run_share_sample_drop(
    schema: Any, corrections: frozenset[tuple[str, str, str, str]] = frozenset()
) -> list[str]:
    """Drop the share-sample route from every mapping that names it."""
    return _compare(schema, _without_operation(_published(), _SHARE_SAMPLE), corrections)


def test_retired_route_may_leave_published_mappings() -> None:
    """The review's simulation: retiring the share-sample route from the
    schema's presentation.shares rule and from the registry passes."""
    schema = _schema()
    for clause in schema["$defs"]["mapping"]["allOf"]:
        endpoint = clause["if"].get("properties", {}).get("endpoint", {})
        if endpoint.get("const") == "presentation.shares":
            clause["then"]["properties"]["operations"]["items"]["enum"].remove(_SHARE_SAMPLE)
    assert _run_share_sample_drop(schema) == []


def test_operation_dropped_from_live_route_fails() -> None:
    published = json.loads(_REGISTRY_PATH.read_text())
    codes = _codes_listing(published, _SHARE_SAMPLE)
    assert codes

    problems = _run_share_sample_drop(_schema())

    assert len(problems) == len(codes)
    for code, problem in zip(codes, problems, strict=True):
        assert problem.startswith(f"{code}: ")
        assert "'presentation.shares'" in problem
        assert _SHARE_SAMPLE in problem


def test_corrected_operation_may_leave_live_route() -> None:
    published = json.loads(_REGISTRY_PATH.read_text())
    corrections = frozenset(_listings(published, _SHARE_SAMPLE))
    assert _run_share_sample_drop(_schema(), corrections) == []


@pytest.mark.parametrize(
    ("corrections", "expected"),
    [
        pytest.param(frozenset(), ["removed"], id="live-route-refused"),
        pytest.param(
            frozenset(
                {
                    (
                        "widget_missing",
                        "presentation.shares",
                        "problem_details",
                        _SHARE_READ,
                    )
                }
            ),
            [],
            id="corrected",
        ),
        pytest.param(
            frozenset({("other_code", "presentation.shares", "problem_details", _SHARE_READ)}),
            ["removed"],
            id="correction-for-another-code",
        ),
        pytest.param(
            frozenset(
                {
                    (
                        "widget_missing",
                        "presentation.shares",
                        "no_data_reason",
                        _SHARE_READ,
                    )
                }
            ),
            ["removed"],
            id="correction-for-another-channel",
        ),
    ],
)
def test_mapping_whose_operations_are_all_released_may_be_removed(
    check: CheckFn,
    corrections: frozenset[tuple[str, str, str, str]],
    expected: list[str],
) -> None:
    old_mapping = {
        "endpoint": "presentation.shares",
        "operations": [_SHARE_READ],
        "channel": "problem_details",
        "http_status": 404,
    }
    problems = check(_entry([]), old_entry=_entry([old_mapping]), corrections=corrections)
    assert len(problems) == len(expected)
    for problem, fragment in zip(problems, expected, strict=True):
        assert fragment in problem


def _corrections_schema() -> Any:
    return json.loads((_SCHEMA_PATH.parent / "operation-corrections.schema.json").read_text())


def _correction(code: str, operation: str = _SHARE_READ) -> dict[str, str]:
    return {
        "code": code,
        "endpoint": "presentation.shares",
        "channel": "problem_details",
        "operation": operation,
        "reason": "The share read handler never raises this code.",
    }


@pytest.mark.parametrize(
    ("corrections", "expected"),
    [
        pytest.param([_correction("a_code"), _correction("b_code")], 0, id="valid"),
        pytest.param([_correction("b_code"), _correction("a_code")], 1, id="unsorted"),
        pytest.param([_correction("a_code"), _correction("a_code")], 1, id="repeated"),
        pytest.param([{**_correction("a_code"), "reason": ""}], 1, id="no-reason"),
        pytest.param(
            [{k: v for k, v in _correction("a_code").items() if k != "operation"}],
            1,
            id="no-operation",
        ),
        pytest.param(
            [{k: v for k, v in _correction("a_code").items() if k != "channel"}],
            1,
            id="no-channel",
        ),
    ],
)
def test_load_corrections(corrections: list[dict[str, str]], expected: int) -> None:
    _, problems = validate_registry.load_corrections(
        {"format_version": 1, "corrections": corrections}, _corrections_schema()
    )
    assert len(problems) == expected


def test_committed_corrections_file_is_valid() -> None:
    document = json.loads((_REGISTRY_PATH.parent / "operation-corrections.json").read_text())
    _, problems = validate_registry.load_corrections(document, _corrections_schema())
    assert problems == []


def test_correction_of_an_operation_still_listed_fails() -> None:
    mapping = {
        "endpoint": "presentation.shares",
        "operations": [_SHARE_READ],
        "channel": "problem_details",
        "http_status": 404,
    }
    correction = (
        "widget_missing",
        "presentation.shares",
        "problem_details",
        _SHARE_READ,
    )
    entries = [_entry([mapping])]
    assert validate_registry.check_corrections_applied(frozenset({correction}), entries)
    assert not validate_registry.check_corrections_applied(frozenset({correction}), [_entry([])])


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


def _http_endpoints(schema: Any) -> dict[str, frozenset[str]]:
    rules = validate_registry.schema_operation_rules(schema)
    return {endpoint: rule for endpoint, rule in rules.items() if rule is not None}


def test_every_endpoint_has_exactly_one_operation_rule() -> None:
    schema = _schema()
    assert validate_registry.check_operation_rules(schema) == []
    assert _http_endpoints(schema)

    schema["$defs"]["mapping"]["properties"]["endpoint"]["enum"].append("presentation.unruled")
    problems = validate_registry.check_operation_rules(schema)
    assert len(problems) == 1
    assert "'presentation.unruled' has 0 operation rules" in problems[0]


def test_http_operation_rule_must_require_operations() -> None:
    schema = _schema()
    clause = _rule_clause(schema, "presentation.shares")
    clause["then"]["required"].remove("operations")
    problems = validate_registry.check_operation_rules(schema)
    assert len(problems) == 1
    assert "'presentation.shares'" in problems[0]
    assert "required" in problems[0]


def _rule_clause(schema: Any, endpoint: str) -> dict[str, Any]:
    """The `$defs.mapping.allOf` clause holding `endpoint`'s operation rule."""
    for clause in schema["$defs"]["mapping"]["allOf"]:
        const = clause["if"].get("properties", {}).get("endpoint", {}).get("const")
        if const == endpoint and "operations" in clause["then"].get("properties", {}):
            return clause
    raise AssertionError(f"no operation rule for {endpoint!r}")


def _renamed(document: Any, old: str, new: str) -> Any:
    """A copy of a schema or registry with endpoint `old` spelled `new`."""
    return json.loads(json.dumps(document).replace(f'"{old}"', f'"{new}"'))


def _fold_schema(schema: Any, source: str, target: str) -> Any:
    """A copy of `schema` with endpoint `source` removed and its routes
    moved into `target`'s operation rule."""
    schema = json.loads(json.dumps(schema))
    mapping_schema = schema["$defs"]["mapping"]
    operations = _rule_clause(schema, source)["then"]["properties"]["operations"]
    target_enum = _rule_clause(schema, target)["then"]["properties"]["operations"]["items"]["enum"]
    target_enum[:] = sorted({*target_enum, *operations["items"]["enum"]})
    mapping_schema["properties"]["endpoint"]["enum"].remove(source)
    kept = []
    for clause in mapping_schema["allOf"]:
        endpoint_test = clause["if"].get("properties", {}).get("endpoint", {})
        if endpoint_test.get("const") == source:
            continue
        if source in endpoint_test.get("enum", ()):
            endpoint_test["enum"].remove(source)
        kept.append(clause)
    mapping_schema["allOf"] = kept
    return schema


def _fold_registry(document: Any, source: str, target: str, *, follow: bool) -> Any:
    """A copy of a registry with every mapping on `source` removed, its
    operations joining the code's mapping on `target` when `follow` is set."""
    document = json.loads(json.dumps(document))
    for entry in document["entries"]:
        moved = [m for m in entry["mappings"] if m["endpoint"] == source]
        entry["mappings"] = [m for m in entry["mappings"] if m["endpoint"] != source]
        if not follow:
            continue
        for mapping in moved:
            existing = next(
                (
                    m
                    for m in entry["mappings"]
                    if (m["endpoint"], m["channel"]) == (target, mapping["channel"])
                ),
                None,
            )
            if existing is None:
                entry["mappings"].append({**mapping, "endpoint": target})
                continue
            assert existing.get("http_status") == mapping.get("http_status")
            existing["operations"] = sorted({*existing["operations"], *mapping["operations"]})
    return document


_SCHEMA_CHECK = "POST /api/graph/schema/check"


def test_renamed_endpoint_keeps_its_published_codes() -> None:
    """Renaming graph.schema_node passes while every mapping follows, and a
    code dropped in the same change fails."""
    schema = _renamed(_schema(), "graph.schema_node", "graph.schema_read")
    working = _renamed(_published(), "graph.schema_node", "graph.schema_read")
    assert _compare(schema, working) == []

    timeout = next(e for e in working["entries"] if e["code"] == "timeout")
    timeout["mappings"] = [m for m in timeout["mappings"] if m["endpoint"] != "graph.schema_read"]
    problems = _compare(schema, working)
    assert len(problems) == 1
    assert problems[0].startswith("timeout: ")
    assert "'graph.schema_node'" in problems[0]


@pytest.mark.parametrize("follow", [True, False])
def test_route_moved_to_another_endpoint_keeps_its_published_codes(
    follow: bool,
) -> None:
    """Folding graph.schema_check into graph.schema_node passes when its
    codes follow the route and fails for each code left behind."""
    published = _published()
    codes = _codes_listing(published, _SCHEMA_CHECK)
    assert codes

    problems = _compare(
        _fold_schema(_schema(), "graph.schema_check", "graph.schema_node"),
        _fold_registry(published, "graph.schema_check", "graph.schema_node", follow=follow),
    )

    if follow:
        assert problems == []
        return
    assert [problem.split(":")[0] for problem in problems] == codes
    for problem in problems:
        assert _SCHEMA_CHECK in problem


@pytest.mark.parametrize("endpoint", sorted(_http_endpoints(_schema())))
def test_http_endpoint_mapping_needs_its_own_operations(
    schema_validator: Draft202012Validator, endpoint: str
) -> None:
    operation = min(_http_endpoints(_schema())[endpoint])
    mapping = {
        "endpoint": endpoint,
        "operations": [operation],
        "channel": "problem_details",
        "http_status": 404,
    }
    assert schema_validator.is_valid(mapping)
    omitted = {k: v for k, v in mapping.items() if k != "operations"}
    assert not schema_validator.is_valid(omitted)
    assert not schema_validator.is_valid({**mapping, "operations": ["GET /unrelated"]})


def _v2_document(
    codes: dict[str, Any], routes: dict[str, list[str]], *, warnings: Sequence[str] = ()
) -> dict[str, Any]:
    return {
        "x-problem-registry": {"description": "Statuses.", **codes},
        "x-warning-codes": {
            "description": "Warnings.",
            **{code: {"severity": "warn"} for code in warnings},
        },
        "components": {
            "schemas": {
                "Answer": {"properties": {"parts": {"$ref": "#/components/schemas/Part"}}},
                "Part": {"properties": {"warnings": {"$ref": "#/components/schemas/Warning"}}},
                "Warning": {"type": "object"},
            }
        },
        "paths": {
            "/v2/answer": {
                "post": {
                    "x-problem-codes": routes.get("POST /v2/answer", []),
                    "responses": {
                        "200": {
                            "content": {
                                "application/json": {
                                    "schema": {"$ref": "#/components/schemas/Answer"}
                                }
                            }
                        }
                    },
                }
            },
            "/v2/datasets": {"post": {"x-problem-codes": routes.get("POST /v2/datasets", [])}},
        },
    }


_V2_SCHEMA: dict[str, Any] = {
    "$defs": {
        "mapping": {
            "properties": {"endpoint": {"enum": ["v2", "platform.any"]}},
            "allOf": [
                {
                    "if": {"properties": {"endpoint": {"const": "v2"}}},
                    "then": {
                        "required": ["operations"],
                        "properties": {
                            "operations": {
                                "items": {"enum": ["POST /v2/answer", "POST /v2/datasets"]}
                            }
                        },
                    },
                },
                {
                    "if": {"properties": {"endpoint": {"const": "platform.any"}}},
                    "then": {"not": {"required": ["operations"]}},
                },
            ],
        }
    }
}


def test_v2_mappings_place_each_document_code_on_its_routes_channel_and_status() -> None:
    document = _v2_document(
        {
            "derive_step_invalid": {
                "status": 422,
                "action": "fix",
                "causes": ["join_output_collision", "growth_gap_year"],
            },
            "method_not_allowed": {"status": 405, "action": "fix"},
            "out_of_scope": {"status": 200, "action": "stop", "in_answer": True},
        },
        {"POST /v2/datasets": ["derive_step_invalid"]},
    )
    entries = [
        _entry([], code=code)
        for code in ("derive_step_invalid", "method_not_allowed", "out_of_scope", "widget_missing")
    ]
    entries[-1]["mappings"] = list(_OLD_MAPPINGS)

    assert validate_registry.write_v2_mappings(entries, document) == []
    mappings = {entry["code"]: entry["mappings"] for entry in entries}

    assert mappings["derive_step_invalid"] == [
        {
            "endpoint": "v2",
            "operations": ["POST /v2/datasets"],
            "channel": "problem_details",
            "http_status": 422,
        }
    ]
    assert mappings["out_of_scope"] == [
        {"endpoint": "v2", "operations": ["POST /v2/answer"], "channel": "answer_refusal"}
    ]
    assert mappings["method_not_allowed"] == [
        {
            "endpoint": "platform.any",
            "channel": "problem_details",
            "http_status": 405,
            "documents": ["v2"],
        }
    ]
    assert mappings["widget_missing"] == _OLD_MAPPINGS
    causes = {entry["code"]: entry.get("causes") for entry in entries}
    assert causes == {
        "derive_step_invalid": ["growth_gap_year", "join_output_collision"],
        "out_of_scope": None,
        "method_not_allowed": None,
        "widget_missing": None,
    }
    assert validate_registry.check_v2_codes(entries, document, _V2_SCHEMA) == []


def test_each_warning_of_the_v2_document_has_one_warning_mapping() -> None:
    """The mapping lists the operations whose response holds a warning, and only those."""
    document = _v2_document({}, {}, warnings=["loose_match"])
    entry = _entry(list(_OLD_MAPPINGS), code="loose_match")

    missing = validate_registry.check_v2_codes([entry], document, _V2_SCHEMA)
    assert len(missing) == 1 and "the document gives" in missing[0], missing

    assert validate_registry.write_v2_mappings([entry], document) == []
    assert entry["mappings"] == [
        *_OLD_MAPPINGS,
        {"endpoint": "v2", "operations": ["POST /v2/answer"], "channel": "warning"},
    ]
    assert validate_registry.check_v2_codes([entry], document, _V2_SCHEMA) == []

    surplus = validate_registry.check_v2_codes([entry], _v2_document({}, {}), _V2_SCHEMA)
    assert len(surplus) == 1 and "which the document does not list" in surplus[0], surplus


def test_a_warning_of_the_v2_document_needs_an_entry() -> None:
    document = _v2_document({}, {}, warnings=["loose_match"])
    assert validate_registry.write_v2_mappings([], document) == ["loose_match"]
    problems = validate_registry.check_v2_codes([], document, _V2_SCHEMA)
    assert len(problems) == 1 and "add its entry" in problems[0], problems


def _routeless(status: int, *documents: str) -> dict[str, Any]:
    return {
        "endpoint": "platform.any",
        "channel": "problem_details",
        "http_status": status,
        "documents": list(documents),
    }


@pytest.mark.parametrize(
    ("held", "listed", "written"),
    [
        pytest.param(["v1"], False, ["v1"], id="v1 alone, off the document"),
        pytest.param(["v1"], True, ["v1", "v2"], id="v1 alone, on the document"),
        pytest.param(["v1", "v2"], False, ["v1"], id="shared, left the document"),
        pytest.param(["v2"], False, None, id="v2 alone, left the document"),
    ],
)
def test_a_v2_rewrite_of_a_shared_endpoint_changes_only_its_own_ownership(
    held: list[str], listed: bool, written: list[str] | None
) -> None:
    """A v1 mapping survives each rewrite, and a mapping the document owns fails the check
    until a rewrite once the document stops listing its code."""
    codes = {"method_not_allowed": {"status": 405, "action": "fix"}} if listed else {}
    document = _v2_document(codes, {})
    entries = [_entry([_routeless(405, *held)], code="method_not_allowed")]
    before = validate_registry.check_v2_codes(entries, document, _V2_SCHEMA)
    assert bool(before) is (written != held), before

    validate_registry.write_v2_mappings(entries, document)

    expected = [] if written is None else [_routeless(405, *written)]
    assert entries[0]["mappings"] == expected
    assert validate_registry.check_v2_codes(entries, document, _V2_SCHEMA) == []


@pytest.mark.parametrize(
    ("mapping", "valid"),
    [
        (_routeless(404, "v1"), True),
        (_routeless(404, "v1", "v2"), True),
        ({k: v for k, v in _routeless(404).items() if k != "documents"}, False),
        (_routeless(404), False),
        ({"endpoint": "mcp.tools", "channel": "mcp_refusal", "documents": ["v1"]}, False),
    ],
    ids=["one", "both", "absent", "empty", "another-endpoint"],
)
def test_only_a_shared_endpoints_mapping_names_its_documents(
    schema_validator: Draft202012Validator, mapping: dict[str, Any], valid: bool
) -> None:
    assert schema_validator.is_valid(mapping) is valid


@pytest.mark.parametrize(
    ("codes", "routes", "expected"),
    [
        pytest.param(
            {"widget_missing": {"status": 422, "action": "fix"}},
            {},
            "add its entry",
            id="document code with no entry",
        ),
        pytest.param(
            {"derive_step_invalid": {"status": 400, "action": "fix"}},
            {"POST /v2/datasets": ["derive_step_invalid"]},
            "the document gives",
            id="status differs",
        ),
        pytest.param(
            {"derive_step_invalid": {"status": 422, "action": "fix"}},
            {"POST /v2/answer": ["derive_step_invalid"]},
            "the document gives",
            id="route differs",
        ),
        pytest.param({}, {}, "which the document does not list", id="code left the document"),
        pytest.param(
            {"derive_step_invalid": {"status": 422, "action": "fix", "causes": ["x_y"]}},
            {"POST /v2/datasets": ["derive_step_invalid"]},
            "its causes are None",
            id="causes differ",
        ),
    ],
)
def test_check_v2_codes_refuses_a_registry_the_document_disagrees_with(
    codes: dict[str, Any], routes: dict[str, list[str]], expected: str
) -> None:
    entries = [
        _entry(
            [
                {
                    "endpoint": "v2",
                    "operations": ["POST /v2/datasets"],
                    "channel": "problem_details",
                    "http_status": 422,
                }
            ],
            code="derive_step_invalid",
        )
    ]
    problems = validate_registry.check_v2_codes(entries, _v2_document(codes, routes), _V2_SCHEMA)
    assert any(expected in problem for problem in problems), problems


@pytest.mark.parametrize(
    ("old", "new", "refused"),
    [
        pytest.param(
            ["spend_in_flight"], ["spend_in_flight", "spend_share_spent"], False, id="grow"
        ),
        pytest.param(["spend_in_flight"], None, True, id="drop"),
    ],
)
def test_published_causes_only_grow(
    check: CheckFn, old: list[str], new: list[str] | None, refused: bool
) -> None:
    published = {**_entry(list(_OLD_MAPPINGS)), "causes": old}
    working = _entry(list(_OLD_MAPPINGS))
    if new is not None:
        working["causes"] = new
    problems = check(working, published)
    assert any("causes only grow" in problem for problem in problems) is refused
    assert [p for p in problems if "causes only grow" not in p] == []
