"""What the v2 contract's schemas accept and refuse, and that the MCP tools' input schemas,
written from them, take what route 5's request schema takes."""

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import jsonschema
import pytest
import yaml
from referencing import Registry, Resource

_CONTRACT = Path(__file__).resolve().parents[2] / "contract"
_V2 = _CONTRACT / "v2"
SPEC: dict[str, Any] = yaml.safe_load((_V2 / "openapi.yaml").read_text(encoding="utf-8"))
SCHEMAS = Registry().with_resource(
    "urn:dfo",
    Resource.from_contents({"$schema": "https://json-schema.org/draft/2020-12/schema", **SPEC}),
)
TOOL_SCHEMAS = json.loads((_V2 / "tool-schemas.json").read_text(encoding="utf-8"))
TOOLS = {tool["name"]: tool["inputSchema"] for tool in TOOL_SCHEMAS["tools"]}
DATASET = "spec_" + "1" * 32


def schema_errors(instance: object, name: str) -> list[str]:
    """The errors of `instance` against the contract's schema `name`, empty when it is valid."""
    validator = jsonschema.Draft202012Validator(
        {"$ref": f"urn:dfo#/components/schemas/{name}"}, registry=SCHEMAS
    )
    return [
        f"/{'/'.join(map(str, e.absolute_path))} {e.message[:160]}"
        for e in validator.iter_errors(instance)
    ]


def test_answer_request_shapes() -> None:
    row = {"text": "Kenya", "node": "country/KEN", "role": "recipient"}
    part = {"text": "aid", "entities": [row], "time": "2022", "sources": [{"text": "OECD"}]}
    assert not schema_errors({"parts": [part]}, "AnswerRequest")
    assert not schema_errors({"base": DATASET}, "AnswerRequest")
    debt = {"text": "Kenya", "role": "debtor"}
    assert not schema_errors({"parts": [{"text": "debt", "entities": [debt]}]}, "AnswerRequest")
    assert not schema_errors({"question": "aid", "route": True}, "AnswerRequest")
    for bad in (
        {"parts": [part], "route": True},
        {"base": DATASET, "route": True},
        {"parts": [{"text": "x" * 201}]},
        {"parts": [{"text": "aid", "entities": [{**row, "name": "Kenya"}]}]},
        {"parts": [{"text": "aid", "entities": {"recipient": ["country/KEN"]}}]},
    ):
        assert schema_errors(bad, "AnswerRequest"), bad


def _steps(*step: dict[str, Any]) -> dict[str, Any]:
    return {"inputs": {"aid": DATASET}, "steps": list(step)}


@pytest.mark.parametrize(
    ("edit", "valid"),
    [
        ({"clear": ["roles.provider"]}, True),
        ({"set": {"roles": {"recipient": ["country/KEN"]}}, "clear": ["roles.provider"]}, True),
        ({"set": {"open_roles": ["sector"]}}, True),
        ({"clear": []}, False),
        ({"clear": ["bogus"]}, False),
        ({"set": {"roles": {"mars": ["x"]}}}, True),
        ({"set": {"window": {"kind": "sometimes"}}}, False),
    ],
    ids=json.dumps,
)
def test_the_refine_tool_takes_the_edits_route_5_takes(edit: dict[str, Any], valid: bool) -> None:
    """The schemas leave a role's name open. Route 5 checks it against the dataset."""
    tool = jsonschema.Draft202012Validator(TOOLS["refine"])
    assert tool.is_valid({"dataset": DATASET, **edit}) is valid
    assert (not schema_errors({"base": DATASET, **edit}, "DatasetCreateRequest")) is valid


@pytest.mark.parametrize(
    ("step", "valid"),
    [
        ({"op": "rank", "by": "value", "order": "desc", "limit": 5}, True),
        ({"op": "rank", "by": "value", "period": {"latest": -1}}, True),
        ({"op": "rank"}, False),
        ({"op": "rank", "by": "zzz-not-a-column", "limit": 1}, False),
        ({"op": "rank", "by": "value", "operation": "sum"}, False),
        ({"op": "rank", "by": "value", "operation": "quotient"}, False),
        ({"op": "aggregate", "by": "provider"}, True),
        ({"op": "aggregate"}, False),
        ({"op": "aggregate", "by": "not-a-role"}, True),
        ({"op": "aggregate", "by": "provider", "operation": "unknown"}, False),
        ({"op": "share", "of": "aid", "operation": "quotient"}, True),
        ({"op": "share", "of": "aid", "operation": "sum"}, False),
        ({"op": "share", "of": "aid", "by": "wrong"}, True),
        ({"op": "growth", "operation": "relative"}, True),
        ({"op": "growth", "period": {"from": 2015, "to": "latest"}}, True),
        ({"op": "growth", "by": "value"}, False),
        ({"op": "compare", "of": "aid", "operation": "sum"}, True),
        ({"op": "join", "of": "aid"}, False),
        ({"op": "filter", "where": {"column": "value", "comparison": ">", "value": 1}}, True),
        ({"op": "filter"}, False),
        ({"op": "pivot"}, False),
    ],
    ids=json.dumps,
)
def test_the_run_steps_tool_takes_the_steps_route_5_takes(
    step: dict[str, Any], valid: bool
) -> None:
    derive = _steps({"as": "s", "input": "aid", **step})
    assert jsonschema.Draft202012Validator(TOOLS["run_steps"]).is_valid(derive) is valid
    assert (not schema_errors({"derive": derive}, "DatasetCreateRequest")) is valid


def test_no_tool_mentions_an_idempotency_key() -> None:
    """The key of a chart is the server's to make, so no description or argument asks for one."""
    assert "idempotency" not in json.dumps(TOOL_SCHEMAS).lower().replace("idempotenthint", "")


def test_stored_identity_inputs_share_the_grammar() -> None:
    bad = _steps(
        {"op": "aggregate", "as": "total", "input": "aid", "operation": "median", "by": "sector"}
    )
    assert schema_errors({"derive": bad}, "DatasetCreateRequest")
    for edit in (
        {"roles": {"age": ["Y15-24"]}},
        {"unit": {"currency": {"role": "provider"}, "prices": "current"}},
        {"facets": {"provenance": {"set": ["one", "two"]}}},
    ):
        assert not schema_errors({"base": DATASET, "set": edit}, "DatasetCreateRequest")
    for edit in ({"facets": {"age": "Y15-24"}}, {"window": {"kind": "range"}}):
        assert schema_errors({"base": DATASET, "set": edit}, "DatasetCreateRequest")


_VECTORS = json.loads((_CONTRACT / "identity-v2" / "vectors.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("vector", _VECTORS, ids=lambda vector: vector["id"])
def test_a_stored_definition_vector_is_a_definition_a_restore_posts(vector: dict[str, Any]) -> None:
    assert SPEC["components"]["schemas"]["Dataset"]["properties"]["definition"] == {
        "$ref": "#/components/schemas/StoredDefinitionV2"
    }
    definition = json.loads(vector["canonical"])
    assert not schema_errors(definition, "StoredDefinitionV2")
    restore = {"id": vector["id"], "definition": definition}
    assert not schema_errors(restore, "DatasetCreateRequest")
    if "steps" in definition:
        request = dict(definition)
        del request["identity_version"]
        assert not schema_errors({"derive": request}, "DatasetCreateRequest")
        assert schema_errors({"derive": definition}, "DatasetCreateRequest")
        assert schema_errors({**restore, "definition": request}, "DatasetCreateRequest")
    else:
        assert not schema_errors({"definition": definition}, "DatasetCreateRequest")


def test_the_vectors_hold_base_and_derived_definitions() -> None:
    derived = ["steps" in json.loads(vector["canonical"]) for vector in _VECTORS]
    assert any(derived) and not all(derived)


def test_the_tool_schema_check_fails_on_a_changed_file(tmp_path: Path) -> None:
    text = (_V2 / "tool-schemas.json").read_text(encoding="utf-8")
    changed = text.replace('"minimum": 1', '"minimum": 2', 1)
    assert changed != text
    copy = tmp_path / "tool-schemas.json"
    copy.write_text(changed, encoding="utf-8")
    done = subprocess.run(
        [sys.executable, str(_V2 / "gen_tool_schemas.py"), "--check", "--out", str(copy)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 1, done.stdout + done.stderr
    assert "differs from what gen_tool_schemas.py writes" in done.stdout


@pytest.mark.parametrize("name", SPEC["components"]["examples"])
def test_an_answer_example_is_a_valid_answer(name: str) -> None:
    assert schema_errors(SPEC["components"]["examples"][name]["value"], "Answer") == []


def test_a_candidates_part_needs_its_question_or_its_sentence() -> None:
    part = {
        "status": "candidates",
        "index": 0,
        "candidates": [{"dataset": {"id": DATASET, "href": f"/v2/datasets/{DATASET}"}}],
        "candidates_total": 1,
    }
    assert schema_errors(part, "PartCandidates")
    assert not schema_errors({**part, "question": "Tax revenue for Kenya"}, "PartCandidates")
    assert not schema_errors({**part, "sentence": "Tax revenue in Kenya."}, "PartCandidates")


def _component(kind: str, **members: Any) -> dict[str, Any]:
    at = "2026-01-01T00:00:00Z"
    return {
        "id": "comp_" + "0" * 26,
        "kind": kind,
        "revision": 1,
        "revisions": [{"revision": 1, "created_at": at}],
        "published": True,
        "listed": False,
        "created_at": at,
        "warnings": [],
        "links": {},
        **members,
    }


def test_every_page_states_live_and_no_other_kind_does() -> None:
    page = _component("page", items=[])
    note = _component("note", text="Hi")
    assert not schema_errors({**page, "live": False}, "Component")
    assert schema_errors(page, "Component")
    assert not schema_errors(note, "Component")
    assert schema_errors({**note, "live": False}, "Component")


def test_a_warning_that_names_members_carries_them() -> None:
    members = {"members": [{"id": "country/BDI", "label": "Burundi"}]}
    for code in ("members_left_out", "group_total_differs", "unit_per_series"):
        bare = {"code": code, "severity": "warn"}
        assert schema_errors(bare, "Warning"), code
        assert schema_errors({**bare, "params": members}, "Warning") == [], code
    left_out = {"code": "members_left_out", "severity": "warn"}
    pairs = {"combinations": [[*members["members"], {"id": "country/FRA", "label": "France"}]]}
    assert schema_errors({**left_out, "params": pairs}, "Warning") == []
    assert schema_errors({**left_out, "params": {"kind": "unmatched"}}, "Warning")
    for code in ("sums_components", "splices_components"):
        bare = {"code": code, "severity": "info"}
        assert schema_errors(bare, "Warning") == [], code
        assert schema_errors({**bare, "params": members}, "Warning") == [], code
        assert schema_errors({**bare, "params": {"members": []}}, "Warning"), code


def test_an_overlap_names_its_members_or_carries_no_params() -> None:
    bare = {"code": "places_or_donors_overlap", "severity": "warn"}
    world, kenya = ({"id": "Earth", "label": "World"}, {"id": "country/KEN", "label": "Kenya"})
    known = {"members": [world, kenya], "shared": kenya, "period": "2020"}
    covering = {"member": world, "value": 100.0, "unit": "Current US dollars"}
    assert schema_errors(bare, "Warning") == []
    assert schema_errors({**bare, "params": known}, "Warning") == []
    assert schema_errors({**bare, "params": {**known, "covering": covering}}, "Warning") == []
    assert schema_errors({**bare, "params": {**known, "members": [kenya]}}, "Warning") == []
    assert (
        schema_errors({**bare, "params": {**known, "in_some_years_of": "Earth"}}, "Warning") == []
    )
    for wrong in (
        {"shared": kenya},
        {**known, "members": []},
        {**known, "members": [world, kenya, world]},
        {**known, "shared": "country/KEN"},
        {"members": [world, kenya], "in_some_years_of": "Earth"},
        {"members": [world, kenya], "shared": kenya, "covering": covering},
        {**known, "covering": {"member": world}},
    ):
        assert schema_errors({**bare, "params": wrong}, "Warning"), wrong


def test_an_amounts_overlap_names_its_series_or_carries_no_params() -> None:
    bare = {"code": "amounts_overlap", "severity": "warn"}
    aid, grants = ({"id": "dc/aid", "label": "Total aid"}, {"id": "dc/grants", "label": "Grants"})
    named = {"members": [aid, aid], "amounts": ['"Total aid" in Kenya', '"Total aid" in Chad']}
    for params in (None, {"members": [aid]}, {"members": [aid, grants], "period": "2020"}, named):
        warning = bare if params is None else {**bare, "params": params}
        assert schema_errors(warning, "Warning") == [], params
    for wrong in (
        {"period": "2020"},
        {"members": []},
        {"members": [aid, grants, aid]},
        {"members": [aid, "dc/grants"]},
        {"members": [aid], "amounts": []},
        {"members": [aid], "amounts": [aid]},
    ):
        assert schema_errors({**bare, "params": wrong}, "Warning"), wrong


def test_mixed_measures_name_each_measure_and_count_their_spans() -> None:
    bare = {"code": "measures_mixed", "severity": "warn"}
    measures = [{"label": "net disbursements", "to": 2017}, {"label": "grants", "from": 2018}]
    spans = {"spans": [{"from": 2017, "to": 2018}], "count": 1}
    assert schema_errors({**bare, "params": {"measures": measures}}, "Warning") == []
    assert schema_errors({**bare, "params": {"measures": measures, **spans}}, "Warning") == []
    assert schema_errors(bare, "Warning")
    for wrong in (spans, {"measures": measures[:1]}, {"measures": measures, "count": 1}):
        assert schema_errors({**bare, "params": wrong}, "Warning"), wrong


def test_a_currency_not_yet_shared_names_each_place_and_its_last_year_before_it() -> None:
    bare = {"code": "currency_not_yet_shared", "severity": "degraded"}
    greece = {"id": "country/GRC", "label": "Greece", "until": 2000}
    assert schema_errors({**bare, "params": {"places": [greece]}}, "Warning") == []
    assert schema_errors(bare, "Warning")
    for wrong in ({}, {"places": []}, {"places": [{**greece, "until": "2000"}]}):
        assert schema_errors({**bare, "params": wrong}, "Warning"), wrong


def test_a_unit_per_series_warning_counts_the_variables_past_the_twentieth() -> None:
    members = [{"id": f"dc/{i}", "label": f"Variable {i}"} for i in range(21)]
    warning = {"code": "unit_per_series", "severity": "info"}
    named = {"members": members[:20]}
    assert schema_errors({**warning, "params": named}, "Warning") == []
    assert schema_errors({**warning, "params": {**named, "total": 21}}, "Warning") == []
    assert schema_errors({**warning, "params": {**named, "total": 20}}, "Warning")
    assert schema_errors({**warning, "params": {"members": members}}, "Warning")


def test_an_unsettled_currency_states_its_cause() -> None:
    bare = {"code": "exchange_rate_currency_unsettled", "severity": "warn"}
    assert schema_errors(bare, "Warning")
    assert schema_errors({**bare, "params": {"words": "rupee"}}, "Warning")
    assert schema_errors({**bare, "params": {"cause": "unread"}}, "Warning") == []


def test_a_refusal_states_its_elected_count_as_a_param() -> None:
    refusal = {"code": "no_observations", "action": "fix", "detail": "DFO elected 3 readings."}
    assert schema_errors({**refusal, "params": {"elected_count": 3}}, "Refusal") == []
    assert schema_errors({**refusal, "params": {"elected_count": "3"}}, "Refusal")
    problem = {
        "type": "https://docs.developmentfinance.org/codes/not_found",
        "status": 404,
        "code": "not_found",
        "action": "stop",
        "params": {},
    }
    assert schema_errors(problem, "Problem") == []


def test_an_expansion_assumption_names_the_children() -> None:
    edit = {"base": "spec_" + "0" * 32, "clear": ["roles.recipient"]}
    bare = {"code": "expanded_to_children", "edit": edit}
    assert schema_errors(bare, "Assumption")
    named = {**bare, "value": [{"id": "country/KEN", "label": "Kenya"}]}
    assert schema_errors(named, "Assumption") == []
