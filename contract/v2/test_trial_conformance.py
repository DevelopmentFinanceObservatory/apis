"""Regression tests: the MCP tool prototype conforms to the HTTP contract it sits on.

Run: python -m pytest -q test_trial_conformance.py
  or: python test_trial_conformance.py

The tests start their own mock (with --capture-bodies) on a free port and drive dfo_tool.py in
process. They use no pytest feature, so the file also runs as a script. They cover edits, derive steps, ETags, response limits, paging and version rebuilds.
"""

from __future__ import annotations

import atexit
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from secrets import token_urlsafe
from types import SimpleNamespace

import dfo_tool
import gen_identity_schemas
import httpx
import jsonschema
import mock_server
import score_run
import trial_server
import validate_mock
import yaml
from referencing import Registry, Resource
from starlette.testclient import TestClient

HERE = Path(__file__).resolve().parent
PY = sys.executable
R01 = json.loads((HERE / "fixtures" / "R01.json").read_text())["ids"]
J = json.loads((HERE / "fixtures" / "J.json").read_text())["ids"]
T12_DATASET = "spec_d4c0cce3f42df47252d075ed70343170"
STRUCTURED_CHARS = 6000
SPEC = yaml.safe_load((HERE / "openapi.yaml").read_text())
SCHEMAS = Registry().with_resource(
    "urn:dfo",
    Resource.from_contents({"$schema": "https://json-schema.org/draft/2020-12/schema", **SPEC}),
)

_server: dict = {}


def base() -> str:
    """The mock's /w prefix. The first call starts the mock."""
    if "base" not in _server:
        proc, url = trial_server.start()
        atexit.register(proc.terminate)
        _server["base"] = url
    return _server["base"]


def world(task: str) -> str:
    return f"{task}-conf{token_urlsafe(8)}"


def run(tool: str, args: dict, name: str, *, token: bool = False, api=None) -> SimpleNamespace:
    """One tool call, as dfo_tool.main makes it: the text, the structuredContent and the Api."""
    api = api or dfo_tool.Api(f"{base()}/{name}", token)
    try:
        parsed = dfo_tool.check_arguments(tool, json.dumps(args))
        text, structured, _cut = dfo_tool.HANDLERS[tool](api, parsed)
    except dfo_tool.ToolError as e:
        text, structured = dfo_tool.render_problem(api, e.body), e.body
    return SimpleNamespace(text=text, structured=structured, api=api)


def http_log(name: str) -> list[dict]:
    path = HERE / "runs" / name / "http.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


def compact_size(obj: object) -> int:
    return len(json.dumps(obj, separators=(",", ":"), ensure_ascii=False))


def schema_errors(instance: object, name: str) -> list[str]:
    """The errors of `instance` against the OpenAPI schema `name`, empty when it is valid."""
    validator = jsonschema.Draft202012Validator(
        {"$ref": f"urn:dfo#/components/schemas/{name}"}, registry=SCHEMAS
    )
    return [
        f"/{'/'.join(map(str, e.absolute_path))} {e.message[:160]}"
        for e in validator.iter_errors(instance)
    ]


def is_problem_text(text: str) -> bool:
    return text.startswith("Problem ")


def post_datasets(name: str, body: dict) -> httpx.Response:
    return httpx.post(f"{base()}/{name}/v2/datasets", json=body)


# ------------------------------------------------------------------ refine


def test_refine_clear_alone():
    name = world("R01")
    r = run("refine", {"dataset": R01["roles"], "clear": ["roles.provider"]}, name)
    assert not is_problem_text(r.text), r.text
    assert "provider" not in r.structured["definition"]["roles"]
    assert [c["method"] for c in r.api.calls] == ["POST"]


def test_refine_set_with_clear():
    name = world("R01")
    args = {
        "dataset": R01["roles"],
        "set": {"roles": {"recipient": ["country/KEN", "country/UGA"]}},
        "clear": ["roles.provider"],
    }
    r = run("refine", args, name)
    assert not is_problem_text(r.text), r.text
    roles = r.structured["definition"]["roles"]
    assert roles == {"recipient": ["country/KEN", "country/UGA"]}


def test_refine_options_second_page():
    name = world("R01")
    first = run("refine", {"dataset": R01["roles"], "role": "recipient", "page_size": 2}, name)
    assert "Kenya" in first.text and "Uganda" in first.text and "Tanzania" not in first.text
    token = first.structured["next_page_token"]
    assert f'"page_token":"{token}"' in first.text  # the text names the next call
    second = run(
        "refine",
        {"dataset": R01["roles"], "role": "recipient", "page_size": 2, "page_token": token},
        name,
    )
    assert not is_problem_text(second.text), second.text
    assert "Tanzania" in second.text and "Kenya" not in second.text
    assert "page_token=" in second.api.calls[0]["path"]


def test_options_refuse_a_role_the_dataset_does_not_take():
    name = world("R01")
    r = httpx.get(
        f"{base()}/{name}/v2/datasets/{R01['roles']}/options", params={"axis": "no_such_slot"}
    )
    assert r.status_code == 400 and r.json()["code"] == "request_invalid"
    assert "recipient" in r.json()["detail"]


def test_options_of_an_entity_role_carry_no_parent():
    name = world("R01")
    r = httpx.get(
        f"{base()}/{name}/v2/datasets/{R01['roles']}/options", params={"axis": "recipient"}
    )
    assert r.status_code == 200 and r.json()["items"]
    assert all("parent" not in item for item in r.json()["items"])


def test_options_list_currencies_and_one_currencys_base_years():
    name = world("R01")
    url = f"{base()}/{name}/v2/datasets/{R01['roles']}/options"
    currencies = httpx.get(url, params={"axis": "currency"})
    assert currencies.status_code == 200, currencies.text
    assert [item["id"] for item in currencies.json()["items"]] == ["EUR", "USD"]
    years = httpx.get(url, params={"axis": "base_year", "currency": "EUR"})
    assert years.status_code == 200, years.text
    assert [
        offer["edit"]["set"]["unit"]["base_year"]
        for item in years.json()["items"]
        for offer in item["edits"]
    ] == [
        2021,
        2022,
    ]
    for params in (
        {"axis": "base_year"},
        {"axis": "currency", "currency": "EUR"},
        {"axis": "base_year", "currency": "JPY"},
    ):
        r = httpx.get(url, params=params)
        assert (r.status_code, r.json()["code"], r.json()["parameter"]) == (
            400,
            "request_invalid",
            "currency",
        ), params


def test_refine_lists_the_base_years_of_the_currency_it_sends():
    name = world("R01")
    args = {"dataset": R01["roles"], "role": "base_year", "currency": "USD"}
    r = run("refine", args, name)
    assert not is_problem_text(r.text), r.text
    assert [item["id"] for item in r.structured["items"]] == ["2021", "2022"]
    assert "currency=USD" in r.api.calls[0]["path"]


def example_actions() -> list[tuple[str, dict]]:
    """Every ready request the contract's examples hold: each `next` and each `edit`, which
    posts to route 5."""
    found: list[tuple[str, dict]] = []

    def walk(node: object, path: str) -> None:
        if isinstance(node, dict):
            if "method" in node and "href" in node:
                found.append((path, node))
            for key, value in node.items():
                if key == "edit":
                    post = {"method": "POST", "href": "/v2/datasets", "body": value}
                    found.append((f"{path}/edit", post))
                else:
                    walk(value, f"{path}/{key}")
        elif isinstance(node, list):
            for i, value in enumerate(node):
                walk(value, f"{path}/{i}")

    walk(SPEC["components"]["examples"], "#/components/examples")
    return found


def success_schemas(method: str, href: str) -> dict[int, str]:
    """The 2xx statuses the contract documents for `method` on `href`, each with the reference
    of its JSON body's schema."""
    target = href.split("?", 1)[0]
    for template, item in SPEC["paths"].items():
        if re.fullmatch(re.sub(r"\{[^}]+\}", "[^/]+", template), target):
            responses = item[method.lower()]["responses"]
            return {
                int(status): response["content"]["application/json"]["schema"]["$ref"]
                for status, response in responses.items()
                if status.startswith("2") and "content" in response
            }
    raise AssertionError(f"the contract has no path for {href}")


def test_every_example_action_executes_on_the_mock():
    actions = example_actions()
    assert len(actions) >= 4, actions
    for path, action in actions:
        assert action.keys() <= {"method", "href", "body", "body_schema"}, (path, action)
        method, href = action["method"], action["href"]
        if method == "POST" and "body" not in action:
            continue  # the caller writes the body (NextRequest.body)
        r = httpx.request(method, f"{base()}/{world('R01')}{href}", json=action.get("body"))
        documented = success_schemas(method, href)
        assert r.status_code in documented, (path, action, r.status_code, r.text)
        validator = jsonschema.Draft202012Validator(
            {"$ref": f"urn:dfo{documented[r.status_code]}"}, registry=SCHEMAS
        )
        assert not list(validator.iter_errors(r.json())), (path, action, r.text)


def test_a_definition_post_with_no_body_reads_by_where_it_sits():
    """`NextRequest.body`: a problem asks for a definition, an answer for the caller's steps."""
    post = {"method": "POST", "href": "/v2/datasets"}
    api = dfo_tool.Api(f"{base()}/{world('R01')}", False)
    refused = {"code": "dataset_unknown", "action": "fix", "status": 404, "next": [post]}
    assert "Next: POST /v2/datasets" in dfo_tool.render_problem(api, refused)
    assert dfo_tool.next_call(api, post).startswith("run_steps")


def test_a_query_fault_renders_the_parameter_it_names():
    """`Problem.parameter`: the tool names the query parameter a 400 points at."""
    name = world("R01")
    api = dfo_tool.Api(f"{base()}/{name}", False)
    url = f"{base()}/{name}/v2/graph/node/members"
    for params, parameter in (
        ({"id": "country/KEN", "relation": "child", "as_of": "2020-01-01"}, "as_of"),
        ({"id": "country/KEN", "relation": "child", "projection": "countries"}, "projection"),
        ({"id": "country/KEN", "relation": "includes", "projection": "moons"}, "projection"),
        ({"id": "country/KEN", "relation": "includes", "as_of": "2020-01-01"}, "as_of"),
    ):
        r = httpx.get(url, params=params)
        assert (r.status_code, r.json()["parameter"]) == (400, parameter), (params, r.text)
        text = dfo_tool.render_problem(api, r.json())
        assert f"Parameter: {parameter}" in text and "at the parameter" in text, text


def test_answer_request_shapes():
    row = {"text": "Kenya", "node": "country/KEN", "role": "recipient"}
    part = {"text": "aid", "entities": [row], "time": "2022", "sources": [{"text": "OECD"}]}
    assert not schema_errors({"parts": [part]}, "AnswerRequest")
    assert not schema_errors({"base": R01["roles"]}, "AnswerRequest")
    debt = {"text": "Kenya", "role": "debtor"}
    assert not schema_errors({"parts": [{"text": "debt", "entities": [debt]}]}, "AnswerRequest")
    assert not schema_errors({"question": "aid", "route": True}, "AnswerRequest")
    for bad in (
        {"parts": [part], "route": True},
        {"base": R01["roles"], "route": True},
        {"parts": [{"text": "x" * 201}]},
        {"parts": [{"text": "aid", "entities": [{**row, "name": "Kenya"}]}]},
        {"parts": [{"text": "aid", "entities": {"recipient": ["country/KEN"]}}]},
    ):
        assert schema_errors(bad, "AnswerRequest"), bad


def test_base_alone_returns_one_part_with_no_edit():
    name = world("R01")
    r = httpx.post(f"{base()}/{name}/v2/search/resolve", json={"base": R01["roles"]})
    assert r.status_code == 200
    parts = r.json()["parts"]
    assert len(parts) == 1 and "edit" not in parts[0]
    assert parts[0]["dataset"]["id"] == R01["roles"]


def test_route_on_a_parts_or_base_body_is_refused():
    name = world("R01")
    for body in (
        {"parts": [{"text": "aid"}], "route": True},
        {"base": R01["roles"], "route": True},
    ):
        r = httpx.post(f"{base()}/{name}/v2/search/resolve", json=body)
        assert r.status_code == 400 and r.json()["code"] == "request_invalid"


# ------------------------------------------------------------------ run_steps


def steps(*step: dict) -> dict:
    return {"inputs": {"aid": T12_DATASET}, "steps": list(step)}


def test_rank_without_by_refused():
    name = world("T12")
    step = {"as": "top", "op": "rank", "input": "aid"}
    r = run("run_steps", steps(step), name)
    assert is_problem_text(r.text) and "request_invalid" in r.text, r.text
    assert r.api.calls == []  # refused at the tool, before any request
    route = post_datasets(name, {"derive": steps(step)})
    assert route.status_code == 400 and route.json()["code"] == "request_invalid"


def test_a_schema_refusal_of_a_step_points_at_the_member_written():
    import mock_server

    for member, pointer in [
        ({"by": "rows"}, "/derive/steps/0/by"),
        ({"period": 20000}, "/derive/steps/0/period"),
        ({"period": {"last": 0}}, "/derive/steps/0/period"),
        ({"order": "sideways"}, "/derive/steps/0/order"),
    ]:
        step = {"as": "top", "op": "rank", "input": "aid", "by": "value"} | member
        body = {"derive": steps(step)}
        assert mock_server.schema_errors(body, "DatasetCreateRequest") == pointer, member


def test_rank_with_quotient_refused():
    name = world("T12")
    step = {"as": "top", "op": "rank", "input": "aid", "by": "value", "operation": "quotient"}
    r = run("run_steps", steps(step), name)
    assert is_problem_text(r.text) and "request_invalid" in r.text, r.text
    assert r.api.calls == []
    route = post_datasets(name, {"derive": steps(step)})
    assert route.status_code == 400 and route.json()["code"] == "request_invalid"


def test_filter_with_where_accepted():
    where = {"column": "value", "comparison": ">", "value": 300_000_000}
    r = run(
        "run_steps",
        steps({"as": "f", "op": "filter", "input": "aid", "where": where}),
        world("T12"),
    )
    assert not is_problem_text(r.text), r.text
    assert 0 < r.structured["series_total"] < 44


def test_filter_membership_and_comparison_types():
    def filtered(where):
        return run(
            "run_steps",
            steps({"as": "f", "op": "filter", "input": "aid", "where": where}),
            world("T12"),
        )

    result = filtered({"column": "series", "in": ["France"]})
    assert result.structured["series_total"] == 1 and "France" in result.text
    for column, value in [("period", 2015), ("value", "foo")]:
        result = filtered({"column": column, "comparison": ">", "value": value})
        body = result.structured
        assert (body["code"], body["cause"]) == (
            "derive_step_invalid",
            "filter_predicate_type_mismatch",
        ), result.text
        assert body["status"] == 422


def test_missing_json_response_fails_validation():
    record = {
        "method": "GET",
        "path": "/v2",
        "status": 200,
        "response_headers": {
            "content-type": "application/json",
            "x-dfo-commit": "a",
            "x-dfo-trace-id": "t",
            "server-timing": "total;dur=1",
            "etag": '"e"',
            "cache-control": "public, max-age=0, must-revalidate, s-maxage=60",
        },
    }
    assert validate_mock.check_http(record) == ["GET /v2 200: missing JSON body"]
    # Each header the response always sends is required, and a sent header meets its schema.
    del record["response_headers"]["x-dfo-trace-id"]
    record["response_headers"]["cache-control"] = "no-store"
    assert validate_mock.check_http(record) == [
        "GET /v2 200: Cache-Control 'no-store' does not match "
        "{'type': 'string', 'const': 'public, max-age=0, must-revalidate, s-maxage=60'}",
        "GET /v2 200: no x-dfo-trace-id header",
        "GET /v2 200: missing JSON body",
    ]


def test_relative_growth_accepted():
    step = {
        "as": "g",
        "op": "growth",
        "input": "aid",
        "operation": "relative",
        "period": {"from": 2015, "to": "latest"},
    }
    r = run("run_steps", steps(step), world("T12"))
    assert not is_problem_text(r.text), r.text
    assert r.structured["series_total"] == 44
    assert r.structured["series"][0]["unit"] == "ratio"
    first = r.structured["series"][0]
    assert first["label"] == "African Development Fund"
    assert first["latest"]["value"] == round((187550000 - 121160000) / 121160000, 6)


def test_growth_measure_is_independent_of_period_resolution():
    fixed = {
        "as": "g",
        "op": "growth",
        "input": "aid",
        "operation": "relative",
        "period": {"from": 2015, "to": 2022},
    }
    ratio = run("run_steps", steps(fixed), world("T12"))
    assert "from 2015 to 2022" in ratio.text, ratio.text
    assert ratio.structured["series"][0]["unit"] == "ratio"
    assert "resolved_periods" not in ratio.structured
    rank = {"as": "top", "op": "rank", "input": "g", "by": "value", "period": "latest"}
    ranked = run("run_steps", steps({**fixed, "operation": "difference"}, rank), world("T12"))
    assert ranked.structured["resolved_periods"]["period"] == "2022"
    assert ranked.structured["resolved_periods"]["rule"] == "half1"
    start = {
        **fixed,
        "operation": "difference",
        "period": {"from": {"latest": -7}, "to": 2022},
    }
    anchored = run("run_steps", steps(start), world("T12"))
    assert anchored.structured["resolved_periods"]["period"] == "2022"


def test_identical_rank_rows_preserve_both_input_histories():
    import copy

    import mock_server

    state = mock_server.world_for(world("T12"))
    ctx = SimpleNamespace(world=state)
    state.derived["rank"] = {
        "derive": steps({"as": "r", "op": "rank", "input": "aid", "by": "value"}),
        "sentence": "Rank by value.",
    }
    before, error = mock_server.run_derive(ctx, "rank")
    assert error is None
    original = before["inputs"]["aid"]
    revised = copy.deepcopy(state.version(original))
    revised["points"]["Japan"][0][1] += 1
    new = "cv_" + "1" * 32
    state.fixture["versions"][new] = revised
    state.dataset(T12_DATASET)["newest"] = new
    after, error = mock_server.run_derive(ctx, "rank")
    assert error is None and before["points"] == after["points"]
    assert before["vid"] != after["vid"]
    assert state.version(before["vid"])["inputs"]["aid"] == original
    assert state.version(after["vid"])["inputs"]["aid"] == new


def test_share_refuses_a_partially_matched_population():
    args = steps({"as": "s", "op": "share", "input": "aid", "of": "dac", "by": "provider"})
    args["inputs"]["dac"] = "spec_e3c61e80b31feb2753904b3865557ade"
    result = run("run_steps", args, world("T12"))
    body = result.structured
    assert (body["code"], body["cause"]) == ("derive_step_invalid", "share_of_key_unmatched"), (
        result.text
    )
    assert "next" not in result.api.last_body
    args["steps"][0]["operation"] = "quotient"
    result = run("run_steps", args, world("T12"))
    body = result.structured
    assert (body["code"], body["cause"]) == ("derive_step_invalid", "share_of_key_unmatched")
    assert "next" not in result.api.last_body


def test_share_recovery_divides_by_a_single_compatible_series():
    name = world("T08")
    path = json.loads((HERE / "fixtures/T08.json").read_text())["golden_path"]
    for tool, args in path[:-1]:
        run(tool, args, name)
    args = path[-1][1]
    del args["steps"][0]["operation"]
    refused = run("run_steps", args, name)
    retry = refused.api.last_body["next"][0]["body"]["derive"]
    assert retry != args
    result = run("run_steps", retry, name)
    assert result.structured["series"][0]["latest"]["value"] == 0.0074


def test_tool_and_route_validators_agree():
    """The same valid and invalid examples through both validators (the contract design section 4)."""
    name = world("T12")
    sid = R01["roles"]
    refine = [
        {"clear": ["roles.provider"]},
        {"set": {"roles": {"recipient": ["country/KEN"]}}, "clear": ["roles.provider"]},
        {"set": {"open_roles": ["sector"]}},
        {"clear": []},
        {"clear": ["bogus"]},
        {"set": {"roles": {"mars": ["x"]}}},
        {"set": {"window": {"kind": "sometimes"}}},
    ]
    derive = [
        {"as": "s", "op": "rank", "input": "aid", "by": "value", "order": "desc", "limit": 5},
        {"as": "s", "op": "rank", "input": "aid", "by": "value", "period": {"latest": -1}},
        {"as": "s", "op": "rank", "input": "aid"},
        {"as": "s", "op": "rank", "input": "aid", "by": "value", "operation": "sum"},
        {"as": "s", "op": "aggregate", "input": "aid", "by": "provider"},
        {"as": "s", "op": "aggregate", "input": "aid"},
        {"as": "s", "op": "share", "input": "aid", "of": "aid", "operation": "quotient"},
        {"as": "s", "op": "share", "input": "aid", "of": "aid", "operation": "sum"},
        {"as": "s", "op": "growth", "input": "aid", "operation": "relative"},
        {"as": "s", "op": "growth", "input": "aid", "period": {"from": 2015, "to": "latest"}},
        {"as": "s", "op": "growth", "input": "aid", "by": "value"},
        {"as": "s", "op": "compare", "input": "aid", "of": "aid", "operation": "sum"},
        {"as": "s", "op": "join", "input": "aid", "of": "aid"},
        {
            "as": "s",
            "op": "filter",
            "input": "aid",
            "where": {"column": "value", "comparison": ">", "value": 1},
        },
        {"as": "s", "op": "filter", "input": "aid"},
        {"as": "s", "op": "pivot", "input": "aid"},
    ]
    disagreements = []
    for edit in refine:
        try:
            dfo_tool.check_arguments("refine", json.dumps({"dataset": sid, **edit}))
            tool_refuses = False
        except dfo_tool.ToolError:
            tool_refuses = True
        route_refuses = post_datasets(world("R01"), {"base": sid, **edit}).status_code == 400
        if tool_refuses != route_refuses:
            disagreements.append(("refine", edit, tool_refuses, route_refuses))
    for step in derive:
        body = steps(step)
        try:
            dfo_tool.check_arguments("run_steps", json.dumps(body))
            tool_refuses = False
        except dfo_tool.ToolError:
            tool_refuses = True
        route_refuses = post_datasets(name, {"derive": body}).status_code == 400
        if tool_refuses != route_refuses:
            disagreements.append(("run_steps", step, tool_refuses, route_refuses))
    assert not disagreements, disagreements


# ------------------------------------------------------------------ facts pages


def test_structured_caps_on_the_44_series_version():
    name = world("T12")
    r = run("get_data", {"question": "aid to Kenya by DAC member 2015 to 2022"}, name, token=True)
    assert len(r.text) <= 2000
    assert r.structured["series_total"] == 44
    assert len(r.structured["series"]) <= 5
    assert compact_size(r.structured) <= STRUCTURED_CHARS, compact_size(r.structured)
    assert "preview" not in r.structured and "trace" not in r.structured
    # the text and structuredContent render from one page: the same five labels
    assert all(s["label"] in r.text for s in r.structured["series"])


def test_delayed_rebuild_keeps_its_comparison():
    name = world("R01")
    first = run(
        "get_data", {"dataset": R01["changed_dataset"], "version": R01["changed_old"]}, name
    )
    assert "Building. Call get_data with job" in first.text, first.text
    job = first.structured["id"]
    done = run("get_data", {"job": job}, name)
    assert done.structured["requested"] == R01["changed_old"]
    assert done.structured["rows_changed"] is True
    assert done.structured["changed"] == ["source_revision"]
    assert "Next:" not in first.text and "Action fix" not in first.text
    assert done.text.startswith(
        "The expired version was rebuilt. The rows differ. DFO cannot tell whether the figures changed."
    )
    assert "Changed inputs: source_revision." in done.text


def test_unknown_digest_says_another_id_and_not_changed_numbers():
    name = world("R01")
    first = run(
        "get_data", {"dataset": R01["unknown_dataset"], "version": R01["unknown_old"]}, name
    )
    done = run("get_data", {"job": first.structured["id"]}, name)
    assert done.structured["requested"] == R01["unknown_old"]
    assert "rows_changed" not in done.structured
    assert (
        "This version has another id. DFO cannot tell whether the numbers changed, so check "
        "them before you cite."
    ) in done.text
    assert "The figures changed." not in done.text and "figures are unchanged" not in done.text


def test_rebuild_distinguishes_changed_inputs_from_changed_figures():
    comparison = {"requested": "old", "id": "new", "changed": ["source_revision"]}
    text = " ".join(dfo_tool.rebuild_lines({**comparison, "rows_changed": False}))
    assert "The figures are unchanged" in text and "source_revision" in text
    assert "The figures changed" not in text
    assert dfo_tool.rebuild_lines({"id": "new"}) == []
    unknown = " ".join(dfo_tool.rebuild_lines(comparison))
    assert "cannot tell whether the numbers changed" in unknown
    assert "The figures changed" not in unknown


def test_quickstart_takes_two_http_calls():
    r = run("get_data", {"question": "latest under-five mortality in Chad"}, world("J"))
    assert "103.3" in r.text, r.text
    assert [(c["method"], c["path"].split("?")[0].rsplit("/", 1)[-1]) for c in r.api.calls] == [
        ("POST", "resolve"),
        ("POST", "versions"),
    ]


def test_file_cache_is_scoped_to_one_world():
    import mock_server

    first = mock_server.world_for(world("T08"))
    second = mock_server.world_for(world("V02"))
    (vid,) = second.fixture["versions"]
    assert first.version(vid)["csv"] == second.version(vid)["csv"]
    first.version(vid)["csv"] = "isolated test data"
    assert mock_server.file_bytes(first, vid, first.version(vid), "csv") == b"isolated test data"
    expected = second.version(vid)["csv"].encode()
    assert mock_server.file_bytes(second, vid, second.version(vid), "csv") == expected


def test_quickstart_csv_uses_the_resolved_dataset_and_follows_both_redirects():
    # Keep the literal URL in the section 3 curl example usable in the V02 world.
    prefix = f"{base()}/{world('V02')}"
    answer = httpx.post(
        f"{prefix}/v2/search/resolve", json={"question": "ODA from Germany to Kenya in 2022"}
    )
    dataset = "spec_5b0eb34175d95a52039ced27f24de73c"
    assert answer.json()["parts"][0]["dataset"]["id"] == dataset
    response = httpx.post(
        f"{prefix}/v2/datasets/{dataset}/versions?format=csv", json={}, follow_redirects=True
    )
    assert [(r.request.method, r.status_code) for r in [*response.history, response]] == [
        ("POST", 303),
        ("GET", 302),
        ("GET", 200),
    ]
    assert response.headers["content-type"].startswith("text/csv")
    assert response.text.splitlines() == [
        "stat_var,financingProvider,financingRecipient,time_period,value,unit,"
        "measurementMethod,provenance,status,stat_var_label,"
        "financingProvider_label,financingProvider_code,financingProvider_code_system,"
        "financingProvider_party_kind,financingProvider_type,financingProvider_party_class,"
        "financingProvider_party_whole,financingRecipient_label,financingRecipient_code,"
        "financingRecipient_code_system,financingRecipient_party_kind,financingRecipient_type,"
        "financingRecipient_party_class,financingRecipient_party_whole,"
        "unit_label,measurementMethod_label,provenance_label,"
        "dac2aAidType,dac2aAidType_label,currency,price_basis,base_year",
        "Amount_FinancialFlow_Disbursement_DAC2aAidType206_Nominal,country/DEU,country/KEN,"
        "2022,301250000.0,USD,,provenance/OECDDAC2A,,Official development assistance,"
        "Germany,5,oecd-dac,party,Country,official,false,"
        "Kenya,KEN,iso3166-1-alpha3,party,Country,official,false,"
        "Current US dollars,,OECD DAC2a,"
        "DAC2aAidType206,official development assistance,USD,current,",
    ]


def test_the_published_quickstart_runs_as_written():
    """The guide's own commands, in order in one shell, then its Python script."""
    guide = (HERE.parents[1] / "docs" / "guide" / "quickstart.md").read_text()
    blocks = re.findall(r"^```(\w+)[^\n]*\n(.*?)^```$", guide, re.M | re.S)
    commands = [text for kind, text in blocks if kind == "bash" and "uv run" not in text]
    (script,) = [text for kind, text in blocks if kind == "python"]
    (shown,) = [json.loads(text) for kind, text in blocks if kind == "json"]
    api = f"{base()}/{world('V02')}"
    commands[0] = re.sub(r"DFO_API=\S+", f"DFO_API={api}", commands[0])
    env = {**os.environ, "NO_PROXY": "127.0.0.1", "no_proxy": "127.0.0.1"}

    with tempfile.TemporaryDirectory() as folder:
        shell = subprocess.run(
            ["bash", "-euo", "pipefail", "-c", "\n".join(commands)],
            cwd=folder,
            env=env,
            capture_output=True,
            text=True,
        )
        assert shell.returncode == 0, shell.stderr
        ran = subprocess.run(
            [PY, "-c", script],
            cwd=folder,
            env={**env, "DFO_API": api},
            capture_output=True,
            text=True,
        )

    assert ran.returncode == 0, ran.stderr
    answer, end = json.JSONDecoder().raw_decode(shell.stdout)
    assert answer == shown
    assert "301250000.0" in shell.stdout[end:]
    version = json.loads(shell.stdout[shell.stdout.index("{", end) :])
    assert version["id"].startswith("cv_") and version["cite_as"] and version["retention"]
    sentence = shown["parts"][0]["sentence"]
    assert ran.stdout.splitlines() == [sentence, "2022 301250000.0 Current US dollars"]


def test_a_dataset_alone_takes_one_request():
    r = run("get_data", {"dataset": R01["roles"]}, world("R01"))
    assert [(c["method"], c["path"].rsplit("/", 1)[-1]) for c in r.api.calls] == [
        ("POST", "versions")
    ]
    assert r.structured["retention"] == "temporary" and "expires_at" in r.structured
    assert all(f["state"] == "stored" for f in r.structured["files"].values())


def test_page_101_of_a_version_with_501_series():
    name = world("R01")
    args = {"dataset": R01["big"], "version": R01["big_cv"], "page": 101}
    r = run("get_data", args, name)
    assert not is_problem_text(r.text), r.text
    assert "Series 501 to 501 of 501" in r.text and "Pair 501" in r.text
    assert [s["label"] for s in r.structured["series"]] == ["Pair 501"]
    assert "next_page_token" not in r.structured


def test_a_page_past_the_end_is_refused():
    name = world("R01")
    args = {"dataset": R01["big"], "version": R01["big_cv"], "page": 102}
    r = run("get_data", args, name)
    assert is_problem_text(r.text), r.text
    assert r.structured["code"] == "request_invalid" and r.structured["pointer"] == "/page"
    assert r.structured["status"] == 400 and r.structured["action"] == "fix"


def test_an_expired_version_rebuilt_to_another_version():
    name = world("R01")
    old, new = R01["inline_old"], R01["inline_new"]
    r = run("get_data", {"dataset": R01["inline_dataset"], "version": old}, name)
    # the version_expired line, then the facts of the new version
    assert f"version {new}" in r.text, r.text
    assert r.text.index("Problem version_expired") < r.text.index(f"version {new}"), r.text
    assert r.structured["id"] == new and r.structured["requested"] == old
    assert r.structured["rows_changed"] is True
    assert r.text.startswith(
        "The expired version was rebuilt. The rows differ. DFO cannot tell whether the figures changed."
    )
    assert "individual changes cannot be shown" in r.text
    assert "Next:" not in r.text and "Action fix" not in r.text
    assert r.structured["changed"] == ["source_revision"]
    assert "source_revision" in r.text, r.text


def test_citation_rebuild_reports_comparison_and_latest_value_together():
    ids = json.loads((HERE / "fixtures/T04.json").read_text())["prompt_ids"]
    r = run("get_data", {"dataset": ids["spec_0c41"], "version": ids["cv_77ab"]}, world("T04"))
    assert r.structured["requested"] == ids["cv_77ab"]
    assert r.structured["rows_changed"] is True
    assert r.structured["id"] != ids["cv_77ab"]
    assert r.text.startswith(
        "The expired version was rebuilt. The rows differ. DFO cannot tell whether the figures changed."
    )
    assert "source_revision" in r.text and "version_expired" in r.text
    assert f"version {r.structured['id']}" in r.text and "latest 2023 101.9" in r.text
    assert "Next:" not in r.text and "Action fix" not in r.text


def test_withdrawn_version_stops_without_a_rebuild():
    ids = json.loads((HERE / "fixtures/T05.json").read_text())["prompt_ids"]
    r = run("get_data", {"dataset": ids["spec_31c0"], "version": ids["cv_dead"]}, world("T05"))
    versions = f"/v2/datasets/{ids['spec_31c0']}/versions"
    assert [(c["method"], c["path"]) for c in r.api.calls] == [
        ("GET", f"{versions}/{ids['cv_dead']}"),
    ]
    assert r.structured["code"] == "version_withdrawn" and r.structured["action"] == "stop"
    assert "version_withdrawn" in r.text and "stop" in r.text


def test_stale_warning_reaches_text_and_structured_facts():
    r = run("get_data", {"question": "What is Kenya's external debt stock?"}, world("T06"))
    assert any(w["code"] == "not_refreshed" for w in r.structured["warnings"])
    assert "may be out of date" in r.text


def test_paging_line_binds_the_version():
    name = world("R01")
    first = run("get_data", {"dataset": R01["big"]}, name)
    more = f"More: get_data with dataset {R01['big']}, version {R01['big_cv']}, page 2"
    assert more in first.text, first.text
    second = run("get_data", {"dataset": R01["big"], "version": R01["big_cv"], "page": 2}, name)
    assert "Series 6 to 10 of 501" in second.text
    # a call with a version reads that version, and never asks for the latest
    assert all(c["method"] == "GET" for c in second.api.calls)
    assert not any(
        c["path"].endswith("/versions") and c["method"] == "POST" for c in second.api.calls
    )


# ------------------------------------------------------------------ the deadline


class ClockedApi(dfo_tool.Api):
    """An Api on a clock a test drives: the answer (route 4) takes `answer_s` seconds."""

    def __init__(self, url: str, answer_s: float) -> None:
        self.now = 0.0
        self.answer_s = answer_s
        super().__init__(url, False, clock=lambda: self.now)

    def request(self, method, path, **kw):
        response = super().request(method, path, **kw)
        if path.endswith("/search/resolve"):
            self.now += self.answer_s
        return response


def deadline_run(answer_s: float) -> SimpleNamespace:
    name = world("J")
    api = ClockedApi(f"{base()}/{name}", answer_s)
    return run("get_data", {"question": "latest under-five mortality in Chad"}, name, api=api)


def test_deadline_wait_is_what_the_answer_left():
    r = deadline_run(20)  # 25 s left, so the wait is min(25, 25 - 2)
    assert r.api.calls[-1]["prefer"] == "wait=23", r.api.calls
    r = deadline_run(40)  # 5 s left, the shortest wait that starts
    assert r.api.calls[-1]["prefer"] == "wait=3", r.api.calls
    r = deadline_run(0)  # all 45 s left, the wait is capped at 25
    assert r.api.calls[-1]["prefer"] == "wait=25", r.api.calls


def test_under_five_seconds_left_starts_no_wait():
    r = deadline_run(41)
    assert len(r.api.calls) == 1 and r.api.calls[0]["path"].endswith("/search/resolve")
    sid = J["chad"]
    assert f"Call get_data with dataset {sid} to get the data." in r.text, r.text
    assert "Building" not in r.text


# ------------------------------------------------------------------ roles, components, generator


def test_a_real_edit_merges_roles_by_key_and_keeps_germany():
    name = world("R01")
    sid = R01["roles"]
    added = post_datasets(
        name, {"base": sid, "set": {"roles": {"recipient": ["country/KEN", "country/UGA"]}}}
    )
    assert added.status_code == 201, added.text
    body = added.json()
    assert body["definition"]["roles"]["provider"] == ["country/DEU"]
    assert body["definition"]["roles"]["recipient"] == ["country/KEN", "country/UGA"]
    assert "Germany" in body["sentence"]
    assert "members" not in body
    # an edit that adds a provider keeps the recipient, and Germany stays in the list
    r = run(
        "refine",
        {"dataset": sid, "set": {"roles": {"provider": ["country/DEU", "country/FRA"]}}},
        name,
    )
    assert not is_problem_text(r.text), r.text
    roles = r.structured["definition"]["roles"]
    assert roles["provider"] == ["country/DEU", "country/FRA"] and roles["recipient"] == [
        "country/KEN"
    ]
    assert "Germany" in r.text and "France" in r.text


def test_a_revision_sends_the_etag_it_read():
    name = world("R01")
    made = run("chart", {"kind": "line", "dataset": R01["roles"], "title": "Aid"}, name, token=True)
    cid = made.structured["id"]
    revised = run(
        "chart", {"component": cid, "revision": 1, "title": "Aid, revised"}, name, token=True
    )
    assert not is_problem_text(revised.text), revised.text
    log = http_log(name)
    here = f"/v2/components/{cid}"
    # the plain read of the component, not the image fetch that follows a draw
    patch = next(i for i, h in enumerate(log) if h["method"] == "PATCH" and h["path"] == here)
    reads = [
        i
        for i, h in enumerate(log[:patch])
        if h["method"] == "GET" and h["path"] == here and not h["query"]
    ]
    assert reads, [(h["method"], h["path"]) for h in log]
    read = reads[-1]
    etag = {k.lower(): v for k, v in log[read]["response_headers"].items()}["etag"]
    assert log[patch]["headers"]["if-match"] == etag


def test_a_component_etag_is_a_digest_of_the_body():
    name = world("R01")
    made = run("chart", {"kind": "line", "dataset": R01["roles"]}, name, token=True)
    here = f"{base()}/{name}/v2/components/{made.structured['id']}"
    read = httpx.get(here)
    digest = hashlib.sha256(read.content).hexdigest()
    assert read.headers["etag"] == f'"{digest}"', read.headers["etag"]
    # The owner's tag puts the stored-state part before the same digest.
    owned = httpx.get(here, headers={"Authorization": "Bearer trial-signed-in-user"})
    assert owned.content == read.content
    assert re.fullmatch(rf'"[0-9a-f]{{16}}{digest}"', owned.headers["etag"]), owned.headers["etag"]


def test_a_write_compares_the_stored_state_and_answers_it():
    name = world("R01")
    made = run("chart", {"kind": "line", "dataset": R01["roles"]}, name, token=True)
    here = f"{base()}/{name}/v2/components/{made.structured['id']}"
    owner = {"Authorization": "Bearer trial-signed-in-user"}
    merge = {**owner, "Content-Type": "application/merge-patch+json"}
    public = httpx.get(here).headers["etag"]
    refused = httpx.patch(here, json={"title": "x"}, headers={**merge, "If-Match": public})
    assert refused.status_code == 412, refused.text
    assert refused.json()["current"] == refused.headers["etag"]
    unpublished = httpx.patch(
        here, json={"published": False}, headers={**merge, "If-Match": refused.json()["current"]}
    )
    assert unpublished.status_code == 200, unpublished.text
    assert unpublished.json()["published"] is False
    fixed = httpx.post(
        f"{here}/fix", json={}, headers={**owner, "If-Match": unpublished.headers["etag"]}
    )
    assert fixed.status_code == 200, fixed.text
    assert fixed.json()["source"]["version"] == fixed.json()["drawn_on"]["version"]
    gone = httpx.delete(here, headers={**owner, "If-Match": fixed.headers["etag"]})
    assert (gone.status_code, gone.json()["withdrawn"]) == (200, True), gone.text
    for answer in (unpublished, fixed, gone):
        assert not schema_errors(answer.json(), "ComponentStored")
        assert {"payload", "warnings", "links"}.isdisjoint(answer.json())


def test_only_an_unpublish_that_keeps_its_source_revises_a_component_on_an_expired_version():
    """The mock runs in process, since only its state can expire a version it has drawn."""
    name = world("R01")
    client = TestClient(mock_server.app, base_url=f"http://testserver/w/{name}/v2/")
    owner = {"Authorization": "Bearer trial-signed-in-user"}
    source = {"dataset": R01["roles"]}
    made = client.post(
        "components",
        json={"kind": "line", "source": source, "select": {"limit": 3}},
        headers=owner | {"Idempotency-Key": token_urlsafe(24)},
    )
    assert made.status_code == 201, made.text
    here = f"components/{made.json()['id']}"
    held = made.json()["drawn_on"]["version"]
    mock_server.WORLDS[name].version(held)["state"] = "expired"
    tag = made.headers["etag"]

    def patch(body):
        sent = owner | {"If-Match": tag, "Content-Type": "application/merge-patch+json"}
        return client.patch(here, json=body, headers=sent)

    def fix():
        return client.post(f"{here}/fix", json={}, headers=owner | {"If-Match": tag})

    refusals = [
        patch(body)
        for body in (
            {"title": "x"},
            {"published": False, "source": source | {"version": held}},
            {"published": False, "select": {"limit": 2}},
        )
    ]
    for refused in (*refusals, fix()):
        assert refused.status_code == 410, refused.text
        assert refused.json()["code"] == "version_expired", refused.text
    kept = patch({"published": False, "title": "x", "source": source})
    assert kept.status_code == 200, kept.text
    tag = kept.headers["etag"]
    assert patch({"published": True}).status_code == 410

    # A page of the live component: fix fixes its version, and a change of items does not.
    page = client.post(
        "components",
        json={"kind": "page", "published": False, "items": [made.json()["id"]]},
        headers=owner | {"Idempotency-Key": token_urlsafe(24)},
    )
    assert page.status_code == 201, page.text
    here, tag = f"components/{page.json()['id']}", page.headers["etag"]
    refused = fix()
    assert (refused.status_code, refused.json()["code"]) == (410, "version_expired")
    emptied = patch({"published": False, "items": []})
    assert emptied.status_code == 200, emptied.text
    tag = emptied.headers["etag"]
    assert fix().status_code == 200


def test_a_fix_skips_an_item_that_is_already_fixed():
    """In process, since only the mock's state can expire a version."""
    name = world("R01")
    client = TestClient(mock_server.app, base_url=f"http://testserver/w/{name}/v2/")
    owner = {"Authorization": "Bearer trial-signed-in-user"}

    def create(body):
        made = client.post(
            "components", json=body, headers=owner | {"Idempotency-Key": token_urlsafe(24)}
        )
        assert made.status_code == 201, made.text
        return made

    live = create({"kind": "line", "source": {"dataset": R01["roles"]}}).json()
    version = live["drawn_on"]["version"]
    fixed = create({"kind": "line", "source": {"dataset": R01["roles"], "version": version}})
    page = create({"kind": "page", "items": [fixed.json()["id"]]})
    mock_server.WORLDS[name].version(version)["state"] = "expired"

    again = client.post(
        f"components/{page.json()['id']}/fix",
        json={},
        headers=owner | {"If-Match": page.headers["etag"]},
    )
    assert again.status_code == 200, again.text


def published_note():
    """A published note in a fresh world: the client, its path and the owner's ETag."""
    client = TestClient(mock_server.app, base_url=f"http://testserver/w/{world('R01')}/v2/")
    made = client.post(
        "components",
        json={"kind": "note", "text": "x"},
        headers=OWNER | {"Idempotency-Key": token_urlsafe(24)},
    )
    assert made.status_code == 201, made.text
    return client, f"components/{made.json()['id']}", made.headers["etag"]


OWNER = {"Authorization": "Bearer trial-signed-in-user"}
CURATOR = {"Authorization": f"Bearer {mock_server.CURATOR_TOKEN}"}


def revise(client, here, tag, body, who=OWNER):
    headers = who | {"If-Match": tag, "Content-Type": "application/merge-patch+json"}
    return client.patch(here, json=body, headers=headers)


def fixing(client, here, tag, body=None):
    return client.post(f"{here}/fix", json=body or {}, headers=OWNER | {"If-Match": tag})


def test_an_identical_write_is_answered_from_the_state_it_stored():
    client, here, tag = published_note()
    first = revise(client, here, tag, {"title": "a"})
    again = revise(client, here, tag, {"title": "a"})
    assert (again.status_code, again.headers["etag"]) == (200, first.headers["etag"]), again.text
    assert again.json()["revision"] == first.json()["revision"]

    later = revise(client, here, first.headers["etag"], {"title": "b"})
    refused = revise(client, here, tag, {"title": "a"})
    assert (refused.status_code, refused.json()["code"]) == (412, "edit_conflict")
    current = refused.json()["current"]
    assert current == refused.headers["etag"] == later.headers["etag"]

    deletes = [client.delete(here, headers=OWNER | {"If-Match": current}) for _ in range(2)]
    assert [gone.status_code for gone in deletes] == [200, 200]
    withdrawn = [
        revise(client, here, tag, {"title": "a"}),
        client.delete(here, headers=OWNER | {"If-Match": tag}),
    ]
    assert [gone.json()["code"] for gone in withdrawn] == ["component_withdrawn"] * 2


def test_a_curator_patches_listed_alone_with_a_tag_no_cache_shares():
    client, here, owned = published_note()
    private = "no-store, no-transform"
    for who in (OWNER, CURATOR):
        for query in ("", "?format=png"):
            read = client.get(here + query, headers=who)
            assert re.fullmatch(r'"[0-9a-f]{80}"', read.headers["etag"]), read.headers["etag"]
            assert read.headers["cache-control"] == private
    public = client.get(here)
    assert re.fullmatch(r'"[0-9a-f]{64}"', public.headers["etag"])
    assert public.headers["cache-control"].startswith("public")

    tag = client.get(here, headers=CURATOR).headers["etag"]
    assert revise(client, here, tag, {"listed": True}).status_code == 403
    assert revise(client, here, tag, {"listed": True, "title": "a"}, CURATOR).status_code == 404
    listed = revise(client, here, tag, {"listed": True}, CURATOR)
    assert (listed.status_code, listed.json()["listed"]) == (200, True), listed.text
    assert [item["id"] for item in client.get("components?listed=true").json()["items"]] == [
        listed.json()["id"]
    ]

    stale = revise(client, here, owned, {"published": False})
    hidden = revise(client, here, stale.json()["current"], {"published": False})
    assert hidden.status_code == 200, hidden.text
    assert client.get(here, headers=CURATOR).status_code == 404
    unlist = revise(client, here, hidden.headers["etag"], {"listed": False}, CURATOR)
    assert unlist.status_code == 404


def test_an_item_over_a_bound_stays_an_id_on_an_expanded_page():
    """The bounds are lowered, since no fixture draws an item of 2 MiB."""
    client, here, _ = published_note()
    small = here.removeprefix("components/")

    def create(body):
        made = client.post(
            "components", json=body, headers=OWNER | {"Idempotency-Key": token_urlsafe(24)}
        )
        assert made.status_code == 201, made.text
        return made.json()["id"]

    def left_out(items):
        read = client.get(f"components/{create({'kind': 'page', 'items': items})}?expand=items")
        assert read.status_code == 200, read.text
        page = read.json()
        places = [n for n, item in enumerate(page["items"]) if isinstance(item, str)]
        assert page.get("problems", []) == [
            {"pointer": f"/items/{n}", "code": "select_limit_exceeded", "action": "fix"}
            for n in places
        ]
        return places

    large = [create({"kind": "note", "text": "x" * 900}) for _ in range(2)]
    bounds = mock_server.ENVELOPE_BYTES, mock_server.PAGE_BYTES
    try:
        mock_server.ENVELOPE_BYTES = 800
        assert left_out([large[0], small, large[1]]) == [0, 2]
        assert left_out([small] * 4) == []
        mock_server.PAGE_BYTES = 800
        assert left_out([small] * 4)[-1] == 3
    finally:
        mock_server.ENVELOPE_BYTES, mock_server.PAGE_BYTES = bounds


def test_a_title_outside_its_bounds_is_refused():
    client, here, tag = published_note()
    for title in ("", "x" * 121):
        made = client.post(
            "components",
            json={"kind": "note", "text": "x", "title": title},
            headers=OWNER | {"Idempotency-Key": token_urlsafe(24)},
        )
        for refused in (made, revise(client, here, tag, {"title": title})):
            problem = refused.json()
            assert (refused.status_code, problem["code"]) == (400, "request_invalid"), problem
            assert problem["pointer"] == "/title", problem
    assert revise(client, here, tag, {"title": None}).status_code == 200


def test_a_foreign_origin_is_refused_before_the_credential_header():
    client, here, tag = published_note()
    foreign = {"Origin": "https://elsewhere.example", "X-API-Key": "k"}
    refused = revise(client, here, tag, {"title": "a"}, OWNER | foreign)
    assert (refused.status_code, refused.json()["code"]) == (403, "forbidden")


def test_only_a_route_that_reads_a_credential_refuses_a_bad_api_key():
    name = world("R01")
    here, key = f"{base()}/{name}/v2/datasets/{R01['roles']}", {"X-API-Key": "k"}
    assert httpx.get(here, headers=key).status_code == 200
    refused = httpx.get(f"{here}/options", headers=key)
    assert (refused.status_code, refused.json()["code"]) == (401, "invalid_api_key")
    both = httpx.get(f"{here}/options", headers={**key, "Authorization": "Bearer other"})
    assert (both.status_code, both.json()["code"]) == (400, "request_invalid")


def test_a_revise_cannot_change_kind():
    name = world("R01")
    made = run("chart", {"kind": "line", "dataset": R01["roles"]}, name, token=True)
    here = f"{base()}/{name}/v2/components/{made.structured['id']}"
    owner = {"Authorization": "Bearer trial-signed-in-user"}
    etag = httpx.get(here, headers=owner).headers["etag"]
    headers = {
        **owner,
        "If-Match": etag,
        "Content-Type": "application/merge-patch+json",
    }
    changed = httpx.patch(here, content=json.dumps({"kind": "bar"}), headers=headers)
    assert changed.status_code == 400, changed.text
    assert changed.json()["code"] == "request_invalid" and changed.json()["pointer"] == "/kind"
    same = httpx.patch(here, content=json.dumps({"kind": "line", "title": "x"}), headers=headers)
    assert same.status_code == 200, same.text


def test_a_stale_revision_is_refused_with_the_current_etag():
    name = world("R01")
    made = run("chart", {"kind": "line", "dataset": R01["roles"]}, name, token=True)
    cid = made.structured["id"]
    run("chart", {"component": cid, "revision": 1, "title": "First"}, name, token=True)
    r = run("chart", {"component": cid, "revision": 1, "title": "Second"}, name, token=True)
    owner = {"Authorization": "Bearer trial-signed-in-user"}
    current = httpx.get(f"{base()}/{name}/v2/components/{cid}", headers=owner).headers["etag"]
    assert "edit_conflict" in r.text and f"Current: {current}." in r.text, r.text
    assert "Current revision 2." in r.text and "Next: describe" in r.text
    assert not any(h["method"] == "PATCH" and h["status"] == 412 for h in http_log(name))


def test_strict_snapshot_is_refused_while_an_item_is_live_and_accepted_once_all_are_fixed():
    name = world("R01")
    collection = f"{base()}/{name}/v2/components"
    owner = {"Authorization": "Bearer trial-signed-in-user"}

    def create(body, headers=owner):
        key = {"Idempotency-Key": token_urlsafe(24)}
        made = httpx.post(collection, json=body, headers=headers | key)
        assert made.status_code == 201, made.text
        return made.json()["id"]

    def patch(id, body):
        etag = httpx.get(f"{collection}/{id}", headers=owner).headers["etag"]
        sent = {**owner, "If-Match": etag, "Content-Type": "application/merge-patch+json"}
        return httpx.patch(f"{collection}/{id}", json=body, headers=sent)

    def fix(id):
        etag = httpx.get(f"{collection}/{id}", headers=owner).headers["etag"]
        return httpx.post(
            f"{collection}/{id}/fix",
            json={"require_snapshot": True},
            headers={**owner, "If-Match": etag},
        )

    chart = run("chart", {"kind": "line", "dataset": R01["roles"]}, name, token=True)
    live = chart.structured["id"]
    assert "version" not in httpx.get(f"{collection}/{live}").json()["source"]
    inner = create({"kind": "page", "items": [live]})
    outer = create({"kind": "page", "title": "Outer", "items": [inner]})
    unowned = create({"kind": "page", "items": [create({"kind": "note", "text": "Hi"}, {})]})

    # A fix pins a nested page as it is, so its live item keeps the outer page from being strict.
    for page in (outer, unowned):
        before = httpx.get(f"{collection}/{page}")
        assert before.json()["live"] is True
        refused = fix(page)
        assert refused.status_code == 400, refused.text
        assert refused.json()["code"] == "request_invalid"
        assert refused.json()["pointer"] == "/require_snapshot"
        assert httpx.get(f"{collection}/{page}").content == before.content
    misplaced = fix(live)
    assert (misplaced.status_code, misplaced.json()["pointer"]) == (400, "/require_snapshot")
    assert httpx.get(f"{collection}/{live}").json()["revision"] == 1

    for page in (inner, outer):
        revised = fix(page)
        assert revised.status_code == 200, revised.text
        assert revised.json()["revision"] == 2
        assert not schema_errors(revised.json(), "ComponentStored")
        assert revised.json()["live"] is False
    empty = httpx.get(f"{collection}/{create({'kind': 'page', 'items': []})}").json()
    assert empty["live"] is False and not schema_errors(empty, "Component")
    assert schema_errors({k: v for k, v in empty.items() if k != "live"}, "Component")
    fixed = httpx.get(f"{collection}/{live}").json()
    assert fixed["revision"] == 2
    assert fixed["source"]["version"] == fixed["drawn_on"]["version"]
    assert "live" not in fixed and schema_errors({**fixed, "live": False}, "Component")

    # The page shows the pinned revision of an item edited since.
    assert patch(live, {"title": "Later"}).status_code == 200
    (shown,) = httpx.get(f"{collection}/{inner}?expand=items").json()["items"]
    assert (shown["id"], shown["revision"]) == (live, 2)


def test_a_create_is_identified_by_its_caller_and_idempotency_key():
    collection = f"{base()}/{world('R01')}/v2/components"
    owner = {"Authorization": "Bearer trial-signed-in-user"}
    note, key = {"kind": "note", "text": "Hi"}, "a" * 16

    def create(body, *keys, headers=owner):
        sent = [*headers.items(), *(("Idempotency-Key", key) for key in keys)]
        return httpx.post(collection, json=body, headers=sent)

    for keys in ((), ("a" * 15,), ("a" * 129,), ("a" * 15 + ".",), (key, key)):
        refused = create(note, *keys)
        assert (refused.status_code, refused.json()["code"]) == (400, "request_invalid")
    first = create(note, key)
    assert first.status_code == 201, first.text
    replay = create({**note, "published": True}, key)
    assert (replay.status_code, replay.json()) == (200, first.json())
    reused = create({**note, "text": "Other"}, key)
    assert (reused.status_code, reused.json()["code"]) == (422, "idempotency_key_reused")
    sized = {"kind": "table", "source": {"dataset": R01["roles"]}}
    replies = [create(sized | {"select": {"limit": n}}, "c" * 16) for n in (10, 10.0, 11)]
    assert [reply.status_code for reply in replies] == [201, 200, 422], replies[1].text
    others = create(note, "b" * 128), create(note, key, headers={})
    assert [made.status_code for made in others] == [201, 201]
    assert len({made.json()["id"] for made in (first, *others)}) == 3
    etag = {"If-Match": first.headers["etag"]}
    path = f"{collection}/{first.json()['id']}"
    assert httpx.delete(path, headers=owner | etag).status_code == 200
    again = create({**note, "text": "Other"}, key)
    assert again.status_code == 201 and again.json()["id"] != first.json()["id"]


def test_a_page_creates_its_inline_items_with_itself():
    name = world("R01")
    client = TestClient(mock_server.app, base_url=f"http://testserver/w/{name}/v2/")
    chart = {"kind": "line", "source": {"dataset": R01["roles"]}}
    page = {"kind": "page", "items": [chart, {"kind": "note", "text": "Hi"}]}
    headers = OWNER | {"Idempotency-Key": token_urlsafe(24)}

    unknown = {"kind": "line", "source": {"dataset": "spec_" + "0" * 32}}
    items = {"items": [unknown, chart, unknown]}
    refused = client.post("components", json=page | items, headers=headers)
    assert refused.status_code >= 400 and not schema_errors(refused.json(), "Problem"), refused.text
    faults = refused.json()["params"]["items"]
    assert [each["pointer"] for each in faults] == ["/items/0", "/items/2"]
    assert {each["detail"] for each in faults} == {refused.json()["detail"]}
    assert not mock_server.WORLDS[name].components
    made, again = (client.post("components", json=page, headers=headers) for _ in range(2))
    assert (made.status_code, again.status_code) == (201, 200), again.text
    assert again.json() == made.json() and not schema_errors(made.json(), "ComponentStored")
    assert set(mock_server.WORLDS[name].components) == {made.json()["id"], *made.json()["items"]}
    assert set(mock_server.WORLDS[name].component_writes.values()) == {3}

    # The page shows a component itself, or a copy where the item states a change of it.
    card = made.json()["items"][0]
    drawn = client.get(f"components/{card}").json()["drawn_on"]["version"]
    shown = {"from": card, "revision": 1, "saved": True}

    def show(*items, headers=OWNER):
        key = {"Idempotency-Key": token_urlsafe(24)}
        page = {"kind": "page", "items": list(items)}
        return client.post("components", json=page, headers=headers | key)

    page = show(shown, shown | {"title": "Other"}, {"kind": "note", "text": "Hi", "saved": True})
    assert page.status_code == 201 and page.json()["live"] is False, page.text
    itself, copy, _ = page.json()["items"]
    copied = client.get(f"components/{copy}").json()
    assert itself == card != copy and copied["title"] == "Other"
    assert copied["source"]["version"] == drawn
    assert set(mock_server.WORLDS[name].component_writes.values()) == {6}
    # An item made live is a copy that names no version, or a live component itself.
    fixed, follows = {"from": copy, "revision": 1}, {"from": card, "revision": 1}
    live = show(fixed | {"live": True}, follows | {"live": True})
    follower, itself = live.json()["items"]
    source = client.get(f"components/{follower}").json()["source"]
    assert (follower != copy, itself, "version" in source) == (True, card, False)
    noted = show(
        {"from": made.json()["items"][1], "revision": 1, "note": "Mine"}, shown | {"note": "Mine"}
    )
    texts = [client.get(f"components/{each}").json()["text"] for each in noted.json()["items"]]
    assert texts == ["Hi\n\nMine", "Mine"]
    before = set(mock_server.WORLDS[name].components)
    for item, pointer in (
        (shown | {"note": "A" * 1001}, "/items/1/note"),
        (shown | {"text": "Other", "note": "Mine"}, "/items/1"),
        ({"kind": "note", "text": "A" * 1001}, "/items/1/text"),
        (shown | {"revision": 2}, "/items/1"),
        (shown | {"live": True}, "/items/1"),
        ({"from": made.json()["items"][1], "revision": 1, "live": True}, "/items/1/live"),
        (shown | {"title": "A" * 121}, "/items/1/title"),
        ({"kind": "note", "text": "Hi", "published": False}, "/items/1"),
    ):
        refused = show({"kind": "note", "text": "Hi"}, item)
        assert (refused.status_code, refused.json()["pointer"]) == (400, pointer), refused.text
    refused = show(
        shown | {"revision": 2}, shown, {"kind": "note", "text": "a", "published": False}
    )
    assert not schema_errors(refused.json(), "Problem")
    assert [(each["pointer"], each["cause"]) for each in refused.json()["params"]["items"]] == [
        ("/items/0", "item_changed"),
        ("/items/2", "item_unpublished"),
    ]
    assert set(mock_server.WORLDS[name].components) == before

    # A withdrawn page takes the items made with it, but for one that another page shows.
    path = f"components/{made.json()['id']}"
    gone = client.delete(path, headers=OWNER | {"If-Match": made.headers["etag"]})
    assert gone.status_code == 200, gone.text
    reads = [client.get(f"components/{each}").status_code for each in made.json()["items"]]
    assert reads == [200, 410]


def test_the_chart_tool_makes_the_idempotency_key_for_each_call():
    name = world("R01")
    args = {"kind": "line", "dataset": R01["roles"]}
    made = [run("chart", args, name, token=True) for _ in range(2)]
    assert len({m.structured["id"] for m in made}) == 2
    sent = [h["headers"]["idempotency-key"] for h in http_log(name) if h["method"] == "POST"]
    assert len(set(sent)) == 2
    assert not any(key in m.text or key in json.dumps(m.structured) for key in sent for m in made)
    tools = (Path(__file__).parent / "tool-schemas.json").read_text()
    assert "idempotency" not in tools.lower().replace("idempotenthint", "")


def test_only_a_bare_unpublish_of_a_published_component_is_not_counted_by_the_day():
    client, here, tag = published_note()
    used = mock_server.WORLDS[client.base_url.path.split("/")[2]].component_writes
    subject, made = next(iter(used.items()))
    assert made == 1
    steps = [
        ({"published": False}, 0),
        ({"published": False}, 1),
        ({"published": True}, 1),
        ({"published": False, "title": "a"}, 1),
        ({"title": "b"}, 1),
        ({"published": True}, 1),
    ]
    for body, counted in steps:
        before = used[subject]
        answer = revise(client, here, tag, body)
        assert answer.status_code == 200, (body, answer.text)
        assert used[subject] - before == counted, body
        tag = answer.headers["etag"]
    # A page's fix counts whether or not it fixes anything.
    page = client.post(
        "components",
        json={"kind": "page", "items": []},
        headers=OWNER | {"Idempotency-Key": token_urlsafe(24)},
    )
    before = used[subject]
    path = f"components/{page.json()['id']}"
    assert fixing(client, path, page.headers["etag"]).status_code == 200
    assert used[subject] - before == 1

    used[subject] = 500
    refused = revise(client, here, tag, {"published": False, "title": "c"})
    assert (refused.status_code, refused.json()["code"]) == (429, "allowance_exhausted")
    assert refused.json()["params"] == {"allowance": "component_writes"}
    assert revise(client, here, tag, {"published": False}).status_code == 200


def test_a_component_write_is_refused_in_the_order_the_service_checks_it():
    client, here, tag = published_note()
    assert client.delete(here, headers=OWNER | {"If-Match": tag}).status_code == 200
    for match, code in (
        ({}, "precondition_required"),
        ({"If-Match": '"0000000000000000"'}, "component_withdrawn"),
    ):
        refused = client.delete(here, headers=OWNER | match)
        assert refused.json()["code"] == code, refused.text

    chart = client.post(
        "components",
        json={"kind": "line", "source": {"dataset": R01["roles"]}},
        headers=OWNER | {"Idempotency-Key": token_urlsafe(24)},
    ).json()
    source = {"dataset": R01["roles"], "version": chart["drawn_on"]["version"]}
    citation = client.post(
        "components",
        json={"kind": "citation", "source": source},
        headers=OWNER | {"Idempotency-Key": token_urlsafe(24)},
    )
    assert citation.status_code == 201, citation.text
    merge = OWNER | {"Content-Type": "application/merge-patch+json"}
    for match in ({}, {"If-Match": '"0000000000000000"'}):
        cited = f"components/{citation.json()['id']}"
        strict = f"components/{chart['id']}/fix"
        for refused in (
            client.patch(cited, json={"title": "a"}, headers=merge | match),
            client.post(strict, json={"require_snapshot": True}, headers=OWNER | match),
        ):
            assert (refused.status_code, refused.json()["code"]) == (400, "request_invalid")


def test_the_two_503s_of_journey_i_are_served():
    name = world("J")
    for code in ("capacity_exhausted", "model_unavailable"):
        r = httpx.post(
            f"{base()}/{name}/v2/search/resolve",
            json={"question": "ODA from Germany to Kenya in 2022"},
            headers={"X-Mock-Fault": code},
        )
        assert r.status_code == 503 and r.json()["code"] == code and r.json()["action"] == "retry"
        assert r.headers["retry-after"] == str(r.json()["retry_after"])


def test_bundle_uses_the_world_definition_even_when_the_version_id_is_shared():
    sid = "spec_44d00bf6094f45ae6e0dbdd40878547a"
    vid = "cv_a0f15d8e753cdbedc5fe302a963d7dba"
    results = []
    for task in ("J", "T03", "J"):
        url = f"{base()}/{world(task)}/v2/datasets/{sid}"
        expected = httpx.get(url).raise_for_status().json()["definition"]
        archive = httpx.get(f"{url}/versions/{vid}/data?format=bundle", follow_redirects=True)
        with zipfile.ZipFile(io.BytesIO(archive.raise_for_status().content)) as bundle:
            assert json.loads(bundle.read("definition.json")) == {"id": sid, "definition": expected}
        results.append(archive.content)
    assert results[0] != results[1]
    assert results[0] == results[2]


def test_bundle_restores_the_same_identity_as_get_in_a_fresh_world():
    name = world("T12")
    request = steps({"as": "top", "op": "rank", "input": "aid", "by": "value"})
    created = post_datasets(name, {"derive": request}).raise_for_status().json()
    sid = created["id"]
    url = f"{base()}/{name}/v2/datasets/{sid}"
    built = httpx.post(f"{url}/versions", json={}).raise_for_status().json()
    vid = built["id"]
    fetched = httpx.get(url).raise_for_status().json()
    archive = httpx.get(f"{url}/versions/{vid}/data?format=bundle", follow_redirects=True)
    with zipfile.ZipFile(io.BytesIO(archive.raise_for_status().content)) as bundle:
        restore = json.loads(bundle.read("definition.json"))
    assert restore == {"id": sid, "definition": fetched["definition"]}
    assert not schema_errors(restore, "DatasetCreateRequest")
    fresh = world("T12")
    assert httpx.get(f"{base()}/{fresh}/v2/datasets/{sid}").status_code == 404
    restored = post_datasets(fresh, restore)
    assert restored.status_code == 201, restored.text
    assert restored.json()["id"] == sid
    assert restored.json()["definition"] == fetched["definition"]


def test_derived_definition_restores_only_with_its_own_id():
    name = world("T12")
    request = steps({"as": "top", "op": "rank", "input": "aid", "by": "value"})
    created = post_datasets(name, {"derive": request})
    assert created.status_code == 201, created.text
    dataset = created.json()
    definition = dataset["definition"]
    explicit = steps(
        {
            "as": "top",
            "op": "rank",
            "input": "aid",
            "by": "value",
            "order": "desc",
            "limit": 10,
            "period": "latest",
        }
    )
    assert definition == {"identity_version": 2, **explicit}
    assert post_datasets(name, {"derive": explicit}).json()["id"] == dataset["id"]
    assert not schema_errors(dataset, "Dataset")
    restored = post_datasets(
        world("T12"), {"id": dataset["id"], "definition": {"identity_version": 2, **request}}
    )
    assert restored.status_code == 201, restored.text
    assert restored.json()["id"] == dataset["id"]
    mismatch = post_datasets(name, {"id": T12_DATASET, "definition": definition})
    assert mismatch.status_code == 400 and mismatch.json()["code"] == "request_invalid"


def test_restored_unsupported_operation_never_builds_as_a_sum():
    from dfo_apis.stores.specs.v2 import IdentityRules, Taxonomy, prepare_definition

    taxonomy = Taxonomy(families=())
    rules = IdentityRules(baseline=taxonomy, working=taxonomy, aliases={})
    name = world("T12")
    request = steps(
        {"as": "diff", "op": "compare", "input": "aid", "of": "aid", "operation": "difference"}
    )
    sid, raw = prepare_definition({"identity_version": 2, **request}, rules=rules)
    restored = post_datasets(name, {"id": sid, "definition": json.loads(raw)})
    assert restored.status_code == 201, restored.text
    for body in ({}, {"priority": "background"}):
        build = httpx.post(
            f"{base()}/{name}/v2/datasets/{sid}/versions",
            json=body,
            headers={"Authorization": "Bearer trial-signed-in-user"},
        )
        assert build.status_code == 501 and build.json()["code"] == "mock_miss", build.text


def test_stored_identity_inputs_share_the_grammar():
    bad = steps(
        {"op": "aggregate", "as": "total", "input": "aid", "operation": "median", "by": "sector"}
    )
    assert schema_errors({"derive": bad}, "DatasetCreateRequest")
    for edit in (
        {"roles": {"age": ["Y15-24"]}},
        {"unit": {"currency": {"role": "provider"}, "prices": "current"}},
        {"facets": {"provenance": {"set": ["one", "two"]}}},
    ):
        assert not schema_errors({"base": T12_DATASET, "set": edit}, "DatasetCreateRequest")
    for edit in ({"facets": {"age": "Y15-24"}}, {"window": {"kind": "range"}}):
        assert schema_errors({"base": T12_DATASET, "set": edit}, "DatasetCreateRequest")


def test_stored_definition_vectors():
    schemas = SPEC["components"]["schemas"]
    for name, schema in gen_identity_schemas.components().items():
        assert schemas[name] == schema, name
    vectors = json.loads((HERE.parent / "identity-v2" / "vectors.json").read_text())
    for vector in vectors:
        definition = json.loads(vector["canonical"])
        assert schemas["Dataset"]["properties"]["definition"] == {
            "$ref": "#/components/schemas/StoredDefinitionV2"
        }
        assert not schema_errors(definition, "StoredDefinitionV2")
        restore = {"id": vector["id"], "definition": definition}
        assert not schema_errors(restore, "DatasetCreateRequest")
        response = post_datasets(world("T12"), restore)
        assert response.status_code == 201, response.text
        assert response.json()["id"] == vector["id"]
        assert response.json()["definition"] == definition
        if "steps" in definition:
            request = dict(definition)
            del request["identity_version"]
            assert not schema_errors({"derive": request}, "DatasetCreateRequest")
            assert schema_errors({"derive": definition}, "DatasetCreateRequest")
            assert schema_errors({**restore, "definition": request}, "DatasetCreateRequest")
        else:
            assert not schema_errors({"definition": definition}, "DatasetCreateRequest")


def test_the_generator_check_passes_on_the_committed_file():
    done = subprocess.run(
        [PY, str(HERE / "gen_tool_schemas.py"), "--check"], capture_output=True, text=True
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert "x-generated-by" in json.loads((HERE / "tool-schemas.json").read_text())


def test_the_generator_check_fails_on_a_changed_file():
    with tempfile.TemporaryDirectory() as folder:
        copy = Path(folder) / "tool-schemas.json"
        copy.write_text(
            (HERE / "tool-schemas.json").read_text().replace('"minimum": 1', '"minimum": 2', 1)
        )
        done = subprocess.run(
            [PY, str(HERE / "gen_tool_schemas.py"), "--check", "--out", str(copy)],
            capture_output=True,
            text=True,
        )
        assert done.returncode == 1, done.stdout


# ------------------------------------------------------------------ the answer page


def test_a_six_part_answer_page_is_cut_to_the_cap():
    """The six-part answer with alternatives of every relation in every part is over the cap
    before the cut. The cut keeps it within 6,000 characters, the first part keeps its
    alternatives, and a part whose alternatives were cut has `alternatives_truncated`."""
    name = world("R01")
    r = run("search", {"question": "six parts"}, name)
    full = next(
        h["body"] for h in http_log(name) if h["path"].endswith("/search/resolve") and "body" in h
    )
    assert all(p.get("alternatives") for p in full["parts"]), "a part has no alternatives"
    assert compact_size(dfo_tool.page_of(full)) > STRUCTURED_CHARS  # the cut has work to do
    assert len(r.structured["parts"]) == 6
    assert compact_size(r.structured) <= STRUCTURED_CHARS, compact_size(r.structured)
    assert len(r.text) <= 2000
    assert "open_axes" not in r.structured
    assert not schema_errors(r.structured, "McpAnswer"), schema_errors(r.structured, "McpAnswer")
    first = r.structured["parts"][0]
    relations = [a["relation"] for a in first["alternatives"]]
    assert {"measure", "related", "scope"} <= set(relations), relations
    singles = [x for x in relations if x != "scope"]
    assert len(singles) == len(set(singles)), relations
    for alt in first["alternatives"]:
        assert "about" not in alt and "rows" not in alt, alt
        if alt["relation"] == "scope":
            assert alt["active"] is True, alt
    assert all("detail" not in a for a in first.get("assumptions", [])), first
    cut = [p for p in r.structured["parts"][1:] if "alternatives" not in p]
    assert cut and all(p["alternatives_truncated"] is True for p in cut), r.structured["parts"]
    assert "a cap cut the list" in r.text, r.text


def test_a_part_with_every_relation_keeps_the_active_scope_option_of_each_axis():
    r = run("search", {"question": "one part with alternatives"}, world("R01"))
    part = r.structured["parts"][0]
    scopes = [a for a in part["alternatives"] if a["relation"] == "scope"]
    assert scopes and all(a["active"] for a in scopes), scopes
    assert len({a["axis"] for a in scopes}) == len(scopes)


def test_a_no_data_part_keeps_its_nearest_and_alternate():
    r = run("search", {"question": "no data part"}, world("R01"))
    part = r.structured["parts"][0]
    assert part["status"] == "no_data"
    relations = {a["relation"] for a in part["alternatives"]}
    assert {"nearest", "alternate"} <= relations, relations


# ------------------------------------------------------------------ permanent versions


def test_permanent_reaches_the_tool_output():
    r = run("get_data", {"dataset": R01["cited"]}, world("R01"))
    assert r.structured["retention"] == "permanent"
    assert "expires_at" not in r.structured
    assert "Permanent: " in r.text, r.text


def test_a_version_read_goes_to_route_10():
    name = world("R01")
    r = run("get_data", {"dataset": R01["cited"], "version": R01["cited_cv"]}, name)
    paths = [(c["method"], c["path"]) for c in r.api.calls]
    assert paths == [("GET", f"/v2/datasets/{R01['cited']}/versions/{R01['cited_cv']}")], paths
    assert r.structured["retention"] == "permanent"
    # Route 9 lists versions; version= is refused naming the parameter.
    listing = httpx.get(
        f"{base()}/{name}/v2/datasets/{R01['cited']}/versions",
        params={"version": R01["cited_cv"]},
    )
    assert listing.status_code == 400 and listing.json()["parameter"] == "version"


def test_score_reports_tool_conflict_after_get_and_the_next_call():
    name = world("T13")
    path = json.loads((HERE / "fixtures/T13.json").read_text())["golden_path"]
    records = validate_mock.run_path(base(), name, path)
    assert [h["method"] for h in records[2]["http"]] == ["GET"]
    score = score_run.main(name)
    assert score["problems_by_code"] == {"edit_conflict": 1}
    conflict = score["problems"][0]
    assert conflict["call"] == 3 and conflict["next_call"]["tool"] == "describe"
    assert conflict["action"] == records[2]["structuredContent"]["action"]
    assert records[-1]["structuredContent"]["revision"] == 3


def test_score_preserves_stop_for_missing_guide():
    name = world("T12")
    records = validate_mock.run_path(base(), name, [["get_skill", {"id": "dfo", "page": 999}]])
    assert not records[0]["http"]
    assert score_run.main(name)["problems"][0]["action"] == "stop"


def test_repeated_label_gets_an_independent_world():
    with tempfile.TemporaryDirectory() as output:
        command = [PY, str(HERE / "make_run.py"), "T13", "a1", "--output-dir"]
        folders = [
            Path(subprocess.check_output([*command, str(Path(output) / run)], text=True).strip())
            for run in ("first", "second")
        ]
        assert folders[0].name != folders[1].name
        for folder in folders:
            assert f"/w/{folder.name} " in (folder / "dfo").read_text()


def test_candidate_text_names_subject_and_a_working_followup():
    name = world("T11")
    r = run(
        "get_data",
        {"question": "Compare aid, debt service, remittances, FDI, tax and health in Kenya."},
        name,
    )
    assert len(r.text) <= 2000 and compact_size(r.structured) <= 6000
    for subject in ("Debt service", "Tax revenue"):
        question = f"{subject} for Kenya since 2010"
        assert f"List them with search {compact_question(question)}" in r.text, r.text
        listed = run("search", {"question": question}, name)
        candidates = listed.structured["parts"][0]["candidates"]
        assert len(candidates) == 5
        assert all(c["dataset"]["id"] in listed.text for c in candidates), listed.text
        missing = {
            "status": "candidates",
            "index": 0,
            "candidates": candidates,
            "candidates_total": 5,
        }
        assert schema_errors(missing, "PartCandidates")
        assert not schema_errors({**missing, "question": question}, "PartCandidates")


def compact_question(question):
    return json.dumps({"question": question}, separators=(",", ":"))


def test_rank_refuses_an_unknown_metric_and_honours_order():
    name = world("T12")
    rank = {"as": "r", "op": "rank", "input": "aid", "by": "zzz-not-a-column", "limit": 1}
    r = run("run_steps", steps(rank), name)
    assert r.structured["code"] == "request_invalid" and not r.api.calls
    assert post_datasets(name, {"derive": steps(rank)}).status_code == 400

    def best(order):
        result = run("run_steps", steps({**rank, "by": "value", "order": order}), name)
        return result.structured["series"][0]["latest"]["value"]

    assert best("desc") > best("asc")


def test_unavailable_derivations_do_not_crash_or_drop_missing_periods():
    name = world("T12")
    cases = [
        (
            {"op": "filter", "where": {"column": "value", "comparison": ">", "value": 1e15}},
            ("population_empty", None),
        ),
        (
            {"op": "growth", "period": {"from": 2013, "to": 2022}},
            ("derive_step_invalid", "growth_gap_year"),
        ),
        ({"op": "rank", "by": "value", "period": 2018}, ("population_empty", None)),
        ({"op": "rank", "by": "value", "period": {"last": 3}}, ("mock_miss", None)),
        ({"op": "aggregate", "by": "not-a-role"}, ("request_invalid", None)),
        (
            {"op": "aggregate", "by": "provider", "operation": "unknown"},
            ("request_invalid", None),
        ),
        ({"op": "aggregate", "by": "provider", "operation": "mean"}, ("mock_miss", None)),
        ({"op": "share", "of": "aid", "by": "wrong"}, ("request_invalid", None)),
    ]
    for step, expected in cases:
        r = run("run_steps", steps({"input": "aid", "as": "result", **step}), name)
        assert (r.structured["code"], r.structured.get("cause")) == expected, r.text
    r = run(
        "run_steps",
        steps({"input": "aid", "as": "result", "op": "aggregate", "by": "provider"}),
        name,
    )
    assert r.structured["series_total"] == 44


def test_issued_pages_and_rebuilds_are_bound_to_the_version():
    root = f"{base()}/{world('R01')}/v2/datasets"
    url = f"{root}/{R01['big']}/versions/{R01['big_cv']}"
    with httpx.Client() as client:
        for token in ("0", "1", "500", "1000", "junk"):
            assert client.get(url, params={"page_token": token}).status_code == 400
        token = client.get(url).json()["next_page_token"]
        assert len(client.get(url, params={"page_token": token}).json()["series"]) == 1
        for size in ("oops", "-1", "501", "0"):
            assert (
                client.get(url + "/data", params={"format": "json", "page_size": size}).status_code
                == 400
            )
        r = client.post(f"{root}/{R01['big']}/versions", json={"rebuild": R01["inline_old"]})
        assert r.status_code == 404
        # rebuild and priority go in the body; either in the query is refused naming it.
        for name, value in (("rebuild", R01["inline_old"]), ("priority", "background")):
            r = client.post(f"{root}/{R01['big']}/versions", params={name: value}, json={})
            assert r.status_code == 400 and r.json()["parameter"] == name, r.text


def test_plain_job_cannot_swallow_a_rebuild_comparison():
    name = world("R01")
    ds = R01["changed_dataset"]
    plain = run("get_data", {"dataset": ds}, name)
    rebuild = run("get_data", {"dataset": ds, "version": R01["changed_old"]}, name)
    assert plain.structured["id"] != rebuild.structured["id"]
    done = run("get_data", {"job": rebuild.structured["id"]}, name)
    assert done.structured["requested"] == R01["changed_old"]
    assert "cannot tell whether the figures changed" in done.text
    assert "requested" not in run("get_data", {"job": plain.structured["id"]}, name).structured


def test_optional_change_and_warning_survive_rendering():
    first = {"value": 10, "period": "2020"}
    last = {"value": 12, "period": "2022"}
    item = {
        "label": "Test",
        "unit": "USD",
        "change": 0.2,
        "first": first,
        "latest": last,
        "lowest": first,
        "highest": last,
    }
    text = " ".join(dfo_tool.series_lines([item] * 5))
    assert "None" not in text and "relative 0.2" in text
    warning = "Warning not_refreshed: figures may be stale"
    cut, _ = dfo_tool.fit(("a" * 200 + "\n") * 12 + warning)
    assert warning in cut and len(cut) <= 2000


def test_scorer_excludes_unexpected_errors_or_incomplete_logs():
    name = world("T01")
    folder = HERE / "runs" / name
    folder.mkdir(parents=True)
    response = {"method": "GET", "path": "/v2", "status": 500, "code": "internal_error"}
    (folder / "http.jsonl").write_text(json.dumps(response))
    result = score_run.main(name)
    assert not result["eligible"] and len(result["faults"]) >= 2
    record = {
        "tool": "describe",
        "arguments": {},
        "text": "error",
        "text_length": 5,
        "http": [response],
        "structuredContent": {"detail": "x" * 6001},
    }
    (folder / "tools.jsonl").write_text(json.dumps(record))
    result = score_run.main(name)
    assert not result["eligible"] and result["largest_structured"] > 6000
    assert any("internal_error" in f for f in result["faults"])
    response.update(status=200, code=None)
    record["structuredContent"] = {}
    (folder / "tools.jsonl").write_text(json.dumps(record))
    (folder / "http.jsonl").write_text(json.dumps(response))
    assert score_run.main(name)["eligible"]
    (folder / "http.jsonl").write_text(json.dumps({**response, "path": "/v2/other"}))
    assert not score_run.main(name)["eligible"]


def test_scorer_only_allows_the_scripted_pending_file_response():
    name = world("T10")
    folder = HERE / "runs" / name
    folder.mkdir(parents=True)
    fixture = json.loads((HERE / "fixtures/T10.json").read_text())
    (sid,) = fixture["datasets"]
    (vid,) = fixture["versions"]
    response = {
        "method": "GET",
        "path": f"/v2/datasets/{sid}/versions/{vid}/data",
        "query": "format=xlsx",
        "status": 503,
        "code": "service_unavailable",
        "body": {"cause": "file_pending"},
    }
    record = {
        "tool": "get_data",
        "arguments": {},
        "text": "wait",
        "text_length": 4,
        "http": [{**response, "path": response["path"] + "?format=xlsx"}],
        "structuredContent": {},
    }
    (folder / "tools.jsonl").write_text(json.dumps(record))
    (folder / "http.jsonl").write_text(json.dumps(response))
    assert score_run.main(name)["eligible"]
    (folder / "http.jsonl").write_text(json.dumps({**response, "query": "format=csv"}))
    assert not score_run.main(name)["eligible"]
    response["body"]["cause"] = "unexpected"
    (folder / "http.jsonl").write_text(json.dumps(response))
    assert not score_run.main(name)["eligible"]


# ------------------------------------------------------------------ answer examples


def test_answer_examples_are_valid_answers():
    examples = SPEC["components"]["examples"]
    assert set(examples) == {
        "AnswerDefiniteWithAlternatives",
        "AnswerMixed",
        "AnswerDeclined",
        "AnswerCandidates",
    }
    for name, example in examples.items():
        assert schema_errors(example["value"], "Answer") == [], name


def test_a_warning_that_names_members_carries_them():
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


def test_an_overlap_names_its_members_or_carries_no_params():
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


def test_an_amounts_overlap_names_its_series_or_carries_no_params():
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


def test_mixed_measures_name_each_measure_and_count_their_spans():
    bare = {"code": "measures_mixed", "severity": "warn"}
    measures = [{"label": "net disbursements", "to": 2017}, {"label": "grants", "from": 2018}]
    spans = {"spans": [{"from": 2017, "to": 2018}], "count": 1}
    assert schema_errors({**bare, "params": {"measures": measures}}, "Warning") == []
    assert schema_errors({**bare, "params": {"measures": measures, **spans}}, "Warning") == []
    assert schema_errors(bare, "Warning")
    for wrong in (spans, {"measures": measures[:1]}, {"measures": measures, "count": 1}):
        assert schema_errors({**bare, "params": wrong}, "Warning"), wrong


def test_a_currency_not_yet_shared_names_each_place_and_its_last_year_before_it():
    bare = {"code": "currency_not_yet_shared", "severity": "degraded"}
    greece = {"id": "country/GRC", "label": "Greece", "until": 2000}
    assert schema_errors({**bare, "params": {"places": [greece]}}, "Warning") == []
    assert schema_errors(bare, "Warning")
    for wrong in ({}, {"places": []}, {"places": [{**greece, "until": "2000"}]}):
        assert schema_errors({**bare, "params": wrong}, "Warning"), wrong


def test_a_unit_per_series_warning_counts_the_variables_past_the_twentieth():
    members = [{"id": f"dc/{i}", "label": f"Variable {i}"} for i in range(21)]
    warning = {"code": "unit_per_series", "severity": "info"}
    named = {"members": members[:20]}
    assert schema_errors({**warning, "params": named}, "Warning") == []
    assert schema_errors({**warning, "params": {**named, "total": 21}}, "Warning") == []
    assert schema_errors({**warning, "params": {**named, "total": 20}}, "Warning")
    assert schema_errors({**warning, "params": {"members": members}}, "Warning")


def test_an_unsettled_currency_states_its_cause():
    bare = {"code": "exchange_rate_currency_unsettled", "severity": "warn"}
    assert schema_errors(bare, "Warning")
    assert schema_errors({**bare, "params": {"words": "rupee"}}, "Warning")
    assert schema_errors({**bare, "params": {"cause": "unread"}}, "Warning") == []


def test_a_refusal_states_its_elected_count_as_a_param():
    refusal = {"code": "no_observations", "action": "fix", "detail": "DFO elected 3 readings."}
    assert schema_errors({**refusal, "params": {"elected_count": 3}}, "Refusal") == []
    assert schema_errors({**refusal, "params": {"elected_count": "3"}}, "Refusal")
    problem = {
        "type": "https://developmentfinance.org/codes/not_found",
        "status": 404,
        "code": "not_found",
        "action": "stop",
        "params": {},
    }
    assert schema_errors(problem, "Problem") == []


def test_an_expansion_assumption_names_the_children():
    edit = {"base": "spec_" + "0" * 32, "clear": ["roles.recipient"]}
    bare = {"code": "expanded_to_children", "edit": edit}
    assert schema_errors(bare, "Assumption")
    named = {**bare, "value": [{"id": "country/KEN", "label": "Kenya"}]}
    assert schema_errors(named, "Assumption") == []


if __name__ == "__main__":
    failed = 0
    for fn_name, fn in list(globals().items()):
        if not fn_name.startswith("test_"):
            continue
        try:
            fn()
            print(f"ok   {fn_name}")
        except Exception as e:  # report every failing test, as pytest would
            failed += 1
            print(f"FAIL {fn_name}: {type(e).__name__}: {str(e)[:300]}")
    sys.exit(1 if failed else 0)
