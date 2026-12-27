"""Score native answer disposition without assuming the retired Search wire."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from dfo_apis.stores.specs.definition import engine_definition, public_definition
from dfo_apis.stores.specs.runtime import enabled_rules
from dfo_apis.stores.specs.v2 import canonical_projection
from dfo_data_tools.indexes.code_index.model.shared import get_index
from search.eval.cases import Family, load_cases, validate_case
from search.eval.checks import CHECKS, PART_CHECKS, ScoreContext, Verdict, WireSchema
from search.eval.checks.base import PartView
from tests.eval.checks.conftest import make_case


def context():
    schema = {
        "type": "object",
        "properties": {
            "status": {"type": "string"},
            "guides": {"type": "array", "items": {"type": "string"}},
            "route": {"type": "object", "properties": {"mode": {"type": "string"}}},
            "parts": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "status": {"type": "string"},
                        "guides": {"type": "array", "items": {"type": "string"}},
                        "steps": {"type": "array", "items": {"type": "object"}},
                        "dataset": {"type": "object"},
                        "candidates": {"type": "array", "items": {"type": "object"}},
                        "alternatives": {"type": "array", "items": {"type": "object"}},
                        "names": {
                            "type": "array",
                            "items": {"type": "object", "properties": {"node": {"type": "string"}}},
                        },
                        "tokens": {
                            "type": "array",
                            "items": {"type": "object", "properties": {"node": {"type": "string"}}},
                        },
                    },
                },
            },
        },
    }
    return ScoreContext(schema=WireSchema(response=schema), api_version=2)


def test_native_definite_disposition_and_parts():
    case = make_case({"definite": {}})
    answer = {"status": "definite", "parts": [{"status": "definite"}]}
    assert CHECKS["disposition"](case, answer, context()).verdict == Verdict.PASS


def test_native_disposition_does_not_accept_a_different_status():
    case = make_case({"definite": {}})
    answer = {"status": "no_data", "parts": [{"status": "no_data"}]}
    assert CHECKS["disposition"](case, answer, context()).verdict == Verdict.FAIL


def test_native_structural_validation_uses_the_strict_answer_contract():
    case = make_case({"definite": {}})
    answer = {
        "release": "a" * 64,
        "question": "test",
        "status": "mixed",
        "parts": [],
        "as_of": "2026-01-01",
    }
    assert CHECKS["structural"](case, answer, context()).verdict == Verdict.PASS
    answer["unknown_member"] = True
    assert CHECKS["structural"](case, answer, context()).verdict == Verdict.FAIL


def test_native_structural_validation_uses_the_strict_problem_contract():
    case = make_case({"definite": {}})
    problem = {"type": "about:blank", "status": 404, "code": "dataset_unknown", "action": "stop"}
    assert CHECKS["structural"](case, problem, context()).verdict == Verdict.PASS
    problem["unknown_member"] = True
    assert CHECKS["structural"](case, problem, context()).verdict == Verdict.FAIL


def test_native_groundedness_checks_public_refs_and_complete_members():
    case = make_case({"definite": {}})
    answer = {
        "status": "definite",
        "parts": [
            {
                "status": "definite",
                "dataset": {"id": "spec_test"},
                "names": [{"node": "country/KEN"}],
            }
        ],
    }
    definition = {
        "shape": {"measure": "amount", "slots": {"sector": "health"}},
        "roles": {"place": ["country/KEN"]},
    }
    calls = []
    graph = SimpleNamespace(exists_batch=lambda ids: calls.append(set(ids)) or set(ids))
    ctx = ScoreContext(
        schema=context().schema,
        api_version=2,
        graph=graph,
        datasets=lambda _: {"kind": "base", "definition": definition},
        members=lambda _id, _definition: ["statvar/test"],
    )
    assert CHECKS["groundedness"](case, answer, ctx).verdict == Verdict.PASS
    assert calls == [{"amount", "health", "country/KEN", "statvar/test"}]
    ctx = ScoreContext(
        schema=context().schema,
        api_version=2,
        graph=SimpleNamespace(exists_batch=lambda ids: set(ids) - {"health"}),
        datasets=ctx.datasets,
        members=ctx.members,
    )
    assert CHECKS["groundedness"](case, answer, ctx).verdict == Verdict.FAIL


def test_native_groundedness_accepts_only_declared_provenance_without_graph_node():
    case = make_case({"definite": {}})
    answer = {
        "status": "definite",
        "parts": [
            {
                "status": "definite",
                "dataset": {"id": "spec_test"},
                "names": [{"node": "provenance/ONEDAC2aBilateral"}],
            }
        ],
    }
    ctx = ScoreContext(
        schema=context().schema,
        api_version=2,
        graph=SimpleNamespace(
            exists_batch=lambda ids: (
                set(ids) - {"provenance/ONEDAC2aBilateral", "provenance/Fabricated"}
            )
        ),
        datasets=lambda _: {"kind": "base", "definition": {"shape": {"variable": "statvar/test"}}},
        members=lambda _id, _definition: ["statvar/test"],
    )
    assert CHECKS["groundedness"](case, answer, ctx).verdict == Verdict.PASS
    answer["parts"][0]["names"][0]["node"] = "provenance/Fabricated"
    assert CHECKS["groundedness"](case, answer, ctx).verdict == Verdict.FAIL


def test_native_groundedness_checks_alternative_existence_without_reading_hidden_members():
    import httpx

    from search.eval.v2_datasets import DatasetUnknown

    case = make_case({"definite": {}})
    answer = {
        "status": "definite",
        "parts": [
            {
                "status": "definite",
                "dataset": {"id": "spec_primary"},
                "alternatives": [
                    {"relation": "measure", "label": "Other", "dataset": {"id": "spec_other"}}
                ],
            }
        ],
    }
    member_calls = []
    missing = False

    def datasets(dataset_id):
        if dataset_id == "spec_other" and missing:
            request = httpx.Request("GET", "http://test/v2/datasets/spec_other")
            response = httpx.Response(404, request=request)
            raise DatasetUnknown("unknown", request=request, response=response)
        return {
            "id": dataset_id,
            "kind": "base",
            "definition": {"shape": {"variable": "statvar/test"}},
        }

    ctx = ScoreContext(
        schema=context().schema,
        api_version=2,
        graph=SimpleNamespace(exists_batch=lambda ids: set(ids)),
        datasets=datasets,
        members=lambda dataset_id, _definition: member_calls.append(dataset_id) or ["statvar/test"],
    )
    assert CHECKS["groundedness"](case, answer, ctx).verdict == Verdict.PASS
    assert member_calls == ["spec_primary"]
    alternative = answer["parts"][0]["alternatives"][0]
    alternative["members"] = {"count": 1, "items": [{"id": "statvar/missing", "label": "Missing"}]}
    assert CHECKS["groundedness"](case, answer, ctx).verdict == Verdict.FAIL
    alternative["members"]["items"][0]["id"] = "statvar/test"
    assert CHECKS["groundedness"](case, answer, ctx).verdict == Verdict.PASS
    alternative["members"]["served"] = 2
    assert CHECKS["groundedness"](case, answer, ctx).verdict == Verdict.FAIL
    alternative["members"]["served"] = 1
    missing = True
    assert CHECKS["groundedness"](case, answer, ctx).verdict == Verdict.FAIL


def test_native_no_data_without_member_claim_does_not_expand_hidden_members():
    case = make_case({"no_data": {}})
    body = {
        "status": "no_data",
        "dataset": {"id": "spec_test"},
        "members": {"count": 0, "exact": False},
        "names": [{"node": "visible/node"}],
    }
    answer = {"status": "no_data", "parts": [body]}
    calls = []
    ctx = ScoreContext(
        schema=context().schema,
        api_version=2,
        graph=SimpleNamespace(exists_batch=lambda ids: set(ids)),
        datasets=lambda _: {"kind": "base", "definition": {"shape": {"variable": "statvar/test"}}},
        members=lambda _id, _definition: calls.append("members") or ["statvar/test"],
    )
    assert CHECKS["groundedness"](case, answer, ctx).verdict == Verdict.PASS
    assert calls == []
    body["members"]["served"] = 1
    assert CHECKS["groundedness"](case, answer, ctx).verdict == Verdict.PASS
    assert calls == ["members"]
    calls.clear()
    del body["members"]["served"]
    body["members"]["exact"] = True
    assert CHECKS["groundedness"](case, answer, ctx).verdict == Verdict.PASS
    assert calls == ["members"]
    calls.clear()
    body["members"]["exact"] = False
    body["members"]["items"] = [{"id": "statvar/test", "label": "Test"}]
    assert CHECKS["groundedness"](case, answer, ctx).verdict == Verdict.PASS
    assert calls == ["members"]
    calls.clear()
    del body["members"]["items"]
    body["status"] = "definite"
    assert CHECKS["groundedness"](case, answer, ctx).verdict == Verdict.PASS
    assert calls == ["members"]


def test_native_catalogue_scope_uses_only_the_documented_next_read():
    case = make_case({"kind": ["catalogue"], "scope_place": "country/MWI"})
    answer = {
        "status": "declined",
        "parts": [],
        "refusal": {
            "code": "catalogue_question",
            "action": "fix",
            "next": [
                {
                    "method": "GET",
                    "href": "/v2/graph/node/members?id=country%2FMWI&relation=variable",
                }
            ],
        },
    }
    ctx = context()
    assert CHECKS["disposition"](case, answer, ctx).verdict == Verdict.PASS
    answer["refusal"]["next"][0]["href"] = (
        "/v2/graph/node/members?id=country%2FSEN&relation=variable"
    )
    assert CHECKS["disposition"](case, answer, ctx).verdict == Verdict.FAIL
    answer["refusal"]["next"][0]["href"] = (
        "https://bad.invalid/v2/graph/node/members?id=country%2FMWI&relation=variable"
    )
    assert CHECKS["disposition"](case, answer, ctx).verdict == Verdict.UNVERIFIABLE
    case = make_case({"kind": ["catalogue"], "scope_place": None})
    answer["refusal"]["next"][0]["href"] = "/v2/graph/node?kind=source"
    assert CHECKS["disposition"](case, answer, ctx).verdict == Verdict.PASS
    answer["refusal"]["next"] = []
    assert CHECKS["disposition"](case, answer, ctx).verdict == Verdict.UNVERIFIABLE


def test_native_groundedness_leaves_incomplete_candidates_unverifiable():
    case = make_case({"definite": {}})
    answer = {
        "status": "candidates",
        "parts": [
            {
                "status": "candidates",
                "candidates_total": 2,
                "candidates": [{"dataset": {"id": "spec_test"}}],
            }
        ],
    }
    ctx = ScoreContext(
        schema=context().schema,
        api_version=2,
        graph=SimpleNamespace(exists_batch=lambda ids: set(ids)),
        datasets=lambda _: {"kind": "base", "definition": {"shape": {"variable": "statvar/test"}}},
        members=lambda _id, _definition: ["statvar/test"],
    )
    assert CHECKS["groundedness"](case, answer, ctx).verdict == Verdict.UNVERIFIABLE


def test_native_groundedness_does_not_call_an_unresolved_registry_group_false():
    case = make_case({"definite": {}})
    answer = {
        "status": "definite",
        "parts": [
            {
                "status": "definite",
                "dataset": {"id": "spec_test"},
                "names": [{"node": "groups/example"}],
            }
        ],
    }
    ctx = ScoreContext(
        schema=context().schema,
        api_version=2,
        graph=SimpleNamespace(exists_batch=lambda ids: set(ids) - {"groups/example"}),
        datasets=lambda _: {"kind": "base", "definition": {"shape": {"variable": "statvar/test"}}},
        members=lambda _id, _definition: ["statvar/test"],
    )
    assert CHECKS["groundedness"](case, answer, ctx).verdict == Verdict.UNVERIFIABLE


def test_native_groundedness_accepts_group_declared_by_membership_policy():
    case = make_case({"definite": {}})
    answer = {
        "status": "definite",
        "parts": [
            {
                "status": "definite",
                "dataset": {"id": "spec_test"},
                "names": [{"node": "groups/OECD.DAC"}],
            }
        ],
    }
    ctx = ScoreContext(
        schema=context().schema,
        api_version=2,
        graph=SimpleNamespace(exists_batch=lambda ids: set(ids) - {"groups/OECD.DAC"}),
        datasets=lambda _: {"kind": "base", "definition": {"shape": {"variable": "statvar/test"}}},
        members=lambda _id, _definition: ["statvar/test"],
    )
    assert CHECKS["groundedness"](case, answer, ctx).verdict == Verdict.PASS


def test_native_groundedness_requires_complete_membership():
    case = make_case({"definite": {}})
    answer = {
        "status": "definite",
        "parts": [{"status": "definite", "dataset": {"id": "spec_test"}}],
    }
    ctx = ScoreContext(
        schema=context().schema,
        api_version=2,
        graph=SimpleNamespace(exists_batch=lambda ids: set(ids)),
        datasets=lambda _: {"kind": "base", "definition": {"shape": {"variable": "statvar/test"}}},
    )
    assert CHECKS["groundedness"](case, answer, ctx).verdict == Verdict.UNVERIFIABLE


def test_native_groundedness_marks_a_broken_graph_read_as_infrastructure():
    from dfo_apis.search.runtime.errors import GraphInfraError

    case = make_case({"definite": {}})
    answer = {
        "status": "definite",
        "parts": [{"status": "definite", "dataset": {"id": "spec_test"}}],
    }

    def broken(_ids):
        raise GraphInfraError("recording missing")

    ctx = ScoreContext(
        schema=context().schema,
        api_version=2,
        graph=SimpleNamespace(exists_batch=broken),
        datasets=lambda _: {"kind": "base", "definition": {"shape": {"variable": "statvar/test"}}},
        members=lambda _id, _definition: ["statvar/test"],
    )
    result = CHECKS["groundedness"](case, answer, ctx)
    assert result.verdict == Verdict.UNVERIFIABLE and result.infra


def test_native_groundedness_marks_a_failed_membership_read_as_infrastructure():
    import httpx

    case = make_case({"definite": {}})
    answer = {
        "status": "definite",
        "parts": [{"status": "definite", "dataset": {"id": "spec_test"}}],
    }

    def broken(_id, _definition):
        request = httpx.Request("GET", "http://testserver/members")
        raise httpx.HTTPStatusError(
            "unavailable", request=request, response=httpx.Response(503, request=request)
        )

    ctx = ScoreContext(
        schema=context().schema,
        api_version=2,
        graph=SimpleNamespace(exists_batch=lambda ids: set(ids)),
        datasets=lambda _: {"kind": "base", "definition": {"shape": {"variable": "statvar/test"}}},
        members=broken,
    )
    result = CHECKS["groundedness"](case, answer, ctx)
    assert result.verdict == Verdict.UNVERIFIABLE and result.infra


@pytest.mark.parametrize(
    ("code", "verdict"),
    [
        ("member_not_resolvable", Verdict.FAIL),
        ("derived_membership_requires_version", Verdict.UNVERIFIABLE),
    ],
)
def test_native_groundedness_distinguishes_an_unsupported_membership(code, verdict):
    from search.eval.checks.base import MembersRefused

    case = make_case({"definite": {}})
    answer = {
        "status": "definite",
        "parts": [{"status": "definite", "dataset": {"id": "spec_test"}}],
    }

    def unsupported(_id, _definition):
        raise MembersRefused(code=code, detail="unsupported")

    ctx = ScoreContext(
        schema=context().schema,
        api_version=2,
        graph=SimpleNamespace(exists_batch=lambda ids: set(ids)),
        datasets=lambda _: {"kind": "base", "definition": {"shape": {"variable": "statvar/test"}}},
        members=unsupported,
    )
    result = CHECKS["groundedness"](case, answer, ctx)
    assert result.verdict == verdict and not result.infra


def test_native_groundedness_bounds_reads_before_requesting_them():
    case = make_case({"definite": {}})
    answer = {
        "status": "definite",
        "parts": [
            {
                "status": "definite",
                "dataset": {"id": "spec_test"},
                "names": [{"node": f"node/{i}"} for i in range(4097)],
            }
        ],
    }
    calls = []
    ctx = ScoreContext(
        schema=context().schema,
        api_version=2,
        graph=SimpleNamespace(exists_batch=lambda ids: calls.append("graph") or set(ids)),
        datasets=lambda _: (
            calls.append("dataset")
            or {"kind": "base", "definition": {"shape": {"variable": "statvar/test"}}}
        ),
        members=lambda _id, _definition: ["statvar/test"],
    )
    assert CHECKS["groundedness"](case, answer, ctx).verdict == Verdict.UNVERIFIABLE
    assert calls == []
    answer["parts"][0] = {
        "status": "candidates",
        "candidates_total": 65,
        "candidates": [{"dataset": {"id": f"spec_{i}"}} for i in range(65)],
    }
    assert CHECKS["groundedness"](case, answer, ctx).verdict == Verdict.UNVERIFIABLE
    assert calls == []
    answer["parts"][0] = {"status": "definite", "dataset": {"id": "spec_test"}}
    ctx = ScoreContext(
        schema=context().schema,
        api_version=2,
        graph=SimpleNamespace(exists_batch=lambda ids: calls.append("graph") or set(ids)),
        datasets=lambda _: {"kind": "base", "definition": {"shape": {"variable": "statvar/test"}}},
        members=lambda _id, _definition: [f"statvar/{i}" for i in range(4097)],
    )
    assert CHECKS["groundedness"](case, answer, ctx).verdict == Verdict.UNVERIFIABLE
    assert calls == []


def test_native_groundedness_checks_large_sets_in_bounded_batches():
    case = make_case({"definite": {}})
    answer = {
        "status": "definite",
        "parts": [{"status": "definite", "dataset": {"id": "spec_test"}}],
    }
    seen = []

    def graph(ids):
        seen.append(ids)
        return set(ids) - {"statvar/256"}

    ctx = ScoreContext(
        schema=context().schema,
        api_version=2,
        graph=SimpleNamespace(exists_batch=graph),
        datasets=lambda _: {"kind": "base", "definition": {"shape": {"variable": "statvar/0"}}},
        members=lambda _id, _def: [f"statvar/{i}" for i in range(300)],
    )
    result = CHECKS["groundedness"](case, answer, ctx)
    assert result.verdict == Verdict.FAIL
    assert sum(map(len, seen)) == 300 and all(len(batch) <= 256 for batch in seen)
    assert any("statvar/256" in batch for batch in seen)


def test_native_echoed_operations_include_target_period():
    case = make_case(
        {"definite": {"operations": [{"verb": "rank", "over": "place", "target_year": 2020}]}}
    )
    part = PartView(
        index=0,
        status="definite",
        body={"status": "definite", "steps": [{"verb": "rank", "over": "place", "period": 2020}]},
    )
    response = {"status": "definite", "parts": [part.body]}
    check = PART_CHECKS["operations"]
    assert check(case.expect.definite, part, response, context()).verdict == Verdict.PASS
    part.body["steps"][0]["period"] = 2021
    assert check(case.expect.definite, part, response, context()).verdict == Verdict.FAIL
    part.body["steps"] = []
    ctx = replace(
        context(), datasets=lambda _: {"kind": "base", "definition": {"open_roles": ["provider"]}}
    )
    part.body["dataset"] = {"id": "spec_test"}
    assert check(case.expect.definite, part, response, ctx).verdict == Verdict.FAIL
    # Naming each member of a group lists the axis, as an open role does.
    part.body["names"] = [{"kind": "place", "node": "country/KEN", "member_of": "africa"}]
    listed = {"kind": "base", "definition": {"roles": {"place": ["country/KEN"]}}}
    ctx = replace(ctx, datasets=lambda _: listed)
    assert check(case.expect.definite, part, response, ctx).verdict == Verdict.PASS


def test_native_open_roles_read_each_public_definition():
    case = make_case({"definite": {"open_roles": ["origin"]}})
    part = PartView(
        index=0, status="definite", body={"status": "definite", "dataset": {"id": "spec_test"}}
    )
    response = {"status": "definite", "parts": [part.body]}
    ctx = ScoreContext(
        schema=context().schema,
        api_version=2,
        datasets=lambda _: {"kind": "base", "definition": {"open_roles": ["provider"]}},
    )
    check = PART_CHECKS["operations"]
    assert check(case.expect.definite, part, response, ctx).verdict == Verdict.PASS
    ctx = ScoreContext(
        schema=context().schema,
        api_version=2,
        datasets=lambda _: {"kind": "base", "definition": {"open_roles": ["recipient"]}},
    )
    assert check(case.expect.definite, part, response, ctx).verdict == Verdict.FAIL


def test_native_automatic_studio_route_meets_an_unspoken_explanation():
    case = make_case({"definite": {"operations": [{"verb": "explain"}]}})
    part = PartView(index=0, status="definite", body={"status": "definite"})
    response = {"status": "definite", "parts": [part.body], "route": {"mode": "auto"}}
    assert (
        PART_CHECKS["operations"](case.expect.definite, part, response, context()).verdict
        == Verdict.PASS
    )
    response["route"]["mode"] = "offer"
    assert (
        PART_CHECKS["operations"](case.expect.definite, part, response, context()).verdict
        == Verdict.FAIL
    )


def test_native_growth_offer_requires_a_multi_year_definition():
    case = make_case({"definite": {"operations": [{"verb": "growth"}]}})
    part = PartView(
        index=0, status="definite", body={"status": "definite", "dataset": {"id": "spec_test"}}
    )
    response = {"status": "definite", "parts": [part.body], "route": {"mode": "offer"}}
    ctx = ScoreContext(
        schema=context().schema,
        api_version=2,
        datasets=lambda _: {
            "kind": "base",
            "definition": {"window": {"kind": "range", "from": 2000, "to": 2020}},
        },
    )
    assert (
        PART_CHECKS["operations"](case.expect.definite, part, response, ctx).verdict == Verdict.PASS
    )
    ctx = ScoreContext(
        schema=context().schema,
        api_version=2,
        datasets=lambda _: {"kind": "base", "definition": {"window": {"kind": "latest"}}},
    )
    assert (
        PART_CHECKS["operations"](case.expect.definite, part, response, ctx).verdict == Verdict.FAIL
    )


def test_native_parsed_entry_needs_evidence_that_parser_was_not_called():
    case = make_case({"definite": {}}, door="parsed")
    response = {"status": "definite", "parts": [{"status": "definite"}]}
    # No observer, as against a deployed app: the run cannot ask the question.
    assert CHECKS["entry_path"](case, response, context()).verdict == Verdict.NA
    observed = replace(context(), parser_observer="http://127.0.0.1:1")
    assert CHECKS["entry_path"](case, response, observed).verdict == Verdict.UNVERIFIABLE
    ctx = replace(observed, parser_calls=0)
    assert CHECKS["entry_path"](case, response, ctx).verdict == Verdict.PASS
    ctx = replace(observed, parser_calls=1)
    assert CHECKS["entry_path"](case, response, ctx).verdict == Verdict.FAIL


def test_native_raw_entry_requires_a_parser_read():
    case = make_case({"definite": {}})
    response = {"status": "definite", "parts": [{"status": "definite"}]}
    observed = replace(context(), parser_observer="http://127.0.0.1:1")
    assert CHECKS["entry_path"](case, response, observed).verdict == Verdict.UNVERIFIABLE
    ctx = replace(observed, parser_calls=1)
    assert CHECKS["entry_path"](case, response, ctx).verdict == Verdict.PASS
    ctx = replace(ctx, parser_calls=0)
    assert CHECKS["entry_path"](case, response, ctx).verdict == Verdict.FAIL


def test_native_schema_follows_openapi_references_and_combined_properties():
    schema = WireSchema.from_openapi(
        {
            "components": {
                "schemas": {
                    "Answer": {
                        "properties": {"status": {"type": "string"}},
                        "allOf": [{"$ref": "#/components/schemas/Extra"}],
                    },
                    "Extra": {
                        "properties": {
                            "parts": {
                                "type": "array",
                                "items": {"$ref": "#/components/schemas/Part"},
                            }
                        }
                    },
                    "Part": {"properties": {"status": {"type": "string"}}},
                }
            }
        }
    )
    assert schema.has("status")
    assert schema.has("parts[].status")
    assert not schema.has("parts[].spec")


def test_native_guide_checks_require_complete_index_and_match_public_guides():
    case = make_case({"definite": {"skills": {"present": False}}})
    part = PartView(index=0, body={"status": "definite"}, status="definite")
    check = PART_CHECKS["skills"]
    response = {"status": "definite", "parts": [part.body]}
    unproven = replace(context(), guide_index_complete=False)
    assert check(case.expect.definite, part, response, unproven).verdict == Verdict.UNVERIFIABLE
    assert check(case.expect.definite, part, response, context()).verdict == Verdict.NA
    ctx = ScoreContext(schema=context().schema, api_version=2, guide_index_complete=True)
    assert check(case.expect.definite, part, response, ctx).verdict == Verdict.PASS
    found = PartView(index=0, body={"status": "definite", "guides": ["oda"]}, status="definite")
    answer = {**response, "guides": ["oda"]}
    assert check(case.expect.definite, found, answer, context()).verdict == Verdict.FAIL
    assert (
        check(case.expect.definite, found, {**response, "guides": ["oda"]}, ctx).verdict
        == Verdict.FAIL
    )


def test_native_guide_positive_requires_expected_id_and_answer_membership():
    case = make_case({"definite": {"skills": {"present": True, "ids": ["oda"]}}})
    part = PartView(index=0, body={"status": "definite", "guides": ["oda"]}, status="definite")
    response = {"status": "definite", "parts": [part.body], "guides": ["oda"]}
    ctx = ScoreContext(schema=context().schema, api_version=2, guide_index_complete=True)
    check = PART_CHECKS["skills"]
    assert check(case.expect.definite, part, response, ctx).verdict == Verdict.PASS
    assert check(case.expect.definite, part, response, context()).verdict == Verdict.PASS
    part.body["guides"] = ["other"]
    assert check(case.expect.definite, part, response, ctx).verdict == Verdict.FAIL
    assert check(case.expect.definite, part, response, context()).verdict == Verdict.NA
    part.body["guides"] = ["oda"]
    assert (
        check(case.expect.definite, part, {**response, "guides": []}, ctx).verdict == Verdict.FAIL
    )


def test_native_assumptions_and_root_warnings_use_public_fields():
    contract = json.loads(Path("src/dfo_apis/v2/openapi.json").read_text())
    ctx = ScoreContext(schema=WireSchema.from_openapi(contract), api_version=2)
    case = make_case(
        {
            "definite": {
                "assumptions": [{"kind": "open_role", "text": "every provider"}],
                "warnings": ["slot_defaulted"],
            }
        }
    )
    body = {
        "status": "definite",
        "assumptions": [{"code": "open_role", "detail": "every provider"}],
    }
    part = PartView(index=0, body=body, status="definite")
    response = {
        "status": "definite",
        "parts": [body],
        "warnings": [{"code": "slot_defaulted", "severity": "warn"}],
    }
    assert (
        PART_CHECKS["assumptions"](case.expect.definite, part, response, ctx).verdict
        == Verdict.PASS
    )
    assert (
        PART_CHECKS["warnings"](case.expect.definite, part, response, ctx).verdict == Verdict.PASS
    )
    assert (
        PART_CHECKS["warnings"](
            case.expect.definite, part, {**response, "warnings": []}, ctx
        ).verdict
        == Verdict.FAIL
    )


def test_native_measure_reads_the_published_dataset_and_exact_members():
    contract = json.loads(Path("src/dfo_apis/v2/openapi.json").read_text())
    case = make_case(
        {
            "definite": {
                "measure": {
                    "shape": {"population_type": "Person", "measured_property": "count"},
                    "stat_vars": ["Count_Person"],
                }
            }
        }
    )
    body = {"status": "definite", "dataset": {"id": "spec_1", "href": "/v2/datasets/spec_1"}}
    part = PartView(index=0, body=body, status="definite")
    dataset = {
        "id": "spec_1",
        "kind": "base",
        "definition": {
            "identity_version": 2,
            "shape": {"population_type": "Person", "measure": "count"},
        },
    }
    ctx = ScoreContext(
        schema=WireSchema.from_openapi(contract),
        api_version=2,
        datasets=lambda _: dataset,
        members=lambda _id, _def: ["Count_Person"],
    )
    assert PART_CHECKS["measure"](case.expect.definite, part, {}, ctx).verdict == Verdict.PASS
    ctx = ScoreContext(
        schema=ctx.schema,
        api_version=2,
        datasets=lambda _: dataset,
        members=lambda _id, _def: ["Count_Other"],
    )
    assert PART_CHECKS["measure"](case.expect.definite, part, {}, ctx).verdict == Verdict.FAIL


def test_native_measure_keeps_refused_membership_unverifiable_but_preserves_shape_failure():
    from search.eval.checks.base import MembersRefused

    contract = json.loads(Path("src/dfo_apis/v2/openapi.json").read_text())
    case = make_case(
        {
            "definite": {
                "measure": {"shape": {"population_type": "Person"}, "stat_vars": ["Count_Person"]}
            }
        }
    )
    part = PartView(
        index=0, body={"status": "definite", "dataset": {"id": "spec_1"}}, status="definite"
    )
    dataset = {"kind": "base", "definition": {"shape": {"population_type": "Person"}}}

    def refused(_id, _definition):
        raise MembersRefused(code=code, detail="unsupported")

    ctx = ScoreContext(
        schema=WireSchema.from_openapi(contract),
        api_version=2,
        datasets=lambda _: dataset,
        members=refused,
    )
    code = "member_not_resolvable"
    assert PART_CHECKS["measure"](case.expect.definite, part, {}, ctx).verdict == Verdict.FAIL
    code = "derived_membership_requires_version"
    result = PART_CHECKS["measure"](case.expect.definite, part, {}, ctx)
    assert result.verdict == Verdict.UNVERIFIABLE and not result.infra
    dataset["definition"]["shape"]["population_type"] = "Country"
    assert PART_CHECKS["measure"](case.expect.definite, part, {}, ctx).verdict == Verdict.FAIL


def test_native_measure_does_not_infer_pinned_shape_or_truncated_candidates():
    contract = json.loads(Path("src/dfo_apis/v2/openapi.json").read_text())
    case = make_case({"candidates": {"measure": {"shape": {"population_type": "Person"}}}})
    body = {
        "status": "candidates",
        "candidates_total": 2,
        "candidates": [{"dataset": {"id": "spec_1", "href": "/v2/datasets/spec_1"}}],
    }
    part = PartView(index=0, body=body, status="candidates")
    pinned = {
        "id": "spec_1",
        "kind": "base",
        "definition": {"identity_version": 2, "shape": {"variable": "Count_Person"}},
    }
    ctx = ScoreContext(
        schema=WireSchema.from_openapi(contract), api_version=2, datasets=lambda _: pinned
    )
    assert (
        PART_CHECKS["measure"](case.expect.candidates, part, {}, ctx).verdict
        == Verdict.UNVERIFIABLE
    )
    body["candidates_total"] = 1
    assert (
        PART_CHECKS["measure"](case.expect.candidates, part, {}, ctx).verdict
        == Verdict.UNVERIFIABLE
    )


def test_native_entities_score_exact_roles_from_the_public_definition():
    contract = json.loads(Path("src/dfo_apis/v2/openapi.json").read_text())
    case = make_case(
        {"definite": {"entities": [{"dcid": "country/KEN", "role": "observationAbout"}]}}
    )
    body = {"status": "definite", "dataset": {"id": "spec_1", "href": "/v2/datasets/spec_1"}}
    part = PartView(index=0, body=body, status="definite")
    definition = {
        "identity_version": 2,
        "shape": {"measure": "count"},
        "roles": {"place": ["country/KEN"]},
    }
    ctx = ScoreContext(
        schema=WireSchema.from_openapi(contract),
        api_version=2,
        datasets=lambda _: {"id": "spec_1", "kind": "base", "definition": definition},
    )
    assert PART_CHECKS["entities"](case.expect.definite, part, {}, ctx).verdict == Verdict.PASS
    definition["roles"]["place"].append("country/UGA")
    assert PART_CHECKS["entities"](case.expect.definite, part, {}, ctx).verdict == Verdict.FAIL


def test_native_group_expansion_needs_named_bound_member():
    contract = json.loads(Path("src/dfo_apis/v2/openapi.json").read_text())
    case = make_case(
        {
            "definite": {
                "entities": [{"dcid": "Group7", "role": "observationAbout", "expands": True}]
            }
        }
    )
    body = {
        "status": "definite",
        "dataset": {"id": "spec_1", "href": "/v2/datasets/spec_1"},
        "names": [
            {
                "kind": "place",
                "node": "country/CAN",
                "member_of": "Group7",
                "label": "Canada",
                "origin": "asked",
            }
        ],
    }
    part = PartView(index=0, body=body, status="definite")
    definition = {
        "identity_version": 2,
        "shape": {"measure": "count"},
        "roles": {"place": ["country/CAN"]},
    }
    ctx = ScoreContext(
        schema=WireSchema.from_openapi(contract),
        api_version=2,
        datasets=lambda _: {"id": "spec_1", "kind": "base", "definition": definition},
    )
    assert PART_CHECKS["entities"](case.expect.definite, part, {}, ctx).verdict == Verdict.PASS
    del body["names"][0]["member_of"]
    assert (
        PART_CHECKS["entities"](case.expect.definite, part, {}, ctx).verdict == Verdict.UNVERIFIABLE
    )
    for contradiction in ({"member_of": "Other"}, {"total_of": "Group7"}):
        body["names"][0] = {"kind": "place", "node": "country/CAN", **contradiction}
        assert PART_CHECKS["entities"](case.expect.definite, part, {}, ctx).verdict == Verdict.FAIL


def test_native_group_label_needs_registry_and_an_explicit_bound_member():
    contract = json.loads(Path("src/dfo_apis/v2/openapi.json").read_text())
    case = make_case(
        {
            "definite": {
                "entities": [
                    {
                        "label": "OECD Development Assistance Committee",
                        "role": "origin",
                        "expands": True,
                    }
                ]
            }
        }
    )
    body = {
        "status": "definite",
        "dataset": {"id": "spec_1"},
        "names": [
            {"kind": "provider", "node": "groups/OECD.DAC", "label": "OECD DAC", "origin": "asked"},
            {
                "kind": "provider",
                "node": "country/AUS",
                "member_of": "groups/OECD.DAC",
                "label": "Australia",
                "origin": "served",
            },
        ],
    }
    part = PartView(index=0, body=body, status="definite")
    definition = {"shape": {"measure": "amount"}, "roles": {"provider": ["country/AUS"]}}
    ctx = ScoreContext(
        schema=WireSchema.from_openapi(contract),
        api_version=2,
        datasets=lambda _: {"kind": "base", "definition": definition},
    )
    assert PART_CHECKS["entities"](case.expect.definite, part, {}, ctx).verdict == Verdict.PASS
    body["names"][1]["node"] = "country/CAN"
    assert (
        PART_CHECKS["entities"](case.expect.definite, part, {}, ctx).verdict == Verdict.UNVERIFIABLE
    )
    body["names"][1]["node"] = "country/AUS"
    body["names"][0]["node"] = "groups/unknown"
    assert (
        PART_CHECKS["entities"](case.expect.definite, part, {}, ctx).verdict == Verdict.UNVERIFIABLE
    )


def test_native_pinned_variable_can_prove_exact_members_without_inventing_a_shape():
    contract = json.loads(Path("src/dfo_apis/v2/openapi.json").read_text())
    case = make_case({"definite": {"measure": {"stat_vars": ["Count_Person"]}}})
    body = {"status": "definite", "dataset": {"id": "spec_1", "href": "/v2/datasets/spec_1"}}
    part = PartView(index=0, body=body, status="definite")
    pinned = {
        "id": "spec_1",
        "kind": "base",
        "definition": {"identity_version": 2, "shape": {"variable": "Count_Person"}},
    }
    ctx = ScoreContext(
        schema=WireSchema.from_openapi(contract),
        api_version=2,
        datasets=lambda _: pinned,
        members=lambda _id, _def: ["Count_Person"],
    )
    assert PART_CHECKS["measure"](case.expect.definite, part, {}, ctx).verdict == Verdict.PASS


def test_native_provenance_uses_served_name_and_catalogue_origin():
    contract = json.loads(Path("src/dfo_apis/v2/openapi.json").read_text())
    case = make_case(
        {"definite": {"provenance": {"origin": "dfo", "dataset": "provenance/Test", "bound": True}}}
    )
    body = {
        "status": "definite",
        "dataset": {"id": "spec_1", "href": "/v2/datasets/spec_1"},
        "names": [
            {"kind": "source", "node": "provenance/Test", "origin": "served", "label": "Test"}
        ],
    }
    part = PartView(index=0, body=body, status="definite")
    definition = {
        "identity_version": 2,
        "shape": {"measure": "count"},
        "facets": {"provenance": "provenance/Test"},
    }
    catalogue = SimpleNamespace(
        provenance=lambda node: (
            SimpleNamespace(data_commons=SimpleNamespace(id="dfo"))
            if node == "provenance/Test"
            else None
        )
    )
    ctx = ScoreContext(
        schema=WireSchema.from_openapi(contract),
        api_version=2,
        datasets=lambda _: {"id": "spec_1", "kind": "base", "definition": definition},
        catalogue=catalogue,
    )
    assert PART_CHECKS["provenance"](case.expect.definite, part, {}, ctx).verdict == Verdict.PASS
    body["names"][0]["node"] = "provenance/Other"
    assert PART_CHECKS["provenance"](case.expect.definite, part, {}, ctx).verdict != Verdict.PASS


def test_native_no_data_provenance_uses_only_the_named_served_source():
    contract = json.loads(Path("src/dfo_apis/v2/openapi.json").read_text())
    case = make_case({"no_data": {"provenance": {"origin": "dfo", "dataset": "provenance/Test"}}})
    body = {
        "status": "no_data",
        "dataset": {"id": "spec_1"},
        "names": [{"kind": "source", "node": "provenance/Test", "origin": "provider_reported"}],
    }
    part = PartView(index=0, body=body, status="no_data")
    ctx = ScoreContext(
        schema=WireSchema.from_openapi(contract),
        api_version=2,
        datasets=lambda _: {"kind": "base", "definition": {"shape": {"measure": "amount"}}},
        catalogue=SimpleNamespace(
            provenance=lambda node: SimpleNamespace(data_commons=SimpleNamespace(id="dfo"))
        ),
    )
    assert PART_CHECKS["provenance"](case.expect.no_data, part, {}, ctx).verdict == Verdict.PASS
    body["names"][0]["node"] = "provenance/Other"
    assert PART_CHECKS["provenance"](case.expect.no_data, part, {}, ctx).verdict == Verdict.FAIL
    body["names"] = []
    assert (
        PART_CHECKS["provenance"](case.expect.no_data, part, {}, ctx).verdict
        == Verdict.UNVERIFIABLE
    )


def test_native_provenance_requires_complete_unanimous_dataset_members():
    node = "dataset/InternationalAidTransparencyInitiative"
    members = get_index().provenances_of(node)
    assert len(members) > 1
    origins = dict.fromkeys(members, "dfo")
    contract = json.loads(Path("src/dfo_apis/v2/openapi.json").read_text())
    case = make_case({"definite": {"provenance": {"origin": "dfo", "dataset": node}}})
    part = PartView(
        index=0,
        status="definite",
        body={
            "status": "definite",
            "dataset": {"id": "spec_1"},
            "names": [{"kind": "source", "origin": "served", "node": node}],
        },
    )

    def provenance(ref):
        origin = origins.get(ref)
        return (
            SimpleNamespace(data_commons=SimpleNamespace(id=origin)) if origin is not None else None
        )

    ctx = ScoreContext(
        schema=WireSchema.from_openapi(contract),
        api_version=2,
        datasets=lambda _: {"kind": "base", "definition": {"shape": {"measure": "amount"}}},
        catalogue=SimpleNamespace(provenance=provenance),
    )
    assert PART_CHECKS["provenance"](case.expect.definite, part, {}, ctx).verdict == Verdict.PASS
    origins[members[0]] = "base"
    assert (
        PART_CHECKS["provenance"](case.expect.definite, part, {}, ctx).verdict
        == Verdict.UNVERIFIABLE
    )
    del origins[members[0]]
    assert (
        PART_CHECKS["provenance"](case.expect.definite, part, {}, ctx).verdict
        == Verdict.UNVERIFIABLE
    )


def test_native_provenance_reads_declared_composite_components():
    from search.eval.checks.provenance import _declared_origin

    node = "provenance/ONEDAC2aBilateralAndImputedMultilateral"
    catalogue = SimpleNamespace(
        provenance=lambda ref: (
            SimpleNamespace(data_commons=SimpleNamespace(id="dfo"))
            if ref == "provenance/OECDDAC2A"
            else None
        )
    )
    assert _declared_origin(node, catalogue) == "dfo"
    assert _declared_origin("provenance/unknown", catalogue) is None
    assert _declared_origin(node, SimpleNamespace(provenance=lambda _: None)) is None


def test_native_request_reads_window_and_conversion_from_dataset():
    contract = json.loads(Path("src/dfo_apis/v2/openapi.json").read_text())
    case = make_case(
        {
            "definite": {
                "window": {"kind": "range", "start": 2015, "end": 2020},
                "unit": {"currency": "USD", "prices": "current"},
            }
        }
    )
    body = {"status": "definite", "dataset": {"id": "spec_1", "href": "/v2/datasets/spec_1"}}
    part = PartView(index=0, body=body, status="definite")
    definition = {
        "identity_version": 2,
        "shape": {"measure": "amount"},
        "window": {"kind": "range", "from": 2015, "to": 2020},
        "unit": {"currency": "USD", "prices": "current"},
    }
    ctx = ScoreContext(
        schema=WireSchema.from_openapi(contract),
        api_version=2,
        datasets=lambda _: {"id": "spec_1", "kind": "base", "definition": definition},
    )
    assert PART_CHECKS["request"](case.expect.definite, part, {}, ctx).verdict == Verdict.PASS
    definition["unit"]["currency"] = "EUR"
    assert PART_CHECKS["request"](case.expect.definite, part, {}, ctx).verdict == Verdict.FAIL


def test_native_candidate_families_pair_distinct_public_definitions():
    contract = json.loads(Path("src/dfo_apis/v2/openapi.json").read_text())
    case = make_case(
        {"candidates": {"include_families": ["wdi.gdp_per_capita", "weo.gdp_per_capita"]}}
    )
    body = {
        "status": "candidates",
        "candidates_total": 2,
        "candidates": [{"dataset": {"id": "spec_1"}}, {"dataset": {"id": "spec_2"}}],
    }
    part = PartView(index=0, body=body, status="candidates")
    datasets = {
        "spec_1": {
            "id": "spec_1",
            "kind": "base",
            "definition": {
                "shape": {
                    "population_type": "EconomicActivity",
                    "measurement_denominator": {"ref": "PerCapita"},
                    "slots": {"activitySource": "GrossDomesticProduction"},
                },
                "facets": {"provenance": "dc/base/WorldDevelopmentIndicators"},
            },
        },
        "spec_2": {
            "id": "spec_2",
            "kind": "base",
            "definition": {
                "shape": {
                    "population_type": "EconomicProduction",
                    "measurement_denominator": {"ref": "Count_Person"},
                },
                "facets": {"provenance": "provenance/IMFWorldEconomicOutlook"},
            },
        },
    }
    origins = {
        "dc/base/WorldDevelopmentIndicators": "base",
        "provenance/IMFWorldEconomicOutlook": "dfo",
    }
    catalogue = SimpleNamespace(
        provenance=lambda node: SimpleNamespace(data_commons=SimpleNamespace(id=origins[node]))
    )
    ctx = ScoreContext(
        schema=WireSchema.from_openapi(contract),
        api_version=2,
        datasets=datasets.get,
        catalogue=catalogue,
    )
    assert PART_CHECKS["candidates"](case.expect.candidates, part, {}, ctx).verdict == Verdict.PASS
    body["candidates"][1]["dataset"]["id"] = "spec_1"
    assert PART_CHECKS["candidates"](case.expect.candidates, part, {}, ctx).verdict != Verdict.PASS


def test_native_candidate_from_a_composite_has_the_origin_its_components_declare():
    composite = "provenance/ONEDAC2aBilateralAndImputedMultilateral"
    families = {
        "aid": Family(origin="dfo", dataset=composite, shape={"population_type": "FinancialFlow"})
    }
    expect = {"candidates": {"include_families": ["aid"]}}
    case = validate_case({"id": "t", "query": "q", "why": "w", "expect": expect}, families=families)
    body = {"candidates_total": 1, "candidates": [{"dataset": {"id": "spec_1"}}]}
    part = PartView(index=0, body={"status": "candidates", **body}, status="candidates")
    definition = {
        "shape": {"population_type": "FinancialFlow"},
        "facets": {"provenance": composite},
    }

    def verdict(origin):
        row = SimpleNamespace(data_commons=SimpleNamespace(id=origin))
        catalogue = SimpleNamespace(
            provenance=lambda node: row if node == "provenance/OECDDAC2A" else None
        )
        stored = {"kind": "base", "definition": definition}
        ctx = replace(context(), datasets=lambda _: stored, catalogue=catalogue)
        return PART_CHECKS["candidates"](case.expect.candidates, part, {}, ctx).verdict

    assert verdict("dfo") == Verdict.PASS
    assert verdict("base") == Verdict.FAIL


def test_native_no_data_category_uses_only_recognised_public_reasons():
    contract = json.loads(Path("src/dfo_apis/v2/openapi.json").read_text())
    ctx = ScoreContext(schema=WireSchema.from_openapi(contract), api_version=2)
    body = {"status": "no_data", "refusal": {"code": "entity_ambiguous", "action": "fix"}}
    part = PartView(index=0, body=body, status="no_data")
    unresolved = make_case({"no_data": {"category": "unresolved"}})
    absent = make_case({"no_data": {"category": "absent"}})
    assert PART_CHECKS["refusal"](unresolved.expect.no_data, part, {}, ctx).verdict == Verdict.PASS
    assert PART_CHECKS["refusal"](absent.expect.no_data, part, {}, ctx).verdict == Verdict.FAIL
    body["refusal"]["code"] = "qualifier_not_bound"
    assert PART_CHECKS["refusal"](absent.expect.no_data, part, {}, ctx).verdict == Verdict.PASS
    body["refusal"]["code"] = "no_member_has_data_at_place"
    assert PART_CHECKS["refusal"](absent.expect.no_data, part, {}, ctx).verdict == Verdict.PASS
    body["refusal"]["code"] = "future_unknown_reason"
    assert (
        PART_CHECKS["refusal"](absent.expect.no_data, part, {}, ctx).verdict == Verdict.UNVERIFIABLE
    )


def test_native_no_data_refusal_scores_the_refined_gate():
    contract = json.loads(Path("src/dfo_apis/v2/openapi.json").read_text())
    case = make_case(
        {"no_data": {"reason": "no_observations", "gate": "no_member_has_data_at_place"}}
    )
    body = {
        "status": "no_data",
        "refusal": {"code": "no_member_has_data_at_place", "action": "choose"},
    }
    part = PartView(index=0, body=body, status="no_data")
    ctx = ScoreContext(schema=WireSchema.from_openapi(contract), api_version=2)
    assert PART_CHECKS["refusal"](case.expect.no_data, part, {}, ctx).verdict == Verdict.PASS
    body["refusal"]["code"] = "no_member_asserts_bound_properties"
    assert PART_CHECKS["refusal"](case.expect.no_data, part, {}, ctx).verdict == Verdict.FAIL


def test_native_exclusions_are_read_from_excluded_source_names():
    contract = json.loads(Path("src/dfo_apis/v2/openapi.json").read_text())
    case = make_case({"definite": {"exclusions": {"sources": ["provenance/Test"]}}})
    body = {
        "status": "definite",
        "names": [
            {"kind": "source", "origin": "excluded", "node": "provenance/Test", "label": "Test"}
        ],
    }
    part = PartView(index=0, body=body, status="definite")
    ctx = ScoreContext(schema=WireSchema.from_openapi(contract), api_version=2)
    assert PART_CHECKS["exclusions"](case.expect.definite, part, {}, ctx).verdict == Verdict.PASS
    body["names"][0]["origin"] = "asked"
    assert PART_CHECKS["exclusions"](case.expect.definite, part, {}, ctx).verdict == Verdict.FAIL


def test_native_spoken_growth_departure_does_not_echo_the_growth():
    case = make_case({"definite": {"operations": [{"verb": "growth"}]}})
    body = {
        "status": "definite",
        "departures": [{"code": "measure_not_applied", "asked": "growth"}],
    }
    part = PartView(index=0, status="definite", body=body)
    response = {"status": "definite", "parts": [body]}
    check = PART_CHECKS["operations"]
    assert check(case.expect.definite, part, response, context()).verdict == Verdict.FAIL
    body["departures"][0]["served"] = "another reading"
    assert check(case.expect.definite, part, response, context()).verdict == Verdict.FAIL


_IMPUTED = "provenance/ONEImputedMultilateralSectors"
_CRS = "provenance/OECDCreditorReportingSystem"
_FLOW = "FinancialFlow|{}|measuredValue|Nominal|"


def _stored(measure, provenance, slots):
    """The public definition the registry stores for `slots` of a financial flow."""
    document = {
        "identity_version": 2,
        "family": f"{provenance}@{_FLOW.format(measure)}",
        "shape": {
            "measure": measure,
            "population_type": "FinancialFlow",
            "stat_type": "measuredValue",
            "measurement_qualifier": "Nominal",
            "slots": slots,
        },
        "facets": {"provenance": provenance},
    }
    return public_definition(
        canonical_projection(engine_definition(document), rules=enabled_rules())
    )


_IMPUTED_SLOTS = {
    "crsTypeOfFlow": "CRSTypeOfFlow10",
    "dac2aAidType": "DAC2aAidType106",
    "financialFlowType": "Disbursement",
    "nettingBasis": "Gross",
}
_HEALTH = {"set": ["CRSPurposeCode120", "CRSPurposeCode130"]}


@pytest.mark.parametrize(
    ("case_id", "status", "definition", "wrong"),
    [
        (
            "dq-mls-010",
            "definite",
            ("attributedAmount", _IMPUTED, _IMPUTED_SLOTS),
            {"crsPurpose": "CRSPurposeCode120"},
        ),
        (
            "dq-mls-024",
            "definite",
            ("attributedAmount", _IMPUTED, {**_IMPUTED_SLOTS, "crsPurpose": _HEALTH}),
            {"crsPurpose": "CRSPurposeCode120"},
        ),
        (
            "crs-non-concessional-loans-france-india",
            "no_data",
            ("amount", _CRS, {"crsTypeOfFinance": "CRSTypeOfFinance420"}),
            {"crsTypeOfFlow": "CRSTypeOfFlow10"},
        ),
    ],
)
def test_native_slots_a_stored_definition_leaves_out_are_read_from_its_family(
    case_id, status, definition, wrong
):
    (case,) = [case for case in load_cases() if case.id == case_id]
    block = case.expect.for_status(status)
    steps = [{"verb": "rank", "over": "category"}] if block.operations else []
    body = {"status": status, "dataset": {"id": "spec_1"}, "steps": steps}
    part = PartView(index=0, body=body, status=status)
    measure, provenance, slots = definition

    def verdicts(slots):
        stored = {"kind": "base", "definition": _stored(measure, provenance, slots)}
        ctx = replace(context(), datasets=lambda _: stored)
        return {
            name: PART_CHECKS[name](block, part, {}, ctx).verdict
            for name in ("measure", "operations")
        }

    assert verdicts(slots) == {
        "measure": Verdict.PASS,
        "operations": Verdict.PASS if steps else Verdict.NA,
    }
    assert verdicts({**slots, **wrong}) == {
        "measure": Verdict.FAIL,
        "operations": Verdict.FAIL if steps else Verdict.NA,
    }


def _ambiguous(**changes):
    reading = {"dataset": {"id": "spec_1"}, "reason": "name_ambiguous"}
    part = {
        "status": "candidates",
        "names": [{"kind": "recipient", "label": "Congo", "origin": "asked"}],
        "candidates": [reading],
        "candidates_total": 2,
        **changes,
    }
    return {"status": "candidates", "parts": [part]}


def test_native_ambiguous_entity_is_the_refusal_v1_states():
    case = make_case({"no_data": {"reason": "entity_ambiguous", "category": "unresolved"}})
    for name in ("disposition", "refusal"):
        assert CHECKS[name](case, _ambiguous(), context()).verdict == Verdict.PASS
    absent = make_case({"no_data": {"reason": "entity_ambiguous", "category": "absent"}})
    assert CHECKS["refusal"](absent, _ambiguous(), context()).verdict == Verdict.FAIL


@pytest.mark.parametrize(
    ("reason", "changes"),
    [
        ("qualifier_not_bound", {}),
        ("entity_ambiguous", {"candidates_total": 1}),
        ("entity_ambiguous", {"names": [{"kind": "slot", "label": "health", "origin": "asked"}]}),
        (
            "entity_ambiguous",
            {"names": [{"kind": "recipient", "node": "country/COD", "origin": "asked"}]},
        ),
        (
            "entity_ambiguous",
            {"candidates": [{"dataset": {"id": "spec_1"}, "reason": "nominated"}]},
        ),
    ],
)
def test_native_candidates_that_ask_no_entity_do_not_meet_a_refusal(reason, changes):
    case = make_case({"no_data": {"reason": reason}})
    assert CHECKS["disposition"](case, _ambiguous(**changes), context()).verdict == Verdict.FAIL


@pytest.mark.parametrize(
    ("members", "codes", "verdict"),
    [
        ({"served": 1}, [], Verdict.PASS),
        ({"served": 2}, [], Verdict.FAIL),
        ({"served": 2}, ["sums_components"], Verdict.PASS),
        ({"served": 1}, ["family_total_absent"], Verdict.FAIL),
        ({}, [], Verdict.UNVERIFIABLE),
    ],
)
def test_native_total_counts_the_served_members(members, codes, verdict):
    contract = json.loads(Path("src/dfo_apis/v2/openapi.json").read_text())
    case = make_case({"definite": {"total": True}})
    body = {
        "status": "definite",
        "members": members,
        "warnings": [{"code": code, "severity": "info"} for code in codes],
    }
    part = PartView(index=0, body=body, status="definite")
    ctx = ScoreContext(schema=WireSchema.from_openapi(contract), api_version=2)
    assert PART_CHECKS["total"](case.expect.definite, part, {}, ctx).verdict == verdict
