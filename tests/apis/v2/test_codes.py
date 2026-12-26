"""v1 problem codes reach `/v2` under the code table (`dfo_apis.v2.codes`), and a failed job's
stored body renders as the problem the synchronous refusal answers."""

from __future__ import annotations

import logging

import pytest

from dfo_apis.contract import code_rules, document
from dfo_apis.datasets.execution.definition import classify_definition_exception
from dfo_apis.datasets.execution.definition_inventory import ROUTE_EXCEPTION_EXEMPLARS
from dfo_apis.datasets.execution.mint_inventory import MINT_EXCEPTION_EXEMPLARS
from dfo_apis.datasets.execution.v2_jobs import VERSION_GONE, job_problem
from dfo_apis.datasets.serving.operations.jobs import (
    BUILD_INTERRUPTED,
    INTERNAL_ERROR,
    TOO_MANY_ROWS,
)
from dfo_apis.v2.codes import (
    DERIVE_STEP,
    DERIVE_STEP_CODES,
    RETIRED_BUILD_CODES,
    V1_TO_V2,
    error_body,
    stored_problem,
    v2_code,
)
from dfo_data_tools.platform.wire.codes import bound_registry_endpoint
from dfo_data_tools.platform.wire.problem import ProblemSpec

# Every current code the code table retires. No `/v2` route answers one.
RETIRED_V1_CODES = frozenset(
    {
        "artifact_not_found",
        "capability_unavailable",
        "children_anchor_ambiguous",
        "children_anchor_required",
        "column_not_droppable",
        "column_unknown",
        "definition_not_reproducible",
        "directional_children_unsupported",
        "door_not_implemented",
        "exact_binding_unsupported",
        "excel_illegal_character",
        "frame_expired",
        "frame_not_refreshable",
        "frame_not_served",
        "mixed_peers_anchor_types",
        "observations_unavailable",
        "operation_failed",
        "over_ceiling",
        "pivot_not_homogeneous",
        "pivot_not_unique",
        "pivot_over_cell_cap",
        "pivot_over_column_cap",
        "provider_ambiguous",
        "publish_conflict",
        "publish_not_permitted",
        "recipe_frozen",
        "recipe_not_found",
        "recipe_not_migrated",
        "refresh_not_permitted",
        "release_mismatch",
        "render_target_mismatch",
        "rendering_not_recorded",
        "resolution_ambiguous",
        "shape_mismatch",
        "share_id_taken",
        "share_import_not_permitted",
        "share_not_convertible",
        "share_not_replaceable",
        "skill_not_found",
        "skill_resource_not_found",
        "unsupported_children_anchor_type",
        "unsupported_peers_anchor_type",
        "unsupported_schema_version",
        "verify_not_permitted",
        "version_required",
    }
)


@pytest.mark.parametrize(("v1", "v2"), sorted(V1_TO_V2.items()))
def test_every_kept_or_renamed_code_answers_a_registered_v2_code(v1: str, v2: str) -> None:
    assert v1 not in RETIRED_V1_CODES
    assert v2 in code_rules()
    assert v2_code(v1) == v2


def _build_path_codes() -> set[str]:
    codes: set[str] = set()
    exemplars = (*MINT_EXCEPTION_EXEMPLARS, *ROUTE_EXCEPTION_EXEMPLARS["datasets.definition"])
    with bound_registry_endpoint("datasets.mint"):
        for exc in exemplars:
            spec = classify_definition_exception(exc)
            if spec is not None:
                codes.add(spec.code)
    return codes


def test_every_code_the_build_path_classifies_has_a_fate_in_the_table() -> None:
    assert _build_path_codes() - V1_TO_V2.keys() - RETIRED_V1_CODES == set()


def test_every_retired_code_the_build_path_classifies_answers_a_non_retryable_code() -> None:
    reached = _build_path_codes() & RETIRED_V1_CODES
    assert reached == RETIRED_BUILD_CODES.keys()
    for v1 in sorted(reached):
        body = error_body(stored_problem({"code": v1, "detail": "Refused.", "pointer": "/x"}))
        assert body["code"] == RETIRED_BUILD_CODES[v1]
        assert (body["action"], body["pointer"]) == ("fix", "/x"), v1


def test_route_8_lists_every_code_a_refusal_or_failed_job_answers() -> None:
    # Route 8 raises a classified refusal and a failed job's stored body as their v2 problem,
    # and route 12 shows the same problem in the failed job's `problem` member.
    stored = (TOO_MANY_ROWS, BUILD_INTERRUPTED, INTERNAL_ERROR, VERSION_GONE)
    answered = {stored_problem(body).code for body in stored}
    answered |= {stored_problem({"code": code}).code for code in _build_path_codes()}
    listed = document()["paths"]["/v2/datasets/{id}/versions"]["post"]["x-problem-codes"]
    assert answered - set(listed) == set()


@pytest.mark.parametrize("code", ["no_such_code", "frame_expired"])
def test_a_code_with_no_v2_code_answers_internal_error_and_logs_it(code: str, caplog) -> None:
    with caplog.at_level(logging.ERROR, logger="dfo_apis.v2.codes"):
        problem = stored_problem({"code": code, "detail": "Gone.", "pointer": "/x"})
    assert (problem.code, problem.pointer) == ("internal_error", None)
    assert any(code in record.getMessage() for record in caplog.records)


def test_a_stored_refusal_keeps_its_pointer_wait_and_next() -> None:
    spec = ProblemSpec(
        status=504,
        code="timeout",
        retryable=True,
        detail="Slow.",
        pointer="/set/window",
        headers={"Retry-After": "7"},
    )

    body = error_body(stored_problem(job_problem(spec)))

    assert (body["code"], body["action"], body["status"]) == ("deadline_exceeded", "retry", 504)
    assert (body["pointer"], body["retry_after"], body["detail"]) == ("/set/window", 7, "Slow.")


def test_a_stored_next_request_answers_as_stored() -> None:
    request = {"method": "POST", "href": "/v2/datasets/spec_1/versions", "body": {}}
    stored = {"code": "version_replaced", "next": [request]}
    assert error_body(stored_problem(stored))["next"] == [request]


def test_dataset_unknown_names_the_definition_post() -> None:
    body = error_body(stored_problem({"code": "spec_not_found", "detail": "No spec."}))
    assert body["code"] == "dataset_unknown"
    assert body["next"] == [
        {"method": "POST", "href": "/v2/datasets", "body_schema": "DatasetCreateRequest"}
    ]


def test_the_contract_lists_every_derive_step_code_as_a_cause() -> None:
    assert set(document()["x-problem-registry"][DERIVE_STEP]["causes"]) >= DERIVE_STEP_CODES


@pytest.mark.parametrize("code", ["join_output_collision", "growth_gap_year", "several_members"])
def test_a_derive_step_refusal_answers_derive_step_invalid_with_its_code_as_cause(
    code: str,
) -> None:
    body = error_body(stored_problem({"code": code, "detail": "No.", "pointer": "/steps/0"}))
    assert (body["code"], body["status"], body["action"]) == ("derive_step_invalid", 422, "fix")
    assert (body["cause"], body["pointer"]) == (code, "/steps/0")


@pytest.mark.parametrize(
    "code",
    [
        "rollup_not_summable",
        "open_role_unavailable",
        "member_not_resolvable",
        "invalid_role_ref",
        "role_incompatible",
        "facet_not_available",
        "default_facet_undefined",
    ],
)
def test_a_refusal_outside_the_derive_steps_keeps_its_code(code: str) -> None:
    assert v2_code(code) == code


def test_a_stored_problem_keeps_its_params() -> None:
    stored = {
        "code": "unauthenticated",
        "cause": "build_over_anonymous_cap",
        "params": {"rows_estimated": 150_000, "cap": 100_000},
    }
    body = error_body(stored_problem(stored))
    assert (body["cause"], body["params"]) == (
        "build_over_anonymous_cap",
        {"rows_estimated": 150_000, "cap": 100_000},
    )


@pytest.mark.parametrize(
    "bad",
    [
        {"method": "POST", "href": "/v2/x"},
        {"href": "/v2/x"},
        {"method": "GET"},
        {"method": ["GET"], "href": "/v2/x"},
        {"method": "GET", "href": 7},
        {"method": "PUT", "href": "/v2/x"},
        "GET /v2/x",
        {"method": "GET", "href": "/v2/x", "rel": "self"},
    ],
    ids=[
        "write-without-body",
        "no-method",
        "no-href",
        "method-not-text",
        "href-not-text",
        "method-unknown",
        "not-an-object",
        "unknown-member",
    ],
)
def test_a_stored_next_item_that_is_not_a_ready_request_is_left_out_and_logged(caplog, bad) -> None:
    ready = {"method": "GET", "href": "/v2/datasets/spec_x"}
    stored = {"code": "version_expired", "next": [bad, ready]}
    with caplog.at_level(logging.WARNING, logger="dfo_apis.v2.codes"):
        body = error_body(stored_problem(stored, job_id="job_1"))
    assert (body["code"], body["next"]) == ("version_expired", [ready])
    assert [record.job_id for record in caplog.records] == ["job_1"]
