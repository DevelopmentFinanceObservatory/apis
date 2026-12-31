"""A failed job's stored body renders as the problem the synchronous refusal answers, also where
an earlier build stored it (`dfo_apis.v2.codes`)."""

from __future__ import annotations

import logging

import pytest

from dfo_analysis_engine.refusal import RefusalCode
from dfo_apis.contract import code_rules, document
from dfo_apis.datasets.execution.v2_jobs import VERSION_GONE, job_problem
from dfo_apis.datasets.serving.operations.jobs import (
    BUILD_INTERRUPTED,
    INTERNAL_ERROR,
    TOO_MANY_ROWS,
)
from dfo_apis.datasets.wire.codes.derive_steps import (
    DERIVE_STEP,
    DERIVE_STEP_CODES,
    derive_step_problem,
)
from dfo_apis.v2.codes import (
    EARLIER_JOB_CODES,
    error_body,
    stored_problem,
)
from dfo_data_tools.platform.wire.problem import ProblemSpec

# What a job that an earlier build failed can hold in place of a code of the contract.
_EARLIER = {
    "capability_unavailable": ("request_invalid", 400, "fix"),
    "collection_probe_ceiling": ("scope_too_broad", 422, "fix"),
    "definition_not_reproducible": ("role_signature_incompatible", 422, "fix"),
    "excel_illegal_character": ("request_invalid", 400, "fix"),
    "excel_limit": ("too_many_rows", 422, "fix"),
    "frame_too_large": ("too_many_rows", 422, "fix"),
    "members_not_held": ("member_not_resolvable", 422, "fix"),
    "op_spec_invalid": ("request_invalid", 400, "fix"),
    "over_ceiling": ("too_many_rows", 422, "fix"),
    "parquet_size_bound": ("too_many_rows", 422, "fix"),
    "spec_not_exportable": ("population_empty", 422, "stop"),
    "spec_not_found": ("dataset_unknown", 404, "fix"),
    "timeout": ("deadline_exceeded", 504, "retry"),
}


@pytest.mark.parametrize("code", _EARLIER)
def test_a_code_an_earlier_build_stored_answers_its_v2_code(code: str) -> None:
    body = error_body(stored_problem({"code": code, "detail": "Refused.", "pointer": "/x"}))
    assert (body["code"], body["status"], body["action"]) == _EARLIER[code]
    assert (body["detail"], body["pointer"], body.get("cause")) == ("Refused.", "/x", None)


def test_the_earlier_codes_are_outside_the_contract() -> None:
    assert not EARLIER_JOB_CODES.keys() & code_rules().keys()
    assert _EARLIER.keys() - EARLIER_JOB_CODES.keys() == {"frame_too_large", "op_spec_invalid"}


@pytest.mark.parametrize("code", [each.value for each in RefusalCode] + ["several_members"])
def test_an_engine_code_reads_alike_stored_bare_and_as_the_step_problem(code: str) -> None:
    bare = {"code": code, "detail": "No.", "pointer": "/steps/0"}
    stored = {**bare, **derive_step_problem(code)}
    first, second = (error_body(stored_problem(each)) for each in (bare, stored))
    assert first | {"trace_id": None} == second | {"trace_id": None}


def test_route_8_lists_every_code_a_refusal_or_failed_job_answers() -> None:
    # Route 8 raises a classified refusal and a failed job's stored body as their v2 problem,
    # and route 12 shows the same problem in the failed job's `problem` member.
    stored = (TOO_MANY_ROWS, BUILD_INTERRUPTED, INTERNAL_ERROR, VERSION_GONE)
    answered = {stored_problem(body).code for body in stored}
    answered |= {stored_problem({"code": code}).code for code in EARLIER_JOB_CODES}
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
        code="deadline_exceeded",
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
    body = error_body(stored_problem({"code": "dataset_unknown", "detail": "No spec."}))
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
    assert stored_problem({"code": code}).code == code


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
