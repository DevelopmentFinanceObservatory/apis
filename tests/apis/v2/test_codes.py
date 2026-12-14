"""v1 problem codes reach `/v2` under the code table (`dfo_apis.v2.codes`), and a failed job's
stored body renders as the problem the synchronous refusal answers."""

from __future__ import annotations

import logging

import pytest

from dfo_apis.datasets.doors.minting.definition import (
    ROUTE_EXCEPTION_EXEMPLARS,
    classify_definition_exception,
)
from dfo_apis.datasets.doors.minting.mint_inventory import MINT_EXCEPTION_EXEMPLARS
from dfo_apis.datasets.doors.worker.v2_jobs import job_problem
from dfo_apis.v2.codes import (
    RETIRED_V1_CODES,
    V1_TO_V2,
    error_body,
    stored_problem,
    v2_code,
)
from dfo_apis.v2.contract import code_rules
from dfo_data_tools.platform.wire.codes import bound_registry_endpoint
from dfo_data_tools.platform.wire.problem import ProblemSpec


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


def test_a_code_with_no_v2_code_answers_internal_error_and_logs_it(caplog) -> None:
    retired = sorted(RETIRED_V1_CODES)[0]
    with caplog.at_level(logging.ERROR, logger="dfo_apis.v2.codes"):
        problem = stored_problem({"code": retired, "detail": "Gone.", "pointer": "/x"})
    assert (problem.code, problem.pointer) == ("internal_error", None)
    assert any(retired in record.getMessage() for record in caplog.records)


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


def test_dataset_unknown_names_the_definition_post() -> None:
    body = error_body(stored_problem({"code": "spec_not_found", "detail": "No spec."}))
    assert body["code"] == "dataset_unknown"
    assert body["next"] == [{"method": "POST", "href": "/v2/datasets"}]
