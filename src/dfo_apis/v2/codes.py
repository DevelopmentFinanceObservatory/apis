"""The problem a refusal or a failed job answers.

A job stores the body the worker wrote (`datasets.execution.v2_jobs.job_problem`) or one the job
store writes itself, in the codes of the `/v2` contract. `stored_problem` is the problem for such a
body: its code with its detail, pointer, cause, params, `retry_after` and `next`. Route 8 raises it
for a refusal and a failed job, and route 12 renders it as the job's `problem`, so a failed job has
the problem the synchronous call would have returned. A `dataset_unknown` problem always names
`POST /v2/datasets`, a template whose body the caller writes as a `DatasetCreateRequest`.

A job that an earlier build failed can hold a code the contract does not have. `EARLIER_JOB_CODES`
gives such a code its `/v2` code, and an engine code reads as a derive step's refusal does
(`derive_steps.derive_step_problem`). Both can go once no `datasets.operation.problem` and no
`datasets.v2_dataset.head_refused` holds such a code. Any other code the contract does not have
answers `internal_error` and logs the code at ERROR.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

from dfo_analysis_engine.refusal import RefusalCode
from dfo_apis.contract import code_rules
from dfo_apis.datasets.wire.codes.derive_steps import DERIVE_STEP_CODES, derive_step_problem
from dfo_apis.v2.problems import ProblemError, check_next_request, next_request, problem_body

logger = logging.getLogger(__name__)

FALLBACK_CODE = "internal_error"
DEFINITION_POST: Mapping[str, Any] = next_request(
    "POST", "/v2/datasets", body_schema="DatasetCreateRequest"
)

EARLIER_JOB_CODES: Mapping[str, str] = {
    "capability_unavailable": "request_invalid",
    "collection_probe_ceiling": "scope_too_broad",
    "definition_not_reproducible": "role_signature_incompatible",
    "excel_illegal_character": "request_invalid",
    "excel_limit": "too_many_rows",
    "identity_collision": "internal_error",
    "members_not_held": "member_not_resolvable",
    "over_ceiling": "too_many_rows",
    "parquet_size_bound": "too_many_rows",
    "spec_not_exportable": "population_empty",
    "spec_not_found": "dataset_unknown",
    "timeout": "deadline_exceeded",
}
"""The `/v2` code of each other code that a job failed by an earlier build can hold."""

_ENGINE_CODES = DERIVE_STEP_CODES | {code.value for code in RefusalCode}


def _code_and_cause(stored: Mapping[str, object]) -> tuple[str, str | None] | None:
    """The `/v2` code and the cause of a stored body, or `None` where it has no code the module
    docstring gives one to."""
    raw = _text(stored, "code")
    if raw is None:
        return None
    cause = _text(stored, "cause")
    if raw in code_rules():
        return raw, cause
    if raw in _ENGINE_CODES:
        step = derive_step_problem(raw)
        return step["code"], step.get("cause", cause)
    if raw in EARLIER_JOB_CODES:
        return EARLIER_JOB_CODES[raw], cause
    logger.error("v2: problem code %r has no v2 code; it answers %s", raw, FALLBACK_CODE)
    return None


def _text(stored: Mapping[str, object], key: str) -> str | None:
    value = stored.get(key)
    return value if isinstance(value, str) else None


def _next_requests(
    stored: Mapping[str, object], *, job_id: str | None
) -> list[Mapping[str, Any]] | None:
    """The stored `next` items that pass `check_next_request`. The writers store only
    `NextRequest`'s members, so an item that fails the check is left out and logged with
    `job_id`."""
    value = stored.get("next")
    if not isinstance(value, list):
        return None
    items: list[Mapping[str, Any]] = []
    for entry in value:
        try:
            items.append(check_next_request(entry))
        except ValueError:
            logger.warning(
                "v2: a stored next item is not a ready request and is left out",
                extra={"job_id": job_id, "next_item": entry},
            )
    return items or None


def _params(stored: Mapping[str, object]) -> Mapping[str, Any] | None:
    value = stored.get("params")
    return value if isinstance(value, Mapping) else None


def stored_problem(
    stored: Mapping[str, object] | None, *, job_id: str | None = None
) -> ProblemError:
    """The `/v2` problem for a stored or classified problem body, as the module docstring
    describes. A body with no code, or with an unknown one, answers `internal_error` with none
    of the body's members. `job_id` names the job whose row holds the body in the
    log line of a `next` item left out."""
    stored = stored or {}
    if (found := _code_and_cause(stored)) is None:
        return ProblemError(FALLBACK_CODE, detail="The build failed.")
    code, cause = found
    retry_after = stored.get("retry_after")
    next_requests = _next_requests(stored, job_id=job_id)
    if code == "dataset_unknown" and not next_requests:
        next_requests = [DEFINITION_POST]
    return ProblemError(
        code,
        detail=_text(stored, "detail"),
        retry_after=retry_after if type(retry_after) is int and retry_after > 0 else None,
        pointer=_text(stored, "pointer"),
        cause=cause,
        params=_params(stored),
        next_requests=next_requests,
    )


def error_body(problem: ProblemError) -> dict[str, Any]:
    """The problem object of `problem`, as a failed job's `problem` has it."""
    return problem_body(
        problem.code,
        detail=problem.detail,
        retry_after=problem.retry_after,
        pointer=problem.pointer,
        parameter=problem.parameter,
        cause=problem.cause,
        params=problem.params,
        next_requests=problem.next_requests,
    )


__all__ = [
    "DEFINITION_POST",
    "EARLIER_JOB_CODES",
    "FALLBACK_CODE",
    "error_body",
    "stored_problem",
]
