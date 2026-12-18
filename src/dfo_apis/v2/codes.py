"""v1 problem codes as `/v2` problems: the code table of `appendix-c-codes.md` and the problem
a refusal or a failed job answers.

The build core classifies a refusal with v1's `datasets.mint` codes, and a failed job's row
stores the body the worker wrote (`doors.worker.v2_jobs.job_problem`) or one the job store
writes itself. `v2_code` gives such a code its `/v2` code: a code of the table, `V1_TO_V2`,
takes its v2 code, and a code only `/v2` registers, such as `version_replaced`, stays. A retired
code the build core still raises (`RETIRED_BUILD_CODES`) takes the v2 code of its condition: a
size ceiling `too_many_rows`, a file reshape or disabled capability `request_invalid`, and a
definition whose roles the graph does not declare `role_signature_incompatible`. Any other
code answers `internal_error` and logs the code at ERROR, so a gap in the table shows in the
logs.

A derive step's refusal, each code of `DERIVE_STEP_CODES`, answers `derive_step_invalid`
with the step's code as its `cause`, so a client reads one code for every step a definition
or a build refuses and the cause says which.

`stored_problem` is the problem for a stored or classified body: the v2 code with its detail,
pointer, cause, params, `retry_after` and `next`. Route 8 raises it for a refusal and a failed job, and
route 12 renders it as the job's `problem`, so a failed job has the problem the synchronous
call would have returned. A `dataset_unknown` problem always names `POST /v2/datasets`, a template whose body the
caller writes as a `DatasetCreateRequest`.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

from dfo_apis.v2.contract import code_rules
from dfo_apis.v2.problems import ProblemError, check_next_request, next_request, problem_body

logger = logging.getLogger(__name__)

FALLBACK_CODE = "internal_error"
DEFINITION_POST: Mapping[str, Any] = next_request(
    "POST", "/v2/datasets", body_schema="DatasetCreateRequest"
)
DERIVE_STEP = "derive_step_invalid"

# The refusals of a derive step: the analysis engine's refusal codes
# (`dfo_analysis_engine.refusal.RefusalCode`) but `op_spec_invalid`, a request fault, and
# `frame_too_large`, a size ceiling, with the runner's `several_members`. Each answers
# `derive_step_invalid` with itself as the cause.
DERIVE_STEP_CODES: frozenset[str] = frozenset(
    {
        "breakdown_label_ambiguous",
        "compare_no_key_matched",
        "comparison_periods_disjoint",
        "composed_unit_sum_unsupported",
        "coverage_insufficient",
        "cross_frame_facet_mismatch",
        "cross_frame_unit_mismatch",
        "cross_frame_unit_unbound",
        "derived_input_ordinal",
        "derived_input_unusable",
        "facet_heterogeneous",
        "filter_predicate_type_mismatch",
        "filter_unit_conversion_unsupported",
        "growth_gap_year",
        "join_no_common_key_columns",
        "join_output_collision",
        "mixed_time_grain",
        "non_finite_result",
        "operation_uncovered",
        "place_levels_mixed",
        "quotient_of_no_key_matched",
        "quotient_of_side_unit_unsupported",
        "quotient_of_zero_denominator",
        "role_ambiguous",
        "rolling_anchor_unresolved",
        "rolling_grain_unsupported",
        "rolling_populations_differ",
        "several_members",
        "share_of_grain_mismatch",
        "share_of_key_unknown",
        "share_of_key_unmatched",
        "share_of_zero_denominator",
        "stat_var_unresolved",
        "sum_of_no_key_matched",
        "unit_heterogeneous",
    }
)

# Every current code the code table keeps or renames, with its v2 code.
V1_TO_V2: Mapping[str, str] = {
    **dict.fromkeys(DERIVE_STEP_CODES, DERIVE_STEP),
    "allowance_exhausted": "allowance_exhausted",
    "artifact_expired": "version_expired",
    "binding_invalid": "binding_invalid",
    "caller_over_share": "rate_limited",
    "code_not_found": "not_found",
    "collection_probe_ceiling": "scope_too_broad",
    "conflicting_requested_options": "conflicting_requested_options",
    "constraint_violation": "constraint_violation",
    "default_facet_undefined": "default_facet_undefined",
    "edit_conflict": "edit_conflict",
    "excel_limit": "too_many_rows",
    "excluded_by_registry": "excluded_by_registry",
    "facet_binding_unsupported": "facet_binding_unsupported",
    "facet_not_available": "facet_not_available",
    "facet_probe_ceiling": "scope_too_broad",
    "frame_too_large": "too_many_rows",
    "frame_unavailable": "version_expired",
    "identity_collision": "internal_error",
    "identity_quarantined": "identity_quarantined",
    "internal_error": "internal_error",
    "invalid_role_ref": "invalid_role_ref",
    "licence_not_redistributable": "licence_not_redistributable",
    "member_not_resolvable": "member_not_resolvable",
    "members_not_held": "member_not_resolvable",
    "method_not_allowed": "method_not_allowed",
    "no_member_asserts_bound_properties": "no_member_asserts_bound_properties",
    "no_member_has_data_at_place": "no_member_has_data_at_place",
    "node_not_held": "not_found",
    "not_found": "not_found",
    "only_alternate_has_data": "only_alternate_has_data",
    "op_spec_invalid": "request_invalid",
    "open_role_unavailable": "open_role_unavailable",
    "operation_not_found": "not_found",
    "option_target_invalid": "request_invalid",
    "parquet_size_bound": "too_many_rows",
    "payload_too_large": "payload_too_large",
    "population_empty": "population_empty",
    "provenance_unavailable": "provenance_unavailable",
    "query_too_long": "request_invalid",
    "rate_coverage_gap": "rate_coverage_gap",
    "recipe_not_declared": "recipe_not_declared",
    "request_invalid": "request_invalid",
    "requested_option_unavailable": "requested_option_unavailable",
    "resource_exhausted": "resource_exhausted",
    "role_incompatible": "role_incompatible",
    "role_signature_incompatible": "role_signature_incompatible",
    "rollup_not_summable": "rollup_not_summable",
    "schema_invalid": "request_invalid",
    "scope_too_broad": "scope_too_broad",
    "service_unavailable": "service_unavailable",
    "snapshot_not_found": "not_found",
    "snapshot_revoked": "version_withdrawn",
    "spec_id_mismatch": "request_invalid",
    "spec_not_exportable": "scope_too_broad",
    "spec_not_found": "dataset_unknown",
    "timeout": "deadline_exceeded",
    "unit_request_unsupported": "unit_request_unsupported",
    "upstream_error": "upstream_error",
    "upstream_version_changed": "upstream_version_changed",
    "write_refused": "forbidden",
    "write_token_invalid": "forbidden",
    "write_token_required": "unauthenticated",
}

# Every current code the code table retires. No `/v2` route answers one.
RETIRED_V1_CODES: frozenset[str] = frozenset(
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

# The retired codes the build core still classifies, with the v2 code of their condition. A
# build reads no pivot or column selection, so those codes are request faults if one reaches it.
RETIRED_BUILD_CODES: Mapping[str, str] = {
    "capability_unavailable": "request_invalid",
    "column_not_droppable": "request_invalid",
    "column_unknown": "request_invalid",
    "definition_not_reproducible": "role_signature_incompatible",
    "excel_illegal_character": "request_invalid",
    "over_ceiling": "too_many_rows",
    "pivot_not_homogeneous": "request_invalid",
    "pivot_not_unique": "request_invalid",
    "pivot_over_cell_cap": "too_many_rows",
    "pivot_over_column_cap": "too_many_rows",
}


def v2_code(code: str) -> str:
    """The `/v2` code of `code`, as the module docstring describes."""
    mapped = V1_TO_V2.get(code) or RETIRED_BUILD_CODES.get(code)
    if mapped is not None:
        return mapped
    if code in code_rules():
        return code
    logger.error("v2: problem code %r has no v2 code; it answers %s", code, FALLBACK_CODE)
    return FALLBACK_CODE


def _text(stored: Mapping[str, object], key: str) -> str | None:
    value = stored.get(key)
    return value if isinstance(value, str) else None


_REQUEST_MEMBERS = ("method", "href", "body", "body_schema")
"""The members of the contract's `NextRequest`. A stored entry may hold others."""


def _next_requests(
    stored: Mapping[str, object], *, job_id: str | None
) -> list[Mapping[str, Any]] | None:
    """The stored `next` items that are ready requests or marked templates. A row stored before
    that rule can hold an item that is neither, which is left out and logged."""
    value = stored.get("next")
    if not isinstance(value, list):
        return None
    items: list[Mapping[str, Any]] = []
    for entry in value:
        if not isinstance(entry, Mapping):
            continue
        try:
            items.append(
                check_next_request({key: entry[key] for key in _REQUEST_MEMBERS if key in entry})
            )
        except ValueError:
            logger.warning(
                "v2: a stored next item is not a ready request and is left out",
                extra={"job_id": job_id, "next_item": dict(entry)},
            )
    return items or None


def _params(stored: Mapping[str, object]) -> Mapping[str, Any] | None:
    value = stored.get("params")
    return value if isinstance(value, Mapping) else None


def stored_problem(
    stored: Mapping[str, object] | None, *, job_id: str | None = None
) -> ProblemError:
    """The `/v2` problem for a stored or classified problem body, as the module docstring
    describes. A body with no code, or one whose code falls back, answers `internal_error`
    with none of the body's members. `job_id` names the job whose row holds the body in the
    log line of a `next` item left out."""
    stored = stored or {}
    raw = _text(stored, "code")
    code = FALLBACK_CODE if raw is None else v2_code(raw)
    if code == FALLBACK_CODE and raw != FALLBACK_CODE:
        return ProblemError(FALLBACK_CODE, detail="The build failed.")
    cause = _text(stored, "cause")
    if code == DERIVE_STEP and raw != DERIVE_STEP:
        cause = raw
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
    "DERIVE_STEP",
    "DERIVE_STEP_CODES",
    "FALLBACK_CODE",
    "RETIRED_BUILD_CODES",
    "RETIRED_V1_CODES",
    "V1_TO_V2",
    "error_body",
    "stored_problem",
    "v2_code",
]
