"""Shared refusal renderers for assembler errors and FastAPI request validation.
Request validation runs before route handlers, so the surface composes its classifier outside
any individual door.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from types import MappingProxyType

from fastapi.exceptions import RequestValidationError

from dfo_apis.presentation.wire.codes import retryable_for
from dfo_data_tools.assembler.core.errors import BindingInvalid
from dfo_data_tools.assembler.core.ports import FRAME_UNAVAILABLE_OUTCOME, FrameUnavailable
from dfo_data_tools.platform.wire.codes import RegisteredLimitName
from dfo_data_tools.platform.wire.problem import (
    Alternative,
    Cause,
    ProblemIssue,
    ProblemSpec,
)
from dfo_data_tools.platform.wire.validation import validation_problem

__all__ = [
    "EXPIRED_FRAME_FIX",
    "binding_invalid_spec",
    "frame_unavailable_spec",
    "refused",
    "request_validation_spec",
    "retry_after_headers",
]

SHARE_STATUSES: Mapping[str, int] = MappingProxyType(
    {
        "allowance_exhausted": 429,
        "binding_invalid": 400,
        "constraint_violation": 400,
        "edit_conflict": 409,
        "frame_expired": 410,
        "frame_not_served": 404,
        "frame_unavailable": 404,
        "internal_error": 500,
        "not_found": 404,
        "payload_too_large": 413,
        "release_mismatch": 503,
        "request_invalid": 400,
        "resource_exhausted": 400,
        "schema_invalid": 400,
        "service_unavailable": 503,
        "share_id_taken": 409,
        "share_not_convertible": 409,
        "version_required": 409,
        "write_token_invalid": 403,
        "write_token_required": 403,
    }
)
"""The status of each code a share operation refuses with."""


def refused(
    code: str,
    *,
    retryable: bool,
    detail: str | None = None,
    pointer: str | None = None,
    alternatives: list[Alternative] | None = None,
    truncated: bool = False,
    issues: list[ProblemIssue] | None = None,
    cause: Cause | None = None,
    constraint_id: str | None = None,
    limit_name: RegisteredLimitName | None = None,
    headers: Mapping[str, str] | None = None,
    log: str | None = None,
    log_level: int = logging.ERROR,
) -> ProblemSpec:
    """`code`'s problem at its status in `SHARE_STATUSES`.

    Raises:
        LookupError: The table names no status for `code`.
    """
    return ProblemSpec(
        status=SHARE_STATUSES[code],
        code=code,
        retryable=retryable,
        detail=detail,
        pointer=pointer,
        alternatives=alternatives,
        truncated=truncated,
        issues=issues,
        cause=cause,
        constraint_id=constraint_id,
        limit_name=limit_name,
        headers=headers,
        log=log,
        log_level=log_level,
    )


def binding_invalid_spec(exc: BindingInvalid) -> ProblemSpec:
    """Render legal values as alternatives, using labels when available. A structural facet
    failure adds one issue per dimension.
    """
    issues = None
    if exc.structural_view is not None:
        issues = [
            ProblemIssue(
                axis=dimension.name,
                alternatives=[
                    Alternative(ref=value, label=exc.labels.get(value, value))
                    for value in dimension.values
                ],
                truncated=dimension.truncated,
            )
            for dimension in exc.structural_view.dimensions
        ]
    return refused(
        "binding_invalid",
        detail=exc.detail,
        pointer=exc.pointer,
        alternatives=[
            Alternative(ref=value, label=exc.labels.get(value, value)) for value in exc.legal_values
        ]
        or None,
        truncated=exc.truncated,
        issues=issues,
        retryable=retryable_for("binding_invalid"),
    )


# The reasons that name a fault to look into: every one that is no frame state but `busy`, which
# is ordinary load, and a stored artefact failing its digest. The frame store logs
# `missing_rendering` where bytes do not decode.
_LOGGED_REASONS: frozenset[str] = (
    frozenset(
        reason
        for reason, (code, _, _) in FRAME_UNAVAILABLE_OUTCOME.items()
        if code != "frame_unavailable"
    )
    - {"busy"}
) | {"digest_mismatch"}


# An expired frame aged out of the working tier. A card made on it draws again from current
# data, which a fetch of its ref with latest=True returns.
EXPIRED_FRAME_FIX = (
    "the frame aged out of the 30-day working tier; fetch its ref with latest=True, as "
    "dfo.fetch(..., latest=True) does, to draw from current data"
)


def frame_unavailable_spec(exc: FrameUnavailable) -> ProblemSpec:
    """The refusal `FRAME_UNAVAILABLE_OUTCOME` gives `exc.reason`, with the reason as
    `cause.code`, so a client tells a frame it can rebuild from one taken down. An expired frame's detail ends with `EXPIRED_FRAME_FIX`."""
    code, retryable, _ = FRAME_UNAVAILABLE_OUTCOME[exc.reason]
    detail = f"{exc.detail}; {EXPIRED_FRAME_FIX}" if exc.reason == "expired" else exc.detail
    return refused(
        code,
        detail=detail,
        retryable=retryable,
        cause=Cause(code=exc.reason),
        headers=None if exc.retry_after_s is None else retry_after_headers(exc.retry_after_s),
        log=(
            f"Frame refused for reason {exc.reason}: {exc.detail}"
            if exc.reason in _LOGGED_REASONS
            else None
        ),
    )


def retry_after_headers(seconds: float) -> dict[str, str]:
    return {"Retry-After": str(math.ceil(seconds))}


def request_validation_spec(exc: BaseException) -> ProblemSpec | None:
    """Return the platform validation spec, or `None` for other exceptions. Malformed requests
    inherit `retryable=False`."""
    if not isinstance(exc, RequestValidationError):
        return None
    return validation_problem(exc)
