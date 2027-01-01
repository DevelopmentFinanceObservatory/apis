"""Platform refusal policy. The platform version hashes it, so this module stays below `app` and
`version` in the import graph.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from dfo_data_tools.platform.wire.problem import Envelope, ProblemSpec, title_for_status
from dfo_data_tools.platform.wire.validation import validation_problem

if TYPE_CHECKING:
    from fastapi.responses import JSONResponse


STATUS_CODE_MAP: dict[int, str] = {
    404: "not_found",
    405: "method_not_allowed",
}

CLIENT_ERROR_FALLBACK_CODE = "request_invalid"
SERVER_ERROR_FALLBACK_CODE = "internal_error"
CLIENT_ERROR_STATUS_LOW = 400
CLIENT_SERVER_BOUNDARY = 500


def code_for_status(status: int) -> str:
    if status in STATUS_CODE_MAP:
        return STATUS_CODE_MAP[status]
    if CLIENT_ERROR_STATUS_LOW <= status < CLIENT_SERVER_BOUNDARY:
        return CLIENT_ERROR_FALLBACK_CODE
    return SERVER_ERROR_FALLBACK_CODE


@dataclass(frozen=True)
class RefusalDefault:
    status: int
    code: str
    retryable: bool


TIMEOUT_DEFAULT = RefusalDefault(status=504, code="timeout", retryable=True)
UNHANDLED_DEFAULT = RefusalDefault(status=500, code="internal_error", retryable=False)

HTTP_EXCEPTION_DEFAULT_RETRYABLE = False


@dataclass(frozen=True)
class CodeNotFoundDefault:
    """Every field feeds `PLATFORM_CAPABILITY_VERSION`, the template included."""

    status: int
    code: str
    retryable: bool
    detail_template: str


CODE_NOT_FOUND_DEFAULT = CodeNotFoundDefault(
    status=404,
    code="code_not_found",
    retryable=False,
    detail_template="No registry entry exists for code {code!r}.",
)


def as_canonical_data() -> dict[str, object]:
    return {
        "status_code_map": {str(status): code for status, code in STATUS_CODE_MAP.items()},
        "client_error_fallback_code": CLIENT_ERROR_FALLBACK_CODE,
        "server_error_fallback_code": SERVER_ERROR_FALLBACK_CODE,
        "client_error_status_low": CLIENT_ERROR_STATUS_LOW,
        "client_server_boundary": CLIENT_SERVER_BOUNDARY,
        "timeout_default": {
            "status": TIMEOUT_DEFAULT.status,
            "code": TIMEOUT_DEFAULT.code,
            "retryable": TIMEOUT_DEFAULT.retryable,
        },
        "unhandled_default": {
            "status": UNHANDLED_DEFAULT.status,
            "code": UNHANDLED_DEFAULT.code,
            "retryable": UNHANDLED_DEFAULT.retryable,
        },
        "http_exception_default_retryable": HTTP_EXCEPTION_DEFAULT_RETRYABLE,
        "code_not_found_default": {
            "status": CODE_NOT_FOUND_DEFAULT.status,
            "code": CODE_NOT_FOUND_DEFAULT.code,
            "retryable": CODE_NOT_FOUND_DEFAULT.retryable,
            "detail_template": CODE_NOT_FOUND_DEFAULT.detail_template,
        },
    }


def render_timeout_refusal() -> ProblemSpec:
    return ProblemSpec(
        status=TIMEOUT_DEFAULT.status,
        code=TIMEOUT_DEFAULT.code,
        retryable=TIMEOUT_DEFAULT.retryable,
    )


def render_unhandled_refusal() -> ProblemSpec:
    return ProblemSpec(
        status=UNHANDLED_DEFAULT.status,
        code=UNHANDLED_DEFAULT.code,
        retryable=UNHANDLED_DEFAULT.retryable,
    )


def render_code_not_found_refusal(envelope: Envelope, *, code: str) -> JSONResponse:
    return envelope.response(
        status=CODE_NOT_FOUND_DEFAULT.status,
        code=CODE_NOT_FOUND_DEFAULT.code,
        detail=CODE_NOT_FOUND_DEFAULT.detail_template.format(code=code),
        retryable=CODE_NOT_FOUND_DEFAULT.retryable,
    )


def render_http_exception_refusal(
    *,
    status: int,
    detail: object,
    headers: Mapping[str, str] | None,
) -> ProblemSpec:
    """Only a string detail other than the HTTP reason phrase reaches the wire, since
    `ProblemDetails.detail` is a string.
    """
    code = code_for_status(status)
    rendered_detail = (
        detail if isinstance(detail, str) and detail != title_for_status(status) else None
    )
    return ProblemSpec(
        status=status,
        code=code,
        detail=rendered_detail,
        retryable=HTTP_EXCEPTION_DEFAULT_RETRYABLE,
        headers=headers,
    )


def default_problem(exc: BaseException) -> ProblemSpec:
    if isinstance(exc, RequestValidationError):
        return validation_problem(exc)
    if isinstance(exc, asyncio.TimeoutError):
        return render_timeout_refusal()
    if isinstance(exc, StarletteHTTPException):
        return render_http_exception_refusal(
            status=exc.status_code, detail=exc.detail, headers=exc.headers
        )
    return render_unhandled_refusal()


def classify_default(exc: BaseException) -> ProblemSpec:
    """`default_problem`, naming what to log. It logs nothing itself."""
    problem = default_problem(exc)
    if isinstance(exc, asyncio.TimeoutError):
        return problem._replace(log="Request timed out")
    if not isinstance(exc, DEFAULT_EXCEPTION_TYPES):
        return problem._replace(log=f"Unhandled platform error: {exc}", log_traceback=True)
    return problem


DEFAULT_EXCEPTION_TYPES: tuple[type[BaseException], ...] = (
    RequestValidationError,
    asyncio.TimeoutError,
    StarletteHTTPException,
)

DEFAULT_EXEMPLARS: tuple[BaseException, ...] = (
    RequestValidationError(
        errors=[
            {
                "type": "string_type",
                "loc": ("body", "exemplar_field"),
                "msg": "Input should be a valid string",
                "input": None,
            }
        ],
        body={"exemplar_field": None},
    ),
    RequestValidationError(
        errors=[
            {
                "type": "missing",
                "loc": ("query", "exemplar_query_param"),
                "msg": "Field required",
                "input": None,
            }
        ],
        body=None,
    ),
    RequestValidationError(
        errors=[
            {
                "type": "json_invalid",
                "loc": ("body", "exemplar_field"),
                "msg": "JSON decode error",
                "input": "not valid json",
            }
        ],
        body="not valid json",
    ),
    RequestValidationError(
        errors=[
            {
                "type": "literal_error",
                "loc": ("body", "schema_version"),
                "msg": "Input should be '1'",
                "input": "99",
            }
        ],
        body={"schema_version": "99"},
    ),
    TimeoutError(),
    StarletteHTTPException(status_code=404, detail="Not Found", headers=None),
    StarletteHTTPException(status_code=405, detail=None, headers={"Allow": "GET"}),
    StarletteHTTPException(
        status_code=405,
        detail=None,
        headers={"Allow": "GET, POST", "cache-control": "public, max-age=60"},
    ),
    StarletteHTTPException(status_code=403, detail="You may not do that here.", headers=None),
    StarletteHTTPException(status_code=301, detail=None, headers=None),
    RuntimeError("exemplar unhandled error"),
)
