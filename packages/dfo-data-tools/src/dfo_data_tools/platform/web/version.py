"""Fingerprint of platform-owned responses, separate from each surface's token.

The hash covers policy data, the problem schema, platform codes and sampled rendered outcomes. A
wire change outside the samples does not move it. App-level dispatch is excluded, since `app`
imports this token and including it would create a cycle.

`HTTPStatus` phrases depend on the Python version, so the runtime is pinned.
"""

from __future__ import annotations

import asyncio
import contextvars
import hashlib
import json
import logging
from collections.abc import Mapping

from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from dfo_data_tools.platform.telemetry.trace import set_trace_id
from dfo_data_tools.platform.web import refusal
from dfo_data_tools.platform.wire.codes import (
    PLATFORM_CODE_CATALOGUE,
    CodeCatalogue,
)
from dfo_data_tools.platform.wire.problem import Alternative, Envelope, ProblemDetails, ProblemIssue
from dfo_data_tools.platform.wire.schema_annotations import strip_schema_annotations

# Fixed values keep hashes independent of the request and of the token being computed.
_EXEMPLAR_TRACE_ID = "0" * 32
_EXEMPLAR_CAPABILITY_VERSION = "plat_exemplar_placeholder"


def refusal_body_exemplars(
    catalogue: CodeCatalogue, *, capability_version: str, status: int
) -> dict[str, dict[str, object]]:
    return contextvars.copy_context().run(
        _render_body_exemplars, catalogue, capability_version, status
    )


def _render_body_exemplars(
    catalogue: CodeCatalogue, capability_version: str, status: int
) -> dict[str, dict[str, object]]:
    """Populates every optional field on the first code, which puts their wire names in the hash."""
    set_trace_id(_EXEMPLAR_TRACE_ID)
    envelope = Envelope(catalogue=catalogue, capability_version=capability_version)
    sorted_codes = sorted(catalogue)
    exemplars: dict[str, dict[str, object]] = {}
    for index, code in enumerate(sorted_codes):
        if index == 0:
            problem = envelope.details(
                status=status,
                code=code,
                detail="exemplar detail",
                pointer="/exemplar/pointer",
                alternatives=[Alternative(ref="exemplar-ref", label="exemplar-label")],
                truncated=True,
                issues=[
                    ProblemIssue(
                        pointer="/exemplar/issue-pointer",
                        member="exemplar-member",
                        axis="exemplar-axis",
                        alternatives=[Alternative(ref="issue-ref", label="issue-label")],
                        truncated=False,
                        code=code,
                        detail="exemplar issue detail",
                    )
                ],
                retryable=True,
            )
        else:
            problem = envelope.details(status=status, code=code, retryable=False)
        exemplars[code] = problem.to_json()
    return exemplars


def _response_headers_digest_input(response: JSONResponse) -> dict[str, str]:
    return {
        key.lower(): value
        for key, value in sorted(response.headers.items())
        if key.lower() != "content-length"
    }


def _rendered_response_digest_input(response: JSONResponse) -> dict[str, object]:
    return {
        "body": json.loads(bytes(response.body)),
        "headers": _response_headers_digest_input(response),
    }


def _render_response_exemplars(catalogue: CodeCatalogue) -> list[dict[str, str]]:
    """Pins `Envelope.response`'s header merge and `no-store` precedence."""
    envelope = Envelope(catalogue=catalogue, capability_version=_EXEMPLAR_CAPABILITY_VERSION)
    bare = envelope.response(status=400, code="request_invalid", retryable=False)
    merged = envelope.response(
        status=405,
        code="method_not_allowed",
        retryable=False,
        headers={"Allow": "GET, POST", "cache-control": "public, max-age=60"},
    )
    return [_response_headers_digest_input(bare), _response_headers_digest_input(merged)]


def _render_code_not_found_exemplar(catalogue: CodeCatalogue) -> dict[str, object]:
    envelope = Envelope(catalogue=catalogue, capability_version=_EXEMPLAR_CAPABILITY_VERSION)
    return _rendered_response_digest_input(
        refusal.render_code_not_found_refusal(envelope, code="exemplar_unknown_code")
    )


# Starlette turns `None` into the status phrase, and FastAPI accepts structured details despite the
# `str | None` annotation.
_HTTP_EXCEPTION_DIRECT_CALL_INPUTS: tuple[tuple[int, object, Mapping[str, str] | None], ...] = (
    (503, None, None),  # detail absent
    (403, {"reason": "denied"}, None),  # structured dict detail
    (422, ["a", "b"], None),  # structured list detail
)


def _render_http_exception_exemplars(catalogue: CodeCatalogue) -> list[dict[str, object]]:
    envelope = Envelope(catalogue=catalogue, capability_version=_EXEMPLAR_CAPABILITY_VERSION)
    exemplars: list[dict[str, object]] = []
    for status, detail, headers in _HTTP_EXCEPTION_DIRECT_CALL_INPUTS:
        spec = refusal.render_http_exception_refusal(status=status, detail=detail, headers=headers)
        exemplars.append(_rendered_response_digest_input(envelope.render(spec)))
    return exemplars


def _render_default_classification_exemplars(catalogue: CodeCatalogue) -> list[dict[str, object]]:
    envelope = Envelope(catalogue=catalogue, capability_version=_EXEMPLAR_CAPABILITY_VERSION)
    return [
        _rendered_response_digest_input(envelope.render(refusal.classify_default(exc)))
        for exc in refusal.DEFAULT_EXEMPLARS
    ]


class _SyntheticValidationTimeoutException(RequestValidationError, asyncio.TimeoutError):
    def __init__(self) -> None:
        RequestValidationError.__init__(
            self,
            errors=[
                {
                    "type": "missing",
                    "loc": ("body", "field"),
                    "msg": "Field required",
                    "input": None,
                }
            ],
            body={"field": None},
        )


class _SyntheticValidationHttpException(RequestValidationError, StarletteHTTPException):
    def __init__(self) -> None:
        RequestValidationError.__init__(
            self,
            errors=[
                {
                    "type": "missing",
                    "loc": ("body", "field"),
                    "msg": "Field required",
                    "input": None,
                }
            ],
            body={"field": None},
        )
        StarletteHTTPException.__init__(
            self, status_code=422, detail="synthetic dispatch-order fixture"
        )


class _SyntheticTimeoutHttpException(asyncio.TimeoutError, StarletteHTTPException):
    def __init__(self) -> None:
        StarletteHTTPException.__init__(
            self, status_code=504, detail="synthetic dispatch-order fixture"
        )


# One fixture per pair of classifier branches pins their `isinstance` order. The `TimeoutError`
# subclasses take no arguments, since `OSError.__new__` dispatches on them.
_DISPATCH_ORDER_EXEMPLARS: tuple[BaseException, ...] = (
    _SyntheticValidationTimeoutException(),
    _SyntheticValidationHttpException(),
    _SyntheticTimeoutHttpException(),
)


def _render_dispatch_order_exemplars(catalogue: CodeCatalogue) -> list[dict[str, object]]:
    envelope = Envelope(catalogue=catalogue, capability_version=_EXEMPLAR_CAPABILITY_VERSION)
    return [
        _rendered_response_digest_input(envelope.render(refusal.classify_default(exc)))
        for exc in _DISPATCH_ORDER_EXEMPLARS
    ]


def _render_exemplars(catalogue: CodeCatalogue) -> dict[str, object]:
    set_trace_id(_EXEMPLAR_TRACE_ID)
    refusal_logger = logging.getLogger(refusal.__name__)
    previous_level = refusal_logger.level
    refusal_logger.setLevel(logging.CRITICAL + 1)
    try:
        return {
            "body_exemplars": _render_body_exemplars(catalogue, _EXEMPLAR_CAPABILITY_VERSION, 400),
            "response_header_exemplars": _render_response_exemplars(catalogue),
            "code_not_found_exemplar": _render_code_not_found_exemplar(catalogue),
            "default_classification_exemplars": _render_default_classification_exemplars(catalogue),
            "dispatch_order_exemplars": _render_dispatch_order_exemplars(catalogue),
            "http_exception_direct_call_exemplars": _render_http_exception_exemplars(catalogue),
        }
    finally:
        refusal_logger.setLevel(previous_level)


def compute_platform_capability_version(
    *,
    problem_details_schema: Mapping[str, object] | None = None,
    platform_codes: CodeCatalogue = PLATFORM_CODE_CATALOGUE,
    refusal_policy: Mapping[str, object] | None = None,
) -> str:
    """The inputs can be overridden to test that each moves the digest."""
    if problem_details_schema is None:
        problem_details_schema = ProblemDetails.model_json_schema()
    if refusal_policy is None:
        refusal_policy = refusal.as_canonical_data()

    exemplars = contextvars.copy_context().run(_render_exemplars, platform_codes)

    payload = {
        "problem_details_schema": strip_schema_annotations(problem_details_schema),
        "platform_codes": {code: list(entry) for code, entry in platform_codes.items()},
        "refusal_policy": refusal_policy,
        **exemplars,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
    return f"plat_{digest}"


PLATFORM_CAPABILITY_VERSION: str = compute_platform_capability_version()
