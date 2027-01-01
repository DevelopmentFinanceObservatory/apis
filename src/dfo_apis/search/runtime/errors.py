"""Search engine refusal and infrastructure error types.

Input errors map to 4xx, infrastructure failures to 502 or 503. Semantic outcomes are answer parts,
not errors.
"""

from __future__ import annotations

import copy
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Self

import httpx
from fastapi.exceptions import RequestValidationError

from dfo_apis.stores.specs.v2 import FamilyUnplaced
from dfo_data_tools.datacommons.graph import errors as graph_errors
from dfo_data_tools.datacommons.sdmx.errors import SdmxClientError, SdmxTransportError
from dfo_data_tools.materialise.rates.rate_tables import RateTableInvalidError
from dfo_data_tools.materialise.vocabulary.errors import (
    UpstreamResponseError,
    UpstreamVersionChangedError,
)
from dfo_data_tools.platform.web import refusal
from dfo_data_tools.platform.wire.problem import (
    BACKPRESSURE_HEADERS,
    Alternative,
    Cause,
    ProblemSpec,
)
from dfo_data_tools.platform.wire.validation import (
    error_field_loc,
    pointer_for_error,
    validation_problem,
)


@dataclass(frozen=True, slots=True)
class RateGap:
    """What the conversion tables lack for a refused unit request, and what converts instead.
    `asked` and `accepted` are None at current prices.
    """

    unrated: Mapping[str, tuple[int, ...]]
    asked: int | None = None
    accepted: tuple[int, ...] | None = None
    window: tuple[int, int] | None = None
    window_base_year: int | None = None


def raise_if(error: Exception | None) -> None:
    """Raise `error` unless it is None.

    The caller passes the call and keeps no name: a frame referring to a raised error keeps every
    traceback frame alive until a collection.
    """
    if error is None:
        return
    try:
        raise error
    finally:
        del error


class EngineInputError(Exception):
    """Deterministic input refusal, HTTP 400 by default.

    Without `code` the wire gets `request_invalid` with generic detail, used for unknown shapes to
    prevent probing. `retryable` marks a refusal a later read can withdraw.
    """

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        status: int = 400,
        pointer: str | None = None,
        alternatives: list[Alternative] | None = None,
        cause: Cause | None = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.code = code
        self.status = status
        self.pointer = pointer
        self.alternatives = alternatives
        self.cause = cause

    def at_pointer(self, pointer: str) -> Self:
        """The copy has no traceback, so it keeps no frame alive."""
        moved = copy.copy(self)
        moved.pointer = pointer
        return moved


class EngineInfraError(Exception):
    """An LLM or graph failure. Propagate it to avoid false no-data results."""


class MintedQueryMismatch(Exception):
    """The engine read another dataset than the Spec would name. No refusal maps it, so it is an
    internal error.
    """

    def __init__(self, spec_id: str, *, members: list[str]) -> None:
        super().__init__(
            f"Dataset {spec_id} was read as another member query: {', '.join(members)} differ"
        )
        self.spec_id = spec_id
        self.members = members


ENGINE_INFRA_ERROR_EVENT = "search_engine_infra_error"
"""The apis stack's `search_engine_infra_error` log metric matches it."""


RATE_TABLE_REFUSALS = (
    RateTableInvalidError,
    UpstreamVersionChangedError,
)
"""Conversion-table failures that refuse the whole request; a degrading fan-out re-raises them."""

READ_DEADLINE_ERRORS = (TimeoutError, graph_errors.GraphDeadlineExceededError)
"""A graph deadline is also a `GraphReadError`, so test for these before catching that."""

UPSTREAM_READ_ERRORS = (
    UpstreamResponseError,
    graph_errors.GraphReadError,
    SdmxClientError,
)
"""Upstream failures of a materialise read past its retries; a preview counts them as failed reads.
"""


def classify_refusal(exc: BaseException) -> ProblemSpec | None:
    """The problem for `exc`, or None to defer to the platform. Logs nothing."""
    if isinstance(exc, EngineInputError):
        # Code-less routing failures keep a generic detail to prevent ID probing.
        code = exc.code if exc.code is not None else "request_invalid"
        detail = None if exc.code is None else str(exc)
        return ProblemSpec(
            status=exc.status,
            code=code,
            detail=detail,
            pointer=exc.pointer,
            alternatives=exc.alternatives,
            cause=exc.cause,
            retryable=exc.retryable,
        )
    if isinstance(exc, RATE_TABLE_REFUSALS):
        return ProblemSpec(
            status=exc.status,
            code=exc.code,
            detail=exc.detail,
            retryable=exc.retryable,
            log=f"Rate table refusal {exc.code}: {exc.detail}",
            log_level=logging.WARNING,
        )
    if isinstance(exc, FamilyUnplaced):
        return ProblemSpec(
            status=422,
            code="facet_not_available",
            retryable=False,
            detail=exc.detail,
            log=f"Answer placed in no dataset family: {exc}",
            log_level=logging.WARNING,
        )
    if isinstance(exc, EngineInfraError):
        # Upstream 4xx maps to 502, to tell it apart from transient failures.
        upstream_status = getattr(exc, "upstream_status", None)
        client_side = isinstance(upstream_status, int) and 400 <= upstream_status < 500
        problem = (
            ProblemSpec(status=502, code="upstream_error", retryable=True)
            if client_side
            else ProblemSpec(status=503, code="service_unavailable", retryable=True)
        )
        if isinstance(exc, QuestionUnread):
            problem = problem._replace(detail=exc.detail, headers=BACKPRESSURE_HEADERS)
        return problem._replace(
            log=f"Engine infrastructure error: {exc}",
            log_traceback=True,
            log_event=ENGINE_INFRA_ERROR_EVENT,
        )
    if isinstance(exc, RequestValidationError):
        problem = validation_problem(exc)
        errors = exc.errors()
        # Unsupported identity versions and recognised future facet axes are 422 too.
        if problem.code == "request_invalid":
            version_error = next(
                (
                    e
                    for e in errors
                    if error_field_loc(e)[-1:] == ["identity_version"]
                    or e.get("type") == "facet_axis_higher_schema_version"
                ),
                None,
            )
            if version_error is not None:
                problem = problem._replace(
                    code="unsupported_schema_version",
                    status=422,
                    pointer=pointer_for_error(exc, version_error),
                    detail=None,
                )
        return problem
    if isinstance(exc, TimeoutError):
        return refusal.render_timeout_refusal()._replace(log="Request hit its hard deadline")
    return None


class LLMInfraError(EngineInfraError):
    """An LLM transport, API or schema validation failure."""


SCHEMA_REFUSAL = "schema_refusal"
"""The pydantic error type of a deliberate schema refusal. That answer is the model's and cacheable;
other validation errors are infrastructure failures.
"""


class LLMOutputInvalid(LLMInfraError):
    """The schema cannot read the model's answer; another sample may fit."""

    def __init__(self, message: str, *, usage: dict | None = None) -> None:
        super().__init__(message)
        self.usage = usage


class QuestionUnread(EngineInfraError):
    """No reader gave a reading in time. `detail` is the sentence a caller reads."""

    detail = "The question could not be read this time. Ask it again, or word it another way."

    def __init__(self) -> None:
        super().__init__(self.detail)


class LLMOutputRefused(LLMOutputInvalid):
    """The schema refuses the answer on purpose. A caller whose schema does so may answer for it."""


class GraphInfraError(EngineInfraError):
    """Graph transport, status, JSON or timeout failure. `upstream_status` is None when unavailable."""

    def __init__(self, *args, upstream_status: int | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.upstream_status = upstream_status


class GraphReadFailure(GraphInfraError, graph_errors.GraphReadError):
    """A graph failure catchable as both `GraphInfraError` and `GraphReadError`."""

    def __init__(self, *args: object, upstream_status: int | None = None) -> None:
        Exception.__init__(self, *args)
        self.upstream_status = upstream_status


class GraphDeadlineFailure(GraphInfraError, graph_errors.GraphDeadlineExceededError):
    """A deadline failure, with no upstream status."""

    def __init__(self, *args: object, upstream_status: int | None = None) -> None:
        Exception.__init__(self, *args)
        self.upstream_status = upstream_status


def may_answer_later(exc: BaseException) -> bool:
    """Whether asking again may answer: a timeout, no response, 429 or 5xx, read from the cause
    chain.
    """
    link: BaseException | None = exc
    while link is not None:
        if isinstance(link, (*READ_DEADLINE_ERRORS, httpx.RequestError, SdmxTransportError)):
            return True
        # A Jev failure's cause is not in its chain.
        if isinstance(stated := getattr(link, "may_answer_later", None), bool):
            return stated
        # A Gemini error has its HTTP status as `code`.
        status = getattr(link, "upstream_status", None) or getattr(link, "code", None)
        if isinstance(link, httpx.HTTPStatusError):
            status = link.response.status_code
        if isinstance(status, int):
            return status == 429 or status >= 500
        link = link.__cause__
    return False


class RoleNotDeclaredError(Exception):
    """The requested role has no `observationProperties` edge; callers answer `role_incompatible`."""


class RoleSignatureError(Exception):
    """Role signatures conflict or exceed one mixer query."""


class FamilyNotResolvableError(Exception):
    """The mint refuses a family for a fault in one member, so Search answers nothing
    (`member_not_resolvable`).
    """


class MembershipTooBroadError(Exception):
    """A resubmit's family that the mint refuses as too broad: past the subject ceiling or the member
    cap. The resubmit answers the part `scope_too_broad`.
    """


class DefaultScopeIndexSourcedError(Exception):
    """A subject-only, index-sourced shape would take a default place scope, whose presence read may
    miss members. It refuses the request, or drops an alternate from the offer.
    """


class RoleEntityUnplaced(Exception):
    """Entity axes do not match the shape's declared roles."""


class GraphCapExceededError(graph_errors.GraphCapExceededError):
    """Decoded bytes exceeded the cap mid-read. `observed` is a lower bound on response size."""


class GroundingMiss(Exception):
    """The graph returned 200 without a node for the dcid."""

    def __init__(self, dcid: str, message: str = ""):
        self.dcid = dcid
        super().__init__(message or f"Node absent in graph: {dcid!r}")
