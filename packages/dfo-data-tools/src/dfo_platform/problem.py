"""RFC 9457 problem-details bodies and the `Envelope` that builds them.

`ProblemSpec` holds classified refusals as data. FastAPI loads only during response rendering.
"""

from __future__ import annotations

import http
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Annotated, NamedTuple

from pydantic import BaseModel, BeforeValidator, Field, TypeAdapter

from dfo_platform.cloud_logging import JSON_FIELDS_ATTR
from dfo_platform.codes import (
    CodeCatalogue,
    RegisteredLimitName,
    RetryMode,
    registered_status,
)
from dfo_platform.trace import get_trace_id

if TYPE_CHECKING:
    from fastapi.responses import JSONResponse

PROBLEM_JSON = "application/problem+json"


class Alternative(BaseModel):
    """A value the request could have used in place of the one it sent."""

    ref: str = Field(
        description="the value to send instead, such as a code, a graph id or a role name"
    )
    label: str = Field(description="a readable name for `ref`, for showing to a person")


class Cause(BaseModel):
    """Why a refusal fired, one level beneath its `code`. Only some codes carry a cause:
    `recipe_not_declared`, `rate_coverage_gap`, `operation_failed`, and the Presentation
    refusals of a frame that does not load."""

    code: str = Field(
        description=(
            "the reason beneath the refusal's own code. For a unit conversion it is a sub-cause "
            "such as `nominal_undeclared`, `recipe_undeclared` or `rate_missing`; for "
            "`operation_failed` it is the failed operation's own refusal code; for a "
            "Presentation refusal it is the reason the frame does not load. Look any of them "
            "up at `GET /codes/{code}`"
        )
    )
    entities: list[str] = Field(
        default_factory=list,
        max_length=10,
        description=(
            "the entities the cause concerns, as entity ids or `entity@year` keys, in request "
            "order and at most 10. Empty when the cause names no entity"
        ),
    )
    truncated: bool = Field(
        default=False,
        description="true when more than 10 entities matched and `entities` lists the first 10",
    )


class ProblemIssue(BaseModel):
    """One of several failures a single refusal reports, such as each invalid member of a
    request body. Its members mean what the same-named members of the problem body mean,
    scoped to this one failure, and each is left out when it does not apply."""

    # Every field defaults to None, and the envelope drops None members from the wire body.
    pointer: str | None = Field(
        default=None,
        description="a JSON Pointer (RFC 6901) to the request body member at fault, such as "
        "`/select`",
    )
    member: str | None = Field(
        default=None,
        description="the member this failure concerns, for a refusal scoped to one member",
    )
    axis: str | None = Field(
        default=None,
        description="the axis this failure concerns, such as `origin` or `destination`, for "
        "a refusal scoped to one axis",
    )
    alternatives: list[Alternative] | None = Field(
        default=None, description="values that would clear this failure, when the API knows any"
    )
    truncated: bool | None = Field(
        default=None,
        description="present with `alternatives`, and true when the list was cut at its cap",
    )
    code: str | None = Field(
        default=None,
        description="the machine-readable code of this failure, which `GET /codes/{code}` explains",
    )
    detail: str | None = Field(
        default=None,
        description="a readable explanation of this failure",
    )


class ProblemDetails(BaseModel):
    """The body of every error response, served as `application/problem+json`. It carries
    the RFC 9457 members `type`, `title`, `status` and `detail`, and the DFO members `code`,
    `retryable`, `trace_id` and `capability_version` on every response. The other members
    appear only on the refusals that define them and are left out otherwise. Branch on
    `code`, which stays stable, and show `detail` to a person, since its wording can
    change."""

    # Optional members default to None and leave the wire body through `to_json`, which dumps
    # with `exclude_none=True`.
    type: str = Field(
        description="a relative URL to the code's entry, `/codes/{code}`, which explains it"
    )
    title: str = Field(
        description="a short readable name for the code, the same on every response with this code"
    )
    status: int = Field(description="the HTTP status code of the response")
    detail: str = Field(description="a readable explanation of this occurrence")
    code: str = Field(
        description="the machine-readable code, stable across releases. "
        "`GET /codes/{code}` returns its definition"
    )
    pointer: str | None = Field(
        default=None,
        description="a JSON Pointer (RFC 6901) to the request body member at fault, such as "
        "`/select`, when one member caused the refusal",
    )
    alternatives: list[Alternative] | None = Field(
        default=None,
        description="values that would satisfy the request in place of the one sent, when "
        "the API knows any",
    )
    truncated: bool | None = Field(
        default=None,
        description="present with `alternatives`, and true when the list was cut at its cap",
    )
    issues: list[ProblemIssue] | None = Field(
        default=None,
        description="one entry per failure, for a refusal that reports several at once",
    )
    cause: Cause | None = Field(
        default=None,
        description="why the refusal fired, for the codes that carry a cause",
    )
    constraint_id: str | None = Field(
        default=None,
        description="a stable id for the rule the request broke, when the refusal names one",
    )
    ceiling_kind: str | None = Field(
        default=None,
        description=(
            "on an `over_ceiling` refusal, which ceiling the request crossed, one of "
            "`member_cardinality`, `candidate_window`, `rows` or `bytes`"
        ),
    )
    count: int | None = Field(
        default=None,
        description=(
            "on an `over_ceiling` refusal, how many the request needed, in the unit `ceiling_kind` "
            "names. Under `candidate_window` it counts the candidates the read returned, at "
            "most `cap`. Left out only when the count was not measured"
        ),
    )
    cap: int | None = Field(
        default=None,
        description=(
            "on an `over_ceiling` refusal, the ceiling `count` crossed, in the same unit. Under "
            "`candidate_window` it is the number of candidates the read was allowed"
        ),
    )
    limit_name: RegisteredLimitName | None = Field(
        default=None,
        description=(
            "on a `resource_exhausted` refusal, the limit the request crossed, such as "
            "`MAX_LINE_CHART_SERIES`"
        ),
    )
    retry_mode: RetryMode | None = Field(
        default=None,
        description=(
            "what to do next: `correct_and_retry` (change the request and send it again), "
            "`refresh_then_retry` (read the resource again, then retry), `retry_after_delay` "
            "(send the same request later, after any `Retry-After`) or `do_not_retry`. The "
            "Presentation API states it on every refusal. Other APIs leave it out"
        ),
    )
    trace_id: str = Field(
        description="the request's trace id, the same value as the `x-dfo-trace-id` response "
        "header. Quote it when reporting a problem"
    )
    capability_version: str = Field(
        description="a token for the contract of the API that answered, such as `dset_…` "
        "from Datasets or `plat_…` for a refusal the platform answers itself, outside any "
        "surface. It changes only when that contract's wire shape changes"
    )
    retryable: bool = Field(
        description="true when the same request may succeed if sent again, as after a "
        "timeout or an unavailable upstream. False when it fails again as sent, unless a "
        "`Retry-After` header names a time after which it can succeed"
    )

    def to_json(self) -> dict[str, object]:
        """This body's wire form: optional members omitted when absent (envelope rule)."""
        return self.model_dump(mode="json", exclude_none=True)


class UnregisteredCode(Exception):
    """Raised when `Envelope.details` receives an unregistered code.

    Every code rendered by an envelope must appear in its catalogue."""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(
            f"code {code!r} is not registered in this envelope's own catalogue. A "
            "surface's codes catalogue must contain every code it renders through "
            "Envelope.details/.response -- use merge_catalogues to build a view "
            "that also includes the platform's own catalogue if this code belongs "
            "there instead."
        )


def title_for_status(status: int) -> str:
    """The standard HTTP reason phrase for `status`, e.g. 404 -> "Not Found"."""
    try:
        return http.HTTPStatus(status).phrase
    except ValueError:
        return "Error"


class ProblemSpec(NamedTuple):
    """A classified refusal as data, ready for `Envelope.render`.

    Surface classifiers return this or `None` to defer to the platform default."""

    status: int
    code: str
    retryable: bool
    detail: str | None = None
    pointer: str | None = None
    alternatives: list[Alternative] | None = None
    truncated: bool = False
    issues: list[ProblemIssue] | None = None
    cause: Cause | None = None
    constraint_id: str | None = None
    ceiling_kind: str | None = None
    count: int | None = None
    cap: int | None = None
    limit_name: RegisteredLimitName | None = None
    retry_mode: RetryMode | None = None
    headers: Mapping[str, str] | None = None
    # What `log_problem` logs for a refusal a surface's classifier or admission check returns,
    # so both stay pure, with the classified exception's traceback when `log_traceback`, and
    # `log_event` as the line's `event` field, which a log metric matches whatever logger
    # writes the line. None reaches the wire or `to_canonical_data`.
    log: str | None = None
    log_level: int = logging.ERROR
    log_traceback: bool = False
    log_event: str | None = None

    def to_canonical_data(self) -> dict[str, object]:
        """Return JSON-safe fields, dumping nested models and sorting headers for stable hashes.

        `limit_name` and `retry_mode` are written only when set, so the hash of a spec naming
        neither is unchanged and an image without the members reads the row."""
        return {
            "status": self.status,
            "code": self.code,
            "retryable": self.retryable,
            "detail": self.detail,
            "pointer": self.pointer,
            "alternatives": (
                [a.model_dump(mode="json") for a in self.alternatives]
                if self.alternatives is not None
                else None
            ),
            "truncated": self.truncated,
            "issues": (
                [i.model_dump(mode="json") for i in self.issues]
                if self.issues is not None
                else None
            ),
            "cause": self.cause.model_dump(mode="json") if self.cause is not None else None,
            "constraint_id": self.constraint_id,
            "ceiling_kind": self.ceiling_kind,
            "count": self.count,
            "cap": self.cap,
            **({} if self.limit_name is None else {"limit_name": self.limit_name}),
            **({} if self.retry_mode is None else {"retry_mode": self.retry_mode}),
            "headers": dict(sorted(self.headers.items())) if self.headers is not None else None,
        }

    @classmethod
    def from_canonical_data(cls, data: Mapping[str, object]) -> ProblemSpec:
        """Rebuild the spec `to_canonical_data` dumped, validating every field.

        The exact inverse for every key that method writes. A key it does not write, or a
        value of the wrong type, raises `pydantic.ValidationError`. An absent key takes the
        field's default, so data dumped before a field existed still loads."""
        return _PROBLEM_SPEC_ADAPTER.validate_python(data)


_LOG_FIELDS = frozenset({"log", "log_level", "log_traceback", "log_event"})
"""The `ProblemSpec` fields `log_problem` reads, which `to_canonical_data` leaves out."""


def _without_log_fields(data: object) -> object:
    """`data`, refused if it names a field `to_canonical_data` does not write."""
    if isinstance(data, Mapping) and data.keys() & _LOG_FIELDS:
        raise ValueError("canonical problem data holds no log fields")
    return data


_PROBLEM_SPEC_ADAPTER: TypeAdapter[ProblemSpec] = TypeAdapter(
    Annotated[ProblemSpec, BeforeValidator(_without_log_fields)]
)


# The headers of a 503 that refuses a request because a pool or permit is full. A full pool
# refuses at once, and a running read or work thread frees within a request, so a client
# waits the shortest `Retry-After`, one second, before it retries.
BACKPRESSURE_HEADERS: Mapping[str, str] = MappingProxyType({"Retry-After": "1"})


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
    log_traceback: bool = False,
    log_event: str | None = None,
) -> ProblemSpec:
    """`code`'s problem at the status the code registry gives it on the bound endpoint, so a
    classifier cannot state one apart from the other.

    Raises:
        LookupError: The registry maps no one status for `code` there (`registered_status`).
    """
    return ProblemSpec(
        status=registered_status(code),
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
        log_traceback=log_traceback,
        log_event=log_event,
    )


def log_problem(
    spec: ProblemSpec,
    exc: BaseException | None,
    *,
    logger: logging.Logger,
    context: str | None,
) -> None:
    """Log the line `spec` names (`ProblemSpec.log`) at its level, after `context` when one is
    given, with `exc`'s traceback when `spec.log_traceback` and `spec.log_event` as its
    `event` field when it names one. A spec naming no line logs nothing. The request path calls this once per classified request, and a reader that
    classifies outside a request calls it itself."""
    if spec.log is None:
        return
    exc_info = exc if spec.log_traceback else None
    extra = None if spec.log_event is None else {JSON_FIELDS_ATTR: {"event": spec.log_event}}
    if context is None:
        logger.log(spec.log_level, "%s", spec.log, exc_info=exc_info, extra=extra)
    else:
        logger.log(spec.log_level, "%s: %s", context, spec.log, exc_info=exc_info, extra=extra)


class Refusal(Exception):
    """A refusal a surface renders as a problem from the attributes it carries.

    A subclass sets `code` and, when a retry can succeed, `retryable`. Every other member is
    absent by default, and an instance sets the ones it carries. `detail` falls back to the
    exception's message. The status is the code registry's for `code` on the endpoint the
    request's route serves (`registered_status`).
    `strip_pointer` removes the top-level pointer and every issue's pointer, for a route whose
    request has no body the pointers could name. A refusal with a `cause` extension renders
    through its surface's own classifier, since the materialise conversion refusals name their
    cause as a bare code.
    """

    code: str
    retryable: bool = False
    detail: str | None = None
    pointer: str | None = None
    alternatives: list[Alternative] | None = None
    truncated: bool = False
    issues: Sequence[ProblemIssue] | None = None
    constraint_id: str | None = None
    ceiling_kind: str | None = None
    count: int | None = None
    cap: int | None = None
    headers: Mapping[str, str] | None = None
    strip_pointer: bool = False


def classify_refusal(exc: BaseException) -> ProblemSpec | None:
    """Render a `Refusal` from its attributes, naming a log line with its traceback for a
    server-side one a retry cannot clear. `count` and `cap` belong to the ceiling extension and
    render only beside `ceiling_kind`. Return `None` for any other exception."""
    if not isinstance(exc, Refusal):
        return None
    status = registered_status(exc.code)
    server_fault = status >= http.HTTPStatus.INTERNAL_SERVER_ERROR and not exc.retryable
    pointer, issues = exc.pointer, list(exc.issues) if exc.issues else None
    if exc.strip_pointer:
        pointer = None
        issues = [issue.model_copy(update={"pointer": None}) for issue in issues or ()] or None
    ceiling = exc.ceiling_kind is not None
    return ProblemSpec(
        status=status,
        code=exc.code,
        retryable=exc.retryable,
        detail=exc.detail or str(exc),
        pointer=pointer,
        alternatives=exc.alternatives,
        truncated=exc.truncated,
        issues=issues,
        constraint_id=exc.constraint_id,
        ceiling_kind=exc.ceiling_kind,
        count=exc.count if ceiling else None,
        cap=exc.cap if ceiling else None,
        headers=exc.headers,
        log=f"Refusal {exc.code}: {exc}" if server_fault else None,
        log_traceback=server_fault,
    )


@dataclass(frozen=True)
class Envelope:
    """Build consistent problem-details bodies from a platform or surface catalogue."""

    catalogue: CodeCatalogue
    capability_version: str

    def title(self, code: str, status: int) -> str:
        """Return the catalogue title, or the standard HTTP phrase when absent."""
        entry = self.catalogue.get(code)
        return entry[0] if entry is not None else title_for_status(status)

    def detail(self, code: str, detail: str | None) -> str:
        """Use the supplied detail, catalogue default, or generic fallback, in that order."""
        if detail is not None:
            return detail
        entry = self.catalogue.get(code)
        return entry[1] if entry is not None else "Bad request"

    def details(
        self,
        *,
        status: int,
        code: str,
        detail: str | None = None,
        pointer: str | None = None,
        alternatives: list[Alternative] | None = None,
        truncated: bool = False,
        issues: list[ProblemIssue] | None = None,
        cause: Cause | None = None,
        constraint_id: str | None = None,
        ceiling_kind: str | None = None,
        count: int | None = None,
        cap: int | None = None,
        limit_name: RegisteredLimitName | None = None,
        retry_mode: RetryMode | None = None,
        retryable: bool,
    ) -> ProblemDetails:
        """Build one problem body. Raise `UnregisteredCode` for unknown codes.

        `truncated` is included only when `alternatives` is present."""
        if code not in self.catalogue:
            raise UnregisteredCode(code)
        return ProblemDetails(
            type=f"/codes/{code}",
            title=self.title(code, status),
            status=status,
            detail=self.detail(code, detail),
            code=code,
            pointer=pointer,
            alternatives=alternatives,
            truncated=(truncated if alternatives is not None else None),
            issues=issues,
            cause=cause,
            constraint_id=constraint_id,
            ceiling_kind=ceiling_kind,
            count=count,
            cap=cap,
            limit_name=limit_name,
            retry_mode=retry_mode,
            trace_id=get_trace_id(),
            capability_version=self.capability_version,
            retryable=retryable,
        )

    def response(
        self,
        *,
        status: int,
        code: str,
        detail: str | None = None,
        pointer: str | None = None,
        alternatives: list[Alternative] | None = None,
        truncated: bool = False,
        issues: list[ProblemIssue] | None = None,
        cause: Cause | None = None,
        constraint_id: str | None = None,
        ceiling_kind: str | None = None,
        count: int | None = None,
        cap: int | None = None,
        limit_name: RegisteredLimitName | None = None,
        retry_mode: RetryMode | None = None,
        retryable: bool,
        headers: Mapping[str, str] | None = None,
    ) -> JSONResponse:
        """Return `details()` as the non-2xx JSON response.

        Set `Cache-Control: no-store` because refusal statuses can be heuristically
        cacheable. Caller headers such as `Allow` are preserved. Any caller cache-control
        value is removed case-insensitively before setting `no-store`."""
        return self._problem_response(
            self.details(
                status=status,
                code=code,
                detail=detail,
                pointer=pointer,
                alternatives=alternatives,
                truncated=truncated,
                issues=issues,
                cause=cause,
                constraint_id=constraint_id,
                ceiling_kind=ceiling_kind,
                count=count,
                cap=cap,
                limit_name=limit_name,
                retry_mode=retry_mode,
                retryable=retryable,
            ),
            headers=headers,
        )

    def _problem_response(
        self, problem: ProblemDetails, *, headers: Mapping[str, str] | None
    ) -> JSONResponse:
        """`problem` as the non-2xx JSON response `response` documents."""
        from fastapi.responses import JSONResponse

        merged_headers = {
            key: value for key, value in (headers or {}).items() if key.lower() != "cache-control"
        }
        merged_headers["Cache-Control"] = "no-store"
        return JSONResponse(
            status_code=problem.status,
            content=problem.to_json(),
            media_type=PROBLEM_JSON,
            headers=merged_headers,
        )

    def problem(self, spec: ProblemSpec) -> ProblemDetails:
        """The body of a classified refusal, every field of `spec`, which a JSON failure and
        an SSE terminal error both carry."""
        return self.details(
            status=spec.status,
            code=spec.code,
            detail=spec.detail,
            pointer=spec.pointer,
            alternatives=spec.alternatives,
            truncated=spec.truncated,
            issues=spec.issues,
            cause=spec.cause,
            constraint_id=spec.constraint_id,
            ceiling_kind=spec.ceiling_kind,
            count=spec.count,
            cap=spec.cap,
            limit_name=spec.limit_name,
            retry_mode=spec.retry_mode,
            retryable=spec.retryable,
        )

    def render(self, spec: ProblemSpec) -> JSONResponse:
        """Render a classified refusal as the non-2xx JSON response."""
        return self._problem_response(self.problem(spec), headers=spec.headers)
