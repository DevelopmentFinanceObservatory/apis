"""RFC 9457 problem details. FastAPI loads only when a response is rendered."""

from __future__ import annotations

import http
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Annotated, NamedTuple

from pydantic import BaseModel, BeforeValidator, Field, TypeAdapter

from dfo_data_tools.platform.telemetry.cloud_logging import JSON_FIELDS_ATTR
from dfo_data_tools.platform.telemetry.request_metrics import current_metrics
from dfo_data_tools.platform.telemetry.trace import get_trace_id
from dfo_data_tools.platform.wire.codes import (
    CodeCatalogue,
    RegisteredLimitName,
    registered_status,
)

if TYPE_CHECKING:
    from fastapi.responses import JSONResponse

PROBLEM_JSON = "application/problem+json"


class Alternative(BaseModel):
    """One value that would satisfy the request in place of what was posted."""

    ref: str = Field(description="the alternative's own reference (e.g. a code or id)")
    label: str = Field(description="the alternative's human-readable label")


class Cause(BaseModel):
    """The `cause` extension: why a refusal fired, beneath its own top-level
    `code` -- present only on a refusal that carries one (`recipe_not_declared`,
    `rate_coverage_gap`, `operation_failed`, or a Presentation refusal of a frame). On
    `operation_failed`, `code` is the failed operation's refusal code, and on a
    frame's refusal the reason the frame does not load. Mirrors `alternatives`/`truncated`'s
    own extension style: `entities` names what the cause concerns (entity or
    `entity@year` keys), capped, with `truncated` set when the cap cut items
    short.
    """

    code: str = Field(
        description=(
            "the cause code: a sub-cause such as nominal_undeclared, recipe_undeclared, or "
            "rate_missing, on operation_failed the failed operation's own refusal code, or on "
            "a Presentation refusal of a frame the reason the frame does not load"
        )
    )
    entities: list[str] = Field(
        default_factory=list,
        max_length=10,
        description=(
            "the entity or entity@year keys this cause concerns, in the order given, "
            "capped at 10; empty for a cause that names no entity"
        ),
    )
    truncated: bool = Field(
        default=False,
        description="true when the entities cap cut items short",
    )


class ProblemIssue(BaseModel):
    """One failure among several a single refusal can report at once.

    Each issue carries its own pointer, the member or axis it concerns, its
    own alternatives and truncation flag, and the machine code and message of
    the failure it stands for -- mirroring the same-named top-level
    ProblemDetails fields, but scoped to one entry among many.
    Fields default to None and are omitted from the wire body when absent
    (the envelope's omit-when-absent rule).
    """

    pointer: str | None = Field(
        default=None, description="a JSON Pointer into the request body naming the field at fault"
    )
    member: str | None = Field(
        default=None,
        description="the member this issue concerns, when the refusal is member-scoped",
    )
    axis: str | None = Field(
        default=None, description="the axis this issue concerns, when the refusal is axis-scoped"
    )
    alternatives: list[Alternative] | None = Field(
        default=None, description="values that would satisfy this issue, when known"
    )
    truncated: bool | None = Field(
        default=None,
        description="present iff alternatives is present; whether the cap cut items",
    )
    code: str | None = Field(
        default=None,
        description="the stable machine-readable code of the failure this issue stands for",
    )
    detail: str | None = Field(
        default=None,
        description="human-readable explanation of the failure this issue stands for",
    )


class ProblemDetails(BaseModel):
    """RFC 9457 problem-details body for every non-2xx response.

    Standard base fields (type, title, status, detail) plus the platform
    registry's stable extensions (code, pointer, alternatives, truncated,
    issues, constraint_id, limit_name, trace_id, capability_version, retryable).
    Optional members (pointer, alternatives, truncated, issues, constraint_id, limit_name)
    are omitted from the wire body when absent -- callers should serialize with
    ``model_dump(mode="json", exclude_none=True)``, which ``to_json`` does.
    """

    type: str = Field(description="a relative URI reference to the code's registry entry")
    title: str = Field(description="short, human-readable summary of the problem type")
    status: int = Field(description="the HTTP status code")
    detail: str = Field(description="human-readable explanation of this occurrence")
    code: str = Field(description="the stable machine-readable code from the platform registry")
    pointer: str | None = Field(
        default=None, description="a JSON Pointer into the request body naming the field at fault"
    )
    alternatives: list[Alternative] | None = Field(
        default=None, description="values that would satisfy this request, when known"
    )
    truncated: bool | None = Field(
        default=None,
        description="present iff alternatives is present; whether the cap cut items",
    )
    issues: list[ProblemIssue] | None = Field(
        default=None,
        description="one entry per failure, for a refusal code that reports several at once",
    )
    cause: Cause | None = Field(
        default=None,
        description="why the refusal fired, for the codes that carry one -- omitted otherwise",
    )
    constraint_id: str | None = Field(
        default=None,
        description="the machine-keyable id of the constraint this refusal violates, when known",
    )
    ceiling_kind: str | None = Field(
        default=None,
        description=(
            "for over_ceiling: which ceiling was crossed -- member_cardinality, "
            "candidate_window, rows, or bytes"
        ),
    )
    count: int | None = Field(
        default=None,
        description=(
            "for over_ceiling: the observed count, in ceiling_kind's own unit, that crossed "
            "cap -- omitted only when the count itself is unmeasured, never when it is "
            "merely large. Under candidate_window it is the candidates the read actually "
            "returned, at most cap: a read that fills its window returns exactly cap, and "
            "one that stops early on a surviving continuation token returns fewer"
        ),
    )
    cap: int | None = Field(
        default=None,
        description=(
            "for over_ceiling: the ceiling, in ceiling_kind's own unit, that count crossed. "
            "Under candidate_window it is the candidate window the read was allowed"
        ),
    )
    limit_name: RegisteredLimitName | None = Field(
        default=None,
        description=(
            "for resource_exhausted: the name of the limit the request crossed, such as "
            "MAX_LINE_CHART_SERIES"
        ),
    )
    trace_id: str = Field(
        description="this request's trace_id, shared with diagnostics and the SSE done event"
    )
    capability_version: str = Field(
        description="the deployment capability version that produced this response"
    )
    retryable: bool = Field(description="whether retrying the same request might succeed")

    def to_json(self) -> dict[str, object]:
        return self.model_dump(mode="json", exclude_none=True)


class UnregisteredCode(Exception):
    """A code rendered by an envelope is not in its catalogue."""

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
    try:
        return http.HTTPStatus(status).phrase
    except ValueError:
        return "Error"


class ProblemSpec(NamedTuple):
    """A classified refusal as data. A surface classifier returns `None` to defer to the platform
    default.
    """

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
    headers: Mapping[str, str] | None = None
    # For `log_problem`, so classifiers stay pure. `log_event` is what a log metric matches. None
    # reaches the wire.
    log: str | None = None
    log_level: int = logging.ERROR
    log_traceback: bool = False
    log_event: str | None = None

    def to_canonical_data(self) -> dict[str, object]:
        """`limit_name` is written only when set, so the hash of a spec without one is unchanged."""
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
            "headers": dict(sorted(self.headers.items())) if self.headers is not None else None,
        }

    @classmethod
    def from_canonical_data(cls, data: Mapping[str, object]) -> ProblemSpec:
        """Raises `pydantic.ValidationError` for an unwritten key or a wrong type. An absent key
        takes its default, so older data still loads.
        """
        return _PROBLEM_SPEC_ADAPTER.validate_python(data)


_LOG_FIELDS = frozenset({"log", "log_level", "log_traceback", "log_event"})


def _without_log_fields(data: object) -> object:
    if isinstance(data, Mapping) and data.keys() & _LOG_FIELDS:
        raise ValueError("canonical problem data holds no log fields")
    return data


_PROBLEM_SPEC_ADAPTER: TypeAdapter[ProblemSpec] = TypeAdapter(
    Annotated[ProblemSpec, BeforeValidator(_without_log_fields)]
)


# A full pool refuses at once and frees within a request, so a client waits the shortest time.
BACKPRESSURE_HEADERS: Mapping[str, str] = MappingProxyType({"Retry-After": "1"})


def log_problem(
    spec: ProblemSpec,
    exc: BaseException | None,
    *,
    logger: logging.Logger,
    context: str | None,
) -> None:
    if (metrics := current_metrics.get()) is not None:
        metrics.fields["problem_code"] = spec.code
        if spec.cause is not None:
            metrics.fields["cause_code"] = spec.cause.code
    if spec.log is None:
        return
    exc_info = exc if spec.log_traceback else None
    extra = None if spec.log_event is None else {JSON_FIELDS_ATTR: {"event": spec.log_event}}
    if context is None:
        logger.log(spec.log_level, "%s", spec.log, exc_info=exc_info, extra=extra)
    else:
        logger.log(spec.log_level, "%s: %s", context, spec.log, exc_info=exc_info, extra=extra)


class Refusal(Exception):
    """A refusal a surface renders as a problem from the attributes it includes.

    A subclass sets `code` and, when a retry can succeed, `retryable`. Every other member is
    absent by default, and an instance sets the ones it includes. `detail` falls back to the
    exception's message. The status is the code registry's for `code` (`registered_status`).
    `strip_pointer` removes the top-level pointer and every issue's pointer, for a route whose
    request has no body the pointers could name. A refusal with a `cause` extension renders
    through its surface's classifier, since the materialise conversion refusals name their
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
    """`count` and `cap` render only beside `ceiling_kind`."""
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
    catalogue: CodeCatalogue
    capability_version: str

    def title(self, code: str, status: int) -> str:
        entry = self.catalogue.get(code)
        return entry[0] if entry is not None else title_for_status(status)

    def detail(self, code: str, detail: str | None) -> str:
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
        retryable: bool,
    ) -> ProblemDetails:
        """`truncated` is included only with `alternatives`.

        Raises:
            UnregisteredCode: `code` is not in the catalogue.
        """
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
        retryable: bool,
        headers: Mapping[str, str] | None = None,
    ) -> JSONResponse:
        """Sets `Cache-Control: no-store`, replacing any caller value, since refusal statuses can be
        heuristically cacheable.
        """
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
                retryable=retryable,
            ),
            headers=headers,
        )

    def _problem_response(
        self, problem: ProblemDetails, *, headers: Mapping[str, str] | None
    ) -> JSONResponse:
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
        """The body a JSON failure and an SSE terminal error both include."""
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
            retryable=spec.retryable,
        )

    def render(self, spec: ProblemSpec) -> JSONResponse:
        return self._problem_response(self.problem(spec), headers=spec.headers)
