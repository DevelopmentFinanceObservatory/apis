"""Search engine refusal and infrastructure error types.

Input errors map to 4xx. Infrastructure failures propagate as 502/503 and count as
evaluation skips. A grounding miss means the graph returned 200 without a node.
Role-compatibility errors are separate from graph errors. Semantic outcomes return
`NoDataPart` or `UnsupportedPart`.

HTTP error bodies use the shared RFC 9457 `ProblemDetails` type from
`dfo_data_tools.platform.wire.problem`.
"""

from __future__ import annotations

import copy
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Self, TypeGuard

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

    `unrated` holds, for each currency the request reads a rate of, the years without one, by
    ISO code. `asked` is the base year of a constant-price request and `accepted` every other at
    which the same rows convert, in order, both None at current prices. `window` is the first
    and last years a narrower window converts, where the refused answer reads a whole window
    and that is what refuses it, and `window_base_year` the base year to name with it, None
    where `asked` serves."""

    unrated: Mapping[str, tuple[int, ...]]
    asked: int | None = None
    accepted: tuple[int, ...] | None = None
    window: tuple[int, int] | None = None
    window_base_year: int | None = None


def raise_if(error: Exception | None) -> None:
    """Raise `error`, unless it is None. A caller passes the call that made it and keeps no
    name for it: a raised error's traceback refers to each frame it passed, so a frame that
    also refers to the error keeps all of them, and the search's state, until a garbage
    collection."""
    if error is None:
        return
    try:
        raise error
    finally:
        del error


class EngineInputError(Exception):
    """Deterministic input refusal, HTTP 400 by default, separate from infrastructure errors.

    `message` is the text the caller reads, and a coded refusal serves it as the problem
    `detail`. `code` selects the registry entry. An omitted code falls back to
    `request_invalid` with the generic detail, which keeps the message off the wire.
    Unknown-shape routing refusals omit it to prevent shape probing. `status` sets the
    HTTP status. Optional `pointer`, `alternatives`, and `cause` map to problem-detail
    extensions. `retryable` marks a refusal a later read can withdraw, such as a member walk
    that left a candidate a later walk can settle
    (`dfo_data_tools.indexes.statvar_members.member_groups.MemberGroup.undismissed_rereadable`).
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
        """This refusal at `pointer`, with every other field the same. The copy has no
        traceback, so it holds no frame this one passed."""
        moved = copy.copy(self)
        moved.pointer = pointer
        return moved


class EngineInfraError(Exception):
    """LLM transport/schema or graph transport/status/JSON/timeout failure.

    Propagate these errors to avoid false no-data results.
    """


class MintedQueryMismatch(Exception):
    """An answer whose member query differs from that of the identity it is minted as
    (`ResubmitIdentityPayload.minted_as`): the engine read another dataset than the one the
    Spec would name, so it answers no Spec. `spec_id` is the dataset's id and `members` the
    identity members whose reading differs. No refusal maps it, so it is an internal error."""

    def __init__(self, spec_id: str, *, members: list[str]) -> None:
        super().__init__(
            f"Dataset {spec_id} was read as another member query: {', '.join(members)} differ"
        )
        self.spec_id = spec_id
        self.members = members


ENGINE_INFRA_ERROR_EVENT = "search_engine_infra_error"
"""The `event` field of the ERROR line a refused `EngineInfraError` logs, on the JSON routes
and the stream alike. The apis stack's `search_engine_infra_error` log metric matches it."""


RATE_TABLE_REFUSALS = (
    RateTableInvalidError,
    UpstreamVersionChangedError,
)
"""Conversion-table failures that refuse the whole request on every door: an
inadmissible table or base year (501 `capability_unavailable`) or a table version
that moved mid-load (503, retryable). `classify_refusal` maps them, and a
degrading fan-out re-raises them as it does `EngineInfraError`."""

READ_DEADLINE_ERRORS = (TimeoutError, graph_errors.GraphDeadlineExceededError)
"""A read that ran out of time: `TimeoutError` for SDMX and the request's own deadline, and
`GraphDeadlineExceededError` for the graph, `GraphDeadlineFailure` among them. A graph
deadline is also a `GraphReadError`, and often a `GraphInfraError`, so code that states why
it lost a read tests for these before it catches either."""

UPSTREAM_READ_ERRORS = (
    UpstreamResponseError,
    graph_errors.GraphReadError,
    SdmxClientError,
)
"""Upstream failures of a materialise read, graph or SDMX, past its own retries: a
graph read, a deadline the graph read crossed among them (`GraphDeadlineExceededError`),
an SDMX read, or an upstream answer materialise could not use. A preview read counts them
as failed reads and omits what they leave unread, beside `TimeoutError` for the shared
SDMX deadline (`observations.fetch`, `observations.bulk_conversion`). A crossed
deadline is stated as one (`READ_DEADLINE_ERRORS`)."""


def classify_refusal(exc: BaseException) -> ProblemSpec | None:
    """Search's one dispatch over `exc`, or `None` to defer to the platform. It logs nothing:
    a refusal that wants a line names it (`ProblemSpec.log`), which its reader logs
    (`dfo_data_tools.platform.wire.problem.log_problem`)."""
    if isinstance(exc, EngineInputError):
        # Code-less routing failures keep generic code and detail to prevent ID probing.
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
        # The materialise library refuses an inadmissible rate table with 501
        # `capability_unavailable` and a table version that moved mid-load with 503, retryable.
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
    if isinstance(exc, EngineInfraError) or graph_read_cut(exc):
        # Upstream 4xx responses (e.g. graph returned 404) map to 502 Bad Gateway
        # so callers can distinguish client-side upstream errors from transient failures.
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
        # The platform maps body errors to 400 and schema-version errors to 422. Search adds
        # a field-specific refinement below.
        problem = validation_problem(exc)
        errors = exc.errors()
        # Unsupported identity versions and recognised future facet axes also map to 422.
        # Match the nested field path or Pydantic error type. A top-level schema-version error
        # already maps to 422 in the platform.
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


def served_problem(exc: BaseException) -> ProblemSpec:
    """The refusal the route serves for `exc`, Search's else the platform's."""
    return classify_refusal(exc) or refusal.default_problem(exc)


class LLMInfraError(EngineInfraError):
    """LLM-specific infrastructure failure (transport, API error, schema validation)."""


SCHEMA_REFUSAL = "schema_refusal"
"""The pydantic error type of a rule a response schema refuses an answer on, raised as
`pydantic_core.PydanticCustomError(SCHEMA_REFUSAL, ...)`. Such an answer is the model's,
so it raises `LLMOutputRefused`, which a caller may answer for and the response cache
stores; any other validation error is an infrastructure failure."""


class LLMOutputInvalid(LLMInfraError):
    """The model answered, and its response schema cannot read the answer. Another sample may
    fit it, so a caller can ask again. `usage` is the call's token usage, `None` when the model
    reported none."""

    def __init__(self, message: str, *, usage: dict | None = None) -> None:
        super().__init__(message)
        self.usage = usage


class QuestionUnread(EngineInfraError):
    """No reader gave a usable reading of the question: the model's output did not fit the
    contract, and neither did a second sample. `detail` is the sentence a caller reads."""

    detail = "The question could not be read this time. Ask it again, or word it another way."

    def __init__(self) -> None:
        super().__init__(self.detail)


class LLMOutputRefused(LLMOutputInvalid):
    """The model answered with JSON its response schema refuses on purpose, such as a
    binding that names no value (`clients.llm_clients.SCHEMA_REFUSAL`). Gemini leaves the parsed
    response empty for it. A caller whose schema refuses an answer on purpose can answer
    for it. Every other caller sees an `LLMInfraError`."""


class GraphInfraError(EngineInfraError):
    """Graph transport, status, JSON, or timeout failure.

    `upstream_status` is `None` when unavailable. Upstream 4xx maps to 502.
    Other failures map to 503.
    """

    def __init__(self, *args, upstream_status: int | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.upstream_status = upstream_status


class GraphReadFailure(GraphInfraError, graph_errors.GraphReadError):
    """Graph failure caught as both `GraphInfraError` and `GraphReadError`.

    `upstream_status` is `None` for transport failures.
    """

    def __init__(self, *args: object, upstream_status: int | None = None) -> None:
        Exception.__init__(self, *args)
        self.upstream_status = upstream_status


class GraphDeadlineFailure(GraphInfraError, graph_errors.GraphDeadlineExceededError):
    """Deadline failure caught as both `GraphInfraError` and `GraphReadError`.

    The timeout has no upstream response status.
    """

    def __init__(self, *args: object, upstream_status: int | None = None) -> None:
        Exception.__init__(self, *args)
        self.upstream_status = upstream_status

    @classmethod
    def from_cut(cls, exc: graph_errors.GraphDeadlineExceededError) -> GraphDeadlineFailure:
        """Report a data-tools deadline failure as a Search infrastructure failure, cut where
        `exc` is."""
        if isinstance(exc, cls):
            return exc
        failure = cls(str(exc), upstream_status=exc.upstream_status)
        failure.read_budget_exhausted = exc.read_budget_exhausted
        failure.__cause__ = exc
        return failure


def graph_read_cut(exc: BaseException) -> TypeGuard[graph_errors.GraphDeadlineExceededError]:
    """Whether the transport cut the read before the caller's deadline."""
    return isinstance(exc, graph_errors.GraphDeadlineExceededError) and exc.read_budget_exhausted


def may_answer_later(exc: BaseException) -> bool:
    """Whether the read that failed with `exc` may answer when the same question is asked
    again: it ran out of time, got no response, or got a 429 or a 5xx. The cause chain is read
    to the first link that says which, since a wrapper can leave out the status. Every other
    failure, such as another 4xx, the front door's 403, a size cap or a malformed body, meets
    the same words each time."""
    link: BaseException | None = exc
    while link is not None:
        if isinstance(link, (*READ_DEADLINE_ERRORS, httpx.RequestError, SdmxTransportError)):
            return True
        # A Jev failure's cause is not in its chain, so it says so itself.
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
    """Requested role has no declared `observationProperties` edge.

    Separate from `GraphInfraError` so callers can return `role_incompatible`.
    Raised by SDMX client implementations.
    """


class RoleSignatureError(Exception):
    """Role signatures conflict or exceed one mixer query's capacity.

    Separate from `GraphInfraError`. Raised by SDMX clients and `group_roles`.
    """


class FamilyNotResolvableError(Exception):
    """The mint's member walk refuses a family for a fault in one of its members: a
    constraint with two values, a degenerate role arc, a member that is no `StatVar`. A
    resubmit's walk also raises it for a family it cannot settle: a query with no measured
    property, or a candidate its reads leave undismissed.

    Raised by `retrieval.bound_values.RoleClassWalks`. The mint refuses the identity
    `member_not_resolvable`, so Search answers nothing for it.
    """


class MembershipTooBroadError(Exception):
    """A resubmit's member walk meets a family the mint refuses as too broad: a filtered
    set past the subject ceiling, or more members than the member cap.

    Raised by `retrieval.bound_values.RoleClassWalks` in its resubmit mode. The resubmit
    answers the part `scope_too_broad`.
    """


class DefaultScopeIndexSourcedError(Exception):
    """A subject-only shape whose population the code index sources would take a default
    place scope.

    The default-scope presence read covers a shape's `sv_arc_facts`, and an index-sourced
    shape is probed over its index population, which can include members outside that read. Raised where the read's statistical variables are chosen
    (`region.place_context.default_scope_stat_vars`) for the shape being answered, the
    elected shape or the shape a resubmit posts, which refuses the request as the unhandled
    default (500 `internal_error`) before any member meets an unread `StatVar`, unless the
    elected answer leaves terms unmet and the part refuses `qualifier_not_bound` instead
    (`region.pipeline._run_phases`). An alternate
    in that position is dropped from the offer, and the answer proceeds without it
    (`region.phase_place_materialise._bind_alternates`).
    """


class RoleEntityUnplaced(Exception):
    """Entity axes do not match the shape's declared roles.

    Separate from `GraphInfraError` because this is a data compatibility refusal.
    Raised by `engine.shape.entities_by_role`.
    """


class GraphCapExceededError(graph_errors.GraphCapExceededError):
    """Decoded bytes exceeded `max_bytes` while reading, before facet parsing.

    `cap_kind` is `bytes`. `cap` is the configured limit, and `observed` is the
    consumed byte count at abort, a lower bound on response size. This caps the
    wire fetch. Callers apply row limits after fetch. Separate from
    `GraphInfraError`. Raised by `observation_facets_batch`.
    """


class GroundingMiss(Exception):
    """Graph returned 200 but the proposed dcid has no node.

    Grounding callers drop the dcid or return a no-data result.
    """

    def __init__(self, dcid: str, message: str = ""):
        self.dcid = dcid
        super().__init__(message or f"Node absent in graph: {dcid!r}")
