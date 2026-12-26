from __future__ import annotations

from dfo_apis.datasets.wire.refusals.classify import classify_datasets_refusal
from dfo_data_tools.platform.wire.problem import Cause, ProblemSpec


class OperationFailed(Exception):
    """A failed operation. Maps to `operation_failed` (500) with the stored refusal code as
    `cause.code`. `refusal` is the classified refusal a
    deterministic failure stored, whose detail, pointer, alternatives, issues, ceiling fields
    and cause entities the problem body includes. Without one the detail names the refusal
    code alone.

    Use the stored refusal's `retryable` flag when present. Otherwise use the row's flag.
    The row permits a new build after a takedown ends. The refusal tells the caller whether to
    retry now. Retrying while the version remains withdrawn would rebuild it on every request."""

    def __init__(
        self,
        *,
        operation_id: str,
        refusal_code: str | None,
        retryable: bool | None = None,
        refusal: ProblemSpec | None = None,
    ) -> None:
        self.operation_id = operation_id
        self.refusal_code = refusal_code
        self.retryable = bool(retryable) if refusal is None else refusal.retryable
        self.refusal = refusal
        detail = f"operation {operation_id!r} did not complete successfully"
        if refusal_code is not None:
            detail = f"{detail}: {refusal_code}"
        super().__init__(detail)


def classify_meta_exception(exc: BaseException) -> ProblemSpec | None:
    """Map a failed operation, replaying its stored refusal, then any refusal. Return `None` for
    every other type."""
    if isinstance(exc, OperationFailed):
        problem = ProblemSpec(
            status=500,
            code="operation_failed",
            detail=str(exc),
            retryable=exc.retryable,
            cause=None if exc.refusal_code is None else Cause(code=exc.refusal_code),
        )
        stored = exc.refusal
        if stored is None:
            return problem
        # The status, code and retryable flag stay the operation's. The stored refusal's code
        # is `cause.code`, beside the entities its cause names. Its status and its
        # cause code are not rendered.
        cause = problem.cause
        if cause is not None and stored.cause is not None:
            cause = cause.model_copy(
                update={"entities": stored.cause.entities, "truncated": stored.cause.truncated}
            )
        return problem._replace(
            cause=cause,
            detail=stored.detail if stored.detail is not None else problem.detail,
            pointer=stored.pointer,
            alternatives=stored.alternatives,
            truncated=stored.truncated,
            issues=stored.issues,
            constraint_id=stored.constraint_id,
            ceiling_kind=stored.ceiling_kind,
            count=stored.count,
            cap=stored.cap,
        )
    return classify_datasets_refusal(exc)
