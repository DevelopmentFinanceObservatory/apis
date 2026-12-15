from __future__ import annotations

from dfo_data_tools.platform.wire.problem import ProblemSpec, Refusal

__all__ = [
    "RefreshRebuildFailed",
]


class RefreshRebuildFailed(Refusal):
    """The queued rebuild of the frame's dataset failed and will not be retried. Maps to
    non-retryable `internal_error` (500). `refusal_code` and `refusal` are the failed
    operation's, so a caller can branch on the refusal the rebuild met."""

    code = "internal_error"

    def __init__(
        self,
        *,
        operation_id: str,
        refusal_code: str | None,
        refusal: ProblemSpec | None = None,
    ) -> None:
        super().__init__(
            f"the queued rebuild {operation_id!r} failed with {refusal_code or 'no recorded code'}"
        )
        self.operation_id = operation_id
        self.refusal_code = refusal_code
        self.refusal = refusal
