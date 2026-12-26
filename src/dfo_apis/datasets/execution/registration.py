"""Map registration failures for callers that write a definition."""

from __future__ import annotations

from dfo_spec_kit.identity import IdentityError

from dfo_apis.datasets.wire.refusals.classify import classify_datasets_refusal
from dfo_data_tools.platform.wire.problem import ProblemSpec


def classify_register_exception(exc: BaseException) -> ProblemSpec | None:
    """Map an identity document that fails schema validation, then any refusal."""
    if isinstance(exc, IdentityError):
        # This differs from `SpecIdMismatch`, where valid identity data hashes to another id.
        return ProblemSpec(status=400, code="request_invalid", detail=str(exc), retryable=False)
    return classify_datasets_refusal(exc)
