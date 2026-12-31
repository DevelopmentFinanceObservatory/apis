"""Classify conversion refusals raised while planning a mint or definition materialisation.

Recipe and rate-coverage errors return 422 with their shared `cause` extension. Non-currency
units return 422 without it. The classifier preserves the status and code of each. An invalid
rate table returns `request_invalid`, where Search answers it with the exception's own
`capability_unavailable`. The binding comes from the stored identity, so the refusal has no
pointer.
"""

from __future__ import annotations

from dfo_data_tools.materialise.rates.rate_tables import RateTableInvalidError
from dfo_data_tools.materialise.rates.recipes import (
    NonCurrencyUnitError,
    RateCoverageGapError,
    RecipeNotDeclaredError,
    cause_from_recipe_error,
)
from dfo_data_tools.platform.wire.problem import ProblemSpec


def classify_conversion_exception(exc: BaseException) -> ProblemSpec | None:
    """Return the error's status, code, and detail, plus `cause` where present. Otherwise return
    `None`.

    `RoleAxisNotDeclaredError` follows the `RecipeNotDeclaredError` arm and includes
    `role_undeclared`. Its status and code come from the exception's `MaterialisationError`
    attributes.
    """
    if isinstance(exc, (RecipeNotDeclaredError, RateCoverageGapError)):
        detail = exc.detail or str(exc)
        return ProblemSpec(
            status=exc.status,
            code=exc.code,
            detail=detail,
            retryable=False,
            cause=cause_from_recipe_error(exc),
        )
    if isinstance(exc, NonCurrencyUnitError):
        detail = exc.detail or str(exc)
        return ProblemSpec(
            status=exc.status,
            code=exc.code,
            detail=detail,
            retryable=False,
        )
    if isinstance(exc, RateTableInvalidError):
        detail = exc.detail or str(exc)
        return ProblemSpec(
            status=400,
            code="request_invalid",
            detail=detail,
            retryable=exc.retryable,
        )
    return None
