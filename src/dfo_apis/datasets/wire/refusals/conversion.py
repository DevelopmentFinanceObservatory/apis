"""Classify conversion refusals raised while planning a materialisation.

An invalid rate table returns `request_invalid`, where Search answers `capability_unavailable`. The
binding comes from the stored identity, so the refusal has no pointer.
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
