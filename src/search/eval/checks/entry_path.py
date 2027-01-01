"""`entry_path`: the parser runs for a raw question only. n/a where no parser observer exists."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from search.eval.cases import Case
from search.eval.checks.base import (
    NA,
    PASS,
    Result,
    ScoreContext,
    fail,
    problem_code,
    register,
    unverifiable,
)


@register("entry_path")
def entry_path(case: Case, response: Mapping[str, Any], ctx: ScoreContext) -> Result:
    if problem_code(response) is not None:
        return NA
    if ctx.parser_observer is None:
        return NA
    if ctx.parser_calls is None:
        return unverifiable("parser use was not observed for this request")
    if case.door == "raw_text":
        return PASS if ctx.parser_calls > 0 else fail("parser did not run for a raw question")
    return PASS if ctx.parser_calls == 0 else fail("parser ran for a pre-parsed request")
