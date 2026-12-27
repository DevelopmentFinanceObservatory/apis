"""``entry_path``: a parsed or dataset_resubmit request skips extraction, and says so.

Reads ``query_echo.extract_skipped``, which must be true. A raw_text case, and a problem
document (``base.problem_code``), are n/a.

A native answer has no such echo, so the parser's own count of the request is read: at least
one call for a raw question, none for a parsed one. A run with no parser observer, such as one
against a deployed app, cannot ask the question and reads n/a. One whose observer has no
count for the request is unverifiable.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from search.eval.cases import Case
from search.eval.checks import answer_view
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
    """The echo reports skipped extraction."""
    if problem_code(response) is not None:
        return NA
    if ctx.api_version == 2:
        if ctx.parser_observer is None:
            return NA
        if ctx.parser_calls is None:
            return unverifiable("parser use was not observed for this request")
        if case.door == "raw_text":
            return PASS if ctx.parser_calls > 0 else fail("parser did not run for a raw question")
        return PASS if ctx.parser_calls == 0 else fail("parser ran for a pre-parsed request")
    if case.door not in ("parsed", "dataset_resubmit"):
        return NA
    if answer_view.query_echo_extract_skipped(response, ctx) is not True:
        return fail(f"query_echo.extract_skipped is not true for door {case.door}")
    return PASS
