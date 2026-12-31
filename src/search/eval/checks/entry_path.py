"""``entry_path``: a raw question runs the parser, and a parsed or dataset_resubmit one does not.

Reads the parser's own count of the request (``ScoreContext.parser_calls``): at least one call
for a raw question, none for a parsed one. A problem document (``base.problem_code``) is n/a.
A run with no parser observer, such as one against a deployed app, cannot ask the question and
reads n/a. One whose observer has no count for the request is unverifiable.
"""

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
    """The parser ran for a raw question alone."""
    if problem_code(response) is not None:
        return NA
    if ctx.parser_observer is None:
        return NA
    if ctx.parser_calls is None:
        return unverifiable("parser use was not observed for this request")
    if case.door == "raw_text":
        return PASS if ctx.parser_calls > 0 else fail("parser did not run for a raw question")
    return PASS if ctx.parser_calls == 0 else fail("parser ran for a pre-parsed request")
