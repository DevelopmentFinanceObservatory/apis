"""`task_outcome`: fails a case scored on a recorded `task_error`, and passes every other response."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from search.eval.cases import Case
from search.eval.checks.base import PASS, Result, ScoreContext, fail, register


@register("task_outcome")
def task_outcome(case: Case, response: Mapping[str, Any], ctx: ScoreContext) -> Result:
    error = response.get("task_error")
    return PASS if error is None else fail(f"task error: {error}")
