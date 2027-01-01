"""`agreement`: every fresh run of a case with `repeat` gives the same answer."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from search.eval.cases import Case
from search.eval.checks.base import NA, PASS, Result, ScoreContext, fail, register


@register("agreement")
def agreement(case: Case, response: Mapping[str, Any], ctx: ScoreContext) -> Result:
    """n/a without `repeat` and for a sample scored alone."""
    if case.repeat is None or ctx.run_agreement is None:
        return NA
    agreeing, completed = ctx.run_agreement
    if completed < case.repeat:
        return fail(f"{completed} of {case.repeat} runs answered")
    if agreeing < completed:
        return fail(f"{agreeing} of {completed} runs gave the modal answer")
    return PASS
