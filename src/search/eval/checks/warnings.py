"""`warnings`: extra warnings pass. An absent code must be on neither the part nor the request."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from search.eval.cases import StatusExpect
from search.eval.checks import answer_view
from search.eval.checks.base import (
    NA,
    PASS,
    PartView,
    Result,
    ScoreContext,
    fail,
    register_part,
    unconfirmed,
    unverifiable,
)


def _codes(warnings: list[Mapping[str, Any]] | None, at: str, ctx: ScoreContext) -> set[str]:
    return {answer_view.code(w, ctx, at=at) for w in warnings or []}


@register_part("warnings")
def warnings(
    block: StatusExpect, part: PartView, response: Mapping[str, Any], ctx: ScoreContext
) -> Result:
    required, absent = block.warnings, block.warnings_absent
    if required is None and absent is None:
        return NA
    if unconfirmed(required):
        return unverifiable("warnings are unconfirmed")
    part_at = f"{PartView.path}.warnings[]"
    codes = _codes(answer_view.warnings(part.body, ctx, at=PartView.path), part_at, ctx)
    codes |= _codes(answer_view.warnings(response, ctx), "warnings[]", ctx)
    problems = []
    if missing := sorted(set(map(str, required or ())) - codes):
        problems.append(f"warnings missing {missing}")
    if carried := sorted(set(absent or ()) & codes):
        problems.append(f"warnings expected absent {carried}")
    return PASS if not problems else fail(f"{'; '.join(problems)}, got {sorted(codes)}")
