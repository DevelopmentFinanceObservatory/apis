"""``warnings``: the warning codes the part must include, and those it must not.

Extra warnings pass. A code listed under ``warnings_absent`` fails the check when the part
or the request has it. Reads ``parts[].warnings[].code`` and the request-level
``diagnostics.warnings[].code``.
"""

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
    """Every required code is on the part or on the request, and no absent code is."""
    required, absent = block.warnings, block.warnings_absent
    if required is None and absent is None:
        return NA
    if unconfirmed(required):
        return unverifiable("warnings are unconfirmed")
    part_at = f"{PartView.path}.warnings[]"
    codes = _codes(answer_view.warnings(part.body, ctx, at=PartView.path), part_at, ctx)
    if ctx.api_version == 2:
        codes |= _codes(answer_view.warnings(response, ctx), "warnings[]", ctx)
    else:
        codes |= _codes(
            answer_view.diagnostics_warnings(response, ctx), "diagnostics.warnings[]", ctx
        )
    problems = []
    if missing := sorted(set(map(str, required or ())) - codes):
        problems.append(f"warnings missing {missing}")
    if carried := sorted(set(absent or ()) & codes):
        problems.append(f"warnings expected absent {carried}")
    return PASS if not problems else fail(f"{'; '.join(problems)}, got {sorted(codes)}")
