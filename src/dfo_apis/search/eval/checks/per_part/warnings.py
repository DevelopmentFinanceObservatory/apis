"""``warnings``: the warning codes the part must include, and those it must not.

Extra warnings pass. A code listed under ``warnings_absent`` fails the check when the part
or the request has it. Reads ``parts[].warnings[].code`` and the request-level
``diagnostics.warnings[].code``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from dfo_apis.search.eval.checks.base import (
    NA,
    PASS,
    PartView,
    Result,
    ScoreContext,
    fail,
    read_path,
    register_part,
    unconfirmed,
    unverifiable,
)
from dfo_apis.search.eval.corpus.cases import StatusExpect


def _codes(warnings: list[Mapping[str, Any]] | None, at: str, ctx: ScoreContext) -> set[str]:
    return {read_path(w, "code", ctx, at=at) for w in warnings or []}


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
    codes = _codes(read_path(part.body, "warnings", ctx, at=PartView.path), part_at, ctx)
    codes |= _codes(read_path(response, "diagnostics.warnings", ctx), "diagnostics.warnings[]", ctx)
    problems = []
    if missing := sorted(set(map(str, required or ())) - codes):
        problems.append(f"warnings missing {missing}")
    if carried := sorted(set(absent or ()) & codes):
        problems.append(f"warnings expected absent {carried}")
    return PASS if not problems else fail(f"{'; '.join(problems)}, got {sorted(codes)}")
