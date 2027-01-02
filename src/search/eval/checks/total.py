"""`total`: a definite answer to a question asking for one total serves one total.

A composite that sums or splices components into one indicator counts as one.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from search.eval.cases import DefiniteExpect, StatusExpect
from search.eval.checks import answer_view
from search.eval.checks.base import (
    NA,
    PASS,
    PartView,
    Result,
    ScoreContext,
    fail,
    register_part,
    unverifiable,
)

FAMILY_TOTAL_ABSENT = "family_total_absent"
_COMPOSITE_FLAGS = ("sums_components", "splices_components")


def _warning_codes(part: PartView, ctx: ScoreContext) -> set[str]:
    at = f"{PartView.path}.warnings[]"
    warnings = answer_view.warnings(part.body, ctx, at=PartView.path) or []
    return {answer_view.code(warning, ctx, at=at) for warning in warnings}


@register_part("total")
def total(
    block: StatusExpect, part: PartView, response: Mapping[str, Any], ctx: ScoreContext
) -> Result:
    if not isinstance(block, DefiniteExpect) or block.total is None:
        return NA
    if part.status != "definite":
        return NA
    if FAMILY_TOTAL_ABSENT in _warning_codes(part, ctx):
        return fail(f"total: the part carries {FAMILY_TOTAL_ABSENT}")
    return _native_total(part, ctx)


def _native_total(part: PartView, ctx: ScoreContext) -> Result:
    if not _warning_codes(part, ctx).isdisjoint(_COMPOSITE_FLAGS):
        return PASS
    members = part.body.get("members")
    count = members.get("served") if isinstance(members, Mapping) else None
    if type(count) is not int:
        return unverifiable("total: the part states no served member count")
    if count > 1:
        return fail(f"total: the answer serves {count} StatVars, expected one total")
    return PASS
