"""``total``: a definite answer to a question asking for one total is one total.

Asserted by ``total: true`` on a ``definite`` block. The answer fails when its part has
a ``family_total_absent`` warning (``parts[].warnings[].code``: the member it names is not
its family's total), or when it serves more than one indicator (``parts[].members.served``).
A composite whose components are summed or spliced into one indicator, which a
``sums_components`` or ``splices_components`` warning states, serves one total, so its count
is not tested. A part that states no count is unverifiable.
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
    """The definite answer serves one total."""
    if not isinstance(block, DefiniteExpect) or block.total is None:
        return NA
    if part.status != "definite":
        return NA
    if FAMILY_TOTAL_ABSENT in _warning_codes(part, ctx):
        return fail(f"total: the part carries {FAMILY_TOTAL_ABSENT}")
    return _native_total(part, ctx)


def _native_total(part: PartView, ctx: ScoreContext) -> Result:
    """The dataset has one member, or declares that its members sum or splice into one."""
    if not _warning_codes(part, ctx).isdisjoint(_COMPOSITE_FLAGS):
        return PASS
    members = part.body.get("members")
    count = members.get("served") if isinstance(members, Mapping) else None
    if type(count) is not int:
        return unverifiable("total: the part states no served member count")
    if count > 1:
        return fail(f"total: the answer serves {count} StatVars, expected one total")
    return PASS
