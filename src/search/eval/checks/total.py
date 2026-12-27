"""``total``: a definite answer to a question asking for one total is one total.

Asserted by ``total: true`` on a ``definite`` block. The answer fails when its part has
a ``family_total_absent`` warning (``parts[].warnings[].code``: the member it names is not
its family's total), or when it serves more than one indicator: ``resolved.stat_vars.
served_count`` above one, or, where the wire leaves the count null, more than one indicator
from the members door (``base.served_stat_vars``). A declared composite whose components
are summed or spliced into one indicator (``resolved.stat_vars.sums_components`` or
``splices_components``) serves one total, so its count is not tested. With a null count
and no members door to read, the check is unverifiable.

A native part states its served count as ``members.served`` and a composite as a
``sums_components`` or ``splices_components`` warning.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from search.eval.cases import DefiniteExpect, StatusExpect
from search.eval.checks import answer_view
from search.eval.checks.answers import answers
from search.eval.checks.base import (
    NA,
    PASS,
    READ_ERRORS,
    MembersRefused,
    PartView,
    Result,
    ScoreContext,
    fail,
    infra_error,
    register_part,
    served_stat_vars,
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
    if ctx.api_version == 2:
        return _native_total(part, ctx)
    (spec,) = answers(part, ctx)
    if any(spec.read(f"resolved.stat_vars.{flag}", ctx) for flag in _COMPOSITE_FLAGS):
        return PASS
    count = spec.read("resolved.stat_vars.served_count", ctx)
    if count is None:
        try:
            served = served_stat_vars(spec, ctx)
        except MembersRefused as exc:
            return fail(f"total: {exc}")
        except READ_ERRORS as exc:
            return infra_error(f"total: the members read failed: {exc}")
        if served is None:
            return unverifiable("total: no served count and no members door to count StatVars")
        count = len(set(served))
    if count > 1:
        return fail(f"total: the answer serves {count} StatVars, expected one total")
    return PASS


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
