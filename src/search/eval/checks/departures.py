"""``departures``: the departure codes the part must have and those it must not.

Reads ``parts[].departures[].code``. Every ``present`` code must be on the part, extra
departures passing, and no ``absent`` code may be.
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
)


def _codes(part: PartView, ctx: ScoreContext) -> set[str]:
    """The departure codes on the part."""
    at = f"{PartView.path}.departures[]"
    departures = answer_view.departures(part.body, ctx, at=PartView.path) or []
    return {answer_view.code(departure, ctx, at=at) for departure in departures}


@register_part("departures")
def departures(
    block: StatusExpect, part: PartView, response: Mapping[str, Any], ctx: ScoreContext
) -> Result:
    """Every present code is on the part and no absent code is."""
    expected = block.departures
    if expected is None:
        return NA
    codes = _codes(part, ctx)
    problems = []
    if missing := sorted(set(expected.present or ()) - codes):
        problems.append(f"departures missing {missing}")
    if carried := sorted(set(expected.absent or ()) & codes):
        problems.append(f"departures expected absent {carried}")
    return PASS if not problems else fail(f"{'; '.join(problems)}, got {sorted(codes)}")
