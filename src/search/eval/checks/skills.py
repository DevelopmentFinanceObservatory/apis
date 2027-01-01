"""`skills`: which published guides a definite part matched."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from search.eval.cases import DefiniteExpect, StatusExpect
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


@register_part("skills")
def skills(
    block: StatusExpect, part: PartView, response: Mapping[str, Any], ctx: ScoreContext
) -> Result:
    if not isinstance(block, DefiniteExpect) or block.skills is None or part.status != "definite":
        return NA
    return _native_skills(block, part, response, ctx)


def _native_skills(
    block: DefiniteExpect, part: PartView, response: Mapping[str, Any], ctx: ScoreContext
) -> Result:
    """The answer does not say when the app's guide index is down or partial, so a missing guide
    counts against the part only when `guide_index_complete`.
    """
    if ctx.guide_index_complete is False:
        return unverifiable("the guide index is not known complete")
    if not ctx.schema.has("parts[].guides") or not ctx.schema.has("guides"):
        return unverifiable("the native response does not declare guide fields")
    found = part.body.get("guides", [])
    envelope = response.get("guides", [])
    if not isinstance(found, list) or not all(isinstance(item, str) for item in found):
        return fail("invalid part guides")
    if not isinstance(envelope, list) or not all(isinstance(item, str) for item in envelope):
        return fail("invalid answer guides")
    expected = block.skills
    assert expected is not None
    missing = sorted(set(expected.ids or ()) - set(found))
    if ctx.guide_index_complete is None and (missing or not found):
        return NA
    if expected.present != bool(found):
        return fail(
            f"expected {'a matching guide' if expected.present else 'no matching guide'}, found {found}"
        )
    if missing:
        return fail(f"guides missing {missing}, found {sorted(found)}")
    for other in response.get("parts", []):
        if not isinstance(other, Mapping):
            return fail("invalid answer part")
        named = other.get("guides", [])
        if not isinstance(named, list) or not all(isinstance(item, str) for item in named):
            return fail("invalid part guides")
        orphans = sorted(set(named) - set(envelope))
        if orphans:
            return fail(f"part guides missing from the answer: {orphans}")
    return PASS
