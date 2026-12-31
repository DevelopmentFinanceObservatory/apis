"""``skills``: whether a definite part matched any published guide, and which.

Reads ``parts[].guides`` on each definite part the case's ``definite.skills`` block applies to
and the answer's ``guides``. Every guide any part names must be in the answer's list.
"""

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
    """The part's guides are present or absent as expected, include every expected id, and
    every guide a part names is in the answer's list."""
    if not isinstance(block, DefiniteExpect) or block.skills is None or part.status != "definite":
        return NA
    return _native_skills(block, part, response, ctx)


def _native_skills(
    block: DefiniteExpect, part: PartView, response: Mapping[str, Any], ctx: ScoreContext
) -> Result:
    """Score the public guide projection. The answer does not say when the app's guide index is
    down or partial, so a run that proves the index (``guide_index_complete``) scores every
    expectation. Without such a proof a missing guide is no evidence, and only the guides
    the part names are scored."""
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
