"""``skills``: whether a definite part's spec matched any published skill, and which.

Reads ``parts[].spec.resolved.skills`` on each definite part the case's ``definite.skills``
block applies to, the envelope ``skills`` map, every spec's ``resolved.skills``
(``specs.response_specs``) and the warning codes in ``diagnostics.warnings[]`` and
``parts[].warnings[]``. A skills index warning fails the part, since an index that did not
load reads as no match. Every id any spec names must have an entry in the envelope map.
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
    response_parts,
    unverifiable,
)
from search.eval.checks.specs import response_specs

# Warnings meaning ``resolved.skills`` may not reflect the published skills.
_SKILLS_INDEX_WARNING_CODES = frozenset({"skills_index_unavailable", "skills_index_incomplete"})


def _warning_codes(response: Mapping[str, Any], ctx: ScoreContext) -> set[str]:
    warnings = answer_view.diagnostics_warnings(response, ctx) or []
    codes = {answer_view.code(w, ctx, at="diagnostics.warnings[]") for w in warnings}
    for part in response_parts(response, ctx):
        for w in answer_view.warnings(part.body, ctx, at=PartView.path) or []:
            codes.add(answer_view.code(w, ctx, at=f"{PartView.path}.warnings[]"))
    return codes


@register_part("skills")
def skills(
    block: StatusExpect, part: PartView, response: Mapping[str, Any], ctx: ScoreContext
) -> Result:
    """The spec's skills are present or absent as expected, include every expected id, and
    every id a spec names is in the envelope's skills map."""
    if not isinstance(block, DefiniteExpect) or block.skills is None or part.status != "definite":
        return NA
    if ctx.api_version == 2:
        return _native_skills(block, part, response, ctx)
    expected = block.skills
    index_warnings = sorted(_SKILLS_INDEX_WARNING_CODES & _warning_codes(response, ctx))
    if index_warnings:
        return fail(f"skills index warning: {', '.join(index_warnings)}")

    found = answer_view.spec_resolved_skills(part.body, ctx, at=PartView.path)
    if found is None:
        return fail("definite spec omitted resolved.skills")
    if expected.present != bool(found):
        expectation = "a matching skill" if expected.present else "no matching skill"
        return fail(f"expected {expectation}, found {', '.join(found) or 'none'}")
    missing = sorted(set(expected.ids or ()) - set(found))
    if missing:
        return fail(f"skills missing {missing}, found {sorted(found)}")

    named = {
        skill_id
        for spec in response_specs(response, ctx)
        for skill_id in spec.read("resolved.skills", ctx) or ()
    }
    orphans = sorted(named - set(answer_view.skills(response, ctx) or {}))
    if orphans:
        return fail(f"skills named by a spec but missing from the response skills map: {orphans}")
    return PASS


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
