"""``candidates``: the offered readings include every expected family, one each.

A family is included when a candidate spec matches its measure form (shape and fixed slots,
``measure.match_form``) and its provenance (``provenance.match_provenance``). The families
pair one to one with distinct candidates, so two families cannot both claim one spec. Reads
``parts[].candidates.specs[]``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from dfo_apis.search.eval.checks.answers import Answer, answers
from dfo_apis.search.eval.checks.base import (
    NA,
    PASS,
    PartView,
    Result,
    ScoreContext,
    Verdict,
    all_of,
    fail,
    pairs_one_to_one,
    register_part,
    unverifiable,
)
from dfo_apis.search.eval.checks.per_part.measure import match_form
from dfo_apis.search.eval.checks.per_part.provenance import match_provenance
from dfo_apis.search.eval.corpus.cases import CandidatesExpect, MeasureForm, StatusExpect


def _family_match(form: MeasureForm, answer: Answer, ctx: ScoreContext) -> Result:
    provenance = match_provenance(form.provenance, answer, ctx) if form.provenance else NA
    return all_of([match_form(form, answer, ctx), provenance])


@register_part("candidates")
def candidates(
    block: StatusExpect, part: PartView, response: Mapping[str, Any], ctx: ScoreContext
) -> Result:
    """Each expected family pairs with its candidate."""
    if not isinstance(block, CandidatesExpect) or not block.include_families:
        return NA
    if part.status != "candidates":
        return NA
    families = list(block.family_forms.items())
    specs = answers(part, ctx)
    results = [[_family_match(form, spec, ctx) for spec in specs] for _, form in families]
    verdicts = [[result.verdict for result in row] for row in results]
    if pairs_one_to_one(len(families), len(specs), lambda f, s: verdicts[f][s] == Verdict.PASS):
        return PASS
    open_verdicts = {Verdict.PASS, Verdict.UNVERIFIABLE}
    if pairs_one_to_one(len(families), len(specs), lambda f, s: verdicts[f][s] in open_verdicts):
        # A failed graph, coverage or members read leaves the pairing open, so the
        # check reports it as infrastructure.
        failed_read = next((r for row in results for r in row if r.infra), None)
        if failed_read is not None:
            return failed_read
        return unverifiable("a family pairs only with a candidate whose match is unverifiable")
    unmatched = [
        family
        for (family, _), row in zip(families, verdicts, strict=True)
        if Verdict.PASS not in row
    ]
    detail = (
        f"no candidate matches {unmatched}" if unmatched else "two families claim one candidate"
    )
    return fail(f"{detail} among {len(specs)} candidates")
