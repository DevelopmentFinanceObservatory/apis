"""``candidates``: the offered readings include every expected family, one each.

A family is included when a candidate spec matches its measure form (shape and fixed slots,
``measure.match_form``) and its provenance (``provenance.match_provenance``). The families
pair one to one with distinct candidates, so two families cannot both claim one spec. Reads
``parts[].candidates.specs[]``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from search.eval.cases import CandidatesExpect, MeasureForm, StatusExpect
from search.eval.checks.answers import Answer, answers
from search.eval.checks.base import (
    NA,
    PASS,
    READ_ERRORS,
    PartView,
    Result,
    ScoreContext,
    Verdict,
    all_of,
    fail,
    infra_error,
    pairs_one_to_one,
    register_part,
    unconfirmed,
    unverifiable,
)
from search.eval.checks.measure import _native_form, match_form
from search.eval.checks.native import dataset_ids
from search.eval.checks.provenance import match_provenance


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
    if ctx.api_version == 2:
        return _native_candidates(block, part, ctx)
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


def _native_candidates(block: CandidatesExpect, part: PartView, ctx: ScoreContext) -> Result:
    ids = dataset_ids(part)
    if ids is None or ctx.datasets is None:
        return unverifiable("candidates: dataset references are missing or incomplete")
    try:
        datasets = [(dataset_id, ctx.datasets(dataset_id)) for dataset_id in ids]

        def source(form: MeasureForm, dataset: Mapping[str, Any]) -> Result:
            expected = form.provenance
            if expected is None:
                return NA
            definition = dataset.get("definition")
            if not isinstance(definition, Mapping):
                return unverifiable("candidate provenance: definition unavailable")
            facets = definition.get("facets", {})
            if not isinstance(facets, Mapping):
                return unverifiable("candidate provenance: invalid facets")
            node = facets.get("provenance")
            bound = isinstance(node, str)
            checks = []
            if expected.bound is not None and bound != expected.bound:
                checks.append(fail("candidate provenance: bound state differs"))
            if expected.dataset is not None or expected.origin is not None:
                if not bound:
                    checks.append(unverifiable("candidate provenance: served source is not stated"))
                else:
                    if expected.dataset is not None:
                        if unconfirmed(expected.dataset):
                            checks.append(
                                unverifiable("candidate provenance: source is unconfirmed")
                            )
                        elif node != expected.dataset:
                            checks.append(fail("candidate provenance: source differs"))
                    if expected.origin is not None:
                        row = ctx.catalogue.provenance(node) if ctx.catalogue is not None else None
                        if row is None:
                            checks.append(unverifiable("candidate provenance: origin unavailable"))
                        elif row.data_commons.id != expected.origin:
                            checks.append(fail("candidate provenance: origin differs"))
            return all_of(checks) if checks else PASS

        families = list(block.family_forms.items())
        results = [
            [
                all_of(
                    [_native_form(form, [(dataset_id, dataset)], part, ctx), source(form, dataset)]
                )
                for dataset_id, dataset in datasets
            ]
            for _, form in families
        ]
        if pairs_one_to_one(
            len(families), len(datasets), lambda i, j: results[i][j].verdict == Verdict.PASS
        ):
            return PASS
        if pairs_one_to_one(
            len(families),
            len(datasets),
            lambda i, j: results[i][j].verdict in {Verdict.PASS, Verdict.UNVERIFIABLE},
        ):
            return next(
                (result for row in results for result in row if result.infra),
                unverifiable("candidate family match is not fully evidenced"),
            )
        return fail("candidate families do not pair with distinct datasets")
    except READ_ERRORS as exc:
        return infra_error(f"candidates: dataset read failed: {exc}")
