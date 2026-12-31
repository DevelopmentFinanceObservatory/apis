"""``candidates``: the offered readings include every expected family, one each.

A family is included when the dataset of a candidate matches its measure form (shape and fixed
slots, ``measure._native_form``) and its provenance (``provenance.match_native_source``). The
families pair one to one with distinct candidates, so two families cannot both claim one
dataset. Reads ``parts[].candidates[].dataset`` and each dataset's stored definition.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from search.eval.cases import CandidatesExpect, MeasureForm, StatusExpect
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
    unverifiable,
)
from search.eval.checks.measure import _native_form
from search.eval.checks.native import dataset_ids
from search.eval.checks.provenance import match_native_source


@register_part("candidates")
def candidates(
    block: StatusExpect, part: PartView, response: Mapping[str, Any], ctx: ScoreContext
) -> Result:
    """Each expected family pairs with its candidate."""
    if not isinstance(block, CandidatesExpect) or not block.include_families:
        return NA
    if part.status != "candidates":
        return NA
    return _native_candidates(block, part, ctx)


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
            facets = definition.get("facets")
            node = facets.get("provenance") if isinstance(facets, Mapping) else None
            return match_native_source(
                expected, node if isinstance(node, str) else None, definition, ctx
            )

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
