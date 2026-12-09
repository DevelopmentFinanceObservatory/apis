"""The scoring rules beside the per-check tables: a definite answer drawn from the candidate
set (``cases._StatusKeyed.definite_from_candidates``)."""

from __future__ import annotations

from typing import Any

import pytest

from search.eval.cases import asserted_checks
from search.eval.checks import CHECKS, ScoreContext, Verdict
from tests.eval.checks.conftest import make_case, panel, panel_members

PASS, FAIL, NA = Verdict.PASS, Verdict.FAIL, Verdict.NA


def _served(row_id: str) -> list[str]:
    spec = panel(row_id)["parts"][0]["spec"]
    return panel_members(spec["spec_id"], spec["definition"])


WEO_033_STAT_VAR = _served("weo-033")[0]
WEO_033_ENTITIES = [{"dcid": "country/ZMB", "role": "observationAbout"}]


def _verdicts(expect: dict[str, Any], response: dict[str, Any], ctx: ScoreContext) -> dict:
    case = make_case(expect)
    return {name: CHECKS[name](case, response, ctx).verdict for name in CHECKS}


@pytest.mark.parametrize(
    ("candidates", "measure"),
    [
        # One of the pinned StatVars is the definite answer's.
        ({"measure": {"stat_vars": ["Other_StatVar", WEO_033_STAT_VAR]}}, PASS),
        # None of them is.
        ({"measure": {"stat_vars": ["Other_StatVar", "Count_Person"]}}, FAIL),
        # A candidate shape the definite answer matches, with no pin.
        ({"measure": {"shape": {"population_type": "EconomicUnit"}}}, PASS),
        ({"measure": {"shape": {"population_type": "FinancialFlow"}}}, FAIL),
    ],
)
def test_a_definite_answer_drawn_from_the_candidate_set_passes(
    candidates: dict[str, Any], measure: Verdict, ctx: ScoreContext
):
    verdicts = _verdicts({"candidates": candidates}, panel("weo-033"), ctx)

    assert verdicts["disposition"] == PASS
    assert verdicts["measure"] == measure
    assert verdicts["candidates"] == NA


def test_a_definite_answer_serving_two_pinned_stat_vars_fails(ctx: ScoreContext):
    """Each pinned StatVar is one candidate, so a definite answer serving two is none."""
    served = _served("crs-032")[:2]
    response = panel("crs-032")

    verdicts = _verdicts({"candidates": {"measure": {"stat_vars": served}}}, response, ctx)

    assert (verdicts["disposition"], verdicts["measure"]) == (PASS, FAIL)


@pytest.mark.parametrize(
    ("family", "verdict"), [("crs.disbursement_gross", PASS), ("crs.commitment", FAIL)]
)
def test_an_included_family_is_a_candidate_form(family: str, verdict: Verdict, ctx: ScoreContext):
    verdicts = _verdicts({"candidates": {"include_families": [family]}}, panel("crs-032"), ctx)

    assert verdicts["disposition"] == PASS
    assert verdicts["measure"] == verdict
    # Both families name the CRS, so the answer's provenance passes either way.
    assert verdicts["provenance"] == PASS


@pytest.mark.parametrize(
    ("entities", "verdict"),
    [(WEO_033_ENTITIES, PASS), ([{"dcid": "country/NGA", "role": "observationAbout"}], FAIL)],
)
def test_the_candidates_blocks_entities_apply_to_the_definite_answer(
    entities: list[dict[str, str]], verdict: Verdict, ctx: ScoreContext
):
    expect = {"candidates": {"measure": {"stat_vars": [WEO_033_STAT_VAR]}, "entities": entities}}

    assert _verdicts(expect, panel("weo-033"), ctx)["entities"] == verdict


def test_the_candidates_blocks_window_applies_to_the_definite_answer(ctx: ScoreContext):
    expect = {"candidates": {"window": {"kind": "latest"}}}

    assert _verdicts(expect, panel("weo-033"), ctx)["request"] == FAIL


def test_a_shared_field_applies_to_the_definite_answer(ctx: ScoreContext):
    expect = {"candidates": {}, "entities": [{"dcid": "country/NGA", "role": "observationAbout"}]}

    assert _verdicts(expect, panel("weo-033"), ctx)["entities"] == FAIL


def test_the_candidates_blocks_other_fields_do_not_apply(ctx: ScoreContext):
    """Warnings, operations and the like describe the offering, not a definite answer."""
    expect = {"candidates": {"warnings": ["observations_omitted"], "operations": []}}

    verdicts = _verdicts(expect, panel("weo-033"), ctx)

    assert (verdicts["warnings"], verdicts["operations"]) == (NA, NA)


def test_a_definite_block_is_scored_as_written(ctx: ScoreContext):
    """With both blocks, the definite answer meets the definite block alone."""
    expect = {
        "definite": {"measure": {"stat_vars": ["Count_Person"]}},
        "candidates": {"measure": {"stat_vars": [WEO_033_STAT_VAR]}},
    }

    assert _verdicts(expect, panel("weo-033"), ctx)["measure"] == FAIL


def test_a_definite_answer_still_fails_without_a_candidates_block(ctx: ScoreContext):
    assert _verdicts({"no_data": {}}, panel("weo-033"), ctx)["disposition"] == FAIL


def test_the_candidate_set_rule_adds_no_asserted_check():
    case = make_case({"candidates": {"measure": {"stat_vars": [WEO_033_STAT_VAR]}}})

    assert asserted_checks(case) == {"disposition", "measure"}
