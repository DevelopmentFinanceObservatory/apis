"""The scoring rules beside the per-check tables: a definite answer drawn from the candidate
set (``cases._StatusKeyed.definite_from_candidates``), departure codes present and absent,
warning codes that must be absent, and a definite answer that must be one total."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from dfo_apis.search.eval.assertable_warnings import warning_violations
from dfo_apis.search.eval.checks.base import CHECKS, ScoreContext, Verdict, WireSchema
from dfo_apis.search.eval.corpus.cases import asserted_checks
from tests.apis.search.eval.checks.conftest import make_case, panel, panel_members, response_schema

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


# weo-033's part carries the `modelled_values` departure and no warning.
WEO_033_DEPARTURE = "modelled_values"


def with_warning(row_id: str, code: str) -> dict[str, Any]:
    response = panel(row_id)
    response["parts"][0]["warnings"] = [
        {"code": code, "severity": "info", "message": "m", "spec_id": "s"}
    ]
    return response


@pytest.mark.parametrize(
    ("departures", "verdict"),
    [
        ({"present": [WEO_033_DEPARTURE]}, PASS),
        ({"present": [WEO_033_DEPARTURE, "closest_match"]}, FAIL),
        ({"absent": ["closest_match"]}, PASS),
        ({"absent": [WEO_033_DEPARTURE]}, FAIL),
        ({"present": [WEO_033_DEPARTURE], "absent": ["closest_match", "scope_limited"]}, PASS),
    ],
)
def test_departures_present_and_absent(departures: dict, verdict: Verdict, ctx: ScoreContext):
    case = make_case({"definite": {"departures": departures}})

    assert CHECKS["departures"](case, panel("weo-033"), ctx).verdict == verdict


def test_departures_without_an_assertion_are_na(ctx: ScoreContext):
    assert CHECKS["departures"](make_case({"definite": {}}), panel("weo-033"), ctx).verdict == NA


def test_a_departures_failure_names_the_codes(ctx: ScoreContext):
    case = make_case({"definite": {"departures": {"absent": [WEO_033_DEPARTURE]}}})

    detail = CHECKS["departures"](case, panel("weo-033"), ctx).detail

    assert (
        detail
        == "parts[0]: departures expected absent ['modelled_values'], got ['modelled_values']"
    )


@pytest.mark.parametrize(
    "departures",
    [
        {},
        {"present": []},
        {"present": ["not_a_code"]},
        {"present": ["closest_match"], "absent": ["closest_match"]},
    ],
)
def test_a_departures_block_must_assert_known_codes_once(departures: dict):
    with pytest.raises(ValidationError):
        make_case({"definite": {"departures": departures}})


@pytest.mark.parametrize(
    ("expect", "verdict"),
    [
        ({"warnings_absent": ["slot_defaulted"]}, FAIL),
        ({"warnings_absent": ["family_total_absent"]}, PASS),
        ({"warnings": ["slot_defaulted"], "warnings_absent": ["family_total_absent"]}, PASS),
        ({"warnings": ["membership_unverified"], "warnings_absent": ["slot_defaulted"]}, FAIL),
    ],
)
def test_warnings_absent(expect: dict, verdict: Verdict, ctx: ScoreContext):
    response = with_warning("weo-033", "slot_defaulted")

    assert CHECKS["warnings"](make_case({"definite": expect}), response, ctx).verdict == verdict


def test_a_request_level_warning_counts_as_carried(ctx: ScoreContext):
    response = panel("weo-033")
    response["diagnostics"]["warnings"] = [
        {"code": "slot_defaulted", "severity": "info", "message": "m"}
    ]
    case = make_case({"definite": {"warnings_absent": ["slot_defaulted"]}})

    assert CHECKS["warnings"](case, response, ctx).verdict == FAIL


@pytest.mark.parametrize(
    "expect",
    [
        {"definite": {"warnings": ["slot_defaulted"], "warnings_absent": ["slot_defaulted"]}},
        {"warnings": ["slot_defaulted"], "definite": {"warnings_absent": ["slot_defaulted"]}},
        {"definite": {"warnings_absent": []}},
    ],
)
def test_a_warning_code_is_required_or_absent_not_both(expect: dict):
    with pytest.raises(ValidationError):
        make_case(expect)


def test_the_new_fields_assert_their_checks():
    case = make_case(
        {
            "definite": {
                "warnings_absent": ["slot_defaulted"],
                "departures": {"absent": ["closest_match"]},
            }
        }
    )

    assert asserted_checks(case) == {"disposition", "materialisation", "warnings", "departures"}


@pytest.mark.parametrize(("door", "violations"), [("parsed", 0), ("raw_text", 1)])
def test_an_absent_warning_follows_the_assertable_warnings_allowlist(door: str, violations: int):
    case = make_case({"definite": {"warnings_absent": ["role_scope_defaulted"]}}, door=door)

    found = warning_violations(case)

    assert len(found) == violations
    assert all("warnings_absent names 'role_scope_defaulted'" in v for v in found)


TOTAL = {"definite": {"total": True}}


def with_stat_vars(row_id: str, **stat_vars: Any) -> dict[str, Any]:
    """A recorded definite response with ``resolved.stat_vars`` fields replaced; a None
    value drops the field, as the wire omits it."""
    response = panel(row_id)
    resolved = response["parts"][0]["spec"]["resolved"]["stat_vars"]
    for key, value in stat_vars.items():
        if value is None:
            resolved.pop(key, None)
        else:
            resolved[key] = value
    return response


@pytest.mark.parametrize(
    ("response", "verdict"),
    [
        # weo-033 serves one StatVar; crs-032's definition serves 1268.
        (panel("weo-033"), PASS),
        (panel("crs-032"), FAIL),
        # A declared composite sums or splices its components into one total.
        (with_stat_vars("crs-032", sums_components=True), PASS),
        (with_stat_vars("crs-032", splices_components=True), PASS),
        (with_warning("weo-033", "family_total_absent"), FAIL),
        # A null count reads the members door: one StatVar for weo-033, 14 for crs-032.
        (with_stat_vars("weo-033", served_count=None), PASS),
        (with_stat_vars("crs-032", served_count=None), FAIL),
    ],
)
def test_a_total_question_is_answered_by_one_total(
    response: dict, verdict: Verdict, ctx: ScoreContext
):
    assert CHECKS["total"](make_case(TOTAL), response, ctx).verdict == verdict


def test_a_null_count_with_no_members_door_is_unverifiable():
    ctx = ScoreContext(schema=WireSchema.from_document({"response": response_schema()}))
    response = with_stat_vars("weo-033", served_count=None)

    assert CHECKS["total"](make_case(TOTAL), response, ctx).verdict == Verdict.UNVERIFIABLE


def test_a_total_failure_names_the_count(ctx: ScoreContext):
    detail = CHECKS["total"](make_case(TOTAL), panel("crs-032"), ctx).detail

    assert detail == "parts[0]: total: the answer serves 1268 StatVars, expected one total"


NO_DATA = {
    "kind": "resolution",
    "status": "no_data",
    "parts": [{"status": "no_data", "no_data": {}}],
    "diagnostics": {},
}


@pytest.mark.parametrize(
    ("expect", "response"),
    [
        ({"definite": {}}, panel("crs-032")),
        ({"definite": {"total": True}, "no_data": {}}, NO_DATA),
    ],
    ids=["unasserted", "another_status"],
)
def test_total_is_na_unless_asserted_on_a_definite_part(
    expect: dict, response: dict, ctx: ScoreContext
):
    assert CHECKS["total"](make_case(expect), response, ctx).verdict == NA


def test_total_is_a_definite_field_that_only_asserts_true():
    with pytest.raises(ValidationError):
        make_case({"definite": {"total": False}})
    with pytest.raises(ValidationError):
        make_case({"candidates": {"total": True}})
    assert "total" in asserted_checks(make_case(TOTAL))
