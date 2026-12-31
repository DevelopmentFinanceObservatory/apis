"""Check group B: skills, entry_path, structural, groundedness and task_outcome pass, fail
and stand aside (n/a) on recorded and minimal responses, and the registry carries every
check name. ``test_materialisation.py`` covers materialisation."""

from __future__ import annotations

import copy
import dataclasses
from typing import Any

import pytest

from search.eval.cases import CHECK_NAMES
from search.eval.checks import (
    CHECKS,
    MODAL_ONLY_CHECKS,
    ScoreContext,
    Verdict,
    WireSchema,
    score,
    score_results,
)
from tests.eval.checks.conftest import (
    answer_contract,
    make_case,
    panel,
    panel_context,
    panel_datasets,
    redefine,
)
from tests.eval.conftest import RaisingGraphClient

PASS, FAIL, NA, U = Verdict.PASS, Verdict.FAIL, Verdict.NA, Verdict.UNVERIFIABLE

CRS_032_STAT_VAR = (
    "Amount_FinancialFlow_Gross_Disbursement_CRSTypeOfFlow21_CRSTypeOfFinance421"
    "_CRSPurposeCode23230_Nominal"
)


class KnownGraph:
    """Knows every dcid except ``missing``."""

    def __init__(self, missing: frozenset[str] = frozenset()):
        self.missing = missing
        self.calls: list[list[str]] = []

    def exists_batch(self, dcids: list[str]) -> set[str]:
        self.calls.append(dcids)
        return set(dcids) - self.missing


def ctx_with(**fields: Any) -> ScoreContext:
    return panel_context(**fields)


def definite(guides: list[str] | None, *, listed: list[str] | None = None) -> dict[str, Any]:
    """A definite answer whose part names `guides`; the answer lists them, or `listed`."""
    response = panel("crs-032")
    if guides is not None:
        response["parts"][0]["guides"] = guides
    response["guides"] = (guides or []) if listed is None else listed
    return response


def no_data_naming_a_guide() -> dict[str, Any]:
    """A definite part with no guide beside a no-data part that names an unlisted one."""
    response = definite([])
    response["status"] = "mixed"
    response["parts"].append({**panel("crs-023")["parts"][0], "guides": ["oda-concepts"]})
    return response


def skills_case(**skills: Any):
    return make_case({"definite": {"skills": skills}})


SKILLS_ROWS = [
    pytest.param(skills_case(present=True), definite(["oda-measures"]), PASS, id="present"),
    pytest.param(skills_case(present=True), definite([]), FAIL, id="present-none-found"),
    pytest.param(skills_case(present=False), definite([]), PASS, id="absent"),
    pytest.param(skills_case(present=False), definite(["oda-measures"]), FAIL, id="absent-found"),
    pytest.param(
        skills_case(present=True, ids=["oda-concepts"]),
        definite(["oda-concepts", "oda-measures"]),
        PASS,
        id="ids-held-extra-passes",
    ),
    pytest.param(
        skills_case(present=True, ids=["oda-concepts"]),
        definite(["oda-measures"]),
        FAIL,
        id="ids-missing",
    ),
    pytest.param(skills_case(present=True), definite(None), FAIL, id="guides-omitted"),
    pytest.param(
        skills_case(present=True),
        definite(["oda-measures", "oda-concepts"], listed=["oda-measures"]),
        FAIL,
        id="orphan-in-the-list",
    ),
    pytest.param(
        make_case({"parts": [{"definite": {"skills": {"present": False}}}, {"no_data": {}}]}),
        no_data_naming_a_guide(),
        FAIL,
        id="orphan-on-another-part",
    ),
    pytest.param(make_case({"definite": {}}), definite(["oda-measures"]), NA, id="not-asserted"),
    pytest.param(skills_case(present=True), panel("crs-023"), Verdict.UNREACHED, id="no-data-part"),
]


@pytest.mark.parametrize(("case", "response", "verdict"), SKILLS_ROWS)
def test_skills(case, response, verdict):
    result = CHECKS["skills"](case, response, ctx_with(guide_index_complete=True))
    assert result.verdict == verdict, result.detail


def test_skills_runs_inside_parts_under_a_per_part_expectation():
    """Only the first part asserts skills, and it found none."""
    response = definite([])
    second = copy.deepcopy(response["parts"][0])
    second["guides"] = ["oda-measures"]
    response["parts"].append(second)
    response["guides"] = ["oda-measures"]
    case = make_case({"parts": [{"definite": {"skills": {"present": True}}}, {"definite": {}}]})
    results = score_results(case, response, ctx_with(guide_index_complete=True))
    assert (results["skills"].verdict, results["parts"].verdict) == (FAIL, FAIL)
    assert results["skills"].detail.startswith("parts[0]")


PARSED = make_case({"definite": {}}, door="parsed")
UNSUPPORTED_FACET = {
    "type": "/v2/codes/facet_binding_unsupported",
    "title": "Facet binding unsupported",
    "status": 501,
    "detail": "the unit facet cannot bind XDR",
    "code": "facet_binding_unsupported",
    "action": "stop",
}

ENTRY_PATH_ROWS = [
    pytest.param(PARSED, panel("crs-032"), 0, PASS, id="parsed-skips"),
    pytest.param(PARSED, panel("crs-032"), 1, FAIL, id="parser-ran"),
    pytest.param(PARSED, UNSUPPORTED_FACET, 0, NA, id="problem-document"),
]


@pytest.mark.parametrize(("case", "response", "calls", "verdict"), ENTRY_PATH_ROWS)
def test_entry_path(case, response, calls: int, verdict):
    ctx = ctx_with(parser_observer="http://127.0.0.1:1", parser_calls=calls)
    result = CHECKS["entry_path"](case, response, ctx)
    assert result.verdict == verdict, result.detail


def bad_body() -> dict[str, Any]:
    response = panel("crs-032")
    del response["parts"][0]["dataset"]
    return response


@pytest.mark.parametrize(
    ("response", "side", "verdict"),
    [
        pytest.param(panel("crs-032"), "head", PASS, id="valid"),
        pytest.param(bad_body(), "head", FAIL, id="invalid-body"),
        pytest.param(bad_body(), "base", NA, id="base-side"),
        pytest.param(UNSUPPORTED_FACET, "head", PASS, id="problem-document"),
        pytest.param(
            {k: v for k, v in UNSUPPORTED_FACET.items() if k != "action"},
            "head",
            FAIL,
            id="invalid-problem-document",
        ),
        pytest.param(UNSUPPORTED_FACET, "base", NA, id="problem-document-base-side"),
    ],
)
def test_structural(response, side, verdict):
    result = CHECKS["structural"](make_case({"definite": {}}), response, ctx_with(side=side))
    assert result.verdict == verdict, result.detail


def grounded_answer() -> dict[str, Any]:
    """crs-032, whose recorded members are the ones observed for its places, without the count
    of every member its dataset serves."""
    response = panel("crs-032")
    del response["parts"][0]["members"]["served"]
    return response


def test_groundedness_passes_when_every_reference_exists():
    graph = KnownGraph()
    result = CHECKS["groundedness"](
        make_case({"definite": {}}), grounded_answer(), ctx_with(graph=graph)
    )
    assert result.verdict == PASS, result.detail
    asked = {ref for call in graph.calls for ref in call}
    assert {"country/DEU", "country/BRA", "Disbursement", CRS_032_STAT_VAR} <= asked


@pytest.mark.parametrize(
    "fabricated", ["FinancialFlow", "CRSTypeOfFlow21", "country/BRA", CRS_032_STAT_VAR]
)
def test_groundedness_names_a_fabricated_reference(fabricated: str):
    """The graph is asked for the shape, slots, places and members of the named dataset."""
    result = CHECKS["groundedness"](
        make_case({"definite": {}}),
        grounded_answer(),
        ctx_with(graph=KnownGraph(frozenset({fabricated}))),
    )
    assert result.verdict == FAIL
    assert fabricated in result.detail


_DISBURSEMENTS = "IATITransactionTypeDisbursements"


@pytest.mark.parametrize(
    ("bound_under", "verdict"),
    [
        pytest.param("iatiTransactionType", PASS, id="declared-in-its-own-system"),
        pytest.param("crsTypeOfFlow", FAIL, id="under-another-property"),
    ],
)
def test_groundedness_grounds_a_declared_parent_code_by_its_declaration(
    bound_under: str, verdict: Verdict
):
    """The graph holds no node of IATI's declared disbursements parent. Bound in its own code
    system it is grounded by the declaration and left out of the graph read; bound under
    another property it is read, and the graph does not hold it."""
    response = grounded_answer()
    part = response["parts"][0]
    shape = panel_datasets(part["dataset"]["id"])["definition"]["shape"]
    slots = {**shape["slots"], bound_under: _DISBURSEMENTS}
    redefine(part, shape={**shape, "slots": slots})
    graph = KnownGraph(frozenset({_DISBURSEMENTS}))
    result = CHECKS["groundedness"](make_case({"definite": {}}), response, ctx_with(graph=graph))
    assert result.verdict == verdict, result.detail
    asked = {ref for call in graph.calls for ref in call}
    assert (_DISBURSEMENTS in asked) == (verdict == FAIL)


def test_groundedness_reads_the_definition_of_a_candidate_that_states_its_members():
    response = panel("weo-034")
    last = response["parts"][0]["candidates"][-1]
    shape = panel_datasets(last["dataset"]["id"])["definition"]["shape"]
    redefine(last, shape={**shape, "population_type": "TwinPop"})
    last["members"] = {"count": 1}
    graph = KnownGraph(frozenset({"TwinPop"}))
    result = CHECKS["groundedness"](make_case({"candidates": {}}), response, ctx_with(graph=graph))
    assert result.verdict == FAIL
    assert "TwinPop" in result.detail


@pytest.mark.parametrize(
    ("graph", "response", "verdict", "infra"),
    [
        pytest.param(RaisingGraphClient(), grounded_answer(), U, True, id="graph-error"),
        pytest.param(None, grounded_answer(), U, True, id="no-graph-client"),
        pytest.param(KnownGraph(), {"status": "declined", "parts": []}, NA, False, id="no-refs"),
    ],
)
def test_groundedness_infra_and_nothing_to_check(graph, response, verdict, infra: bool):
    result = CHECKS["groundedness"](make_case({"definite": {}}), response, ctx_with(graph=graph))
    assert (result.verdict, result.infra) == (verdict, infra)


def test_groundedness_lets_an_error_that_is_no_read_failure_propagate():
    """A bug in the check or its client stops the run; it is no infrastructure result."""
    graph = RaisingGraphClient(ValueError("a bug"))
    with pytest.raises(ValueError, match="a bug"):
        CHECKS["groundedness"](
            make_case({"definite": {}}), grounded_answer(), ctx_with(graph=graph)
        )


def test_groundedness_reads_a_renamed_field_as_unverifiable():
    """The schema renames a part's `names`, so the references there cannot be read."""
    renamed = answer_contract()
    for status in ("Definite", "Candidates", "NoData", "Unsupported"):
        part = renamed["components"]["schemas"][f"Part{status}"]["properties"]
        part["labels"] = part.pop("names")
    ctx = panel_context(schema=WireSchema.from_openapi(renamed), graph=KnownGraph(), side="base")
    result = score_results(make_case({"definite": {}}), grounded_answer(), ctx)["groundedness"]
    assert (result.verdict, result.infra) == (U, False)


@pytest.mark.parametrize(
    ("response", "verdict"),
    [
        pytest.param(panel("crs-032"), PASS, id="answer"),
        pytest.param({"task_error": "ReadTimeout: timed out"}, FAIL, id="task-error"),
    ],
)
def test_task_outcome(response, verdict, ctx: ScoreContext):
    assert CHECKS["task_outcome"](make_case({"definite": {}}), response, ctx).verdict == verdict


@pytest.mark.parametrize(
    ("repeat", "run_agreement", "verdict"),
    [
        pytest.param(None, (3, 5), NA, id="no-repeat"),
        pytest.param(5, None, NA, id="scored-alone"),
        pytest.param(5, (5, 5), PASS, id="every-run-agrees"),
        pytest.param(5, (6, 6), PASS, id="more-runs-agree"),
        pytest.param(5, (4, 5), FAIL, id="one-run-differs"),
        pytest.param(5, (3, 3), FAIL, id="too-few-runs"),
    ],
)
def test_agreement(repeat, run_agreement, verdict, ctx: ScoreContext):
    case = make_case({"definite": {}}).model_copy(update={"repeat": repeat})
    scored = dataclasses.replace(ctx, run_agreement=run_agreement)
    assert CHECKS["agreement"](case, panel("crs-032"), scored).verdict == verdict


def test_score_skips_the_modal_only_checks_on_other_samples():
    case = make_case({"definite": {}})
    verdicts = score(case, panel("crs-032"), ctx_with(graph=KnownGraph()), skip=MODAL_ONLY_CHECKS)
    assert list(verdicts) == [name for name in CHECK_NAMES if name != "materialisation"]
