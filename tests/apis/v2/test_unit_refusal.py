"""Unit candidates in synchronous and stored v2 problems."""

import json

from dfo_analysis_engine.definition.lines import Lines
from dfo_analysis_engine.refusal import AnalysisRefused, Refusal
from dfo_apis.datasets.execution.v2_jobs import step_refused_problem
from dfo_apis.v2.codes import error_body, stored_problem


def test_unit_candidates_survive_a_stored_problem_round_trip():
    units = [
        "dcid:USDollar",
        {"currency": "EUR", "prices": "constant", "base_year": 2020, "deflation_basis": "donor"},
    ]
    refused = AnalysisRefused(
        Refusal.unit_heterogeneous(
            parameter="unit",
            units=["dcid:USDollar", __import__("dfo_frame_grammar").unit_cell_from_json(units[1])],
        ),
        verb="aggregate",
        path=(),
    )
    definition = {
        "inputs": {"a": "spec_" + "a" * 32},
        "steps": [
            {"as": "x", "op": "aggregate", "input": "a", "by": ["recipient"], "operation": "sum"}
        ],
    }
    stored = step_refused_problem(
        refused,
        definition=definition,
        lines={"a": Lines(keys=frozenset({"recipient"}))},
        labels=lambda _: {},
    )
    expected = {"step": "x", "side": "input", "units": units}
    assert stored["params"] == expected
    persisted = json.loads(json.dumps(stored))
    assert error_body(stored_problem(persisted))["params"] == expected

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from dfo_apis.v2.jobs import job_problem
    from dfo_apis.v2.problems import ProblemError, _on_problem

    app = FastAPI()
    app.add_exception_handler(ProblemError, _on_problem)

    @app.get("/build")
    def build():
        raise stored_problem(persisted)

    response = TestClient(app).get("/build")
    assert response.status_code == 422
    assert (
        response.json()["params"] == job_problem(persisted, job_id="job_test")["params"] == expected
    )


def test_ambiguous_side_and_incomplete_candidates_are_not_published():
    from dataclasses import replace

    from dfo_apis.datasets.execution.v2_jobs import _unit_candidates

    definition = {
        "inputs": {"a": "spec_" + "a" * 32, "b": "spec_" + "b" * 32},
        "steps": [{"as": "x", "op": "compare", "input": "a", "of": "b", "operation": "difference"}],
    }
    base = Refusal.unit_heterogeneous(parameter="left_unit or right_unit", units=["USD", "EUR"])

    def refused(fix, side):
        return AnalysisRefused(replace(base, fix=fix, unit_side=side), verb="compare", path=())

    assert _unit_candidates(refused(base.fix, None), definition) is None
    assert _unit_candidates(refused(base.fix, "right"), definition) == {
        "step": "x",
        "side": "input",
        "units": ["USD", "EUR"],
    }
    assert _unit_candidates(refused(base.fix, "left"), definition) == {
        "step": "x",
        "side": "of",
        "units": ["USD", "EUR"],
    }
    assert _unit_candidates(refused({**base.fix, "bounded": False}, "left"), definition) is None
    assert (
        _unit_candidates(
            refused({**base.fix, "disambiguation": {"candidates": [{"id": "USD"}]}}, "left"),
            definition,
        )
        is None
    )
    oversized = Refusal.unit_heterogeneous(parameter="unit", units=[f"unit{i}" for i in range(11)])
    assert (
        _unit_candidates(
            AnalysisRefused(oversized, verb="aggregate", path=()),
            {"steps": [{"as": "x", "op": "aggregate", "input": "a"}]},
        )
        is None
    )


def test_engine_tracks_the_side_without_changing_the_v1_refusal():
    import pytest
    from dfo_frame_grammar import Frame

    from dfo_analysis_engine.kernel.common import UnitHeterogeneousError, narrow_and_resolve
    from dfo_analysis_engine.run.engine_refusals import refusal_for_engine_error

    frame = Frame.build(
        role_keys=["recipient"],
        rows=[
            {
                "stat_var": "dcid:SV",
                "recipient": "country/KEN",
                "time_period": "2020",
                "value": 1.0,
                "unit": unit,
            }
            for unit in ("USD", "EUR")
        ],
    )
    with pytest.raises(UnitHeterogeneousError) as raised:
        narrow_and_resolve(frame, side="right")
    refusal = refusal_for_engine_error("compare", raised.value)
    assert refusal is not None
    assert refusal.unit_side == "right"
    assert "unit_side" not in refusal.as_json()
    assert "side" not in refusal.fix


def test_a_real_paired_computation_reports_its_failing_derive_side():
    import pytest
    from dfo_frame_grammar import Frame

    from dfo_apis.datasets.analysis.builds.tree import derived_request
    from dfo_apis.datasets.analysis.runner.computing import compute_analysis
    from tests.apis.datasets.analysis.builds.test_tree import _A, _B, _BY_RECIPIENT, _Frames

    def frame(units, value):
        return Frame.build(
            role_keys=["recipient"],
            rows=[
                {
                    "stat_var": "dcid:SV",
                    "recipient": "country/KEN",
                    "time_period": "2020",
                    "value": value,
                    "unit": unit,
                }
                for unit in units
            ],
        )

    definition = {
        "identity_version": 2,
        "inputs": {"a": _A.dataset_id, "b": _B.dataset_id},
        "steps": [{"as": "x", "op": "compare", "input": "a", "of": "b", "operation": "difference"}],
    }
    request = derived_request(
        definition, versions={"a": _A, "b": _B}, lines={"a": _BY_RECIPIENT, "b": _BY_RECIPIENT}
    )
    with pytest.raises(AnalysisRefused) as raised:
        compute_analysis(
            request,
            source=_Frames(
                {_A.version_id: frame(["USD"], 50.0), _B.version_id: frame(["USD", "EUR"], 10.0)}
            ),
        )
    body = step_refused_problem(
        raised.value,
        definition=definition,
        lines={"a": _BY_RECIPIENT, "b": _BY_RECIPIENT},
        labels=lambda _: {},
    )
    assert body["params"] == {"step": "x", "side": "of", "units": ["EUR", "USD"]}

    choice = body["params"]["units"][1]
    retry = {**definition, "steps": [{**definition["steps"][0], "of_unit": choice}]}
    result = compute_analysis(
        derived_request(
            retry, versions={"a": _A, "b": _B}, lines={"a": _BY_RECIPIENT, "b": _BY_RECIPIENT}
        ),
        source=_Frames(
            {_A.version_id: frame(["USD"], 50.0), _B.version_id: frame(["USD", "EUR"], 10.0)}
        ),
    )
    assert result.evaluation.frame.table.column("value").to_pylist() == [40.0]
    wrong = {**definition, "steps": [{**definition["steps"][0], "input_unit": choice}]}
    with pytest.raises(AnalysisRefused):
        compute_analysis(
            derived_request(
                wrong, versions={"a": _A, "b": _B}, lines={"a": _BY_RECIPIENT, "b": _BY_RECIPIENT}
            ),
            source=_Frames(
                {_A.version_id: frame(["USD"], 50.0), _B.version_id: frame(["USD", "EUR"], 10.0)}
            ),
        )


def test_an_overlarge_candidate_is_not_partially_published():
    from dfo_frame_grammar import unit_cell_from_json

    from dfo_apis.datasets.execution.v2_jobs import _unit_candidates

    large = unit_cell_from_json({"currency": "USD", "prices": "current", "recipe": "x" * 5000})
    refused = AnalysisRefused(
        Refusal.unit_heterogeneous(parameter="unit", units=[large]), verb="aggregate", path=()
    )
    definition = {"steps": [{"as": "x", "op": "aggregate", "input": "a"}]}
    assert _unit_candidates(refused, definition) is None
