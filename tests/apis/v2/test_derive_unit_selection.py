"""A derived operation can pin the exact unit it reads."""

import json

import pytest

from dfo_analysis_engine.definition.lines import Lines
from dfo_apis.datasets.analysis.builds.tree import InputVersion, derived_request
from dfo_apis.stores.specs.derived import canonical_derived


@pytest.mark.parametrize(
    ("step", "expected"),
    [
        ({"op": "aggregate", "by": "recipient", "unit": "USD"}, {"unit": "USD"}),
        (
            {"op": "rank", "by": "value", "unit": {"currency": "USD", "prices": "current"}},
            {"unit": {"currency": "USD", "prices": "current"}},
        ),
        ({"op": "growth", "unit": "USD"}, {"unit": "USD"}),
        (
            {"op": "compare", "of": "b", "input_unit": "USD", "of_unit": "EUR"},
            {"right_unit": "USD", "left_unit": "EUR"},
        ),
        (
            {"op": "compare", "operation": "sum", "of": "b", "input_unit": "USD", "of_unit": "EUR"},
            {"left_unit": "USD", "right_unit": "EUR"},
        ),
        (
            {
                "op": "share",
                "of": "b",
                "by": "recipient",
                "match": "keyed",
                "input_unit": "USD",
                "of_unit": "EUR",
            },
            {"numerator_unit": "USD", "denominator_unit": "EUR"},
        ),
        (
            {"op": "join", "of": "b", "by": "recipient", "input_unit": "USD", "of_unit": "EUR"},
            {"left_unit": "USD", "right_unit": "EUR"},
        ),
    ],
)
def test_units_reach_the_engine(step, expected):
    definition = {
        "identity_version": 2,
        "inputs": {"a": "spec_" + "a" * 32, "b": "spec_" + "b" * 32},
        "steps": [{"as": "x", "input": "a", **step}],
    }
    canonical = json.loads(canonical_derived(definition, aliases={}))
    versions = {
        name: InputVersion(dataset_id=value, version_id="cv_" + "a" * 32)
        for name, value in canonical["inputs"].items()
    }
    lines = {name: Lines(keys=frozenset({"recipient"}), base=True) for name in versions}
    request = derived_request(canonical, versions=versions, lines=lines, growth_from={"x": "2020"})
    arguments = request.model_dump(mode="json", exclude_none=True)["tree"]["arguments"]
    assert {key: arguments[key] for key in expected} == expected


def test_mixed_unit_result_matches_the_legacy_engine():
    from dfo_frame_grammar import Frame, canonical_frame_bytes
    from dfo_frame_grammar.grammar import unit_cell_from_json

    from dfo_analysis_engine.verbs.aggregate import run_aggregate
    from dfo_apis.datasets.analysis.runner.computing import compute_analysis
    from tests.apis.datasets.analysis.builds.test_tree import _A, _B, _BY_RECIPIENT, _Frames

    usd = {"currency": "USD", "prices": "current"}
    eur = {"currency": "EUR", "prices": "constant", "base_year": 2020, "deflation_basis": "donor"}
    frame = Frame.build(
        role_keys=["recipient"],
        rows=[
            {
                "stat_var": "dcid:SV",
                "recipient": recipient,
                "time_period": "2020",
                "value": value,
                "unit": unit,
            }
            for recipient, value, unit in [
                ("country/KEN", 10.0, usd),
                ("country/KEN", 99.0, eur),
                ("country/UGA", 20.0, usd),
                ("country/UGA", 98.0, eur),
                ("country/KEN", 3.0, None),
            ]
        ],
    )
    step = {
        "as": "x",
        "op": "aggregate",
        "input": "a",
        "by": ["recipient"],
        "operation": "sum",
        "unit": usd,
    }
    definition = {
        "identity_version": 2,
        "inputs": {"a": _A.dataset_id, "b": _B.dataset_id},
        "steps": [step],
    }
    request = derived_request(
        definition, versions={"a": _A, "b": _B}, lines={"a": _BY_RECIPIENT, "b": _BY_RECIPIENT}
    )
    evaluation = compute_analysis(
        request, source=_Frames({_A.version_id: frame, _B.version_id: frame})
    ).evaluation
    from dfo_apis.datasets.analysis.builds.findings import UnitsLeftOut, units_left_out

    assert units_left_out(evaluation)
    warning = UnitsLeftOut()
    assert warning.code == "units_left_out"
    assert "left out rows in other units" in warning.stated(None)[0]
    only_usd = Frame.build(
        role_keys=["recipient"],
        rows=[
            {
                "stat_var": "dcid:SV",
                "recipient": "country/KEN",
                "time_period": "2020",
                "value": 10.0,
                "unit": usd,
            }
        ],
    )
    single = compute_analysis(
        request, source=_Frames({_A.version_id: only_usd, _B.version_id: only_usd})
    ).evaluation
    assert not units_left_out(single)
    actual = evaluation.frame
    assert any(
        drop.reason == "unit_unbound" and drop.rows == 1
        for step in evaluation.steps
        for drop in step.dropped_keys
    )
    expected = run_aggregate(
        frame,
        group_by=["recipient", "time_period"],
        aggregation="sum",
        pinned_unit=unit_cell_from_json(usd),
    ).frame
    assert canonical_frame_bytes(actual) == canonical_frame_bytes(expected)


@pytest.mark.parametrize(
    "unit", ["", {}, {"currency": "USD", "prices": "constant"}, {"numerator": "USD"}]
)
def test_invalid_unit_is_rejected_by_identity_and_schema(unit):
    from dfo_spec_kit.identity import IdentityError
    from jsonschema import Draft202012Validator

    from dfo_apis.stores.specs.derived import DERIVED

    definition = {
        "identity_version": 2,
        "inputs": {"a": "spec_" + "a" * 32},
        "steps": [{"as": "x", "input": "a", "op": "aggregate", "by": "recipient", "unit": unit}],
    }
    with pytest.raises(IdentityError):
        canonical_derived(definition, aliases={})
    assert not Draft202012Validator(DERIVED.json_schema()).is_valid(definition)


def test_missing_unit_refuses_with_candidates():
    from dfo_analysis_engine.refusal import AnalysisRefused
    from dfo_apis.datasets.analysis.runner.computing import compute_analysis
    from tests.apis.datasets.analysis.builds.test_tree import _A, _B, _BY_RECIPIENT, _frame, _Frames

    frame = _frame([("country/KEN", "2020", 10.0)])
    step = {
        "as": "x",
        "op": "aggregate",
        "input": "a",
        "by": ["recipient"],
        "operation": "sum",
        "unit": "EUR",
    }
    definition = {
        "identity_version": 2,
        "inputs": {"a": _A.dataset_id, "b": _B.dataset_id},
        "steps": [step],
    }
    request = derived_request(
        definition, versions={"a": _A, "b": _B}, lines={"a": _BY_RECIPIENT, "b": _BY_RECIPIENT}
    )
    with pytest.raises(AnalysisRefused) as refused:
        compute_analysis(request, source=_Frames({_A.version_id: frame, _B.version_id: frame}))
    assert refused.value.refusal.code == "unit_heterogeneous"
    assert refused.value.refusal.fix["units"] == ["USD"]


@pytest.mark.parametrize(
    "unit",
    [
        "dcid:USDollar",
        {
            "currency": "EUR",
            "prices": "constant",
            "base_year": 2020,
            "deflation_basis": "donor",
            "recipe": "rate-1",
        },
        {
            "numerator": {"currency": "USD", "prices": "current"},
            "denominator": {"stat_var": "dcid:Count_Person"},
        },
    ],
)
def test_exact_candidate_survives_canonicalisation_and_schema(unit):
    from jsonschema import Draft202012Validator

    from dfo_apis.stores.specs.derived import DERIVED

    definition = {
        "identity_version": 2,
        "inputs": {"a": "spec_" + "a" * 32},
        "steps": [{"as": "x", "input": "a", "op": "aggregate", "by": "recipient", "unit": unit}],
    }
    assert Draft202012Validator(DERIVED.json_schema()).is_valid(definition)
    assert json.loads(canonical_derived(definition, aliases={}))["steps"][0]["unit"] == unit


def test_unpinned_canonical_identity_remains_unchanged():
    definition = {
        "identity_version": 2,
        "inputs": {"a": "spec_" + "a" * 32},
        "steps": [{"as": "x", "input": "a", "op": "aggregate", "by": "recipient"}],
    }
    assert canonical_derived(definition, aliases={}) == (
        b'{"identity_version":2,"inputs":{"a":"spec_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"},"steps":[{"as":"x","by":["recipient"],"input":"a","op":"aggregate","operation":"sum"}]}'
    )


def test_conversion_recipe_is_part_of_exact_unit_selection():
    from dfo_frame_grammar import Frame

    from dfo_apis.datasets.analysis.runner.computing import compute_analysis
    from tests.apis.datasets.analysis.builds.test_tree import _A, _B, _BY_RECIPIENT, _Frames

    selected = {"currency": "USD", "prices": "current", "recipe": "chosen"}
    other = {"currency": "USD", "prices": "current", "recipe": "other"}
    frame = Frame.build(
        role_keys=["recipient"],
        rows=[
            {
                "stat_var": "dcid:SV",
                "recipient": "country/KEN",
                "time_period": "2020",
                "value": value,
                "unit": unit,
            }
            for value, unit in [(10.0, selected), (99.0, other)]
        ],
    )
    definition = {
        "identity_version": 2,
        "inputs": {"a": _A.dataset_id, "b": _B.dataset_id},
        "steps": [
            {
                "as": "x",
                "input": "a",
                "op": "aggregate",
                "by": ["recipient"],
                "operation": "sum",
                "unit": selected,
            }
        ],
    }
    request = derived_request(
        definition, versions={"a": _A, "b": _B}, lines={"a": _BY_RECIPIENT, "b": _BY_RECIPIENT}
    )
    result = compute_analysis(
        request, source=_Frames({_A.version_id: frame, _B.version_id: frame})
    ).evaluation.frame
    assert result.table.column("value").to_pylist() == [10.0]
