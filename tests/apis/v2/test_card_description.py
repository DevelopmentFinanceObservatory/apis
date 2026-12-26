"""What `/v2` settles in a card's description beside its rows and its component's warnings."""

from __future__ import annotations

from typing import get_args

import pytest

from dfo_apis.v2.card_description import beside_rows, beside_warnings
from dfo_data_tools.assembler.mint.provenance import WARNINGS_AS_CAVEATS
from dfo_data_tools.description.records.facts import CaveatFact
from tests.apis.v2.support import contract


def _described(**members):
    return {
        "about": {"unit": None},
        "freshness": {"partial_periods": []},
        "steps": [],
        "caveats": [],
        "gaps": [],
        **members,
    }


@pytest.mark.parametrize(
    "unit, labels, expected",
    [
        ({"ref": "USDollar"}, ["Current US dollars"] * 2, "Current US dollars"),
        ({"ref": "USDollar", "label": "US dollars"}, ["Current US dollars"], "Current US dollars"),
        ({"ref": "USDollar", "label": "US dollars"}, [None], "US dollars"),
    ],
)
def test_a_description_names_the_unit_of_the_rows(unit, labels, expected):
    stated = _described(about={"unit": unit}, gaps=["about.unit.label", "lead"])
    rows = [{"unit_label": label} for label in labels]

    made = beside_rows(stated, rows, calculation=False)

    assert made["about"]["unit"].get("label") == expected
    known = expected is not None and "label" not in unit
    assert "lead" in made["gaps"] and (not known or made["gaps"] == ["lead"])


_AID, _GDP = {"ref": "CurrencyUSD", "label": "US dollars"}, {"ref": "USDollar", "label": "dollars"}
_PEOPLE = {"stat_var": "Count_Person", "label": "Count_Person"}
_SIDES = ["about.unit.numerator.label", "about.unit.denominator.label"]


@pytest.mark.parametrize(
    ("sides", "label", "said", "left"),
    [
        (
            (_GDP, _PEOPLE),
            "Current PPP international dollars per Total population",
            ("Current PPP international dollars", "Total population"),
            [],
        ),
        (
            (_AID, {"stat_var": "Count_Birth", "label": "Births per year"}),
            "Deaths per 1,000 people per Births per year",
            ("Deaths per 1,000 people", "Births per year"),
            [],
        ),
        (
            ({"ref": "Rate", "label": "Deaths per 1,000 people"}, _PEOPLE),
            "Deaths per 1,000 people per Total population",
            ("Deaths per 1,000 people", "Total population"),
            [],
        ),
        (
            (_AID, _PEOPLE),
            "Deaths per 1,000 people per Total population",
            ("US dollars", "Count_Person"),
            [*_SIDES, "steps.s2.unit.label"],
        ),
        ((_AID, _GDP), "Ratio", ("US dollars", "US dollars"), _SIDES[:1]),
        (
            (_AID, _PEOPLE),
            "In current prices",
            ("US dollars", "Count_Person"),
            [*_SIDES, "steps.s2.unit.label"],
        ),
    ],
    ids=[
        "both-sides",
        "per-in-the-denominator",
        "per-in-the-numerator",
        "per-of-an-unknown-side",
        "one-unit",
        "sides-not-named",
    ],
)
def test_a_quotient_has_the_unit_of_its_rows_on_the_card_and_on_its_last_step(
    sides, label, said, left
):
    unit = dict(zip(("numerator", "denominator"), sides, strict=True))
    bare = {
        side: {name: value for name, value in each.items() if name != "label"}
        for side, each in unit.items()
    }
    steps = [
        {"id": "s1", "op": "aggregate", "input": "s0", "kept": {}, "left_out": [], "unit": unit},
        {"id": "s2", "op": "quotient", "inputs": {}, "kept": {}, "left_out": [], "unit": bare},
        {"id": "s3", "op": "select", "input": "s2", "kept": {}, "left_out": [], "unit": None},
    ]
    stated = _described(about={"unit": unit}, steps=steps, gaps=[*_SIDES, "steps.s2.unit.label"])

    made = beside_rows(stated, [{"unit_label": label}], calculation=True)

    assert tuple(side["label"] for side in made["about"]["unit"].values()) == said
    # A client shows one unit on both sides as a ratio.
    shown = made["about"]["unit"]
    assert (shown["numerator"] == shown["denominator"]) == (label == "Ratio")
    named = label == "Ratio" or shown != unit
    assert [step["unit"] for step in made["steps"]] == (
        [unit, shown, None] if named else [unit, bare, None]
    )
    assert made["gaps"] == left


_DOLLARS = {"ref": "USDollar", "label": "US dollars"}
_PPP = "Current PPP international dollars"


def _made(step_id, op, unit=None, **read):
    return {"id": step_id, "op": op, "unit": unit, "kept": {}, **read}


_AID_AND_GDP = [
    _made("aid", "filter", _DOLLARS, input="s0"),
    _made("gdp", "filter", _DOLLARS, input="s1"),
]


@pytest.mark.parametrize(
    ("steps", "sides", "label", "said"),
    [
        (
            [
                *_AID_AND_GDP,
                _made("both", "join", _DOLLARS, inputs={"left": "aid", "right": "gdp"}),
            ],
            None,
            _PPP,
            {},
        ),
        (
            [
                *_AID_AND_GDP,
                _made("both", "join", _DOLLARS, inputs={"left": "aid", "right": "gdp"}),
                _made("top", "rank", _DOLLARS, input="both"),
            ],
            None,
            _PPP,
            {},
        ),
        (
            [*_AID_AND_GDP, _made("top", "rank", _DOLLARS, input="gdp")],
            None,
            _PPP,
            {"gdp": _PPP, "top": _PPP},
        ),
        (
            [
                *_AID_AND_GDP,
                _made("sum", "sum", _DOLLARS, inputs={"left": "aid", "right": "gdp"}),
            ],
            None,
            "Current US dollars",
            {"sum": "Current US dollars"},
        ),
        (
            [
                *_AID_AND_GDP,
                _made("over", "quotient", inputs={"numerator": "aid", "denominator": "gdp"}),
            ],
            (_DOLLARS, _DOLLARS),
            f"Current US dollars per {_PPP}",
            {"aid": "Current US dollars", "gdp": _PPP},
        ),
        (
            [
                _AID_AND_GDP[0],
                _made("over", "quotient", inputs={"numerator": "aid", "denominator": "aid"}),
            ],
            (_DOLLARS, _DOLLARS),
            f"Current US dollars per {_PPP}",
            {},
        ),
        (
            [_AID_AND_GDP[0], _made("into", "convert", _DOLLARS, input="aid")],
            None,
            "Current US dollars",
            {"into": "Current US dollars"},
        ),
    ],
    ids=["join", "over-a-join", "one-input", "sum", "quotient", "one-step-two-names", "convert"],
)
def test_the_steps_that_the_figures_came_through_name_the_unit_of_the_card(
    steps, sides, label, said
):
    """Aid in US dollars and GDP in purchasing-power ones have one ref. A step of the one never has
    the words of the other."""
    unit = (
        _DOLLARS if sides is None else dict(zip(("numerator", "denominator"), sides, strict=True))
    )
    steps = [each | {"unit": unit} if each["op"] == "quotient" else each for each in steps]
    stated = _described(about={"unit": unit}, steps=steps)

    made = beside_rows(stated, [{"unit_label": label}], calculation=True)["steps"]

    found = {step["id"]: step["unit"]["label"] for step in made if step["op"] != "quotient"}
    assert found == dict.fromkeys(found, "US dollars") | said


def test_a_card_of_two_units_states_neither():
    stated = _described(about={"unit": _GDP}, gaps=["about.unit.label"])
    rows = [{"unit_label": label} for label in ("Current US dollars", "Current euros")]

    made = beside_rows(stated, rows, calculation=False)

    assert (made["about"]["unit"], made["gaps"]) == (None, ["about.unit"])


def test_what_nobody_counted_is_named_as_unknown():
    counted = {"id": "s3", "op": "rank", "input": "s2", "kept": {}, "left_out": [], "unit": None}
    steps = [
        {"id": "s1", "op": "retrieve"},
        {"id": "s2", "op": "aggregate", "input": "s1"},
        counted,
    ]
    stated = _described(steps=steps, freshness={"partial_periods": None})

    made = beside_rows(stated, [], calculation=True)

    assert made["gaps"] == [
        "freshness.partial_periods",
        "steps.s2.kept",
        "steps.s2.left_out",
        "steps.s2.unit",
        "steps.s1.summed",
    ]
    assert made["steps"] == steps


@pytest.mark.parametrize(
    ("kind", "severity"),
    [
        ("estimated", "warn"),
        ("provisional", "warn"),
        ("break_in_series", "warn"),
        ("coverage_gap", "warn"),
        ("reporters_summed", "warn"),
        ("reporters_combined", "warn"),
        ("change_left_out", "info"),
        ("places_or_donors_overlap", "warn"),
        ("official_donors_read", "info"),
        ("unknown_to_the_contract", "warn"),
    ],
)
def test_a_caveat_says_whether_it_concerns_the_figures(kind, severity):
    """Composed at the read, whatever the version stores."""
    caveat = {"kind": kind, "text": "Mine."}

    made = beside_rows(_described(caveats=[caveat]), [], calculation=False)

    assert made["caveats"] == [caveat | {"severity": severity}]
    assert "severity" not in caveat


def test_the_contract_declares_a_severity_for_each_kind_of_caveat():
    declared = contract()["x-warning-codes"].keys() | contract()["x-caveat-kinds"].keys()
    caveat = contract()["components"]["schemas"]["Description"]["properties"]["caveats"]["items"]
    listed = {*caveat["properties"]["kind"]["anyOf"][0]["enum"]}
    composed = {*get_args(CaveatFact.model_fields["kind"].annotation), *WARNINGS_AS_CAVEATS}

    assert composed <= listed <= declared


_ENTITY = {"ref": "country/KEN"}


@pytest.mark.parametrize(
    "caveat, code, trace",
    [
        ({"kind": "official_donors_read"}, "official_donors_read", {}),
        ({"kind": "reporters_summed", "step": "s1"}, "reporters_summed", {}),
        ({"kind": "reporters_combined", "count": 2}, "reporters_combined", {}),
        ({"kind": "estimated", "step": "s1"}, "deflator_projected", {}),
        ({"kind": "coverage_gap", "step": "s1"}, "deflator_missing_omitted", {}),
        ({"kind": "coverage_gap", "entities": [_ENTITY]}, "withheld_by_registry", {}),
        (
            {"kind": "coverage_gap", "entities": [_ENTITY]},
            "un_system_unavailable",
            {
                "coverage_gaps": [{"entities": ["dcid:country/KEN"]}],
                "origin_gaps": [
                    {"code": "un_system_unavailable", "entities": ["dcid:country/KEN"]}
                ],
            },
        ),
    ],
)
def test_a_caveat_that_repeats_a_warning_is_stated_as_the_warning(caveat, code, trace):
    other = {"kind": "break_in_series", "series": [{"ref": "a"}], "text": "Another."}
    stated = _described(
        steps=[{"id": "s1", "op": "convert"}],
        caveats=[{**caveat, "text": "Mine."}, {**caveat, "text": "Mine."}, other],
        gaps=["caveats.0.entities.0.label", "caveats.2.series.0.label", "lead"],
    )

    made = beside_warnings(
        stated, [{"code": code, "detail": "Theirs.", "severity": "told"}], trace=trace
    )

    assert made["caveats"] == [{"kind": code, "text": "Theirs.", "severity": "told"}, other]
    assert made["gaps"] == ["caveats.1.series.0.label", "lead"]
    unrelated = [{"code": "not_kept", "detail": "Theirs.", "severity": "info"}]
    assert beside_warnings(stated, unrelated, trace=trace) == stated


@pytest.mark.parametrize(
    "caveat, trace",
    [
        ({"step": "s1"}, {}),
        ({"entities": [_ENTITY]}, {"coverage_gaps": [{"entities": ["dcid:country/KEN"]}]}),
    ],
)
def test_a_gap_of_another_cause_keeps_its_own_words(caveat, trace):
    stated = _described(
        steps=[{"id": "s1", "op": "aggregate"}],
        caveats=[{"kind": "coverage_gap", "text": "Mine.", **caveat}],
    )
    warnings = [
        {"code": "un_system_unavailable", "detail": "Theirs.", "severity": "warn"},
        {"code": "deflator_missing_omitted", "detail": "Theirs.", "severity": "warn"},
    ]

    assert beside_warnings(stated, warnings, trace=trace) == stated


@pytest.mark.parametrize("code", ["unit_not_as_stated", "unit_conversion_unavailable"])
def test_a_wrong_unit_is_the_first_caveat_beside_the_unit_the_description_names(code):
    held = {"kind": "break_in_series", "series": [{"ref": "a"}], "text": "Mine."}
    caution = {
        "code": code,
        "detail": "Not in that unit.",
        "severity": "degraded",
    }
    said = {
        "kind": code,
        "text": "Not in that unit.",
        "severity": "degraded",
    }
    gaps = ["caveats.0.series.0.label", "caveats.49.series.0.label"]

    made = beside_warnings(_described(caveats=[held] * 50, gaps=gaps), [caution, caution], trace={})

    assert made["caveats"] == [said, *[held] * 49]
    assert made["gaps"] == ["caveats.1.series.0.label"]
    assert beside_warnings(_described(), [caution], trace={})["caveats"] == [said]


@pytest.mark.parametrize("op", ["share", "quotient", "sum"])
@pytest.mark.parametrize("params", [{}, {"counted_as_zero": True}, {"zero_year": 2015}], ids=str)
def test_a_share_of_a_total_that_counts_a_year_as_zero_does_not_say_both_sides_report(op, params):
    text = "Took s1 as a share of s2 for each year both report: 3 recipients kept."
    params = {"counted_as_zero": True, **params} if "zero_year" in params else params
    warning = {
        "code": "date_coverage_partial",
        "detail": "Zero.",
        "severity": "warn",
        "params": params,
    }
    described = _described(steps=[{"id": "s3", "op": op, "text": text}])

    [step] = beside_warnings(described, [warning], trace={})["steps"]

    total_at_zero = params == {"counted_as_zero": True} and op != "sum"
    assert step["text"] == (text.replace(" both report", "") if total_at_zero else text)


@pytest.mark.parametrize("as_zero", [True, False])
def test_an_average_that_counts_a_year_as_zero_does_not_say_it_skips_the_year(as_zero):
    text = "Aggregated s1, skipping absent values: kept 2 values."
    steps = [
        {"id": "s2", "op": "aggregate", "text": text},
        {"id": "s3", "op": "rank", "text": text},
    ]
    warning = {"code": "date_coverage_partial", "detail": "Zero.", "severity": "warn"}
    if as_zero:
        warning["params"] = {"counted_as_zero": True}

    [average, other] = beside_warnings(_described(steps=steps), [warning], trace={})["steps"]

    assert average["text"] == ("Aggregated s1: kept 2 values." if as_zero else text)
    assert other["text"] == text
