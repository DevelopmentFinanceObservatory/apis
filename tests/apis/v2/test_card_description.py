"""What `/v2` settles in a card's description beside its rows and its component's warnings."""

from __future__ import annotations

import pytest

from dfo_apis.v2.card_description import beside_rows, beside_warnings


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
        [shown, shown, None] if named else [unit, bare, None]
    )
    assert made["gaps"] == left


def test_each_step_names_a_unit_as_the_card_does():
    """A step in what both sides are, under two names, keeps its own words, since either may be
    its."""
    dollars = {"ref": "USDollar", "label": "US dollars"}
    unit = {"numerator": dollars, "denominator": _PEOPLE}
    steps = [{"id": "s1", "op": "aggregate", "input": "s0", "kept": {}, "unit": dollars}]

    def step_unit(unit, label):
        stated = _described(about={"unit": unit}, steps=steps)
        [step] = beside_rows(stated, [{"unit_label": label}], calculation=True)["steps"]
        return step["unit"]["label"]

    assert step_unit(dollars, "Current US dollars") == "Current US dollars"
    assert step_unit(unit, "Current US dollars per Total population") == "Current US dollars"
    both = unit | {"denominator": dollars}
    said = "Current US dollars per Constant 2015 US dollars"
    assert step_unit(both, said) == "US dollars"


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

    made = beside_warnings(stated, [{"code": code, "detail": "Theirs."}], trace=trace)

    assert made["caveats"] == [{"kind": code, "text": "Theirs."}, other]
    assert made["gaps"] == ["caveats.1.series.0.label", "lead"]
    unrelated = [{"code": "not_kept", "detail": "Theirs."}]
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
        {"code": "un_system_unavailable", "detail": "Theirs."},
        {"code": "deflator_missing_omitted", "detail": "Theirs."},
    ]

    assert beside_warnings(stated, warnings, trace=trace) == stated


def test_a_wrong_unit_is_the_first_caveat_beside_the_unit_the_description_names():
    held = {"kind": "break_in_series", "series": [{"ref": "a"}], "text": "Mine."}
    caution = {"code": "unit_conversion_unavailable", "detail": "Not in that unit."}
    said = {"kind": "unit_conversion_unavailable", "text": "Not in that unit."}
    gaps = ["caveats.0.series.0.label", "caveats.49.series.0.label"]

    made = beside_warnings(_described(caveats=[held] * 50, gaps=gaps), [caution, caution], trace={})

    assert made["caveats"] == [said, *[held] * 49]
    assert made["gaps"] == ["caveats.1.series.0.label"]
    assert beside_warnings(_described(), [caution], trace={})["caveats"] == [said]
