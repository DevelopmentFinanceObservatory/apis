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
        ({"ref": "USDollar", "label": "US dollars"}, ["Current US dollars", "Euro"], "US dollars"),
        ({"ref": "USDollar", "label": "US dollars"}, [None], "US dollars"),
        ({"numerator": {}, "denominator": {}}, ["In current prices"], None),
    ],
)
def test_a_description_names_the_unit_of_the_rows(unit, labels, expected):
    stated = _described(about={"unit": unit}, gaps=["about.unit.label", "lead"])
    rows = [{"unit_label": label} for label in labels]

    made = beside_rows(stated, rows, calculation=False)

    assert made["about"]["unit"].get("label") == expected
    known = expected is not None and "label" not in unit
    assert "lead" in made["gaps"] and (not known or made["gaps"] == ["lead"])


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
