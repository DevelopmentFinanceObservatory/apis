"""The sentences of a calculation's warnings (`reader_words`), which name no step or input."""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping
from typing import Any

import pytest

from dfo_analysis_engine.kernel.memberships import CountedTwice
from dfo_analysis_engine.run.evaluate import DropReason
from dfo_analysis_engine.run.one_year import OneYearGroup, OneYearMembers, YearFigures
from dfo_analysis_engine.spec.frame_ref import FrameRef
from dfo_apis.datasets.analysis.builds.findings import (
    _KINDS,
    CellsShort,
    KeysLeftOut,
    PartiesLeftOut,
    PlacesOverlap,
    ReportersAdded,
    TotalsCut,
    TotalsLeftOut,
    YearsLacking,
    changes_altered,
)
from dfo_apis.datasets.analysis.builds.input_measures import measure_names, measured
from dfo_apis.datasets.analysis.builds.reader_words import Sides, period_word
from dfo_apis.datasets.analysis.builds.tree import InputVersion
from dfo_apis.datasets.analysis.builds.years_read import ALL_YEARS
from dfo_apis.datasets.serving.builds.wrong_figures import wrong_figures_cautions
from dfo_apis.stores.specs.definition import public_definition
from tests.apis.datasets.analysis.builds._inputs import passed_warnings, warnings_of
from tests.apis.datasets.analysis.builds.test_passed_on import _PLACES
from tests.apis.datasets.analysis.builds.test_tree import (
    _CALCULATIONS,
    INDEX_FIXTURE,
    _Stored,
    load_index,
    v2_identity,  # noqa: F401  (a fixture)
)
from tests.apis.datasets.support.stand_ins import version_stand_in
from tests.apis.v2.support import schema_errors

_NAMES = ["Kenya", "Ghana", "Togo", "Mali", "Chad", "Niger", "Benin"]
_REFS = tuple(f"country/{name[:3].upper()}" for name in _NAMES)
_FIELDS = {
    "country/DEU": {"label": "Germany"},
    **{ref: {"label": name} for ref, name in zip(_REFS, _NAMES, strict=True)},
}
_STEPS = [
    {"as": "step0", "op": "growth", "input": "in0", "operation": "relative"},
    {"as": "step1", "op": "compare", "input": "in0", "of": "in1", "operation": "difference"},
    {"as": "step2", "op": "share", "input": "step1", "of": "in1", "operation": "share"},
    {"as": "step3", "op": "rank", "input": "step2"},
]
_MEASURES = {"in0": "net aid", "in1": "gross domestic product"}
_ONE_MEASURE = dict.fromkeys(_MEASURES, "net aid")
_NO_NAMES = dict.fromkeys(_MEASURES)


def _dropped(reason: DropReason, *, step: str, keys: int, rows: int | None, wide: bool) -> Any:
    found = tuple((ref, "country/DEU")[: 1 + wide] for ref in _REFS[:keys])
    return KeysLeftOut(
        step=step,
        input="in0" if step != "step2" else "step1",
        other=None if step == "step0" else "in1",
        count=keys,
        keys=found,
        members=() if wide else _REFS[:keys],
        reason=reason,
        rows=rows,
    )


def _own(sides: Sides) -> list[dict[str, Any]]:
    """A warning of each kind that a build states, for one member and for seven."""
    warnings: list[dict[str, Any]] = warnings_of([ReportersAdded()], sides=sides)
    for size in (1, 7):
        cuts = [
            TotalsLeftOut(name, TotalsCut(rows=size, parties=_REFS[:size], periods=periods))
            for name, periods in (("in0", ()), ("in1", tuple(map(str, range(2001, 2008)))))
        ]
        warnings += warnings_of(cuts, sides=sides, fields=_FIELDS)
        warnings += warnings_of(
            [
                PartiesLeftOut(
                    verb="rank", role="provider", left_out=kind, rows=size, parties=_REFS[:size]
                )
                for kind in ("total", "residual")
            ],
            sides=sides,
            fields=_FIELDS,
        )
        warnings += warnings_of(
            [
                _dropped(reason, step=step, keys=keys, rows=rows, wide=wide)
                for reason in _KINDS
                for step in ("step0", "step1", "step2")
                for keys, rows in ((size, None), (size, 9), (0, size))
                for wide in (False, True)
            ],
            sides=sides,
            fields=_FIELDS,
        )
        warnings += warnings_of(
            [
                YearsLacking(step, "in0", 9, present, keys, tuple((r,) for r in _REFS[:keys]))
                for step in ("step0", "step1")
                for present, keys in ((9, size), (1, 0), (8, size))
            ],
            sides=sides,
            fields=_FIELDS,
        )
    warnings += warnings_of(
        [
            CellsShort(step, "in0", present, 16_000, columns, years)
            for step in ("step0", "step1")
            for present, columns, years in (
                (1, ("provider", "recipient"), False),
                (1_600, ("place",), True),
            )
        ],
        sides=sides,
    )
    overlaps = (CountedTwice(), CountedTwice(refs=_REFS[:2], member=_REFS[1]))
    return warnings + warnings_of(map(PlacesOverlap, overlaps), sides=sides, fields=_FIELDS)


def _passed(sides: Sides, own: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """What a calculation passes on of `own`, of its scope, and of what an input passed on."""
    scope = {"code": "coverage_below_scope", "severity": "warn", "detail": "Less was served."}
    reasons = ["countries_with_data", "years_without_data", "series_without_data"]
    places = [{"id": ref, "label": _FIELDS[ref]["label"]} for ref in _REFS[:5]]
    scopes = [
        {**scope, "params": {"reasons": reasons}},
        {**scope, "params": {"reasons": ["places_without_data"], "places": places, "count": 7}},
    ]
    last = {"as": "u", "op": "compare", "input": "in0", "of": "in1", "operation": "sum"}
    found: list[dict[str, Any]] = []
    for cautions in ({"in0": [*own, *scopes], "in1": scopes}, {"in0": [], "in1": own}):
        for _ in range(2):  # The second time as an input's own inputs passed them on.
            found += (
                passed := passed_warnings(
                    {"inputs": _MEASURES, "steps": [last]},
                    lines=dict.fromkeys(_MEASURES, _PLACES),
                    cautions=cautions,
                    own=(),
                    steps_of=lambda _: (),
                    sides=Sides([last], sides.measures),
                    several={},
                    at_level=lambda places, _: frozenset(places),
                    years=dict.fromkeys(_MEASURES, ALL_YEARS),
                )
            )
            cautions = {"in0": passed, "in1": []}
    return found


@pytest.mark.parametrize(
    "measures", [_MEASURES, _ONE_MEASURE, _NO_NAMES], ids=["two-measures", "one", "no-names"]
)
def test_no_sentence_a_build_states_names_a_step_an_input_or_a_ref(measures):
    sides = Sides(_STEPS, measures)
    own = _own(sides)
    stated = [*own, *_passed(sides, own)]

    assert {
        warning["params"]["kind"] for warning in own if "kind" in warning.get("params", {})
    } == {
        *_KINDS.values(),
        "total",
        "residual",
    }
    for warning in stated:
        detail = warning["detail"]
        assert not re.search(r"\b(step|in)\d|country/|None|\s\s|\{", detail), detail
        assert re.match(r'["A-Z0-9]', detail) and detail.endswith("."), detail
        assert sum(name in detail for name in _NAMES) <= 5, detail
        assert not schema_errors("Warning", warning), detail


_GROWN = {"op": "growth", "operation": "relative"}
_ONLY_LARGE = {"op": "filter", "where": {"column": "value", "comparison": ">", "value": 1}}
_ONLY_GHANA = {"op": "filter", "where": {"column": "place", "in": ["country/GHA"]}}
_SUMMED = {"op": "aggregate", "by": "place", "operation": "sum"}
_GDP = '"gross domestic product"'


@pytest.mark.parametrize(
    ("op", "under", "measures", "other"),
    [
        ("compare", None, _MEASURES, _GDP),
        ("compare", _SUMMED, _MEASURES, _GDP),
        # Kenya can have figures that these steps leave out, so its measure is not what it lacks.
        ("compare", _GROWN, _MEASURES, "the side subtracted"),
        ("compare", _ONLY_LARGE, _MEASURES, "the side subtracted"),
        ("share", _ONLY_GHANA, _MEASURES, "the denominator"),
        ("compare", None, _ONE_MEASURE, "the side subtracted"),
        ("sum", None, _ONE_MEASURE, "the second side"),
        ("join", None, _ONE_MEASURE, "the second side"),
        ("share", None, _NO_NAMES, "the denominator"),
    ],
    ids=[
        "input",
        "sum",
        "growth",
        "values",
        "members",
        "one-measure",
        "sum-of-one",
        "join",
        "no-names",
    ],
)
def test_a_side_has_the_name_of_a_measure_only_where_it_holds_all_of_it(op, under, measures, other):
    steps = [{"as": "step0", "input": "in1", **under}] if under else []
    pair = {"as": "step1", "op": op, "input": "in0", "of": "step0" if under else "in1"}
    if op == "sum":
        pair |= {"op": "compare", "operation": "sum"}

    [warning] = warnings_of(
        [_dropped("unmatched_key", step="step1", keys=7, rows=None, wide=False)],
        sides=Sides([*steps, pair], measures),
        fields=_FIELDS,
    )

    assert warning["detail"] == (
        "Kenya, Ghana, Togo, Mali, Chad, and 2 more are left out, because "
        f"{other} has no figure for them."
    )


def test_two_inputs_of_one_measure_keep_apart_names_in_every_sentence():
    """One name each for the whole calculation, by the last step that has two sides."""
    grown = [
        {"as": f"g{at}", "op": "growth", "input": f"in{at}", "operation": "relative"}
        for at in (0, 1)
    ]
    ratio = {"as": "p", "op": "share", "input": "g0", "of": "g1", "operation": "share"}
    sides = Sides([*grown, ratio], _ONE_MEASURE)
    cuts = [TotalsLeftOut(name, TotalsCut(rows=3, parties=_REFS[:1])) for name in _ONE_MEASURE]
    years = [YearsLacking(f"g{at}", f"in{at}", 9, 8, 0, ()) for at in (0, 1)]
    absent = {"reasons": ["places_without_data"], "places": [{"id": "x", "label": "Chad"}]}
    caution = {"code": "coverage_below_scope", "severity": "warn", "params": {**absent, "count": 1}}

    totals = warnings_of(cuts, sides=sides, fields=_FIELDS)
    lacking = warnings_of(years, sides=sides, fields={})
    [passed] = _of_inputs(sides, in1=[caution])

    assert [str(each["detail"]).split(" lists")[0] for each in totals] == [
        "The numerator",
        "The denominator",
    ]
    assert [
        "of the numerator" in lacking[0]["detail"],
        "of the denominator" in lacking[1]["detail"],
    ]
    assert passed["detail"] == "The denominator has no figures for Chad."


def test_that_a_year_without_aid_counts_as_zero_is_said_once_of_each_input():
    """The averages of two inputs, and of two members of the second."""
    means = [
        {"as": f"m{at}", "op": "aggregate", "input": source, "operation": "mean"}
        for at, source in enumerate(("in0", "in1", "kept"))
    ]
    kept = {"as": "kept", "op": "filter", "input": "in1"}
    pair = {"as": "p", "op": "compare", "input": "m0", "of": "m1"}
    zeros = [
        YearsLacking(f"m{at}", source, 9, 9, 1, ((ref,),), as_zero=True)
        for at, (source, ref) in enumerate(zip(("in0", "in1", "kept"), _REFS, strict=False))
    ]

    stated = warnings_of(zeros, sides=Sides([kept, *means, pair], _MEASURES), fields=_FIELDS)

    counts = "counts a year with no recorded aid as zero."
    assert [each["detail"] for each in stated] == [
        f'The average of "net aid" {counts} Kenya has no recorded aid in some of the years.',
        f"The average of {_GDP} {counts} Ghana has no recorded aid in some of the years.",
        "Togo has no recorded aid in some of the years.",
    ]


def _of_inputs(
    sides: Sides,
    *,
    paired: bool = False,
    years: Mapping[str, Collection[int]] | None = None,
    **cautions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """What a calculation passes on of `cautions`, whose inputs are calculations of two sides where
    `paired`, and are read for all years or for the `years` of each."""
    steps = [{"as": "s", "op": "compare", "input": "x", "of": "y"}] if paired else []
    return passed_warnings(
        {"inputs": sides.measures, "steps": sides.steps},
        lines=dict.fromkeys(sides.measures, _PLACES),
        cautions={name: cautions.get(name, []) for name in sides.measures},
        own=(),
        steps_of=lambda _: steps,
        sides=sides,
        several={},
        at_level=lambda places, _: frozenset(places),
        years=years or dict.fromkeys(sides.measures, ALL_YEARS),
    )


def test_the_wrong_figures_of_each_side_are_those_of_the_years_read_of_it():
    wrong = {_REFS[0]: frozenset({2015, 2020})}
    [caution] = wrong_figures_cautions(refused={}, cautioned=wrong, fields=_FIELDS)
    both = {"in0": [caution], "in1": [caution]}

    passed = _of_inputs(Sides(_STEPS[1:2], _MEASURES), years={"in0": {2015}, "in1": {2020}}, **both)

    named = {tuple(each["inputs"]): each["params"]["places"][0]["years"] for each in passed}
    assert named == {("in0",): [2015], ("in1",): [2020]}


def test_a_calculation_of_two_measures_keeps_the_sentence_it_passed_on():
    """The input `in1` is a comparison, one side of which has no figure for a place."""
    reasons = {"reasons": ["series_without_data"]}
    stored = {"code": "coverage_below_scope", "severity": "warn", "params": reasons}
    stored |= {"detail": "The first side lacks some of the series.", "inputs": ["x"]}
    pair = {"as": "p", "op": "share", "input": "in0", "of": "in1", "operation": "share"}

    ratio, one = Sides([pair], {"in0": "net aid", "in1": None}), Sides([_STEPS[0]], {"in0": None})
    [passed] = _of_inputs(ratio, paired=True, in1=[stored])
    [alone] = _of_inputs(one, paired=True, in0=[stored])
    [deeper] = _of_inputs(one, in0=[alone])

    assert passed["detail"] == f"In the calculation behind the denominator: {stored['detail']}"
    assert alone["detail"] == f"In the calculation behind the data used here: {stored['detail']}"
    # That input is a calculation of one side over the one whose sides these are.
    assert deeper["detail"] == alone["detail"]


def test_a_side_of_one_of_two_earlier_ratios_says_which():
    ratios = [
        {"as": f"r{at}", "op": "share", "input": f"aid{at}", "of": f"gdp{at}"} for at in (0, 1)
    ]
    less = {"as": "d", "op": "compare", "input": "r0", "of": "r1", "operation": "difference"}
    names = [each[side] for each in ratios for side in ("input", "of")]
    sides = Sides([*ratios, less], dict.fromkeys(names))

    assert [sides.pair(f"r{at}", f"gdp{at}")[0] for at in (0, 1)] == [
        "the denominator of the first ratio",
        "the denominator of the second ratio",
    ]


def test_a_sentence_about_monthly_figures_names_months():
    dropped = [_dropped("period_unmatched", step="step1", keys=1, rows=None, wide=False)]
    word = period_word(["2020-01", "2020-02"])
    sides = Sides(_STEPS[1:2], _ONE_MEASURE, period=word)

    [warning] = warnings_of(dropped, sides=sides, fields=_FIELDS)

    assert "in the same month" in warning["detail"]


def test_cautions_with_one_sentence_are_stated_once_for_every_input():
    """One input has the caution itself, and the other, a calculation, passed it on in words."""
    base = {"code": "origin_catalogue_stale", "severity": "warn", "detail": "An older copy."}
    nested = {**base, "detail": 'In the figures of "net aid": An older copy.', "inputs": ["x"]}

    [passed] = _of_inputs(Sides(_STEPS[1:2], _MEASURES), in0=[base], in1=[nested])

    assert (passed["detail"], passed["inputs"]) == (nested["detail"], ["in0", "in1"])


@pytest.mark.parametrize(
    ("stored", "kept"),
    [(None, True), (_SUMMED, True), (_GROWN, False), (_ONLY_LARGE, False)],
    ids=["base", "sum", "growth", "values"],
)
def test_the_measure_of_an_input_is_what_its_base_definition_or_its_one_variable_measures(
    stored,
    kept,
    v2_identity,  # noqa: F811
):
    aid = public_definition(_CALCULATIONS["education-aid-to-uganda"]["definitions"]["in0"])
    people = {
        "identity_version": 2,
        "shape": {"variable": "Count_Person"},
        "roles": {"about": "country/KEN"},
        "window": {"kind": "all"},
    }
    source = _Stored({}, load_index(INDEX_FIXTURE), rows={"cv_a": 1, "cv_b": 1, "cv_t": 1})
    definitions = {"cv_a": aid, "cv_b": people}
    trace = {"resolved_stat_vars": [{"ref": "dcid:Count_Person", "observation_count": 1}]}
    versions = {
        at: version_stand_in(dataset_id=f"spec_{at}", version_id=at, inputs={}, manifest=manifest)
        for at, manifest in (("cv_a", None), ("cv_b", {"trace": trace}))
    }
    versions["cv_t"] = version_stand_in(
        dataset_id="spec_t", version_id="cv_t", inputs={"x": "cv_a"}, manifest=None
    )
    source.version = lambda version_id: versions[version_id]  # ty: ignore[invalid-assignment]
    source.stored_inputs.definitions = {f"spec_{at}": stated for at, stated in definitions.items()}
    source.stored_inputs.definitions["spec_t"] = {
        "steps": [{"as": "s", "input": "x", **(stored or {})}]
    }

    of_inputs = {
        name: measured(
            InputVersion(dataset_id=f"spec_{at}", version_id=at),
            inputs=source.stored_inputs,
            index=source.groupby_index,
        )
        for name, at in (("aid", "cv_t" if stored else "cv_a"), ("people", "cv_b"))
    }
    names = measure_names(of_inputs, fields={"Count_Person": {"label": "Population"}})

    assert names == {
        "aid": "gross disbursements, education, official development assistance" if kept else None,
        "people": "Population",
    }


def test_a_growth_over_a_total_says_that_an_amount_of_a_group_alone_is_in_neither():
    [warning] = warnings_of(
        [TotalsLeftOut("in0", TotalsCut(rows=3, parties=_REFS[:1]))],
        sides=Sides(_STEPS[:1], _MEASURES),
        fields=_FIELDS,
    )

    assert "less than a published one" in str(warning["detail"])


def _of_one_year(amounts: Mapping[str, float]) -> YearFigures:
    largest = sorted(amounts.items(), key=lambda one: -abs(one[1]))[:3]
    return YearFigures.model_validate(
        {
            "count": len(amounts),
            "amount": sum(amounts.values()),
            "largest": [{"member": member, "amount": amount} for member, amount in largest],
        }
    )


def _changed(
    start: float,
    end: float,
    *,
    lost: Mapping[str, float] | None = None,
    gained: Mapping[str, float] | None = None,
    of: str | None = None,
) -> OneYearGroup:
    return OneYearGroup(
        key={} if of is None else {"financingRecipient": of},
        value_start=start,
        value_end=end,
        start_only=_of_one_year(lost or {}),
        end_only=_of_one_year(gained or {}),
    )


_DEU = "country/DEU"
_KENYA, _GHANA, _TOGO, _MALI, *_ = _REFS


@pytest.mark.parametrize(
    ("groups", "omitted", "detail"),
    [
        pytest.param(
            [_changed(104.0, 100.0, lost={_DEU: 14.0})],
            0,
            "The total does not cover the same donors in 2020 and 2021: Germany has no figure for "
            "2021. It changes by -3.8%, and by +11.1% over the donors with a figure for both years.",
            id="a-lost-donor",
        ),
        pytest.param(
            [
                _changed(
                    100.0,
                    90.0,
                    lost={_KENYA: 9.0, _GHANA: 8.0, _TOGO: 7.0, _MALI: 6.0},
                    gained={_DEU: 5.0},
                    of="country/NIG",
                )
            ],
            0,
            "The total for Niger does not cover the same donors in 2020 and 2021: Kenya, Ghana, "
            "and 2 more have no figure for 2021 and Germany has no figure for 2020. It changes by "
            "-10.0%, and by +21.4% over the donors with a figure for both years.",
            id="both-ways-for-one-recipient",
        ),
        pytest.param(
            [_changed(3.0, 9.0, lost={_KENYA: 3.0}, gained={_GHANA: 9.0})],
            0,
            "The total does not cover the same donors in 2020 and 2021: Kenya has no figure for "
            "2021 and Ghana has no figure for 2020. No donor has a figure for both years.",
            id="none-in-both",
        ),
        pytest.param(
            [_changed(5.0, -4.0, lost={_KENYA: 7.0})],
            0,
            "The total does not cover the same donors in 2020 and 2021: Kenya has no figure for "
            "2021.",
            id="no-rate",
        ),
        pytest.param(
            [
                _changed(10.0, 5.0, lost={_KENYA: 5.0}, of="country/NIG"),
                _changed(10.0, 7.0, lost={_DEU: 3.0}, of="country/BEN"),
                _changed(10.0, 50.0, lost={_GHANA: 1.0}, of="country/CHA"),
            ],
            2,
            "2 of 9 changes from 2020 to 2021 rest in part on donors with a figure for only one of "
            "the two years, such as Kenya and Germany.",
            id="several",
        ),
        pytest.param(
            [_changed(10.0, 7.0, lost={_KENYA: 2.0}, of="country/NIG")],
            4,
            "At least 1 of 9 changes from 2020 to 2021 rest in part on donors with a figure for "
            "only one of the two years, such as Kenya.",
            id="more-than-listed",
        ),
        pytest.param([_changed(100.0, 150.0, lost={_KENYA: 4.0})], 0, None, id="small-share"),
        pytest.param([_changed(100.0, 100.1, lost={_KENYA: 0.5})], 0, None, id="near-no-change"),
    ],
)
def test_a_change_says_who_it_counts_in_one_year_alone(
    groups: list[OneYearGroup], omitted: int, detail: str | None
):
    entry = OneYearMembers(
        frame=FrameRef(spec_id="spec_" + "0" * 32, content_version="cv_" + "0" * 32),
        roots=[],
        window_start="2020",
        window_end="2021",
        role="financingProvider",
        groups_compared=9 if len(groups) + omitted > 1 else 1,
        unit="USDollar",
        groups=groups,
        groups_omitted=omitted,
    )
    sides = Sides(_STEPS, _NO_NAMES)

    warnings = warnings_of(changes_altered([("total", entry)]), sides=sides, fields=_FIELDS)

    assert [each["detail"] for each in warnings] == ([] if detail is None else [detail])
    for warning in warnings:
        assert not schema_errors("Warning", warning)
