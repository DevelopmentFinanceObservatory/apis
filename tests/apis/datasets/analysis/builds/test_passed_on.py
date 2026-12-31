"""The cautions a derived version passes on from its inputs (`passed_on.passed_on`)."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from typing import Any

import pytest

from dfo_analysis_engine.definition.lines import Lines
from dfo_apis.datasets.analysis.builds.reader_words import Sides
from dfo_apis.datasets.analysis.builds.years_read import ALL_YEARS
from dfo_apis.datasets.serving.builds.group_members import members_left_out_cautions
from dfo_apis.datasets.serving.builds.wrong_figures import wrong_figures_cautions
from dfo_apis.datasets.serving.builds.years_not_final import (
    not_final_caution,
    projected_prices_caution,
)
from dfo_apis.datasets.wire.warnings import reporters_summed_message
from dfo_apis.stores.database.stored_facts import Caution, FindingFacts, FindingKind
from tests.apis.datasets.analysis.builds._inputs import passed_warnings
from tests.apis.datasets.analysis.builds.test_ops_decompile import (
    _canonical as canonical_definition,
)
from tests.apis.v2.support import schema_errors

_PLACES = Lines(keys=frozenset({"place"}), base=True)
_AT_LEVEL = {"Country": {"country/KEN", "country/SOM"}, "City": {"wikidataId/Q3870"}}
_COUNTRIES = {
    "code": "coverage_below_scope",
    "severity": "warn",
    "detail": "The data covers less than was asked for.",
    "params": {"reasons": ["countries_with_data"]},
}
_KENYA = {
    "as": "kenya",
    "op": "filter",
    "input": "a",
    "where": {"column": "place", "in": ["country/KEN"]},
}


def _rank(source: str = "a") -> dict[str, Any]:
    return {"as": "top", "op": "rank", "input": source, "by": "value", "limit": 5}


def _total(source: str = "a", name: str = "total") -> dict[str, Any]:
    step = {"op": "aggregate", "input": source, "by": ["period"], "operation": "sum"}
    return {"as": name, **step}


def _growth(source: str = "a") -> dict[str, Any]:
    period = {"from": 2015, "to": 2020}
    return {"as": "change", "op": "growth", "input": source, "period": period}


def _pair_of(left: str, right: str) -> dict[str, Any]:
    return {"as": "t", "op": "compare", "input": left, "of": right, "operation": "sum"}


def _passed(
    cautions: Mapping[str, Sequence[dict[str, Any] | Caution]],
    *steps: dict[str, Any],
    own: tuple[dict[str, Any], ...] = (),
    last_step: dict[str, Any] | None = None,
    several: Collection[str] = (),
    years: Collection[int] = ALL_YEARS,
) -> list[dict[str, Any]]:
    inputs = {name: "spec_" + name * 32 for name in cautions}
    definition = canonical_definition(
        {"identity_version": 2, "inputs": inputs, "steps": list(steps)}
    )
    found = passed_warnings(
        definition,
        lines=dict.fromkeys(inputs, _PLACES),
        cautions=cautions,
        own=own,
        steps_of=lambda _: () if last_step is None else (last_step,),
        sides=Sides(definition["steps"], {name: f"measure {name}" for name in inputs}),
        several=dict.fromkeys(inputs, several),
        at_level=lambda places, level: frozenset(places) & _AT_LEVEL[level],
        years=dict.fromkeys(inputs, years),
    )
    for warning in found:
        assert not schema_errors("Warning", warning)
    return found


@pytest.mark.parametrize(
    ("steps", "covers"),
    [
        ([_rank()], "The ranking covers"),
        ([_total()], "The total covers"),
        ([_growth()], "The result covers"),
        # The rank and the total read every country before the filter keeps one.
        ([_rank(), {**_KENYA, "input": "top"}], "The result covers"),
        (
            [
                _KENYA,
                _total(),
                {"as": "s", "op": "share", "input": "kenya", "of": "total", "match": "pooled"},
            ],
            "The result covers",
        ),
        ([_KENYA, _total("kenya")], None),
        # Each member's growth reads no other member.
        ([_growth(), {**_KENYA, "input": "change"}], None),
    ],
    ids=["rank", "sum", "growth", "rank-first", "share-of-all", "filter-first", "growth-first"],
)
def test_a_calculation_over_the_countries_with_data_says_so_unless_it_names_its_places(
    steps, covers
):
    found = _passed({"a": [_COUNTRIES]}, *steps)

    if covers is None:
        assert found == []
        return
    [warning] = found
    assert warning["params"] == {"reasons": ["countries_with_data"]}
    assert warning["inputs"] == ["a"]
    assert warning["detail"].startswith(covers)


def test_a_caution_is_stated_once_with_the_inputs_that_carry_it_at_any_depth():
    # What `b`, a calculation, passed on from an input of its own.
    [nested] = _passed({"a": [_COUNTRIES]}, _rank())
    added = {"as": "t", "op": "compare", "input": "a", "of": "b", "operation": "sum"}
    all_three = {"as": "u", "op": "compare", "input": "t", "of": "c", "operation": "sum"}

    [warning] = _passed({"a": [_COUNTRIES], "b": [nested], "c": []}, added, all_three)

    assert warning["inputs"] == ["a", "b"]
    assert 'because "measure a" and "measure b" have' in warning["detail"]


def test_each_reason_is_passed_on_apart():
    several = {**_COUNTRIES, "params": {"reasons": ["countries_with_data", "years_without_data"]}}

    [years] = _passed({"a": [several]}, _KENYA)

    assert years["params"] == {"reasons": ["years_without_data"]}


_SOMALIA = {
    **_COUNTRIES,
    "params": {
        "reasons": ["places_without_data"],
        "places": [{"id": "country/SOM", "label": "Somalia"}],
        "count": 1,
    },
}

_LEFT_OUT = {**_SOMALIA, "params": {**_SOMALIA["params"], "reasons": ["figures_known_wrong"]}}
_DIFFER = {
    **_SOMALIA,
    "code": "figures_differ_from_source",
    "params": {key: _SOMALIA["params"][key] for key in ("places", "count")},
}


@pytest.mark.parametrize("caution", [_LEFT_OUT, _DIFFER], ids=["left-out", "differ"])
def test_a_caution_of_wrong_figures_is_passed_on_with_its_places_and_its_own_words(caution):
    [warning] = _passed({"a": [caution]}, _rank())

    assert warning["params"] == caution["params"]
    assert caution["detail"] in warning["detail"]


@pytest.mark.parametrize("wrong", ["refused", "cautioned"])
def test_a_calculation_passes_on_the_wrong_figures_of_the_years_it_reads(wrong):
    places = {"country/ALB": frozenset({2008, 2021, 2022}), "country/MKD": frozenset({2020})}
    fields = {"country/ALB": {"label": "Albania"}, "country/MKD": {"label": "North Macedonia"}}
    stated = {"refused": {}, "cautioned": {}, wrong: places}
    [caution] = wrong_figures_cautions(**stated, fields=fields)
    albania = {"id": "country/ALB", "label": "Albania"}

    [whole] = _passed({"a": [caution]}, _rank())
    [some] = _passed({"a": [caution]}, _rank(), years={2019, 2021, 2022})

    assert whole["params"] == caution["params"]
    assert [each["years"] for each in whole["params"]["places"]] == [[2008, 2021, 2022], [2020]]
    assert some["params"]["places"] == [{**albania, "years": [2021, 2022]}]
    assert some["params"]["count"] == 1
    assert "Albania (2021, 2022)." in some["detail"] and "Macedonia" not in some["detail"]
    assert _passed({"a": [caution]}, _rank(), years={2019}) == []


@pytest.mark.parametrize(
    ("caution", "place", "holds"),
    [
        (_SOMALIA, "country/KEN", False),
        (_SOMALIA, "country/SOM", True),
        (_LEFT_OUT, "country/KEN", False),
        (_DIFFER, "country/KEN", False),
        ({**_SOMALIA, "params": {**_SOMALIA["params"], "count": 7}}, "country/KEN", True),
        # A stored ranking read every country, whatever is kept of it.
        ({**_COUNTRIES, "inputs": ["x"]}, "country/KEN", True),
    ],
    ids=["other", "named", "left-out", "differ", "cut-list", "passed-on"],
)
def test_a_filter_clears_only_the_caution_of_places_it_leaves_out(caution, place, holds):
    kept = {**_KENYA, "where": {"column": "place", "in": [place]}}

    assert bool(_passed({"a": [caution]}, kept)) == holds


@pytest.mark.parametrize(
    ("caution", "level", "holds"),
    [
        (_SOMALIA, "Country", True),
        (_SOMALIA, "City", False),
        # Every country with data is still not every country.
        (_COUNTRIES, "Country", True),
    ],
    ids=["at-the-level", "at-another", "countries-with-data"],
)
def test_a_filter_on_a_level_clears_the_caution_of_places_at_no_such_level(caution, level, holds):
    kept = {**_KENYA, "where": {"column": "place", "place_level": level}}

    assert bool(_passed({"a": [caution]}, kept, _rank("kenya"))) == holds
    # A rank before the filter read every place.
    assert _passed({"a": [caution]}, _rank(), {**kept, "input": "top"})


def _step_caution(code: str, *members: str, count: int | None = None, **params: Any) -> dict:
    return {
        "code": code,
        "severity": "warn",
        "detail": "The step last leaves something out.",
        "params": {
            "members": [{"id": member, "label": member} for member in members],
            "count": len(members) if count is None else count,
            "step": "last",
            "input": "x",
            **params,
        },
    }


@pytest.mark.parametrize(
    ("caution", "holds"),
    [
        (_step_caution("members_left_out", "country/UGA", kind="unmatched"), False),
        (_step_caution("members_left_out", "country/KEN", kind="unmatched"), True),
        # The list is cut, so Kenya may be past its end.
        (_step_caution("members_left_out", "country/UGA", count=30, kind="unmatched"), True),
        (_step_caution("date_coverage_partial", "country/UGA", years=5, years_present=5), False),
        # A year nobody has a figure in is missing for Kenya too.
        (_step_caution("date_coverage_partial", "country/UGA", years=5, years_present=4), True),
        # It names no member, so the ones left can be among those that lack a figure.
        (
            {
                "code": "combinations_missing",
                "severity": "warn",
                "detail": "Only 3 of 9 combinations of place and year have a figure.",
                "params": {"step": "last", "input": "x", "present": 3, "expected": 9},
            },
            True,
        ),
    ],
    ids=["other", "named", "cut-list", "other-short", "year-of-none", "combinations"],
)
@pytest.mark.parametrize(
    ("last_step", "alone"),
    [
        ({"as": "last", "op": "growth"}, True),
        ({"as": "last", "op": "share", "match": "keyed"}, True),
        # The members of an earlier step need not be members of the rows.
        ({"as": "later", "op": "growth"}, False),
        # Kenya has its position, and its share of the total, among the members with a figure.
        ({"as": "last", "op": "rank"}, False),
        ({"as": "last", "op": "share", "match": "pooled"}, False),
    ],
    ids=["growth", "keyed-share", "earlier-step", "rank", "share-of-total"],
)
def test_a_caution_about_members_the_filter_leaves_out_is_left_out(
    caution, holds, last_step, alone
):
    found = _passed({"a": [caution]}, _KENYA, last_step=last_step)

    assert len(found) == (holds or not alone)
    assert all(warning["detail"].startswith('In the figures of "measure a": ') for warning in found)


@pytest.mark.parametrize(
    ("kind", "where", "holds"),
    [
        ("level_unknown", {"place_level": "Country"}, True),
        ("level_unknown", {"in": ["country/KEN"]}, False),
        ("unmatched", {"place_level": "Country"}, False),
    ],
)
def test_a_place_of_unknown_level_stays_named_under_another_filter_on_a_level(kind, where, holds):
    caution = _step_caution("members_left_out", "country/ZZZ", kind=kind)
    kept = {**_KENYA, "where": {"column": "place", **where}}

    found = _passed({"a": [caution]}, kept, last_step={"as": "last", "op": "filter"})

    assert len(found) == holds


_NIGER = {
    "code": "one_year_members",
    "severity": "warn",
    "detail": "The total for Niger does not cover the same donors in 2015 and 2020.",
    "params": {
        "step": "total",
        "from": "2015",
        "to": "2020",
        "changes": 1,
        "members": [{"id": "country/DEU", "label": "Germany", "lacks": "2015"}],
    },
}


@pytest.mark.parametrize(
    ("steps", "changes", "last", "holds"),
    [
        ([_KENYA], [{"place": "country/NER"}], _growth("total"), False),
        ([_KENYA], [{"place": "country/NER"}, {"place": "country/KEN"}], _growth("total"), True),
        ([_rank()], [{"place": "country/NER"}], _growth("total"), True),
        # The finding can be about more changes than it lists.
        ([_KENYA], [], _growth("total"), True),
        # A step over the growths reads every one of them.
        ([_KENYA], [{"place": "country/NER"}], _rank("change"), True),
    ],
    ids=["left-out", "one-kept", "no-filter", "more", "step-above"],
)
def test_a_caution_about_some_changes_holds_where_a_calculation_reads_one(
    steps, changes, last, holds
):
    finding = FindingFacts(kind=FindingKind.ONE_YEAR_MEMBERS, changes=tuple(changes))

    found = _passed({"a": [Caution(_NIGER, finding)]}, *steps, last_step=last)

    assert [each["code"] for each in found] == ["one_year_members"] * holds


def test_a_calculation_states_no_caution_of_its_own_twice_and_no_missing_label():
    def stated(code: str, **params: Any) -> dict[str, Any]:
        return {"code": code, "severity": "warn", "detail": code, **params}

    pair = {"members": [{"id": "Earth", "label": "World"}]}
    overlap = stated("places_or_donors_overlap", params=pair)
    summed = {**stated("reporters_summed"), "detail": reporters_summed_message()}
    cautions = [overlap, stated("reporters_combined"), stated("enrichment_unavailable")]
    lacking = {
        "reasons": ["codes_without_data"],
        "codes": [{"id": "DAC1AidType1010", "label": "Grants"}],
        "code_count": 1,
        "places": [{"id": "country/KEN", "label": "Kenya"}],
        "count": 1,
    }
    absent = {**stated("coverage_below_scope", params=lacking), "detail": "It lacks Grants."}

    assert _passed({"a": [summed, absent, *cautions]}, _rank(), own=(overlap, summed, absent)) == []
    [passed] = _passed({"a": [absent]}, _KENYA)
    assert passed["params"] == lacking and not schema_errors("Warning", passed)
    assert absent["detail"] in passed["detail"]
    assert [
        warning["code"] for warning in _passed({"a": [summed], "b": cautions}, _pair_of("a", "b"))
    ] == ["reporters_summed", "places_or_donors_overlap"]


_GHANA = {**_KENYA, "where": {"column": "place", "in": ["country/GHA"]}}


@pytest.mark.parametrize(
    ("step", "last_step", "several", "count", "holds"),
    [
        (_GHANA, None, {"place"}, 1, False),
        (_KENYA, None, {"place"}, 1, True),
        # The parties named are of a column the rows no longer have.
        (_GHANA, None, set(), 1, True),
        # Some of the parties are not named.
        (_GHANA, None, {"place"}, 6, True),
        (_GHANA, _pair_of("a", "b"), {"place"}, 1, True),
        # Ghana's position was taken among the others.
        (_GHANA, _rank(), {"place"}, 1, True),
        (_rank(), None, {"place"}, 1, True),
    ],
    ids=[
        "another",
        "the-one",
        "one-party",
        "not-all-named",
        "of-two-sides",
        "of-a-rank",
        "not-filtered",
    ],
)
def test_a_filter_clears_the_codes_a_sum_lacks_for_the_parties_it_leaves_out(
    step, last_step, several, count, holds
):
    lacking = {
        "code": "coverage_below_scope",
        "severity": "warn",
        "detail": "It lacks Grants.",
        "params": {
            "reasons": ["codes_without_data"],
            "codes": [{"id": "DAC1AidType1010", "label": "Grants"}],
            "code_count": 1,
            "places": [{"id": "country/KEN", "label": "Kenya"}],
            "count": count,
        },
    }

    found = _passed({"a": [lacking]}, step, last_step=last_step, several=several)

    assert len(found) == holds


def test_two_faults_of_the_same_two_series_are_both_stated():
    members = [{"id": "Aid", "label": "Aid"}, {"id": "Grants", "label": "Grants"}]
    base = {"code": "amounts_overlap", "severity": "warn"}
    adds = {**base, "detail": "Adds.", "params": {"members": members, "check": "series"}}
    divides = {**base, "detail": "Divides.", "params": {"members": members, "check": "share"}}

    assert len(_passed({"a": [divides]}, _rank(), own=(adds,))) == 1
    assert _passed({"a": [divides]}, _rank(), own=(divides,)) == []


def test_a_caution_of_shared_amounts_in_another_place_is_another():
    kenya, nigeria = (
        {
            "code": "amounts_overlap",
            "severity": "warn",
            "detail": f"Divides Debt in {place}.",
            "params": {
                "members": [{"id": "Debt", "label": "Debt"}] * 2,
                "amounts": [f"Debt in {place}"],
                "check": "share",
            },
        }
        for place in ("Kenya", "Nigeria")
    )

    stated = _passed({"a": [kenya, nigeria], "b": [kenya]}, _pair_of("a", "b"))

    assert [(each["inputs"], each["params"]["amounts"]) for each in stated] == [
        (["a", "b"], ["Debt in Kenya"]),
        (["a"], ["Debt in Nigeria"]),
    ]


def test_a_caution_of_shared_amounts_is_stated_once_and_without_the_names_an_input_gave_its_own():
    members = [{"id": "Debt", "label": "Debt"}]
    inner = {
        "code": "amounts_overlap",
        "severity": "warn",
        "detail": "A figure here adds up Debt.",
        "params": {"members": members, "inputs": ["x"]},
    }
    own = {**inner, "params": {"members": members, "inputs": ["a"]}}
    named = [{"id": "Debt", "label": "Debt stocks"}]
    in_another_year = {**own, "params": {"members": named, "period": "2015"}}
    named_twice = {**own, "params": {"members": [*named, *named], "amounts": ["Debt in Kenya"]}}
    of_another = {**own, "params": {"members": [{"id": "Aid", "label": "Aid"}]}}

    assert _passed({"a": [inner]}, _rank(), own=(own,)) == []
    assert _passed({"a": [inner]}, _rank(), own=(in_another_year,)) == []
    assert _passed({"a": [inner]}, _rank(), own=(named_twice,)) == []
    assert len(_passed({"a": [inner]}, _rank(), own=(of_another,))) == 1
    [warning] = _passed({"a": [inner]}, _rank())
    assert (warning["inputs"], warning["params"]) == (["a"], {"members": members})


_PROJECTED = {"kind": "projected", "served": True, "start_year": 2024, "end_year": 2026}
_PARTIAL = {"kind": "partial", "served": True, "start_year": 2023, "end_year": 2023}


@pytest.mark.parametrize(
    ("caution", "read"),
    [
        (
            not_final_caution([_PARTIAL, _PROJECTED], first=2020, last=2026),
            {"projected_years": [2024, 2025]},
        ),
        (
            projected_prices_caution(
                {"conversion": [{"projected": {"count": 9, "examples": ["country/KEN@2024"]}}]},
                years={2023, 2024, 2025, 2026},
            ),
            {"years": [2024, 2025]},
        ),
    ],
    ids=["years", "prices"],
)
def test_a_calculation_passes_on_the_figures_not_final_of_the_years_it_reads(caution, read):
    [some] = _passed({"a": [caution]}, _total(), years={2022, 2024, 2025})

    assert (some["code"], some["params"], some["inputs"]) == (caution["code"], read, ["a"])
    assert "2024, 2025" in some["detail"] and "2026" not in some["detail"]
    assert _passed({"a": [caution]}, _total(), years={2020, 2022}) == []

    # A calculation over that one states the same, for the years it reads in turn.
    [again] = _passed({"a": [some]}, _rank(), years={2024})

    assert again["params"] == {name: [2024] for name in read}
    assert "2024" in again["detail"] and "2025" not in again["detail"]
    assert _passed({"a": [some]}, _rank(), years={2022}) == []


def test_a_caution_of_projected_prices_that_states_no_years_is_passed_on():
    kept = {"code": "deflator_projected", "severity": "warn", "detail": "A projected rate."}

    [warning] = _passed({"a": [kept]}, _total(), years={2020})

    assert warning["code"] == "deflator_projected" and "params" not in warning


@pytest.mark.parametrize(
    ("steps", "holds"),
    [
        ([_total()], True),
        ([_KENYA], False),
        ([{**_KENYA, "where": {"column": "place", "place_level": "Country"}}], True),
        (
            [{**_KENYA, "where": {"column": "place", "in": [f"country/{n}" for n in range(30)]}}],
            True,
        ),
    ],
    ids=["whole-group", "one-country", "a-level", "a-group-in-the-group"],
)
def test_what_a_group_lacks_is_said_of_a_calculation_over_the_group_alone(steps, holds):
    lacks = members_left_out_cautions({"place": ["AfricaUnallocated"]}, label=lambda ref: ref)
    # A caution that names a country does not make a filter on a level one that names it.
    kenya = _step_caution("members_left_out", "country/KEN", kind="unmatched")

    passed = _passed({"a": [*lacks, kenya]}, *steps)

    assert any("role" in each["params"] for each in passed) == holds
