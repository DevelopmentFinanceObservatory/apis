"""The refusal of a step that surely counts the same amounts twice and the caution of one that may, in
the words of its inputs, and the graph read behind them."""

from __future__ import annotations

import dataclasses
import re
from typing import Any, cast

import pytest

from dfo_analysis_engine.kernel.memberships import (
    Checked,
    CountedTwice,
    Cut,
    SeriesFacts,
    SeriesRelation,
)
from dfo_analysis_engine.run.evaluate import Evaluation
from dfo_apis.datasets.analysis.builds.findings import (
    Words,
    series_findings,
    worded,
)
from dfo_apis.datasets.analysis.builds.inputs_again import read_inputs_again
from dfo_apis.datasets.analysis.builds.reader_words import Sides
from dfo_apis.datasets.analysis.builds.shared_series import (
    Asked,
    SeriesWords,
    certain_faults,
    named_refs,
    of_places,
    open_again,
    refused,
    series_faults,
    several_series,
    unlisted_series,
)
from dfo_apis.datasets.analysis.builds.tree import InputVersion, derived_request
from dfo_apis.datasets.analysis.counted_twice import series_facts
from dfo_apis.datasets.analysis.runner.computing import compute_analysis
from dfo_apis.datasets.wire.shared_amounts import (
    series_unchecked_message,
    share_unchecked_message,
    years_unchecked_message,
)
from dfo_apis.stores.database.stored_facts import Caution, FindingKind
from dfo_data_tools.datacommons.graph.errors import GraphReadError
from dfo_data_tools.indexes.binding.release import current_release
from tests.apis.datasets._graph_doubles import FakeMintGraphReader
from tests.apis.datasets.analysis.builds._inputs import no_store
from tests.apis.datasets.analysis.builds.test_ops_decompile import (
    _canonical as canonical_definition,
)
from tests.apis.datasets.analysis.builds.test_place_overlaps import (
    _BY_PLACE,
    _dataset,
    _enrichment,
    _Places,
)

_DEBT = "Amount_FinancialPosition_AmountOutstanding_Nominal"
_LONG_TERM = "Amount_FinancialPosition_AmountOutstanding_LongTermMaturity_WithoutIMFCredit_Nominal"
_NAMES = {
    _DEBT: "Debt stocks",
    _LONG_TERM: "Long-term debt",
    "Count_Unknown": "Some series",
    "country/KEN": "Kenya",
    "country/NGA": "Nigeria",
}
_KENYA = [("country/KEN", "2020", 3.0), ("country/KEN", "2021", 4.0)]
_NIGERIA = [("country/NGA", "2021", 5.0)]


def _evaluated(
    steps: list[dict[str, Any]], held: dict[str, tuple[str, list]], *, series: bool = True
) -> tuple[Evaluation, dict[str, Any]]:
    """What `steps` compute over the inputs `held`, each of one variable, and their definition."""
    versions = {
        name: InputVersion(dataset_id=_dataset(name), version_id="cv_" + name * 32) for name in held
    }
    definition = canonical_definition(
        {
            "identity_version": 2,
            "inputs": {name: version.dataset_id for name, version in versions.items()},
            "steps": steps,
        }
    )
    index = current_release().views.code_index
    source = _Places(
        stored_inputs=no_store(),
        reads={},
        enrichment=_enrichment(),
        groupby_index=index,
        held={_dataset(name): rows for name, (_, rows) in held.items()},
        variables={_dataset(name): f"dcid:{variable}" for name, (variable, _) in held.items()},
    ).reading(definition)
    read_inputs_again(source, definition, versions)
    facts: SeriesFacts | None = series_facts(index, unlisted={}) if series else None
    evaluation = compute_analysis(
        derived_request(definition, versions=versions, lines=dict.fromkeys(versions, _BY_PLACE)),
        source=source,
        memberships=dataclasses.replace(source.memberships, series=facts),
    ).evaluation
    return evaluation, definition


def _problem(
    steps: list[dict[str, Any]],
    held: dict[str, tuple[str, list]],
    *,
    measures: dict[str, str] | None = None,
    names: dict[str, str] | None = None,
    node: bool = True,
) -> Any:
    """The problem the build fails with, where `measures` gives what each input measures."""
    evaluation, definition = _evaluated(steps, held)
    faults = certain_faults(evaluation)
    assert named_refs(faults) >= {f"dcid:{variable}" for variable, _ in held.values()}
    if not node:
        faults = [dataclasses.replace(fault, node=None) for fault in faults]
    words = _words(definition, held, measures=measures, names=names)
    problem = refused(faults, evaluation=evaluation, words=words).problem
    _names_its_amounts(problem)
    for other in cast(Any, problem)["params"].get("others", ()):
        _names_its_amounts(other)
    return problem


_NAMED = re.compile(r'(?<!operation )"[^"]+"(?: (?:in|from|to) (?:Kenya|Nigeria))?')
"""An amount as a sentence names it: a name in quotation marks, with its place or party."""


def _names_its_amounts(stated: Any) -> None:
    """Assert that `amounts` has every amount that the detail of `stated` names, and no other."""
    amounts = stated["params"].get("amounts", [])
    assert amounts or "amounts" not in stated["params"]
    assert set(_NAMED.findall(stated["detail"])) == {each for each in amounts if '"' in each}
    assert all(each.lower() in stated["detail"].lower() for each in amounts)


def _words(
    definition: dict[str, Any],
    held: dict[str, tuple[str, list]],
    *,
    measures: dict[str, str] | None = None,
    names: dict[str, str] | None = None,
) -> SeriesWords:
    return SeriesWords(
        definition=definition,
        sides=Sides(definition["steps"], {name: (measures or {}).get(name) for name in held}),
        held={name: frozenset({variable}) for name, (variable, _) in held.items()},
        stands_for={},
        names=_NAMES if names is None else names,
        codes=current_release().views.code_index,
    )


def _found(
    evaluation: Evaluation, definition: dict[str, Any], held: dict[str, tuple[str, list]], *, asked
) -> list[Caution]:
    """The cautions that a build of `evaluation` has of its series."""
    words = _words(definition, held)
    found = series_findings(
        evaluation, definition=definition, asked=asked, several=several_series(words.held)
    )
    return worded(found, Words(fields={}, series=words))


def _stated(
    evaluation: Evaluation, definition: dict[str, Any], held: dict[str, tuple[str, list]], *, asked
) -> list[Any]:
    """The warnings of those cautions."""
    return [each.warning for each in _found(evaluation, definition, held, asked=asked)]


def _cautions(steps: list[dict[str, Any]], held: dict[str, tuple[str, list]]) -> list[Any]:
    evaluation, definition = _evaluated(steps, held)
    found = _stated(evaluation, definition, held, asked=Asked(years=True, share=True))
    for each in found:
        _names_its_amounts(each)
    return found


def _sum(name: str, source: str, *by: str) -> dict[str, Any]:
    return {
        "as": name,
        "op": "aggregate",
        "input": source,
        "by": [*by],
        "period": "all",
        "operation": "sum",
    }


def _pair(name: str, one: str, other: str, op: str = "compare") -> dict[str, Any]:
    if op == "share":
        return {"as": name, "op": op, "input": one, "of": other, "match": "pooled"}
    return {"as": name, "op": op, "input": one, "of": other, "operation": "sum"}


def _filter(name: str, source: str) -> dict[str, Any]:
    where = {"column": "place", "in": ["country/KEN"]}
    return {"as": name, "op": "filter", "input": source, "where": where}


_TWO = {"a": (_DEBT, _KENYA), "b": (_LONG_TERM, _KENYA)}


def test_two_series_that_share_amounts_are_named_by_what_each_input_measures():
    problem = _problem(
        [_filter("k", "a"), _pair("both", "k", "b"), _filter("last", "both")],
        _TWO,
        measures={"a": "Debt", "b": "Long-term debt"},
    )

    assert (problem["code"], problem["cause"]) == ("derive_step_invalid", "series_counted_twice")
    # The step that adds the two, which another reads.
    assert problem["pointer"] == "/derive/steps/1"
    assert problem["params"] == {
        "step": "both",
        "inputs": ["a", "b"],
        "members": [
            {"id": _DEBT, "label": "Debt stocks"},
            {"id": _LONG_TERM, "label": "Long-term debt"},
        ],
        "amounts": ['"Debt"', '"Long-term debt"'],
        "period": "2020",
    }
    # A step that only filters an input gives no measure away, so its input is called by name.
    assert '"Debt" includes "Long-term debt"' in problem["detail"]


@pytest.mark.parametrize(
    ("measures", "names", "said"),
    [
        ({}, _NAMES, '"Debt stocks" includes "Long-term debt"'),
        ({"a": "Debt", "b": "Debt"}, _NAMES, '"Debt stocks" includes "Long-term debt"'),
        ({}, {}, "Two series overlap"),
    ],
    ids=["no-measure", "one-measure-of-both", "no-name"],
)
def test_a_series_is_never_called_by_its_id(measures, names, said):
    problem = _problem([_pair("both", "a", "b")], _TWO, measures=measures, names=names)

    assert said in problem["detail"]
    assert "Amount_" not in problem["detail"]
    assert ("amounts" in problem["params"]) is bool(names)


def test_the_years_of_a_debt_are_refused_at_the_step_that_adds_them():
    problem = _problem([_sum("total", "a", "place")], {"a": (_DEBT, _KENYA)})

    assert (problem["cause"], problem["pointer"]) == ("stock_added_over_years", "/derive/steps/0")
    assert problem["detail"].startswith('"Debt stocks" is an amount at one date')
    assert problem["detail"].endswith("The fault is in the step total, which reads a.")
    assert problem["params"]["amounts"] == ['"Debt stocks"']


@pytest.mark.parametrize(
    ("held", "said", "nameless", "amounts"),
    [
        (
            {"a": (_DEBT, _KENYA), "b": (_DEBT, _NIGERIA)},
            '"Debt stocks" in Kenya is not part of "Debt stocks" in Nigeria',
            "The numerator is not part of the denominator",
            ['"Debt stocks" in Kenya', '"Debt stocks" in Nigeria'],
        ),
        (
            _TWO,
            '"Debt stocks" includes "Long-term debt", so the total',
            "The numerator includes the denominator",
            ['"Debt stocks"', '"Long-term debt"'],
        ),
    ],
    ids=["outside", "reversed"],
)
def test_a_share_of_a_total_without_its_part_is_refused(held, said, nameless, amounts):
    problem = _problem([_pair("part", "a", "b", "share")], held)

    assert (problem["cause"], problem["pointer"]) == ("share_part_outside", "/derive/steps/0")
    assert said in problem["detail"]
    # The part, then the total, also where both are of one series.
    assert [each["id"] for each in problem["params"]["members"]] == [
        each for each, _ in held.values()
    ]
    assert problem["params"]["amounts"] == amounts
    unnamed = _problem([_pair("part", "a", "b", "share")], held, names={})
    assert nameless in unnamed["detail"]
    assert unnamed["params"]["amounts"] == ["the numerator", "the denominator"]


def test_one_refusal_names_every_fault_and_points_at_the_last_step_where_none_is_known():
    steps = [_pair("both", "a", "b"), _sum("total", "both", "place")]

    problem = _problem(steps, _TWO)
    unplaced = _problem(steps, _TWO, node=False)

    assert (problem["cause"], problem["pointer"]) == ("series_counted_twice", "/derive/steps/0")
    [other] = problem["params"]["others"]
    assert (other["cause"], other["pointer"]) == ("stock_added_over_years", "/derive/steps/1")
    assert other["params"]["step"] == "total"
    assert unplaced["pointer"] == "/derive/steps/1"
    assert "fault is in the step" not in unplaced["detail"]


_BY_YEAR = {"as": "x", "op": "aggregate", "input": "a", "by": "period", "operation": "sum"}


def test_one_amount_in_two_added_sums_is_refused_with_all_its_years():
    steps = [_sum("x", "a"), _filter("k", "a"), _sum("y", "k"), _pair("both", "x", "y")]

    problem = _problem(steps, {"a": ("Count_Unknown", _KENYA + _NIGERIA)})

    assert (problem["cause"], problem["pointer"]) == ("series_counted_twice", "/derive/steps/3")
    assert problem["params"]["periods"] == ["2020", "2021"]
    assert problem["params"]["inputs"] == ["a"]
    assert problem["detail"].startswith('"Some series" in Kenya is in two of the sums')


def test_an_amount_that_two_sums_share_in_some_years_has_those_years():
    above = {"column": "value", "comparison": ">", "value": 1}
    steps = [
        _filter("k", "a"),
        {"as": "large", "op": "filter", "input": "a", "where": above},
        _sum("x", "k"),
        _sum("y", "large"),
        _pair("both", "x", "y"),
    ]
    rows = [("country/KEN", "2019", 1.0), ("country/NGA", "2019", 5.0), *_KENYA]

    problem = _problem(steps, {"a": ("Count_Unknown", rows)})

    assert problem["params"]["periods"] == ["2020", "2021"]
    assert problem["detail"].startswith('"Some series" in Kenya for 2020 and 2021 is in two')


def test_a_figure_added_to_itself_names_no_place_where_it_has_several():
    steps = [_sum("x", "a"), _pair("both", "x", "x")]

    problem = _problem(steps, {"a": ("Count_Unknown", _KENYA + _NIGERIA)})

    assert (problem["cause"], problem["pointer"]) == ("series_counted_twice", "/derive/steps/1")
    assert problem["detail"].startswith('"Some series" is in two of the sums')


@pytest.mark.parametrize(
    ("steps", "held", "said", "members"),
    [
        pytest.param(
            [_pair("both", "a", "b")],
            _TWO,
            "so the figure counts the same amounts twice",
            [_DEBT, _LONG_TERM],
            id="series-certain",
        ),
        pytest.param(
            [_pair("both", "a", "b")],
            {"a": (_DEBT, _KENYA), "b": ("Count_Unknown", _KENYA)},
            "so the figure may count the same amounts twice",
            [_DEBT, "Count_Unknown"],
            id="series",
        ),
        pytest.param(
            [_sum("total", "a", "place")],
            {"a": (_DEBT, _KENYA)},
            "so the figure counts the same money more than once",
            [_DEBT],
            id="years-certain",
        ),
        pytest.param(
            [_sum("total", "a", "place")],
            {"a": ("Count_Unknown", _KENYA)},
            "so the figure may count the same amounts more than once",
            ["Count_Unknown"],
            id="years",
        ),
        pytest.param(
            [_pair("part", "a", "b", "share")],
            {"a": (_DEBT, _KENYA), "b": (_DEBT, _NIGERIA)},
            '"Debt stocks" in Kenya is not part of "Debt stocks" in Nigeria',
            [_DEBT, _DEBT],
            id="share-certain",
        ),
        pytest.param(
            [_pair("both", "a", "a")],
            {"a": ("Count_Unknown", _KENYA)},
            "so adding them counts it twice.",
            ["Count_Unknown"],
            id="amount-certain",
        ),
        pytest.param(
            [_pair("part", "a", "b", "share")],
            {"a": ("Count_Unknown", _KENYA), "b": (_DEBT, _KENYA)},
            'checked whether "Debt stocks" includes all of "Some series"',
            ["Count_Unknown", _DEBT],
            id="share",
        ),
        pytest.param(
            [_BY_YEAR, _pair("part", "x", "b", "share")],
            {
                "a": ("Count_Unknown", [("country/KEN", "2021", 4.0), *_NIGERIA]),
                "b": ("Count_Unknown", _NIGERIA),
            },
            "The denominator has no amount in Kenya for 2021, which the numerator includes",
            ["Count_Unknown", "Count_Unknown"],
            id="share-lacking",
        ),
    ],
)
def test_a_version_with_a_fault_says_so_in_the_names_of_its_series(steps, held, said, members):
    evaluation, definition = _evaluated(steps, held)
    asked = Asked(years=True, share=True)
    [caution] = _found(evaluation, definition, held, asked=asked)
    warning, finding = caution.warning, caution.finding
    _names_its_amounts(warning)

    assert (warning["code"], warning["severity"]) == ("amounts_overlap", "warn")
    assert said in warning["detail"]
    # What to send instead is for the caller of a refused step.
    assert not any(each in warning["detail"] for each in ("send operation", "Leave it out"))
    assert [each["id"] for each in warning["params"]["members"]] == members
    assert warning["params"]["inputs"] == sorted(held)
    # A new version is refused for a certain fault alone.
    faults = certain_faults(_evaluated(steps, held)[0])
    assert ("cause" in warning["params"]) == bool(faults)
    assert (finding.kind, finding.cause) == (
        FindingKind.SERIES_FAULT,
        warning["params"].get("cause"),
    )


def test_the_cautions_of_one_version_put_the_certain_first_then_series_before_years():
    unknown = {"a": (_DEBT, _KENYA), "b": ("Count_Unknown", _KENYA)}

    found = _cautions([_pair("both", "a", "b"), _sum("total", "both", "place")], unknown)

    assert ["over several years" in each["detail"] for each in found] == [True, False]
    both = {"a": ("Count_Unknown", _KENYA), "b": ("Count_Other", _KENYA)}
    found = _cautions([_pair("both", "a", "b"), _sum("total", "both", "place")], both)
    assert ["over several years" in each["detail"] for each in found] == [False, True]


def _ended(**checks: Checked[Any]) -> Evaluation:
    """An evaluation of `_TWO` whose checks found nothing, but for `checks`."""
    evaluation, _ = _evaluated([_pair("both", "a", "b")], _TWO)
    clean: dict[str, Checked[Any]] = {
        "counted_twice": Checked(),
        "added_over_years": Checked(),
        "part_of_no_whole": Checked(),
    }
    return dataclasses.replace(evaluation, **{**clean, **checks})


def _cautions_of(evaluation: Evaluation, held: dict[str, tuple[str, list]], asked: Asked) -> list:
    _, definition = _evaluated([_pair("both", "a", "b")], held)
    return _stated(evaluation, definition, held, asked=asked)


_ONE = {"a": (_DEBT, _KENYA), "b": (_DEBT, _KENYA)}
_NEITHER = Asked(years=False, share=False)
_DONORS = CountedTwice(
    series=(_DEBT, _DEBT),
    relation=SeriesRelation.NOT_KNOWN,
    donors=("country/KEN", "country/NGA"),
    refs=("country/KEN", "country/NGA"),
    dimension="financingProvider",
)
_PLACES = CountedTwice(refs=("country/KEN", "Earth"), dimension="observationAbout")


def test_the_caution_of_two_donors_names_them_and_is_no_caution_of_places():
    ended = _ended(counted_twice=Checked(_DONORS, Cut.AGAIN))

    [warning] = _cautions_of(ended, _TWO, _NEITHER)

    assert '"Debt stocks" from Kenya and "Debt stocks" from Nigeria' in warning["detail"]
    _names_its_amounts(warning)
    assert of_places(ended) is None

    paid = _ended(counted_twice=Checked(dataclasses.replace(_DONORS, funded=True)))
    [warning] = _cautions_of(paid, _TWO, _NEITHER)

    assert "Kenya's figure includes what it pays" in warning["detail"]


@pytest.mark.parametrize("cut", [Cut.AGAIN, Cut.LASTING])
@pytest.mark.parametrize(
    ("check", "held", "asked", "said"),
    [
        ("counted_twice", _TWO, _NEITHER, series_unchecked_message),
        ("counted_twice", _ONE, _NEITHER, None),
        ("added_over_years", _ONE, Asked(years=True, share=False), years_unchecked_message),
        ("added_over_years", _ONE, _NEITHER, None),
        ("part_of_no_whole", _ONE, Asked(years=False, share=True), share_unchecked_message),
        ("part_of_no_whole", _ONE, _NEITHER, None),
    ],
    ids=["series", "one-series", "years", "no-years-added", "share", "no-share"],
)
def test_a_check_that_was_not_made_says_so_once_where_it_applies(cut, check, held, asked, said):
    ended = _ended(**{check: Checked(cut=cut)})

    found = _cautions_of(ended, held, asked)

    assert [each["detail"] for each in found] == ([] if said is None else [said()])
    assert not any("params" in each for each in found)
    # A calculation that adds no years is not built again to settle the check of its years.
    again = cut is Cut.AGAIN and (check == "counted_twice" or asked != _NEITHER)
    assert open_again(ended, asked=asked, all_defined=True) is again


def test_two_places_that_overlap_are_no_fault_of_a_series():
    ended = _ended(counted_twice=Checked(_PLACES))

    assert series_faults(ended) == []
    assert of_places(ended) == _PLACES


@pytest.mark.parametrize(
    ("checked", "all_defined", "again"),
    [
        (Checked(), False, False),
        (Checked(cut=Cut.AGAIN), True, True),
        (Checked(_DONORS, Cut.AGAIN), True, True),
        (Checked(cut=Cut.LASTING), True, False),
        (Checked(_DONORS), True, False),
        (Checked(cut=Cut.LASTING), False, True),
        (Checked(_DONORS), False, True),
    ],
    ids=[
        "nothing-found",
        "cut-short",
        "found-and-cut-short",
        "not-known",
        "possible",
        "not-known-without-definitions",
        "possible-without-definitions",
    ],
)
@pytest.mark.parametrize("check", ["counted_twice", "added_over_years", "part_of_no_whole"])
def test_a_later_build_is_wanted_only_where_it_may_settle_a_check(
    check, checked, all_defined, again
):
    asked = Asked(years=True, share=True)
    ended = _ended(**{check: checked})

    assert open_again(ended, asked=asked, all_defined=all_defined) is again


def test_a_run_that_asks_nothing_of_the_series_finds_no_fault():
    evaluation, _ = _evaluated([_pair("both", "a", "b")], _TWO, series=False)

    assert certain_faults(evaluation) == []


_ARCS = {
    "typeOf": ("StatisticalVariable",),
    "populationType": ("Person",),
    "measuredProperty": ("count",),
    "statType": ("measuredValue",),
}
_PEOPLE = {
    "Count_Person": _ARCS,
    "Count_Person_Urban": {
        **_ARCS,
        "constraintProperties": ("placeOfResidenceClassification",),
        "placeOfResidenceClassification": ("Urban",),
    },
    # The graph names a constraint of this one and no value for it.
    "Count_Person_Odd": {**_ARCS, "constraintProperties": ("gender",)},
}


def _unlisted(graph: Any) -> dict[str, Any] | None:
    index = current_release().views.code_index
    return unlisted_series({*_PEOPLE, "Gone", _DEBT}, index=index, graph=graph, deadline=None)


def test_the_variables_the_index_lacks_are_defined_by_the_graph():
    found = _unlisted(FakeMintGraphReader(arcs=_PEOPLE, facets={}))

    assert found is not None
    assert set(found) == {"Count_Person", "Count_Person_Urban"}
    facts = series_facts(current_release().views.code_index, unlisted=found)
    assert facts.relate("dcid:Count_Person", "dcid:Count_Person_Urban").relation == "includes"
    assert facts.at_one_date("dcid:Count_Person") == "people"


class _Down(FakeMintGraphReader):
    def node_arcs_many(self, *_: Any, **__: Any) -> Any:
        raise GraphReadError("down")


def test_a_read_of_definitions_is_tried_again():
    class Once(FakeMintGraphReader):
        failed = False

        def node_arcs_many(self, *args: Any, **kwargs: Any) -> Any:
            if not self.failed:
                self.failed = True
                raise GraphReadError("down")
            return super().node_arcs_many(*args, **kwargs)

    assert set(_unlisted(Once(arcs=_PEOPLE, facets={})) or {}) == {
        "Count_Person",
        "Count_Person_Urban",
    }


def test_a_failed_read_of_definitions_is_told_from_one_that_finds_none():
    assert _unlisted(_Down(arcs=_PEOPLE, facets={})) is None
    assert _unlisted(FakeMintGraphReader(arcs={}, facets={})) == {}
