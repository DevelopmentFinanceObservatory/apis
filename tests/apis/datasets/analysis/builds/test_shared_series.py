"""The refusal of a step that surely counts the same amounts twice, in the words of its inputs, and
the graph read behind it."""

from __future__ import annotations

import dataclasses
from typing import Any, cast

import pytest

from dfo_analysis_engine.kernel.memberships import SeriesFacts
from dfo_analysis_engine.run.evaluate import Evaluation
from dfo_apis.datasets.analysis.builds.reader_words import Sides
from dfo_apis.datasets.analysis.builds.shared_series import (
    SeriesWords,
    certain_faults,
    named_refs,
    refused,
    unlisted_series,
)
from dfo_apis.datasets.analysis.builds.tree import InputVersion, derived_request
from dfo_apis.datasets.analysis.counted_twice import series_facts
from dfo_apis.datasets.analysis.runner.computing import compute_analysis
from dfo_data_tools.datacommons.graph.errors import GraphReadError
from dfo_data_tools.indexes.binding.release import current_release
from tests.apis.datasets._graph_doubles import FakeMintGraphReader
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
        store=cast(Any, None),
        reads={},
        enrichment=_enrichment(),
        groupby_index=index,
        held={_dataset(name): rows for name, (_, rows) in held.items()},
        variables={_dataset(name): f"dcid:{variable}" for name, (variable, _) in held.items()},
    ).reading(definition)
    source.read_inputs_again(definition, versions)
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
    words = SeriesWords(
        definition=definition,
        sides=Sides(definition["steps"], {name: (measures or {}).get(name) for name in held}),
        held={name: frozenset({variable}) for name, (variable, _) in held.items()},
        stands_for={},
        names=_NAMES if names is None else names,
        codes=current_release().views.code_index,
    )
    return refused(faults, evaluation=evaluation, words=words).problem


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


def test_the_years_of_a_debt_are_refused_at_the_step_that_adds_them():
    problem = _problem([_sum("total", "a", "place")], {"a": (_DEBT, _KENYA)})

    assert (problem["cause"], problem["pointer"]) == ("stock_added_over_years", "/derive/steps/0")
    assert problem["detail"].startswith('"Debt stocks" is an amount at one date')
    assert problem["detail"].endswith("The fault is in the step total, which reads a.")


@pytest.mark.parametrize(
    ("held", "said", "nameless"),
    [
        (
            {"a": (_DEBT, _KENYA), "b": (_DEBT, _NIGERIA)},
            '"Debt stocks" in Kenya is not part of "Debt stocks" in Nigeria',
            "The numerator is not part of the denominator",
        ),
        (
            _TWO,
            '"Debt stocks" includes "Long-term debt", so the total',
            "The numerator includes the denominator",
        ),
    ],
    ids=["outside", "reversed"],
)
def test_a_share_of_a_total_without_its_part_is_refused(held, said, nameless):
    problem = _problem([_pair("part", "a", "b", "share")], held)

    assert (problem["cause"], problem["pointer"]) == ("share_part_outside", "/derive/steps/0")
    assert said in problem["detail"]
    assert nameless in _problem([_pair("part", "a", "b", "share")], held, names={})["detail"]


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


def _unlisted(graph: Any) -> dict[str, Any]:
    index = current_release().views.code_index
    return unlisted_series({*_PEOPLE, "Gone", _DEBT}, index=index, graph=graph, deadline=None)


def test_the_variables_the_index_lacks_are_defined_by_the_graph():
    found = _unlisted(FakeMintGraphReader(arcs=_PEOPLE, facets={}))

    assert set(found) == {"Count_Person", "Count_Person_Urban"}
    facts = series_facts(current_release().views.code_index, unlisted=found)
    assert facts.relate("dcid:Count_Person", "dcid:Count_Person_Urban").relation == "includes"
    assert facts.at_one_date("dcid:Count_Person") == "people"


class _Down(FakeMintGraphReader):
    def node_arcs_many(self, *_: Any, **__: Any) -> Any:
        raise GraphReadError("down")


def test_a_failed_read_of_definitions_defines_nothing():
    assert _unlisted(_Down(arcs=_PEOPLE, facets={})) == {}
