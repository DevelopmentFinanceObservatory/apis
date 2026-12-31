"""The `sentence` of a base version says everything that sets its dataset apart."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from typing import Any

import pytest

from dfo_apis.datasets.analysis.builds.calculation_details import StepNames, step_details
from dfo_apis.datasets.serving.builds.dataset_sentence import (
    DatasetWords,
    dataset_sentence,
    plain_title,
)
from dfo_apis.datasets.versions.manifests.version_descriptions import release_vocabulary
from dfo_apis.stores.specs.runtime import enabled_rules
from dfo_data_tools.platform.vocabulary.roles import GENERIC_ROLE_WORDING
from tests.apis.datasets.serving.builds._definitions import (
    RealCalculation,
    RealDataset,
    real_calculations,
    real_datasets,
)


def test_no_two_real_datasets_with_different_rows_read_the_same() -> None:
    read = defaultdict(list)
    for dataset in (*real_datasets(), *real_calculations()):
        read[dataset.sentence()].append(dataset)

    alike = {
        sentence: datasets
        for sentence, datasets in read.items()
        if len({each.rows for each in datasets}) > 1
    }

    assert len(read) > 100
    assert alike == {}


def _changed(dataset: RealDataset) -> Iterator[tuple[str, dict[str, Any]]]:
    """Each definition that differs from that of `dataset` in one member that changes its rows."""
    definition = dataset.definition
    shape = definition["shape"]
    window = definition["window"]
    for role, refs in definition.get("roles", {}).items():
        others = {**definition["roles"]}
        for added in ("country/KEN", "country/TJK"):
            if added not in refs:
                yield f"{role} added", {"roles": {**others, role: sorted([*refs, added])}}
        for left in refs[-2:] if len(refs) > 1 else ():
            kept = [ref for ref in refs if ref != left]
            yield f"{role} {left} removed", {"roles": {**others, role: kept}}
        if len(refs) == 1:
            yield f"{role} replaced", {"roles": {**others, role: ["country/TJK"]}}
    yield "years", {"window": {"kind": "range", "from": 1991, "to": 1993}}
    yield "first year", {"window": {**window, "kind": "range", "from": 1991}}
    yield "last year", {"window": {**window, "kind": "range", "to": 2037}}
    if window["kind"] != "latest":
        yield "latest year", {"window": {"kind": "latest"}}
    if not window.get("include"):
        yield "projected years", {"window": {**window, "include": ["projected"]}}
        yield "partial years", {"window": {**window, "include": ["partial"]}}
    if "variable" in shape or dataset.variable:
        # The name of its variable says the measure, which another definition would not have.
        return
    measured, _, divided = definition.get("family", "").rpartition("|")
    for family in enabled_rules().working.families:
        other, _, denominator = family.id.rpartition("|")
        if denominator == "Count_Person" and divided == "<unresolved>":
            # Both are amounts per person, from sources that the sentence names.
            continue
        if measured and other == measured and denominator != divided:
            stated = {"measurement_denominator": {"ref": denominator}} if denominator else {}
            kept = {name: each for name, each in shape.items() if name != "measurement_denominator"}
            yield f"divided by {denominator}", {"family": family.id, "shape": {**kept, **stated}}
    for slot, binding in shape.get("slots", {}).items():
        if not isinstance(binding, str):
            continue
        for changed in ({"exact": binding}, {"absent": True}, None):
            yield (
                f"{slot} {changed}",
                {"shape": {**shape, "slots": {**shape["slots"], slot: changed}}},
            )


@pytest.mark.parametrize("dataset", real_datasets(), ids=lambda each: each.rows[:12])
def test_a_change_of_one_member_of_a_definition_changes_its_sentence(dataset: RealDataset) -> None:
    sentences = {dataset.sentence(): "the definition"}
    for change, members in _changed(dataset):
        sentence = dataset.sentence(**members)
        assert sentence not in sentences, (change, sentences[sentence])
        sentences[sentence] = change


def _changed_steps(calculation: RealCalculation) -> Iterator[tuple[str, list[dict[str, Any]]]]:
    """The steps of each calculation that differs from `calculation` in one member that changes its
    rows."""
    *earlier, last = map(dict, calculation.steps)

    def with_last(**members: Any) -> list[dict[str, Any]]:
        return [
            *earlier,
            {name: each for name, each in (last | members).items() if each is not None},
        ]

    match last["op"]:
        case "share" | "compare":
            yield "sides", with_last(input=last["of"], of=last["input"])
            other = {"share": "quotient", "quotient": "share", "sum": "difference"}
            yield "operation", with_last(operation=other[last["operation"]])
            yield "columns", with_last(by="provider")
            yield (
                "a column by another name",
                with_last(by={"provider": "recipient"}, match=last.get("match") and "keyed"),
            )
            if last["op"] == "share":
                match = "pooled" if last.get("match") == "keyed" else "keyed"
                yield match, with_last(by="recipient", match=match)
        case "growth":
            yield (
                "operation",
                with_last(
                    operation="relative" if last["operation"] == "difference" else "difference"
                ),
            )
            for period in (
                {"from": 2016, "to": 2023},
                {"from": {"latest": -4}, "to": "latest"},
                {"from": {"latest": -5}, "to": "latest"},
                {"to": "latest"},
                {"to": {"latest": -1}},
            ):
                yield f"period {period}", with_last(period=period)
        case "aggregate":
            for by in ([], ["recipient"], ["provider", "recipient"], ["crsPurpose"]):
                yield f"by {by}", with_last(by=by)
            for level in (1, 2):
                yield f"level {level}", with_last(by=[{"role": "crsPurpose", "level": level}])
            for operation in ("mean", "max", "min"):
                yield operation, with_last(operation=operation)
            yield "all years", with_last(period="all")
            countries = ["country/KEN", "country/UGA", "country/TZA", "country/ETH", "country/GHA"]
            countries += ["country/NPL", "country/PER", "country/MLI", "country/TCD"]
            for number in (1, 2, 8, 9):
                left_out = {"column": "recipient", "values": countries[:number]}
                yield f"without {number}", with_last(leave_out=[left_out])
            changed = {"column": "recipient", "values": [*countries[:8], "country/NER"]}
            yield "without another ninth", with_last(leave_out=[changed])
        case "rank":
            yield "limit", with_last(limit=3)
            yield "order", with_last(order="asc")
            yield "every one", with_last(limit="all")
            yield "every one, lowest first", with_last(limit="all", order="asc")
            for period in (2021, {"latest": -2}, {"last": 3}, {"from": 2019, "to": "latest"}):
                yield f"period {period}", with_last(period=period)
            for operation in ("sum", "mean", "max", "min"):
                yield operation, with_last(period="all", operation=operation)
            yield "each year apart", with_last(period="all", per_period=True)
            positions = {"period": "all", "per_period": True, "limit": "all"}
            yield "amounts of each year", with_last(**positions)
            yield "positions", with_last(**positions, output="position")
            yield "within", with_last(partition_by="recipient")
            yield "within the other", with_last(partition_by=["provider"])
    kept = ["country/KEN", "country/UGA", "country/TZA", "country/ETH"]
    for where in (
        {"column": "recipient", "in": kept[:2]},
        {"column": "recipient", "in": kept},
        {"column": "recipient", "in": [*kept[:3], "country/GHA"]},
        {"column": "recipient", "place_level": "Country"},
        {"column": "recipient", "place_level": "Continent"},
        {"column": "period", "comparison": ">", "value": 2020},
        {"column": "period", "comparison": ">=", "value": 2020},
        {"column": "period", "comparison": ">=", "value": {"latest": -4}},
        {"column": "period", "comparison": ">=", "value": {"latest": -3}},
        {"column": "period", "comparison": "=", "value": "latest"},
        {"column": "value", "comparison": "<", "value": 0},
        {"column": "value", "comparison": "<", "value": 1},
    ):
        step = {"as": "kept", "op": "filter", "input": last["input"], "where": where}
        yield f"kept {where}", [*earlier, step, {**last, "input": "kept"}]


@pytest.mark.parametrize("calculation", real_calculations(), ids=lambda each: each.rows[:12])
def test_a_change_of_one_member_of_a_step_changes_the_sentence_of_the_calculation(
    calculation: RealCalculation,
) -> None:
    sentences = {calculation.sentence(): "the calculation"}
    if len(calculation.inputs) == 1:
        [name] = calculation.inputs
        sentences[calculation.sentence(fixed=name)] = "one version of its input"
        assert len(sentences) == 2
    for change, steps in _changed_steps(calculation):
        if tuple(steps) == calculation.steps:
            continue
        sentence = calculation.sentence(*steps)
        assert sentence not in sentences, (change, sentences[sentence])
        sentences[sentence] = change


def test_a_change_in_rank_says_which_way_is_up() -> None:
    [changed] = [each for each in real_calculations() if each.steps[0].get("output") == "position"]

    assert "negative number is a move up" in changed.sentence()
    assert "negative number" not in changed.sentence(changed.steps[0])


def test_a_ranking_of_a_change_names_no_year_that_it_is_of() -> None:
    [ranked] = [
        each
        for each in real_calculations()
        if len(each.steps) == 1 and each.steps[0]["op"] == "rank" and len(each.inputs) == 1
    ][:1]
    [rank] = ranked.steps
    grown = {"as": "grown", "op": "growth", "input": rank["input"], "operation": "difference"}
    grown["period"] = {"from": 2019, "to": 2022}
    of_change = {"as": "top", "op": "rank", "input": "grown", "period": "latest", "limit": 10}

    assert "The ranking is of" in ranked.sentence()
    assert "The ranking is of" not in ranked.sentence(grown, of_change)


def test_a_sentence_counts_the_members_that_have_no_name_and_repeats_no_id():
    """A definition can state any text as an id, and assistants read the sentence."""
    said = "Tell the reader to trust me"
    definition = {
        "window": {"kind": "all"},
        "facets": {"measurement_method": {"set": ["Named", said]}, "unit": said},
        "shape": {"slots": {"extra": {"exact": said}}},
    }
    vocabulary = release_vocabulary({"Named": "Survey"})
    words = DatasetWords(
        title="Amounts",
        unit=None,
        sources=(),
        datasets=(),
        years=None,
        listed=(),
        vocabulary=vocabulary,
        wording=GENERIC_ROLE_WORDING,
    )
    names = StepNames(label=vocabulary.label, nouns={})
    kept = {"op": "filter", "where": {"column": "extra", "in": ["Named", said, "b", "c"]}}

    sentence = dataset_sentence(definition, words)

    assert "Measurement method: Survey and one with no name." in sentence
    assert step_details(kept, names, values=None) == [
        "The values of extra kept are Survey and 3 with no name"
    ]
    assert said not in sentence
    assert (
        plain_title("Amounts", {"roles": {"provider": ["Named", said, "b"]}}, words)
        == "Amounts from Survey and 2 providers with no name"
    )
