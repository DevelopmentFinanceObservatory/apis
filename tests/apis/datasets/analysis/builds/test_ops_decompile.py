"""The decompiler of legacy `ops_` recipes (`ops_decompile`): the inverse of the derived
build's compiler on its image, the parameters it holds, and check 1 of the proof."""

from __future__ import annotations

import copy
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import pytest
from dfo_frame_grammar import Frame
from dfo_frame_grammar.grammar import UnitCell

from dfo_analysis_engine.definition.lines import Lines
from dfo_analysis_engine.spec.frame_ref import FrameRef
from dfo_apis.datasets.analysis.builds.ops_decompile import (
    Held,
    HeldReason,
    MappedRoot,
    Proven,
    classify,
    compiled_recipe,
    decompile,
    structural_proof,
)
from dfo_apis.datasets.analysis.builds.plan import Read, compute_plan, named
from dfo_apis.datasets.analysis.builds.tree import InputVersion, calculation_plan
from dfo_apis.datasets.analysis.recipes.replay_verdict import (
    Frozen,
    FrozenReason,
    Replayable,
    Settleable,
)
from dfo_apis.datasets.analysis.runner.planning import recipe_body
from dfo_apis.datasets.analysis.runner.requests import (
    DatasetRoot,
    LocatedRoot,
    ResolvedRoot,
    SpecRoot,
)
from dfo_apis.stores.specs.v2 import IdentityRules, Taxonomy, prepare_definition
from tests.apis.datasets._frame_chunks import frame_of_rows

EMPTY = Taxonomy(families=())
RULES = IdentityRules(baseline=EMPTY, working=EMPTY, aliases={})
A = "spec_" + "a" * 32
B = "spec_" + "b" * 32
# The version 2 datasets the legacy roots `A` and `B` map to.
A2 = "spec_" + "d" * 32
B2 = "spec_" + "e" * 32
SECTORS = Lines(
    keys=frozenset({"recipient", "sector"}),
    columns=frozenset({"provider"}),
    slots=frozenset({"sector"}),
    base=True,
)
ROOT_MAP = {
    A: MappedRoot(dataset_id=A2, lines=SECTORS),
    B: MappedRoot(dataset_id=B2, lines=SECTORS),
}
CONTRACT = Path(__file__).resolve().parents[5] / "contract" / "identity-v2"


def _canonical(definition: Mapping[str, Any]) -> dict[str, Any]:
    return json.loads(prepare_definition(definition, rules=RULES)[1])


def _definition(*steps: dict[str, Any], inputs: Mapping[str, str] | None = None) -> dict:
    return {"identity_version": 2, "inputs": dict(inputs or {"in0": A}), "steps": list(steps)}


def _compiled(definition: Mapping[str, Any], lines: Lines = SECTORS) -> dict[str, Any]:
    return compiled_recipe(
        definition,
        versions={
            name: InputVersion(dataset_id=dataset, version_id="cv_" + "c" * 32)
            for name, dataset in definition["inputs"].items()
        },
        lines=dict.fromkeys(definition["inputs"], lines),
    )


def _renamed(definition: Mapping[str, Any]) -> dict[str, Any]:
    """`definition` with its inputs and steps named as the decompiler names them, for a vector
    whose steps are already in the decompiler's order: inputs by first read, steps in order."""
    names: dict[str, str] = {}
    for step in definition["steps"]:
        for side in ("input", "of"):
            if (name := step.get(side)) in definition["inputs"] and name not in names:
                names[name] = f"in{len(names)}"
    steps = []
    for index, step in enumerate(definition["steps"]):
        renamed = {**step, "as": f"step{index}"}
        for side in ("input", "of"):
            if side in step:
                renamed[side] = names.get(step[side], step[side])
        names[step["as"]] = renamed["as"]
        steps.append(renamed)
    inputs = {names[name]: dataset for name, dataset in definition["inputs"].items()}
    return {**definition, "inputs": inputs, "steps": steps}


def _contract_derives() -> list[dict[str, Any]]:
    vectors = json.loads((CONTRACT / "vectors.json").read_bytes())
    derived = [vector for vector in vectors if "steps" in vector["definition"]]
    assert derived
    return [_renamed(vector["definition"]) for vector in derived]


_TWO = {"in0": A, "in1": B}
_ROUND_TRIPS = [
    *_contract_derives(),
    _definition({"as": "step0", "op": "aggregate", "input": "in0", "by": ["recipient", "sector"]}),
    _definition(
        {"as": "step0", "op": "aggregate", "input": "in0", "by": "provider", "operation": "max"}
    ),
    # A total per period, grouped by `time_period` alone.
    _definition({"as": "step0", "op": "aggregate", "input": "in0", "by": "period"}),
    _definition(
        {"as": "step0", "op": "aggregate", "input": "in0", "by": [{"role": "sector", "level": 2}]}
    ),
    _definition({"as": "step0", "op": "rank", "input": "in0", "by": "value"}),
    _definition(
        {"as": "step0", "op": "rank", "input": "in0", "by": "value", "period": {"last": 3}}
    ),
    _definition(
        {"as": "step0", "op": "rank", "input": "in0", "by": "value", "period": {"latest": -2}}
    ),
    _definition(
        {
            "as": "step0",
            "op": "rank",
            "input": "in0",
            "by": "value",
            "order": "asc",
            "limit": 3,
            "period": 2020,
        }
    ),
    _definition(
        {
            "as": "step0",
            "op": "growth",
            "input": "in0",
            "operation": "relative",
            "period": {"from": {"latest": -4}, "to": {"latest": -1}},
        }
    ),
    _definition(
        {"as": "step0", "op": "growth", "input": "in0", "period": {"from": 2015, "to": 2020}}
    ),
    _definition({"as": "step0", "op": "share", "input": "in0", "of": "in1"}, inputs=_TWO),
    _definition(
        {
            "as": "step0",
            "op": "share",
            "input": "in0",
            "of": "in1",
            "by": "recipient",
            "match": "keyed",
        },
        inputs=_TWO,
    ),
    _definition(
        {
            "as": "step0",
            "op": "share",
            "input": "in0",
            "of": "in1",
            "by": "sector",
            "match": "pooled",
            "operation": "quotient",
        },
        inputs=_TWO,
    ),
    _definition({"as": "step0", "op": "compare", "input": "in0", "of": "in1"}, inputs=_TWO),
    _definition(
        {"as": "step0", "op": "compare", "input": "in0", "of": "in1", "operation": "sum"},
        inputs=_TWO,
    ),
    _definition(
        {"as": "step0", "op": "join", "input": "in0", "of": "in1", "by": "recipient"}, inputs=_TWO
    ),
    # Columns the two sides name apart, and several columns.
    *(
        _definition(
            {"as": "step0", "input": "in0", "of": "in1", "by": by, **step},
            inputs=_TWO,
        )
        for by in ({"recipient": "sector", "sector": "recipient"}, ["recipient", "sector"])
        for step in (
            {"op": "join"},
            {"op": "share", "match": "keyed", "operation": "quotient"},
        )
    ),
    *(
        _definition(
            {
                "as": "step0",
                "op": "compare",
                "input": "in0",
                "of": "in1",
                "by": {"recipient": "sector", "sector": "recipient"},
                "operation": operation,
            },
            inputs=_TWO,
        )
        for operation in ("difference", "sum")
    ),
    _definition(
        {
            "as": "step0",
            "op": "share",
            "input": "in0",
            "of": "in1",
            "by": ["recipient", "sector"],
            "match": "pooled",
        },
        inputs=_TWO,
    ),
    _definition(
        {
            "as": "step0",
            "op": "filter",
            "input": "in0",
            "where": {"column": "sector", "in": ["b", "a"]},
        }
    ),
    _definition(
        {
            "as": "step0",
            "op": "filter",
            "input": "in0",
            "where": {"column": "period", "comparison": ">=", "value": 2015},
        }
    ),
    _definition(
        {
            "as": "step0",
            "op": "filter",
            "input": "in0",
            "where": {"column": "value", "comparison": "!=", "value": 2.5},
        }
    ),
    *(
        _definition(
            {"as": "step0", "op": "aggregate", "input": "in0", "period": "all", **stated},
        )
        for stated in (
            {"by": "recipient", "operation": "mean"},
            {"by": [], "allow_sparse": True},
            {"by": [{"role": "sector", "level": 1}]},
            {
                "by": "recipient",
                "leave_out": [{"column": "sector", "values": ["CRSPurposeCode110"]}],
            },
        )
    ),
    *(
        _definition({"as": "step0", "op": "rank", "input": "in0", "by": "value", **stated})
        for stated in (
            {"period": "all"},
            {"period": "all", "operation": "min", "limit": "all"},
            {"period": {"from": 2015, "to": "latest"}, "operation": "mean"},
            {"period": {"last": 3}, "operation": "max", "allow_sparse": True},
            {"period": "all", "per_period": True, "limit": "all", "output": "position"},
            {"period": {"from": 2015, "to": 2020}, "per_period": True, "limit": 3},
            {"period": 2020, "partition_by": ["recipient"], "limit": 1},
        )
    ),
    *(
        _definition(
            {
                "as": "step0",
                "op": "filter",
                "input": "in0",
                "where": {"column": "period", "comparison": ">=", "value": value},
            }
        )
        for value in ("latest", {"latest": -4})
    ),
    # A rank of one figure for all years of each line, which states no aggregation.
    _definition(
        {"as": "step0", "op": "aggregate", "input": "in0", "by": "sector", "period": "all"},
        {"as": "step1", "op": "rank", "input": "step0", "by": "value"},
    ),
    # A step two later steps read, which the compiled tree computes under each.
    _definition(
        {"as": "step0", "op": "aggregate", "input": "in0", "by": "recipient"},
        {
            "as": "step1",
            "op": "filter",
            "input": "step0",
            "where": {"column": "value", "comparison": ">", "value": 0},
        },
        {
            "as": "step2",
            "op": "share",
            "input": "step1",
            "of": "step0",
            "by": "recipient",
            "match": "keyed",
        },
        {"as": "step3", "op": "rank", "input": "step2", "by": "value", "limit": 5},
    ),
]


@pytest.mark.parametrize("definition", _ROUND_TRIPS)
def test_decompile_inverts_the_compiler_on_every_derive_vector(definition):
    canonical = _canonical(definition)

    assert decompile(_compiled(canonical)) == canonical


def _moved(dataset: str) -> str:
    """The version 2 dataset the legacy `dataset` maps to in these tests."""
    return "spec_" + dataset.removeprefix("spec_")[::-1]


@pytest.mark.parametrize("definition", _ROUND_TRIPS)
def test_check_1_proves_a_compiled_tree_against_its_mapped_datasets(definition):
    canonical = _canonical(definition)
    datasets = canonical["inputs"].values()
    root_map = {
        dataset: MappedRoot(dataset_id=_moved(dataset), lines=SECTORS) for dataset in datasets
    }
    mapped = {name: _moved(dataset) for name, dataset in canonical["inputs"].items()}

    outcome = structural_proof(_compiled(canonical), root_map, rules=RULES)

    assert outcome == Proven(definition=_canonical({**canonical, "inputs": mapped}))


_LEFT_OUT = Lines(
    keys=frozenset({"recipient"}),
    columns=frozenset({"provider"}),
    codes=frozenset({"sector"}),
    base=True,
)


@pytest.mark.parametrize(
    ("filtered", "proves"), [(None, True), ("recipient", True), ("value", False)]
)
def test_a_root_that_states_the_sum_of_its_variables_proves_where_the_build_sums_it(
    filtered, proves
):
    """A threshold on `value` keeps other rows of the variables than of their sum."""
    total = {"as": "step0", "op": "aggregate", "input": "in0", "by": "recipient"}
    where = {
        "recipient": {"column": "recipient", "in": ["country/KEN"]},
        "value": {"column": "value", "comparison": ">", "value": 5},
    }
    steps = [total]
    if filtered:
        kept = {"as": "step0", "op": "filter", "input": "in0", "where": where[filtered]}
        steps = [kept, {**total, "as": "step1", "input": "step0"}]
    recipe = _compiled(_canonical(_definition(*steps)), _LEFT_OUT)
    recipe["roots"][0]["options"]["groupby"] = {"by": ["time_period"], "op": "sum"}

    outcome = structural_proof(recipe, {A: MappedRoot(dataset_id=A2, lines=_LEFT_OUT)}, rules=RULES)

    assert isinstance(outcome, Proven) is proves


@pytest.mark.parametrize("sector", ["sector", {"role": "sector", "level": 0}])
def test_a_recipe_by_a_column_its_dataset_leaves_out_proves(sector):
    step = {"as": "step0", "op": "aggregate", "input": "in0", "by": ["recipient", sector]}
    canonical = _canonical(_definition(step))
    root_map = {A: MappedRoot(dataset_id=A2, lines=_LEFT_OUT)}

    outcome = structural_proof(_compiled(canonical, SECTORS), root_map, rules=RULES)

    assert outcome == Proven(definition=_canonical({**canonical, "inputs": {"in0": A2}}))


@pytest.mark.parametrize("read_without", [False, True])
def test_a_root_read_without_group_totals_maps_to_a_dataset_read_so(read_without):
    canonical = _canonical(_AGGREGATE)
    recipe = _compiled(canonical)
    _root_options(without_party_totals=True)(recipe)
    root_map = {
        A: MappedRoot(dataset_id=A2, lines=SECTORS, without_party_totals=read_without),
    }

    outcome = structural_proof(recipe, root_map, rules=RULES)

    if read_without:
        assert outcome == Proven(definition=_canonical({**canonical, "inputs": {"in0": A2}}))
    else:
        assert isinstance(outcome, Held)
        assert outcome.reason is HeldReason.ROOT_RENDERING


@pytest.mark.parametrize("strict", [{}, {"strict": True}], ids=["drops", "refuses"])
@pytest.mark.parametrize(
    ("word", "role"),
    [("place", "observationAbout"), ("recipient", "financingRecipient")],
)
def test_a_filter_on_a_level_of_place_maps_to_the_definition_a_new_one_has(word, role, strict):
    where = {"column": word, "place_level": "Country", **strict}
    canonical = _canonical(
        _definition(
            {"as": "step0", "op": "filter", "input": "in0", "where": where},
            # The latest year is counted over the places at that level.
            {"as": "step1", "op": "rank", "input": "step0", "by": "value"},
        )
    )
    lines = Lines(keys=frozenset({word}), base=True)
    columns = {"columns": (role,), "frame_columns": ("stat_var", role, f"{role}_type")}
    recipe = compiled_recipe(
        canonical,
        versions={"in0": InputVersion(dataset_id=A, version_id="cv_" + "c" * 32)},
        lines={"in0": lines},
        **{name: {"in0": of} for name, of in columns.items()},
    )
    [filtered] = [recipe["tree"]["inputs"]["frame_ref"]["op_spec"]]
    assert filtered["parameters"]["predicates"] == [
        {"kind": "place_level", "column": f"{role}_type", "level": "Country", **strict}
    ]

    root_map = {A: MappedRoot(dataset_id=A2, lines=lines, **columns)}
    outcome = structural_proof(recipe, root_map, rules=RULES)

    assert outcome == Proven(definition=_canonical({**canonical, "inputs": {"in0": A2}}))


def _params(recipe: dict) -> dict:
    return recipe["tree"]["op_spec"]["parameters"]


def _set(path: Callable[[dict], dict], key: str, value: object) -> Callable[[dict], None]:
    def change(recipe: dict) -> None:
        path(recipe)[key] = value

    return change


def _root_options(**options: object) -> Callable[[dict], None]:
    def change(recipe: dict) -> None:
        recipe["roots"][0]["options"] = {**recipe["roots"][0]["options"], **options}

    return change


def _predicate(**fields: object) -> Callable[[dict], None]:
    def change(recipe: dict) -> None:
        _params(recipe)["predicates"][0].update(fields)

    return change


_AGGREGATE = _definition({"as": "step0", "op": "aggregate", "input": "in0", "by": "recipient"})
_AVERAGE = _definition(
    {"as": "step0", "op": "aggregate", "input": "in0", "by": "recipient", "operation": "mean"}
)
_LATEST_RANK = _definition({"as": "step0", "op": "rank", "input": "in0", "by": "value"})
_ALL_RANK = _definition(
    {"as": "step0", "op": "rank", "input": "in0", "by": "value", "period": "all"}
)
_COMPARE = _definition({"as": "step0", "op": "compare", "input": "in0", "of": "in1"}, inputs=_TWO)
_JOIN = _definition(
    {"as": "step0", "op": "join", "input": "in0", "of": "in1", "by": "recipient"}, inputs=_TWO
)
_FILTER = _definition(
    {"as": "step0", "op": "filter", "input": "in0", "where": {"column": "sector", "in": ["a"]}}
)
_PLACE_LEVEL = {"kind": "place_level", "column": "observationAbout", "level": "Country"}


@pytest.mark.parametrize(
    ("definition", "change", "reason"),
    [
        # A join takes two units, so without its pin it could gain rows.
        (_JOIN, _set(_params, "left_unit", "USD"), HeldReason.UNIT_PIN),
        (_AGGREGATE, _set(_params, "aggregation", "count"), HeldReason.PARAMETER),
        # Version 2 ranks one year with no `per_period`, which gives amounts alone.
        (_LATEST_RANK, _set(_params, "per_period", True), HeldReason.PERIOD),
        (_ALL_RANK, _set(_params, "aggregation", "median"), HeldReason.PARAMETER),
        (_AGGREGATE, _set(_params, "strict", True), HeldReason.PARAMETER),
        (
            _FILTER,
            lambda recipe: _params(recipe)["predicates"].append(_PLACE_LEVEL),
            HeldReason.PLACE_LEVEL,
        ),
        (_FILTER, _set(_params, "predicates", [_PLACE_LEVEL]), HeldReason.PLACE_LEVEL),
        (_FILTER, _predicate(kind="contains"), HeldReason.PREDICATE_KIND),
        (
            _FILTER,
            _predicate(rolling={"anchor": "latest", "offset": 0, "rule": "half1"}),
            HeldReason.ROLLING_ENTRY,
        ),
        (
            _LATEST_RANK,
            lambda recipe: _params(recipe)["rolling"]["window_end"].update(rule="other"),
            HeldReason.ROLLING_ENTRY,
        ),
        (
            _LATEST_RANK,
            lambda recipe: _params(recipe)["rolling"].update(predicates=[]),
            HeldReason.ROLLING_ENTRY,
        ),
        (_JOIN, _set(_params, "join_keys", []), HeldReason.PARAMETER),
        # Two columns one word names.
        (
            _JOIN,
            _set(_params, "join_keys", ["destination", "financingRecipient"]),
            HeldReason.PARAMETER,
        ),
        (
            _LATEST_RANK,
            lambda recipe: _params(recipe).update(
                rolling=None, window_start="2020-Q1", window_end="2020-Q1"
            ),
            HeldReason.PERIOD,
        ),
        (_AGGREGATE, _root_options(format="csv"), HeldReason.ROOT_RENDERING),
        (
            _AGGREGATE,
            _root_options(groupby={"by": ["sector", "time_period"], "op": "mean"}),
            HeldReason.ROOT_RENDERING,
        ),
        (
            _AGGREGATE,
            _root_options(
                groupby={"by": ["sector", "time_period"], "op": "sum", "codes": {"sector": ["a"]}}
            ),
            HeldReason.ROOT_RENDERING,
        ),
        (
            _AVERAGE,
            _root_options(
                groupby={"by": ["sector", "time_period"], "op": "sum", "levels": {"sector": 1}}
            ),
            HeldReason.ROOT_LEVELS,
        ),
    ],
)
def test_each_parameter_outside_the_compilers_image_is_held(definition, change, reason):
    recipe = _compiled(_canonical(definition))
    assert not isinstance(decompile(recipe), Held)
    change(recipe)

    outcome = decompile(recipe)

    assert isinstance(outcome, Held)
    assert outcome.reason is reason
    assert isinstance(structural_proof(recipe, ROOT_MAP, rules=RULES), Held)


@pytest.mark.parametrize(
    ("definition", "levels"),
    [
        (
            _definition(
                {"as": "step0", "op": "rank", "input": "in0", "by": "value", "period": 2020}
            ),
            {"sector": 2},
        ),
        (_AGGREGATE, {"sector": 1}),
    ],
    ids=["rank", "total"],
)
def test_a_root_read_at_a_level_no_step_names_is_summed_at_that_level(definition, levels):
    recipe = _compiled(_canonical(definition))
    _root_options(groupby={"by": ["sector", "time_period"], "op": "sum", "levels": levels})(recipe)

    outcome = structural_proof(recipe, ROOT_MAP, rules=RULES)

    assert isinstance(outcome, Proven)
    [summed, _] = outcome.definition["steps"]
    assert summed["op"] == "aggregate"
    assert {"role": "sector", "level": levels["sector"]} in summed["by"]
    assert summed["allow_sparse"], "version 1 holds the call over it to no coverage"


_ADD = {"as": "step0", "op": "aggregate", "input": "in0", "by": ["recipient"]}


@pytest.mark.parametrize("stated", [True, False], ids=["its-total-stated", "its-total-unstated"])
def test_a_sum_of_a_dataset_kept_by_sector_proves_where_version_1_read_its_total(stated):
    canonical = _canonical(
        _definition(
            {
                "as": "kenya",
                "op": "filter",
                "input": "in0",
                "where": {"column": "recipient", "in": ["country/KEN"]},
            },
            {**_ADD, "input": "kenya"},
        )
    )
    recipe = _compiled(canonical)
    [root] = recipe["roots"]
    assert root["options"]["groupby"]["by"] == ["sector", "time_period"]
    del root["options"]["groupby"]
    if stated:
        _root_options(groupby={"by": ["time_period"], "op": "sum"})(recipe)

    outcome = structural_proof(recipe, ROOT_MAP, rules=RULES)

    assert isinstance(outcome, Proven)
    assert [step["op"] for step in outcome.definition["steps"]] == ["filter", "aggregate"]


@pytest.mark.parametrize(
    ("definition", "change"),
    [
        (_COMPARE, _set(_params, "on", {"destination": "destination"})),
        (
            _definition(
                {
                    "as": "step0",
                    "op": "share",
                    "input": "in0",
                    "of": "in1",
                    "by": "sector",
                    "match": "keyed",
                },
                inputs=_TWO,
            ),
            _set(_params, "denominator_by", {"stat_var_sector": "sector"}),
        ),
        # An average of sectors is not the average of their sums, and a sum by sector needs the sectors.
        *(
            (
                _definition({**_ADD, **step}),
                _root_options(groupby={"by": ["time_period"], "op": "sum"}),
            )
            for step in ({"operation": "mean"}, {"by": ["recipient", "sector"]})
        ),
    ],
)
def test_a_compiled_tree_altered_by_one_argument_fails_check_1(definition, change):
    recipe = _compiled(_canonical(definition))
    assert isinstance(structural_proof(recipe, ROOT_MAP, rules=RULES), Proven)
    change(recipe)

    outcome = structural_proof(recipe, ROOT_MAP, rules=RULES)

    assert outcome == Held(reason=HeldReason.STRUCTURE_DIFFERS, at="tree")


def test_a_compare_that_leaves_a_key_column_out_is_held():
    recipe = _compiled(_canonical(_COMPARE))
    _params(recipe)["on"] = {"destination": "stat_var_sector"}

    outcome = structural_proof(recipe, ROOT_MAP, rules=RULES)

    assert outcome == Held(reason=HeldReason.DEFINITION_INVALID, at="definition.steps.0")


def test_two_legacy_datasets_mapped_to_one_dataset_are_held():
    recipe = _compiled(_canonical(_COMPARE))
    one = MappedRoot(dataset_id=A2, lines=SECTORS)

    outcome = structural_proof(recipe, {A: one, B: one}, rules=RULES)

    assert outcome == Held(reason=HeldReason.MAPPED_TOGETHER, at="inputs")


def _unaggregated(definition: Mapping[str, Any]) -> dict[str, Any]:
    """The recipe `definition` compiles to, its last step a rank that states no aggregation and
    no limit, as version 1 records the call that states neither."""
    recipe = _compiled(_canonical(definition))
    _params(recipe)["aggregation"] = None
    # A recorded recipe leaves out a limit the rank did not set.
    del _params(recipe)["limit"]
    return recipe


_IN_2020 = _definition(
    {
        "as": "step0",
        "op": "filter",
        "input": "in0",
        "where": {"column": "period", "comparison": "=", "value": 2020},
    },
    {**_ALL_RANK["steps"][0], "as": "step1", "input": "step0"},
)


@pytest.mark.parametrize(
    ("definition", "window", "period"),
    [(_ALL_RANK, 2022, 2022), (_ALL_RANK, None, None), (_IN_2020, None, 2020)],
    ids=["window-of-one-year", "years-not-known", "filter-to-one-year"],
)
def test_a_rank_with_no_window_and_no_aggregation_reads_the_one_year_its_input_has(
    definition, window, period
):
    root = replace(ROOT_MAP[A], year=window)

    outcome = structural_proof(_unaggregated(definition), {A: root}, rules=RULES)

    if period is None:
        # A later version with a second year would add the two.
        assert isinstance(outcome, Held)
        assert outcome.reason is HeldReason.PERIOD
        return
    assert isinstance(outcome, Proven)
    step = outcome.definition["steps"][-1]
    assert (step["period"], step["limit"], "operation" in step) == (period, "all", False)


@pytest.mark.parametrize(
    ("aggregation", "opens"), [(None, True), ("sum", True), ("mean", True), ("max", False)]
)
def test_a_rank_of_spans_is_written_at_the_one_period_route_5_takes(aggregation, opens):
    recipe = _unaggregated(
        _definition(
            {"as": "step0", "op": "growth", "input": "in0", "period": {"from": 2015, "to": 2020}},
            {**_ALL_RANK["steps"][0], "as": "step1", "input": "step0", "period": "latest"},
        )
    )
    _params(recipe)["aggregation"] = aggregation

    outcome = structural_proof(recipe, ROOT_MAP, rules=RULES)

    assert isinstance(outcome, Proven) is opens
    if isinstance(outcome, Proven):
        assert outcome.definition["steps"][-1]["period"] == "latest"


def test_a_root_with_no_mapped_dataset_is_held():
    recipe = _compiled(_canonical(_COMPARE))

    outcome = structural_proof(recipe, {A: ROOT_MAP[A]}, rules=RULES)

    assert outcome == Held(reason=HeldReason.ROOT_UNMAPPED, at="roots.1")


_COLUMNS = ("stat_var", "recipient", "time_period", "value", "unit")
_BY_RECIPIENT = Lines(keys=frozenset({"recipient"}), base=True)


@dataclass
class _Frames:
    """`RootSource` over frames by dataset, recording each root's options as the route
    records a read root's (`mint_options`, its `enrichment` resolved to no columns)."""

    frames: Mapping[str, Frame]
    reads: list[str] = field(default_factory=list)

    @property
    def code_index(self) -> None:
        return None

    def resolve(self, root: SpecRoot | DatasetRoot, **_: object) -> ResolvedRoot:
        assert isinstance(root, DatasetRoot)
        groupby = root.rendering.groupby
        return self.resolve_read(
            Read(
                root.spec_id,
                root.content_version,
                None if groupby is None else groupby.model_dump(exclude_none=True),
            )
        )

    def resolve_read(self, read: Read) -> ResolvedRoot:
        pair = FrameRef(spec_id=read.dataset_id, content_version=read.version_id)
        options = {} if read.groupby is None else {"groupby": dict(read.groupby)}
        record = {
            "schema_version": 1,
            "frame": pair.model_dump(),
            "dataset": pair.model_dump(),
            "options": options,
        }
        return ResolvedRoot(frame=pair, dataset=pair, record=record, rendering={}, source=None)

    def locate(self, root: ResolvedRoot) -> LocatedRoot:
        return LocatedRoot.of(root)

    def read(self, root: LocatedRoot) -> Frame:
        return self.frames[root.dataset.spec_id]

    def recipe(self, **_: object) -> None:
        return None

    def is_ratio(self, _unit: UnitCell) -> bool:
        return False

    def rules(self) -> None:
        return None


def _frame(rows: Sequence[tuple[str, str, float]]) -> Frame:
    return frame_of_rows(
        _COLUMNS, [("dcid:SV", recipient, year, value, "USD") for recipient, year, value in rows]
    )


def test_a_recipe_the_runner_records_decompiles_and_proves():
    definition = _canonical(
        _definition(
            {"as": "step0", "op": "compare", "input": "in0", "of": "in1"},
            {
                "as": "step1",
                "op": "rank",
                "input": "step0",
                "by": "value",
                "limit": 1,
                "period": {"last": 2},
            },
            inputs=_TWO,
        )
    )
    frames = {
        A: _frame(
            [
                ("country/KEN", "2019", 4.0),
                ("country/KEN", "2020", 10.0),
                ("country/UGA", "2019", 1.0),
                ("country/UGA", "2020", 30.0),
            ]
        ),
        B: _frame(
            [
                ("country/KEN", "2019", 1.0),
                ("country/KEN", "2020", 3.0),
                ("country/UGA", "2019", 1.0),
                ("country/UGA", "2020", 5.0),
            ]
        ),
    }
    request = calculation_plan(
        definition,
        versions={
            name: InputVersion(dataset_id=dataset, version_id="cv_" + "c" * 32)
            for name, dataset in definition["inputs"].items()
        },
        lines=dict.fromkeys(definition["inputs"], _BY_RECIPIENT),
    )
    computed = compute_plan(request, source=_Frames(frames))
    recipe = recipe_body(computed.evaluation, computed.roots)
    assert "population" in _params(dict(recipe))["rolling"]
    root_map = {
        A: MappedRoot(dataset_id=A2, lines=_BY_RECIPIENT, columns=("recipient",)),
        B: MappedRoot(dataset_id=B2, lines=_BY_RECIPIENT, columns=("recipient",)),
    }

    assert decompile(recipe) == definition
    assert structural_proof(recipe, root_map, rules=RULES) == Proven(
        definition=_canonical({**definition, "inputs": {"in0": A2, "in1": B2}})
    )


def _recorded_rank(rows: Sequence[tuple[str, str, float]]) -> dict[str, Any]:
    """The recipe the runner records for a top-1 rank of the latest period of `A`, read over
    `rows`."""
    definition = _canonical(
        _definition({"as": "step0", "op": "rank", "input": "in0", "by": "value", "limit": 1})
    )
    request = calculation_plan(
        definition,
        versions={"in0": InputVersion(dataset_id=A, version_id="cv_" + "c" * 32)},
        lines={"in0": _BY_RECIPIENT},
    )
    computed = compute_plan(request, source=_Frames({A: _frame(rows)}))
    return copy.deepcopy(dict(recipe_body(computed.evaluation, computed.roots)))


_RANK_ROOTS = {
    A: MappedRoot(
        dataset_id=A2, lines=_BY_RECIPIENT, columns=("recipient",), frame_columns=_COLUMNS
    )
}
_RANKED = [
    ("country/KEN", "2019", 4.0),
    ("country/KEN", "2020", 10.0),
    ("country/TZA", "2020", 1.0),
    ("country/UGA", "2020", 30.0),
]


def test_a_recorded_rolling_population_the_tree_gives_proves():
    recipe = _recorded_rank(_RANKED)

    assert isinstance(structural_proof(recipe, _RANK_ROOTS, rules=RULES), Proven)


@pytest.mark.parametrize(
    "population",
    [
        # Bound to Kenya by a card's selection: the legacy rank keeps 2020 while 2021 arrives
        # for Tanzania and Uganda alone, and the definition, counted over every recipient,
        # moves to 2021.
        [{"spec_id": A, "bindings": {"recipient": ["country/KEN"]}}],
        [{"spec_id": B, "bindings": {}}],
        "every recipient",
        [{"spec_id": A, "bindings": {"recipient": 7}}],
    ],
    ids=["selection", "unmapped-dataset", "unreadable", "no-canonical-spelling"],
)
def test_a_rolling_population_the_definition_cannot_state_is_held(population):
    recipe = _recorded_rank(_RANKED)
    _params(recipe)["rolling"]["population"] = population

    outcome = structural_proof(recipe, _RANK_ROOTS, rules=RULES)

    assert isinstance(outcome, Held)
    assert outcome.reason is HeldReason.POPULATION


def test_a_rolling_overlay_stating_no_population_is_filled_from_the_tree():
    recipe = _recorded_rank(_RANKED)
    del _params(recipe)["rolling"]["population"]

    assert isinstance(structural_proof(recipe, _RANK_ROOTS, rules=RULES), Proven)


def test_two_versions_of_one_dataset_are_held():
    recipe = _compiled(_canonical(_COMPARE))
    later = {"spec_id": A, "content_version": "cv_" + "9" * 32}
    recipe["roots"][1]["dataset"] = later

    outcome = decompile(recipe)

    assert outcome == Held(reason=HeldReason.SEVERAL_VERSIONS, at="roots.1.dataset")
    assert structural_proof(recipe, ROOT_MAP, rules=RULES) == outcome


def test_a_compare_on_two_columns_of_one_role_proves():
    # The data side names the recipient by its flow axis, the other side by its role.
    definition = _canonical(_COMPARE)
    columns = {"in0": ("destination",), "in1": ("recipient",)}
    recipe = compiled_recipe(
        definition,
        versions={
            name: InputVersion(dataset_id=dataset, version_id="cv_" + "c" * 32)
            for name, dataset in definition["inputs"].items()
        },
        lines=dict.fromkeys(definition["inputs"], _BY_RECIPIENT),
        columns=columns,
    )
    assert _params(recipe)["on"] == {"destination": "recipient"}
    root_map = {
        A: MappedRoot(dataset_id=A2, lines=_BY_RECIPIENT, columns=columns["in0"]),
        B: MappedRoot(dataset_id=B2, lines=_BY_RECIPIENT, columns=columns["in1"]),
    }

    assert structural_proof(recipe, root_map, rules=RULES) == Proven(
        definition=_canonical({**definition, "inputs": {"in0": A2, "in1": B2}})
    )


@pytest.mark.parametrize("operation", ["difference", "sum"])
def test_a_compare_of_two_lines_that_definitions_name_alike_is_one_step(operation):
    """France's aid to Kenya and Germany's: each definition holds both parties to one member."""
    compare = {"as": "step0", "op": "compare", "input": "in0", "of": "in1", "operation": operation}
    canonical = _canonical(_definition(compare, inputs=_TWO))
    line = Lines(keys=frozenset(), columns=frozenset({"provider", "recipient"}), base=True)
    recipe = _compiled(canonical, line)

    outcome = structural_proof(
        recipe,
        {A: MappedRoot(dataset_id=A2, lines=line), B: MappedRoot(dataset_id=B2, lines=line)},
        rules=RULES,
    )

    assert outcome == Proven(definition=_canonical({**canonical, "inputs": {"in0": A2, "in1": B2}}))


def test_a_join_keeps_the_column_that_both_sides_have():
    columns = ("financingRecipient", "debtor")

    assert named({"join_keys": ["financingRecipient"]}, columns[:1], columns) == {
        "join_keys": ["financingRecipient"]
    }


def test_a_join_by_one_word_matches_the_two_columns_its_sides_name_it_by():
    """What a country received beside what it owes."""
    canonical = _canonical(_JOIN)
    frames = {
        dataset: frame_of_rows(
            ("stat_var", column, "time_period", "value", "unit"),
            [(variable, "country/KEN", "2020", value, "USD")],
        )
        for dataset, column, variable, value in (
            (A, "financingRecipient", "dcid:Aid", 4.0),
            (B, "debtor", "dcid:Debt", 9.0),
        )
    }

    joined = compute_plan(
        calculation_plan(
            canonical,
            versions={
                name: InputVersion(dataset_id=dataset, version_id="cv_" + "1" * 32)
                for name, dataset in canonical["inputs"].items()
            },
            lines=dict.fromkeys(_TWO, _BY_RECIPIENT),
        ),
        source=_Frames(frames),
    )

    rows = joined.evaluation.frame.table.to_pylist()
    assert [(row["financingRecipient"], row["value"]) for row in rows] == [
        ("country/KEN", 4.0),
        ("country/KEN", 9.0),
    ]
    recipe = recipe_body(joined.evaluation, joined.roots)
    root_map = {
        A: MappedRoot(dataset_id=A2, lines=_BY_RECIPIENT, columns=("financingRecipient",)),
        B: MappedRoot(dataset_id=B2, lines=_BY_RECIPIENT, columns=("debtor",)),
    }
    assert isinstance(structural_proof(recipe, root_map, rules=RULES), Proven)


def test_classify_counts_referenced_replayable_and_decompiling_recipes():
    proven = _compiled(_canonical(_AGGREGATE))
    held = copy.deepcopy(proven)
    _params(held)["strict"] = True
    replayable = Replayable(roots=())

    counts = classify(
        [proven, held, proven, proven],
        [replayable, replayable, Settleable(), Frozen(reason=FrozenReason.BODY_UNREADABLE)],
    )

    assert (counts.referenced, counts.replayable, counts.decompiles) == (4, 2, 1)
    assert counts.held == {HeldReason.PARAMETER: 1}
