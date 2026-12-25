"""A stored derive must validate and round trip without reading a graph or a registry."""

import json
from pathlib import Path

import pytest
from dfo_spec_kit.identity import IdentityError
from jsonschema import Draft202012Validator

from dfo_apis.stores.specs.derived import DERIVED
from dfo_apis.stores.specs.v2 import IdentityRules, Taxonomy, prepare_definition

EMPTY = Taxonomy(families=())
RULES = IdentityRules(baseline=EMPTY, working=EMPTY, aliases={})
BASE = "spec_" + "a" * 32
PIN = {"dataset": BASE, "version": "cv_" + "b" * 32}


def document(*steps, inputs=None):
    return {
        "identity_version": 2,
        "inputs": {"base": BASE} if inputs is None else inputs,
        "steps": [{"input": "base", "as": f"s{i}", **step} for i, step in enumerate(steps)],
    }


def restore(doc):
    dataset_id, data = prepare_definition(doc, rules=RULES)
    assert prepare_definition(json.loads(data), supplied_id=dataset_id, rules=RULES) == (
        dataset_id,
        data,
    )
    return data


def test_published_schema():
    path = Path(__file__).resolve().parents[4] / "contract/identity-v2/derived.schema.json"
    schema = json.loads(path.read_bytes())
    Draft202012Validator.check_schema(schema)
    assert schema == {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        **DERIVED.json_schema(),
    }


def test_ordered_steps():
    period = {"from": {"latest": -2}, "to": "latest"}
    doc = document(
        {"op": "aggregate", "by": "region"},
        {"op": "filter", "where": {"column": "region", "in": ["b", "a", "a"]}},
        {"op": "share", "input": "s1", "of": "s0"},
        {"op": "growth", "period": period},
        {"op": "compare", "of": "fixed"},
        {"op": "join", "of": "fixed", "by": "region"},
        {"op": "filter", "where": {"column": "value", "comparison": ">", "value": 2.5}},
        {"op": "rank", "by": "value", "period": {"last": 3}},
        inputs={"fixed": PIN, "base": BASE},
    )
    data = restore(doc)
    steps = json.loads(data)["steps"]
    assert steps[0]["by"] == ["region"]
    assert steps[1]["where"]["in"] == ["a", "b"]
    assert steps[2]["operation"] == "share"
    assert steps[3]["period"] == period
    assert steps[4]["operation"] == "difference"
    doc["inputs"]["fixed"] = BASE
    assert restore(doc) != data


@pytest.mark.parametrize(
    "step",
    [
        {"op": "rank"},
        {"op": "rank", "by": "n"},
        {"op": "rank", "by": "value", "limit": True},
        {"op": "growth", "period": {"from": {"latest": 1}}},
        {"op": "growth", "as": "base"},
        {"op": "growth", "input": "s0"},
        {"op": "share", "of": "s1"},
        {"op": "join", "of": "base"},
        {"op": "compare", "of": "base", "operation": "product"},
        {"op": "aggregate", "by": ["a", {"role": "a", "level": 1}]},
        {"op": "join", "of": "base", "by": []},
        {"op": "join", "of": "base", "by": ["a", "a"]},
        {"op": "join", "of": "base", "by": {"a": "c", "b": "c"}},
        {"op": "join", "of": "base", "by": "period"},
        {"op": "compare", "of": "base", "by": {"a": "period"}},
        {"op": "share", "of": "base", "by": [str(n) for n in range(9)]},
        {"op": "share", "of": "base", "by": {"a": "b"}, "match": "pooled"},
        {"op": "filter", "where": {"column": "n", "in": []}},
        {"op": "filter", "where": {"column": "n", "comparison": "=", "value": float("inf")}},
        {"op": "filter", "where": {"column": "n", "comparison": "=", "value": {"latest": -1}}},
        {"op": "filter", "where": {"column": "place", "place_level": "Region"}},
        {"op": "filter", "where": {"column": "place", "place_level": "City", "in": ["a"]}},
        {
            "op": "filter",
            "where": {"column": "place", "place_level": "City", "comparison": "=", "value": 1},
        },
        {"op": "rank", "by": "value", "limit": "every"},
        {"op": "rank", "by": "value", "period": {"from": 2015}},
        {"op": "rank", "by": "value", "period": {"from": 2016, "to": 2015}},
        {"op": "rank", "by": "value", "period": {"from": "latest", "to": {"latest": -1}}},
        {"op": "rank", "by": "value", "operation": "mean"},
        {"op": "rank", "by": "value", "period": 2020, "per_period": True},
        {"op": "rank", "by": "value", "period": "all", "per_period": True, "operation": "sum"},
        {"op": "rank", "by": "value", "period": "all", "per_period": True, "limit": "all"},
        {"op": "rank", "by": "value", "period": "all", "output": "position", "limit": "all"},
        {"op": "rank", "by": "value", "period": "all", "per_period": True, "output": "position"},
        {"op": "rank", "by": "value", "partition_by": ["a", "a"]},
        {"op": "rank", "by": "value", "partition_by": list("abcdefghi")},
        {"op": "aggregate", "by": list("abcdefghi")},
        {"op": "rank", "by": "value", "partition_by": "period"},
        {"op": "aggregate", "by": []},
        {"op": "aggregate", "by": ["a", "period"], "period": "all"},
        {"op": "aggregate", "by": "a", "period": 2020},
        {"op": "growth", "unexpected": 1},
        {"op": "unknown"},
    ],
)
def test_invalid_step(step):
    with pytest.raises(IdentityError):
        restore(document(step, {"op": "growth"}))


@pytest.mark.parametrize(
    "inputs",
    [
        {},
        {"base": "bad"},
        {"base": dict(PIN, version=BASE)},
        {"base": dict(PIN, extra=1)},
        {"base": BASE, "é": BASE, "e\u0301": BASE},
        {"base": BASE, "": BASE},
    ],
)
def test_inputs(inputs):
    with pytest.raises(IdentityError):
        restore(document({"op": "growth"}, inputs=inputs))


def test_bounds_and_names():
    inputs = {"e\u0301": BASE, **{str(i): BASE for i in range(7)}}
    steps = [{"op": "growth", "input": "é"}] * 20
    assert "é" in json.loads(restore(document(*steps, inputs=inputs)))["inputs"]
    for doc in (
        document(inputs=inputs),
        document(*steps, inputs=dict(inputs, extra=BASE)),
        document(*steps, steps[0], inputs=inputs),
    ):
        with pytest.raises(IdentityError):
            restore(doc)


@pytest.mark.parametrize(
    ("step", "defaults"),
    [
        ({"op": "aggregate", "by": {"role": "sector", "level": 1}}, {"operation": "sum"}),
        ({"op": "rank", "by": "value"}, {"order": "desc", "limit": 10, "period": "latest"}),
        (
            {"op": "rank", "by": "value"},
            {"per_period": False, "allow_sparse": False, "output": "amount"},
        ),
        ({"op": "rank", "by": "value", "period": "all"}, {"operation": "sum"}),
        (
            {"op": "rank", "by": "value", "period": {"last": 3}},
            {"period": {"from": {"latest": -2}, "to": {"latest": 0}}},
        ),
        (
            {"op": "rank", "by": "value", "period": 2020},
            {"period": {"from": 2020, "to": 2020}},
        ),
        (
            {"op": "rank", "by": "value", "partition_by": "a"},
            {"partition_by": ["a"]},
        ),
        ({"op": "aggregate", "by": "a"}, {"allow_sparse": False}),
        (
            {"op": "filter", "where": {"column": "period", "comparison": "=", "value": "latest"}},
            {"where": {"column": "period", "comparison": "=", "value": {"latest": 0}}},
        ),
        (
            {"op": "filter", "where": {"column": "place", "place_level": "Country"}},
            {"where": {"column": "place", "place_level": "Country", "strict": False}},
        ),
        ({"op": "growth"}, {"operation": "difference", "period": {"to": "latest"}}),
        ({"op": "share", "of": "base", "by": {"a": "b"}}, {"match": "keyed"}),
        ({"op": "growth", "period": {"from": 2015}}, {"period": {"from": 2015, "to": "latest"}}),
    ],
)
def test_explicit_and_implicit_defaults_have_one_id(step, defaults):
    assert restore(document(step)) == restore(document({**step, **defaults}))


@pytest.mark.parametrize(
    ("spellings", "stated"),
    [
        (["a", ["a"], {"a": "a"}], "a"),
        ([["b", "a"], ["a", "b"], {"b": "b", "a": "a"}], ["a", "b"]),
        ([{"b": "a", "a": "c"}, {"a": "c", "b": "a"}], {"a": "c", "b": "a"}),
    ],
)
def test_each_spelling_of_the_same_pairs_has_one_id(spellings, stated):
    stored = {restore(document({"op": "join", "of": "base", "by": by})) for by in spellings}

    assert len(stored) == 1
    assert json.loads(stored.pop())["steps"][0]["by"] == stated


def test_v1_groupby_and_implicit_sum_match():
    from dfo_apis.datasets.identities.import_v1 import grouped_definition

    imported = grouped_definition(BASE, {"op": "sum", "by": ["sector"], "levels": {"sector": 1}})
    fresh = document({"as": "total", "op": "aggregate", "by": {"role": "sector", "level": 1}})
    assert restore(fresh) == restore(imported)


def test_derived_role_and_code_aliases_restore_without_renaming_step_names():
    rules = IdentityRules(
        baseline=EMPTY, working=EMPTY, aliases={"subSector": "sector", "new": "old", "s0": "other"}
    )
    fresh = document(
        {"op": "aggregate", "by": {"role": "subSector", "level": 1}},
        {"op": "filter", "input": "s0", "where": {"column": "subSector", "in": ["new", "old"]}},
    )
    original = document(
        {"op": "aggregate", "by": {"role": "sector", "level": 1}},
        {"op": "filter", "input": "s0", "where": {"column": "sector", "in": ["old"]}},
    )
    key, data = prepare_definition(original, rules=RULES)
    assert prepare_definition(fresh, rules=rules, supplied_id=key) == (key, data)
    with pytest.raises(IdentityError):
        prepare_definition(
            document({"op": "aggregate", "by": ["sector", "subSector"]}), rules=rules
        )


def test_import_sorts_after_alias_resolution_and_preserves_wire_columns():
    from dfo_apis.datasets.identities.import_v1 import grouped_definition

    aliases = {"zSector": "sector", "value": "renamed"}
    options = {"op": "sum", "by": ["time_period", "zSector"], "levels": {"zSector": 1}}
    old = {"op": "sum", "by": ["time_period", "sector"], "levels": {"sector": 1}}
    assert grouped_definition(BASE, options, aliases=aliases) == grouped_definition(BASE, old)
    rank = document({"op": "rank", "by": "value"})
    rules = IdentityRules(baseline=EMPTY, working=EMPTY, aliases=aliases)
    assert prepare_definition(rank, rules=rules) == prepare_definition(rank, rules=RULES)


def test_frame_grammar_columns_do_not_follow_node_aliases():
    from dfo_data_tools.platform.vocabulary.columns import RESERVED_COLUMN_NOUNS

    for column in RESERVED_COLUMN_NOUNS:
        rules = IdentityRules(baseline=EMPTY, working=EMPTY, aliases={column: "graphNode"})
        doc = document(
            {"op": "filter", "where": {"column": column, "comparison": "=", "value": "literal"}}
        )
        assert prepare_definition(doc, rules=rules) == prepare_definition(doc, rules=RULES)


def test_grouping_order_matches_import_after_alias_resolution():
    from dfo_apis.datasets.identities.import_v1 import grouped_definition

    imported = grouped_definition(
        BASE, {"op": "sum", "by": ["time_period", "sector"], "levels": {"sector": 1}}
    )
    rules = IdentityRules(baseline=EMPTY, working=EMPTY, aliases={"zSector": "sector"})
    expected = prepare_definition(imported, rules=rules)
    keys = ["time_period", {"role": "zSector", "level": 1}]
    for by in (keys, keys[::-1]):
        fresh = document({"as": "total", "op": "aggregate", "by": by})
        assert prepare_definition(fresh, rules=rules, supplied_id=expected[0]) == expected
    assert restore(document({"op": "aggregate", "by": ["time_period", "sector"]})) == restore(
        document({"op": "aggregate", "by": ["sector", "time_period"]})
    )


def test_symbolic_latest_has_one_identity():
    rank = {"op": "rank", "by": "value"}
    for period in ({"latest": 0}, {"last": 1}, "latest"):
        assert restore(document(dict(rank, period=period))) == restore(document(rank))
    for period in ({"latest": -1}, {"last": 2}, 2024):
        assert restore(document(dict(rank, period=period))) != restore(document(rank))
    growth = {"op": "growth"}
    assert restore(document(dict(growth, period={"to": {"latest": 0}}))) == restore(
        document(growth)
    )
    assert restore(document(dict(growth, period={"from": {"latest": 0}}))) == restore(
        document(dict(growth, period={"from": "latest"}))
    )


def test_a_filter_that_refuses_a_place_of_unknown_level_is_a_definition_of_its_own():
    where = {"column": "place", "place_level": "Country"}
    lenient, strict = (
        restore(document({"op": "filter", "where": stated}))
        for stated in (where, {**where, "strict": True})
    )

    assert lenient != strict
    assert json.loads(strict)["steps"][0]["where"] == {**where, "strict": True}
