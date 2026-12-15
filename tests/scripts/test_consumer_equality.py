"""`scripts/consumer_equality.py` and its register."""

from __future__ import annotations

import csv
import importlib
import inspect
import io
import pkgutil
import typing
from pathlib import Path
from types import UnionType

import pytest

import dfo_apis.search.models as models
from dfo_apis.search.models.doors.response import Part, ResolveResponse
from dfo_apis.search.models.spec.coverage import Coverage
from scripts.consumer_equality import (
    _SEGMENT,
    ROUTE_7,
    load_register,
    offered_sets,
    outcome,
    parse_map,
)

READS = Path(__file__).parents[2] / "scripts" / "consumer_equality_reads.csv"
REGISTER = load_register()
COMPARATORS = {"id", "value", "sequence", "text", "map"}


def test_every_row_names_a_known_comparator_and_a_readable_path() -> None:
    members = [r["member"] for r in REGISTER]
    assert len(members) == len(set(members))
    for row in REGISTER:
        if row["v2_path"] and row["v2_path"] != ROUTE_7:
            assert row["comparator"] in COMPARATORS, row["member"]
            for path in row["v2_path"].split("|"):
                assert all(_SEGMENT.match(s) for s in path.strip().split(".")), row["member"]
        assert row["blocked"] in {"", "step 4 route 6", "v1 route", "derived"}, row["member"]
        assert bool(row["map"]) == (row["comparator"] == "map"), row["member"]
        if row["blocked"] == "step 4 route 6":
            assert "route 6" in row["v2_home"]


def test_the_rows_consult_three_left_unclassified_have_homes() -> None:
    rows = {r["member"]: r for r in REGISTER}
    assert rows["Unresolved.ask"]["v2_path"] == "parts[].refusal.code"
    assert (
        rows["OptionAvailability.years"]["v2_path"] == "parts[].alternatives[relation=scope].years"
    )


def test_every_member_a_consumer_reads_has_a_row() -> None:
    lines = [line for line in READS.read_text(encoding="utf-8").splitlines() if line[:1] != "#"]
    read = {(r["member"], r["consumer"]) for r in csv.DictReader(io.StringIO("\n".join(lines)))}
    assert read
    rows = {r["member"]: set(r["read_by"].split()) for r in REGISTER}
    missing = sorted(
        f"{member} ({consumer})"
        for member, consumer in read
        if consumer not in rows.get(member, set())
    )
    assert missing == []


_V1 = {
    "kind": "resolution",
    "parts": [
        {
            "status": "definite",
            "spec": {
                "resolved": {"facets": {"unit": {"ref": "CurrencyUSD", "label": "US Dollar"}}}
            },
        }
    ],
}
_ROW = {
    "member": "ResolvedFacet.label",
    "comparator": "id",
    "v1_paths": "parts[].spec.resolved.facets{}.label",
    "v2_path": "parts[].tokens[].node",
}


@pytest.mark.parametrize(
    ("tokens", "expected"),
    [
        ([{"kind": "unit", "node": "CurrencyUSD", "text": "US Dollar"}], ("equal", False)),
        ([{"kind": "unit", "node": "CurrencyUSD", "text": "Current US dollars"}], ("equal", True)),
        ([{"kind": "unit", "text": "US Dollar"}], ("different", False)),
        ([], ("different", False)),
    ],
)
def test_an_id_row_compares_the_node_and_counts_a_label_that_differs(
    tokens: list, expected: tuple
) -> None:
    v2 = {"parts": [{"tokens": tokens}]}
    assert outcome(_ROW, _V1, v2) == expected


def test_a_row_the_v1_side_does_not_hold_is_not_evidenced() -> None:
    v1 = {"parts": [{"status": "definite", "spec": {"resolved": {}}}]}
    assert outcome(_ROW, v1, {"parts": [{"tokens": []}]}) == ("not_evidenced", False)


def test_a_sequence_row_is_equal_up_to_the_contract_cap() -> None:
    row = {
        "comparator": "sequence",
        "v1_paths": "parts[].spec.resolved.alternative_measures[].definition.spec_id",
        "v2_path": "parts[].alternatives[relation=measure].dataset.id",
    }
    ids = [f"spec_{i}" for i in range(5)]
    v1 = {
        "parts": [
            {
                "spec": {
                    "resolved": {
                        "alternative_measures": [{"definition": {"spec_id": i}} for i in ids]
                    }
                }
            }
        ]
    }

    def v2(kept: list[str]) -> dict:
        return {
            "parts": [
                {"alternatives": [{"relation": "measure", "dataset": {"id": i}} for i in kept]}
            ]
        }

    assert outcome(row, v1, v2(ids[:3]))[0] == "equal"
    assert outcome(row, v1, v2(ids[:2]))[0] == "different"
    assert outcome(row, v1, v2([ids[1], ids[0], ids[2]]))[0] == "different"


def test_offered_sets_key_the_measure_menu_by_dataset() -> None:
    v1 = {
        "parts": [
            {
                "spec": {
                    "spec_id": "spec_a",
                    "resolved": {"alternative_measures": [{"definition": {"spec_id": "spec_b"}}]},
                }
            }
        ]
    }
    v2 = {
        "parts": [
            {
                "dataset": {"id": "spec_a"},
                "alternatives": [
                    {"relation": "measure", "label": "x", "dataset": {"id": "spec_b"}}
                ],
            }
        ]
    }
    sets = offered_sets(v1, v2)
    assert sets["measure_menu"] == [([("measure", "spec_b")], [("measure", "spec_b")])]
    assert sets["ai_digest"][0][0] == sets["ai_digest"][0][1]


def test_the_digest_keeps_every_nearest_reading_with_or_without_a_refusal_code() -> None:
    v1 = {"parts": [{"no_data": {"nearest_real": [{"spec_id": "spec_n"}]}}]}
    v2 = {"parts": [{"alternatives": [{"relation": "nearest", "dataset": {"id": "spec_n"}}]}]}
    sets = offered_sets(v1, v2)
    assert sets["ai_digest"] == [([("nearest", "spec_n")], [("nearest", "spec_n")])]


def test_the_digest_lists_what_ai_lists_on_each_side() -> None:
    stat_vars = {"sums_components": True, "splices_components": True}
    v1 = {"parts": [{"spec": {"spec_id": "s", "resolved": {"stat_vars": stat_vars}}}]}
    codes = ["sums_components", "loose_match", "group_total_differs", "unit_per_series"]
    v2 = {"parts": [{"dataset": {"id": "s"}, "warnings": [{"code": code} for code in codes]}]}
    sets = offered_sets(v1, v2)
    dataset = ("dataset", "s")
    assert sets["ai_digest"] == [([dataset], [dataset, ("warning", "sums_components")])]


_UNIONS = {"Resolution": ResolveResponse, "Coverage": Coverage, "Part": Part}
"""Models the register names by a union: the envelope (`Resolution.kind` reads every
envelope's kind), coverage and the part (aliases over their arms)."""


def _model_classes() -> dict[str, type]:
    out: dict[str, type] = {}
    for info in pkgutil.walk_packages(models.__path__, f"{models.__name__}."):
        for name, value in vars(importlib.import_module(info.name)).items():
            if inspect.isclass(value) and hasattr(value, "model_fields"):
                out.setdefault(name, value)
    return out


def _arms(annotation: object) -> list[object]:
    """The classes or types a (possibly aliased, annotated or optional) annotation holds."""
    if isinstance(annotation, typing.TypeAliasType):
        return _arms(annotation.__value__)
    origin = typing.get_origin(annotation)
    if origin is typing.Annotated:
        return _arms(typing.get_args(annotation)[0])
    if origin in (typing.Union, UnionType):
        return [arm for a in typing.get_args(annotation) for arm in _arms(a)]
    return [annotation]


def _closed_values(annotation: object) -> set[str] | None:
    """The values of a `Literal` or bool annotation as the map spells them; None for any
    other type."""
    values: set[str] = set()
    for arm in _arms(annotation):
        if arm is type(None):
            continue
        if arm is bool:
            values |= {"true", "false"}
        elif typing.get_origin(arm) is typing.Literal:
            values |= {str(v) for v in typing.get_args(arm)}
        else:
            return None
    return values


_READER_MEMBERS = {"Unresolved.ask": "NoData.category"}
"""Members of a consumer's own reading model, and the wire member their v1 path reads."""


def test_every_map_keys_the_values_of_its_v1_member() -> None:
    classes = _model_classes()
    rows = [r for r in REGISTER if r["comparator"] == "map"]
    assert rows
    for row in rows:
        model, field = _READER_MEMBERS.get(row["member"], row["member"]).split(".")
        owners = _arms(_UNIONS[model]) if model in _UNIONS else [classes[model]]
        annotations = [
            o.model_fields[field].annotation  # type: ignore[attr-defined]
            for o in owners
            if field in o.model_fields  # type: ignore[attr-defined]
        ]
        # A member that is a union of models is mapped through the field its path ends in,
        # such as `Part.entry` through `entry_kind`.
        leaf = row["v1_paths"].split()[0].rsplit(".", 1)[-1]
        nested = [arm for a in annotations for arm in _arms(a) if arm is not type(None)]
        if leaf != field and all(hasattr(arm, "model_fields") for arm in nested):
            annotations = [arm.model_fields[leaf].annotation for arm in nested]  # type: ignore[attr-defined]
        found = [_closed_values(a) for a in annotations]
        if any(v is None for v in found):
            continue
        assert set(parse_map(row["map"])) == set().union(*found), row["member"]


_MAP_ROW = {
    "comparator": "map",
    "v1_paths": "parts[].spec.resolved.coverage.has_data",
    "v2_path": "parts[].status",
    "map": "false=no_data true=definite/candidates",
}


@pytest.mark.parametrize(
    ("has_data", "status", "expected"),
    [
        (True, "definite", "equal"),
        (True, "candidates", "equal"),
        (False, "no_data", "equal"),
        (False, "definite", "different"),
        ("partly", "definite", "different"),
        (None, "definite", "not_evidenced"),
    ],
)
def test_a_map_row_reads_each_v1_value_through_its_map(
    has_data: object, status: str, expected: str
) -> None:
    v1 = {"parts": [{"spec": {"resolved": {"coverage": {"has_data": has_data}}}}]}
    assert outcome(_MAP_ROW, v1, {"parts": [{"status": status}]})[0] == expected


def test_a_dash_maps_a_v1_value_to_nothing_at_the_v2_path() -> None:
    row = _MAP_ROW | {"map": "false=- true=definite"}
    v1 = {"parts": [{"spec": {"resolved": {"coverage": {"has_data": False}}}}]}
    assert outcome(row, v1, {"parts": [{}]})[0] == "equal"
    assert outcome(row, v1, {"parts": [{"status": "definite"}]})[0] == "different"
