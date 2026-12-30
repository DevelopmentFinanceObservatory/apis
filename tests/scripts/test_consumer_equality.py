"""`scripts/consumer_equality.py` and its register."""

from __future__ import annotations

import csv
import importlib
import inspect
import io
import json
import pkgutil
import typing
from pathlib import Path
from types import UnionType

import pytest

import dfo_apis.search.models as models
from dfo_apis.search.models.response import Part, ResolveResponse
from dfo_apis.search.models.spec.coverage import Coverage
from dfo_apis.search.models.spec.spec import ResolvedSpec
from scripts.consumer_equality import (
    _SEGMENT,
    ROUTE_7,
    load_register,
    outcome,
    parse_map,
)

READS = Path(__file__).parents[2] / "scripts" / "consumer_equality_reads.csv"
REGISTER = load_register()
COMPARATORS = {"id", "value", "sequence", "text", "map", "keyed"}


def test_every_row_names_a_known_comparator_and_a_readable_path() -> None:
    members = [r["member"] for r in REGISTER]
    assert len(members) == len(set(members))
    for row in REGISTER:
        if row["v2_path"] and row["v2_path"] != ROUTE_7:
            assert row["comparator"] in COMPARATORS, row["member"]
            for path in row["v2_path"].split("|"):
                assert all(_SEGMENT.match(s) for s in path.strip().split(".")), row["member"]
        assert row["blocked"] in {"", "step 4 route 6", "v1 route", "derived"}, row["member"]
        assert bool(row["map"]) == (row["comparator"] in ("map", "keyed")), row["member"]
        if row["comparator"] == "keyed":
            assert len(parse_map(row["map"])) == 1, row["member"]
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


NOT_READ = {
    "ResolvedSpec.available_at_place": "no consumer reads it; the website, ai and the SDKs "
    "name it only in fixtures and generated wire models",
    "ResolvedSpec.bound_axis_facts": "an answer of /api leaves it out; /v2 lists its entries in "
    "`open_axes` with `bound`",
    "ResolvedSpec.coverage_stamp": "no consumer reads it; ai names it only in a comment on the "
    "operation id apis hashes",
    "ResolvedSpec.equivalent_readings": "no consumer reads it; the website names it only in a "
    "comment on the Spec it flattens",
    "ResolvedSpec.measure_label_axes": "no consumer reads it; it appears only in fixtures and "
    "generated wire models",
}
"""The `ResolvedSpec` fields no consumer of Search reads, each with what its consumers' code
holds of it."""


def test_every_resolved_spec_field_has_a_row_or_is_not_read() -> None:
    """Each field of the v1 `ResolvedSpec` has a register row or a `NOT_READ` entry, and a
    field no consumer reads is in no consumer's reads, so the next field the model gains
    fails here until it is registered."""
    rows = {r["member"] for r in REGISTER}
    fields = {f"ResolvedSpec.{name}" for name in ResolvedSpec.model_fields}
    assert sorted(fields - rows - NOT_READ.keys()) == []
    assert sorted(NOT_READ.keys() - fields) == []
    assert sorted(NOT_READ.keys() & rows) == []
    lines = [line for line in READS.read_text(encoding="utf-8").splitlines() if line[:1] != "#"]
    read = {r["member"] for r in csv.DictReader(io.StringIO("\n".join(lines)))}
    assert sorted(NOT_READ.keys() & read) == []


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


def _codes(*codes: tuple[str, bool]) -> list[dict]:
    return [{"code": code, "exact": exact} for code, exact in codes]


@pytest.mark.parametrize(
    ("v2_codes", "expected"),
    [
        ([("NGDP", True), ("NGDPD", False)], "equal"),
        ([("NGDP", False), ("NGDPD", True)], "different"),
        ([("NGDP", True)], "different"),
        ([("NGDP", True), ("NGDPD", False), ("NGDP_R", True)], "equal"),
    ],
    ids=["same-flags", "swapped-flags", "code-missing", "code-added"],
)
def test_a_code_flag_is_compared_code_by_code(v2_codes: list, expected: str) -> None:
    """`SourceCode.exact` keys each flag by its code: two codes whose flags swap hold the
    same set of flags and still differ."""
    row = next(r for r in REGISTER if r["member"] == "SourceCode.exact")
    stat_vars = {"source_codes": _codes(("NGDP", True), ("NGDPD", False))}
    v1 = {"parts": [{"spec": {"resolved": {"stat_vars": stat_vars}}}]}
    names = [{"kind": "code", "text": code, "exact": exact} for code, exact in v2_codes]
    assert outcome(row, v1, {"parts": [{"names": names}]})[0] == expected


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
    """The values of a `Literal` or bool annotation as the map spells them, with `-` for an
    optional one; None for any other type."""
    values: set[str] = set()
    for arm in _arms(annotation):
        if arm is type(None):
            values.add("-")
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

_ENTRY_SCHEMAS = (
    "ResubmitIdentityEntry",
    "ResubmitCandidatesEntry",
    "ResubmitParsedEntry",
    "ResubmitPlaceholderEntry",
)


def _recorded_values() -> dict[str, set[str]]:
    """The values of the members a recorded v1 answer states otherwise than the engine's
    models, read from the recorded v1 document (`contract/openapi.json`): `Part.entry`, which
    they leave out, through `entry_kind`, and `PartSource.kind`, which adds `default`."""
    document = json.loads((Path(__file__).parents[2] / "contract/openapi.json").read_text())
    schemas = document["components"]["schemas"]
    return {
        "Part.entry": {schemas[n]["properties"]["entry_kind"]["const"] for n in _ENTRY_SCHEMAS},
        "PartSource.kind": set(schemas["PartSource"]["properties"]["kind"]["enum"]),
    }


def test_every_map_keys_the_values_of_its_v1_member() -> None:
    classes = _model_classes()
    rows = [r for r in REGISTER if r["comparator"] == "map"]
    assert rows
    recorded = _recorded_values()
    for row in rows:
        if row["member"] in recorded:
            assert set(parse_map(row["map"])) == recorded[row["member"]], row["member"]
            continue
        model, field = _READER_MEMBERS.get(row["member"], row["member"]).split(".")
        owners = _arms(_UNIONS[model]) if model in _UNIONS else [classes[model]]
        annotations = [
            o.model_fields[field].annotation  # type: ignore[attr-defined]
            for o in owners
            if field in o.model_fields  # type: ignore[attr-defined]
        ]
        # A member that is a union of models is mapped through the field its path ends in.
        leaf = row["v1_paths"].split()[0].rsplit(".", 1)[-1]
        nested = [arm for a in annotations for arm in _arms(a) if arm is not type(None)]
        if leaf != field and all(hasattr(arm, "model_fields") for arm in nested):
            annotations = [arm.model_fields[leaf].annotation for arm in nested]  # type: ignore[attr-defined]
        found = [_closed_values(a) for a in annotations]
        if any(v is None for v in found):
            continue
        keys = set(parse_map(row["map"]))
        # A map keys an optional member's absence (`-`) where it relates that absence.
        assert keys == set().union(*found) - ({"-"} - keys), row["member"]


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


@pytest.mark.parametrize(
    ("status", "expected"),
    [(None, "not_evidenced"), ("definite", "different")],
)
def test_a_dash_key_maps_an_absent_v1_member_to_nothing_at_the_v2_path(
    status: str | None, expected: str
) -> None:
    row = _MAP_ROW | {"map": "false=- true=definite -=-"}
    v2 = {"parts": [{"status": status} if status else {}]}
    assert outcome(row, {"parts": [{"spec": {"resolved": {}}}]}, v2)[0] == expected
