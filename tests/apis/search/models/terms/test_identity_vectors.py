from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import ClassVar

import pytest
from dfo_spec_kit.identity import (
    IdentityError,
    build_projection,
    canonicalize,
    mint_spec_id,
    parse_identity_bytes,
    spec_id_from_value,
)

from tests.spec_kit_bundle import CONTRACT_DIR

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_VECTOR_PATHS = sorted((CONTRACT_DIR / "vectors" / "identity").glob("*.json"))

if not _VECTOR_PATHS:
    raise RuntimeError(f"No identity vectors found under {CONTRACT_DIR}")


def _load_vector(path: Path) -> dict:
    with path.open("rb") as f:
        return json.load(f)


_VECTORS = [_load_vector(path) for path in _VECTOR_PATHS]


def _build_projection_for(vector: dict) -> dict:
    if "input_bytes" in vector:
        value = parse_identity_bytes(bytes.fromhex(vector["input_bytes"]))
    else:
        value = vector["input"]
    return build_projection(value)


@pytest.mark.parametrize("vector", _VECTORS, ids=[v["name"] for v in _VECTORS])
def test_identity_vector(vector: dict) -> None:
    if vector["classification"] == "negative":
        with pytest.raises(IdentityError) as excinfo:
            _build_projection_for(vector)
        assert excinfo.value.category == vector["failure_category"]
        return

    projection = _build_projection_for(vector)
    assert projection == vector["expected_projection"]

    canonical = canonicalize(projection)
    assert canonical == bytes.fromhex(vector["canonical_bytes"])

    spec_id = mint_spec_id(canonical)
    assert spec_id == vector["spec_id"]


def test_worked_example_round_trips_to_a_valid_spec_id() -> None:
    identity_core = {
        "identity_version": "spec1",
        "shape": {
            "kind": "statvar_schema",
            "population_type": "DevelopmentFinance",
            "measured_property": "DevelopmentFinanceFlow",
            "stat_type": "measuredValue",
        },
        "slots": [
            {
                "property": "DevelopmentFinancePurpose",
                "binding": {"state": "value", "ref": "Malaria"},
            },
            {
                "property": "DevelopmentFinanceScheme",
                "binding": {"state": "value", "ref": "GrantsScheme"},
            },
        ],
        "entities": {
            "provider": ["country/FRA"],
            "recipient": ["country/TGO"],
        },
        "facets": {
            "provenance": {"state": "value", "ref": "OECD_DAC2A"},
            "measurementMethod": {"state": "value", "ref": "GrantEquivalent"},
            "unit": {
                "state": "value",
                "request": {"base_year": 2023, "currency": "EUR", "prices": "constant"},
            },
        },
        "requested_window": {"kind": "range", "start_year": 2015, "end_year": 2024},
    }

    spec_id = spec_id_from_value(identity_core)

    assert spec_id.startswith("spec_")
    assert len(spec_id) == len("spec_") + 32
    hex_part = spec_id[len("spec_") :]
    assert len(hex_part) == 32
    int(hex_part, 16)  # must be valid lowercase hex
    assert hex_part == hex_part.lower()


def _minimal_document(**overrides: object) -> dict:
    doc: dict = {
        "identity_version": "spec1",
        "shape": {"kind": "statvar_schema", "population_type": "test_shape"},
        "slots": [],
        "entities": {},
        "requested_window": {"kind": "all"},
    }
    doc.update(overrides)
    return doc


class TestOutOfRangeYearBeyondSafeInteger:
    def test_bytes_path_float_spelled_out_of_range_year(self) -> None:
        doc = _minimal_document(requested_window={"kind": "range", "start_year": 1e16})
        data = json.dumps(doc).encode("utf-8")
        with pytest.raises(IdentityError) as excinfo:
            spec_id_from_value(parse_identity_bytes(data))
        assert excinfo.value.category == "number_out_of_range"

    def test_value_path_plain_int_out_of_range_year(self) -> None:
        doc = _minimal_document(requested_window={"kind": "range", "start_year": 10**20})
        with pytest.raises(IdentityError) as excinfo:
            spec_id_from_value(doc)
        assert excinfo.value.category == "number_out_of_range"

    def test_value_path_float_spelled_out_of_range_year(self) -> None:
        doc = _minimal_document(requested_window={"kind": "range", "start_year": 1e16})
        with pytest.raises(IdentityError) as excinfo:
            spec_id_from_value(doc)
        assert excinfo.value.category == "number_out_of_range"

    def test_at_limit_year_mints_and_float_and_int_spellings_converge(self) -> None:
        limit = 2**53 - 1
        doc_int = _minimal_document(requested_window={"kind": "range", "start_year": limit})
        doc_float = _minimal_document(
            requested_window={"kind": "range", "start_year": float(limit)}
        )
        id_from_int = spec_id_from_value(doc_int)
        id_from_float = spec_id_from_value(doc_float)
        assert id_from_int == id_from_float

        # On the bytes path `float(2**53 - 1)` is written as 18 characters, over the 16-character
        # number limit, so it refuses as `input_limit_exceeded` before the magnitude check.
        data = json.dumps(doc_float).encode("utf-8")
        with pytest.raises(IdentityError) as excinfo:
            spec_id_from_value(parse_identity_bytes(data))
        assert excinfo.value.category == "input_limit_exceeded"


class TestNFCCollidingEntityRoleKeysRefuse:
    _DECOMPOSED_KEY = "róle"  # "role" with a combining acute accent (NFD-style)
    _PRECOMPOSED_KEY = "róle"  # the same word, NFC-composed

    def test_bytes_path(self) -> None:
        doc = _minimal_document(
            entities={self._DECOMPOSED_KEY: ["a"], self._PRECOMPOSED_KEY: ["b"]}
        )
        data = json.dumps(doc, ensure_ascii=False).encode("utf-8")
        with pytest.raises(IdentityError) as excinfo:
            spec_id_from_value(parse_identity_bytes(data))
        assert excinfo.value.category == "duplicate_keys"

    def test_value_path(self) -> None:
        doc = _minimal_document(
            entities={self._DECOMPOSED_KEY: ["a"], self._PRECOMPOSED_KEY: ["b"]}
        )
        with pytest.raises(IdentityError) as excinfo:
            build_projection(doc)
        assert excinfo.value.category == "duplicate_keys"


class TestSchemaGuardsSurviveOptimizedMode:
    _SCRIPT = (
        "from dfo_spec_kit.identity import IdentityError, build_projection\n"
        "doc = {\n"
        "    'identity_version': 'spec1',\n"
        "    'shape': 5,\n"
        "    'slots': [],\n"
        "    'entities': {},\n"
        "    'requested_window': {'kind': 'all'},\n"
        "}\n"
        "try:\n"
        "    build_projection(doc)\n"
        "except IdentityError as exc:\n"
        "    assert exc.category == 'schema_violation', exc.category\n"
        "    print('IdentityError-raised')\n"
        "else:\n"
        "    raise SystemExit('build_projection did not raise for a non-object shape')\n"
    )

    def test_malformed_shape_still_refuses_under_dash_o(self) -> None:
        result = subprocess.run(
            [sys.executable, "-O", "-c", self._SCRIPT],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert result.returncode == 0, result.stderr
        assert "IdentityError-raised" in result.stdout


class TestLoneSurrogateInParsedValueRefuses:
    _LONE_SURROGATE = "\ud800"

    def test_ref_string(self) -> None:
        doc = _minimal_document(
            slots=[
                {
                    "property": "p",
                    "binding": {"state": "value", "ref": self._LONE_SURROGATE},
                }
            ]
        )
        with pytest.raises(IdentityError) as excinfo:
            build_projection(doc)
        assert excinfo.value.category == "lone_surrogate"

        with pytest.raises(IdentityError) as excinfo:
            spec_id_from_value(doc)
        assert excinfo.value.category == "lone_surrogate"

    def test_object_key(self) -> None:
        doc = _minimal_document(entities={self._LONE_SURROGATE: ["a"]})
        with pytest.raises(IdentityError) as excinfo:
            build_projection(doc)
        assert excinfo.value.category == "lone_surrogate"

        with pytest.raises(IdentityError) as excinfo:
            spec_id_from_value(doc)
        assert excinfo.value.category == "lone_surrogate"


class TestNestingDepthCheckedOnBothEntryPaths:
    _OVER_LIMIT_SLOTS: ClassVar[list[dict]] = [
        {"property": "p", "binding": {"state": "set", "refs": [["nested"]]}}
    ]

    def test_bytes_path(self) -> None:
        doc = _minimal_document(slots=self._OVER_LIMIT_SLOTS)
        data = json.dumps(doc).encode("utf-8")
        with pytest.raises(IdentityError) as excinfo:
            parse_identity_bytes(data)
        assert excinfo.value.category == "input_limit_exceeded"

    def test_value_path(self) -> None:
        doc = _minimal_document(slots=self._OVER_LIMIT_SLOTS)
        with pytest.raises(IdentityError) as excinfo:
            build_projection(doc)
        assert excinfo.value.category == "input_limit_exceeded"


class TestStringLengthCheckedOnBothEntryPaths:
    _OVER_LIMIT_POPULATION_TYPE = "x" * 1025

    def test_bytes_path(self) -> None:
        doc = _minimal_document(
            shape={"kind": "statvar_schema", "population_type": self._OVER_LIMIT_POPULATION_TYPE}
        )
        data = json.dumps(doc).encode("utf-8")
        with pytest.raises(IdentityError) as excinfo:
            parse_identity_bytes(data)
        assert excinfo.value.category == "input_limit_exceeded"

    def test_value_path(self) -> None:
        doc = _minimal_document(
            shape={"kind": "statvar_schema", "population_type": self._OVER_LIMIT_POPULATION_TYPE}
        )
        with pytest.raises(IdentityError) as excinfo:
            build_projection(doc)
        assert excinfo.value.category == "input_limit_exceeded"


class TestNestingDepthGuardIsRecursionSafe:
    """JSON parsing itself recurses near 1,000 levels."""

    def test_deep_bytes_payload_refuses_via_the_prescan(self) -> None:
        depth = 32_000
        data = b"[" * depth + b"1" + b"]" * depth
        assert len(data) < 65_536
        with pytest.raises(IdentityError) as excinfo:
            parse_identity_bytes(data)
        assert excinfo.value.category == "input_limit_exceeded"

    def test_deep_parsed_value_refuses_via_the_value_level_check(self) -> None:
        value: object = 1
        for _ in range(100_000):
            value = [value]
        with pytest.raises(IdentityError) as excinfo:
            build_projection(value)
        assert excinfo.value.category == "input_limit_exceeded"

    def test_bracket_lookalike_in_a_string_does_not_trip_the_prescan(self) -> None:
        doc = _minimal_document(
            slots=[{"property": "p", "binding": {"state": "value", "ref": "[[[[[["}}]
        )
        data = json.dumps(doc).encode("utf-8")
        value = parse_identity_bytes(data)
        spec_id = spec_id_from_value(value)
        assert spec_id.startswith("spec_")

    def test_ordinary_depth_six_input_still_refuses_alongside_a_bracket_lookalike(
        self,
    ) -> None:
        # Guards the prescan's string awareness: a bracket inside a string must not make it
        # under-count the depth.
        doc = _minimal_document(
            slots=[
                {
                    "property": "p",
                    "binding": {"state": "set", "refs": [["nested", "[[[["]]},
                }
            ]
        )
        data = json.dumps(doc).encode("utf-8")
        with pytest.raises(IdentityError) as excinfo:
            parse_identity_bytes(data)
        assert excinfo.value.category == "input_limit_exceeded"
