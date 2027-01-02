"""The identity vector suite is normative: where a vector and the prose disagree, the vector wins
until the disagreement is escalated.
"""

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
from dfo_spec_kit.identity.core import _check_dcid_grammar

# Keep in step with the count in `vectors/identity/README.md`, so one missing vector is caught.
_MIN_DRAFTED_VECTORS = 137

# The vectors are always in the repository, so a missing directory fails and never skips.
_REPO_ROOT = Path(__file__).resolve().parents[3]
if (_REPO_ROOT / "contract" / "registries").is_dir():
    _REPO_ROOT = _REPO_ROOT / "contract"
_VECTOR_PATHS = sorted((_REPO_ROOT / "vectors" / "identity").glob("*.json"))


def _load_vector(path: Path) -> dict:
    with path.open("rb") as f:
        return json.load(f)


_VECTORS = [_load_vector(path) for path in _VECTOR_PATHS]


def test_suite_is_non_empty_and_meets_drafted_floor() -> None:
    assert len(_VECTORS) > 0, (
        f"no identity vectors found under {_REPO_ROOT / 'vectors' / 'identity'}"
    )
    assert len(_VECTORS) >= _MIN_DRAFTED_VECTORS, (
        f"expected at least {_MIN_DRAFTED_VECTORS} drafted vectors, "
        f"found {len(_VECTORS)} -- checkout may be truncated"
    )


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
            "measured_property": "developmentFinanceFlow",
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
            "origin": ["country/FRA"],
            "destination": ["country/TGO"],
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
        "shape": {"kind": "statvar_schema", "measured_property": "test_shape"},
        "slots": [],
        "entities": {},
        "requested_window": {"kind": "all"},
    }
    doc.update(overrides)
    return doc


class TestOutOfRangeYearBeyondSafeInteger:
    """Unchecked, this reaches `canonicalize` and raises rfc8785's `IntegerDomainError`, which is no
    `IdentityError`.
    """

    def test_bytes_path_float_spelled_out_of_range_year(self) -> None:
        doc = _minimal_document(requested_window={"kind": "range", "start_year": 1e16})
        data = json.dumps(doc).encode("utf-8")
        with pytest.raises(IdentityError) as excinfo:
            spec_id_from_value(parse_identity_bytes(data))
        assert excinfo.value.category == "number_out_of_range"

    def test_value_path_plain_int_out_of_range_year(self) -> None:
        doc = _minimal_document(
            requested_window={"kind": "range", "start_year": 10**20}
        )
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
        doc_int = _minimal_document(
            requested_window={"kind": "range", "start_year": limit}
        )
        doc_float = _minimal_document(
            requested_window={"kind": "range", "start_year": float(limit)}
        )
        id_from_int = spec_id_from_value(doc_int)
        id_from_float = spec_id_from_value(doc_float)
        assert id_from_int == id_from_float

        # As a float literal this is 18 characters, over `max_number_length` (16), and the length
        # check runs before magnitude, so it refuses as `input_limit_exceeded`.
        data = json.dumps(doc_float).encode("utf-8")
        with pytest.raises(IdentityError) as excinfo:
            spec_id_from_value(parse_identity_bytes(data))
        assert excinfo.value.category == "input_limit_exceeded"


class TestNFCCollidingEntityRoleKeysRefuse:
    """Byte-identical duplicates are caught at parse; this is the collision after NFC."""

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
    """`python -O` strips `assert`, so a guard reachable only inside one would not run."""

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
            check=False,
        )
        assert result.returncode == 0, result.stderr
        assert "IdentityError-raised" in result.stdout


class TestLoneSurrogateInParsedValueRefuses:
    """Values a framework has decoded skip the bytes path, and rfc8785 would raise outside
    `IdentityError`.
    """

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
    """Nesting depth is a property of the parsed value, so it is refused on both entry paths."""

    _OVER_LIMIT_SLOTS: ClassVar = [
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
    """The vectors cover string length on the value path only."""

    _OVER_LIMIT_MEASURED_PROPERTY = "x" * 1025

    def test_bytes_path(self) -> None:
        doc = _minimal_document(
            shape={
                "kind": "statvar_schema",
                "measured_property": self._OVER_LIMIT_MEASURED_PROPERTY,
            }
        )
        data = json.dumps(doc).encode("utf-8")
        with pytest.raises(IdentityError) as excinfo:
            parse_identity_bytes(data)
        assert excinfo.value.category == "input_limit_exceeded"

    def test_value_path(self) -> None:
        doc = _minimal_document(
            shape={
                "kind": "statvar_schema",
                "measured_property": self._OVER_LIMIT_MEASURED_PROPERTY,
            }
        )
        with pytest.raises(IdentityError) as excinfo:
            build_projection(doc)
        assert excinfo.value.category == "input_limit_exceeded"


class TestNestingDepthGuardIsRecursionSafe:
    """`json.loads` raises a bare `RecursionError` around 1,000 levels, well under the size cap, so
    the depth walks are iterative. The bytes case stays under the size cap so that depth refuses
    it.
    """

    def test_deep_bytes_payload_refuses_via_the_prescan(self) -> None:
        depth = 32_000
        data = b"[" * depth + b"1" + b"]" * depth
        assert len(data) < 65_536
        with pytest.raises(IdentityError) as excinfo:
            parse_identity_bytes(data)
        assert excinfo.value.category == "input_limit_exceeded"

    def test_deep_parsed_value_refuses_via_the_value_level_check(self) -> None:
        # The value path has no size cap.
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
        # A bracket inside a string must not make the prescan under-count depth.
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


class TestUnitRequestCurrencyRoleShapeEdgeCases:
    """The one shape the vectors do not cover: a `role` that is not a string."""

    def _doc_with_currency(self, currency: object) -> dict:
        return _minimal_document(
            facets={
                "unit": {
                    "state": "value",
                    "request": {"currency": currency, "prices": "current"},
                }
            }
        )

    def test_refuses_non_string_role(self) -> None:
        with pytest.raises(IdentityError) as excinfo:
            build_projection(self._doc_with_currency({"role": 1}))
        assert excinfo.value.category == "schema_violation"

    def test_refuses_currency_that_is_neither_string_nor_object(self) -> None:
        with pytest.raises(IdentityError) as excinfo:
            build_projection(self._doc_with_currency(1))
        assert excinfo.value.category == "schema_violation"

    def test_refuses_currency_as_a_list(self) -> None:
        with pytest.raises(IdentityError) as excinfo:
            build_projection(self._doc_with_currency(["USD"]))
        assert excinfo.value.category == "schema_violation"


class TestDcidGrammarEnforcesItsOwnStringLengthCap:
    """`_check_dcid_grammar` enforces the cap without `_check_string_lengths`."""

    _OVER_LENGTH_VALUE = "x" * 1025

    def test_over_length_value_refuses_with_schema_violation(self) -> None:
        with pytest.raises(IdentityError) as excinfo:
            _check_dcid_grammar(self._OVER_LENGTH_VALUE, "shape.measured_property")
        assert excinfo.value.category == "schema_violation"
