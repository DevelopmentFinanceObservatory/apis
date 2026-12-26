"""The published version id vectors (`contract/vectors/version-id/`) against `version_id`."""

import hashlib
import json
from pathlib import Path

import pytest
from dfo_spec_kit.identity import canonicalize
from jsonschema import Draft202012Validator

from dfo_apis.stores.database.version_id import base_version_id, derived_version_id

_HERE = Path(__file__).resolve().parents[5] / "contract" / "vectors" / "version-id"
_VECTORS = json.loads((_HERE / "version-id-vectors.json").read_text())


def test_the_vectors_match_their_schema_and_name_each_vector_once():
    schema = json.loads((_HERE / "version-id.schema.json").read_text())
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema).validate(_VECTORS)
    names = [vector["name"] for family in ("base", "derived") for vector in _VECTORS[family]]
    assert len(names) == len(set(names))


@pytest.mark.parametrize("vector", _VECTORS["base"], ids=lambda vector: vector["name"])
def test_a_base_vector_gives_its_id(vector):
    preimage = canonicalize(
        {
            "identity_version": "cv3",
            "dataset": vector["dataset"],
            "rows_sha256": vector["rows_sha256"],
        }
    )

    assert preimage.decode() == vector["preimage"]
    assert "cv_" + hashlib.sha256(preimage).hexdigest()[:32] == vector["id"]
    assert (
        base_version_id(dataset_id=vector["dataset"], rows_sha256=vector["rows_sha256"])
        == (vector["id"])
    )


@pytest.mark.parametrize("vector", _VECTORS["derived"], ids=lambda vector: vector["name"])
def test_a_derived_vector_gives_its_id(vector):
    assert "cv_" + hashlib.sha256(vector["preimage"].encode()).hexdigest()[:32] == vector["id"]
    assert (
        derived_version_id(
            dataset_id=vector["dataset"],
            rows_sha256=vector["rows_sha256"],
            inputs=vector["inputs"],
            resolved_periods=vector["resolved_periods"],
            party_totals_left_out="party_totals" in vector,
            left_out=vector.get("left_out_members", ()),
        )
        == vector["id"]
    )


def test_the_derived_vectors_separate_inputs_and_periods_and_ignore_left_out():
    ids = {vector["name"]: vector["id"] for vector in _VECTORS["derived"]}

    assert ids["derived-other-inputs"] != ids["derived-no-relative-period"]
    assert ids["derived-other-period"] != ids["derived-half1"]
    assert ids["derived-left-out-not-hashed"] == ids["derived-half1"]
    assert ids["derived-growth-from"] != ids["derived-half1"]
    assert ids["derived-party-totals-left-out"] != ids["derived-no-relative-period"]
    assert ids["derived-members-left-out"] != ids["derived-no-relative-period"]
