"""Checks currency-role identity vectors against the public `BaseIdentity` wire model."""

from __future__ import annotations

import json

import pytest
from dfo_spec_kit.identity import spec_id_from_value
from pydantic import ValidationError

from dfo_apis.search.models.terms.identity import BaseIdentity
from tests.spec_kit_bundle import CONTRACT_DIR


def _vector(name: str) -> dict | None:
    path = CONTRACT_DIR / "vectors" / "identity" / f"{name}.json"
    if not path.is_file():
        return None
    return json.loads(path.read_bytes())


_POSITIVE_VECTOR_NAMES = [
    "unit-request-currency-role-destination-current",
    "unit-request-currency-role-observation-about-current",
    "unit-request-currency-role-origin-constant",
]
_NEGATIVE_VECTOR_NAMES = [
    "unit-request-currency-role-extra-member-rejected",
    "unit-request-currency-role-lowercase-rejected",
    "unit-request-currency-role-unrecognised-rejected",
]

_POSITIVE_VECTORS = [_vector(name) for name in _POSITIVE_VECTOR_NAMES]
_NEGATIVE_VECTORS = [_vector(name) for name in _NEGATIVE_VECTOR_NAMES]

if any(v is None for v in _POSITIVE_VECTORS + _NEGATIVE_VECTORS):
    raise RuntimeError(f"Missing currency-role identity vectors under {CONTRACT_DIR}")


@pytest.mark.parametrize("vector", _POSITIVE_VECTORS, ids=_POSITIVE_VECTOR_NAMES)
def test_positive_currency_role_vector_matches_base_identity(vector: dict) -> None:
    model = BaseIdentity.model_validate(vector["input"])
    dumped = model.model_dump(exclude_none=True)
    assert dumped == vector["expected_projection"]
    assert spec_id_from_value(dumped) == vector["spec_id"]


@pytest.mark.parametrize("vector", _NEGATIVE_VECTORS, ids=_NEGATIVE_VECTOR_NAMES)
def test_negative_currency_role_vector_raises_validation_error(vector: dict) -> None:
    with pytest.raises(ValidationError):
        BaseIdentity.model_validate(vector["input"])
