"""Cross-check positive identity vectors through the registry adapter and write path."""

from __future__ import annotations

import json

import pytest
from dfo_spec_kit.identity import parse_identity_bytes

from dfo_apis.stores.specs.identity import recompute_identity
from dfo_apis.stores.specs.registry import LiveSpecRegistry
from tests.apis.stores.specs.conftest import FakeDatasetStore
from tests.spec_kit_bundle import CONTRACT_DIR

_VECTOR_PATHS = sorted((CONTRACT_DIR / "vectors" / "identity").glob("*.json"))

if not _VECTOR_PATHS:
    raise RuntimeError(f"No identity vectors found under {CONTRACT_DIR}")

_ALL_VECTORS = [json.loads(path.read_bytes()) for path in _VECTOR_PATHS]
_POSITIVE_VECTORS = [v for v in _ALL_VECTORS if v["classification"] == "positive"]


@pytest.mark.parametrize("vector", _POSITIVE_VECTORS, ids=[v["name"] for v in _POSITIVE_VECTORS])
def test_registering_a_vector_recomputes_its_pinned_spec_id(vector: dict) -> None:
    if "input_bytes" in vector:
        identity_definition = parse_identity_bytes(bytes.fromhex(vector["input_bytes"]))
    else:
        identity_definition = vector["input"]

    recomputed = recompute_identity(identity_definition)
    assert recomputed.spec_id == vector["spec_id"]

    registry = LiveSpecRegistry(store=FakeDatasetStore())
    result = registry.register_definition(
        identity_definition=identity_definition,
        schema_version=1,
        supplied_spec_id=vector["spec_id"],
    )
    assert result.spec_id == vector["spec_id"]
    assert result.inserted is True
