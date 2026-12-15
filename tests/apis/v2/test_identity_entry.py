"""A stored definition as the engine's describe entry and as its public base definition,
over the spec definitions the contract's recorded client scenarios serve."""

import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from dfo_spec_kit import identity

from dfo_apis.search.models.spec.spec_id import identity_spec_id
from dfo_apis.stores.specs.definition import engine_definition
from dfo_apis.stores.specs.identity import recompute_identity
from dfo_apis.stores.specs.reader import StoredDefinition
from dfo_apis.stores.specs.v2 import IdentityRules, Taxonomy, prepare_definition
from dfo_apis.v2.answer.identity_entry import NotDescribable, base_definition, describe_entry

SCENARIOS = Path(__file__).resolve().parents[3] / "contract" / "client" / "scenarios"


def _spec_definitions(value: object) -> Iterator[dict]:
    if isinstance(value, dict):
        if {"schema_version", "spec_id", "identity"} <= value.keys():
            yield value
        for member in value.values():
            yield from _spec_definitions(member)
    elif isinstance(value, list):
        for member in value:
            yield from _spec_definitions(member)


def _recorded() -> dict[str, StoredDefinition]:
    """Every scenario definition whose identity hashes to its spec id, as the registry
    stores it. Scenarios with placeholder ids are left out."""
    stored = {}
    for path in sorted(SCENARIOS.glob("*.json")):
        for definition in _spec_definitions(json.loads(path.read_text())):
            recomputed = recompute_identity(definition["identity"])
            if recomputed.spec_id == definition["spec_id"]:
                stored[recomputed.spec_id] = StoredDefinition(
                    spec_id=recomputed.spec_id,
                    schema_version=definition["schema_version"],
                    identity=recomputed.identity,
                    identity_bytes=recomputed.identity_bytes,
                    identity_digest=recomputed.identity_digest,
                )
    return stored


RECORDED = _recorded()
AID_TO_NIGERIA = RECORDED["spec_774d6c001a6250aa67ca676ab067895e"]

_NO_FAMILIES = Taxonomy(families=())
_DERIVED_ID, _DERIVED_BYTES = prepare_definition(
    {
        "identity_version": 2,
        "inputs": {"aid": AID_TO_NIGERIA.spec_id},
        "steps": [{"input": "aid", "as": "total", "op": "aggregate", "by": "region"}],
    },
    rules=IdentityRules(baseline=_NO_FAMILIES, working=_NO_FAMILIES, aliases={}),
)
DERIVED = StoredDefinition(
    spec_id=_DERIVED_ID,
    schema_version=1,
    identity=json.loads(_DERIVED_BYTES),
    identity_bytes=_DERIVED_BYTES,
    identity_digest="sha256:test",
    identity_version="2",
)


def test_the_scenarios_hold_enough_definitions():
    assert len(RECORDED) >= 50


@pytest.mark.parametrize("stored", RECORDED.values(), ids=RECORDED.keys())
def test_a_stored_definition_is_described_as_stored_under_its_id(stored):
    entry = describe_entry(stored)
    assert entry.dataset_id == stored.spec_id
    assert identity_spec_id(entry.identity) == stored.spec_id
    assert entry.identity.model_dump(mode="json", exclude_none=True) == stored.identity


@pytest.mark.parametrize("stored", RECORDED.values(), ids=RECORDED.keys())
def test_a_spec1_base_definition_round_trips_to_the_stored_bytes(stored):
    base = base_definition(stored)
    assert base["identity_version"] == 1
    document = engine_definition({**base, "identity_version": identity.IDENTITY_VERSION})
    # A spec1 document omits an empty facet map and an empty open-role list.
    for member in ("facets", "open_roles"):
        if not document[member]:
            del document[member]
    assert identity.canonicalize(identity.build_projection(document)) == stored.identity_bytes


def test_a_derived_definition_is_not_describable():
    with pytest.raises(NotDescribable):
        describe_entry(DERIVED)
    with pytest.raises(NotDescribable):
        base_definition(DERIVED)
