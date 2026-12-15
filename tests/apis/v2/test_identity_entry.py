"""A stored definition as the engine's describe entry and as its public base definition,
over the spec definitions the contract's recorded client scenarios serve."""

import json
from collections.abc import Iterator
from pathlib import Path

import pytest

from dfo_apis.datasets.identities.import_v1 import Held, Reference, import_publishable
from dfo_apis.search.models.spec.spec_id import identity_spec_id
from dfo_apis.stores.specs.identity import recompute_identity
from dfo_apis.stores.specs.reader import StoredDefinition
from dfo_apis.stores.specs.runtime import runtime_rules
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


def test_a_spec1_base_definition_is_its_import_under_the_cutover_taxonomy():
    """The definition an edit of a spec1 dataset applies to is the identity version 2
    definition the importer gives it, the one route 5's import form stores, and none for a
    definition the importer holds: here one pinned to a provenance no family publishes or
    anchors. The importer places every recorded definition."""
    rules = runtime_rules()
    imported = held = 0
    unpublished = recompute_identity(
        AID_TO_NIGERIA.identity
        | {"facets": {"provenance": {"state": "value", "ref": "provenance/Unpublished"}}}
    )
    pinned = StoredDefinition(
        spec_id=unpublished.spec_id,
        schema_version=1,
        identity=unpublished.identity,
        identity_bytes=unpublished.identity_bytes,
        identity_digest=unpublished.identity_digest,
    )
    for stored in [*RECORDED.values(), pinned]:
        reference = Reference(key="base", spec_id=stored.spec_id, definition=stored.identity)
        try:
            expected = json.loads(
                import_publishable(reference, rules.baseline, dict(rules.aliases))
            )
        except Held:
            expected = None
        base = base_definition(stored)
        assert base == expected, stored.spec_id
        if base is None:
            held += 1
        else:
            imported += 1
            assert base["identity_version"] == 2
    assert (imported, held) == (len(RECORDED), 1)


def test_a_derived_definition_is_not_describable():
    with pytest.raises(NotDescribable):
        describe_entry(DERIVED)
    with pytest.raises(NotDescribable):
        base_definition(DERIVED)
