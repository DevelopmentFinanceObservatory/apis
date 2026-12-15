"""A stored definition as a `dataset_resubmit` identity entry, over the spec definitions the
contract's recorded client scenarios serve."""

import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from dfo_spec_kit import identity

from dfo_apis.datasets.identities.edit import apply_edit
from dfo_apis.stores.specs.identity import recompute_identity
from dfo_apis.stores.specs.reader import StoredDefinition
from dfo_apis.v2.answer.identity_entry import (
    NotDescribable,
    base_definition,
    identity_entry,
    stored_identity_entry,
)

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


def test_the_scenarios_hold_enough_definitions():
    assert len(RECORDED) >= 50


@pytest.mark.parametrize("stored", RECORDED.values(), ids=RECORDED.keys())
def test_a_stored_definition_round_trips_through_its_base_definition(stored):
    posted = stored_identity_entry(stored)
    rebuilt = identity_entry(base_definition(stored))
    assert posted.variable_text == rebuilt.variable_text == stored.spec_id
    assert rebuilt.identity == posted.identity
    dumped = rebuilt.identity.model_dump(mode="json", exclude_none=True)
    assert identity.canonicalize(identity.build_projection(dumped)) == stored.identity_bytes


def test_an_edited_base_posts_the_edited_identity():
    base = base_definition(AID_TO_NIGERIA)
    edited = apply_edit(base, set={"roles": {"recipient": ["country/KEN"]}})
    entry = identity_entry(edited)
    assert entry.identity.entities == {"origin": ["country/DEU"], "destination": ["country/KEN"]}
    assert entry.identity.slots == stored_identity_entry(AID_TO_NIGERIA).identity.slots
    assert entry.variable_text == identity.spec_id_from_value(
        entry.identity.model_dump(mode="json", exclude_none=True)
    )
    assert entry.variable_text != AID_TO_NIGERIA.spec_id


@pytest.mark.parametrize(
    "change",
    [
        pytest.param({"party_totals": "kept"}, id="party-totals"),
        pytest.param({"family": "crs"}, id="family"),
        pytest.param({"identity_version": 2}, id="identity-version-2"),
    ],
)
def test_a_definition_spec1_cannot_state_refuses(change):
    with pytest.raises(NotDescribable):
        identity_entry({**base_definition(AID_TO_NIGERIA), **change})


def test_an_identity_version_2_stored_definition_refuses():
    stored = StoredDefinition(
        spec_id=AID_TO_NIGERIA.spec_id,
        schema_version=1,
        identity={**base_definition(AID_TO_NIGERIA), "identity_version": 2},
        identity_bytes=b"",
        identity_digest="",
        identity_version="2",
    )
    with pytest.raises(NotDescribable):
        base_definition(stored)
    with pytest.raises(NotDescribable):
        stored_identity_entry(stored)
