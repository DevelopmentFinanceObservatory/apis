"""Contract checks for the pure identity-v2 definition."""

import json
from pathlib import Path

import pytest
from dfo_spec_kit.identity import IdentityError, mint_spec_id

from dfo_apis.datasets.identities.v2 import Family, Taxonomy, canonicalize, prepare_definition

CONTRACT = Path(__file__).resolve().parents[4] / "contract" / "identity-v2"
TAXONOMY = Taxonomy.model_validate_json((CONTRACT / "taxonomy.fixture.json").read_bytes())
DEFINITION = {
    "identity_version": 2,
    "shape": {
        "kind": "statvar_schema",
        "population_type": "FinancialFlow",
        "measured_property": "amount",
        "stat_type": "measuredValue",
    },
    "slots": [],
    "entities": {},
    "requested_window": {"kind": "all"},
}


def canonical(definition, *, taxonomy=TAXONOMY, aliases=None):
    return canonicalize(definition, taxonomy=taxonomy, aliases=aliases or {})


def test_published_vectors():
    vectors = json.loads((CONTRACT / "vectors.json").read_bytes())
    for vector in vectors:
        expected = vector["canonical"].encode("utf-8")
        actual = canonical(vector["definition"])
        assert actual == expected, vector["name"]
        assert mint_spec_id(actual) == vector["id"], vector["name"]
        assert canonical(json.loads(actual)) == expected, vector["name"]


def test_family_requirement_applies_only_to_new_definitions():
    absent_taxonomy = Taxonomy(families=())
    dataset_id, original_bytes = prepare_definition(
        DEFINITION, taxonomy=absent_taxonomy, aliases={}
    )
    restored = prepare_definition(
        json.loads(original_bytes), taxonomy=TAXONOMY, aliases={}, supplied_id=dataset_id
    )
    assert restored == (dataset_id, original_bytes)
    with pytest.raises(IdentityError, match="Choose a family"):
        prepare_definition(DEFINITION, taxonomy=TAXONOMY, aliases={})
    with pytest.raises(IdentityError, match="stated id"):
        prepare_definition(
            {**DEFINITION, "family": "test-flow"},
            taxonomy=TAXONOMY,
            aliases={},
            supplied_id=dataset_id,
        )


def test_append_only_changes_keep_existing_bytes():
    family = TAXONOMY.families[0]
    extra_family = Family(
        id="another-family", five_tuple=family.five_tuple, datasets=[], properties=[]
    )
    expanded_taxonomy = Taxonomy(
        families=(
            family.model_copy(update={"properties": family.properties | {"aidType"}}),
            extra_family,
        )
    )
    original = {
        **DEFINITION,
        "family": family.id,
        "slots": [{"property": "sector", "binding": {"state": "absent"}}],
    }
    expected = canonical(original)
    aliases = {"subSector": "sector", "moneyAmount": "amount"}
    renamed = {
        **original,
        "shape": {**DEFINITION["shape"], "measured_property": "moneyAmount"},
        "slots": [{"property": "subSector", "binding": {"state": "absent"}}],
    }
    assert canonical(original, taxonomy=expanded_taxonomy, aliases=aliases) == expected
    assert canonical(renamed, taxonomy=expanded_taxonomy, aliases=aliases) == expected


def test_unbound_and_absent_have_different_bytes():
    base = {**DEFINITION, "family": "test-flow"}
    unbound = {**base, "slots": [{"property": "sector", "binding": {"state": "unbound"}}]}
    absent = {**base, "slots": [{"property": "sector", "binding": {"state": "absent"}}]}
    assert canonical(base) == canonical(unbound)
    assert canonical(base) != canonical(absent)


def test_invariant_requires_the_named_provenance():
    base = {**DEFINITION, "family": "test-flow"}
    exact = [{"property": "nettingBasis", "binding": {"state": "exact", "ref": "Net"}}]
    assert canonical({**base, "slots": exact}) != canonical(base)
    pinned = {**base, "facets": {"provenance": {"state": "value", "ref": "provenance/testFlow"}}}
    assert canonical({**pinned, "slots": exact}) == canonical(pinned)


def test_party_totals_only_affects_open_party_roles():
    assert canonical({**DEFINITION, "party_totals": "kept"}) == canonical(DEFINITION)
    opened = {**DEFINITION, "open_roles": ["origin"]}
    assert canonical(opened) == canonical({**opened, "party_totals": "left_out"})
    assert canonical(opened) != canonical({**opened, "party_totals": "kept"})


@pytest.mark.parametrize(
    "change",
    [
        {"identity_version": "spec2"},
        {"party_totals": None},
        {"family": None},
        {"family": "other-flow"},
        {"family": "test-flow", "slots": [{"property": "aidType", "binding": {"state": "absent"}}]},
        {"slots": [{"property": "sector", "binding": {"state": "absent", "ref": "A"}}]},
        {"slots": [{"property": "sector", "binding": {"state": "absent"}}] * 2},
        {"slots": [{"property": "sector", "binding": {"state": "absent"}, "other": 1}]},
        {"open_roles": ["origin"], "entities": {"creditor": ["country/FRA"]}},
    ],
)
def test_malformed_definition_is_refused(change):
    with pytest.raises(IdentityError):
        canonical({**DEFINITION, **change})
