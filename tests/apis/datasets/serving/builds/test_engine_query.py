"""The query a version build hands the build core (`builds.engine_query`), over the contract's
fixture taxonomy and identity vectors."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from dfo_spec_kit import identity

from dfo_apis.datasets.doors.worker.v2_jobs import not_buildable_problem
from dfo_apis.datasets.identities.import_v1 import Reference, import_base
from dfo_apis.datasets.serving.builds.engine_query import (
    DefinitionNotBuildable,
    check_family,
    legacy_build_definition,
)
from dfo_apis.stores.specs import runtime
from dfo_apis.stores.specs.reader import StoredDefinition
from dfo_apis.stores.specs.v2 import prepare_definition, project_v1

_CONTRACT = Path(__file__).resolve().parents[5] / "contract"
_TAXONOMY = runtime.Taxonomy.model_validate_json(
    (_CONTRACT / "identity-v2" / "taxonomy.fixture.json").read_bytes()
)
_RULES = runtime.IdentityRules(baseline=_TAXONOMY, working=_TAXONOMY, aliases={})
_SCHEMA_SHAPE = {
    "measure": "amount",
    "population_type": "FinancialFlow",
    "stat_type": "measuredValue",
}


@pytest.fixture(autouse=True)
def _fixture_rules():
    with (
        patch.object(runtime, "runtime_rules", return_value=_RULES),
        patch.object(runtime, "mint_version", return_value=2),
    ):
        yield


def _stored(definition: dict) -> StoredDefinition:
    """`definition` as the registry reads it back (`reader.read_stored_definitions`)."""
    spec_id, canonical = prepare_definition(definition, rules=_RULES)
    return StoredDefinition(
        spec_id=spec_id,
        schema_version=1,
        identity=runtime.registry_projection(json.loads(canonical), "2"),
        identity_bytes=canonical,
        identity_digest="sha256:test",
        identity_version="2",
    )


def _legacy_vectors() -> list[tuple[str, dict]]:
    expected = json.loads((_CONTRACT / "identity-v2" / "legacy.json").read_bytes())
    vectors = []
    for name, target in expected.items():
        if target is None:
            continue
        vector = json.loads((_CONTRACT / "vectors" / "identity" / f"{name}.json").read_bytes())
        if "input_bytes" in vector:
            document = identity.parse_identity_bytes(bytes.fromhex(vector["input_bytes"]))
        else:
            document = vector["input"]
        assert isinstance(document, dict)
        vectors.append((name, document))
    return vectors


def test_the_build_reads_the_version_1_query_of_every_imported_vector():
    vectors = _legacy_vectors()
    assert len(vectors) == 58
    for name, document in vectors:
        reference = Reference(
            key=name, definition=document, spec_id=identity.spec_id_from_value(document)
        )
        canonical = import_base(reference, _TAXONOMY, _TAXONOMY, {})
        query = legacy_build_definition(_stored(json.loads(canonical)))
        assert query.identity == project_v1(document, _RULES), name


def test_a_version_1_definition_is_its_own_query():
    stored = StoredDefinition(
        spec_id="spec_" + "0" * 32,
        schema_version=1,
        identity={"identity_version": "spec1"},
        identity_bytes=b"{}",
        identity_digest="sha256:test",
    )
    assert legacy_build_definition(stored) is stored


def test_a_definition_the_build_cannot_read_refuses():
    definition = {
        "facets": {"provenance": None, "unit": "USD"},
        "identity_version": 2,
        "roles": {"recipient": ["country/KEN"]},
        "shape": {"variable": "MalariaGrantDisbursements"},
        "window": {"kind": "all"},
    }
    with pytest.raises(DefinitionNotBuildable) as refusal:
        legacy_build_definition(_stored(definition))
    assert not_buildable_problem(refusal.value)["code"] == "requested_option_unavailable"


def test_a_definition_leaving_party_totals_out_reads_the_query_of_its_kept_twin():
    left_out = {
        "family": "test-flow",
        "identity_version": 2,
        "open_roles": ["provider"],
        "party_totals": "left_out",
        "shape": _SCHEMA_SHAPE,
        "window": {"kind": "all"},
    }
    stored = _stored(left_out)
    query = legacy_build_definition(stored)
    assert query.spec_id == stored.spec_id
    assert (
        query.identity
        == legacy_build_definition(_stored(left_out | {"party_totals": "kept"})).identity
    )


def _requests(*datasets: str | None) -> list:
    return [
        SimpleNamespace(dataset=None if name is None else SimpleNamespace(provenance=name))
        for name in datasets
    ]


_PINNED = {
    "facets": {"provenance": "OECD_DAC2A", "unit": "USD"},
    "identity_version": 2,
    "roles": {"recipient": ["country/KEN"]},
    "shape": {"variable": "MalariaGrantDisbursements"},
    "window": {"kind": "all"},
}
_FAMILY = {
    "family": "test-flow",
    "identity_version": 2,
    "shape": _SCHEMA_SHAPE,
    "window": {"kind": "all"},
}


@pytest.mark.parametrize(
    ("definition", "datasets", "refused"),
    [
        (_FAMILY, ("provenance/testFlow",), False),
        (_FAMILY, ("provenance/testFlow", "OECD_DAC2A"), True),
        (_FAMILY, (None,), True),
        (_PINNED, ("OECD_DAC2A", None), False),
    ],
    ids=["in-family", "outside-family", "graph-read-of-published-family", "no-family"],
)
def test_members_must_come_from_the_stated_family(definition, datasets, refused):
    stored = _stored(definition)
    if refused:
        with pytest.raises(DefinitionNotBuildable):
            check_family(stored, _requests(*datasets))
    else:
        check_family(stored, _requests(*datasets))


def test_a_family_the_taxonomy_no_longer_states_refuses_the_build():
    stored = _stored(_FAMILY)
    without = runtime.Taxonomy(families=())
    rules = runtime.IdentityRules(baseline=without, working=without, aliases={})
    with (
        patch.object(runtime, "runtime_rules", return_value=rules),
        pytest.raises(DefinitionNotBuildable) as refusal,
    ):
        legacy_build_definition(stored)
    assert not_buildable_problem(refusal.value)["code"] == "requested_option_unavailable"
