"""A route 5 restore the registry does not hold (`definitions._canonical` with a supplied id) is
checked by the canonical bytes of its definition under the current rules. The trusted restore
of bytes the registry holds is pinned through the route in `test_definition_route_live.py`."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from dfo_spec_kit import identity

from dfo_apis.stores.specs import runtime
from dfo_apis.v2 import definitions
from dfo_apis.v2.problems import ProblemError

_TAXONOMY = (
    Path(__file__).resolve().parents[3] / "contract" / "identity-v2" / "taxonomy.fixture.json"
)
_SHAPE = {"measure": "amount", "population_type": "FinancialFlow", "stat_type": "measuredValue"}


@pytest.fixture
def use_rules(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest):
    """Enable identity version 2 and serve the fixture taxonomy with the aliases a test passes."""
    monkeypatch.setenv("DFO_V2_IDENTITY", "true")
    runtime.opens_new_definitions.cache_clear()
    request.addfinalizer(runtime.opens_new_definitions.cache_clear)
    taxonomy = runtime.Taxonomy.model_validate_json(_TAXONOMY.read_bytes())

    def use(aliases: dict[str, str]) -> None:
        rules = runtime.IdentityRules(baseline=taxonomy, working=taxonomy, aliases=aliases)
        monkeypatch.setattr(runtime, "runtime_rules", lambda: rules)

    return use


def _definition(recipient: str) -> dict:
    return {
        "identity_version": 2,
        "shape": _SHAPE,
        "roles": {"recipient": [recipient]},
        "window": {"kind": "all"},
    }


def _minted(definition: dict) -> tuple[str, bytes]:
    canonical = runtime.canonicalize(definition, rules=runtime.enabled_rules())
    return identity.mint_spec_id(canonical), canonical


def test_a_document_that_canonicalises_to_the_id_restores_as_its_canonical_bytes(use_rules):
    use_rules({"country/SEN_LATER": "country/SEN"})
    written = _definition("country/SEN_LATER")
    dataset_id, canonical = _minted(written)
    assert json.loads(canonical) != written

    assert definitions._canonical(written, supplied_id=dataset_id) == (dataset_id, canonical)


def test_a_document_whose_bytes_hash_to_another_id_is_refused_at_the_id(use_rules):
    use_rules({})
    _, canonical = _minted(_definition("country/SEN"))

    with pytest.raises(ProblemError) as refused:
        definitions._canonical(json.loads(canonical), supplied_id="spec_" + "0" * 32)
    assert (refused.value.code, refused.value.pointer) == ("request_invalid", "/id")
