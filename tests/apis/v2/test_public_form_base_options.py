"""Route 7 over an identity version 2 base stored in its public form, which has no engine
projection: a null provenance facet or an open role beyond provider and recipient."""

from __future__ import annotations

import hashlib
import json

import pytest
from dfo_spec_kit import identity

from dfo_apis.stores.specs import runtime
from dfo_apis.stores.specs.reader import StoredDefinition
from dfo_apis.v2.answer.identity_entry import base_definition
from tests.apis.search import test_v2_dataset_options as options_tests
from tests.apis.search.test_v2_dataset_options import _GTM, _NO_FAMILY_RULES, Rig

# The route 7 rig and its fixtures, shared with the route's own tests.
rig = options_tests.rig
identity_version_2 = options_tests.identity_version_2
_no_kept_parts = options_tests._no_kept_parts

_SHAPE = {"measure": "amount", "population_type": "FinancialFlow", "stat_type": "measuredValue"}


def _public_form(**members: object) -> StoredDefinition:
    definition = {
        "identity_version": 2,
        "shape": _SHAPE,
        "roles": {"recipient": [_GTM]},
        "window": {"kind": "all"},
        **members,
    }
    canonical = runtime.canonicalize(definition, rules=_NO_FAMILY_RULES)
    return StoredDefinition(
        spec_id=identity.mint_spec_id(canonical),
        schema_version=1,
        identity=json.loads(canonical),
        identity_bytes=canonical,
        identity_digest=hashlib.sha256(canonical).hexdigest(),
        identity_version="2",
    )


PUBLIC_FORMS = [
    pytest.param(_public_form(facets={"provenance": None}), id="null_provenance"),
    pytest.param(_public_form(open_roles=["sector"]), id="non_party_open_role"),
]


@pytest.mark.parametrize("stored", PUBLIC_FORMS)
def test_a_public_form_base_is_its_stored_definition(identity_version_2, stored):
    assert base_definition(stored) == json.loads(stored.identity_bytes)


@pytest.mark.parametrize("role", ["provider", "source"])
@pytest.mark.parametrize("stored", PUBLIC_FORMS)
def test_route_7_on_a_public_form_base_answers_404_the_engine_cannot_describe(
    rig: Rig, identity_version_2, stored: StoredDefinition, role: str
):
    rig.datasets.stored[stored.spec_id] = stored
    rig.datasets.datasets.add(stored.spec_id)
    with rig.v2() as v2:
        refused = v2.get(f"/v2/datasets/{stored.spec_id}/options", params={"role": role})
    assert (refused.status_code, refused.json()["code"]) == (404, "not_found"), refused.text
    assert "cannot read its definition" in refused.json()["detail"]
    assert rig.describes == []
