"""A part's whole taken on route 5: route 4 describes a stored part, `{base, whole: {axis}}`
posts to route 5, which mints the whole with no model call and states the pair in the
response's `whole` member, and route 4 describes the whole it minted.

The parts are `test_provider`'s: health aid from the United States to Kenya on the CRS,
whose flow-scope whole is the inclusive scope, France's DAC2a ODA listing every recipient,
whose flow-scope whole rebinds the recipients to all of them, and US total ODA on DAC1.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import jsonschema
import pytest
from fastapi.testclient import TestClient

import dfo_apis.v2.definitions as definitions_module
import dfo_apis.v2.whole_edit as whole_edit_module
import search.engine.core as search_core
from dfo_apis import contract
from dfo_apis.search.models.terms.identity import BaseIdentity
from dfo_apis.stores.specs.identity import recompute_identity
from dfo_apis.stores.specs.reader import StoredDefinition
from dfo_apis.v2.answer import edits
from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot
from tests.apis.search.scope import test_basis as basis
from tests.apis.search.scope import test_provider as provider
from tests.apis.search.scope import test_whole_option as option_fixture
from tests.apis.search.scope.test_described_scope import _stored
from tests.apis.search.v2_identity.test_scope_option_journey import (
    _app,
    _described,
    _provider_alternatives,
)
from tests.apis.v2.options_support import FailingLLM, StoredDatasets
from tests.fixtures import FakeGraph

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)

_MESSAGE = "health aid from the United States to Kenya, 2015 to 2020"
_WHOLE_EDIT_SCHEMA = jsonschema.Draft202012Validator(
    {"$ref": "#/components/schemas/Edit", "components": contract.document()["components"]}
)
_DATASET_SCHEMA = jsonschema.Draft202012Validator(
    {"$ref": "#/components/schemas/Dataset", "components": contract.document()["components"]}
)


def _stored_identity(identity: BaseIdentity) -> StoredDefinition:
    """The registry's record of `identity` at the identity version it was minted under, as
    `test_described_scope._stored` records a Spec's."""
    document = identity.model_dump(mode="json", exclude_none=True)
    version_2 = document.get("identity_version") == 2
    recomputed = recompute_identity(edits.public_of(document) if version_2 else document)
    return StoredDefinition(
        spec_id=recomputed.spec_id,
        schema_version=1,
        identity=json.loads(recomputed.identity_bytes) if version_2 else recomputed.identity,
        identity_bytes=recomputed.identity_bytes,
        identity_digest=recomputed.identity_digest,
        identity_version="2" if version_2 else "spec1",
    )


def _covered(monkeypatch: pytest.MonkeyPatch, coverage: CoverageSnapshot) -> None:
    """Route 5's edit arms read `coverage`."""
    service = SimpleNamespace(snapshot=lambda: coverage)
    for module in (definitions_module, whole_edit_module):
        monkeypatch.setattr(module, "get_coverage_service", lambda: service)


def _post(app: Any, body: dict[str, Any]) -> Any:
    return TestClient(app).post("/v2/datasets", json=body)


def test_a_parts_whole_mints_on_route_5_and_describes_as_its_own_dataset(
    monkeypatch: pytest.MonkeyPatch,
):
    provider._cover(monkeypatch, provider._ALL_YEARS)
    monkeypatch.setattr(whole_edit_module, "get_coverage_service", search_core.get_coverage_service)
    first = provider._ask(_MESSAGE, identity_version=2, time="2015-2020")
    stored = _stored(first)
    store = StoredDatasets({stored.spec_id: stored})
    llm = FailingLLM()
    app = _app(store, basis._graph("health aid", provider._CRS_MEMBERS), llm)
    (active,) = [
        a for a in _provider_alternatives(_described(app, stored.spec_id)) if a.get("active")
    ]
    assert active["id"] == "flow_scope:bilateral"

    edit = {"base": stored.spec_id, "whole": {"axis": "flow_scope"}}
    assert list(_WHOLE_EDIT_SCHEMA.iter_errors(edit)) == []
    reply = _post(app, edit)

    assert reply.status_code == 201, reply.text
    body = reply.json()
    assert list(_DATASET_SCHEMA.iter_errors(body)) == []
    whole = body["id"]
    assert whole != stored.spec_id and whole in store.stored
    assert {k: body["whole"][k] for k in ("axis", "kind")} == {
        "axis": "flow_scope",
        "kind": "option",
    }
    assert body["whole"]["option"]["id"] == "flow_scope:inclusive"
    assert body["whole"]["option"]["label"] and "rebind" not in body["whole"]
    (described,) = [a for a in _provider_alternatives(_described(app, whole)) if a.get("active")]
    assert (described["id"], described["settled_by"]) == ("flow_scope:inclusive", "held")
    assert llm.calls == []

    # The same edit names the same dataset, and the whole's own whole is itself.
    again = _post(app, edit)
    assert (again.status_code, again.json()["id"]) == (200, whole)
    itself = _post(app, {"base": whole, "whole": {"axis": "flow_scope"}})
    assert itself.status_code == 422, itself.text
    assert (itself.json()["code"], itself.json()["cause"]) == (
        "requested_option_unavailable",
        "part_is_whole",
    )


def test_a_listings_whole_and_its_switch_to_total_oda_mint_two_datasets(
    monkeypatch: pytest.MonkeyPatch,
):
    """France's DAC2a ODA listing every recipient: its flow-scope whole is total ODA to all
    recipients, the recipient side rebound, where the plain switch to total ODA keeps the
    listing, so the two edits name two datasets."""
    _covered(monkeypatch, option_fixture._dac2a_facts().coverage)
    stored = _stored_identity(option_fixture._dac2a_part(None).compiled.identity)
    app = _app(StoredDatasets({stored.spec_id: stored}), FakeGraph(), FailingLLM())

    whole = _post(app, {"base": stored.spec_id, "whole": {"axis": "flow_scope"}})
    switched = _post(app, {"base": stored.spec_id, "options": ["flow_scope:contributions"]})

    assert whole.status_code == 201, whole.text
    assert switched.status_code == 201, switched.text
    assert whole.json()["id"] != switched.json()["id"]
    member = whole.json()["whole"]
    assert member["option"]["id"] == "flow_scope:contributions"
    assert member["rebind"]["id"] == f"recipient:{provider._ALL_RECIPIENTS}"
    assert member["rebind"]["label"]
    assert "whole" not in switched.json()


@pytest.fixture
def dac1_total(monkeypatch: pytest.MonkeyPatch) -> BaseIdentity:
    """US total ODA in 2019 on DAC1, route 5 reading `test_whole_option`'s DAC1 coverage."""
    total, _ = option_fixture._total_base(monkeypatch)
    _covered(monkeypatch, option_fixture._facts().coverage)
    return total


def test_an_axis_the_part_lacks_refuses_with_the_whole_derivations_cause(
    monkeypatch: pytest.MonkeyPatch,
):
    """DAC2a's official donors hold the multilaterals, so their ODA has no flow-scope axis and
    no flow-scope whole."""
    donor = "DACOfficialDonors"
    _covered(monkeypatch, provider._dac2a_facts(provider._ALL_YEARS, donor=donor).coverage)
    stored = _stored_identity(provider._dac2a_identity("Gross", donor=donor))
    app = _app(StoredDatasets({stored.spec_id: stored}), FakeGraph(), FailingLLM())

    refused = _post(app, {"base": stored.spec_id, "whole": {"axis": "flow_scope"}})

    assert refused.status_code == 422, refused.text
    problem = refused.json()
    assert (problem["code"], problem["cause"], problem["pointer"]) == (
        "requested_option_unavailable",
        "axis_absent",
        "/whole",
    )
    assert "alternatives" not in problem


def test_an_unavailable_whole_offers_the_wholes_that_derive_as_ready_edits(dac1_total):
    """The DAC's multilaterals fall outside the DAC countries' total, so their donor whole
    refuses `part_outside_whole`, offering the side summed over its members as an edit that
    posts as is."""
    multilaterals = dac1_total.model_copy(
        update={"entities": {"origin": [provider._DAC_MULTILATERALS]}}
    )
    stored = _stored_identity(multilaterals)
    app = _app(StoredDatasets({stored.spec_id: stored}), FakeGraph(), FailingLLM())

    refused = _post(app, {"base": stored.spec_id, "whole": {"axis": "donor"}})

    assert refused.status_code == 422, refused.text
    problem = refused.json()
    assert (problem["code"], problem["cause"]) == (
        "requested_option_unavailable",
        "part_outside_whole",
    )
    (alternative,) = problem["alternatives"]
    assert alternative["relation"] == "edit" and alternative["label"]
    assert alternative["edit"] == {
        "base": stored.spec_id,
        "whole": {"axis": "donor", "option": "donor:members"},
    }
    assert list(_WHOLE_EDIT_SCHEMA.iter_errors(alternative["edit"])) == []
    summed = _post(app, alternative["edit"])
    assert summed.status_code == 201, summed.text
    assert summed.json()["whole"]["kind"] == "sum_of_members"


@pytest.mark.parametrize(
    ("body", "pointer"),
    [
        ({"whole": {"axis": "flow_scope"}, "options": ["flow_scope:inclusive"]}, "/options"),
        ({"whole": {"axis": "flow_scope"}, "clear": ["roles.origin"]}, "/clear"),
        ({"whole": {"axis": "sector"}}, "/whole/axis"),
        ({"whole": {"axis": "donor", "option": "flow_scope:inclusive"}}, "/whole/option"),
        ({"whole": {"axis": "flow_scope", "option": "provider:inclusive"}}, "/whole/option"),
        ({"whole": {"axis": "donor", "years": 3}}, "/whole/years"),
    ],
)
def test_a_whole_edit_of_the_wrong_form_answers_400(dac1_total, body: dict[str, Any], pointer: str):
    stored = _stored_identity(dac1_total)
    app = _app(StoredDatasets({stored.spec_id: stored}), FakeGraph(), FailingLLM())

    refused = _post(app, {"base": stored.spec_id, **body})

    assert refused.status_code == 400, refused.text
    assert (refused.json()["code"], refused.json()["pointer"]) == ("request_invalid", pointer)
