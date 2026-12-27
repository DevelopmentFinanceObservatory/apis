"""Legacy HTTP assertions retained for rollback."""

import json

import pytest
from fastapi.testclient import TestClient

import dfo_apis.search.families.values.bound_values as bound_values_module
import dfo_apis.search.families.values.measure_election as measure_election_module
import dfo_apis.search.families.values.measure_families as measure_families_module
import dfo_apis.search.families.values.walked_members as walked_members_module
import search.engine.region.promote_reread as promote_reread_module
import tests.apis.search.test_slot_expansion_wire as shared
from dfo_apis.search.models.request import ResubmitIdentityPayload
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
    IdentityBindingUnbound,
    IdentityBindingValue,
)
from dfo_data_tools.indexes.series_coverage.schema import RoleNames
from tests.apis.search.support._fake_coverage import patch_coverage
from tests.apis.search.support._harness import member_walk_reader
from tests.apis.search.support._search_app import search_app
from tests.apis.search.test_slot_expansion_wire import (
    _CRS_SV,
    _DESTINATION,
    _HEALTH,
    _MALARIA_CONTROL,
    _crs_graph,
    _crs_identity,
    _crs_sdmx,
    _index_carrying_the_fixture_family,
)
from tests.fixtures import FakeLLM, make_resolver

pytestmark = shared.pytestmark


class TestResubmitDoorWiresExpansion:
    def test_a_hierarchical_binding_carries_expansion_on_the_wire(self, monkeypatch):
        """The Health parent binding expands to descendants on the wire.

        The member also asserts Health so resubmit seed validation accepts it.
        """
        resp = _resolve_response(
            monkeypatch,
            member_crs_purpose=_HEALTH,
            posted_identity=_crs_identity(crs_purpose_binding=IdentityBindingValue(ref=_HEALTH)),
        )
        assert resp.status_code == 200, resp.text
        part = resp.json()["parts"][0]
        assert part["status"] == "definite"
        spec = part["spec"]

        crs_slot = next(
            s
            for s in spec["resolved"]["slots"]
            if s["key"].get("property") is not None and s["key"]["property"]["ref"] == "crsPurpose"
        )
        added_dcids = {ref["ref"] for ref in crs_slot["expansion"]["added"]}
        assert _MALARIA_CONTROL in added_dcids
        assert _HEALTH not in added_dcids  # Expansion metadata lists descendants only.

    def test_an_unbound_crs_slot_carries_no_expansion(self, monkeypatch):
        """An unbound CRS slot has no expansion on the wire."""
        resp = _resolve_response(
            monkeypatch,
            member_crs_purpose=_MALARIA_CONTROL,
            posted_identity=_crs_identity(crs_purpose_binding=IdentityBindingUnbound()),
        )
        assert resp.status_code == 200, resp.text
        part = resp.json()["parts"][0]
        assert part["status"] == "definite"
        spec = part["spec"]

        for slot in spec["resolved"]["slots"]:
            assert slot.get("expansion") is None


class TestResubmitDoorWiresSummable:
    """The resubmit door serves `summable` on a CRS slot and leaves spec identity alone."""

    @pytest.mark.parametrize(
        ("binding", "member_crs_purpose", "recorded_spec_id"),
        [
            (IdentityBindingValue(ref=_HEALTH), _HEALTH, "spec_bb3b6cb4582ebab1672d76ad80e2ab52"),
            (IdentityBindingUnbound(), _MALARIA_CONTROL, "spec_1059c7ee5ad0e0a209a4a025d1413cbf"),
        ],
        ids=["value", "unbound"],
    )
    def test_a_crs_purpose_slot_reads_summable_and_the_spec_id_is_unchanged(
        self, monkeypatch, binding, member_crs_purpose, recorded_spec_id
    ):
        edited = _index_carrying_the_fixture_family(member_crs_purpose=member_crs_purpose)
        # The identity names the fixture dataset's family, which the resubmit elects again
        # when it re-reads the members.
        for module in (
            bound_values_module,
            measure_election_module,
            measure_families_module,
            walked_members_module,
            promote_reread_module,
        ):
            monkeypatch.setattr(module, "get_index", lambda: edited)
        resp = _resolve_response(
            monkeypatch,
            member_crs_purpose=member_crs_purpose,
            posted_identity=_crs_identity(crs_purpose_binding=binding),
        )
        assert resp.status_code == 200, resp.text
        spec = resp.json()["parts"][0]["spec"]

        crs_slot = next(
            s
            for s in spec["resolved"]["slots"]
            if s["key"].get("property") is not None and s["key"]["property"]["ref"] == "crsPurpose"
        )
        assert crs_slot["summable"] is True
        assert spec["spec_id"] == recorded_spec_id
        assert "summable" not in json.dumps(spec["definition"])

    def test_a_slot_of_a_family_the_index_does_not_resolve_reads_not_summable(self, monkeypatch):
        resp = _resolve_response(
            monkeypatch,
            member_crs_purpose=_HEALTH,
            posted_identity=_crs_identity(crs_purpose_binding=IdentityBindingValue(ref=_HEALTH)),
        )
        assert resp.status_code == 200, resp.text
        spec = resp.json()["parts"][0]["spec"]

        assert [slot["summable"] for slot in spec["resolved"]["slots"]] == [False] * len(
            spec["resolved"]["slots"]
        )


def _resolve_response(monkeypatch, *, member_crs_purpose: str, posted_identity: BaseIdentity):
    _auto_coverage_index_1 = patch_coverage(
        monkeypatch,
        [(_CRS_SV, "f1", "country/FRA", _DESTINATION, [2015, 2016, 2017, 2018, 2019])],
        role_names={_CRS_SV: RoleNames(donor="financingProvider", recipient="financingRecipient")},
    )
    graph = _crs_graph(crs_purpose=member_crs_purpose)
    sdmx = _crs_sdmx()
    client = TestClient(
        search_app(
            graph=graph,
            resolver=make_resolver(graph),
            llm=FakeLLM(),
            sdmx=sdmx,
            materialise_graph=member_walk_reader(graph),
        ),
        raise_server_exceptions=False,
    )
    resubmit_input = ResubmitIdentityPayload(identity=posted_identity)
    return client.post(
        "/api/search/resolve",
        json={
            "input": {
                "kind": "dataset_resubmit",
                "entries": [
                    {
                        "entry_kind": "identity",
                        "variable_text": "CRS purpose members",
                        **resubmit_input.model_dump(mode="json", exclude_none=True),
                    }
                ],
            }
        },
    )
