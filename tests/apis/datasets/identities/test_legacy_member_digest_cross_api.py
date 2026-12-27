"""Rollback coverage for the version 1 Dataset and Presentation doors."""

from __future__ import annotations

import httpx
import pytest

from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.statvar_members.digest import member_digest
from tests.apis.datasets._definition_feed import _SCOPE, _STAT_VAR_REF, _coverage_service
from tests.apis.datasets._definition_feed import _graph as _pinned_graph
from tests.apis.datasets._graph_doubles import FakeMintGraphReader
from tests.apis.datasets.doors.minting.test_definition_door import _client
from tests.apis.search.retrieval.clients.test_crs_family_member_digest import EXTRA_SV, RECALLED_SV
from tests.apis.search.retrieval.clients.test_crs_family_member_digest import run as _search_resolve
from tests.apis.search.test_resubmit_alternative_measure_axis_gap import (
    five_slot_crs_resubmit,
    measure_axis_set_resubmit,
    resubmit_over_rows,
)

_PROVIDER = "country/FRA"


_RECIPIENT = "country/KEN"


_PROVENANCE = "provenance/OECDCreditorReportingSystem"


_CSV_HEADER = (
    "STRUCTURE,STRUCTURE_ID,ACTION,variableMeasured,financingProvider,financingRecipient,unit,"
    "measurementMethod,observationPeriod,provenance,TIME_PERIOD,OBS_VALUE,scalingFactor,"
    "facetId\r\n"
)


def _real_row(dcid: str):
    index = get_index()
    return next(r for r in index.statvars if r.dcid == dcid)


def _member_arcs(dcid: str) -> dict[str, tuple[str, ...]]:
    row = _real_row(dcid)
    return {
        "typeOf": ("StatisticalVariable",),
        "populationType": (row.population_type,),
        "measuredProperty": (row.measured_property,),
        "observationProperties": ("financingProvider", "financingRecipient"),
        "constraintProperties": tuple(row.constraint_properties),
        **{prop: (value,) for prop, value in row.constraint_properties.items()},
    }


def _graph() -> FakeMintGraphReader:
    return FakeMintGraphReader(
        arcs={RECALLED_SV: _member_arcs(RECALLED_SV), EXTRA_SV: _member_arcs(EXTRA_SV)},
        labels={_PROVIDER: "France", _RECIPIENT: "Kenya"},
    )


def _sdmx_transport() -> httpx.MockTransport:
    body = _CSV_HEADER + (
        f"dataflow,DC:DF_OBS(1.0.0),I,{RECALLED_SV},{_PROVIDER},{_RECIPIENT},USD,"
        f"GrantEquivalent,NotApplicable,{_PROVENANCE},2020,1000,,facet1\r\n"
    )
    return httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            text=body,
            headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"},
        )
    )


def test_the_mints_family_digest_equals_the_digest_of_the_search_resolve_it_mints(monkeypatch):
    """Search resolves a two-member CRS family from the fixture index, and the mint is
    posted the spec that resolve minted. No fixture row dominates another, so the mint
    serves the whole family."""
    region = _search_resolve(monkeypatch)
    assert region.status == "definite"
    spec = region.specs[0]
    assert spec.resolved.shape.member_digest is not None

    client = _client(
        graph=_graph(),
        sdmx_transport=_sdmx_transport(),
        coverage=_coverage_service(
            stat_vars=(RECALLED_SV, EXTRA_SV),
            donor_role="financingProvider",
            donor=_PROVIDER,
            recipient=_RECIPIENT,
            provenance=_PROVENANCE,
        ),
    )
    definition = {
        "schema_version": 1,
        "spec_id": spec.spec_id,
        "identity": spec.definition.identity.model_dump(mode="json", exclude_none=True),
    }

    resp = client.post(
        "/api/datasets",
        json={
            "schema_version": 1,
            "input": {"kind": "spec_id", "spec_id": spec.spec_id, "definition": definition},
            "options": {"bundle": False},
        },
    )

    assert resp.status_code == 200, resp.text
    trace = resp.json()["trace"]
    assert trace["family_member_digest"] == spec.resolved.shape.member_digest
    assert trace["family_member_count"] == spec.resolved.shape.member_count == 2
    assert {entry["ref"] for entry in trace["resolved_stat_vars"]} == {
        f"dcid:{RECALLED_SV}",
        f"dcid:{EXTRA_SV}",
    }


@pytest.mark.parametrize(
    ("resubmit", "family_count"),
    [(five_slot_crs_resubmit, 1), (measure_axis_set_resubmit, 2)],
    ids=["five-slot-crs-identity", "measure-axis-set-binding"],
)
def test_a_resubmit_counts_the_family_the_members_door_counts(
    monkeypatch, resubmit, family_count: int
):
    """The answer's graph holds rows asserting slots the identity omits, which the member
    walk admits and the identity's family leaves out. The Spec counts the family it digests,
    as the members door does."""
    identity, rows = resubmit()
    region = resubmit_over_rows(monkeypatch, identity, rows)
    assert region.status == "definite", region.no_data_reason
    (spec,) = region.specs
    shape = spec.resolved.shape
    assert shape.member_digest is not None

    resp = _client(graph=FakeMintGraphReader(arcs={})).post(
        f"/api/datasets/{spec.spec_id}/members",
        json={
            "schema_version": 1,
            "definition": {
                "schema_version": 1,
                "spec_id": spec.spec_id,
                "identity": spec.definition.identity.model_dump(mode="json", exclude_none=True),
            },
        },
    )

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert (shape.member_digest, shape.member_count) == (
        body["family_member_digest"],
        body["family_member_count"],
    )
    assert shape.member_count == family_count


def test_a_one_member_mint_states_its_family_in_the_trace():
    """A `statvar_set` of one StatVar mints a pinned spec, whose family is that StatVar."""
    client = _client(graph=_pinned_graph())

    resp = client.post(
        "/api/datasets",
        json={
            "schema_version": 1,
            "input": {"kind": "statvar_set", "statvars": [_STAT_VAR_REF], "scope": _SCOPE},
            "options": {"bundle": False},
        },
    )

    assert resp.status_code == 200, resp.text
    trace = resp.json()["trace"]
    assert trace["family_member_digest"] == member_digest([_STAT_VAR_REF.removeprefix("dcid:")])
    assert trace["family_member_count"] == 1
