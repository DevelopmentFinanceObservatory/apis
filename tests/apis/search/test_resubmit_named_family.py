"""A named measure-family identity can recover its StatVar without a posted
seed. The real FinancialFlow/grantEquivalent fixture also pins shape mismatch,
empty election, and the standard-shape refusal.
"""

from __future__ import annotations

import pytest

from dfo_apis.search.models.terms.identity import BaseIdentity
from dfo_apis.search.runtime.errors import EngineInputError
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_index
from search.engine.region import promote_reread
from search.engine.region.resubmit import resolve_spec_resubmit
from search.engine.region.resubmit_request import ResubmitIdentityPayload
from tests.apis.search.support._base_identity import (
    GDP_SHAPE,
    make_base,
    make_identity,
    subject_entity,
)
from tests.apis.search.support._builders import value_slot
from tests.apis.search.support._fake_coverage import empty_coverage_snapshot
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import walk_options
from tests.fixtures import FakeGraph

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_ENTITY_DCID = "country/KEN"

_B_SHAPE = {
    "kind": "statvar_schema",
    "population_type": "FinancialFlow",
    "measured_property": "grantEquivalent",
    "stat_type": "measuredValue",
    "measurement_qualifier": "Nominal",
}
_B_SV = (
    "GrantEquivalent_FinancialFlow_Disbursement_CRSTypeOfFlow10_CRSTypeOfFinance110_"
    "CRSCooperationModalityA01_CRSPurposeCode51010_Nominal"
)
# The posted what/how slots: every constraint property _B_SV's own graph node
# declares below, financialFlowType included. It appears on both the base
# and the posted identity below, satisfying identity_edit.check_slots_declared's
# posted-covers-base requirement.
_CONSTRAINT_SLOTS = [
    value_slot("how", "crsTypeOfFlow", "crsTypeOfFlow", "CRSTypeOfFlow10"),
    value_slot("how", "crsTypeOfFinance", "crsTypeOfFinance", "CRSTypeOfFinance110"),
    value_slot(
        "how", "crsCooperationModality", "crsCooperationModality", "CRSCooperationModalityA01"
    ),
    value_slot("how", "crsPurpose", "crsPurpose", "CRSPurposeCode51010"),
    value_slot("how", "financialFlowType", "financialFlowType", "Disbursement"),
]
_CONSTRAINT_PROPS = (
    "financialFlowType",
    "crsTypeOfFlow",
    "crsTypeOfFinance",
    "crsCooperationModality",
    "crsPurpose",
)
_CONSTRAINT_VALUES = {
    "financialFlowType": "Disbursement",
    "crsTypeOfFlow": "CRSTypeOfFlow10",
    "crsTypeOfFinance": "CRSTypeOfFinance110",
    "crsCooperationModality": "CRSCooperationModalityA01",
    "crsPurpose": "CRSPurposeCode51010",
}


def _sv_arcs(
    *, measured_property: str = "grantEquivalent", stat_type: str = "measuredValue"
) -> dict:
    return {
        "typeOf": {"nodes": [{"dcid": "StatisticalVariable"}]},
        "name": {"nodes": [{"value": _B_SV}]},
        "populationType": {"nodes": [{"dcid": "FinancialFlow"}]},
        "measuredProperty": {"nodes": [{"dcid": measured_property}]},
        "statType": {"nodes": [{"dcid": stat_type}]},
        "measurementQualifier": {"nodes": [{"dcid": "Nominal"}]},
        "constraintProperties": {"nodes": [{"dcid": p} for p in _CONSTRAINT_PROPS]},
        **{p: {"nodes": [{"dcid": v}]} for p, v in _CONSTRAINT_VALUES.items()},
    }


def _graph(*, sv_arcs: dict | None = None) -> FakeGraph:
    nodes = {
        _ENTITY_DCID: {"label": "Kenya", "type": "Country"},
        _B_SV: {
            "label": "test grant equivalent named-family member",
            "type": "StatisticalVariable",
            "arcs": sv_arcs if sv_arcs is not None else _sv_arcs(),
        },
        **{dcid: {"label": dcid} for dcid in (*_CONSTRAINT_PROPS, *_CONSTRAINT_VALUES.values())},
    }
    obs = {
        f"{_B_SV}|{_ENTITY_DCID}": [
            # No `provenanceId`: the member's facet is its code-index dataset's
            # (`fixtures.provenance.facet_provenance`), the one a resubmit reads it from.
            {"earliestDate": "2020", "latestDate": "2020", "obsCount": 1}
        ]
    }
    return FakeGraph(nodes=nodes, obs=obs)


def _b_identity(slots: list = _CONSTRAINT_SLOTS) -> tuple[str, BaseIdentity]:
    entities = [subject_entity(_ENTITY_DCID)]
    return make_base(_B_SHAPE, slots, entities=entities)


def test_named_family_round_trip_with_no_seed():
    """Recover the named-family member without a posted seed."""
    _spec_id, identity = _b_identity()
    inp = ResubmitIdentityPayload(identity=identity)
    region = resolve_spec_resubmit(
        identity_version="spec1",
        inp=inp,
        graph=_graph(),
        sdmx=FakeSdmxClient(),
        coverage=empty_coverage_snapshot(),
        options=walk_options(_graph()),
    )
    assert region.status == "definite"
    assert [sv.ref.ref for sv in region.specs[0].resolved.members] == [_B_SV]


def test_a_standard_identity_declaring_none_of_its_members_constraints_answers_no_data():
    """A catch-all identity elects its members by the graph walk. GDP's members each assert
    `activitySource`, which the identity does not declare, so no member answers."""
    entities = [subject_entity(_ENTITY_DCID)]
    inp = ResubmitIdentityPayload(identity=make_identity(GDP_SHAPE, entities=entities))
    region = resolve_spec_resubmit(
        identity_version="spec1",
        inp=inp,
        graph=_graph(),
        sdmx=FakeSdmxClient(),
        coverage=empty_coverage_snapshot(),
        options=walk_options(_graph()),
    )
    assert (region.status, region.no_data_reason) == ("no_data", "no_matching_slice")


def test_recovered_member_disagreeing_with_posted_shape_raises_shape_mismatch():
    """Recovered arcs that disagree with the posted five-tuple raise
    `shape_mismatch`."""
    _spec_id, identity = _b_identity()
    inp = ResubmitIdentityPayload(identity=identity)
    graph = _graph(sv_arcs=_sv_arcs(stat_type="medianValue"))
    with pytest.raises(EngineInputError) as exc_info:
        resolve_spec_resubmit(
            identity_version="spec1",
            inp=inp,
            graph=graph,
            sdmx=FakeSdmxClient(),
            coverage=empty_coverage_snapshot(),
            options=walk_options(graph),
        )
    assert exc_info.value.code == "shape_mismatch"


def test_named_family_with_no_recoverable_members_refuses_as_no_data():
    """A constraint combination with no indexed member returns no_data."""
    bogus_slots = [
        value_slot("how", "crsTypeOfFlow", "crsTypeOfFlow", "CRSTypeOfFlow10"),
        value_slot("how", "crsTypeOfFinance", "crsTypeOfFinance", "CRSTypeOfFinance110"),
        value_slot(
            "how",
            "crsCooperationModality",
            "crsCooperationModality",
            "CRSCooperationModalityA01",
        ),
        value_slot("how", "crsPurpose", "crsPurpose", "NoSuchPurposeCode"),
        value_slot("how", "financialFlowType", "financialFlowType", "Disbursement"),
    ]
    _spec_id, identity = _b_identity(bogus_slots)
    inp = ResubmitIdentityPayload(identity=identity)
    region = resolve_spec_resubmit(
        identity_version="spec1",
        inp=inp,
        graph=_graph(),
        sdmx=FakeSdmxClient(),
        coverage=empty_coverage_snapshot(),
        options=walk_options(_graph()),
    )
    assert region.status == "no_data"


def test_named_family_with_an_empty_election_answers_no_data_beside_a_posted_seed(monkeypatch):
    """If election returns no rows, the posted seed does not stand in for the family. The
    test patches only recovery's index; validation sees the real family."""
    real_index = get_index()
    empty_statvars_index = CodeIndex(
        stamp=real_index.stamp,
        declarations=real_index.declarations.values(),
        codes=real_index.codes,
        statvars=(),
        datasets=real_index.datasets.values(),
    )
    monkeypatch.setattr(promote_reread, "get_index", lambda: empty_statvars_index)
    _spec_id, identity = _b_identity()
    inp = ResubmitIdentityPayload(
        identity=identity,
    )
    region = resolve_spec_resubmit(
        identity_version="spec1",
        inp=inp,
        graph=_graph(),
        sdmx=FakeSdmxClient(),
        coverage=empty_coverage_snapshot(),
        options=walk_options(_graph()),
    )
    assert region.status == "no_data"
    assert region.no_data_reason == "variable_not_resolved"


def test_named_family_whose_index_family_holds_no_row_answers_no_matching_slice(monkeypatch):
    """An election that settles values but whose index family reads no row, as when the
    family's dataset election refuses (`shape_member_facts`), answers `no_matching_slice`,
    where the mint refuses `spec_not_exportable`."""
    monkeypatch.setattr(promote_reread, "shape_member_facts", lambda shape, query: ({}, True))
    _spec_id, identity = _b_identity()
    region = resolve_spec_resubmit(
        identity_version="spec1",
        inp=ResubmitIdentityPayload(identity=identity),
        graph=_graph(),
        sdmx=FakeSdmxClient(),
        coverage=empty_coverage_snapshot(),
        options=walk_options(_graph()),
    )
    assert (region.status, region.no_data_reason) == ("no_data", "no_matching_slice")
