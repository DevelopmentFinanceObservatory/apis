"""`member_count` reports the resolved population and sorts candidates broadest first. Both shapes
recall one member, so recall counts cannot produce this order.
"""

from __future__ import annotations

import asyncio

import pytest

from dfo_apis.search.binding.binders.base import Binder
from dfo_apis.search.binding.stated_words_read import StatedWordsOutput
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_data_tools.indexes.code_index.model.shared import get_index
from search.engine.region.pipeline import resolve_variable
from tests.apis.search.support._binders import ReplyBinder, elected_reply
from tests.apis.search.support._fake_coverage import empty_coverage_snapshot
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._replies import NO_RATING
from tests.fixtures import FakeGraph, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_QUERY = (
    "grant equivalent disbursements, financial obligation commitments, and a fabricated "
    "test measure, to Kenya"
)
_KEN_DCID = "country/KEN"

_POP_TYPE_0 = "FinancialFlow"
_MEAS_PROP_0 = "grantEquivalent"
_STAT_TYPE_0 = "measuredValue"
_MEAS_QUAL_0 = "Nominal"

_RECALLED_SV0 = (
    "GrantEquivalent_FinancialFlow_Disbursement_CRSTypeOfFlow10_CRSTypeOfFinance110_"
    "CRSCooperationModalityA02_CRSPurposeCode11110_Nominal"
)
_EXTRA_SV0 = (
    "GrantEquivalent_FinancialFlow_Disbursement_CRSTypeOfFlow10_CRSTypeOfFinance110_"
    "CRSCooperationModalityB01_CRSPurposeCode12110_Nominal"
)
_PROP_PURPOSE = "crsPurpose"
# The purpose the reply drafts, which the members of the alternate hold too.
_EXTRA_PURPOSE = "CRSPurposeCode12110"

POP_TYPE_1 = "FinancialObligation"
MEAS_PROP_1 = "amount"
STAT_TYPE_1 = "measuredValue"
MEAS_QUAL_1 = "Nominal"

RECALLED_SV1 = (
    "Amount_FinancialObligation_Commitment_CRSTypeOfFlow30_CRSTypeOfFinance110_"
    "CRSCooperationModalityA02_CRSPurposeCode12110_Nominal"
)
EXTRA_SV1 = (
    "Amount_FinancialObligation_Commitment_CRSTypeOfFlow10_CRSTypeOfFinance110_"
    "CRSCooperationModalityA02_CRSPurposeCode12110_Nominal"
)
# Omitting crsTypeOfFlow's value arc leaves it unbound, so the differing sibling stays eligible.
SHAPE1_BOUND_PROPS = (
    "crsCooperationModality",
    _PROP_PURPOSE,
    "crsTypeOfFinance",
    "financialObligationType",
)

_POP_TYPE_2 = "TestBarePopulation"
_MEAS_PROP_2 = "testBareMeasure"
_STAT_TYPE_2 = "measuredValue"
_MEAS_QUAL_2 = "Nominal"
_BARE_SV2 = "TestBareMeasure_TestBarePopulation_Nominal"


def real_row(dcid: str):
    index = get_index()
    return next(r for r in index.statvars if r.dcid == dcid)


def sv_node(
    dcid: str,
    *,
    pop_type: str,
    meas_prop: str,
    stat_type: str,
    meas_qual: str,
    constraint_props: list[str],
) -> dict:
    row = real_row(dcid)
    return {
        "label": dcid,
        "type": "StatisticalVariable",
        "arcs": {
            "typeOf": {"nodes": [{"dcid": "StatisticalVariable"}]},
            "name": {"nodes": [{"value": dcid}]},
            "populationType": {"nodes": [{"dcid": pop_type}]},
            "measuredProperty": {"nodes": [{"dcid": meas_prop}]},
            "statType": {"nodes": [{"dcid": stat_type}]},
            "measurementQualifier": {"nodes": [{"dcid": meas_qual}]},
            # The member lists every key of its index row, so the index decides its family; only
            # `constraint_props` have a value arc.
            "constraintProperties": {"nodes": [{"dcid": p} for p in row.constraint_properties]},
            **{p: {"nodes": [{"dcid": row.constraint_properties[p]}]} for p in constraint_props},
        },
    }


def _synthetic_sv_node(
    dcid: str, *, label: str, pop_type: str, meas_prop: str, stat_type: str, meas_qual: str
) -> dict:
    return {
        "label": label,
        "type": "StatisticalVariable",
        "arcs": {
            "typeOf": {"nodes": [{"dcid": "StatisticalVariable"}]},
            "name": {"nodes": [{"value": label}]},
            "populationType": {"nodes": [{"dcid": pop_type}]},
            "measuredProperty": {"nodes": [{"dcid": meas_prop}]},
            "statType": {"nodes": [{"dcid": stat_type}]},
            "measurementQualifier": {"nodes": [{"dcid": meas_qual}]},
            "constraintProperties": {"nodes": []},
        },
    }


_recalled1_row = real_row(RECALLED_SV1)

_NODES = {
    _KEN_DCID: {"label": "Kenya", "type": "Country"},
    _RECALLED_SV0: sv_node(
        _RECALLED_SV0,
        pop_type=_POP_TYPE_0,
        meas_prop=_MEAS_PROP_0,
        stat_type=_STAT_TYPE_0,
        meas_qual=_MEAS_QUAL_0,
        constraint_props=list(real_row(_RECALLED_SV0).constraint_properties),
    ),
    _EXTRA_SV0: {"label": "test index-only sibling 0", "type": "StatisticalVariable"},
    _EXTRA_PURPOSE: {"label": "CRS purpose 12110"},
    RECALLED_SV1: sv_node(
        RECALLED_SV1,
        pop_type=POP_TYPE_1,
        meas_prop=MEAS_PROP_1,
        stat_type=STAT_TYPE_1,
        meas_qual=MEAS_QUAL_1,
        constraint_props=list(SHAPE1_BOUND_PROPS),
    ),
    EXTRA_SV1: {"label": "test index-only sibling 1", "type": "StatisticalVariable"},
    # Each bound value dcid must resolve too, or `build_slot` falls back to unbound.
    **{
        v: {"label": v}
        for p, v in _recalled1_row.constraint_properties.items()
        if p in SHAPE1_BOUND_PROPS
    },
    # The query names this reading's words, so its nomination is a rival (status rule 2(b)).
    _BARE_SV2: _synthetic_sv_node(
        _BARE_SV2,
        label="Fabricated test measure",
        pop_type=_POP_TYPE_2,
        meas_prop=_MEAS_PROP_2,
        stat_type=_STAT_TYPE_2,
        meas_qual=_MEAS_QUAL_2,
    ),
}

_DETECT = {
    _QUERY: {
        "svs": [_RECALLED_SV0, RECALLED_SV1, _BARE_SV2],
        "cosine_scores": [0.9, 0.85, 0.8],
    }
}

_OBS = {
    f"{_EXTRA_SV0}|{_KEN_DCID}": [{"earliestDate": "2020", "latestDate": "2020", "obsCount": 3}],
    f"{EXTRA_SV1}|{_KEN_DCID}": [{"earliestDate": "2020", "latestDate": "2020", "obsCount": 3}],
    f"{_BARE_SV2}|{_KEN_DCID}": [{"earliestDate": "2020", "latestDate": "2020", "obsCount": 3}],
}


class _ChooseShape0AlsoPlausibleShapes12LLM:
    async def generate_structured(self, *, prompt, system, schema):
        if schema is StatedWordsOutput:
            return NO_RATING
        assert schema.__name__ == "_UniversalBindOutput"
        return elected_reply(
            0,
            bindings=[
                SlotBindingDraft(
                    axis="how",
                    property_dcid=_PROP_PURPOSE,
                    kind="value",
                    value_dcids=[_EXTRA_PURPOSE],
                )
            ],
            also_plausible=[1, 2],
        ), None


def _run(*, binder: Binder | None = None):
    graph = FakeGraph(nodes=_NODES, detect=_DETECT, resolve={"Kenya": _KEN_DCID}, obs=_OBS)
    return asyncio.run(
        resolve_variable(
            _QUERY,
            identity_version="spec1",
            entities=["Kenya"],
            date_request=None,
            detect_query=_QUERY,
            role_query=_QUERY,
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            sdmx=FakeSdmxClient(observations={}, availability={}),
            binder=binder,
            llm=_ChooseShape0AlsoPlausibleShapes12LLM(),
            base_timing={},
            coverage=empty_coverage_snapshot(),
        )
    )


def _spec_for(specs, sv_dcid: str):
    return next(
        spec for spec in specs if any(sv.ref.ref == sv_dcid for sv in spec.resolved.members)
    )


def test_broad_candidate_reports_its_real_population_in_menu_order():
    result = _run(binder=ReplyBinder())
    assert result.status == "candidates"
    specs = result.specs
    assert len(specs) == 3

    broad_spec = _spec_for(specs, EXTRA_SV1)
    narrow_spec = _spec_for(specs, _BARE_SV2)

    broad_count = broad_spec.resolved.shape.member_count
    narrow_count = narrow_spec.resolved.shape.member_count

    held = [
        row
        for row in get_index().statvars
        if (row.population_type, row.measured_property, row.stat_type)
        == (POP_TYPE_1, MEAS_PROP_1, STAT_TYPE_1)
        and row.measurement_qualifier == MEAS_QUAL_1
        and row.constraint_properties.get(_PROP_PURPOSE) == _EXTRA_PURPOSE
        and row.constraint_properties.get("financialObligationType") == "Commitment"
        and row.datasets == ("provenance/OECDCreditorReportingSystem",)
    ]
    assert broad_count == len(held) > 2
    assert narrow_count == 1
    assert broad_count > narrow_count

    assert specs.index(broad_spec) < specs.index(narrow_spec), (
        "menu order: the candidate ranked first on the menu comes first"
    )


def test_non_indexed_candidate_reports_the_same_count_as_before():
    result = _run()
    assert result.status == "candidates"
    bare_spec = _spec_for(result.specs, _BARE_SV2)
    assert bare_spec.resolved.shape.member_count == 1
