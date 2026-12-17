"""Text-recognised provenance reaches each candidate's slots the query reads.

The alternate settles the bind reply on its own shape as the elected shape does
(`phase_election.settle_shape`), so it binds the ODA flow and standard-grant finance the
query reads, which report `text_recognized`, and every other value it binds reports
`binder`. Its family holds an ODA member, `_EXTRA_SV1`, beside the recalled flow-30
member.
"""

from __future__ import annotations

import asyncio

import pytest

from dfo_apis.search.binding.binders.base import Binder
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.reading.model_reads.quantity_read import QuantityOutput
from dfo_apis.search.resolve.election import phase_election
from dfo_apis.search.resolve.parts import pipeline_phases
from dfo_apis.search.resolve.parts.pipeline import resolve_variable
from tests.apis.search.binding.test_candidates_member_count_ordering import (
    EXTRA_SV1,
    MEAS_PROP_1,
    MEAS_QUAL_1,
    POP_TYPE_1,
    RECALLED_SV1,
    SHAPE1_BOUND_PROPS,
    STAT_TYPE_1,
    real_row,
    sv_node,
)
from tests.apis.search.resolve.parts.test_qualifier_suppression_and_provenance import (
    E2E_KEN_DCID,
    E2E_SV_DCID,
    e2e_sv_arcs,
)
from tests.apis.search.support._binders import ReplyBinder, elected_reply
from tests.apis.search.support._fake_coverage import empty_coverage_snapshot
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._quantity import NO_QUANTITY
from tests.fixtures import FakeGraph, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


QUERY = "ODA standard grants"
# A noun naming data itself (`function_words.DATA_WORDS`): it registers no code-row
# synonym in the real index, so match_qualifiers admits nothing for this text -- the same
# two shapes recalled, with no forced binding -- and every answer reads it.
NEUTRAL_QUERY = "indicators"

_recalled1_row = real_row(RECALLED_SV1)

_NODES = {
    E2E_KEN_DCID: {"label": "Kenya", "type": "Country"},
    E2E_SV_DCID: {
        "label": "test grant equivalent flow",
        "type": "StatisticalVariable",
        "arcs": e2e_sv_arcs(),
    },
    "CRSTypeOfFlow10": {"label": "ODA"},
    "CRSTypeOfFinance110": {"label": "standard grant"},
    "CRSCooperationModalityA02": {"label": "test cooperation modality"},
    RECALLED_SV1: sv_node(
        RECALLED_SV1,
        pop_type=POP_TYPE_1,
        meas_prop=MEAS_PROP_1,
        stat_type=STAT_TYPE_1,
        meas_qual=MEAS_QUAL_1,
        constraint_props=list(SHAPE1_BOUND_PROPS),
    ),
    # The alternate's ODA member: the query reads CRS flow 10, which the recalled flow-30
    # representative does not state.
    EXTRA_SV1: {"label": "test ODA sibling", "type": "StatisticalVariable"},
    # standard_bindings_from_arcs' own "value" bindings need each bound value
    # dcid to resolve too (build_slot falls back to unbound otherwise).
    **{
        v: {"label": v}
        for p, v in _recalled1_row.constraint_properties.items()
        if p in SHAPE1_BOUND_PROPS
    },
}

_OBS = {
    f"{E2E_SV_DCID}|{E2E_KEN_DCID}": [
        {"earliestDate": "2020", "latestDate": "2020", "obsCount": 3}
    ],
    f"{RECALLED_SV1}|{E2E_KEN_DCID}": [
        {"earliestDate": "2020", "latestDate": "2020", "obsCount": 3}
    ],
    f"{EXTRA_SV1}|{E2E_KEN_DCID}": [{"earliestDate": "2020", "latestDate": "2020", "obsCount": 3}],
}


class ElectShape0AlsoPlausibleShape1LLM:
    """Elect the CRS shape, leave its forced axes to admission, and mark the financial-obligation
    shape as plausible.
    """

    async def generate_structured(self, *, prompt, system, schema):
        if schema is QuantityOutput:
            return NO_QUANTITY
        assert schema.__name__ == "_UniversalBindOutput"
        return elected_reply(
            0,
            bindings=[
                SlotBindingDraft(
                    axis="how",
                    property_dcid="crsCooperationModality",
                    kind="value",
                    value_dcids=["CRSCooperationModalityA02"],
                )
            ],
            also_plausible=[1],
        ), None


class _ExplicitBindNoAdmissionLLM:
    """Draft the same values directly, without qualifier admission."""

    async def generate_structured(self, *, prompt, system, schema):
        if schema is QuantityOutput:
            return NO_QUANTITY
        assert schema.__name__ == "_UniversalBindOutput"
        return elected_reply(
            0,
            bindings=[
                SlotBindingDraft(
                    axis="what",
                    property_dcid="crsTypeOfFlow",
                    kind="value",
                    value_dcids=["CRSTypeOfFlow10"],
                ),
                SlotBindingDraft(
                    axis="what",
                    property_dcid="crsTypeOfFinance",
                    kind="value",
                    value_dcids=["CRSTypeOfFinance110"],
                ),
                SlotBindingDraft(
                    axis="how",
                    property_dcid="crsCooperationModality",
                    kind="value",
                    value_dcids=["CRSCooperationModalityA02"],
                ),
            ],
            also_plausible=[1],
        ), None


def _graph(query: str) -> FakeGraph:
    detect = {query: {"svs": [E2E_SV_DCID, RECALLED_SV1], "cosine_scores": [0.9, 0.85]}}
    return FakeGraph(nodes=_NODES, detect=detect, resolve={"Kenya": E2E_KEN_DCID}, obs=_OBS)


def run(query: str, llm, *, binder: Binder | None = None):
    graph = _graph(query)
    return asyncio.run(
        resolve_variable(
            query,
            entities=["Kenya"],
            date_request=None,
            detect_query=query,
            role_query=query,
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            sdmx=FakeSdmxClient(observations={}, availability={}),
            binder=binder,
            llm=llm,
            base_timing={},
            coverage=empty_coverage_snapshot(),
        )
    )


def _spec_for(specs, sv_dcid: str):
    return next(
        spec for spec in specs if any(sv.ref.ref == sv_dcid for sv in spec.resolved.members)
    )


def _filter_for(spec, prop: str):
    return next(
        f
        for f in spec.resolved.trace.slot_filters
        if f.key.property is not None and f.key.property.ref == prop
    )


def test_each_candidate_reports_text_recognized_on_the_slots_the_query_reads():
    """The elected candidate's forced filters report `text_recognized`, and so do the
    alternate's slots it binds as the query reads them. Its other bound slots report
    `binder`.
    """
    result = run(QUERY, ElectShape0AlsoPlausibleShape1LLM(), binder=ReplyBinder())
    assert result.status == "candidates"
    assert result.admitted_qualifier_phrases == frozenset({"oda", "standard grants"})

    elected = _spec_for(result.specs, E2E_SV_DCID)
    alt = _spec_for(result.specs, EXTRA_SV1)

    assert _filter_for(elected, "crsTypeOfFlow").provenance == "text_recognized"
    assert _filter_for(elected, "crsTypeOfFinance").provenance == "text_recognized"
    assert _filter_for(elected, "crsCooperationModality").provenance == "binder"

    alt_finance = _filter_for(alt, "crsTypeOfFinance")
    assert alt_finance.provenance == "text_recognized"
    assert [ref.ref for ref in alt_finance.refs] == ["CRSTypeOfFinance110"]
    alt_flow = _filter_for(alt, "crsTypeOfFlow")
    assert alt_flow.provenance == "text_recognized"
    assert [ref.ref for ref in alt_flow.refs] == ["CRSTypeOfFlow10"]
    assert _filter_for(alt, "crsPurpose").provenance == "binder"


def test_elected_candidate_carries_measure_elected_alt_does_not():
    """The elected candidate carries measure-election provenance. The alternate carries
    none.

    The fixture sets `measure_elected_properties` directly to isolate propagation.
    """

    _orig_settle = phase_election._phase_settle
    _orig_phases = pipeline_phases._PHASES

    async def _settle_and_force_election(state):
        outcome = await _orig_settle(state)
        state.measure_elected_properties = frozenset({"financialFlowType"})
        return outcome

    # `resolve_variable` iterates `_PHASES`, so replace the tuple entry.
    pipeline_phases._PHASES = tuple(
        _settle_and_force_election if phase is _orig_settle else phase for phase in _orig_phases
    )
    try:
        result = run(QUERY, ElectShape0AlsoPlausibleShape1LLM(), binder=ReplyBinder())
    finally:
        pipeline_phases._PHASES = _orig_phases

    assert result.status == "candidates"

    elected = _spec_for(result.specs, E2E_SV_DCID)
    alt = _spec_for(result.specs, EXTRA_SV1)

    assert _filter_for(elected, "financialFlowType").provenance == "measure_elected"
    assert all(f.provenance != "measure_elected" for f in alt.resolved.trace.slot_filters)


def test_spec_id_is_byte_identical_with_and_without_admission_on_this_path():
    """The elected candidate has the same spec identity with or without admission provenance."""
    forced = _spec_for(run(QUERY, ElectShape0AlsoPlausibleShape1LLM()).specs, E2E_SV_DCID)
    drafted = _spec_for(run(NEUTRAL_QUERY, _ExplicitBindNoAdmissionLLM()).specs, E2E_SV_DCID)
    assert forced.spec_id == drafted.spec_id
    assert forced.definition.identity == drafted.definition.identity
    assert _filter_for(forced, "crsTypeOfFlow").provenance == "text_recognized"
    assert _filter_for(drafted, "crsTypeOfFlow").provenance == "binder"
