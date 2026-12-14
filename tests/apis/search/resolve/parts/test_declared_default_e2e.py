"""The declared flow default stamps ``CRSTypeOfFlow10`` as ``declared_default`` (#968).

The fixture uses a fixture-index CRS StatVar.
Omitting "ODA" from the query leaves the flow slot open for the default."""

from __future__ import annotations

import asyncio

import pytest

from dfo_apis.search.binding.binders.gemini.binder import GeminiBinder
from dfo_apis.search.binding.stated_words_read import StatedWordsOutput
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.models.doors.response import NoDataPart
from dfo_apis.search.reading.model_reads.extract import Extraction
from dfo_apis.search.reading.model_reads.extracted import ExtractedEntity
from dfo_apis.search.reading.model_reads.quantity_read import QuantityOutput
from dfo_apis.search.resolve.parts.pipeline import resolve_variable
from tests.apis.search.resolve.parts.test_qualifier_suppression_and_provenance import (
    E2E_SV_DCID,
    e2e_graph_for,
)
from tests.apis.search.support._binders import RatingBinder, elected_reply
from tests.apis.search.support._fake_coverage import empty_coverage_snapshot
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import make_request, offline_resolve
from tests.apis.search.support._quantity import NO_QUANTITY, NO_RATING
from tests.fixtures import make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_QUERY = "standard grants"


class _FlowOpenLLM:
    """Elects the sole shape and leaves ``crsTypeOfFlow`` unbound.

    ``crsTypeOfFinance`` is eligible for text recognition."""

    async def generate_structured(self, *, prompt, system, schema):
        if schema is StatedWordsOutput:
            return NO_RATING
        if schema is QuantityOutput:
            return NO_QUANTITY
        assert schema.__name__ == "_UniversalBindOutput"
        return elected_reply(
            0,
            bindings=[
                SlotBindingDraft(
                    axis="how", property_dcid="crsTypeOfFlow", kind="unbound", value_dcids=[]
                )
            ],
            also_plausible=[],
        ), None


# The fixture's member measures grant equivalents, which count ODA as CRS flows 10 and 60
# (`dfo_data_tools.indexes.code_index.model.scope_conventions.BASIS_MEASURES`), so the ODA default binds both.
_GE_ODA_FLOWS = ["CRSTypeOfFlow10", "CRSTypeOfFlow60"]


def filter_for(spec, prop: str):
    return next(
        f
        for f in spec.resolved.trace.slot_filters
        if f.key.property is not None and f.key.property.ref == prop
    )


def test_grants_question_with_no_flow_type_defaults_crs_type_of_flow_to_oda():
    graph = e2e_graph_for(_QUERY)

    result = asyncio.run(
        resolve_variable(
            _QUERY,
            entities=["Kenya"],
            date_request=None,
            detect_query=_QUERY,
            role_query=_QUERY,
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            sdmx=FakeSdmxClient(observations={}, availability={}),
            llm=_FlowOpenLLM(),
            base_timing={},
            coverage=empty_coverage_snapshot(),
        )
    )

    assert result.status == "definite"
    spec = result.specs[0]

    # The default provenance is carried on the flow filter.
    flow_filter = filter_for(spec, "crsTypeOfFlow")
    assert flow_filter.binding_kind == "set"
    assert [ref.ref for ref in flow_filter.refs] == _GE_ODA_FLOWS
    assert flow_filter.provenance == "declared_default"

    # The default leaves text-recognised finance provenance unchanged.
    finance_filter = filter_for(spec, "crsTypeOfFinance")
    assert finance_filter.provenance == "text_recognized"


def test_a_flow_type_named_in_text_keeps_its_own_binding_not_the_default():
    """Naming "ODA" binds the flow through text recognition."""
    query = "ODA standard grants"
    graph = e2e_graph_for(query)

    result = asyncio.run(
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
            llm=_FlowOpenLLM(),
            base_timing={},
            coverage=empty_coverage_snapshot(),
        )
    )

    assert result.status == "definite"
    spec = result.specs[0]
    flow_filter = filter_for(spec, "crsTypeOfFlow")
    assert flow_filter.provenance == "text_recognized"


def test_non_concessional_aid_still_refuses_qualifier_not_bound():
    """Unsupported "non-concessional" text triggers ``qualifier_not_bound`` even when the
    declared flow default applies."""
    query = "non-concessional aid to Kenya"
    graph = e2e_graph_for(query)

    result = asyncio.run(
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
            llm=_FlowOpenLLM(),
            base_timing={},
            coverage=empty_coverage_snapshot(),
        )
    )

    assert result.status == "no_data"
    assert result.no_data_reason == "qualifier_not_bound"


class _ExtractFlowOpenLLM(_FlowOpenLLM):
    """Adds scripted raw-text extraction of Kenya and the requested variables."""

    def __init__(self, variables: list[str]) -> None:
        self._variables = variables

    async def generate_structured(self, *, prompt, system, schema):
        if schema.__name__ == "Extraction":
            return Extraction(
                kind="resolution",
                variables=self._variables,
                entities=[ExtractedEntity(text="Kenya")],
                dates=[],
                dropped_qualifiers=[],
            ), None
        return await super().generate_structured(prompt=prompt, system=system, schema=schema)


def _flow_filters(response) -> list:
    return [
        filter_for(part.spec, "crsTypeOfFlow") for part in response.parts if part.spec is not None
    ]


def test_single_variable_raw_query_naming_aid_defaults_the_flow_type():
    """A single extracted variable lets the default match "aid" in the raw query."""
    response = offline_resolve(
        make_request("How much aid did Kenya get?"),
        graph=e2e_graph_for("funding"),
        llm=_ExtractFlowOpenLLM(["funding"]),
        sdmx=FakeSdmxClient(observations={}, availability={}),
    )

    assert response.status == "definite"
    [flow_filter] = _flow_filters(response)
    assert flow_filter.provenance == "declared_default"
    assert [ref.ref for ref in flow_filter.refs] == _GE_ODA_FLOWS


def test_two_variable_raw_query_naming_aid_leaves_the_flow_type_open():
    """Two extracted variables leave "aid" unattributed, so both flow slots stay open. The
    grant-equivalent flow both parts elect does not state "loans", as the binder rates it,
    so that part refuses on it, flagging the flow with its slot open. "loans" names
    `CRSTypeOfFinance400`, which only IATI rows hold, so the CRS shape records it as
    unavailable. 400 is a withdrawn DAC finance type that IATI publishers still report;
    once the graph recodes the withdrawn finance types to the codes that replaced them, no
    row holds 400 and the record returns to ("loans", "no_vocabulary", "uncovered")."""
    response = offline_resolve(
        make_request("How much aid did Kenya get?"),
        graph=e2e_graph_for("funding", "loans"),
        llm=_ExtractFlowOpenLLM(["funding", "loans"]),
        sdmx=FakeSdmxClient(observations={}, availability={}),
        binder=RatingBinder(GeminiBinder(), {"loans": 0.0}),
    )

    funding, loans = response.parts
    assert isinstance(loans, NoDataPart)
    assert loans.no_data.reason == "qualifier_not_bound"
    assert [(q.text, q.disposition, q.evidence) for q in loans.no_data.unbound_qualifiers] == [
        ("loans", "unbound", "unavailable")
    ]
    flagged = loans.no_data.flagged_match
    assert flagged is not None
    assert [member.ref.ref for member in flagged.resolved.members] == [E2E_SV_DCID]
    for spec in (funding.spec, flagged):
        flow_filter = filter_for(spec, "crsTypeOfFlow")
        assert flow_filter.provenance == "binder"
        assert flow_filter.binding_kind == "unbound"
