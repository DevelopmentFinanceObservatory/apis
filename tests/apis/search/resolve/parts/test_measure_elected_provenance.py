"""Checks whether elected constraint values reach `ResolvedFilter.provenance` as `measure_elected`.

The real CRS grant-equivalent family holds one `financialFlowType`, so the slot is bound as the
reply's sole option before the measure election runs, whether the reply drafts it or leaves it
out, and the election forces nothing.
"""

from __future__ import annotations

import asyncio

import pytest

from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.reading.model_reads.quantity_read import QuantityOutput
from dfo_apis.search.resolve.parts.pipeline import resolve_variable
from tests.apis.search.retrieval.clients.test_measure_election_inapplicable_slots import (
    COVERAGE_ROWS,
    DETECT,
    EXTRA_PURPOSE,
    EXTRA_SV,
    FORCED_FLOW_TYPE_VALUE,
    KEN_DCID,
    NODES,
    OBS,
    PROP_FLOW_TYPE,
    PROP_PURPOSE,
    QUERY,
    ROLE_NAMES,
)
from tests.apis.search.retrieval.clients.test_measure_election_inapplicable_slots import (
    run as _run_purpose_only,
)
from tests.apis.search.support._binders import elected_reply
from tests.apis.search.support._fake_coverage import FakeCoverageService, patch_coverage
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import door_roles_for_test_query
from tests.apis.search.support._quantity import NO_QUANTITY
from tests.fixtures import FakeGraph, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


def _filter_for(spec, prop: str):
    return next(
        f
        for f in spec.resolved.trace.slot_filters
        if f.key.property is not None and f.key.property.ref == prop
    )


def test_a_single_value_slot_the_reply_leaves_out_reads_binder(monkeypatch):
    """The reply drafts `crsPurpose` alone. `financialFlowType`, whose family holds one value,
    binds as the reply's sole option, as it does where the reply drafts it, so no filter
    reads `measure_elected`."""
    result = _run_purpose_only(monkeypatch)
    assert result.status == "definite"
    spec = result.specs[0]

    assert all(f.provenance != "measure_elected" for f in spec.resolved.trace.slot_filters)
    flow_type_filter = _filter_for(spec, PROP_FLOW_TYPE)
    assert flow_type_filter.provenance == "binder"
    assert flow_type_filter.refs and flow_type_filter.refs[0].ref == FORCED_FLOW_TYPE_VALUE

    purpose_filter = _filter_for(spec, PROP_PURPOSE)
    assert purpose_filter.provenance == "binder"


class _BindPurposeAndFlowTypeLLM:
    """Also drafts the family's sole forceable axis, leaving the election nothing to bind."""

    async def generate_structured(self, *, prompt, system, schema):
        if schema is QuantityOutput:
            return NO_QUANTITY
        assert schema.__name__ == "_UniversalBindOutput"
        return elected_reply(
            0,
            bindings=[
                SlotBindingDraft(
                    axis="how",
                    property_dcid=PROP_PURPOSE,
                    kind="value",
                    value_dcids=[EXTRA_PURPOSE],
                ),
                SlotBindingDraft(
                    axis="how",
                    property_dcid=PROP_FLOW_TYPE,
                    kind="value",
                    value_dcids=[FORCED_FLOW_TYPE_VALUE],
                ),
            ],
            also_plausible=[],
        ), None


def _run_purpose_and_flow_type(monkeypatch):
    _auto_coverage_index_1 = patch_coverage(
        monkeypatch, COVERAGE_ROWS, role_names={EXTRA_SV: ROLE_NAMES}
    )
    graph = FakeGraph(nodes=NODES, detect=DETECT, resolve={"Kenya": KEN_DCID}, obs={})
    return asyncio.run(
        resolve_variable(
            QUERY,
            entities=["Kenya"],
            date_request=None,
            detect_query=QUERY,
            role_query=QUERY,
            entity_roles=door_roles_for_test_query(QUERY, ["Kenya"]),
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            sdmx=FakeSdmxClient(observations=OBS, availability={}),
            llm=_BindPurposeAndFlowTypeLLM(),
            base_timing={},
            coverage=FakeCoverageService(_auto_coverage_index_1).snapshot(),
        )
    )


def test_no_axis_forced_means_no_filter_reads_measure_elected(monkeypatch):
    """When the query binds `financialFlowType`, no filter gets `measure_elected` provenance."""
    result = _run_purpose_and_flow_type(monkeypatch)
    assert result.status == "definite"
    spec = result.specs[0]

    assert spec.resolved.trace.slot_filters
    assert all(f.provenance != "measure_elected" for f in spec.resolved.trace.slot_filters)
    assert _filter_for(spec, PROP_FLOW_TYPE).provenance == "binder"
