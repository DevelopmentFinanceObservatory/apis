"""A data-less also-plausible alternate leaves one survivor.
An unbound query qualifier still produces `qualifier_not_bound` (#971).
"""

from __future__ import annotations

import asyncio

import pytest

from dfo_apis.search.reading.model_reads.quantity_read import QuantityOutput
from dfo_apis.search.render.facts.departure_fact import DepartureFact
from dfo_apis.search.resolve.parts.pipeline import resolve_variable
from dfo_apis.search.retrieval.units.departures import warning_key
from tests.apis.search.binding.test_candidates_member_count_ordering import (
    EXTRA_SV1,
    MEAS_PROP_1,
    MEAS_QUAL_1,
    POP_TYPE_1,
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


_QUERY = "non-concessional grants to Kenya"

# The obligation shape's one member is the ODA commitment, which holds the flow and
# finance type the query reads, as a question electing the shape binds them.
_recalled1_row = real_row(EXTRA_SV1)

_NODES = {
    E2E_KEN_DCID: {"label": "Kenya", "type": "Country"},
    E2E_SV_DCID: {
        "label": "test grant equivalent flow",
        "type": "StatisticalVariable",
        "arcs": e2e_sv_arcs(),
    },
    "CRSTypeOfFlow10": {"label": "ODA"},
    "CRSTypeOfFinance110": {"label": "standard grant"},
    EXTRA_SV1: sv_node(
        EXTRA_SV1,
        pop_type=POP_TYPE_1,
        meas_prop=MEAS_PROP_1,
        stat_type=STAT_TYPE_1,
        meas_qual=MEAS_QUAL_1,
        constraint_props=list(SHAPE1_BOUND_PROPS),
    ),
    # standard_bindings_from_arcs' own "value" bindings need each bound value
    # dcid to resolve too (build_slot falls back to unbound otherwise).
    **{
        v: {"label": v}
        for p, v in _recalled1_row.constraint_properties.items()
        if p in SHAPE1_BOUND_PROPS
    },
}

# Shape 1 (the also_plausible alt) carries no observations entry here: it
# never survives _materialise_alt_shapes, so candidate_triples collapses to
# the elected shape alone -- the single-survivor path this test targets.
_OBS = {
    f"{E2E_SV_DCID}|{E2E_KEN_DCID}": [
        {"earliestDate": "2020", "latestDate": "2020", "obsCount": 3}
    ],
}


class _ElectShape0AlsoPlausibleShape1LLM:
    """Elects shape 0 (the CRS grant-equivalent flow), drafts no binding of
    its own, and names shape 1 (the financial-obligation shape) as
    also_plausible."""

    async def generate_structured(self, *, prompt, system, schema):
        if schema is QuantityOutput:
            return NO_QUANTITY
        assert schema.__name__ == "_UniversalBindOutput"
        return (
            elected_reply(0, bindings=[], also_plausible=[1]),
            None,
        )


def _graph(query: str) -> FakeGraph:
    detect = {query: {"svs": [E2E_SV_DCID, EXTRA_SV1], "cosine_scores": [0.9, 0.85]}}
    return FakeGraph(nodes=_NODES, detect=detect, resolve={"Kenya": E2E_KEN_DCID}, obs=_OBS)


def test_lone_also_plausible_survivor_refuses_qualifier_not_bound():
    graph = _graph(_QUERY)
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
            llm=_ElectShape0AlsoPlausibleShape1LLM(),
            base_timing={},
            coverage=empty_coverage_snapshot(),
        )
    )

    assert result.status == "no_data"
    assert result.no_data_reason == "qualifier_not_bound"


# --- 2+ genuinely distinct survivors: candidates carries the warning --------

# Unlike _OBS above, shape 1 (the also_plausible alt) carries its own
# observations entry here, so it survives _materialise_alt_shapes alongside
# the elected shape 0: candidate_triples keeps two genuinely distinct
# entries, and resolve_candidates' own "2+ survivors" branch (not the lone-
# survivor collapse the test above targets) answers "candidates" instead of
# refusing.
_OBS_TWO_SURVIVORS = {
    **_OBS,
    f"{EXTRA_SV1}|{E2E_KEN_DCID}": [{"earliestDate": "2020", "latestDate": "2020", "obsCount": 3}],
}


def _graph_two_survivors(query: str) -> FakeGraph:
    detect = {query: {"svs": [E2E_SV_DCID, EXTRA_SV1], "cosine_scores": [0.9, 0.85]}}
    return FakeGraph(
        nodes=_NODES, detect=detect, resolve={"Kenya": E2E_KEN_DCID}, obs=_OBS_TWO_SURVIVORS
    )


def test_two_survivors_candidates_carries_query_qualifier_dropped_warning():
    graph = _graph_two_survivors(_QUERY)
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
            llm=_ElectShape0AlsoPlausibleShape1LLM(),
            base_timing={},
            coverage=empty_coverage_snapshot(),
            binder=ReplyBinder(),
        )
    )

    assert result.status == "candidates"
    assert len(result.specs) >= 2
    (dropped,) = (
        w
        for w in result.warnings
        if w.code == "query_qualifier_dropped"
        and w.message == 'The requested qualifier "non-concessional" was not applied.'
    )
    # The phrase names no code, so no one slot edit clears it.
    assert result.departure_facts[warning_key(dropped)] == DepartureFact(
        code="measure_not_applied", binding_ref=None, asked="non-concessional"
    )
