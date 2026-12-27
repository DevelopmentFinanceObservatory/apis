"""Integration tests for per-variable parts, fan-out, observations, and timing."""

from __future__ import annotations

from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from search.engine.assemble import OBSERVATIONS_OMITTED
from tests.apis.search.support._binders import BIRTH_RATE_CANDIDATES, KeyedBindReplyLLM
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import (
    materialise_double_from_obs,
    parse_sse,
)
from tests.apis.search.support._search_app import search_app
from tests.apis.search.test_availability import TestMemberProbeRunsNearestReal
from tests.apis.search.test_parts_shape import (
    _CountingReader,
    _ExtractThenGenderLLM,
    llm_with_reading,
)
from tests.fixtures import FakeGraph, PinnedDatetime, _load_json, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


# ---------------------------------------------------------------------------
# Three-variable query, middle variable fails
# ---------------------------------------------------------------------------

MIDDLE_FAILS_QUERY = "population and left-handedness and birth rate in Ethiopia"
MIDDLE_FAILS_VARIABLES = ["population", "left-handedness", "birth rate"]


# ---------------------------------------------------------------------------
# Same-shape collapse across two distinct variable phrasings, through the
# real fan-out (not combine_regions called directly)
# ---------------------------------------------------------------------------

_SAME_SHAPE_QUERY = "population and total population in Brazil"
_SAME_SHAPE_VARIABLES = ["population", "total population"]


# ---------------------------------------------------------------------------
# Candidates + observations_omitted alongside a definite part carrying real
# observations, in one mixed response
# ---------------------------------------------------------------------------

_MIXED_OBS_QUERY = "population and birth rate in Ethiopia"

ETHIOPIA_POP_OBS = {
    "Count_Person|country/ETH": [
        {
            "earliestDate": "2020",
            "latestDate": "2022",
            "obsCount": 3,
            "provenanceId": "dc/base/WorldPopulationProspects",
            "observations": [
                {"date": "2020", "value": 210000000.0},
                {"date": "2021", "value": 211000000.0},
                {"date": "2022", "value": 212000000.0},
            ],
        }
    ],
}


def test_sse_candidates_part_carries_observations_omitted_alongside_definite_with_observations():
    """#588: SSE retains the candidates warning while streaming the definite observations."""
    default_obs = _load_json("graph_obs.json")
    graph = FakeGraph(obs={**default_obs, **ETHIOPIA_POP_OBS})
    materialise_graph, materialise_sdmx = materialise_double_from_obs(ETHIOPIA_POP_OBS)
    frames = post_mixed_sse(mixed_obs_app(graph, materialise_graph, materialise_sdmx))

    event_types = [ev for ev, _ in frames]
    response_idx = event_types.index("response")
    done_idx = event_types.index("done")
    obs_idxs = [i for i, ev in enumerate(event_types) if ev == "observations"]
    assert obs_idxs, "expected the definite part's trailing observations event"
    assert all(response_idx < i < done_idx for i in obs_idxs), (
        f"observations events must fall strictly between response ({response_idx}) "
        f"and done ({done_idx}); got observations at {obs_idxs}"
    )

    response_payload = frames[response_idx][1]["response"]
    parts = response_payload["parts"]
    population, birth_rate = parts
    assert population["status"] == "definite"
    assert birth_rate["status"] == "candidates"
    birth_rate_codes = [w["code"] for w in birth_rate["warnings"]]
    assert OBSERVATIONS_OMITTED in birth_rate_codes

    # The candidates part's specs carry no preview on either transport, and the
    # definite part's own `response` payload defers it -- both payloads agree
    # with the buffered body's split.
    for spec in birth_rate["candidates"]["specs"]:
        assert "observations" not in spec["resolved"]
    assert "observations" not in population["spec"]["resolved"]

    # The trailing event for the definite part carries the real series.
    populated = [frames[i][1] for i in obs_idxs if frames[i][1]["observations"]["series"]]
    assert populated, "expected a trailing observations event carrying populated series"
    observations = populated[0]["observations"]
    assert observations["total_obs"] == 3
    assert observations["truncated"] is False
    assert observations["series"][0]["points"][0]["value"] == 210000000.0
    assert frames[obs_idxs[0]][1]["spec_id"] == population["spec"]["spec_id"]


# ---------------------------------------------------------------------------
# nearest_real: the relaxed-spec observation fetch runs only on the buffered
# path. SSE has no trailing observations event for a nearest_real spec, so
# asking for a preview must not put a graph/SDMX read inline mid-stream.
# ---------------------------------------------------------------------------


def test_nearest_real_observation_fetch_is_buffered_only():
    """#588: only buffered responses fetch observations for `nearest_real`."""
    query = "female population of zeta"

    sse_app, sse_reader, sse_llm = _no_obs_app_and_reader(query)
    sse_resp = _post_no_obs(sse_app, query, sse=True)
    assert sse_resp.status_code == 200
    assert "_UniversalBindOutput" in sse_llm.bound_schemas, (
        "expected the bind stage to have run, so the member-probe branch and its "
        f"relaxation probe were genuinely reached; saw {sse_llm.bound_schemas}"
    )
    sse_frames = parse_sse(sse_resp.text)
    sse_part = next(
        payload["response"]["parts"][0] for ev, payload in sse_frames if ev == "response"
    )
    assert sse_part["status"] == "no_data"
    assert sse_part["no_data"]["nearest_real"], (
        "expected the relaxation to find the aggregate, so the SSE leg has a "
        "nearest_real spec whose fetch would have run"
    )
    _aggregate = TestMemberProbeRunsNearestReal._AGGREGATE_SV
    sse_reads = [probe for probe in sse_reader.observation_probes if probe[0] == _aggregate]
    assert sse_reads == [], (
        f"expected no observation probe for the relaxed spec's own stat var under "
        f"SSE; got {sse_reads} out of every probe {sse_reader.observation_probes}"
    )

    buffered_app, buffered_reader, _buffered_llm = _no_obs_app_and_reader(query)
    buffered_resp = _post_no_obs(buffered_app, query, sse=False)
    assert buffered_resp.status_code == 200
    buffered_part = buffered_resp.json()["parts"][0]
    assert buffered_part["status"] == "no_data"
    assert buffered_part["no_data"]["nearest_real"]
    buffered_reads = [
        probe for probe in buffered_reader.observation_probes if probe[0] == _aggregate
    ]
    assert buffered_reads, (
        f"expected the buffered transport to probe the relaxed spec's own stat var; "
        f"saw every probe {buffered_reader.observation_probes}"
    )
    assert buffered_part["no_data"]["nearest_real"][0]["resolved"]["observations"]["total_obs"] == 1


# ---------------------------------------------------------------------------
# N=1: parts[0] carries the envelope's own fields directly; envelope status
# == part status
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# a resubmitted identity: one part, the entry's own variable_text echoed
# ---------------------------------------------------------------------------


_IND_OBS = {
    "Count_Person|country/IND": [
        {
            "earliestDate": "2020",
            "latestDate": "2022",
            "obsCount": 3,
            "provenanceId": "dc/base/WorldPopulationProspects",
            "observations": [
                {"date": "2020", "value": 100.0},
                {"date": "2021", "value": 101.0},
                {"date": "2022", "value": 102.0},
            ],
        }
    ],
}


# ---------------------------------------------------------------------------
# Per-part timing_ms.by_step vs the envelope's shared-step timing_ms
# ---------------------------------------------------------------------------


def post_mixed_sse(app) -> list[tuple[str, dict]]:
    client = TestClient(app, raise_server_exceptions=False)
    with patch("dfo_apis.search.runtime.durable_memo.datetime", PinnedDatetime):
        resp = client.post(
            "/api/search/resolve",
            json={
                "input": {"kind": "raw_text", "query": _MIXED_OBS_QUERY},
                "response_options": {"include_observations": True},
            },
            headers={"Accept": "text/event-stream"},
        )
    assert resp.status_code == 200
    return parse_sse(resp.text)


def _post_no_obs(app, query: str, *, sse: bool):
    client = TestClient(app, raise_server_exceptions=False)
    return client.post(
        "/api/search/resolve",
        json={
            "input": {"kind": "raw_text", "query": query},
            "response_options": {"include_observations": True},
        },
        headers={"Accept": "text/event-stream"} if sse else {},
    )


def mixed_obs_app(graph, materialise_graph, materialise_sdmx):
    return search_app(
        graph=graph,
        resolver=make_resolver(graph),
        llm=KeyedBindReplyLLM(
            BIRTH_RATE_CANDIDATES,
            delegate=llm_with_reading(["population", "birth rate"], ["Ethiopia"]),
        ),
        sdmx=FakeSdmxClient(observations={}, availability={}),
        materialise_graph=materialise_graph,
        materialise_sdmx=materialise_sdmx,
    )


def _no_obs_app_and_reader(query: str):
    """Build an app whose only observation is the ungendered aggregate.

    Return its reader so tests can detect relaxed-spec preview probes.
    """
    # Resolve and the preview read the same facet, as both read one graph.
    obs = {
        f"{TestMemberProbeRunsNearestReal._AGGREGATE_SV}|"
        f"{TestMemberProbeRunsNearestReal._RECIPIENT}": [
            {
                "facetId": "f0",
                "earliestDate": "2020",
                "latestDate": "2020",
                "obsCount": 1,
                "provenanceId": "dc/base/TestNearestRealProvenance",
                "observations": [{"date": "2020", "value": 137.0}],
            }
        ]
    }
    graph = TestMemberProbeRunsNearestReal._graph(obs=obs)
    reader, materialise_sdmx = materialise_double_from_obs(obs)
    counting = _CountingReader(reader)
    llm = _ExtractThenGenderLLM(query)
    app = search_app(
        graph=graph,
        resolver=make_resolver(graph),
        llm=llm,
        sdmx=FakeSdmxClient(observations={}, availability={}),
        materialise_graph=counting,
        materialise_sdmx=materialise_sdmx,
    )
    return app, counting, llm
