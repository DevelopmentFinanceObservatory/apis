"""Legacy HTTP assertions retained for rollback."""

from fastapi.testclient import TestClient

import tests.apis.search.test_observations_resolved_facets_e2e as shared
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import parse_sse, with_member_arcs
from tests.apis.search.support._search_app import search_app
from tests.apis.search.test_observations_resolved_facets_e2e import (
    _person_eth_materialise_double,
    _person_eth_resubmit_input,
)
from tests.fixtures import FakeGraph, FakeLLM, make_resolver

pytestmark = shared.pytestmark


def test_preview_enabled_sse_response_event_populates_resolved_facets():
    """The `response` event carries resolved facets before the trailing observations event."""
    materialise_graph, materialise_sdmx = _person_eth_materialise_double()
    app = search_app(
        graph=FakeGraph(),
        resolver=make_resolver(FakeGraph()),
        llm=FakeLLM(),
        sdmx=FakeSdmxClient(observations={}, availability={}),
        materialise_graph=with_member_arcs(materialise_graph, FakeGraph()),
        materialise_sdmx=materialise_sdmx,
    )
    client = TestClient(app, raise_server_exceptions=False)
    resp = client.post(
        "/api/search/resolve",
        json={
            "input": {
                "kind": "dataset_resubmit",
                "entries": [
                    {
                        "entry_kind": "identity",
                        "variable_text": "population of Ethiopia",
                        **_person_eth_resubmit_input(),
                    }
                ],
            },
            "response_options": {"include_observations": True},
        },
        headers={"Accept": "text/event-stream"},
    )
    assert resp.status_code == 200
    frames = parse_sse(resp.text)
    event_types = [ev for ev, _ in frames]
    response_idx = event_types.index("response")
    response_payload = frames[response_idx][1]["response"]
    facets = response_payload["parts"][0]["spec"]["resolved"]["facets"]
    assert facets["provenance"]["basis"] == "fallback"
    assert facets["provenance"]["ref"] == "dc/base/WorldDevelopmentIndicators"


def test_resubmit_sse_response_event_bound_axis_the_unconstrained_pick_disagrees_now_serves_its_data():
    """Binding `WikidataPopulation` selects it over the higher-count
    `WorldDevelopmentIndicators` facet.

    The response marks it bound and includes its series. The fixture has no point rows."""
    materialise_graph, materialise_sdmx = _person_eth_materialise_double()
    app = search_app(
        graph=FakeGraph(),
        resolver=make_resolver(FakeGraph()),
        llm=FakeLLM(),
        sdmx=FakeSdmxClient(observations={}, availability={}),
        materialise_graph=with_member_arcs(materialise_graph, FakeGraph()),
        materialise_sdmx=materialise_sdmx,
    )
    client = TestClient(app, raise_server_exceptions=False)
    resp = client.post(
        "/api/search/resolve",
        json={
            "input": {
                "kind": "dataset_resubmit",
                "entries": [
                    {
                        "entry_kind": "identity",
                        "variable_text": "population of Ethiopia",
                        **_person_eth_resubmit_input(
                            facets={
                                "measurementMethod": {
                                    "state": "value",
                                    "ref": "WikidataPopulation",
                                }
                            }
                        ),
                    }
                ],
            },
            "response_options": {"include_observations": True},
        },
        headers={"Accept": "text/event-stream"},
    )
    assert resp.status_code == 200
    frames = parse_sse(resp.text)
    event_types = [ev for ev, _ in frames]
    assert "response" in event_types, event_types
    response_idx = event_types.index("response")
    response_payload = frames[response_idx][1]["response"]
    assert response_payload["status"] == "definite"
    resolved = response_payload["parts"][0]["spec"]["resolved"]
    facets = resolved["facets"]
    assert facets["measurementMethod"]["basis"] == "bound"
    assert facets["measurementMethod"]["ref"] == "WikidataPopulation"

    obs_idx = event_types.index("observations")
    obs_payload = frames[obs_idx][1]["observations"]
    assert obs_payload["series"][0]["facet"]["measurementMethod"]["ref"] == "WikidataPopulation"
