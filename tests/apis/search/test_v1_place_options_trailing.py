"""Legacy HTTP assertions retained for rollback."""

from fastapi.testclient import TestClient

import tests.apis.search.test_place_options_trailing as shared
from search.engine.app import create_app
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._search_app import search_app
from tests.apis.search.test_place_options_trailing import (
    _KENYA,
    _QUERY,
    _fertility_resubmit_entry,
    _parse_sse,
    _pinned_date_patch,
    _resubmit_sse_body,
    fertility_kenya_materialise_with_population,
)
from tests.fixtures import FakeGraph, FakeLLM, make_resolver

pytestmark = shared.pytestmark


class TestPlaceOptionsPipelineLaunch:
    def test_place_options_events_stream_between_response_and_done(self):
        """Raw-text resolution emits both scopes between `response` and `done`.

        The TestClient context starts the lifespan that creates the worker pool.
        """
        materialise_graph, materialise_sdmx = fertility_kenya_materialise_with_population()
        app = create_app(
            graph=FakeGraph(),
            resolver=make_resolver(FakeGraph()),
            llm=FakeLLM(),
            sdmx=FakeSdmxClient(),
            materialise_graph=materialise_graph,
            materialise_sdmx=materialise_sdmx,
        )
        with (
            TestClient(app, raise_server_exceptions=False) as client,
            _pinned_date_patch(),
        ):
            resp = client.post(
                "/api/search/resolve",
                json={
                    "input": {"kind": "raw_text", "query": _QUERY},
                    "response_options": {"include_option_coverage": True},
                },
                headers={"Accept": "text/event-stream"},
            )
        assert resp.status_code == 200
        frames = _parse_sse(resp.text)
        event_types = [ev for ev, _ in frames]

        assert "response" in event_types
        assert "place_options" in event_types
        response_idx = event_types.index("response")
        done_idx = event_types.index("done")
        place_options_idxs = [i for i, ev in enumerate(event_types) if ev == "place_options"]
        assert place_options_idxs, "expected at least one trailing place_options event"
        assert all(response_idx < i < done_idx for i in place_options_idxs), (
            f"place_options events must fall strictly between response ({response_idx}) "
            f"and done ({done_idx}); got place_options at {place_options_idxs}"
        )

        spec_id = frames[response_idx][1]["response"]["parts"][0]["spec"]["spec_id"]
        by_scope = {frames[i][1]["scope"]: frames[i][1] for i in place_options_idxs}
        assert set(by_scope) == {"peers", "children"}
        for payload in by_scope.values():
            assert payload["kind"] == "place_options"
            assert payload["spec_id"] == spec_id
            assert payload["role"] == "observationAbout"
            assert payload["anchor_ref"] == _KENYA

        # Peers is non-trivial: several Country-under-Earth peers carry
        # FertilityRate_Person_Female data in the shared graph_obs.json fixture.
        peer_dcids = {opt["value"]["ref"]["ref"] for opt in by_scope["peers"]["options"]}
        assert _KENYA in peer_dcids
        assert len(peer_dcids) > 1

    def test_sse_without_include_option_coverage_never_emits_place_options(self):
        """The event requires both SSE and `include_option_coverage`."""
        materialise_graph, materialise_sdmx = fertility_kenya_materialise_with_population()
        app = search_app(
            graph=FakeGraph(),
            resolver=make_resolver(FakeGraph()),
            llm=FakeLLM(),
            sdmx=FakeSdmxClient(),
            materialise_graph=materialise_graph,
            materialise_sdmx=materialise_sdmx,
        )
        client = TestClient(app, raise_server_exceptions=False)
        with _pinned_date_patch():
            resp = client.post(
                "/api/search/resolve",
                json={"input": {"kind": "raw_text", "query": _QUERY}},
                headers={"Accept": "text/event-stream"},
            )
        assert resp.status_code == 200
        event_types = [ev for ev, _ in _parse_sse(resp.text)]
        assert "response" in event_types
        assert "place_options" not in event_types


class TestPlaceOptionsResubmitLaunch:
    """Test the dataset-resubmit launch through its relaunch closure."""

    def test_place_options_events_stream_for_a_dataset_resubmit_binding_a_place(self):
        """The resubmitted place emits both scopes between `response` and `done`."""
        materialise_graph, materialise_sdmx = fertility_kenya_materialise_with_population()
        app = create_app(
            graph=FakeGraph(),
            resolver=make_resolver(FakeGraph()),
            llm=FakeLLM(),
            sdmx=FakeSdmxClient(),
            materialise_graph=materialise_graph,
            materialise_sdmx=materialise_sdmx,
        )
        entry = _fertility_resubmit_entry()
        with TestClient(app, raise_server_exceptions=False) as client:
            resp = client.post(
                "/api/search/resolve",
                json=_resubmit_sse_body(entry, include_option_coverage=True),
                headers={"Accept": "text/event-stream"},
            )
        assert resp.status_code == 200
        frames = _parse_sse(resp.text)
        event_types = [ev for ev, _ in frames]

        assert "response" in event_types
        assert "place_options" in event_types
        response_idx = event_types.index("response")
        done_idx = event_types.index("done")
        place_options_idxs = [i for i, ev in enumerate(event_types) if ev == "place_options"]
        assert place_options_idxs, "expected at least one trailing place_options event"
        assert all(response_idx < i < done_idx for i in place_options_idxs), (
            f"place_options events must fall strictly between response ({response_idx}) "
            f"and done ({done_idx}); got place_options at {place_options_idxs}"
        )

        response_payload = frames[response_idx][1]["response"]
        assert response_payload["status"] == "definite"
        spec_id = response_payload["parts"][0]["spec"]["spec_id"]
        by_scope = {frames[i][1]["scope"]: frames[i][1] for i in place_options_idxs}
        assert set(by_scope) == {"peers", "children"}
        for payload in by_scope.values():
            assert payload["kind"] == "place_options"
            assert payload["spec_id"] == spec_id
            assert payload["role"] == "observationAbout"
            assert payload["anchor_ref"] == _KENYA

        peer_dcids = {opt["value"]["ref"]["ref"] for opt in by_scope["peers"]["options"]}
        assert _KENYA in peer_dcids
        assert len(peer_dcids) > 1

    def test_sse_without_include_option_coverage_never_emits_place_options(self):
        """The resubmit event also requires `include_option_coverage`."""
        materialise_graph, materialise_sdmx = fertility_kenya_materialise_with_population()
        app = search_app(
            graph=FakeGraph(),
            resolver=make_resolver(FakeGraph()),
            llm=FakeLLM(),
            sdmx=FakeSdmxClient(),
            materialise_graph=materialise_graph,
            materialise_sdmx=materialise_sdmx,
        )
        entry = _fertility_resubmit_entry()
        client = TestClient(app, raise_server_exceptions=False)
        resp = client.post(
            "/api/search/resolve",
            json=_resubmit_sse_body(entry, include_option_coverage=False),
            headers={"Accept": "text/event-stream"},
        )
        assert resp.status_code == 200
        event_types = [ev for ev, _ in _parse_sse(resp.text)]
        assert "response" in event_types
        assert "place_options" not in event_types
