"""Legacy HTTP assertions retained for rollback."""

import time

import pytest
from fastapi.testclient import TestClient

import tests.apis.search.test_options_surface as shared
from dfo_apis.search.models.parts.warning_codes import (
    OPTION_COVERAGE_PROBE_FAILED,
    OPTION_COVERAGE_TIMED_OUT,
)
from dfo_apis.search.models.terms.identity import IdentityFacetValueRequest, IdentityUnitRequest
from dfo_apis.search.runtime.errors import GraphInfraError
from dfo_data_tools.datacommons.graph.errors import GraphDeadlineExceededError, GraphReadError
from search.engine.options.resolve import resolve_options_target
from tests.apis.search.support._fake_coverage import patch_coverage
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import sdmx_double
from tests.apis.search.support._search_app import search_app
from tests.apis.search.test_options_surface import (
    _DIRECTIONAL_ARCS,
    _DIRECTIONAL_DEST_DCID,
    _DIRECTIONAL_ROLE_NAMES,
    _DIRECTIONAL_SV_DCID,
    _LIFE_EXPECTANCY_ARCS,
    _PLACE_NODES,
    _UNIT_BOUND_OBS,
    _directional_coverage_rows,
    _directional_graph,
    _directional_request,
    _FailingFacetsGraphReader,
    _materialise_graph_for,
    _place_graph,
    _place_request,
    _reader,
    _subjects_from_arcs,
    _unit_bound_request,
)
from tests.fixtures import FakeGraph, FakeLLM, make_resolver

pytestmark = shared.pytestmark


class TestDirectionalOptionsRouteWiring:
    def test_bound_destination_route_returns_filtered_origin_options(self, monkeypatch):
        """The mounted route derives a directional population and returns filtered origin options."""
        rows = _directional_coverage_rows(
            role="origin",
            members=["country/DEU", "country/FRA"],
            opposite_dcids=[_DIRECTIONAL_DEST_DCID],
        )
        _auto_coverage_index_1 = patch_coverage(
            monkeypatch, rows, role_names={_DIRECTIONAL_SV_DCID: _DIRECTIONAL_ROLE_NAMES}
        )
        graph = _directional_graph()
        sdmx = FakeSdmxClient(observations={}, availability={})
        req = _directional_request(role="origin")
        client = TestClient(
            search_app(
                graph=graph,
                resolver=make_resolver(graph),
                llm=FakeLLM(),
                sdmx=sdmx,
                materialise_graph=_reader(_DIRECTIONAL_ARCS),
            ),
            raise_server_exceptions=False,
        )
        resp = client.post("/api/search/options", json=req.model_dump(by_alias=True, mode="json"))
        assert resp.status_code == 200, resp.text
        items = resp.json()["options"]["items"]
        assert [i["value"]["ref"]["ref"] for i in items] == ["country/DEU", "country/FRA"]
        assert [i["value"]["ref"]["label"] for i in items] == ["Germany", "France"]


class TestCoverageProbeFailsOpen:
    @pytest.mark.parametrize("failing", ["facets", "facets-late", "declarations"])
    def test_observation_about_probe_failure_fails_open_with_a_warning(self, monkeypatch, failing):
        """The facet read or the read of the members' declared defaults fails, and the
        options come back without coverage, which would otherwise count each place's rows
        under a method its mint does not serve. A read past its deadline is stated as one."""
        req = _place_request(entities={"observationAbout": ["country/GTM"]}, include_coverage=True)
        graph = _place_graph()
        if failing.startswith("facets"):
            materialise_graph = _FailingFacetsGraphReader(
                arcs=_LIFE_EXPECTANCY_ARCS, subjects=_subjects_from_arcs(_LIFE_EXPECTANCY_ARCS)
            )
            if failing == "facets-late":
                materialise_graph.lost = GraphDeadlineExceededError("late")
        else:
            materialise_graph = _materialise_graph_for(graph, arcs=_LIFE_EXPECTANCY_ARCS)

            def failing_declaration_read(stat_vars, *, deadline=None):
                raise GraphInfraError("simulated transport error")

            monkeypatch.setattr(graph, "default_facet_policies", failing_declaration_read)
        client = TestClient(
            search_app(
                graph=graph,
                resolver=make_resolver(graph),
                llm=FakeLLM(),
                sdmx=FakeSdmxClient(observations={}),
                materialise_graph=materialise_graph,
            )
        )
        resp = client.post("/api/search/options", json=req.model_dump(by_alias=True, mode="json"))
        assert resp.status_code == 200
        payload = resp.json()
        assert payload["options"]["items"], "the candidate place list must still be returned"
        assert all("coverage" not in item for item in payload["options"]["items"])
        codes = [w["code"] for w in payload["diagnostics"]["warnings"]]
        late = failing == "facets-late"
        assert (OPTION_COVERAGE_TIMED_OUT if late else OPTION_COVERAGE_PROBE_FAILED) in codes


class TestDiagnosticsReflectTheWholeRequest:
    def test_route_measures_total_time_from_before_resolution_not_after(self):
        real_resolve = resolve_options_target

        def _slow_resolve(*args, **kwargs):
            time.sleep(0.05)
            return real_resolve(*args, **kwargs)

        req = _place_request(entities={"observationAbout": ["country/GTM"]})
        graph = _place_graph()
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr("search.engine.role_options.resolve_options_target", _slow_resolve)
            client = TestClient(
                search_app(
                    graph=graph,
                    resolver=make_resolver(graph),
                    llm=FakeLLM(),
                    sdmx=FakeSdmxClient(observations={}),
                    materialise_graph=_materialise_graph_for(graph, arcs=_LIFE_EXPECTANCY_ARCS),
                )
            )
            resp = client.post(
                "/api/search/options", json=req.model_dump(by_alias=True, mode="json")
            )
        assert resp.status_code == 200
        assert resp.json()["diagnostics"]["timing_ms"]["total"] >= 50


class TestV1ObservationAboutFacetBoundMembership(shared.TestObservationAboutFacetBoundMembership):
    test_unit_bound_identity_excludes_non_matching_candidates = None
    test_a_facet_bound_read_carries_dates_only_for_coverage_under_a_range = None

    def test_a_unit_request_on_a_cold_cache_answers_with_the_converted_options(self):
        """The route hands `compute_options` the materialise SDMX client, so a request-form
        unit binding decides its conversion instead of refusing 503 for a missing client.
        Every candidate carries the requested currency, so both places answer."""
        req = _place_request(
            facets={
                "unit": IdentityFacetValueRequest(
                    request=IdentityUnitRequest(currency="USD", prices="current")
                )
            }
        )
        obs = {
            key: [{**facet, "unit": "CurrencyUSD"} for facet in facets]
            for key, facets in _UNIT_BOUND_OBS.items()
        }
        graph = _place_graph(obs=obs)
        client = TestClient(
            search_app(
                graph=graph,
                resolver=make_resolver(graph),
                llm=FakeLLM(),
                sdmx=FakeSdmxClient(observations={}),
                materialise_graph=_materialise_graph_for(
                    graph,
                    arcs={**_LIFE_EXPECTANCY_ARCS, "CurrencyUSD": {"typeOf": ("CurrencyUnit",)}},
                ),
                materialise_sdmx=sdmx_double(),
            ),
            raise_server_exceptions=False,
        )

        resp = client.post("/api/search/options", json=req.model_dump(by_alias=True, mode="json"))

        assert resp.status_code == 200, resp.text
        dcids = {i["value"]["ref"]["ref"] for i in resp.json()["options"]["items"]}
        assert dcids == {"country/GTM", "country/USA"}

    test_membership_admitted_when_any_one_population_member_satisfies = None
    test_coverage_reflects_only_matching_facets = None
    test_a_null_method_pin_counts_only_the_facets_with_no_method = None
    test_a_national_currency_pin_offers_only_places_with_a_facet_in_their_own = None
    test_a_null_method_pin_offers_only_places_with_a_facet_declaring_no_method = None
    test_a_pin_offers_only_places_the_members_elected_dataset_serves = None
    test_no_facet_bindings_leaves_options_unchanged = None


class TestV1FacetBoundMembershipFetchFailsClosed(shared.TestFacetBoundMembershipFetchFailsClosed):
    @pytest.mark.parametrize(
        "lost",
        [GraphReadError("transport"), GraphDeadlineExceededError("late")],
        ids=["failed", "late"],
    )
    def test_binding_present_infra_error_surfaces_as_503_not_presence_only_options(self, lost):
        req = _unit_bound_request()
        graph = _place_graph(obs=_UNIT_BOUND_OBS)
        reader = _FailingFacetsGraphReader(
            arcs=_LIFE_EXPECTANCY_ARCS, subjects=_subjects_from_arcs(_LIFE_EXPECTANCY_ARCS)
        )
        reader.lost = lost
        client = TestClient(
            search_app(
                graph=graph,
                resolver=make_resolver(graph),
                llm=FakeLLM(),
                sdmx=FakeSdmxClient(observations={}),
                materialise_graph=reader,
            ),
            raise_server_exceptions=False,
        )
        resp = client.post("/api/search/options", json=req.model_dump(by_alias=True, mode="json"))
        assert resp.status_code == 503
        body = resp.json()
        assert body["code"] == "service_unavailable"
        assert body["retryable"] is True

    def test_materialise_graph_uninitialised_surfaces_as_503_via_the_none_guard(self):
        """The route's materialise-graph guard returns 503 before target resolution."""
        req = _place_request(entities={"observationAbout": ["country/GTM"]})
        graph = _place_graph()
        client = TestClient(
            search_app(
                graph=graph,
                resolver=make_resolver(graph),
                llm=FakeLLM(),
                sdmx=FakeSdmxClient(observations={}),
            ),
            raise_server_exceptions=False,
        )
        resp = client.post("/api/search/options", json=req.model_dump(by_alias=True, mode="json"))
        assert resp.status_code == 503
        body = resp.json()
        assert body["code"] == "service_unavailable"
        assert body["retryable"] is True

    test_binding_present_non_infra_exception_also_propagates = None


class TestV1ForAliasWireRejection(shared.TestForAliasWireRejection):
    def test_for_underscore_body_is_rejected(self):
        req = _place_request(entities={"observationAbout": ["country/GTM"]})
        client = TestClient(
            search_app(
                graph=FakeGraph(nodes=_PLACE_NODES, obs={}, detect={}, resolve={}),
                resolver=make_resolver(
                    FakeGraph(nodes=_PLACE_NODES, obs={}, detect={}, resolve={})
                ),
                llm=FakeLLM(),
                sdmx=FakeSdmxClient(observations={}),
            ),
            raise_server_exceptions=False,
        )
        body = req.model_dump(by_alias=True, mode="json")
        body["for_"] = body.pop("for")
        resp = client.post("/api/search/options", json=body)
        assert resp.status_code == 400
        assert resp.json()["code"] == "request_invalid"

    def test_for_alias_body_is_accepted(self):
        req = _place_request(entities={"observationAbout": ["country/GTM"]})
        graph = _place_graph()
        client = TestClient(
            search_app(
                graph=graph,
                resolver=make_resolver(graph),
                llm=FakeLLM(),
                sdmx=FakeSdmxClient(observations={}),
                materialise_graph=_materialise_graph_for(graph, arcs=_LIFE_EXPECTANCY_ARCS),
            )
        )
        body = req.model_dump(by_alias=True, mode="json")
        assert "for" in body
        resp = client.post("/api/search/options", json=body)
        assert resp.status_code == 200, resp.text

    test_model_validate_rejects_the_python_attribute_name = None
