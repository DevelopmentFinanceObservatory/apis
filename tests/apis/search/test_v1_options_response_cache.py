"""Legacy HTTP assertions retained for rollback."""

from collections.abc import Callable

import pytest
from fastapi.testclient import TestClient

import dfo_data_tools.indexes.origin_catalogue.serving.service as catalogue_service_module
import tests.apis.search.test_options_response_cache as shared
from dfo_apis.search.models.options import OptionsFor, OptionsRequest
from search.engine.options import surface
from search.engine.options.options_response_cache import OptionsResponseCache
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._options_fixtures import (
    KENYA_DCID,
    LIFE_EXPECTANCY_ARCS,
    LIFE_EXPECTANCY_SUBJECTS,
)
from tests.apis.search.support._search_app import search_app
from tests.apis.search.test_options_response_cache import (
    _GHANA_CHILD_DCID,
    _GHANA_DCID,
    _KENYA_CHILD_DCID,
    _body,
    _children_request,
    _counting_graph,
    _failed_un_read,
    _FailingFacetsGraphReader,
    _identity,
    _materialise_graph,
    _peers_request,
    _refused_by_the_un_front_door,
)
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import (
    FakeCatalogue,
    fake_catalogue_service,
)
from tests.fixtures import FakeGraph, FakeLLM, make_resolver

pytestmark = shared.pytestmark


class TestRepeatRequestHitsTheCache:
    def test_repeat_peers_request_issues_no_further_graph_calls(self):
        graph = _counting_graph()
        client = _make_client(
            graph=graph, materialise_graph=_materialise_graph(), cache=OptionsResponseCache()
        )
        body = _body(_peers_request(KENYA_DCID))

        resp1 = client.post("/api/search/options", json=body)
        assert resp1.status_code == 200
        after_first = (
            graph.child_places_batch_calls,
            graph.entities_with_data_calls,
        )
        assert after_first[0] >= 1 and after_first[1] >= 1  # the miss really read the graph

        resp2 = client.post("/api/search/options", json=body)
        assert resp2.status_code == 200
        # Target resolution still reads anchor types; a hit skips response-building graph reads.
        assert (
            graph.child_places_batch_calls,
            graph.entities_with_data_calls,
        ) == after_first
        assert resp1.json()["options"] == resp2.json()["options"]


class TestPeersVsChildrenSharing:
    def test_kenya_peers_and_ghana_peers_share_one_cache_entry(self):
        graph = _counting_graph()
        client = _make_client(
            graph=graph, materialise_graph=_materialise_graph(), cache=OptionsResponseCache()
        )

        resp_kenya = client.post("/api/search/options", json=_body(_peers_request(KENYA_DCID)))
        assert resp_kenya.status_code == 200
        after_kenya = (graph.child_places_batch_calls, graph.entities_with_data_calls)

        resp_ghana = client.post("/api/search/options", json=_body(_peers_request(_GHANA_DCID)))
        assert resp_ghana.status_code == 200
        # Both anchors are Countries, so the peer candidate universe shares one cache entry.
        assert (graph.child_places_batch_calls, graph.entities_with_data_calls) == after_kenya
        assert resp_kenya.json()["options"] == resp_ghana.json()["options"]

    def test_kenya_children_and_ghana_children_do_not_share_a_cache_entry(self):
        graph = _counting_graph()
        client = _make_client(
            graph=graph, materialise_graph=_materialise_graph(), cache=OptionsResponseCache()
        )

        resp_kenya = client.post("/api/search/options", json=_body(_children_request(KENYA_DCID)))
        assert resp_kenya.status_code == 200
        calls_after_kenya = graph.child_places_batch_calls

        resp_ghana = client.post("/api/search/options", json=_body(_children_request(_GHANA_DCID)))
        assert resp_ghana.status_code == 200
        # Child candidates depend on the anchor, so Ghana misses Kenya's entry.
        assert graph.child_places_batch_calls == calls_after_kenya + 1

        kenya_dcids = {i["value"]["ref"]["ref"] for i in resp_kenya.json()["options"]["items"]}
        ghana_dcids = {i["value"]["ref"]["ref"] for i in resp_ghana.json()["options"]["items"]}
        assert kenya_dcids == {_KENYA_CHILD_DCID}
        assert ghana_dcids == {_GHANA_CHILD_DCID}


class TestUnSystemWarnings:
    @pytest.mark.parametrize(
        ("unserved", "build_refuses", "stored"),
        [
            (_refused_by_the_un_front_door, frozenset({_GHANA_DCID}), True),
            (_refused_by_the_un_front_door, frozenset(), False),
            (_failed_un_read, frozenset({_GHANA_DCID}), False),
        ],
        ids=["refused-by-the-build", "refused-while-serving", "failed-read"],
    )
    def test_only_a_failed_un_read_keeps_a_result_out_of_the_cache(
        self,
        monkeypatch: pytest.MonkeyPatch,
        unserved: Callable[[], None],
        build_refuses: frozenset[str],
        stored: bool,
    ):
        """Places the origin catalogue build found refused are a fact of that build, so the
        result naming them is stored and a hit returns their warning. A place refused only
        while serving may be a stray refusal, and a UN read that failed during the compute
        is a failure; either leaves the result uncached."""
        real = surface._observation_about_options_set

        def unserving(*args, **kwargs):
            unserved()
            return real(*args, **kwargs)

        monkeypatch.setattr(surface, "_observation_about_options_set", unserving)
        graph = _counting_graph()
        service = fake_catalogue_service(FakeCatalogue(un_blocked_places=build_refuses))
        with catalogue_service_module.singleton.poisoned_for_test(service):
            client = _make_client(
                graph=graph, materialise_graph=_materialise_graph(), cache=OptionsResponseCache()
            )
            body = _body(_peers_request(KENYA_DCID))

            resp1 = client.post("/api/search/options", json=body)
            after_first = graph.child_places_batch_calls
            resp2 = client.post("/api/search/options", json=body)

        assert resp1.status_code == resp2.status_code == 200
        codes = [[w["code"] for w in r.json()["diagnostics"]["warnings"]] for r in (resp1, resp2)]
        assert codes == [["un_system_unavailable"]] * 2
        assert (graph.child_places_batch_calls == after_first) is stored


class TestCatalogueReload:
    def test_a_stored_result_is_not_served_after_the_catalogue_build_changes(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        """A reload changes the origin catalogue build and not the graph generation, so the
        entry stored under the old build must not answer a request bound to the new one."""
        graph = _counting_graph()
        service = fake_catalogue_service()
        served = [FakeCatalogue(build_id="build-a")]
        monkeypatch.setattr(service, "snapshot", lambda: served[0])
        with catalogue_service_module.singleton.poisoned_for_test(service):
            client = _make_client(
                graph=graph, materialise_graph=_materialise_graph(), cache=OptionsResponseCache()
            )
            body = _body(_peers_request(KENYA_DCID))

            client.post("/api/search/options", json=body)
            after_first = graph.child_places_batch_calls
            client.post("/api/search/options", json=body)
            after_repeat = graph.child_places_batch_calls
            served[0] = FakeCatalogue(build_id="build-b")
            client.post("/api/search/options", json=body)

        assert after_repeat == after_first
        assert graph.child_places_batch_calls > after_repeat


class TestRefusalsStillFireOnAWarmCache:
    def test_an_unresolvable_anchor_still_refuses_after_the_cache_is_warm(self):
        graph = _counting_graph()
        client = _make_client(
            graph=graph, materialise_graph=_materialise_graph(), cache=OptionsResponseCache()
        )

        warm = client.post("/api/search/options", json=_body(_peers_request(KENYA_DCID)))
        assert warm.status_code == 200

        bad_identity = _identity(entities={"observationAbout": ["country/DOES_NOT_EXIST"]})
        bad_req = OptionsRequest(
            identity=bad_identity, **{"for": OptionsFor(role="observationAbout", scope="peers")}
        )
        resp = client.post("/api/search/options", json=_body(bad_req))
        assert resp.status_code == 422
        assert resp.headers["content-type"].startswith("application/problem+json")
        assert resp.json()["code"] == "invalid_role_ref"


class TestV1DegradedResultsAreNeverCached(shared.TestDegradedResultsAreNeverCached):
    def test_a_coverage_probe_failure_is_not_cached(self):
        graph = _counting_graph()
        materialise_graph = _FailingFacetsGraphReader(
            arcs=LIFE_EXPECTANCY_ARCS, subjects=LIFE_EXPECTANCY_SUBJECTS
        )
        client = _make_client(
            graph=graph, materialise_graph=materialise_graph, cache=OptionsResponseCache()
        )
        body = _body(_peers_request(KENYA_DCID, include_coverage=True))

        resp1 = client.post("/api/search/options", json=body)
        assert resp1.status_code == 200
        payload1 = resp1.json()
        assert payload1["diagnostics"]["warnings"], "the coverage probe failure must surface"
        probes_after_first = materialise_graph.calls["observation_facets_batch_many"]
        assert probes_after_first >= 1

        resp2 = client.post("/api/search/options", json=body)
        assert resp2.status_code == 200
        assert resp2.json()["diagnostics"]["warnings"]
        # A stored (non-warning) result would have skipped this probe
        # entirely on the second call; a degraded one re-probes every time.
        assert materialise_graph.calls["observation_facets_batch_many"] > probes_after_first

    test_a_place_tie_left_to_the_unit_is_not_cached = None
    test_a_compute_whose_read_its_budget_cut_is_not_cached = None


def _make_client(*, graph: FakeGraph, materialise_graph, cache: OptionsResponseCache) -> TestClient:
    app = search_app(
        graph=graph,
        resolver=make_resolver(graph),
        llm=FakeLLM(),
        sdmx=FakeSdmxClient(observations={}),
        materialise_graph=materialise_graph,
        options_response_cache=cache,
    )
    return TestClient(app, raise_server_exceptions=False)
