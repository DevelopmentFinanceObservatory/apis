"""The public variable cards and facets routes retain their v1 response projections."""

from __future__ import annotations

import threading

import pytest

from dfo_apis.graph.nodes.availability import AVAILABILITY_GAP, COUNTRIES_ONLY_GAP
from dfo_apis.graph.operations import members as members_door
from dfo_apis.graph.operations import node as node_door
from dfo_apis.graph.reads.card_reads import (
    LABELS_GAP,
    NATIONAL_CURRENCY_GAP,
    PLACE_KINDS_GAPS,
)
from dfo_data_tools.datacommons.graph.errors import GraphReadError
from dfo_data_tools.indexes.binding.catalogue import bound_catalogue
from dfo_data_tools.materialise.facets.facet_profile import FacetProfile, read_facet_profiles
from dfo_data_tools.materialise.reads import default_presence
from tests.apis.graph.conftest import FakeGraphNodeReader, wait_until
from tests.apis.graph.doors.support import make_client
from tests.apis.graph.reads.test_node_card import (
    _AFRICA,
    _DEFLATOR,
    _FLOWS,
    _FRANCE,
    _GDP,
    _GERMANY,
    _NODES,
    _OTHER,
    _WEO,
    _coverage,
    _profile_graph,
    _ProfileGraph,
    _Reads,
)
from tests.apis.graph.reads.test_node_card import (
    weo_catalogue as weo_catalogue,
)
from tests.apis.search.support._fake_coverage import FakeCoverageService

pytestmark = pytest.mark.usefixtures("_register_dfo_graph_pack")


def _client(
    graph: FakeGraphNodeReader | None = None,
    profile_graph: _ProfileGraph | None = None,
    node_pool_size: int | None = None,
    coverage: FakeCoverageService | None = None,
):
    profile_graph = profile_graph or _profile_graph()
    return make_client(
        graph=graph or _Reads(),
        coverage=coverage or _coverage(),
        profile_graph=profile_graph,
        availability=profile_graph.scope_availability(),
        node_pool_size=node_pool_size,
    )


@pytest.mark.usefixtures("weo_catalogue")
class TestVariableCard:
    def test_a_card_folds_its_availability_and_names_the_builds_it_read(self, weo_catalogue):
        profile_graph = _profile_graph()
        with bound_catalogue(weo_catalogue):
            elected = read_facet_profiles(
                [_GDP],
                graph=profile_graph,
                availability=profile_graph.scope_availability(),
                coverage=_coverage().snapshot().index,
                max_bytes=1 << 20,
                deadline=None,
            )[_GDP]
        with _client() as client:
            resp = client.get(f"/api/graph/node/{_GDP}")

        assert resp.status_code == 200, resp.text
        assert resp.headers["cache-control"] == "public, max-age=300"
        body = resp.json()
        assert body["built_from"]["coverage_index"] == "test-coverage-stamp-build"
        assert "origin_catalogue" in body["built_from"]
        assert not [gap for gap in body["gaps"] if gap.startswith("stat_var.availability")]
        availability = body["stat_var"]["availability"]
        assert availability["summary"] == {
            "places": {"country": 2},
            "entities": None,
            "first_year": "2000",
            "last_year": "2020",
            "sources": 1,
            "facets": 2,
        }
        assert isinstance(elected, FacetProfile)
        # The reported series holds more observations, so it leads a request naming nothing.
        assert availability["default"]["facets"] == [f.facet_id for f in elected.default]
        assert availability["default"]["facets"] == ["fUSD"]
        [source] = availability["sources"]
        by_method = {
            (series["measurement_method"] or {}).get("label"): series for series in source["series"]
        }
        assert set(by_method) == {None, "estimated"}
        assert by_method["estimated"]["units"]["national_currency"] == {
            "currencies": 1,
            "places": 2,
        }
        assert by_method["estimated"]["units"]["leading"][0]["label"] == "euros"
        assert by_method[None]["units"]["national_currency"] is None

    def test_a_place_counts_under_the_kind_its_own_node_reports(self):
        with _client() as client:
            resp = client.get(f"/api/graph/node/{_DEFLATOR}")

        availability = resp.json()["stat_var"]["availability"]
        assert availability["summary"]["places"] == {"continent": 1, "country": 1}
        unit = availability["sources"][0]["series"][0]["units"]["leading"][0]
        assert unit == {"ref": "Percent", "label": "percent", "places": 2}

    def test_a_batch_reads_each_variables_facets_once_in_its_own_flight(self):
        profile_graph = _profile_graph()
        with _client(profile_graph=profile_graph) as client:
            resp = client.post("/api/graph/nodes", json={"dcids": [_GDP, _DEFLATOR]})

        assert resp.status_code == 200, resp.text
        assert [
            len(node["stat_var"]["availability"]["sources"]) for node in resp.json()["nodes"]
        ] == [
            1,
            1,
        ]
        assert profile_graph.calls["observation_facets_batch_many"] == 2

    def test_a_second_card_reads_no_currency_name_or_place_again(self):
        graph = _Reads()
        with _client(graph=graph) as client:
            first = client.get(f"/api/graph/node/{_GDP}")
            second = client.get(f"/api/graph/node/{_GDP}")
            third = client.get(f"/api/graph/node/{_DEFLATOR}")

        assert first.json()["stat_var"] == second.json()["stat_var"]
        assert third.status_code == 200, third.text
        assert graph.calls["node_subjects"] == 1
        # The deflator's card reads only the facts the first card left unread.
        assert graph.fact_reads == [
            ("Estimated", _GERMANY, _FRANCE),
            ("Percent", _AFRICA),
        ]

    @pytest.mark.parametrize(
        ("stat_var", "failing", "gaps"),
        [
            pytest.param(
                _GDP,
                {"fail_facts": frozenset({"Estimated"})},
                [LABELS_GAP, *PLACE_KINDS_GAPS],
                id="names-and-place-types",
            ),
            pytest.param(
                _FLOWS,
                {"fail_facts": frozenset({"Percent"})},
                [LABELS_GAP],
                id="names-of-a-role-bearing-card",
            ),
            pytest.param(_GDP, {"fail_currencies": True}, [NATIONAL_CURRENCY_GAP], id="currencies"),
        ],
    )
    def test_a_failed_input_read_folds_the_card_with_a_transient_gap(self, stat_var, failing, gaps):
        with _client(graph=_Reads(**failing)) as client:
            resp = client.get(f"/api/graph/node/{stat_var}")

        assert resp.status_code == 200, resp.text
        assert resp.headers["cache-control"] == "no-store"
        body = resp.json()
        assert [gap for gap in body["gaps"] if gap.startswith("stat_var.availability")] == gaps
        availability = body["stat_var"]["availability"]
        [source] = availability["sources"]
        units = [series["units"] for series in source["series"]]
        if PLACE_KINDS_GAPS[0] in gaps:
            assert (availability["summary"]["places"], source["places"]) == (None, None)
            assert availability["default"]["places"] == 2
        if NATIONAL_CURRENCY_GAP in gaps:
            assert [fold["national_currency"] for fold in units] == [None, None]
        if LABELS_GAP in gaps:
            named = [series["measurement_method"] for series in source["series"]]
            named += [
                fold["leading"][0] for fold in units if fold["leading"][0]["ref"] == "Percent"
            ]
            assert [ref["label"] for ref in named if ref is not None] == [None]

    def test_a_currency_read_the_dcp_executor_refuses_folds_the_card_with_a_transient_gap(self):
        profile_graph = _profile_graph()
        held = threading.Event()
        with _client(profile_graph=profile_graph, node_pool_size=1) as client:
            dcp = client.app.state.graph_deps.dcp_executor
            # The node read has returned its worker; hold it until the card's inputs are read.
            profile_graph.before_facets_read = lambda: dcp.submit(held.wait, 5.0)
            try:
                resp = client.get(f"/api/graph/node/{_GDP}")
            finally:
                held.set()

        assert resp.status_code == 200, resp.text
        assert resp.headers["cache-control"] == "no-store"
        assert NATIONAL_CURRENCY_GAP in resp.json()["gaps"]
        [source] = resp.json()["stat_var"]["availability"]["sources"]
        assert [series["units"]["national_currency"] for series in source["series"]] == [None, None]

    def test_a_facts_read_past_the_deadline_fills_the_cache_for_the_next_card(self, monkeypatch):
        monkeypatch.setattr(node_door, "GRAPH_NODE_TIMEOUT_SECONDS", 1)
        release = threading.Event()
        graph = _Reads(release=release)
        with _client(graph=graph) as client:
            first = client.get(f"/api/graph/node/{_GDP}")
            release.set()
            assert graph.facts_landed.wait(timeout=5.0)
            reads = list(graph.fact_reads)
            wait_until(lambda: _card_places(client) is not None)
            second = client.get(f"/api/graph/node/{_GDP}")

        assert first.status_code == 200, first.text
        assert first.headers["cache-control"] == "no-store"
        first_gaps = [g for g in first.json()["gaps"] if g.startswith("stat_var.availability")]
        assert first_gaps == [LABELS_GAP, *PLACE_KINDS_GAPS]
        assert first.json()["stat_var"]["availability"]["summary"]["places"] is None
        assert second.json()["stat_var"]["availability"]["summary"]["places"] == {"country": 2}
        assert second.headers["cache-control"] == "public, max-age=300"
        assert graph.fact_reads == reads == [("Estimated", _GERMANY, _FRANCE)]

    def test_a_profile_miss_gives_a_null_availability_with_a_transient_gap(self):
        profile_graph = _profile_graph()

        def fail() -> None:
            raise GraphReadError("facets unavailable")

        profile_graph.before_facets_read = fail
        with _client(profile_graph=profile_graph) as client:
            resp = client.get(f"/api/graph/node/{_GDP}")

        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["stat_var"]["availability"] is None
        assert AVAILABILITY_GAP in body["gaps"]
        assert resp.headers["cache-control"] == "no-store"


def _card_places(client) -> dict | None:
    return client.get(f"/api/graph/node/{_GDP}").json()["stat_var"]["availability"]["summary"][
        "places"
    ]


def _facets(client, dcid: str = _GDP, **query: str):
    return client.get(f"/api/graph/node/{dcid}/members", params={"relation": "facets", **query})


@pytest.mark.usefixtures("weo_catalogue")
class TestFacetsRelation:
    @pytest.mark.parametrize(
        ("query", "refs"),
        [
            pytest.param({}, ["fEUR", "fUSD"], id="open"),
            pytest.param({"unit": "CurrencyEUR"}, ["fEUR"], id="unit"),
            pytest.param({"measurement_method": "Estimated"}, ["fEUR"], id="method"),
            pytest.param({"measurement_method": ""}, ["fUSD"], id="no-stated-method"),
            pytest.param({"source": _WEO, "unit": "CurrencyUSD"}, ["fUSD"], id="source-and-unit"),
            pytest.param({"source": _OTHER}, [], id="another-source"),
        ],
    )
    def test_a_variables_facets_filter_and_order_by_facet_id(self, query, refs):
        with _client() as client:
            resp = _facets(client, **query)

        assert resp.status_code == 200, resp.text
        page = resp.json()
        assert [item["ref"] for item in page["items"]] == refs
        assert (page["complete"], page["total"], page["gaps"]) == (True, len(refs), [])
        assert page["built_from"]["coverage_index"] == "test-coverage-stamp-build"
        assert resp.headers["cache-control"] == "public, max-age=300"

    def test_a_facet_item_carries_its_source_unit_method_and_span(self):
        with _client() as client:
            [item] = _facets(client, unit="CurrencyEUR").json()["items"]

        assert item == {
            "ref": "fEUR",
            "label": None,
            "source": {
                "ref": _WEO,
                "label": item["source"]["label"],
                "documentation": f"/api/graph/documentation/{_WEO}",
            },
            "unit": {"ref": "CurrencyEUR", "label": "euros"},
            "measurement_method": {"ref": "Estimated", "label": "estimated"},
            "observation_period": "P1Y",
            "scaling": None,
            "first_year": "2019",
            "last_year": "2020",
            "observations": 4,
            "places": 2,
        }

    def test_the_cursor_walks_the_facets_in_order(self):
        with _client() as client:
            first = _facets(client, limit="1").json()
            second = _facets(client, limit="1", cursor=first["next_cursor"]).json()

        assert [item["ref"] for item in first["items"] + second["items"]] == ["fEUR", "fUSD"]
        assert second["next_cursor"] is None

    @pytest.mark.parametrize(
        ("dcid", "status", "code"),
        [
            pytest.param(_FRANCE, 400, "request_invalid", id="held-non-variable"),
            pytest.param("dc/Unheld", 404, "node_not_held", id="unheld"),
        ],
    )
    def test_a_node_that_is_no_variable_has_no_facets(self, dcid, status, code):
        with _client() as client:
            resp = _facets(client, dcid=dcid)

        assert resp.status_code == status, resp.text
        assert resp.json()["code"] == code

    @pytest.mark.parametrize(
        "other",
        [
            pytest.param({"unit": "CurrencyUSD"}, id="unit"),
            pytest.param({"measurement_method": ""}, id="no-stated-method"),
            pytest.param({"measurement_method": "Estimated"}, id="method"),
            pytest.param({"source": _WEO}, id="source"),
        ],
    )
    def test_a_cursor_sent_with_other_filters_is_refused(self, other):
        with _client() as client:
            first = _facets(client, limit="1").json()
            resp = _facets(client, limit="1", cursor=first["next_cursor"], **other)

        assert resp.status_code == 400, resp.text
        assert resp.json()["pointer"] == "/cursor"

    @pytest.mark.parametrize("name", ["source", "unit", "measurement_method"])
    def test_another_relation_refuses_a_facet_filter(self, name):
        with _client() as client:
            resp = client.get(
                f"/api/graph/node/{_WEO}/members", params={"relation": "variables", name: "x"}
            )

        assert resp.status_code == 400, resp.text
        assert resp.json()["pointer"] == f"/{name}"

    def test_a_countries_only_profile_carries_the_cards_permanent_gap(self, monkeypatch):
        # Past the every-place cap, the default scope falls back to the countries with data.
        monkeypatch.setattr(default_presence, "MAX_EVERY_PLACE", 1)
        with _client() as client:
            card = client.get(f"/api/graph/node/{_GDP}")
            resp = _facets(client)

        assert COUNTRIES_ONLY_GAP in card.json()["gaps"]
        assert resp.status_code == 200, resp.text
        page = resp.json()
        assert [item["ref"] for item in page["items"]] == ["fEUR", "fUSD"]
        assert (page["complete"], page["gaps"]) == (True, [COUNTRIES_ONLY_GAP])
        assert resp.headers["cache-control"] == "public, max-age=300"

    def test_a_surface_that_reads_no_profiles_lists_nothing_and_is_cached(self):
        with make_client(graph=FakeGraphNodeReader(nodes=_NODES)) as client:
            resp = _facets(client)

        assert resp.status_code == 200, resp.text
        page = resp.json()
        assert (page["items"], page["complete"], page["total"]) == ([], False, None)
        assert page["gaps"] == ["facets_not_served"]
        assert resp.headers["cache-control"] == "public, max-age=300"

    def test_a_failed_label_read_leaves_labels_null_and_is_not_cached(self):
        with _client(graph=_Reads(fail_facts=frozenset({"Estimated"}))) as client:
            resp = _facets(client)

        assert resp.status_code == 200, resp.text
        page = resp.json()
        assert [item["ref"] for item in page["items"]] == ["fEUR", "fUSD"]
        assert page["items"][0]["measurement_method"] == {"ref": "Estimated", "label": None}
        assert page["gaps"] == ["labels_not_read"]
        assert resp.headers["cache-control"] == "no-store"

    def test_the_variable_check_takes_no_driver_while_every_driver_is_held(self, monkeypatch):
        """Two cold cards leave both facts drivers reading; the relation still learns its node
        is a variable, from one read on the DCP-read executor, and lists the facets."""
        monkeypatch.setattr(node_door, "GRAPH_NODE_TIMEOUT_SECONDS", 1)
        monkeypatch.setattr(members_door, "GRAPH_NODE_TIMEOUT_SECONDS", 1)
        release = threading.Event()
        graph = _Reads(release=release, hold=frozenset({_FRANCE, _AFRICA}))
        with _client(graph=graph) as client:
            try:
                for stat_var in (_GDP, _DEFLATOR):
                    client.get(f"/api/graph/node/{stat_var}")
                resp = _facets(client)
            finally:
                release.set()

        assert resp.status_code == 200, resp.text
        assert [item["ref"] for item in resp.json()["items"]] == ["fEUR", "fUSD"]

    def test_a_failed_variable_check_refuses_retryably(self):
        with _client(graph=_Reads(fail_facts=frozenset({_GDP}))) as client:
            resp = _facets(client)

        assert resp.status_code == 503, resp.text
