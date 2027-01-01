"""Graph routes through the composed app, using the existing Graph readers and test release."""

import base64
import json
from collections.abc import Iterator
from dataclasses import replace
from datetime import timedelta
from hashlib import sha256
from io import BytesIO
from types import SimpleNamespace
from urllib.parse import parse_qsl, urlsplit

import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient

from dfo_apis.datasets.runtime.config import Grant
from dfo_apis.graph.app import graph_surface
from dfo_apis.graph.nodes.variables_table import TABLE_MEDIA_TYPE
from dfo_apis.graph.operations import explorer
from dfo_apis.graph.operations.schema import SchemaReadFailed, freeze
from dfo_apis.graph.reads.deps import GraphDepsCell, GraphDepsNotSet
from dfo_apis.graph.schema.schema_models import SchemaDocument, SchemaTerm, SchemaTerms
from dfo_apis.stores.artifacts.errors import ArtifactWriteError
from dfo_apis.stores.artifacts.store import StoredArtifact, Tier
from dfo_apis.v2 import graph as graph_routes
from dfo_apis.v2.graph import NAMES_PATH, NODES_PATH
from dfo_apis.v2.mount import RouteGroup, build_v2_app, mount_v2
from dfo_data_tools.datacommons.graph.errors import GraphDeadlineExceededError, GraphReadError
from dfo_data_tools.datacommons.graph.transport import FrontDoorRefused
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.datacommons.graph.wire.records import SubjectPage
from dfo_data_tools.indexes.binding.catalogue import note_un_blocked_places
from dfo_data_tools.indexes.binding.release import served_origin_key
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import DatasetRef
from dfo_data_tools.indexes.series_coverage.schema import FacetMetadata, RoleNames
from dfo_data_tools.platform.web.app import create_app
from tests.apis.graph.conftest import FakeGraphNodeReader
from tests.apis.graph.reads.test_node_card import (
    DEFAULT_SCOPE_CHILD_TYPE,
    DEFAULT_SCOPE_PARENT,
    _ProfileGraph,
)
from tests.apis.graph.schema.test_node_view import ARCS, FakeGraph
from tests.apis.search.support._fake_coverage import FakeCoverageService, build_coverage_index
from tests.apis.v2.support import WITH_V1
from tests.data_tools.indexes.origin_catalogue.support import (
    CRS,
    CRS_VARIABLE,
    EUROSTAT_GDP,
    GDP,
    UN_VARIABLE,
    WDI,
    WDI_DATASET,
)
from tests.search_catalogue.support import origin_snapshot
from tests.service_accounts import granting, service_headers

_PATH = "/v2/graph/node"
_READER = "graph-reader"
_PUBLISHER = "graph-publish-only"
_CODES_PATH = "/internal/graph/codes"
_CRS_SYSTEM = "CRSPurposeCodeEnum"
_FIRST_PARTY = service_headers(_READER)
_OECD = "dc/s/OrganisationForEconomicCo-operationAndDevelopmentOecd"
_CRS_DATASET = "dataset/CreditorReportingSystem"
_UN_PROPERTY = "unCode"
_UNADMITTED_DATASET = "dc/d/WorldBank_InternationalDebtStatistics"
_EXCLUDED = "dc/base/WorldBank_IDS"
_KENYA = {
    "id": "country/KEN",
    "kind": "place",
    "place_type": "country",
    "label": "Kenya",
    "origin": "base",
    "description": "A country in East Africa.",
}


class _Graph(FakeGraphNodeReader):
    def node_arcs_many(self, dcids, *, properties, **kwargs):
        if "deadline" in dcids:
            raise GraphDeadlineExceededError("fixture deadline")
        if "upstream" in dcids:
            raise GraphReadError("fixture upstream failure", upstream_status=401)
        if "etc/passwd" in dcids:
            raise GraphReadError("fixture refusal", upstream_status=403) from FrontDoorRefused()
        return super().node_arcs_many(dcids, properties=properties, **kwargs)


class _ModelGraph(FakeGraph):
    def _target(self, subject, prop, value):
        target = super()._target(subject, prop, value)
        if subject in {"crsPurpose", "country/KEN"}:
            return replace(target, provenances=(CRS,))
        if subject == _UN_PROPERTY:
            return replace(target, provenances=("undata/p/WHO",))
        return target


class _Store:
    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.fail = False

    def put(self, data: bytes, *, tier: Tier) -> StoredArtifact:
        if self.fail:
            raise ArtifactWriteError(object_name="fixture", digest="fixture")
        digest = sha256(data).hexdigest()
        previous = digest in self.objects
        self.objects.setdefault(digest, data)
        return StoredArtifact(digest, tier, "fixture", digest, len(data), previous)

    def signed_location_url(
        self,
        digest,
        *,
        tier,
        bucket,
        object_name,
        ttl,
        response_type,
        response_disposition,
        method,
    ) -> str:
        self.signed_for = method
        assert (tier, bucket, object_name) == (Tier.working, "fixture", digest)
        assert ttl == timedelta(minutes=5)
        assert response_type == TABLE_MEDIA_TYPE
        assert response_disposition == 'attachment; filename="indicators.parquet"'
        return f"https://files.example/{digest}"


@pytest.fixture
def graph_client(
    serve_catalogue, tmp_path, _shared_resolvekit_pack
) -> Iterator[tuple[TestClient, GraphDepsCell, _Store]]:
    snapshot = origin_snapshot(tmp_path)
    rows = dict(snapshot.tables.provenances)
    rows[EUROSTAT_GDP] = replace(rows[EUROSTAT_GDP], source=rows[CRS].source)
    rows[CRS] = replace(rows[CRS], dataset=DatasetRef(ref=_CRS_DATASET, label="CRS"))
    snapshot = replace(
        snapshot,
        manifest=replace(snapshot.manifest, build_id="v2-graph-fixture"),
        tables=replace(
            snapshot.tables,
            provenances=rows,
            **{
                table: {_CRS_DATASET if ref == CRS else ref: row for ref, row in keyed.items()}
                for table in ("dataset_facts", "source_documentation")
                for keyed in [getattr(snapshot.tables, table)]
            },
        ),
    )
    source = snapshot.provenance(WDI)
    assert source is not None
    serve_catalogue(snapshot)
    coverage = FakeCoverageService(
        build_coverage_index(
            [
                (CRS_VARIABLE, "annual", "country/KEN", "country/USA", [2012, 2014]),
                (CRS_VARIABLE, "annual", "country/FRA", "country/KEN", [2017]),
            ],
            role_names={CRS_VARIABLE: RoleNames("financingProvider", "financingRecipient")},
            facet_metadata={"annual": FacetMetadata(provenance_id=CRS)},
        )
    )
    cell = GraphDepsCell()
    store = _Store()
    graph = _Graph(
        nodes={
            "country/GLP": {"typeOf": ("Country",), "name": ("Guadeloupe",)},
            "country/KEN": {
                "typeOf": ("Country",),
                "name": ("Kenya",),
                "description": (_KENYA["description"],),
            },
            "country/GBR": {"typeOf": ("Country",), "name": ("United Kingdom",)},
            "CRSPurposeCode12220": {"typeOf": (_CRS_SYSTEM,), "name": ("basic health care",)},
            "CRSPurposeCode11260": {
                "typeOf": (_CRS_SYSTEM,),
                "name": ("lower secondary education",),
            },
            "CRSPurposeCode11321": {
                "typeOf": (_CRS_SYSTEM,),
                "name": ("lower secondary education",),
            },
            GDP: {"typeOf": ("StatisticalVariable",), "name": ("GDP",)},
            CRS_VARIABLE: {"typeOf": ("StatisticalVariable",), "name": ("Official aid",)},
            _OECD: {"typeOf": ("Source",), "name": ("OECD",)},
            _CRS_DATASET: {"typeOf": ("Dataset",), "name": ("CRS",)},
            _UNADMITTED_DATASET: {
                "typeOf": ("Dataset",),
                "name": ("International Debt Statistics",),
            },
            _EXCLUDED: {"typeOf": ("Provenance",), "name": ("International Debt Statistics",)},
            "crsPurpose": {"typeOf": ("Property",), "name": ("CRS purpose",)},
            UN_VARIABLE: {"typeOf": ("StatisticalVariable",), "name": ("Child mortality",)},
            WDI: {"typeOf": ("Provenance",), "name": ("World Development Indicators",)},
            "dc/d/WHO_GHO": {
                "typeOf": ("Dataset",),
                "name": ("Global Health Observatory",),
                "isPartOf": ("dc/s/WHO",),
            },
            "dc/base/WHO_GHO": {
                "typeOf": ("Provenance",),
                "name": ("GHO_csv",),
                "isPartOf": ("dc/d/WHO_GHO",),
            },
            "Person": {
                "typeOf": ("Class",),
                "name": ("Person",),
                "description": ("A person.",),
            },
            "Male": {"typeOf": ("Gender",), "name": ("Male",)},
            source.source.ref: {"typeOf": ("Source",), "name": (source.source.label,)},
        },
        subjects={
            (_UNADMITTED_DATASET, "isPartOf"): SubjectPage(dcids=(_EXCLUDED,), truncated=False),
        },
    )

    def observation_years(variables, places, needs_dates, *, deadline):
        assert served_origin_key()
        assert needs_dates and deadline is not None
        if variables == [UN_VARIABLE] and places == ["country/KEN"]:
            note_un_blocked_places(places)
            return {}
        return (
            {
                variables[0]: {
                    places[0]: [
                        Facet(2, "2001", "2005", dates=("2001", "2005")),
                    ]
                }
            }
            if variables == [GDP] and places == ["country/KEN"]
            else {}
        )

    profile_graph = _ProfileGraph(
        facets={
            (GDP, "country/KEN"): [
                Facet(2, "2001", "2005", facet_id="GDP", provenance_id=WDI, unit="CurrencyUSD")
            ],
        },
        child_places={(DEFAULT_SCOPE_PARENT, DEFAULT_SCOPE_CHILD_TYPE): ["country/KEN"]},
    )
    outer = create_app(
        [
            graph_surface(
                graph=graph,
                deps_cell=cell,
                read_observations=observation_years,
                coverage=coverage,
                view_graph=_ModelGraph(
                    (
                        *ARCS,
                        ("crsPurpose", "typeOf", "Property"),
                        ("country/KEN", "typeOf", "Country"),
                    )
                ),
                un_view_graph=_ModelGraph(((_UN_PROPERTY, "typeOf", "Property"),)),
                un_graph=FakeGraph(()),
                profile_graph=profile_graph,
                availability=profile_graph.scope_availability(),
            )
        ]
    )
    principals = granting({_READER: Grant.refresh, _PUBLISHER: Grant.publish})
    v2 = build_v2_app(
        [RouteGroup.GRAPH],
        graph_deps=cell,
        graph_artifacts=lambda: store,
        datasets=SimpleNamespace(principals=principals),
    )
    mount_v2(outer, v2)
    assert not cell.is_set
    with TestClient(outer, raise_server_exceptions=False) as client:
        assert cell.is_set
        yield client, cell, store
    assert not cell.is_set
    with pytest.raises(GraphDepsNotSet):
        cell.get()


def test_graph_group_requires_an_active_surface_cell() -> None:
    with pytest.raises(RuntimeError, match="DFO_GRAPH_SURFACE"):
        build_v2_app([RouteGroup.GRAPH])
    v2 = build_v2_app([RouteGroup.GRAPH], graph_deps=GraphDepsCell())
    with pytest.raises(RuntimeError, match="lifespan"), TestClient(v2):
        pass
    response = TestClient(v2).get(_PATH, params={"id": "country/KEN"})
    assert response.status_code == 503
    assert response.json()["code"] == "service_unavailable"


def test_graph_batch_matches_fixture_nodes_and_revalidates(graph_client) -> None:
    client, _, _ = graph_client
    params = [("id", "country/KEN"), ("id", "missing"), ("id", "country/KEN")]
    response = client.get(_PATH, params=params)
    assert response.status_code == 200, response.text
    assert response.json() == {
        "mode": "batch",
        "items": [_KENYA, {"id": "missing", "status": "not_held"}, _KENYA],
    }
    legacy = client.get("/api/graph/node/country/KEN")
    if WITH_V1:
        assert legacy.json()["label"] == _KENYA["label"]
    else:
        assert legacy.status_code == 404
    assert (
        client.get(
            _PATH, params=params, headers={"If-None-Match": response.headers["etag"]}
        ).status_code
        == 304
    )


def test_a_dataset_has_its_own_name_and_a_provenance_that_of_its_dataset(graph_client) -> None:
    client, _, _ = graph_client
    nodes = ["dc/d/WHO_GHO", "dc/base/WHO_GHO"]

    details = [client.get(f"{_PATH}/detail", params={"id": node}) for node in nodes]

    assert [each.json()["label"] for each in details] == ["Global Health Observatory"] * 2


def test_typed_graph_batch_and_name_lookup(graph_client) -> None:
    client, cell, _ = graph_client
    policy = cell.get().membership
    assert policy is not None
    group = next(group for group in policy if group.kind == "group" and group.dated)
    assert client.get(_PATH, params={"id": GDP}).status_code == 200
    ids = {"id": [group.ref, "missing", GDP, WDI]}
    response = client.get(NODES_PATH, params=ids, headers=_FIRST_PARTY)
    assert response.status_code == 200, response.text
    assert response.headers["cache-control"] == "no-store"
    assert "/api/" not in response.text
    assert response.json()["mode"] == "batch"
    found, missing, indicator, source = response.json()["items"]
    assert missing == {"id": "missing", "status": "not_held"}
    assert found["detail"]["kind"] == "group"
    assert client.get(found["detail"]["links"]["members"]).json()["count"] > 1
    assert indicator["detail"]["stat_var"]["definition"]
    availability = indicator["detail"]["stat_var"]["availability"]
    assert availability["sources"][0]["source"]["documentation"].startswith(f"{_PATH}/detail?")
    assert availability["default"]["source"]["documentation"].startswith(f"{_PATH}/detail?")
    detail = source["detail"]
    assert client.get(detail[detail["kind"]]["documentation"]).json()["documentation"]
    lookup = client.get(
        NAMES_PATH, params={"name": ["Kenya", "Unheard of location"]}, headers=_FIRST_PARTY
    ).json()
    assert lookup["mode"] == "lookup"
    names = lookup["items"]
    assert names[0]["node"] == {**_KENYA, "entity_kind": "country"}
    assert names[0]["resolution"]["entity"]["ref"] == "country/KEN"
    assert names[0]["resolution"]["status"] == "found"
    assert names[1]["resolution"]["status"] == "not_found"
    assert names[1]["status"] == "not_held"
    assert isinstance(names[1]["near_matches"], list)


@pytest.mark.parametrize(
    ("path", "params"),
    [
        (NODES_PATH, {"id": "country/KEN"}),
        (NAMES_PATH, {"name": "Kenya"}),
        (_CODES_PATH, {"code_system": _CRS_SYSTEM, "name": "PHC"}),
    ],
    ids=["nodes", "names", "codes"],
)
@pytest.mark.parametrize("headers", [{}, {"x-dfo-service-token": "wrong"}], ids=["none", "wrong"])
def test_first_party_graph_reads_refuse_a_caller_without_a_verified_account(
    graph_client, path, params, headers
) -> None:
    client, _, _ = graph_client
    refused = client.get(path, params=params, headers=headers)
    assert refused.status_code == 401, refused.text
    assert refused.json()["code"] == "unauthenticated"


@pytest.mark.parametrize(
    ("path", "params"),
    [
        (_PATH, {"id": "country/KEN", "view": "typed"}),
        (_PATH, {"name": "Kenya", "view": "typed"}),
        (_PATH, {"kind": "group", "view": "typed"}),
        (f"{_PATH}/detail", {"id": "Male", "view": "model"}),
        (f"{_PATH}/detail", {"id": "country/KEN", "view": "typed"}),
    ],
    ids=["batch", "lookup", "browse", "detail-model", "detail-typed"],
)
def test_graph_routes_refuse_a_view_naming_the_parameter(graph_client, path, params) -> None:
    client, _, _ = graph_client
    refused = client.get(path, params=params)
    assert refused.status_code == 400, refused.text
    assert (refused.json()["code"], refused.json()["parameter"]) == ("request_invalid", "view")


def test_typed_graph_resolves_codes_in_the_requested_system(graph_client) -> None:
    client, _, _ = graph_client
    names = ["basic health care", "phc", "lower secondary education", "Kenya"]
    response = client.get(
        _CODES_PATH, params={"code_system": _CRS_SYSTEM, "name": names}, headers=_FIRST_PARTY
    )
    assert response.status_code == 200, response.text
    assert response.headers["cache-control"] == "no-store"
    assert "/api/" not in response.text
    lookup = response.json()
    assert lookup["mode"] == "lookup"
    assert [item["name"] for item in lookup["items"]] == names
    exact, alias, ambiguous, missing = lookup["items"]
    for item in (exact, alias):
        assert (item["status"], item["resolution"]["status"]) == ("found", "found")
        assert item["node"]["id"] == "CRSPurposeCode12220"
        assert item["node"]["kind"] == item["node"]["entity_kind"] == "code"
        assert item["node"]["description"]
        assert item["resolution"]["entity"] == {
            "ref": "CRSPurposeCode12220",
            "kind": "code",
            "label": "basic health care",
        }
        assert item["resolution"]["members"] is None
    assert exact["resolution"]["matched"] == {"text": "basic health care", "as": "name"}
    assert alias["resolution"]["matched"] == {"text": "PHC", "as": "alias"}
    assert (ambiguous["status"], ambiguous["resolution"]["status"]) == ("ambiguous", "ambiguous")
    assert {choice["id"] for choice in ambiguous["choices"]} == {
        "CRSPurposeCode11260",
        "CRSPurposeCode11321",
    }
    assert {choice["entity_kind"] for choice in ambiguous["choices"]} == {"code"}
    assert (missing["status"], missing["resolution"]["status"]) == ("not_held", "not_found")
    assert isinstance(missing["near_matches"], list)

    other_system = client.get(
        _CODES_PATH,
        params={"code_system": "DAC1AidTypeEnum", "name": "basic health care"},
        headers=_FIRST_PARTY,
    )
    assert other_system.status_code == 200, other_system.text
    assert other_system.json()["items"][0]["resolution"]["status"] == "not_found"


def test_typed_graph_codes_require_the_refresh_grant(graph_client) -> None:
    client, _, _ = graph_client
    refused = client.get(
        _CODES_PATH,
        params={"code_system": _CRS_SYSTEM, "name": "PHC"},
        headers=service_headers(_PUBLISHER),
    )
    assert (refused.status_code, refused.json()["code"]) == (403, "forbidden")


@pytest.mark.parametrize(
    "params",
    [
        pytest.param({}, id="missing"),
        pytest.param({"code_system": ""}, id="empty"),
        pytest.param({"code_system": " "}, id="blank"),
        pytest.param({"code_system": [_CRS_SYSTEM, _CRS_SYSTEM]}, id="repeated"),
        pytest.param({"code_system": "CRS purpose"}, id="malformed"),
        pytest.param({"code_system": "UnknownEnum"}, id="unknown"),
        pytest.param({"code_system": "country/KEN"}, id="different-kind"),
        pytest.param({"code_system": "a" * 201}, id="too-long"),
    ],
)
def test_typed_graph_codes_reject_an_invalid_code_system(graph_client, params) -> None:
    client, _, _ = graph_client
    refused = client.get(_CODES_PATH, params={**params, "name": "PHC"}, headers=_FIRST_PARTY)
    assert refused.status_code == 400, refused.text
    assert (refused.json()["code"], refused.json()["parameter"]) == (
        "request_invalid",
        "code_system",
    )


def test_typed_graph_codes_limit_names(graph_client) -> None:
    client, _, _ = graph_client
    params = {"code_system": _CRS_SYSTEM}
    allowed = client.get(_CODES_PATH, params={**params, "name": ["PHC"] * 25}, headers=_FIRST_PARTY)
    assert allowed.status_code == 200, allowed.text
    assert len(allowed.json()["items"]) == 25
    for names in ([], [""], ["a" * 201], ["PHC"] * 26):
        refused = client.get(_CODES_PATH, params={**params, "name": names}, headers=_FIRST_PARTY)
        assert refused.status_code == 400, refused.text
        assert (refused.json()["code"], refused.json()["parameter"]) == ("request_invalid", "name")


def test_typed_graph_names_inline_members_on_request(graph_client) -> None:
    client, _, _ = graph_client
    params = {"name": "G20"}
    match = client.get(NAMES_PATH, params=params, headers=_FIRST_PARTY).json()["items"][0]
    assert match["resolution"]["members"].startswith("/v2/graph/node/members?")
    assert client.get(match["resolution"]["members"]).status_code == 200
    inline = client.get(
        NAMES_PATH, params={**params, "expand_members": "true"}, headers=_FIRST_PARTY
    )
    members = inline.json()["items"][0]["resolution"]["members"]
    assert len(members) == match["resolution"]["member_count"]
    assert members[0]["ref"].startswith("country/")


def test_graph_name_and_kind_have_distinct_shapes(graph_client) -> None:
    client, _, _ = graph_client
    names = client.get(_PATH, params=[("name", "Kenya"), ("name", "Unheard of location")])
    assert names.status_code == 200, names.text
    assert names.json() == {
        "mode": "lookup",
        "items": [
            {"name": "Kenya", "status": "found", "node": _KENYA},
            {"name": "Unheard of location", "status": "not_held"},
        ],
    }
    places = client.get(_PATH, params={"kind": "place", "page_size": 500}).json()["items"]
    types = {place["id"]: place["place_type"] for place in places}
    assert (types["africa"], types["EasternAfrica"]) == ("continent", "subregion")
    page = client.get(_PATH, params={"kind": "group", "page_size": 1})
    assert page.status_code == 200, page.text
    first = page.json()
    assert (first["mode"], first["kind"]) == ("browse", "group")
    assert first["items"][0]["count"] > 0
    continued = client.get(_PATH, params={"kind": "group", "page_token": first["next_page_token"]})
    assert continued.status_code == 200
    assert first["items"][0] not in continued.json()["items"]
    token = first["next_page_token"]
    position = json.loads(base64.urlsafe_b64decode(token + "=" * (-len(token) % 4)))
    unstorable = [
        base64.urlsafe_b64encode(json.dumps({**position, "d": text}).encode()).decode().rstrip("=")
        for text in ("\ud800", "\x00")
    ]
    for kind, bad in (("place", token), *(("group", each) for each in unstorable)):
        invalid = client.get(_PATH, params={"kind": kind, "page_token": bad})
        assert invalid.status_code == 400
        assert invalid.json()["parameter"] == "page_token"


def test_a_name_with_no_match_suggests_the_nodes_the_graph_has(graph_client) -> None:
    client, _, _ = graph_client
    held, unheld, unknown = client.get(_PATH, params={"name": ["Keny", "Lagos", "zzqqxv"]}).json()[
        "items"
    ]
    assert held["near_matches"] == [_KENYA]
    # The resolver suggests Laos, which this graph has no node for.
    assert unheld == {"name": "Lagos", "status": "not_held"}
    assert unknown == {"name": "zzqqxv", "status": "not_held"}


def test_graph_includes_paginates_and_checks_date_and_projection(graph_client) -> None:
    client, cell, _ = graph_client
    policy = cell.get().membership
    assert policy is not None
    group = next(group for group in policy if group.kind == "group" and group.dated)
    params = {"id": group.ref, "relation": "includes", "page_size": 1}
    page = client.get(f"{_PATH}/members", params=params)
    assert page.status_code == 200, page.text
    body = page.json()
    assert body["count"] > 1
    dated = client.get(f"{_PATH}/members", params={**params, "as_of": "2020-01-01"})
    assert dated.status_code == 200, dated.text
    mismatched = client.get(
        f"{_PATH}/members",
        params={
            **params,
            "page_token": body["next_page_token"],
            "projection": "territories",
        },
    )
    assert mismatched.status_code == 400
    assert mismatched.json()["parameter"] == "page_token"
    wrong = client.get(
        f"{_PATH}/members", params={**params, "relation": "code", "as_of": "2020-01-01"}
    )
    assert wrong.status_code == 400
    assert wrong.json()["parameter"] == "as_of"
    invalid_date = client.get(f"{_PATH}/members", params={**params, "as_of": "0"})
    assert invalid_date.status_code == 400
    assert invalid_date.json()["parameter"] == "as_of"
    for query in ({"relation": "code", "projection": "countries"}, {"projection": "moons"}):
        refused = client.get(f"{_PATH}/members", params={**params, **query})
        assert (refused.status_code, refused.json()["parameter"]) == (400, "projection"), query


@pytest.mark.parametrize(
    ("node", "projection", "listed"),
    [
        pytest.param("asia", None, True, id="a-region"),
        pytest.param("asia", "places", True, id="a-region-by-name"),
        pytest.param("asia", "countries", False, id="un-members-alone"),
        pytest.param("DACMiddleEast", None, True, id="a-regional-total"),
    ],
)
def test_graph_includes_lists_every_place_a_figure_counts(
    graph_client, node, projection, listed
) -> None:
    client, _, _ = graph_client
    params = {"id": node, "relation": "includes", "page_size": 200}
    page = client.get(
        f"{_PATH}/members", params=params | ({"projection": projection} if projection else {})
    )
    assert page.status_code == 200, page.text
    body = page.json()
    assert ("country/PSE" in {item["id"] for item in body["items"]}) is listed
    assert body["count"] == len(body["items"])
    if node == "asia" and listed:
        regions = client.get(_PATH, params={"kind": "place", "page_size": 200}).json()["items"]
        assert body["count"] == next(item["count"] for item in regions if item["id"] == node)


def test_a_member_the_membership_has_no_name_for_takes_the_graphs(graph_client) -> None:
    client, _, _ = graph_client
    params = {"id": "Caribbean", "relation": "includes", "projection": "territories"}
    items = client.get(f"{_PATH}/members", params=params).json()["items"]
    assert {"id": "country/GLP", "label": "Guadeloupe"} in items


def test_graph_details_use_the_place_read_and_refuse_missing_nodes(graph_client) -> None:
    client, _, _ = graph_client
    assert client.get(f"{_PATH}/detail", params={"id": "country/KEN"}).json() == _KENYA
    response = client.get(f"{_PATH}/detail", params={"id": GDP, "place": "country/KEN"})
    assert response.status_code == 200, response.text
    assert response.json()["coverage"] == {
        "place": "country/KEN",
        "years": [2001, 2005],
        "complete": True,
    }
    missing = client.get(f"{_PATH}/detail", params={"id": "missing"})
    assert missing.status_code == 404
    assert missing.json()["parameter"] == "id"

    documentation = client.get(f"{_PATH}/detail", params={"id": WDI})
    assert documentation.status_code == 200, documentation.text
    assert documentation.json()["documentation"]["details"]
    assert "licence" in documentation.json()["documentation"]
    assert "license" not in documentation.json()["documentation"]
    roots = client.get(_PATH, params={"kind": "source"})
    assert roots.status_code == 200, roots.text
    source = next(item for item in roots.json()["items"] if item["label"] == "World Bank")
    root = client.get(f"{_PATH}/detail", params={"id": source["id"]})
    assert root.status_code == 200, root.text
    assert source["catalogue"] == root.json()["documentation"]
    assert len(source["catalogue"]["datasets"]) == source["count"]

    model = client.get(f"{_PATH}/detail", params={"id": "Person"})
    assert model.status_code == 200, model.text
    assert model.json()["kind"] == "class"
    assert model.json()["neighbours"]["centre"]["ref"] == "Person"
    batch = client.get(_PATH, params={"id": "Person"}).json()["items"][0]
    assert batch["description"] == model.json()["description"] == "A person."


@pytest.mark.parametrize(
    ("dcid", "status", "code"),
    [
        ("deadline", 504, "deadline_exceeded"),
        ("upstream", 502, "upstream_error"),
    ],
)
def test_graph_preserves_retryable_failures(graph_client, dcid, status, code) -> None:
    client, _, _ = graph_client
    response = client.get(_PATH, params={"id": dcid})
    assert response.status_code == status, response.text
    assert response.json()["code"] == code
    assert response.headers["Retry-After"]
    assert response.headers["Cache-Control"] == "no-store"


@pytest.mark.parametrize(
    "path",
    [_PATH, f"{_PATH}/detail", "/internal/graph/nodes", "/internal/graph/schema/node"],
)
def test_graph_ids_the_front_door_refuses_are_the_callers_to_fix(
    graph_client, path, monkeypatch
) -> None:
    client, _, _ = graph_client

    async def refused(*args, **kwargs):
        error = GraphReadError("fixture refusal", upstream_status=403)
        error.__cause__ = FrontDoorRefused()
        raise SchemaReadFailed(error)

    monkeypatch.setattr(explorer, "get_schema_node", refused)
    response = client.get(path, params={"id": "etc/passwd"}, headers=_FIRST_PARTY)
    assert response.status_code == 400, response.text
    problem = response.json()
    assert (problem["code"], problem["parameter"]) == ("request_invalid", "id")


def test_graph_parquet_is_signed_from_the_same_table_and_deduplicated(graph_client) -> None:
    client, cell, store = graph_client
    params = {"kind": "indicator", "format": "parquet"}
    first = client.get(_PATH, params=params, follow_redirects=False)
    assert first.status_code == 302, first.text
    assert first.headers["Cache-Control"] == "no-store"
    assert "ETag" not in first.headers
    (content,) = store.objects.values()
    legacy = client.get("/api/graph/variables/table")
    if WITH_V1:
        assert legacy.status_code == 200 and legacy.content == content
    else:
        assert legacy.status_code == 404
    table = pq.read_table(BytesIO(content))
    assert table.column_names == ["stat_var", "name", "origins", "datasets", "sources"]
    rows = {row["stat_var"]: row for row in table.to_pylist()}
    assert {GDP, CRS_VARIABLE} <= rows.keys()
    assert WDI_DATASET in rows[GDP]["datasets"]
    assert _CRS_DATASET in rows[CRS_VARIABLE]["datasets"]
    second = client.get(_PATH, params=params, follow_redirects=False)
    assert second.headers["Location"] == first.headers["Location"]
    assert len(store.objects) == 1
    store.fail = True
    broken = client.get(_PATH, params=params, follow_redirects=False)
    assert broken.status_code == 503
    assert broken.json()["code"] == "service_unavailable"

    with TestClient(build_v2_app([RouteGroup.GRAPH], graph_deps=cell)) as graph_without_datasets:
        assert graph_without_datasets.get(_PATH, params={"kind": "indicator"}).status_code == 200
        refused = graph_without_datasets.get(_PATH, params=params)
        assert refused.status_code == 503
        assert refused.json()["code"] == "service_unavailable"


def test_indicator_detail_uses_the_coverage_index_for_each_published_aid_role(graph_client) -> None:
    client, _, _ = graph_client
    for place, expected in {
        "country/KEN": [2012, 2014, 2017],
        "country/FRA": [2017],
        "country/USA": [2012, 2014],
        "country/GBR": [],
    }.items():
        result = client.get(f"{_PATH}/detail", params={"id": CRS_VARIABLE, "place": place})
        assert result.status_code == 200, result.text
        assert result.json()["coverage"] == {"place": place, "years": expected, "complete": True}
    unknown = client.get(f"{_PATH}/detail", params={"id": CRS_VARIABLE, "place": "nope"})
    assert (unknown.status_code, unknown.json()["code"]) == (404, "not_found")
    assert unknown.json()["parameter"] == "place"


def test_indicator_detail_answers_without_the_read_of_a_place_the_graph_did_not_give(
    graph_client, monkeypatch
) -> None:
    client, _, _ = graph_client

    async def unread(*_args: object, **_kwargs: object) -> None:
        raise GraphDeadlineExceededError("late")

    monkeypatch.setattr(graph_routes, "_refuse_unknown_place", unread)
    params = {"id": CRS_VARIABLE, "place": "country/GBR"}

    result = client.get(f"{_PATH}/detail", params=params)

    assert result.status_code == 200, result.text
    assert result.json()["coverage"] == {"place": "country/GBR", "years": [], "complete": False}


def test_indicator_detail_links_each_source_to_its_v2_documentation(graph_client) -> None:
    client, _, _ = graph_client
    result = client.get(f"{_PATH}/detail", params={"id": GDP})
    assert result.status_code == 200, result.text
    assert "/api/" not in result.text
    coverage = result.json()["coverage"]
    for entry in [coverage["default"], *coverage["sources"]]:
        source = entry["source"]
        assert dict(parse_qsl(urlsplit(source["documentation"]).query)) == {"id": source["ref"]}
        assert source["documentation"].startswith(f"{_PATH}/detail?")


def test_indicator_detail_does_not_cache_empty_coverage_after_a_un_refusal(graph_client) -> None:
    client, _, _ = graph_client
    result = client.get(f"{_PATH}/detail", params={"id": UN_VARIABLE, "place": "country/KEN"})
    assert result.status_code == 200, result.text
    assert result.json()["coverage"] == {
        "place": "country/KEN",
        "years": [],
        "complete": False,
    }
    assert result.headers["cache-control"] == "no-store"


def test_place_variable_members_report_that_the_coverage_listing_is_partial(graph_client) -> None:
    client, _, _ = graph_client
    result = client.get(f"{_PATH}/members", params={"id": "country/KEN", "relation": "variable"})
    assert result.status_code == 200, result.text
    assert {row["id"] for row in result.json()["items"]} >= {GDP, CRS_VARIABLE}
    assert "count" not in result.json()
    assert "variables_not_indexed" in result.json()["gaps"]


def test_publisher_listing_and_detail_merge_the_same_cross_origin_datasets(graph_client) -> None:
    client, _, _ = graph_client
    for page_size in (1, 100):
        token = None
        found = []
        while True:
            params = {"kind": "source", "page_size": page_size}
            if token is not None:
                params["page_token"] = token
            listing = client.get(_PATH, params=params).json()
            found.extend(item for item in listing["items"] if item["id"] == _OECD)
            token = listing.get("next_page_token")
            if not token:
                break
        assert len(found) == 1
        assert {entry["ref"] for entry in found[0]["catalogue"]["datasets"]} == {
            _CRS_DATASET,
            EUROSTAT_GDP,
        }
        for entry in found[0]["catalogue"]["datasets"]:
            origin = {_CRS_DATASET: "dfo", EUROSTAT_GDP: "base"}[entry["ref"]]
            assert [entry["origin"], *(p["origin"] for p in entry["provenances"])] == [origin] * 2
    detail = client.get(f"{_PATH}/detail", params={"id": _OECD}).json()
    assert detail["documentation"] == found[0]["catalogue"]
    assert detail["origin"] == found[0]["origin"] == "dfo"
    batch = client.get(_PATH, params={"id": [_CRS_DATASET, _UNADMITTED_DATASET]}).json()["items"]
    assert [item["origin"] for item in batch] == ["dfo", "base"]


def test_graph_term_origin_matches_across_batch_and_detail_views(graph_client) -> None:
    client, _, _ = graph_client
    response = client.get(_PATH, params={"id": ["crsPurpose", _UN_PROPERTY]})
    assert response.status_code == 200, response.text
    for item, origin in zip(response.json()["items"], ("dfo", "un_system"), strict=True):
        assert item["kind"] == "property"
        assert item["origin"] == origin
        result = client.get(f"{_PATH}/detail", params={"id": item["id"]})
        assert result.status_code == 200, result.text
        assert result.json()["origin"] == origin
    typed = client.get(
        NODES_PATH, params={"id": ["crsPurpose", _UN_PROPERTY]}, headers=_FIRST_PARTY
    )
    assert typed.status_code == 200, typed.text
    assert [item["origin"] for item in typed.json()["items"]] == ["dfo", "un_system"]


def test_graph_keeps_a_held_dataset_without_admitted_documentation(graph_client) -> None:
    client, _, _ = graph_client
    result = client.get(f"{_PATH}/detail", params={"id": _UNADMITTED_DATASET})
    assert result.status_code == 200, result.text
    assert result.json()["kind"] == "source"
    assert "documentation" not in result.json()


def test_graph_browse_keeps_mixer_terms_when_the_un_is_unavailable(
    graph_client, monkeypatch
) -> None:
    client, _, _ = graph_client
    type_of_dataset = SchemaTerm(
        ref="Dataset", label="Dataset", types=["Class"], provenances=[], declared_by="base"
    )
    additional_un = SchemaTerm(
        ref="undata/Collection",
        label="Collection",
        types=["Class"],
        provenances=[],
        declared_by="un_system",
    )

    async def mixer(*args, **kwargs):
        terms = freeze(SchemaTerms(generation=None, terms=[type_of_dataset]))
        return SimpleNamespace(terms=terms)

    async def un_terms(*args, **kwargs):
        return freeze(
            SchemaTerms(
                generation=None,
                terms=[
                    type_of_dataset.model_copy(update={"declared_by": "un_system"}),
                    additional_un,
                ],
            )
        )

    monkeypatch.setattr(graph_routes, "frozen_schema", mixer)
    monkeypatch.setattr(graph_routes, "frozen_un_terms", un_terms)
    healthy = client.get(_PATH, params={"kind": "class"})
    assert healthy.status_code == 200, healthy.text
    assert {row["id"]: row["origin"] for row in healthy.json()["items"]} == {
        "Dataset": "base",
        "undata/Collection": "un_system",
    }

    async def unavailable(*args, **kwargs):
        raise SchemaReadFailed(GraphReadError("UN temporarily unavailable", upstream_status=429))

    monkeypatch.setattr(graph_routes, "frozen_un_terms", unavailable)
    partial = client.get(_PATH, params={"kind": "class"})
    assert partial.status_code == 200, partial.text
    assert partial.headers["cache-control"] == "no-store"
    assert partial.json()["items"] == [healthy.json()["items"][0]]


def test_graph_reports_the_schema_readers_retry_after(graph_client, monkeypatch) -> None:
    client, _, _ = graph_client

    async def limited(*args, **kwargs):
        error = GraphReadError("upstream limited", upstream_status=429)
        error.retry_after = 17
        raise SchemaReadFailed(error)

    monkeypatch.setattr(graph_routes, "frozen_node_view", limited)
    result = client.get(f"{_PATH}/detail", params={"id": "crsPurpose"})
    assert result.status_code == 503, result.text
    assert result.json()["code"] == "service_unavailable"
    assert result.headers["retry-after"] == "17"
    assert result.json()["retry_after"] == 17


@pytest.mark.parametrize(
    "suffix",
    [
        "",
        "/terms",
        "/terms/un_system",
        "/usage",
        "/usage/base",
        "/usage/un_system",
        "/search?q=Kenya",
    ],
)
def test_internal_explorer_matches_the_v1_schema_response(graph_client, suffix, monkeypatch):
    client, _, _ = graph_client
    terms = freeze(SchemaTerms(generation=None, terms=[]))

    async def schema(*args, **kwargs):
        return SimpleNamespace(
            document=freeze(SchemaDocument(generation=None, nodes=[])), terms=terms
        )

    async def un_terms(*args, **kwargs):
        return terms

    monkeypatch.setattr(explorer, "frozen_schema", schema)
    monkeypatch.setattr(explorer, "frozen_un_terms", un_terms)
    legacy = client.get("/api/graph/schema" + suffix)
    internal = client.get("/internal/graph/schema" + suffix, headers=_FIRST_PARTY)
    assert internal.status_code == 200, internal.text
    if WITH_V1:
        assert legacy.status_code == 200
        assert internal.content == legacy.content
    else:
        assert legacy.status_code == 404
        assert internal.json()
    assert internal.headers["cache-control"] == "no-store"


def test_v2_graph_imports_without_v1_doors():
    import subprocess
    import sys

    check = """
import importlib.abc
import sys

class NoV1Doors(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "dfo_apis.graph.doors" or fullname.startswith("dfo_apis.graph.doors."):
            raise ModuleNotFoundError(fullname)
        return None

sys.meta_path.insert(0, NoV1Doors())
import dfo_apis.v2.graph
import dfo_apis.graph.operations.explorer
"""
    result = subprocess.run(
        [sys.executable, "-c", check], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


def test_runtime_failures_have_transport_independent_kinds():
    from dfo_apis.graph.operations.runtime import RuntimeFailure, runtime_failure
    from dfo_apis.graph.reads.deps import DcpExecutorSaturated, DcpExecutorShutDown

    assert runtime_failure(GraphDepsNotSet()) is RuntimeFailure.NOT_READY
    assert runtime_failure(DcpExecutorSaturated()) is RuntimeFailure.BUSY
    assert runtime_failure(DcpExecutorShutDown()) is RuntimeFailure.SHUTTING_DOWN
    assert runtime_failure(ValueError("unrelated")) is None


def test_a_regions_countries_link_lists_the_countries_its_block_counts(graph_client) -> None:
    client, _, _ = graph_client

    (region,) = client.get(NODES_PATH, params={"id": "oceania"}, headers=_FIRST_PARTY).json()[
        "items"
    ]

    links = region["detail"]["links"]
    listed = client.get(links["countries"])
    everywhere = client.get(f"{_PATH}/members", params={"id": "oceania", "relation": "includes"})
    assert 0 < listed.json()["count"] < everywhere.json()["count"]
