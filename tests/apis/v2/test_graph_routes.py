"""Graph routes through the composed app, using the existing Graph readers and test release."""

from collections.abc import Iterator
from dataclasses import replace
from datetime import timedelta
from hashlib import sha256
from io import BytesIO
from types import SimpleNamespace

import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient

from dfo_apis.datasets.admission.principals import Principals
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
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.datacommons.graph.wire.records import SubjectPage
from dfo_data_tools.indexes.binding.catalogue import note_un_blocked_places
from dfo_data_tools.indexes.binding.release import served_origin_key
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

_PATH = "/v2/graph/node"
_SECRET = "graph-fixture-secret"
_FIRST_PARTY = {"x-dfo-principal": _SECRET}
_OECD = "dc/s/OrganisationForEconomicCo-operationAndDevelopmentOecd"
_UN_PROPERTY = "unCode"
_UNADMITTED_DATASET = "dc/d/WorldBank_InternationalDebtStatistics"
_EXCLUDED = "dc/base/WorldBank_IDS"
_KENYA = {
    "id": "country/KEN",
    "kind": "place",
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
        self, digest, *, tier, bucket, object_name, ttl, response_type, response_disposition
    ) -> str:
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
    snapshot = replace(
        snapshot,
        manifest=replace(snapshot.manifest, build_id="v2-graph-fixture"),
        tables=replace(snapshot.tables, provenances=rows),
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
            "country/KEN": {
                "typeOf": ("Country",),
                "name": ("Kenya",),
                "description": (_KENYA["description"],),
            },
            GDP: {"typeOf": ("StatisticalVariable",), "name": ("GDP",)},
            CRS_VARIABLE: {"typeOf": ("StatisticalVariable",), "name": ("Official aid",)},
            _OECD: {"typeOf": ("Source",), "name": ("OECD",)},
            _UNADMITTED_DATASET: {
                "typeOf": ("Dataset",),
                "name": ("International Debt Statistics",),
            },
            _EXCLUDED: {"typeOf": ("Provenance",), "name": ("International Debt Statistics",)},
            "crsPurpose": {"typeOf": ("Property",), "name": ("CRS purpose",)},
            UN_VARIABLE: {"typeOf": ("StatisticalVariable",), "name": ("Child mortality",)},
            WDI: {"typeOf": ("Provenance",), "name": ("World Development Indicators",)},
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
                with_doors=WITH_V1,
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
    principals = Principals(header="x-dfo-principal", secrets=((_SECRET, Grant.refresh),))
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
    ],
    ids=["nodes", "names"],
)
@pytest.mark.parametrize(
    "headers", [{}, {"x-dfo-principal": "not-the-secret"}], ids=["none", "wrong"]
)
def test_first_party_graph_reads_refuse_a_caller_without_a_principal_proof(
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
    page = client.get(_PATH, params={"kind": "group", "page_size": 1})
    assert page.status_code == 200, page.text
    first = page.json()
    assert (first["mode"], first["kind"]) == ("browse", "group")
    assert first["items"][0]["count"] > 0
    continued = client.get(_PATH, params={"kind": "group", "page_token": first["next_page_token"]})
    assert continued.status_code == 200
    assert first["items"][0] not in continued.json()["items"]
    invalid = client.get(_PATH, params={"kind": "place", "page_token": first["next_page_token"]})
    assert invalid.status_code == 400
    assert invalid.json()["parameter"] == "page_token"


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
    assert CRS in rows[CRS_VARIABLE]["datasets"]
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
        assert {entry["ref"] for entry in found[0]["catalogue"]["datasets"]} == {CRS, EUROSTAT_GDP}
    detail = client.get(f"{_PATH}/detail", params={"id": _OECD}).json()
    assert detail["documentation"] == found[0]["catalogue"]
    assert detail["origin"] == found[0]["origin"] == "dfo"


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


@pytest.mark.parametrize(
    ("error", "detail", "retry"),
    [
        ("not_ready", "the Graph surface has not finished starting; retry", None),
        ("busy", "the Graph surface is busy; retry", "1"),
        ("shutdown", "the Graph surface is shutting down; retry", None),
    ],
)
def test_runtime_failures_keep_v1_and_v2_error_details(error, detail, retry):
    from dfo_apis.graph.app import _classify_runtime_exception
    from dfo_apis.graph.reads.deps import DcpExecutorSaturated, DcpExecutorShutDown
    from dfo_apis.v2.problems import ProblemError

    exc = {
        "not_ready": GraphDepsNotSet,
        "busy": DcpExecutorSaturated,
        "shutdown": DcpExecutorShutDown,
    }[error]()
    v1 = _classify_runtime_exception(exc)
    assert v1 is not None
    assert (v1.status, v1.code, v1.detail) == (503, "service_unavailable", detail)
    assert (v1.headers or {}).get("Retry-After") == retry

    class Cell:
        def get(self):
            raise exc

    with pytest.raises(ProblemError) as raised, graph_routes._read(Cell()):
        pass
    assert (raised.value.code, raised.value.detail) == ("service_unavailable", detail)
    assert (raised.value.headers or {}).get("Retry-After") == retry


@pytest.mark.parametrize(
    ("error", "v1_status", "v1_code", "v2_code", "detail"),
    [
        (
            GraphDeadlineExceededError("deadline"),
            504,
            "timeout",
            "deadline_exceeded",
            "the request's deadline expired during a graph read; retry",
        ),
        (
            GraphReadError("denied", upstream_status=403),
            502,
            "upstream_error",
            "upstream_error",
            None,
        ),
        (
            GraphReadError("down", upstream_status=500),
            503,
            "service_unavailable",
            "service_unavailable",
            None,
        ),
        (GraphReadError("down"), 503, "service_unavailable", "service_unavailable", None),
    ],
)
def test_resolve_refusals_map_at_both_http_edges(error, v1_status, v1_code, v2_code, detail):
    from dfo_apis.graph.doors.resolve import classify_resolve_exception

    v1 = classify_resolve_exception(error)
    v2 = graph_routes._classify_resolve(error)
    assert v1 is not None and v2 is not None
    assert (v1.status, v1.code, v1.detail) == (v1_status, v1_code, detail)
    assert (v2.code, v2.detail) == (v2_code, detail)


@pytest.mark.parametrize("delay", [None, 2.2])
def test_schema_search_rate_limit_preserves_both_edges(delay):
    import math

    from dfo_apis.graph.doors.schema_search import classify_schema_search_exception
    from dfo_apis.graph.operations.schema import GRAPH_RATE_LIMITED_RETRY_AFTER_SECONDS
    from dfo_apis.graph.operations.schema_search import SchemaSearchRateLimited

    exc = SchemaSearchRateLimited(delay)
    expected = math.ceil(delay if delay is not None else GRAPH_RATE_LIMITED_RETRY_AFTER_SECONDS)
    v1 = classify_schema_search_exception(exc)
    v2 = graph_routes._classify_schema_search(exc)
    assert v1 is not None and v2 is not None
    assert (v1.status, v1.code, v1.cause.code, v1.headers["Retry-After"]) == (
        503,
        "service_unavailable",
        "upstream_rate_limited",
        str(expected),
    )
    assert (v2.code, v2.cause, v2.retry_after, v2.headers["Retry-After"]) == (
        "service_unavailable",
        "upstream_rate_limited",
        expected,
        str(expected),
    )


def test_schema_search_unavailable_preserves_both_edges():
    from dfo_apis.graph.doors.schema_search import classify_schema_search_exception
    from dfo_apis.graph.operations.schema_search import SchemaSearchUnavailable

    exc = SchemaSearchUnavailable(["labels"])
    v1 = classify_schema_search_exception(exc)
    v2 = graph_routes._classify_schema_search(exc)
    assert v1 is not None and v2 is not None
    assert (v1.status, v1.code, v1.detail) == (503, "service_unavailable", str(exc))
    assert (v2.code, v2.detail) == ("service_unavailable", str(exc))


def test_variable_refusals_preserve_both_edges():
    from dfo_apis.graph.doors.variables import classify_variables_exception
    from dfo_apis.graph.operations.members import ListRequestInvalid
    from dfo_apis.graph.operations.variables import FilterNotHeld, VariablesNotServed

    for exc, status, old_code, new_code, parameter, cause in [
        (
            ListRequestInvalid("/cursor", "bad cursor"),
            400,
            "request_invalid",
            "request_invalid",
            "page_token",
            None,
        ),
        (FilterNotHeld("/source", "missing"), 404, "node_not_held", "not_found", "source", None),
        (VariablesNotServed(), 404, "not_found", "not_found", None, "origin_not_served"),
    ]:
        v1 = classify_variables_exception(exc)
        v2 = graph_routes._classify_variables(exc)
        assert v1 is not None and v2 is not None
        assert (v1.status, v1.code, v1.detail) == (status, old_code, str(exc))
        assert (v2.code, v2.detail, v2.parameter, v2.cause) == (
            new_code,
            str(exc),
            parameter,
            cause,
        )
        assert (v1.cause.code if v1.cause else None) == cause


def test_source_refusals_preserve_both_edges():
    from dfo_apis.graph.doors.sources import classify_sources_exception
    from dfo_data_tools.materialise.reads.provenance_doc import (
        NotASourceNode,
        SourceDocumentNotFound,
        TooManyChildProvenances,
    )

    for exc, status, old_code, new_code, parameter in [
        (SourceDocumentNotFound("x"), 404, "node_not_held", "not_found", "id"),
        (NotASourceNode("x", ("Country",)), 400, "request_invalid", "request_invalid", "id"),
        (TooManyChildProvenances("x"), 503, "service_unavailable", "service_unavailable", None),
        (GraphDeadlineExceededError("deadline"), 504, "timeout", "deadline_exceeded", None),
        (
            GraphReadError("denied", upstream_status=403),
            502,
            "upstream_error",
            "upstream_error",
            None,
        ),
        (
            GraphReadError("down", upstream_status=500),
            503,
            "service_unavailable",
            "service_unavailable",
            None,
        ),
    ]:
        v1 = classify_sources_exception(exc)
        v2 = graph_routes._classify_sources(exc)
        assert v1 is not None and v2 is not None
        assert (v1.status, v1.code, v1.detail) == (status, old_code, v2.detail)
        assert (v2.code, v2.parameter) == (new_code, parameter)


def _assert_edge_parity(v1, v2):
    assert v1 is not None and v2 is not None
    assert v2.code == {"node_not_held": "not_found", "timeout": "deadline_exceeded"}.get(
        v1.code, v1.code
    )
    assert v2.detail == v1.detail
    assert v2.parameter == graph_routes._parameter(v1.pointer)
    assert v2.cause == (v1.cause.code if v1.cause else None)
    assert (v2.headers or {}) == (v1.headers or {})
    retry = next(
        (
            int(value)
            for name, value in (v1.headers or {}).items()
            if name.lower() == "retry-after" and value.isascii() and value.isdigit()
        ),
        None,
    )
    assert v2.retry_after == retry


def test_node_and_member_refusals_preserve_each_case():
    from dfo_apis.graph.doors.members import classify_members_exception
    from dfo_apis.graph.doors.node import classify_node_exception
    from dfo_apis.graph.operations.members import (
        ListRequestInvalid,
        MembershipUnavailable,
        NodeTypesUnread,
    )
    from dfo_apis.graph.operations.node import DcidTooLong, NodeNotHeld
    from dfo_data_tools.indexes.entity_resolution.pack.membership import AsOfNotRecorded

    graph_reads = [
        GraphDeadlineExceededError("deadline"),
        GraphReadError("denied", upstream_status=403),
        GraphReadError("down", upstream_status=500),
    ]
    for exc in [DcidTooLong(600), AsOfNotRecorded("x"), NodeNotHeld("x"), *graph_reads]:
        _assert_edge_parity(classify_node_exception(exc), graph_routes._classify_node(exc))
    for exc in [
        ListRequestInvalid("/cursor", "bad cursor"),
        MembershipUnavailable(),
        NodeTypesUnread("x"),
        DcidTooLong(600),
        NodeNotHeld("x"),
        *graph_reads,
    ]:
        _assert_edge_parity(classify_members_exception(exc), graph_routes._classify_members(exc))
    assert classify_node_exception(ValueError("unrelated")) is None
    assert graph_routes._classify_node(ValueError("unrelated")) is None
    assert classify_members_exception(ValueError("unrelated")) is None
    assert graph_routes._classify_members(ValueError("unrelated")) is None


def test_schema_refusals_preserve_each_case():
    from dfo_apis.graph.doors.schema import classify_schema_exception
    from dfo_apis.graph.operations.schema import (
        NodeViewNotAdvancing,
        NodeViewTimedOut,
        NodeViewTooLarge,
        OriginUsageNotServed,
        SchemaBuildExpired,
        SchemaBuildPending,
        SchemaCheckBusy,
        SchemaReadFailed,
        UnOriginNotServed,
    )
    from dfo_apis.graph.schema.node_view import NodeNotHeldError
    from dfo_apis.graph.schema.schema_document import (
        SchemaListingTruncatedError,
        SchemaNoDfoDeclarationError,
    )
    from dfo_apis.graph.schema.un_terms import UnTermsListingEmptyError

    limited = GraphReadError("rate limited", upstream_status=429)
    limited.retry_after = 2.2
    for exc in [
        SchemaBuildPending(),
        SchemaCheckBusy(),
        UnOriginNotServed(),
        OriginUsageNotServed("base"),
        NodeNotHeldError("x"),
        NodeViewTooLarge("x"),
        NodeViewNotAdvancing("x"),
        NodeViewTimedOut(),
        SchemaBuildExpired(),
        SchemaReadFailed(limited),
        SchemaReadFailed(GraphReadError("rate limited", upstream_status=429)),
        SchemaReadFailed(UnTermsListingEmptyError("Class")),
        SchemaReadFailed(SchemaListingTruncatedError("truncated")),
        SchemaReadFailed(SchemaNoDfoDeclarationError(0)),
        SchemaReadFailed(GraphDeadlineExceededError("deadline")),
        SchemaReadFailed(GraphReadError("denied", upstream_status=403)),
        SchemaReadFailed(GraphReadError("down", upstream_status=500)),
    ]:
        _assert_edge_parity(classify_schema_exception(exc), graph_routes._classify_schema(exc))
    assert classify_schema_exception(ValueError("unrelated")) is None
    assert graph_routes._classify_schema(ValueError("unrelated")) is None
