"""Graph routes through the composed app, using the existing Graph readers and test release."""

from collections.abc import Iterator
from datetime import timedelta
from hashlib import sha256

import pytest
from fastapi.testclient import TestClient

from dfo_apis.graph.app import graph_surface
from dfo_apis.graph.nodes.variables_table import TABLE_MEDIA_TYPE
from dfo_apis.graph.reads.deps import GraphDepsCell, GraphDepsNotSet
from dfo_apis.stores.artifacts.errors import ArtifactWriteError
from dfo_apis.stores.artifacts.store import StoredArtifact, Tier
from dfo_apis.v2.mount import RouteGroup, build_v2_app, mount_v2
from dfo_data_tools.datacommons.graph.errors import GraphDeadlineExceededError, GraphReadError
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.indexes.binding.release import served_origin_key
from dfo_data_tools.platform.web.app import create_app
from tests.apis.graph.conftest import FakeGraphNodeReader
from tests.apis.graph.schema.test_node_view import ARCS, FakeGraph
from tests.data_tools.indexes.origin_catalogue.support import GDP, WDI
from tests.search_catalogue.support import origin_snapshot

_PATH = "/v2/graph/node"
_KENYA = {"id": "country/KEN", "kind": "place", "label": "Kenya", "origin": "base"}


class _Graph(FakeGraphNodeReader):
    def node_arcs_many(self, dcids, *, properties, **kwargs):
        if "deadline" in dcids:
            raise GraphDeadlineExceededError("fixture deadline")
        if "upstream" in dcids:
            raise GraphReadError("fixture upstream failure", upstream_status=401)
        return super().node_arcs_many(dcids, properties=properties, **kwargs)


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
    source = snapshot.provenance(WDI)
    assert source is not None
    serve_catalogue(snapshot)
    cell = GraphDepsCell()
    store = _Store()
    graph = _Graph(
        nodes={
            "country/KEN": {"typeOf": ("Country",), "name": ("Kenya",)},
            GDP: {"typeOf": ("StatisticalVariable",), "name": ("GDP",)},
            WDI: {"typeOf": ("Provenance",), "name": ("World Development Indicators",)},
            "Person": {
                "typeOf": ("Class",),
                "name": ("Person",),
                "description": ("A person.",),
            },
            "Male": {"typeOf": ("Gender",), "name": ("Male",)},
            source.source.ref: {"typeOf": ("Source",), "name": (source.source.label,)},
        }
    )

    def observation_years(variables, places, needs_dates, *, deadline):
        assert served_origin_key()
        assert needs_dates and deadline is not None
        return (
            {
                variables[0]: {
                    places[0]: [
                        Facet(2, "2001", "2005", dates=("2001", "2005")),
                    ]
                }
            }
            if places == ["country/KEN"]
            else {}
        )

    outer = create_app(
        [
            graph_surface(
                graph=graph,
                deps_cell=cell,
                read_observations=observation_years,
                view_graph=FakeGraph(ARCS),
            )
        ]
    )
    v2 = build_v2_app([RouteGroup.GRAPH], graph_deps=cell, graph_artifacts=lambda: store)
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


def test_graph_batch_matches_v1_nodes_and_revalidates(graph_client) -> None:
    client, _, _ = graph_client
    params = [("id", "country/KEN"), ("id", "missing"), ("id", "country/KEN")]
    response = client.get(_PATH, params=params)
    assert response.status_code == 200, response.text
    assert response.json() == {"items": [_KENYA, {"id": "missing", "status": "not_held"}, _KENYA]}
    assert client.get("/api/graph/node/country/KEN").json()["label"] == _KENYA["label"]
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
    response = client.get(_PATH, params={"view": "typed", "id": [group.ref, "missing", GDP, WDI]})
    assert response.status_code == 200, response.text
    assert "/api/" not in response.text
    found, missing, indicator, source = response.json()["items"]
    assert missing == {"id": "missing", "status": "not_held"}
    assert found["detail"]["kind"] == "group"
    assert client.get(found["detail"]["links"]["members"]).json()["count"] > 1
    assert indicator["detail"]["stat_var"]["definition"]
    detail = source["detail"]
    assert client.get(detail[detail["kind"]]["documentation"]).json()["documentation"]
    names = client.get(
        _PATH, params={"view": "typed", "name": ["Kenya", "Unheard of location"]}
    ).json()["items"]
    assert names[0]["node"] == {**_KENYA, "entity_kind": "country"}
    assert names[0]["resolution"]["entity"]["ref"] == "country/KEN"
    assert names[1]["resolution"]["status"] == "not_found"
    assert names[1]["status"] == "not_held"
    assert isinstance(names[1]["near_matches"], list)
    invalid = client.get(_PATH, params={"kind": "group", "view": "typed"})
    assert invalid.status_code == 400
    assert invalid.json()["pointer"] == "/view"


def test_typed_graph_preserves_membership_date_and_kind_filters(graph_client) -> None:
    client, cell, _ = graph_client
    policy = cell.get().membership
    assert policy is not None
    group = next(group for group in policy if group.kind == "group" and group.dated)
    params = {"id": group.ref, "view": "typed", "as_of": "2020-01-01"}
    response = client.get(f"{_PATH}/detail", params=params)
    assert response.status_code == 200, response.text
    link = response.json()["detail"]["links"]["members"]
    assert "as_of=2020-01-01" in link
    assert client.get(link).status_code == 200
    params = {"name": "Kenya", "view": "typed", "kinds": "group"}
    assert client.get(_PATH, params=params).json()["items"][0]["status"] == "not_held"
    invalid = client.get(_PATH, params={**params, "code_system": "CRSPurposeCodeEnum"})
    assert invalid.status_code == 400
    assert invalid.json()["pointer"] == "/code_system"
    params = {"name": "G20", "view": "typed", "kinds": "group"}
    match = client.get(_PATH, params=params).json()["items"][0]["resolution"]
    assert match["members"].startswith("/v2/graph/node/members?")
    inline = client.get(_PATH, params={**params, "expand_members": "true"})
    members = inline.json()["items"][0]["resolution"]["members"]
    assert len(members) == match["member_count"]
    assert members[0]["ref"].startswith("country/")


def test_graph_name_and_kind_have_distinct_shapes(graph_client) -> None:
    client, _, _ = graph_client
    names = client.get(_PATH, params=[("name", "Kenya"), ("name", "Unheard of location")])
    assert names.status_code == 200, names.text
    assert names.json()["items"] == [
        {"name": "Kenya", "status": "found", "node": _KENYA},
        {"name": "Unheard of location", "status": "not_held"},
    ]
    page = client.get(_PATH, params={"kind": "group", "page_size": 1})
    assert page.status_code == 200, page.text
    first = page.json()
    assert first["kind"] == "group"
    assert first["items"][0]["count"] > 0
    continued = client.get(_PATH, params={"kind": "group", "page_token": first["next_page_token"]})
    assert continued.status_code == 200
    assert first["items"][0] not in continued.json()["items"]
    invalid = client.get(_PATH, params={"kind": "place", "page_token": first["next_page_token"]})
    assert invalid.status_code == 400
    assert invalid.json()["pointer"] == "/page_token"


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
    assert mismatched.json()["pointer"] == "/page_token"
    wrong = client.get(
        f"{_PATH}/members", params={**params, "relation": "code", "as_of": "2020-01-01"}
    )
    assert wrong.status_code == 400
    assert wrong.json()["pointer"] == "/as_of"
    invalid_date = client.get(f"{_PATH}/members", params={**params, "as_of": "0"})
    assert invalid_date.status_code == 400
    assert invalid_date.json()["pointer"] == "/as_of"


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
    assert missing.json()["pointer"] == "/id"

    documentation = client.get(f"{_PATH}/detail", params={"id": WDI})
    assert documentation.status_code == 200, documentation.text
    assert documentation.json()["documentation"]["details"]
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

    value = client.get(f"{_PATH}/detail", params={"id": "Male", "view": "model"})
    assert value.status_code == 200, value.text
    legacy = client.get("/api/graph/schema/node/Male")
    assert legacy.status_code == 200, legacy.text
    assert value.json()["neighbours"] == legacy.json()

    bad = client.get(f"{_PATH}/detail", params={"id": GDP, "view": "model", "place": "country/KEN"})
    assert bad.status_code == 400
    assert bad.json()["pointer"] == "/place"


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
    legacy = client.get("/api/graph/variables/table")
    assert legacy.status_code == 200, legacy.text
    assert list(store.objects.values()) == [legacy.content]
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
