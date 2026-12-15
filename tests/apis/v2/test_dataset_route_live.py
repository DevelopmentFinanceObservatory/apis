"""Route 6 and the `308` of a moved dataset id on routes 6 and 8 to 11 (`dfo_apis.v2.datasets`,
`dfo_apis.v2.known`), in process over a migrated Postgres clone."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from dfo_apis.stores.database import v2_versions as v2
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_apis.stores.specs import runtime as identity_runtime
from dfo_apis.stores.specs.v2 import prepare_definition
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    connect_live,
    connect_live_as,
    live_database,  # noqa: F401 (fixture)
)
from tests.apis.v2.support import schema_errors
from tests.apis.v2.test_versions_live import (
    _V2_DEFINITION,
    _built,
    _enable_v2_identity,
    _rig,
    _sql,
    _store_definition,
)

pytestmark = [
    pytest.mark.live,
    pytest.mark.usefixtures("live_database"),
    pytest.mark.skipif(not SERVER_DSN, reason="set DFO_DATASET_STORE_LIVE_DSN to run live tests"),
]

_RUNTIME = os.environ.get("DATASET_STORE_RUNTIME_DB_USER")
_JSON = {"Content-Type": "application/json"}
_MOVED_TO = "spec_" + "e" * 32
_SHORT = "public, max-age=0, must-revalidate, s-maxage=60"


@pytest.fixture
def store() -> Iterator[LiveDatasetStore]:
    pool = ConnectionPool(connect=connect_live_as(_RUNTIME) if _RUNTIME else connect_live, size=6)
    try:
        yield LiveDatasetStore(connections=pool)
    finally:
        pool.close_all()


def _map(store: LiveDatasetStore, old_id: str, new_id: str = _MOVED_TO) -> None:
    with store.transaction() as tx:
        assert v2.insert_id_mapping(
            tx, v2.IdMapping(old_id=old_id, new_id=new_id, kind="spec_v1", support="single")
        )


# The 308


@pytest.mark.parametrize(
    ("method", "suffix"),
    [
        ("GET", ""),
        ("POST", "/versions?priority=background"),
        ("GET", "/versions?page_size=1"),
        ("GET", "/versions/{cv}"),
        ("GET", "/versions/{cv}/data?format=json&page_size=2"),
        ("GET", "/versions/{cv}/data"),
    ],
    ids=["route-6", "route-8", "route-9", "route-10", "route-11-json", "route-11-file"],
)
def test_a_mapped_old_id_answers_308_to_the_same_path_on_its_new_id(
    store, tmp_path: Path, method, suffix
):
    rig = _rig(store, tmp_path)
    # The old id stays registered and has a version, as a version 1 dataset built through
    # route 8 before the map was loaded does.
    cv = _built(rig)["id"]
    _map(store, rig.dataset)
    path = suffix.format(cv=cv)

    response = rig.client.request(
        method, f"/v2/datasets/{rig.dataset}{path}", content="{}", headers=_JSON
    )

    assert response.status_code == 308, response.text
    assert response.headers["location"] == f"/v2/datasets/{_MOVED_TO}{path}"
    assert response.headers["cache-control"] == _SHORT
    assert _sql("SELECT count(*) FROM datasets.operation WHERE kind = 'build'") == [(1,)]


@pytest.mark.parametrize("path", ["", "/versions"], ids=["route-6", "route-9"])
def test_an_unregistered_mapped_old_id_answers_308(store, tmp_path: Path, path):
    rig = _rig(store, tmp_path)
    old = "spec_" + "f" * 32
    _map(store, old)

    response = rig.client.get(f"/v2/datasets/{old}{path}")

    assert response.status_code == 308
    assert response.headers["location"] == f"/v2/datasets/{_MOVED_TO}{path}"


# Route 6


def test_route_6_serves_a_version_1_dataset_with_its_latest_version(store, tmp_path: Path):
    rig = _rig(store, tmp_path)
    empty = rig.client.get(f"/v2/datasets/{rig.dataset}")
    assert empty.status_code == 200, empty.text
    links = {
        "versions": f"/v2/datasets/{rig.dataset}/versions",
        "options": f"/v2/datasets/{rig.dataset}/options",
    }
    assert empty.json() == {
        "id": rig.dataset,
        "kind": "base",
        "latest_version": None,
        "links": links,
    }
    cv = _built(rig)["id"]
    # The fixture's build composes no title, so the version's facts get one here.
    _sql(
        "UPDATE datasets.v2_version SET facts = facts || %s::jsonb WHERE id = %s",
        json.dumps({"sentence": "Malaria grants to Kenya"}),
        cv,
    )

    response = rig.client.get(f"/v2/datasets/{rig.dataset}")

    assert response.status_code == 200
    body = response.json()
    assert not schema_errors("Dataset", body), schema_errors("Dataset", body)
    [listed] = rig.client.get(f"/v2/datasets/{rig.dataset}/versions").json()["items"]
    assert body["latest_version"] == listed
    assert listed["version"] == cv
    assert body["sentence"] == "Malaria grants to Kenya"
    # An edit's base is not a member: two edits from different bases reach one dataset.
    assert schema_errors("Dataset", {**body, "based_on": rig.dataset})
    assert body["links"] == links
    assert "definition" not in body
    assert response.headers["cache-control"] == _SHORT
    assert response.headers["cache-tag"] == cv
    etag = response.headers["etag"]
    again = rig.client.get(f"/v2/datasets/{rig.dataset}", headers={"If-None-Match": etag})
    assert again.status_code == 304


def test_route_6_serves_a_definition_row_unpromoted_and_writes_nothing(
    store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
):
    rig = _rig(store, tmp_path)
    _enable_v2_identity(monkeypatch, request)
    rules = identity_runtime.enabled_rules()
    dataset_id, canonical = prepare_definition(_V2_DEFINITION, rules=rules)
    _store_definition(store, dataset_id, _V2_DEFINITION)

    response = rig.client.get(f"/v2/datasets/{dataset_id}")

    assert response.status_code == 200, response.text
    body = response.json()
    assert not schema_errors("Dataset", body), schema_errors("Dataset", body)
    assert body == {
        "id": dataset_id,
        "kind": "base",
        "definition": json.loads(canonical),
        "latest_version": None,
        "links": {
            "versions": f"/v2/datasets/{dataset_id}/versions",
            "options": f"/v2/datasets/{dataset_id}/options",
        },
    }
    assert "cache-tag" not in response.headers
    assert _sql("SELECT count(*) FROM datasets.spec_registry WHERE spec_id = %s", dataset_id) == [
        (0,)
    ]
    assert _sql("SELECT count(*) FROM datasets.v2_dataset WHERE dataset_id = %s", dataset_id) == [
        (0,)
    ]


def test_route_6_answers_an_unknown_dataset_as_dataset_unknown(store, tmp_path: Path):
    rig = _rig(store, tmp_path)

    response = rig.client.get(f"/v2/datasets/spec_{'0' * 32}")

    assert response.status_code == 404
    problem = response.json()
    assert problem["code"] == "dataset_unknown"
    assert problem["next"] == [{"method": "POST", "href": "/v2/datasets"}]
    assert response.headers["cache-control"] == "no-store"


def test_route_6_answers_a_quarantined_dataset_as_identity_quarantined(store, tmp_path: Path):
    rig = _rig(store, tmp_path)
    _sql(
        "INSERT INTO datasets.identity_quarantine (id_kind, subject_id, held_bytes, "
        "incoming_bytes) VALUES ('spec', %s, %s, %s)",
        rig.dataset,
        b"held",
        b"incoming",
    )

    response = rig.client.get(f"/v2/datasets/{rig.dataset}")

    assert response.status_code == 409
    assert response.json()["code"] == "identity_quarantined"
