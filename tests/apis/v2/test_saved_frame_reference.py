"""The first-party saved-frame reference reads only exact stored pairs."""

import json
from datetime import timedelta
from types import SimpleNamespace
from typing import cast

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from dfo_apis.datasets.admission.principals import Grant, Principals
from dfo_apis.stores.database import pinned_map, v2_versions
from dfo_apis.v2.datasets import REFERENCE_PATH, drawing_router
from dfo_apis.v2.mount import RequestLine
from dfo_apis.v2.problems import install_problem_handlers
from dfo_apis.v2.runtime import DatasetsRuntime, RuntimeCell
from tests.apis.stores.database.live_database import live_database  # noqa: F401
from tests.apis.stores.database.test_saved_frames_live import (
    _DATASET,
    _OLD,
    _OTHER,
    _cv,
    _name_rendering,
    _put,
)
from tests.apis.stores.database.test_v2_versions_live import (
    _dataset,
    pytestmark,  # noqa: F401
    store,  # noqa: F401
)


def reference_client(store) -> TestClient:  # noqa: F811
    runtime = cast(DatasetsRuntime, SimpleNamespace(store=store))
    principals = Principals(
        header="x-dfo-principal", secrets=(("refresh", Grant.refresh), ("publish", Grant.publish))
    )
    app = FastAPI()
    install_problem_handlers(app)
    cell = RuntimeCell(runtime)
    app.add_middleware(RequestLine, runtime=cell)
    app.include_router(drawing_router(cell, principals=lambda: principals))
    return TestClient(app, follow_redirects=False)


def test_reference_admits_refresh_and_returns_exact_pairs(store):  # noqa: F811
    with store.transaction() as tx:
        _dataset(tx)
        _put(tx, 1)
        assert pinned_map.insert_pinned_mapping(
            tx, pinned_map.PinnedMapping(_OLD, _cv(2), _DATASET, _cv(1), "rows_equal")
        )
        _name_rendering(tx, base=2)
    client = reference_client(store)

    def path(dataset: str, version: str) -> str:
        return REFERENCE_PATH.format(dataset_id=dataset, version_id=version)

    route = path(_DATASET, _cv(1))
    unauthenticated = client.get(route)
    forbidden = client.get(route, headers={"x-dfo-principal": "publish"})
    assert unauthenticated.status_code == 401
    assert forbidden.status_code == 403
    assert (
        unauthenticated.headers["cache-control"] == forbidden.headers["cache-control"] == "no-store"
    )
    headers = {"x-dfo-principal": "refresh"}
    for asked in (route, path(_OLD, _cv(2)), path(_OLD, _cv(9))):
        response = client.get(asked, headers=headers)
        assert response.status_code == 200
        assert response.json() == {"dataset": _DATASET, "version": _cv(1)}
        assert response.headers["cache-control"] == "no-store"
        assert "location" not in response.headers
    failures = []
    for asked in (
        path(_OLD, _cv(1)),
        path(_DATASET, _cv(9)),
        path("invalid", "latest"),
        path("ops_" + "a" * 32, "ocv_" + "b" * 32),
    ):
        response = client.get(asked, headers=headers)
        assert response.status_code == 404
        assert response.json()["code"] == "version_unknown"
        assert response.headers["cache-control"] == "no-store"
        assert "location" not in response.headers
        failures.append({key: value for key, value in response.json().items() if key != "trace_id"})
    with store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.withdrawal (version_id, withdrawn_by, reason) "
            "VALUES (%s, 'test', 'test')",
            (_cv(1),),
        )
    assert all(failure == failures[0] for failure in failures)
    for asked in (route, path(_OLD, _cv(2)), path(_OLD, _cv(9))):
        withdrawn = client.get(asked, headers=headers)
        assert (withdrawn.status_code, withdrawn.json()["code"]) == (410, "version_withdrawn")
        assert withdrawn.headers["cache-control"] == "no-store"
        assert "location" not in withdrawn.headers


@pytest.mark.parametrize(
    "quarantined", [_OLD, _DATASET, _OTHER], ids=["original", "mapped", "ancestor"]
)
def test_reference_refuses_a_quarantined_identity(store, quarantined):  # noqa: F811
    with store.transaction() as tx:
        _dataset(tx)
        _dataset(tx, _OTHER)
        _put(tx, 1, dataset=_OTHER)
        _put(tx, 2, inputs={"root": _cv(1)})
        _name_rendering(tx)
        assert pinned_map.insert_pinned_mapping(
            tx, pinned_map.PinnedMapping(_OLD, _cv(3), _DATASET, _cv(2), "rows_equal")
        )
        tx.execute(
            "INSERT INTO datasets.identity_quarantine (id_kind, subject_id, incoming_bytes) "
            "VALUES ('spec', %s, %s)",
            (quarantined, b"bad"),
        )
    path = REFERENCE_PATH.format(dataset_id=_OLD, version_id=_cv(9))
    answer = reference_client(store).get(path, headers={"x-dfo-principal": "refresh"})
    assert (answer.status_code, answer.json()["code"]) == (409, "identity_quarantined")
    assert answer.headers["cache-control"] == "no-store"


def test_reference_expiry_names_a_rebuild_of_the_exact_canonical_version(store):  # noqa: F811
    with store.transaction() as tx:
        _dataset(tx)
        _put(tx, 1, expires_at=v2_versions.database_now(tx) - timedelta(seconds=1))
        _put(tx, 2)
        _name_rendering(tx)
        assert pinned_map.insert_pinned_mapping(
            tx, pinned_map.PinnedMapping(_OLD, _cv(3), _DATASET, _cv(1), "rows_equal")
        )
    path = REFERENCE_PATH.format(dataset_id=_OLD, version_id=_cv(9))
    answer = reference_client(store).get(path, headers={"x-dfo-principal": "refresh"})
    assert (answer.status_code, answer.json()["code"]) == (410, "version_expired")
    assert answer.json()["next"] == [
        {"method": "POST", "href": f"/v2/datasets/{_DATASET}/versions", "body": {"rebuild": _cv(1)}}
    ]
    assert answer.headers["cache-control"] == "no-store"


def _store_saved_recipe(tx, *, expired: bool = False) -> dict:
    old = "ops_" + "a" * 32
    version = "ocv_" + "a" * 32
    base = {"spec_id": _OTHER, "content_version": _cv(1)}
    normal = "rnf_" + "a" * 32
    replay = "rpk_" + "b" * 32
    digest = "sha256:" + "a" * 64
    _dataset(tx)
    _dataset(tx, _OTHER)
    _put(tx, 1, dataset=_OTHER, digest="sha256:" + "b" * 64)
    expires_at = v2_versions.database_now(tx) - timedelta(minutes=1) if expired else None
    _put(tx, 2, inputs={"root": _cv(1)}, expires_at=expires_at)
    root = {"frame": base, "dataset": base, "options": {"format": "parquet"}, "scope": {}}
    recipe = {
        "schema_version": 2,
        "execution_identity": "analysis-1",
        "replay_key": replay,
        "normal_form_hash": normal,
        "roots": [root],
        "tree": {
            "frame": {"spec_id": old, "content_version": version},
            "op_spec": {
                "identity_version": "ops1",
                "verb": "aggregate",
                "frame_ref": base,
                "parameters": {"aggregation": "sum", "group_by": ["time_period"]},
            },
            "inputs": {"frame_ref": {"frame": base, "root": 0}},
        },
        "anchor": {"period": "2022", "rule": "half1", "left_out": []},
        "left_out": {"series": [], "complete": False},
    }
    stored = {**recipe, "roots": [{**root, "object_path": "internal/test", "actor_id": "owner"}]}
    tx.execute(
        "INSERT INTO datasets.version_record (subject_id, subject_kind, content_version, schema_version, immutable_body, recorded_at, frame_sha256) VALUES (%s, 'spec', %s, 1, '{}', now(), %s)",
        (old, version, digest),
    )
    tx.execute(
        "INSERT INTO datasets.frame_recipe (subject_id, content_version, normal_form_hash, replay_key, recipe, recorded_at) VALUES (%s, %s, %s, %s, %s, now())",
        (old, version, normal, replay, stored),
    )
    tx.execute(
        "INSERT INTO datasets.ops_proof (normal_form_hash, dataset_id, release, out_digest, input_versions) VALUES (%s, %s, %s, %s, %s)",
        (normal, _DATASET, "rel-20261201-001", "out_" + "a" * 32, {"root": _cv(1)}),
    )
    tx.execute(
        "INSERT INTO datasets.id_map (old_id, new_id, kind, support) VALUES (%s, %s, 'ops', 'rows_equal')",
        (old, _DATASET),
    )
    return {"dataset": old, "version": version, "recipe": recipe}


def test_saved_recipe_requires_refresh_and_reads_the_original_pair(store):  # noqa: F811
    with store.transaction() as tx:
        archived = _store_saved_recipe(tx)
    client = reference_client(store)
    path = REFERENCE_PATH.removesuffix("reference") + "recipe"
    route = path.format(dataset_id=archived["dataset"], version_id=archived["version"])
    assert client.get(route).status_code == 401
    assert client.get(route, headers={"x-dfo-principal": "publish"}).status_code == 403
    headers = {"x-dfo-principal": "refresh"}
    answer = client.get(route, headers=headers)
    assert answer.status_code == 200
    assert answer.json() == archived
    assert answer.headers["cache-control"] == "no-store"
    assert "location" not in answer.headers
    for unsupported in (
        path.format(dataset_id=_DATASET, version_id=_cv(2)),
        path.format(dataset_id=archived["dataset"], version_id="ocv_" + "9" * 32),
    ):
        missing = client.get(unsupported, headers=headers)
        assert (missing.status_code, missing.json()["code"]) == (404, "version_unknown")


@pytest.mark.parametrize(
    ("fault", "status", "code"),
    [
        ("withdrawn", 410, "version_withdrawn"),
        ("quarantined", 409, "identity_quarantined"),
        ("expired", 410, "version_expired"),
    ],
)
def test_saved_recipe_follows_the_frame_certificate(store, fault, status, code):  # noqa: F811
    with store.transaction() as tx:
        archived = _store_saved_recipe(tx, expired=fault == "expired")
        if fault == "withdrawn":
            tx.execute(
                "INSERT INTO datasets.withdrawal (version_id, withdrawn_by, reason) VALUES (%s, 'test', 'test')",
                (_cv(1),),
            )
        elif fault == "quarantined":
            tx.execute(
                "INSERT INTO datasets.identity_quarantine (id_kind, subject_id, incoming_bytes) VALUES ('spec', %s, %s)",
                (_DATASET, b"bad"),
            )
    route = (REFERENCE_PATH.removesuffix("reference") + "recipe").format(
        dataset_id=archived["dataset"], version_id=archived["version"]
    )
    refused = reference_client(store).get(route, headers={"x-dfo-principal": "refresh"})
    assert (refused.status_code, refused.json()["code"]) == (status, code)
    assert refused.headers["cache-control"] == "no-store"
    assert "recipe" not in refused.json()


@pytest.mark.parametrize("successor_expired", [False, True])
def test_a_replaced_saved_frame_names_the_readable_successor(store, successor_expired):  # noqa: F811
    with store.transaction() as tx:
        _dataset(tx)
        _put(tx, 1)
        _put(tx, 2, digest="sha256:" + "b" * 64)
        if successor_expired:
            tx.execute(
                "UPDATE datasets.v2_version SET expires_at = now() - interval '1 day' WHERE id = %s",
                (_cv(2),),
            )
        tx.execute(
            "INSERT INTO datasets.withdrawal (version_id, withdrawn_by, reason, replaced_by) "
            "VALUES (%s, 'test', 'replaced', %s)",
            (_cv(1), _cv(2)),
        )
    path = REFERENCE_PATH.format(dataset_id=_DATASET, version_id=_cv(1))
    response = reference_client(store).get(path, headers={"x-dfo-principal": "refresh"})
    assert (response.status_code, response.json()["code"]) == (410, "version_replaced")
    if successor_expired:
        assert "next" not in response.json()
    else:
        assert response.json()["next"] == [
            {"method": "GET", "href": f"/v2/datasets/{_DATASET}/versions/{_cv(2)}"}
        ]


def test_a_saved_version_of_a_v1_definition_reports_its_window(store):  # noqa: F811
    identity = {
        "identity_version": "spec1",
        "shape": {"kind": "stat_var", "id": "dcid:Amount_ODA"},
        "slots": [],
        "entities": {},
        "requested_window": {"kind": "range", "start_year": 2010, "end_year": 2020},
    }
    with store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.spec_registry (spec_id, identity_version, identity_bytes, identity_digest) "
            "VALUES (%s, 'spec1', %s, %s)",
            (_DATASET, json.dumps(identity).encode(), "a" * 64),
        )
        assert v2_versions.insert_dataset(tx, dataset_id=_DATASET, identity_version="spec1")
        _put(tx, 1)
        tx.execute(
            "INSERT INTO datasets.spec_definition (spec_id, schema_version, definition) VALUES (%s, 1, %s)",
            (_DATASET, {"identity": identity}),
        )
    path = REFERENCE_PATH.format(dataset_id=_DATASET, version_id=_cv(1))
    result = reference_client(store).get(
        path, params={"expand": "timing"}, headers={"x-dfo-principal": "refresh"}
    )
    assert result.status_code == 200, result.text
    assert result.json()["timing"] == {
        "periods": [],
        "window": {"kind": "range", "from": 2010, "to": 2020},
    }
