"""The first-party saved-frame reference reads only exact stored pairs."""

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
