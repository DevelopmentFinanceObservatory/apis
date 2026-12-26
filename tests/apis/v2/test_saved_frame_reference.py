"""The first-party saved-frame reference reads only exact stored pairs."""

from types import SimpleNamespace
from typing import Any, cast

from fastapi import FastAPI
from fastapi.testclient import TestClient

from dfo_apis.datasets.admission.principals import Grant, Principals
from dfo_apis.stores.database import pinned_map
from dfo_apis.v2.datasets import REFERENCE_PATH, drawing_router
from dfo_apis.v2.mount import RequestLine
from dfo_apis.v2.problems import install_problem_handlers
from dfo_apis.v2.runtime import DatasetsRuntime, RuntimeCell
from tests.apis.stores.database.live_database import live_database  # noqa: F401
from tests.apis.stores.database.test_saved_frames_live import _DATASET, _OLD, _cv, _put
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
    for asked in (route, path(_OLD, _cv(2))):
        response = client.get(asked, headers=headers)
        assert response.status_code == 200
        assert response.json() == {"dataset": _DATASET, "version": _cv(1)}
        assert response.headers["cache-control"] == "no-store"
        assert "location" not in response.headers
    failures: list[Any] = []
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
    withdrawn = client.get(route, headers=headers)
    assert withdrawn.status_code == 404
    assert withdrawn.headers["cache-control"] == "no-store"
    failures.append({key: value for key, value in withdrawn.json().items() if key != "trace_id"})
    assert all(failure == failures[0] for failure in failures)
