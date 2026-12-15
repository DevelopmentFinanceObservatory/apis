"""Route 5, `POST /v2/datasets` (`dfo_apis.v2.definitions`), in process over a migrated
Postgres clone, with identity version 2 on over the contract's fixture taxonomy."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path

import pytest
from dfo_spec_kit.identity import mint_spec_id, spec_id_from_value
from fastapi.testclient import TestClient

from dfo_apis.stores.database import v2_versions as v2
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_apis.stores.specs import runtime as identity_runtime
from dfo_apis.stores.specs.errors import (
    IdentityCollision,
    IdentityQuarantined,
    SpecRegistryStoreError,
)
from dfo_apis.stores.specs.v2 import canonicalize
from dfo_apis.v2 import builds
from dfo_apis.v2.contract import code_rules, input_bounds, minute_rates
from dfo_apis.v2.limits.admission import Admission
from dfo_apis.v2.mount import RouteGroup, build_v2_app
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    connect_live,
    connect_live_as,
    live_database,  # noqa: F401 (fixture)
)
from tests.apis.v2.support import schema_errors
from tests.apis.v2.test_versions_live import _V2_DEFINITION, _enable_v2_identity, _rig, _sql

pytestmark = [
    pytest.mark.live,
    pytest.mark.usefixtures("live_database"),
    pytest.mark.skipif(not SERVER_DSN, reason="set DFO_DATASET_STORE_LIVE_DSN to run live tests"),
]

_RUNTIME = os.environ.get("DATASET_STORE_RUNTIME_DB_USER")
# A family shape with an open party role, posted without `family` or `party_totals`.
_FLOW = {
    "identity_version": 2,
    "open_roles": ["provider"],
    "shape": {
        "measure": "amount",
        "population_type": "FinancialFlow",
        "stat_type": "measuredValue",
    },
    "window": {"kind": "all"},
}
_CONTRACT = Path(__file__).resolve().parents[3] / "contract"


def _v1_vector(name: str) -> dict:
    """The identity version 1 definition of the contract's identity vector `name`."""
    return json.loads((_CONTRACT / "vectors" / "identity" / f"{name}.json").read_bytes())["input"]


# A recorded identity version 1 definition of the fixture taxonomy's flow family.
_V1_FLOW = _v1_vector("binding-states-exact")


@pytest.fixture
def store() -> Iterator[LiveDatasetStore]:
    pool = ConnectionPool(connect=connect_live_as(_RUNTIME) if _RUNTIME else connect_live, size=6)
    try:
        yield LiveDatasetStore(connections=pool)
    finally:
        pool.close_all()


@pytest.fixture
def client(
    store: LiveDatasetStore,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> TestClient:
    """A datasets group built with identity version 2 on, so it declares route 5."""
    rig = _rig(store, tmp_path)
    _enable_v2_identity(monkeypatch, request)
    app = build_v2_app([RouteGroup.DATASETS], datasets=rig.runtime)
    return TestClient(app, follow_redirects=False)


def _canonical(definition: dict) -> tuple[str, dict]:
    """The id and canonical form of `definition`, with no family requirement."""
    canonical = canonicalize(definition, rules=identity_runtime.enabled_rules())
    return mint_spec_id(canonical), json.loads(canonical)


def _problem(response, status: int, code: str) -> dict:
    assert (response.status_code, response.json()["code"]) == (status, code), response.text
    return response.json()


def test_a_new_definition_answers_201_then_200(client: TestClient):
    dataset_id, canonical = _canonical(_V2_DEFINITION)
    # No Content-Type and a foreign Origin: route 5 skips both checks.
    first = client.post(
        "/v2/datasets",
        content=json.dumps({"definition": _V2_DEFINITION}),
        headers={"Origin": "https://elsewhere.example"},
    )

    assert first.status_code == 201, first.text
    assert first.headers["location"] == f"/v2/datasets/{dataset_id}"
    assert first.headers["cache-control"] == "no-store"
    body = first.json()
    assert not schema_errors("Dataset", body), schema_errors("Dataset", body)
    assert body == {
        "id": dataset_id,
        "kind": "base",
        "definition": canonical,
        "latest_version": None,
        "links": {"versions": f"/v2/datasets/{dataset_id}/versions"},
    }
    assert _sql(
        "SELECT identity_version FROM datasets.spec_registry WHERE spec_id = %s", dataset_id
    ) == [("2",)]
    assert _sql("SELECT count(*) FROM datasets.v2_dataset WHERE dataset_id = %s", dataset_id) == [
        (1,)
    ]

    again = client.post("/v2/datasets", json={"definition": canonical})

    assert again.status_code == 200, again.text
    assert "location" not in again.headers
    assert again.json() == body


def test_a_definition_without_party_totals_is_stored_left_out(client: TestClient):
    response = client.post("/v2/datasets", json={"definition": {**_FLOW, "family": "test-flow"}})

    assert response.status_code == 201, response.text
    assert response.json()["definition"]["party_totals"] == "left_out"


def test_a_restore_stores_as_written_without_the_family_requirement(client: TestClient):
    refused = client.post("/v2/datasets", json={"definition": _FLOW})
    assert "test-flow" in _problem(refused, 400, "request_invalid")["detail"]
    dataset_id, canonical = _canonical(_FLOW)

    response = client.post("/v2/datasets", json={"id": dataset_id, "definition": canonical})

    assert response.status_code == 201, response.text
    assert response.headers["location"] == f"/v2/datasets/{dataset_id}"
    assert response.json()["definition"] == canonical
    assert "family" not in canonical
    again = client.post("/v2/datasets", json={"id": dataset_id, "definition": canonical})
    assert again.status_code == 200, again.text


def test_a_restore_under_a_mapped_old_id_stores_its_new_id(
    client: TestClient, store: LiveDatasetStore
):
    dataset_id, canonical = _canonical(_V2_DEFINITION)
    old_id = "spec_" + "a" * 32
    with store.transaction() as tx:
        assert v2.insert_id_mapping(
            tx, v2.IdMapping(old_id=old_id, new_id=dataset_id, kind="spec_v1", support="single")
        )

    response = client.post("/v2/datasets", json={"id": old_id, "definition": canonical})

    assert response.status_code == 201, response.text
    assert response.headers["location"] == f"/v2/datasets/{dataset_id}"
    assert response.json()["id"] == dataset_id
    assert _sql("SELECT count(*) FROM datasets.spec_registry WHERE spec_id = %s", old_id) == [(0,)]


def test_an_import_answers_the_id_the_importer_gives_the_definition(client: TestClient):
    # The importer's id for each recorded version 1 definition, over the fixture taxonomy.
    legacy = json.loads((_CONTRACT / "identity-v2" / "legacy.json").read_bytes())
    dataset_id = legacy["binding-states-exact"]

    first = client.post("/v2/datasets", json={"import": _V1_FLOW})

    assert first.status_code == 201, first.text
    assert first.headers["location"] == f"/v2/datasets/{dataset_id}"
    body = first.json()
    assert not schema_errors("Dataset", body), schema_errors("Dataset", body)
    assert body["id"] == dataset_id
    assert body["definition"]["identity_version"] == 2
    assert body["definition"]["family"] == "flow"
    assert _sql(
        "SELECT identity_version FROM datasets.spec_registry WHERE spec_id = %s", dataset_id
    ) == [("2",)]

    again = client.post("/v2/datasets", json={"import": _V1_FLOW})

    assert again.status_code == 200, again.text
    assert again.json() == body


@pytest.mark.parametrize(
    ("definition", "code"),
    [
        (_v1_vector("shape-statvar-schema-single-member-sparse"), "no_family"),
        (_v1_vector("shape-stat-var-pin-empty-slots"), "pinned_variable"),
        # A public role named as a version 1 entity key.
        ({**_V1_FLOW, "entities": {"recipient": ["country/KEN"]}}, "placement_error"),
    ],
    ids=["no-family", "pinned-variable", "placement-error"],
)
def test_an_import_the_importer_holds_answers_its_reason(client: TestClient, definition, code):
    _problem(client.post("/v2/datasets", json={"import": definition}), 422, code)

    assert _sql("SELECT count(*) FROM datasets.spec_registry WHERE identity_version = '2'") == [
        (0,)
    ]


def test_an_import_of_a_held_version_1_id_answers_its_recorded_reason(
    client: TestClient, store: LiveDatasetStore
):
    with store.transaction() as tx:
        assert v2.insert_held_id(tx, spec_id_from_value(_V1_FLOW), "merge_unverified")

    _problem(client.post("/v2/datasets", json={"import": _V1_FLOW}), 422, "merge_unverified")

    assert _sql("SELECT count(*) FROM datasets.spec_registry WHERE identity_version = '2'") == [
        (0,)
    ]


def test_an_import_of_a_mapped_version_1_id_answers_the_dataset_it_maps_to(
    client: TestClient, store: LiveDatasetStore
):
    stored = client.post("/v2/datasets", json={"definition": _V2_DEFINITION})
    assert stored.status_code == 201, stored.text
    dataset_id = stored.json()["id"]
    with store.transaction() as tx:
        assert v2.insert_id_mapping(
            tx,
            v2.IdMapping(
                old_id=spec_id_from_value(_V1_FLOW),
                new_id=dataset_id,
                kind="spec_v1",
                support="single",
            ),
        )

    response = client.post("/v2/datasets", json={"import": _V1_FLOW})

    assert response.status_code == 200, response.text
    assert response.json() == stored.json()
    assert _sql("SELECT count(*) FROM datasets.spec_registry WHERE identity_version = '2'") == [
        (1,)
    ]


@pytest.mark.parametrize(
    ("body", "pointer"),
    [
        ({"import": {**_V1_FLOW, "shape": 5}}, "/import/shape"),
        ({"definition": {**_V2_DEFINITION, "shape": 5}}, "/definition"),
        ({"definition": {**_V2_DEFINITION, "identity_version": 1}}, "/definition"),
        ({"id": "spec_" + "0" * 32, "definition": _V2_DEFINITION}, "/id"),
        ({"id": "ops_1", "definition": _V2_DEFINITION}, "/id"),
        ({"definition": _V2_DEFINITION, "extra": 1}, "/extra"),
        ([_V2_DEFINITION], ""),
    ],
    ids=[
        "import-bad-shape",
        "bad-shape",
        "version-1",
        "id-mismatch",
        "id-grammar",
        "extra-member",
        "not-object",
    ],
)
def test_an_invalid_body_answers_request_invalid_and_stores_nothing(
    client: TestClient, body, pointer
):
    problem = _problem(client.post("/v2/datasets", json=body), 400, "request_invalid")

    assert problem["pointer"] == pointer
    assert _sql("SELECT count(*) FROM datasets.spec_registry WHERE identity_version = '2'") == [
        (0,)
    ]


@pytest.mark.parametrize(
    "body",
    [
        {"base": "spec_" + "0" * 32, "set": {"window": {"kind": "all"}}},
        {"derive": {"inputs": {}, "steps": []}},
    ],
    ids=["edit", "derive"],
)
def test_the_edit_and_derive_forms_are_refused_as_unavailable(client: TestClient, body):
    _problem(client.post("/v2/datasets", json=body), 422, "requested_option_unavailable")


@pytest.mark.parametrize(
    ("headers", "content", "status", "code"),
    [
        ({}, "a" * (input_bounds()["body_kib"] * 1024 + 1), 413, "payload_too_large"),
        ({}, "[" * 33 + "]" * 33, 400, "request_invalid"),
        ({"Content-Encoding": "gzip"}, "{}", 400, "request_invalid"),
    ],
    ids=["over-size-cap", "over-depth-cap", "compressed"],
)
def test_a_body_outside_the_request_checks_is_refused(
    client: TestClient, headers, content, status, code
):
    _problem(client.post("/v2/datasets", content=content, headers=headers), status, code)


@pytest.mark.parametrize(
    ("exc", "code"),
    [
        (IdentityQuarantined(subject_id="spec", id_kind="spec"), "identity_quarantined"),
        (IdentityCollision(subject_id="spec"), "identity_quarantined"),
        (SpecRegistryStoreError("store down"), "service_unavailable"),
    ],
    ids=["quarantined", "collision", "registry-store"],
)
def test_a_registry_refusal_answers_its_problem(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, exc, code
):
    def refuse(*_args, **_kwargs):
        raise exc

    monkeypatch.setattr(builds, "store_v2_definition", refuse)

    response = client.post("/v2/datasets", json={"definition": _V2_DEFINITION})

    rule = code_rules()[code]
    _problem(response, rule.status, code)


def test_the_twenty_first_anonymous_write_in_a_minute_is_rate_limited(client: TestClient):
    rate = minute_rates()["anonymous"]["write"]
    assert rate == 20
    body = {"definition": _V2_DEFINITION}
    statuses = [client.post("/v2/datasets", json=body).status_code for _ in range(rate)]
    assert statuses == [201] + [200] * (rate - 1)

    refused = client.post("/v2/datasets", json=body)

    problem = _problem(refused, 429, "rate_limited")
    assert problem["action"] == "retry"
    assert refused.headers["retry-after"] == str(problem["retry_after"]) == "3"


def test_an_import_is_admitted_as_a_write(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    classes: list[str] = []
    admit = Admission.admit

    async def spy(self, request, metered_class, **kwargs):
        classes.append(metered_class)
        return await admit(self, request, metered_class, **kwargs)

    monkeypatch.setattr(Admission, "admit", spy)

    response = client.post("/v2/datasets", json={"import": _V1_FLOW})

    assert response.status_code == 201, response.text
    assert classes == ["write"]


def test_route_5_is_undeclared_with_identity_version_2_off(store: LiveDatasetStore, tmp_path):
    rig = _rig(store, tmp_path)

    response = rig.client.post("/v2/datasets", json={"definition": _V2_DEFINITION})

    assert response.status_code == 404, response.text


def test_startup_names_a_missing_taxonomy_file_with_identity_version_2_on(
    store: LiveDatasetStore,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
):
    rig = _rig(store, tmp_path)
    _enable_v2_identity(monkeypatch, request)
    empty = tmp_path / "taxonomy"
    empty.mkdir()
    monkeypatch.setattr(
        identity_runtime, "runtime_rules", lambda: identity_runtime.load_rules(empty)
    )
    app = build_v2_app([RouteGroup.DATASETS], datasets=rig.runtime)

    with (
        pytest.raises(RuntimeError, match=r"taxonomy file .*cutover\.json\.gz is missing"),
        TestClient(app),
    ):
        pass
