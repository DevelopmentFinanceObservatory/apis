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

from dfo_apis.datasets.identities.import_v1 import Reference, import_base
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
# Window and unit edits the `ai` data-mcp client makes locally, recorded from the dev API.
_AI_EDITS = json.loads(
    (Path(__file__).parents[2] / "fixtures" / "ai_client_edits.json").read_text()
)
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


@pytest.mark.parametrize(
    ("body", "pointer"),
    [
        ({"definition": {**_V2_DEFINITION, "shape": 5}}, "/definition"),
        ({"definition": {**_V2_DEFINITION, "identity_version": 1}}, "/definition"),
        ({"id": "spec_" + "0" * 32, "definition": _V2_DEFINITION}, "/id"),
        ({"id": "ops_1", "definition": _V2_DEFINITION}, "/id"),
        ({"definition": _V2_DEFINITION, "extra": 1}, "/extra"),
        ([_V2_DEFINITION], ""),
    ],
    ids=["bad-shape", "version-1", "id-mismatch", "id-grammar", "extra-member", "not-object"],
)
def test_an_invalid_body_answers_request_invalid_and_stores_nothing(
    client: TestClient, body, pointer
):
    problem = _problem(client.post("/v2/datasets", json=body), 400, "request_invalid")

    assert problem["pointer"] == pointer
    assert _sql("SELECT count(*) FROM datasets.spec_registry WHERE identity_version = '2'") == [
        (0,)
    ]


def test_the_derive_form_is_refused_as_unavailable(client: TestClient):
    body = {"derive": {"inputs": {}, "steps": []}}

    _problem(client.post("/v2/datasets", json=body), 422, "requested_option_unavailable")


def _stored(client: TestClient, definition: dict) -> str:
    response = client.post("/v2/datasets", json={"definition": definition})
    assert response.status_code == 201, response.text
    return response.json()["id"]


def _imported(identity: dict) -> dict:
    """The identity version 2 definition the importer makes of the version 1 `identity`, over
    the taxonomy the client fixture enables."""
    rules = identity_runtime.enabled_rules()
    reference = Reference(key="ai", spec_id=spec_id_from_value(identity), definition=identity)
    return json.loads(import_base(reference, rules.baseline, rules.working, dict(rules.aliases)))


@pytest.mark.parametrize("case", _AI_EDITS["cases"], ids=[c["name"] for c in _AI_EDITS["cases"]])
def test_an_ai_client_edit_gives_the_definition_its_local_edit_gives(client: TestClient, case):
    """The `ai` data-mcp client's recorded window and unit edits, made by route 5 on the
    imported seed, give the imported definition of the identity the client's local edit made,
    and posting that definition answers the same id."""
    seed = case["seed"]
    assert spec_id_from_value(seed) == case["seed_id"]
    if "window" in case:
        local = {**seed, "requested_window": case["window"]}
        names = {"start_year": "from", "end_year": "to"}
        changes = {"window": {names.get(key, key): v for key, v in case["window"].items()}}
    else:
        unit = {"state": "value", "request": case["unit"]}
        local = {**seed, "facets": {**seed.get("facets", {}), "unit": unit}}
        changes = {"unit": case["unit"]}
    assert spec_id_from_value(local) == case["minted"]
    expected_id, expected = _canonical(_imported(local))
    base_id = _stored(client, _imported(seed))

    edited = client.post("/v2/datasets", json={"base": base_id, "set": changes})

    assert edited.status_code == 201, edited.text
    body = edited.json()
    assert (body["id"], body["definition"]) == (expected_id, expected)
    assert edited.headers["location"] == f"/v2/datasets/{expected_id}"
    posted = client.post("/v2/datasets", json={"definition": body["definition"]})
    assert posted.status_code == 200, posted.text
    assert posted.json() == body


@pytest.mark.parametrize(
    "unit",
    [
        {"currency": "eur", "prices": "current"},
        {"currency": "EUR", "prices": "constant"},
        {"currency": "EUR", "prices": "constant", "base_year": "2024"},
        {"currency": "EUR", "prices": "current", "base_year": 2024},
        {"currency": "EUR", "prices": "real"},
    ],
    ids=["lower-case", "constant-no-year", "year-string", "current-with-year", "prices-real"],
)
def test_a_unit_the_ai_client_refuses_is_refused_at_the_set(client: TestClient, unit):
    base_id = _stored(client, _V2_DEFINITION)
    facets = {key: v for key, v in _V2_DEFINITION["facets"].items() if key != "unit"}
    body = {"base": base_id, "set": {"unit": unit, "facets": facets}}

    problem = _problem(client.post("/v2/datasets", json=body), 400, "request_invalid")

    assert problem["pointer"] == "/set"


def test_an_edit_merges_roles_and_clears_what_it_names(client: TestClient):
    base = {**_FLOW, "family": "test-flow", "roles": {"recipient": ["country/KEN"]}}
    base_id = _stored(client, base)
    body = {
        "base": base_id,
        "set": {"roles": {"provider": ["country/FRA"]}, "facets": {"provenance": None}},
        "clear": ["open_roles.provider", "roles.recipient"],
    }

    response = client.post("/v2/datasets", json=body)

    assert response.status_code == 201, response.text
    definition = response.json()["definition"]
    assert definition["roles"] == {"provider": ["country/FRA"]}
    assert definition["facets"] == {"provenance": None}
    assert "open_roles" not in definition
    assert "party_totals" not in definition


def test_an_edit_keeps_the_measure_and_may_change_slots(client: TestClient):
    base_id = _stored(client, {**_FLOW, "family": "test-flow"})
    measure = _FLOW["shape"]

    other = {**measure, "measure": "count"}
    refused = client.post("/v2/datasets", json={"base": base_id, "set": {"shape": other}})
    assert _problem(refused, 422, "edit_changes_shape")["pointer"] == "/set/shape"
    pinned = {"variable": "MalariaGrantDisbursements"}
    refused = client.post("/v2/datasets", json={"base": base_id, "set": {"shape": pinned}})
    _problem(refused, 422, "edit_changes_shape")

    slotted = {**measure, "slots": {"sector": "Health"}}
    edited = client.post("/v2/datasets", json={"base": base_id, "set": {"shape": slotted}})
    assert edited.status_code == 201, edited.text
    assert edited.json()["definition"]["shape"] == slotted


@pytest.mark.parametrize("kind", ["spec_v1", "ops"])
def test_an_edit_of_a_mapped_old_base_edits_its_new_dataset(
    client: TestClient, store: LiveDatasetStore, kind: str
):
    new_id = _stored(client, _V2_DEFINITION)
    old_id = ("spec_" if kind == "spec_v1" else "ops_") + "b" * 32
    with store.transaction() as tx:
        assert v2.insert_id_mapping(
            tx, v2.IdMapping(old_id=old_id, new_id=new_id, kind=kind, support="single")
        )
    changes = {"window": {"kind": "latest"}}

    by_old = client.post("/v2/datasets", json={"base": old_id, "set": changes})

    assert by_old.status_code == 201, by_old.text
    assert by_old.json()["definition"] == {**_V2_DEFINITION, "window": {"kind": "latest"}}
    by_new = client.post("/v2/datasets", json={"base": new_id, "set": changes})
    assert by_new.status_code == 200, by_new.text
    assert by_new.json() == by_old.json()


@pytest.mark.parametrize(
    ("base", "status", "code"),
    [
        ("spec_" + "c" * 32, 404, "dataset_unknown"),
        ("ops_" + "c" * 32, 404, "not_found"),
        ("stored-then-quarantined", 409, "identity_quarantined"),
        ("cv_" + "c" * 32, 400, "request_invalid"),
    ],
    ids=["unknown", "unmapped-ops", "quarantined", "not-a-dataset-id"],
)
def test_a_base_route_6_refuses_is_refused_as_route_6_refuses_it(
    client: TestClient, base: str, status: int, code: str
):
    if base == "stored-then-quarantined":
        base = _stored(client, _V2_DEFINITION)
        _sql(
            "INSERT INTO datasets.identity_quarantine (id_kind, subject_id, held_bytes, "
            "incoming_bytes) VALUES ('spec', %s, %s, %s)",
            base,
            b"held",
            b"incoming",
        )

    response = client.post("/v2/datasets", json={"base": base, "set": {"window": {"kind": "all"}}})

    _problem(response, status, code)
    if status != 400:
        assert client.get(f"/v2/datasets/{base}").json()["code"] == code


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
        pytest.raises(RuntimeError, match=r"taxonomy file .*cutover\.json is missing"),
        TestClient(app),
    ):
        pass
