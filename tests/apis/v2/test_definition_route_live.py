"""Route 5, `POST /v2/datasets` (`dfo_apis.v2.definitions`), in process over a migrated
Postgres clone, with identity version 2 on over the contract's fixture taxonomy."""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import time
from collections.abc import Callable, Collection, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Any

import pytest
from dfo_spec_kit.identity import build_projection, mint_spec_id, spec_id_from_value
from dfo_spec_kit.identity import canonicalize as jcs
from fastapi.testclient import TestClient
from httpx import Response

from dfo_analysis_engine.refusal import AnalysisRefused, Refusal
from dfo_apis.contract import code_rules, document, input_bounds, minute_rates
from dfo_apis.datasets.analysis.builds.stored_inputs import input_lines
from dfo_apis.datasets.execution.v2_jobs import step_refused_problem
from dfo_apis.datasets.identities.import_v1 import Reference, import_base
from dfo_apis.datasets.serving.builds.engine_query import legacy_build_definition
from dfo_apis.stores.database import pinned_map
from dfo_apis.stores.database import v2_versions as v2
from dfo_apis.stores.database.definition_rows import (
    DefinitionRow,
    write_definition_rows,
)
from dfo_apis.stores.database.errors import PoolTimeoutError
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_apis.stores.specs import runtime as identity_runtime
from dfo_apis.stores.specs.errors import (
    IdentityCollision,
    IdentityQuarantined,
    SpecRegistryStoreError,
)
from dfo_apis.stores.specs.identity import recompute_identity
from dfo_apis.stores.specs.registry import LiveSpecRegistry, V2Stored, store_v2_definition
from dfo_apis.stores.specs.v2 import canonicalize
from dfo_apis.v2 import builds, definitions
from dfo_apis.v2.answer.identity_entry import PinnedVariable, describe_entry
from dfo_apis.v2.derive import _check_members as check_members
from dfo_apis.v2.edit_checks import EditChecks, check_slot_codes
from dfo_apis.v2.known import known_definition
from dfo_apis.v2.limits.admission import Admission
from dfo_apis.v2.mount import RouteGroup, build_v2_app
from dfo_apis.v2.naming import Named, write_named
from dfo_apis.v2.problems import ProblemError
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.model.types import level_axes
from dfo_data_tools.platform.vocabulary.roles import role_key_axis
from tests.apis.datasets.serving.builds._support import build_deps
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    connect_live,
    connect_live_as,
    live_database,  # noqa: F401 (fixture)
)
from tests.apis.v2.support import facts_of, schema_errors
from tests.apis.v2.test_versions_live import (
    _V2_DEFINITION,
    _enable_v2_identity,
    _rig,
    _sql,
    _store_definition,
)
from tests.service_accounts import service_headers

pytestmark = [
    pytest.mark.live,
    pytest.mark.usefixtures("live_database"),
    pytest.mark.skipif(not SERVER_DSN, reason="set DFO_DATASET_STORE_LIVE_DSN to run live tests"),
]

_RUNTIME = os.environ.get("DATASET_STORE_RUNTIME_DB_USER")
_BACKFILL = Path(v2.__file__).with_name("migrations") / "1010_v2_dataset_backfill.sql"
# Window and unit edits the `ai` data-mcp client makes locally, recorded from the dev API.
_AI_EDITS = json.loads(
    (Path(__file__).parents[2] / "fixtures" / "ai_client_edits.json").read_text()
)
# A family shape with an open party role, posted without `family` or `party_totals`.
_POSITIVE = {"column": "value", "comparison": ">", "value": 0}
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


def _self_hashed(definition: dict) -> dict:
    """A restore body of `definition` under the id its RFC 8785 bytes hash to."""
    return {"id": mint_spec_id(jcs(definition)), "definition": definition}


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


_JSON = {"Content-Type": "application/json"}


def _import(client: TestClient, definition: dict) -> Response:
    """The first-party import of `definition`."""
    return client.post(
        "/internal/datasets/imports",
        json={"import": definition},
        headers=service_headers("refresh-secret"),
    )


def _canonical(definition: dict) -> tuple[str, dict]:
    """The id and canonical form of `definition`, with no family requirement."""
    canonical = canonicalize(definition, rules=identity_runtime.enabled_rules())
    return mint_spec_id(canonical), json.loads(canonical)


def _problem(response, status: int, code: str) -> dict:
    assert (response.status_code, response.json()["code"]) == (status, code), response.text
    return response.json()


def test_a_new_definition_answers_201_then_200(client: TestClient):
    dataset_id, canonical = _canonical(_V2_DEFINITION)
    # A foreign Origin: route 5 skips the Origin check.
    first = client.post(
        "/v2/datasets",
        content=json.dumps({"definition": _V2_DEFINITION}),
        headers={"Content-Type": "application/json", "Origin": "https://elsewhere.example"},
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
        "as_input": {
            "columns": [
                {"name": "provider", "state": "unstated"},
                {"name": "recipient", "state": "single"},
            ],
            "kind": "points",
            "spans": False,
            "one_period": False,
            "depth": 0,
        },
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

    # The daily delete removes the dataset row of an unused definition and keeps the registry
    # row: the id is unknown until the definition is posted again, which stores it now.
    _sql("DELETE FROM datasets.v2_dataset WHERE dataset_id = %s", dataset_id)
    unknown = _problem(client.get(f"/v2/datasets/{dataset_id}"), 404, "dataset_unknown")
    restored = client.post("/v2/datasets", json={"id": dataset_id, "definition": canonical})

    assert unknown["next"] == [
        {"method": "POST", "href": "/v2/datasets", "body_schema": "DatasetCreateRequest"}
    ]
    assert restored.status_code == 201, restored.text
    assert restored.json() == body


def test_an_answer_naming_a_deleted_definition_makes_it_known_again(
    client: TestClient, store: LiveDatasetStore
):
    dataset_id, canonical = _canonical(_V2_DEFINITION)
    assert client.post("/v2/datasets", json={"definition": _V2_DEFINITION}).status_code == 201
    # The daily delete removes the dataset row of an unused definition and keeps the registry
    # row.
    _sql("DELETE FROM datasets.v2_dataset WHERE dataset_id = %s", dataset_id)
    _problem(client.get(f"/v2/datasets/{dataset_id}"), 404, "dataset_unknown")

    with store.transaction() as tx:
        write_definition_rows(
            tx, {dataset_id: DefinitionRow(identity_version=2, definition=canonical)}
        )
    response = client.get(f"/v2/datasets/{dataset_id}")

    assert response.status_code == 200, response.text
    assert response.json()["definition"] == canonical


@pytest.mark.parametrize("door", ["register_canonical", "register_served_definition"])
def test_an_identity_version_2_definition_the_registry_alone_stores_is_known_on_v2(
    client: TestClient, store: LiveDatasetStore, door: str
):
    dataset_id, canonical = _canonical(_V2_DEFINITION)
    registry = LiveSpecRegistry(store=store)
    if door == "register_canonical":
        registry.register_canonical(
            canonical=recompute_identity(canonical).identity_bytes,
            schema_version=1,
            supplied_spec_id=dataset_id,
        )
    else:
        registry.register_served_definition(
            served=recompute_identity(canonical), schema_version=1, posted_spec_id=None
        )

    response = client.get(f"/v2/datasets/{dataset_id}")

    assert response.status_code == 200, response.text
    assert response.json()["id"] == dataset_id
    assert _sql(
        "SELECT identity_version FROM datasets.v2_dataset WHERE dataset_id = %s", dataset_id
    ) == [("2",)]


def test_the_unit_that_a_series_is_declared_in_stores_the_dataset_without_one(client: TestClient):
    plain = {
        "identity_version": 2,
        "shape": {
            "measure": "worldBank/NY_GDP_MKTP_KD",
            "population_type": "EconomicActivity",
            "stat_type": "measuredValue",
        },
        "window": {"kind": "all"},
    }
    unit = {"currency": "USD", "prices": "constant", "base_year": 2015}
    stored = client.post("/v2/datasets", json={"definition": plain})
    assert stored.status_code == 201, stored.text

    asked = client.post("/v2/datasets", json={"definition": {**plain, "unit": unit}})

    assert (asked.status_code, asked.json()["id"]) == (200, stored.json()["id"]), asked.text
    # A stored id names the definition it was made from.
    restore = _self_hashed(_canonical({**plain, "unit": unit})[1])
    assert client.post("/v2/datasets", json=restore).json()["id"] == restore["id"]


def test_a_definition_without_party_totals_is_stored_left_out(client: TestClient):
    response = client.post("/v2/datasets", json={"definition": {**_FLOW, "family": "test-flow"}})

    assert response.status_code == 201, response.text
    assert response.json()["definition"]["party_totals"] == "left_out"


def test_party_totals_of_a_variable_speak_of_the_parties_it_does_not_name(client: TestClient):
    between = get_index().statvars[0].dcid
    by_provider = next(
        each.dcid
        for each in get_index().statvars
        if set(map(role_key_axis, each.observation_properties)) == {"origin"}
    )
    kenya = {"recipient": ["country/KEN"]}
    left_out = {}
    for name, variable, roles in (
        ("flow", between, {}),
        ("one-party", between, kenya),
        ("two-parties", between, {**kenya, "provider": ["country/FRA"]}),
        ("only-party", by_provider, {"provider": ["country/FRA"]}),
        ("places", "Test_AtPlaces", {}),
        ("a-place", "Test_AtPlaces", {"place": ["country/KEN"]}),
    ):
        base = _stored(client, {**_V2_DEFINITION, "roles": roles, "shape": {"variable": variable}})
        edit = {"base": base, "set": {"party_totals": "left_out"}}
        posted = {**_V2_DEFINITION, "roles": roles, "shape": {"variable": variable}}
        ids = [
            client.post("/v2/datasets", json=body).json()["id"]
            for body in (edit, {"definition": {**posted, "party_totals": "left_out"}})
        ]
        assert ids[0] == ids[1]
        stated = client.get(f"/v2/datasets/{ids[0]}").json()["definition"].get("party_totals")
        left_out[name] = stated if ids[0] != base else None

    assert left_out == {
        "flow": "left_out",
        "one-party": "left_out",
        "two-parties": None,
        "only-party": None,
        "places": None,
        "a-place": None,
    }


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
    for unchanged in ({"set": {}}, {"clear": ["roles.recipient"]}):
        edited = client.post("/v2/datasets", json={"base": dataset_id, **unchanged})
        assert edited.status_code == 200, edited.text
        assert edited.json()["id"] == dataset_id
    changed = client.post(
        "/v2/datasets", json={"base": dataset_id, "set": {"window": {"kind": "latest"}}}
    )
    problem = _problem(changed, 422, "edit_changes_shape")
    assert problem["pointer"] == "/base"
    assert "test-flow" in problem["detail"]


_FULL = {**_FLOW, "family": "test-flow"}
_NO_PARTY = {key: value for key, value in _FULL.items() if key != "open_roles"}


@pytest.mark.parametrize(
    "definition",
    [
        _V2_DEFINITION,
        {**_V2_DEFINITION, "roles": {}},
        {**_V2_DEFINITION, "facets": {}},
        _FULL,
        _NO_PARTY,
        {**_FULL, "party_totals": "kept"},
        {**_FULL, "open_roles": ["provider", "recipient"]},
        {**_FULL, "roles": {"recipient": ["country/KEN", "country/SEN"]}},
        {**_NO_PARTY, "roles": {"provider": ["country/FRA"], "recipient": ["country/KEN"]}},
        {**_NO_PARTY, "roles": {"place": ["country/KEN"]}},
        {**_V2_DEFINITION, "roles": {"creditor": ["country/FRA"]}},
        {**_FULL, "window": {"kind": "latest"}},
        {**_FULL, "window": {"kind": "range", "from": 2015, "to": 2020}},
        {**_FULL, "window": {"kind": "range", "from": 2015}},
        {**_FULL, "unit": {"currency": "USD", "prices": "constant", "base_year": 2020}},
        {**_FULL, "unit": {"currency": {"role": "recipient"}, "prices": "current"}},
        {**_FULL, "facets": {"measurement_method": None}},
    ],
)
def test_every_reader_reads_each_definition_the_route_accepts(
    client: TestClient, store: LiveDatasetStore, definition: dict
):
    posted = client.post("/v2/datasets", json={"definition": definition})
    assert posted.status_code == 201, posted.text
    dataset_id = posted.json()["id"]

    assert client.get(f"/v2/datasets/{dataset_id}").json() == posted.json()
    assert posted.json()["as_input"]
    assert client.post("/v2/datasets", json={"base": dataset_id, "set": {}}).status_code == 200
    assert _derived(client, {"a": dataset_id})
    with store.transaction() as tx:
        stored = known_definition(tx, dataset_id).stored
    assert stored is not None
    assert legacy_build_definition(stored).spec_id == dataset_id
    # A pinned variable has no question to describe.
    expected = pytest.raises(PinnedVariable) if "variable" in definition["shape"] else nullcontext()
    with expected:
        assert describe_entry(stored).dataset_id == dataset_id


@pytest.mark.parametrize("role", ["recipent", "donor", "sector", "creditor", "financingRecipient"])
def test_a_role_no_measure_has_is_refused_at_the_role(client: TestClient, role: str):
    stated = {**_NO_PARTY, "roles": {role: ["country/KEN"]}}
    refused = client.post("/v2/datasets", json={"definition": stated})
    problem = _problem(refused, 422, "requested_option_unavailable")
    assert problem["pointer"] == f"/definition/roles/{role}"
    assert client.post("/v2/datasets", json={"definition": _NO_PARTY}).status_code == 201
    base = _canonical(_NO_PARTY)[0]
    edited = client.post(
        "/v2/datasets", json={"base": base, "set": {"roles": {role: ["country/KEN"]}}}
    )
    assert edited.status_code in (400, 422), edited.text
    assert _sql("SELECT count(*) FROM datasets.v2_dataset") == [(1,)]


def test_a_stored_measure_keyed_by_a_graph_role_keeps_its_edits(
    client: TestClient, store: LiveDatasetStore
):
    stated = {**_NO_PARTY, "roles": {"creditor": ["country/FRA"]}}
    base, canonical = _canonical(stated)
    _store_definition(store, base, canonical)
    latest = {"window": {"kind": "latest"}}

    assert client.post("/v2/datasets", json={"base": base, "set": latest}).status_code == 201
    renamed = {"set": {"roles": {"provider": ["country/FRA"]}}, "clear": ["roles.creditor"]}
    edited = client.post("/v2/datasets", json={"base": base, **renamed})
    assert edited.status_code == 201, edited.text
    assert edited.json()["definition"]["roles"] == {"provider": ["country/FRA"]}
    refused = client.post(
        "/v2/datasets", json={"base": base, "set": {"roles": {"debtor": ["country/KEN"]}}}
    )
    problem = _problem(refused, 422, "requested_option_unavailable")
    assert problem["pointer"] == "/set/roles/debtor"


def _registry_bytes(dataset_id: str) -> list[bytes]:
    return [
        bytes(row[0])
        for row in _sql(
            "SELECT identity_bytes FROM datasets.spec_registry WHERE spec_id = %s", dataset_id
        )
    ]


def test_a_restore_naming_a_node_the_graph_lacks_stores_only_when_the_registry_holds_it(
    client: TestClient, store: LiveDatasetStore
):
    definition = {**_FLOW, "family": "test-flow", "roles": {"recipient": ["Togo"]}}
    raw = canonicalize(definition, rules=identity_runtime.enabled_rules())
    dataset_id = mint_spec_id(raw)
    body = {"id": dataset_id, "definition": json.loads(raw)}

    unregistered = client.post("/v2/datasets", json=body)
    assert _problem(unregistered, 422, "invalid_role_ref")["pointer"] == (
        "/definition/roles/recipient/0"
    )
    assert _registry_bytes(dataset_id) == []
    # Stored while the graph had the node, then removed by the daily delete.
    assert builds.store_definition(store, dataset_id=dataset_id, canonical=raw) is V2Stored.NEW
    _sql("DELETE FROM datasets.v2_dataset WHERE dataset_id = %s", dataset_id)

    response = client.post("/v2/datasets", json=body)

    assert response.status_code == 201, response.text
    assert response.json()["definition"] == json.loads(raw)


def test_a_definition_row_in_another_form_reads_as_absent_until_an_answer_names_it_again(
    client: TestClient, store: LiveDatasetStore, caplog: pytest.LogCaptureFixture
):
    posted = {**_V2_DEFINITION, "roles": {"recipient": ["country/SEN", "country/KEN"]}}
    dataset_id, canonical = _canonical(posted)
    assert canonical["roles"] != posted["roles"]
    # A row in posted order: the rules canonicalise it to its key, its own bytes do not.
    _store_definition(store, dataset_id, posted)

    with caplog.at_level("WARNING"):
        _problem(client.get(f"/v2/datasets/{dataset_id}"), 404, "dataset_unknown")
    assert _row_logs(caplog, dataset_id) == [("dfo_apis.stores.specs.identity", "ERROR")]
    # Route 4's write of the row an answer naming the dataset keeps.
    named = Named()
    named.put(dataset_id, canonical)
    write_named(store, named.rows_of({"dataset": {"id": dataset_id}}))

    read = client.get(f"/v2/datasets/{dataset_id}")

    assert read.status_code == 200, read.text
    assert read.json()["definition"] == canonical


def _row_logs(caplog: pytest.LogCaptureFixture, dataset_id: str) -> list[tuple[str, str]]:
    """The logger and level of each record at warning or above naming `dataset_id`."""
    return [
        (record.name, record.levelname)
        for record in caplog.records
        if record.levelno >= logging.WARNING and dataset_id in record.getMessage()
    ]


def test_a_definition_row_the_grammar_does_not_read_logs_one_error_and_reads_as_absent(
    client: TestClient, store: LiveDatasetStore, caplog: pytest.LogCaptureFixture
):
    dataset_id = "spec_" + "9" * 32
    with store.transaction() as tx:
        write_definition_rows(tx, {dataset_id: DefinitionRow(identity_version=2, definition=None)})

    with caplog.at_level("WARNING"):
        _problem(client.get(f"/v2/datasets/{dataset_id}"), 404, "dataset_unknown")

    assert _row_logs(caplog, dataset_id) == [("dfo_apis.stores.specs.identity", "ERROR")]


def test_registry_bytes_that_do_not_hash_to_their_id_answer_500_and_are_never_served(
    client: TestClient, caplog: pytest.LogCaptureFixture
):
    dataset_id, _ = _canonical(_V2_DEFINITION)
    assert client.post("/v2/datasets", json={"definition": _V2_DEFINITION}).status_code == 201
    other = canonicalize(_FLOW, rules=identity_runtime.enabled_rules())
    _sql(
        "UPDATE datasets.spec_registry SET identity_bytes = %s WHERE spec_id = %s",
        other,
        dataset_id,
    )
    unraised = TestClient(client.app, raise_server_exceptions=False)

    with caplog.at_level("ERROR"):
        response = unraised.get(f"/v2/datasets/{dataset_id}")

    assert _problem(response, 500, "internal_error")
    assert any(
        record.levelname == "ERROR" and dataset_id in record.getMessage()
        for record in caplog.records
    )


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

    first = _import(client, _V1_FLOW)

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

    again = _import(client, _V1_FLOW)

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
    _problem(_import(client, definition), 422, code)

    assert _sql("SELECT count(*) FROM datasets.spec_registry WHERE identity_version = '2'") == [
        (0,)
    ]


def test_an_import_refuses_an_ill_formed_definition_and_a_caller_without_proof(client: TestClient):
    refused = _problem(_import(client, {**_V1_FLOW, "shape": 5}), 400, "request_invalid")
    assert refused["pointer"] == "/import/shape"
    unproved = client.post("/internal/datasets/imports", json={"import": _V1_FLOW})
    _problem(unproved, 401, "unauthenticated")


@pytest.mark.parametrize("digest", ["0" * 64, "f" * 64])
def test_an_import_of_a_held_version_1_id_answers_its_recorded_reason(
    client: TestClient, store: LiveDatasetStore, digest
):
    """A held record answers its reason whatever digest it states, and the import writes
    nothing: the record stays as recorded and no dataset is stored."""
    old_id = spec_id_from_value(_V1_FLOW)
    with store.transaction() as tx:
        v2.put_held_id(tx, old_id, v2.HeldId("merge_unverified", digest))

    _problem(_import(client, _V1_FLOW), 422, "merge_unverified")

    assert _sql(
        "SELECT reason, taxonomy_digest FROM datasets.held_id WHERE old_id = %s", old_id
    ) == [("merge_unverified", digest)]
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

    response = _import(client, _V1_FLOW)

    assert response.status_code == 200, response.text
    assert response.json() == stored.json()
    assert _sql("SELECT count(*) FROM datasets.spec_registry WHERE identity_version = '2'") == [
        (1,)
    ]


@pytest.mark.parametrize(
    ("body", "pointer"),
    [
        ({"import": _V1_FLOW}, "/import"),
        ({"definition": {**_V2_DEFINITION, "shape": 5}}, "/definition"),
        ({"definition": {**_V2_DEFINITION, "identity_version": 1}}, "/definition"),
        ({"id": "spec_" + "0" * 32, "definition": _V2_DEFINITION}, "/id"),
        ({"id": "ops_1", "definition": _V2_DEFINITION}, "/id"),
        (
            _self_hashed(
                {**_V2_DEFINITION, "roles": {"recipient": ["country/UGA", "country/KEN"]}}
            ),
            "/id",
        ),
        (_self_hashed({"identity_version": 2, "nonsense": True}), "/definition"),
        (
            {"id": spec_id_from_value(_V1_FLOW), "definition": build_projection(_V1_FLOW)},
            "/definition",
        ),
        ({"definition": _V2_DEFINITION, "extra": 1}, "/extra"),
        (
            {"definition": _V2_DEFINITION, "resolved_stat_var_dcids": ["OtherVariable"]},
            "/resolved_stat_var_dcids",
        ),
        (
            {"definition": {**_V2_DEFINITION, "resolved_stat_var_dcids": ["OtherVariable"]}},
            "/definition",
        ),
        ([_V2_DEFINITION], ""),
    ],
    ids=[
        "import",
        "bad-shape",
        "version-1",
        "id-mismatch",
        "id-grammar",
        "noncanonical-self-hashed",
        "grammar-invalid-self-hashed",
        "version-1-projection-under-its-id",
        "extra-member",
        "definition-with-posted-member-list",
        "posted-member-list-in-definition",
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
    if isinstance(body, dict) and isinstance(body.get("id"), str):
        assert _sql(
            "SELECT count(*) FROM datasets.spec_registry WHERE spec_id = %s", body["id"]
        ) == [(0,)]


def _rank(source: str, name: str = "top") -> dict:
    return {"as": name, "op": "rank", "input": source, "by": "value"}


def _growth(source: str, period: dict | None = None, name: str = "grown") -> dict:
    return {"as": name, "op": "growth", "input": source} | ({"period": period} if period else {})


def _share(source: str, of: str, by: str | None = None, name: str = "shared") -> dict:
    return {"as": name, "op": "share", "input": source, "of": of} | ({"by": by} if by else {})


def _doubled(source: str, times: int) -> list[dict]:
    """Steps that each compare the step before with a year of it, so the tree doubles each time."""
    steps, previous = [], source
    for n in range(times):
        year = {"column": "period", "in": ["2020"]}
        steps.append({"as": f"y{n}", "op": "filter", "input": previous, "where": year})
        steps.append({"as": f"d{n}", "op": "compare", "input": previous, "of": f"y{n}"})
        previous = f"d{n}"
    return steps


def _derive(inputs: dict, steps: list | None = None) -> dict:
    return {"derive": {"inputs": inputs, "steps": steps or [_rank(next(iter(inputs)))]}}


def _derived(client: TestClient, inputs: dict, steps: list | None = None) -> str:
    response = client.post("/v2/datasets", json=_derive(inputs, steps))
    assert response.status_code == 201, response.text
    return response.json()["id"]


def _version(store: LiveDatasetStore, dataset_id: str, version_id: str) -> None:
    """Store a version row of `dataset_id`, as a published build writes it."""
    now = datetime.now(UTC)
    with store.transaction() as tx:
        v2.insert_dataset(tx, dataset_id=dataset_id, identity_version="2")
        assert v2.insert_version(
            tx,
            v2.Version(
                version_id=version_id,
                dataset_id=dataset_id,
                built_at=now,
                read_at=now,
                release="release-1",
                release_read_at=now,
                facts=facts_of(),
                files={},
                expires_at=now + timedelta(days=30),
            ),
        )


def test_a_derive_answers_201_then_200_with_the_derived_dataset(client: TestClient):
    base = _stored(client, _V2_DEFINITION)
    body = _derive({"aid": base})

    first = client.post("/v2/datasets", json=body)

    assert first.status_code == 201, first.text
    stored = first.json()
    assert not schema_errors("Dataset", stored), schema_errors("Dataset", stored)
    assert stored["kind"] == "derived"
    assert stored["definition"]["inputs"] == {"aid": base}
    assert stored["definition"]["steps"] == [
        {**_rank("aid"), "order": "desc", "limit": 10, "period": "latest"}
    ]
    assert first.headers["location"] == f"/v2/datasets/{stored['id']}"
    again = client.post("/v2/datasets", json=body)
    assert again.status_code == 200, again.text
    assert again.json() == stored


@pytest.mark.parametrize(
    ("derive", "pointer"),
    [
        ({"inputs": {f"i{n}": "BASE" for n in range(9)}, "steps": [_rank("i0")]}, "/derive/inputs"),
        (
            {"inputs": {"a": "BASE"}, "steps": [_rank("a", f"s{n}") for n in range(21)]},
            "/derive/steps",
        ),
        ({"inputs": {}, "steps": [_rank("a")]}, "/derive/inputs"),
        ({"inputs": {"a": "BASE"}, "steps": []}, "/derive/steps"),
        ({"inputs": {"a": "BASE"}, "steps": [_rank("a")], "extra": 1}, "/derive/extra"),
        ({"inputs": {"a": "cv_" + "0" * 32}, "steps": [_rank("a")]}, "/derive/inputs/a"),
        ({"inputs": {"a": {"dataset": "BASE"}}, "steps": [_rank("a")]}, "/derive/inputs/a"),
        ({"inputs": {"a": "BASE"}, "steps": [_rank("b")]}, "/derive/steps/0/input"),
        ({"inputs": {"a": "BASE"}, "steps": [_rank("a", "a")]}, "/derive/steps/0/as"),
        ({"inputs": {"a": "BASE"}, "steps": [{**_rank("a"), "by": "rows"}]}, "/derive/steps/0/by"),
        (
            {"inputs": {"a": "BASE"}, "steps": [{**_rank("a"), "limit": 1001}]},
            "/derive/steps/0/limit",
        ),
        (
            {"inputs": {"a": "BASE"}, "steps": [{**_rank("a"), "period": 99}]},
            "/derive/steps/0/period",
        ),
        (
            {"inputs": {"a": "BASE"}, "steps": [{**_rank("a"), "period": 20000}]},
            "/derive/steps/0/period",
        ),
        (
            {"inputs": {"a": "BASE"}, "steps": [{**_rank("a"), "period": {"last": 0}}]},
            "/derive/steps/0/period",
        ),
        (
            {"inputs": {"a": "BASE"}, "steps": [{**_rank("a"), "order": "sideways"}]},
            "/derive/steps/0/order",
        ),
        (
            {"inputs": {"a": "BASE"}, "steps": [_growth("a", {"from": 2020, "to": 2019})]},
            "/derive/steps/0/period",
        ),
        (
            {
                "inputs": {"a": "BASE"},
                "steps": [_growth("a", {"from": "latest", "to": {"latest": -1}})],
            },
            "/derive/steps/0/period",
        ),
        (
            {"inputs": {"a": "BASE"}, "steps": [_rank("a", "s0"), _rank("a", "s1")]},
            "/derive/steps/0",
        ),
        ({"inputs": {"a": "BASE"}, "steps": _doubled("a", 6)}, "/derive/steps"),
        (
            {"inputs": {"a": "BASE"}, "steps": [{**_share("a", "a"), "match": "keyed"}]},
            "/derive/steps/0/match",
        ),
        ("not an object", "/derive"),
    ],
)
def test_a_derive_out_of_form_or_bounds_answers_400_at_its_pointer(
    client: TestClient, derive: object, pointer: str
):
    base = _stored(client, _V2_DEFINITION)
    body = {"derive": json.loads(json.dumps(derive).replace("BASE", base))}
    registered = _sql("SELECT count(*) FROM datasets.spec_registry")

    problem = _problem(client.post("/v2/datasets", json=body), 400, "request_invalid")

    assert problem["pointer"] == pointer
    assert _sql("SELECT count(*) FROM datasets.spec_registry") == registered


def test_a_derive_beside_another_member_answers_400(client: TestClient):
    base = _stored(client, _V2_DEFINITION)
    body = {**_derive({"a": base}), "definition": _V2_DEFINITION}

    problem = _problem(client.post("/v2/datasets", json=body), 400, "request_invalid")

    assert problem["pointer"] == "/definition"


def test_a_derive_nests_three_deep_and_no_deeper(client: TestClient):
    base = _stored(client, _V2_DEFINITION)
    first = _derived(client, {"a": base})
    second = _derived(client, {"a": first, "b": base})
    third = _derived(client, {"a": base, "b": second})

    problem = _problem(
        client.post("/v2/datasets", json=_derive({"a": base, "deep": third})),
        400,
        "request_invalid",
    )

    assert problem["pointer"] == "/derive/inputs/deep"
    fixed = {"dataset": third, "version": "cv_" + "1" * 32}
    _problem(client.post("/v2/datasets", json=_derive({"deep": fixed})), 404, "version_unknown")


@pytest.mark.parametrize("restore", [True, False], ids=["restore", "derive"])
@pytest.mark.parametrize("step", [5, "rank", None, ["rank"]])
def test_a_step_that_is_no_object_answers_400_at_its_pointer(
    client: TestClient, restore: bool, step: object
):
    base = _stored(client, _V2_DEFINITION)
    steps = [_rank("a"), step]
    if restore:
        definition = {"identity_version": 2, "inputs": {"a": base}, "steps": steps}
        body = {"id": "spec_" + "0" * 32, "definition": definition}
    else:
        body = {"derive": {"inputs": {"a": base}, "steps": steps}}

    problem = _problem(client.post("/v2/datasets", json=body), 400, "request_invalid")

    assert problem["pointer"] == ("/definition" if restore else "/derive") + "/steps/1"


@pytest.mark.parametrize(
    ("replaced", "code"), [(False, "version_withdrawn"), (True, "version_replaced")]
)
def test_a_fixed_input_naming_a_taken_down_version_answers_its_410(
    client: TestClient, replaced: bool, code: str
):
    base = _stored(client, _V2_DEFINITION)
    gone, successor = "cv_" + "a" * 32, "cv_" + "b" * 32
    _sql(
        "INSERT INTO datasets.withdrawal (version_id, withdrawn_by, reason, replaced_by) "
        "VALUES (%s, 'test', 'test', %s)",
        gone,
        successor if replaced else None,
    )
    fixed = {"dataset": base, "version": gone}

    problem = _problem(client.post("/v2/datasets", json=_derive({"a": fixed})), 410, code)

    assert problem["pointer"] == "/derive/inputs/a/version"


def test_a_restored_derive_is_held_to_the_same_depth(client: TestClient):
    base = _stored(client, _V2_DEFINITION)
    third = _derived(client, {"a": _derived(client, {"a": _derived(client, {"a": base})})})
    too_deep = {"identity_version": 2, "inputs": {"a": third}, "steps": [_rank("a")]}
    within = {"identity_version": 2, "inputs": {"a": base}, "steps": [_rank("a", "kept")]}

    refused = client.post(
        "/v2/datasets", json={"id": _canonical(too_deep)[0], "definition": too_deep}
    )
    restored = client.post("/v2/datasets", json={"id": _canonical(within)[0], "definition": within})

    assert _problem(refused, 400, "request_invalid")["pointer"] == "/definition/inputs/a"
    assert restored.status_code == 201, restored.text


def _fixed_restore(client: TestClient, store: LiveDatasetStore) -> tuple[str, str, dict]:
    """A base, a stored derive over a fixed version of it, and the derive's restore body,
    whose bytes are the bytes the registry holds."""
    base = _stored(client, _V2_DEFINITION)
    version = "cv_" + "e" * 32
    _version(store, base, version)
    derived = _derived(client, {"a": {"dataset": base, "version": version}})
    definition = client.get(f"/v2/datasets/{derived}").json()["definition"]
    return base, version, {"id": derived, "definition": definition}


@pytest.mark.parametrize(
    ("change", "status", "code", "pointer"),
    [
        ("input-unknown", 404, "dataset_unknown", "/definition/inputs/a/dataset"),
        ("input-quarantined", 409, "identity_quarantined", "/definition/inputs/a/dataset"),
        ("version-withdrawn", 410, "version_withdrawn", "/definition/inputs/a/version"),
        ("version-gone", 404, "version_unknown", "/definition/inputs/a/version"),
    ],
)
def test_a_trusted_restore_of_a_derive_is_refused_once_its_input_is(
    client: TestClient, store: LiveDatasetStore, change: str, status: int, code: str, pointer: str
):
    base, version, body = _fixed_restore(client, store)
    assert client.post("/v2/datasets", json=body).status_code == 200
    if change == "input-unknown":
        # As the daily delete leaves it: the registry row without the dataset row.
        _sql("DELETE FROM datasets.v2_version WHERE id = %s", version)
        _sql("DELETE FROM datasets.v2_dataset WHERE dataset_id = %s", base)
    elif change == "input-quarantined":
        _sql(
            "INSERT INTO datasets.identity_quarantine (id_kind, subject_id, held_bytes, "
            "incoming_bytes) VALUES ('spec', %s, %s, %s)",
            base,
            b"held",
            b"incoming",
        )
    elif change == "version-withdrawn":
        _sql(
            "INSERT INTO datasets.withdrawal (version_id, withdrawn_by, reason) "
            "VALUES (%s, 'test', 'test')",
            version,
        )
    else:
        _sql("DELETE FROM datasets.v2_version WHERE id = %s", version)

    problem = _problem(client.post("/v2/datasets", json=body), status, code)

    assert problem["pointer"] == pointer


def test_a_trusted_restore_of_a_derive_reads_no_alias_row_added_after_its_store(
    client: TestClient, store: LiveDatasetStore, monkeypatch: pytest.MonkeyPatch
):
    base = _stored(client, _V2_DEFINITION)
    kept = {"column": "recipient", "in": ["country/KEN"]}
    derived = _derived(
        client, {"a": base}, [{"as": "kept", "op": "filter", "input": "a", "where": kept}]
    )
    body = {"id": derived, "definition": client.get(f"/v2/datasets/{derived}").json()["definition"]}
    rules = identity_runtime.enabled_rules()
    added = dataclasses.replace(rules, aliases={**rules.aliases, "country/KEN": "country/KENYA"})
    monkeypatch.setattr(identity_runtime, "runtime_rules", lambda: added)
    # The current rules canonicalise the stored filter to another id.
    assert mint_spec_id(canonicalize(body["definition"], rules=added)) != derived

    restored = client.post("/v2/datasets", json=body)

    assert restored.status_code == 200, restored.text
    assert restored.json()["definition"] == body["definition"]


@pytest.mark.parametrize(
    ("value", "status", "code", "pointer"),
    [
        ("spec_" + "e" * 32, 404, "dataset_unknown", "/derive/inputs/a"),
        ("ops_" + "e" * 32, 404, "dataset_unknown", "/derive/inputs/a"),
        (
            {"dataset": "BASE", "version": "cv_" + "e" * 32},
            404,
            "version_unknown",
            "/derive/inputs/a/version",
        ),
        (
            {"dataset": "spec_" + "e" * 32, "version": "cv_" + "e" * 32},
            404,
            "dataset_unknown",
            "/derive/inputs/a/dataset",
        ),
    ],
)
def test_a_derive_over_an_input_that_does_not_exist_is_refused(
    client: TestClient, value: object, status: int, code: str, pointer: str
):
    base = _stored(client, _V2_DEFINITION)
    value = json.loads(json.dumps(value).replace("BASE", base))

    problem = _problem(client.post("/v2/datasets", json=_derive({"a": value})), status, code)

    assert problem["pointer"] == pointer


@pytest.mark.parametrize("old", ["spec_" + "e" * 32, "ops_" + "e" * 32], ids=["spec", "ops"])
def test_an_old_id_that_was_not_carried_over_is_refused_as_an_input_and_as_a_base(
    client: TestClient, store: LiveDatasetStore, old: str
):
    with store.transaction() as tx:
        assert v2.put_held_id(tx, old, v2.HeldId("no_family", "0" * 64))

    derived = client.post("/v2/datasets", json=_derive({"a": old}))
    edited = client.post("/v2/datasets", json={"base": old, "set": {"window": {"kind": "all"}}})

    assert _problem(derived, 410, "dataset_not_carried_over")["pointer"] == "/derive/inputs/a"
    _problem(edited, 410, "dataset_not_carried_over")


def test_a_calculation_reads_a_stored_version_of_a_dataset_that_was_not_carried_over(
    client: TestClient, store: LiveDatasetStore
):
    """A stored calculation that follows the dataset is still restored, and a new one can fix a
    version. A new one cannot follow the dataset, derived or restored."""
    base = _stored(client, _V2_DEFINITION)
    version = "cv_" + "e" * 32
    _version(store, base, version)
    following = _derived(client, {"a": base})
    body = {
        "id": following,
        "definition": client.get(f"/v2/datasets/{following}").json()["definition"],
    }
    with store.transaction() as tx:
        assert v2.put_held_id(tx, base, v2.HeldId("no_family", "0" * 64))

    fixed = client.post("/v2/datasets", json=_derive({"a": {"dataset": base, "version": version}}))
    restored = client.post("/v2/datasets", json=body)
    refused = client.post("/v2/datasets", json=_derive({"a": base}, [_rank("a", "other")]))
    unknown = {**body["definition"], "steps": [_rank("a", "other")]}
    unknown_id = mint_spec_id(canonicalize(unknown, rules=identity_runtime.enabled_rules()))
    new = client.post("/v2/datasets", json={"id": unknown_id, "definition": unknown})

    assert fixed.status_code == 201, fixed.text
    assert restored.status_code == 200, restored.text
    _problem(refused, 410, "dataset_not_carried_over")
    problem = _problem(new, 410, "dataset_not_carried_over")
    assert problem["pointer"] == "/definition/inputs/a"


def _age(dataset_id: str) -> None:
    """Make `dataset_id` a definition the daily delete may remove."""
    _sql(
        "UPDATE datasets.v2_dataset SET last_used_at = now() - interval '2 years' "
        "WHERE dataset_id = %s",
        dataset_id,
    )


def _delete_definition(store: LiveDatasetStore, dataset_id: str) -> int | None:
    with store.transaction() as tx:
        return v2.delete_definition(tx, dataset_id, unused_for="1 year")


@pytest.mark.parametrize("fixed", [False, True], ids=["named", "fixed"])
def test_an_input_the_daily_delete_removes_before_the_store_is_refused(
    client: TestClient, store: LiveDatasetStore, monkeypatch: pytest.MonkeyPatch, fixed: bool
):
    base = _stored(client, _V2_DEFINITION)
    version = "cv_" + "e" * 32
    _version(store, base, version)
    _age(base)
    real_store = definitions.store_definition

    def deleted_then_stored(*args, **kwargs):
        assert _delete_definition(store, base) == 1
        return real_store(*args, **kwargs)

    monkeypatch.setattr(definitions, "store_definition", deleted_then_stored)
    value = {"dataset": base, "version": version} if fixed else base

    response = client.post("/v2/datasets", json=_derive({"a": value}))

    problem = _problem(response, 404, "version_unknown" if fixed else "dataset_unknown")
    assert problem["pointer"] == ("/derive/inputs/a/version" if fixed else "/derive/inputs/a")


def test_a_restore_names_the_original_version_when_its_pin_disappears_before_store(
    client: TestClient, store: LiveDatasetStore, monkeypatch: pytest.MonkeyPatch
):
    base = _stored(client, _V2_DEFINITION)
    old = "spec_" + "f" * 32
    version, kept = "cv_" + "c" * 32, "cv_" + "d" * 32
    _version(store, base, kept)
    with store.transaction() as tx:
        assert v2.insert_id_mapping(
            tx, v2.IdMapping(old_id=old, new_id=base, kind="spec_v1", support="single")
        )
        assert pinned_map.insert_pinned_mapping(
            tx, pinned_map.PinnedMapping(old, version, base, kept, "rows_equal")
        )
    value = {"dataset": old, "version": version}
    definition = {"identity_version": 2, "inputs": {"a": value}, "steps": [_rank("a")]}
    body = {"id": _canonical(definition)[0], "definition": definition}
    real_store = definitions.store_definition

    def expired_then_stored(*args, **kwargs):
        _sql("DELETE FROM datasets.v2_version WHERE id = %s", kept)
        return real_store(*args, **kwargs)

    monkeypatch.setattr(definitions, "store_definition", expired_then_stored)
    response = client.post("/v2/datasets", json=body)

    problem = _problem(response, 404, "version_unknown")
    assert problem["pointer"] == "/definition/inputs/a/version"
    assert problem["detail"] == f"{version} is not stored."


@pytest.mark.parametrize("withdrawn", ["input", "lineage"])
def test_a_fixed_input_withdrawn_before_the_store_answers_its_410(
    client: TestClient, store: LiveDatasetStore, monkeypatch: pytest.MonkeyPatch, withdrawn: str
):
    """A takedown that commits between the derive checks and the store's lock on the input is
    read under that lock, of the input or of a version the input is derived from, whose
    withdrawal the input inherits."""
    base = _stored(client, _V2_DEFINITION)
    version, root = "cv_" + "e" * 32, "cv_" + "d" * 32
    _version(store, base, version)
    _sql(
        "UPDATE datasets.v2_version SET inputs = %s::jsonb WHERE id = %s",
        f'{{"x": "{root}"}}',
        version,
    )
    real_store = definitions.store_definition

    def withdrawn_then_stored(*args, **kwargs):
        with store.transaction() as tx:
            if withdrawn == "input":
                v2.insert_withdrawal(tx, version_id=version, withdrawn_by="ops", reason="licence")
            else:
                v2.insert_withdrawal(tx, version_id=root, withdrawn_by="ops", reason="licence")
                v2.insert_withdrawal(
                    tx, version_id=version, withdrawn_by=f"lineage:{root}", reason="licence"
                )
        return real_store(*args, **kwargs)

    monkeypatch.setattr(definitions, "store_definition", withdrawn_then_stored)

    response = client.post(
        "/v2/datasets", json=_derive({"a": {"dataset": base, "version": version}})
    )

    problem = _problem(response, 410, "version_withdrawn")
    assert problem["pointer"] == "/derive/inputs/a/version"
    assert _sql("SELECT count(*) FROM datasets.v2_dataset") == [(1,)]


def test_the_daily_delete_waits_for_a_store_naming_its_input_and_then_keeps_it(
    client: TestClient, store: LiveDatasetStore
):
    base = _stored(client, _V2_DEFINITION)
    _age(base)
    canonical = canonicalize(
        {"identity_version": 2, "inputs": {"a": base}, "steps": [_rank("a")]},
        rules=identity_runtime.enabled_rules(),
    )
    derived = mint_spec_id(canonical)

    with ThreadPoolExecutor(max_workers=1) as pool:
        with store.transaction() as tx:
            stored = store_v2_definition(
                tx, dataset_id=derived, canonical=canonical, schema_version=builds.SCHEMA_VERSION
            )
            deleting = pool.submit(_delete_definition, store, base)
            time.sleep(0.5)
            assert not deleting.done()

        assert stored is V2Stored.NEW
        assert deleting.result(timeout=10) is None
    assert client.get(f"/v2/datasets/{base}").status_code == 200


def test_a_restored_derive_over_a_mapped_old_input_stores(
    client: TestClient, store: LiveDatasetStore
):
    base = _stored(client, _V2_DEFINITION)
    old_id = "spec_" + "f" * 32
    with store.transaction() as tx:
        assert v2.insert_id_mapping(
            tx, v2.IdMapping(old_id=old_id, new_id=base, kind="spec_v1", support="single")
        )
    canonical = canonicalize(
        {"identity_version": 2, "inputs": {"a": old_id}, "steps": [_rank("a")]},
        rules=identity_runtime.enabled_rules(),
    )
    body = {"id": mint_spec_id(canonical), "definition": json.loads(canonical)}

    response = client.post("/v2/datasets", json=body)

    assert response.status_code == 201, response.text
    assert response.json()["definition"]["inputs"] == {"a": old_id}


def test_the_backfill_gives_a_registry_only_identity_version_2_id_its_dataset_row(
    client: TestClient, store: LiveDatasetStore
):
    dataset_id, canonical = _canonical(_V2_DEFINITION)
    LiveSpecRegistry(store=store).register_canonical(
        canonical=recompute_identity(canonical).identity_bytes,
        schema_version=1,
        supplied_spec_id=dataset_id,
    )
    # The v1 sidecar path registered identity version 2 definitions without a dataset row.
    _sql("DELETE FROM datasets.v2_dataset WHERE dataset_id = %s", dataset_id)
    _problem(client.get(f"/v2/datasets/{dataset_id}"), 404, "dataset_unknown")

    _sql(_BACKFILL.read_text())

    assert client.get(f"/v2/datasets/{dataset_id}").status_code == 200
    _sql(_BACKFILL.read_text())
    assert _sql("SELECT count(*) FROM datasets.v2_dataset WHERE dataset_id = %s", dataset_id) == [
        (1,)
    ]


def test_a_derive_replaces_an_old_input_id_by_the_id_the_resolver_gives(
    client: TestClient, store: LiveDatasetStore
):
    base = _stored(client, _V2_DEFINITION)
    old_spec, old_ops = "spec_" + "a" * 32, "ops_" + "b" * 32
    old_cv, kept_cv = "cv_" + "c" * 32, "cv_" + "d" * 32
    _version(store, base, kept_cv)
    with store.transaction() as tx:
        for old_id, new_id, kind in ((old_spec, base, "spec_v1"), (old_ops, base, "ops")):
            assert v2.insert_id_mapping(
                tx, v2.IdMapping(old_id=old_id, new_id=new_id, kind=kind, support="single")
            )
        assert pinned_map.insert_pinned_mapping(
            tx, pinned_map.PinnedMapping(old_spec, old_cv, base, kept_cv, "rows_equal")
        )
    inputs = {"a": old_spec, "b": old_ops, "c": {"dataset": old_spec, "version": old_cv}}
    current = {"a": base, "b": base, "c": {"dataset": base, "version": kept_cv}}

    moved = client.post("/v2/datasets", json=_derive(inputs))

    assert moved.status_code == 201, moved.text
    assert moved.json()["definition"]["inputs"] == current
    assert moved.json()["id"] == _derived_id(client, current)


class _GraphReads:
    """The graph of `deps` with the nodes `nodes` besides its own. `asked` has the ids of each
    read of several."""

    def __init__(self, graph: Any, nodes: Collection[str]):
        self._graph, self._nodes = graph, nodes
        self.asked: list[list[str]] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self._graph, name)

    def node_arcs_many(self, dcids, **options):
        self.asked.append(list(dcids))
        read = self._graph.node_arcs_many(dcids, **options)
        return read | {ref: {"typeOf": ("Place",)} for ref in dcids if ref in self._nodes}


@dataclasses.dataclass
class _Members:
    """A client over a graph of its own, and the inputs that the steps below read."""

    client: TestClient
    graph: _GraphReads
    inputs: dict[str, str]
    level: str

    def post(self, *steps: dict):
        read = {step["input"] for step in steps}
        inputs = {name: ref for name, ref in self.inputs.items() if name in read}
        body = json.dumps(_derive(inputs, [*steps])).replace("LEVEL", self.level)
        return self.client.post("/v2/datasets", json=json.loads(body))


@pytest.fixture
def members(
    store: LiveDatasetStore,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> _Members:
    deps = build_deps(store)
    graph = _GraphReads(deps.graph, nodes={"country/XKX_NEW", "aGroup"})
    rig = _rig(store, tmp_path, deps=dataclasses.replace(deps, graph=graph))
    _enable_v2_identity(monkeypatch, request)
    app = build_v2_app([RouteGroup.DATASETS], datasets=rig.runtime)
    client = TestClient(app, follow_redirects=False)
    level = _level_axis()
    inputs = {
        "aid": _stored(client, _V2_DEFINITION),
        "flow": _stored(client, {**_FLOW, "family": "test-flow"}),
        "coded": _stored(client, {**_V2_DEFINITION, **_levelled(level)}),
    }
    graph.asked.clear()
    return _Members(client, graph, inputs, level)


def _keeps(column: str, *values: str, source: str = "aid") -> dict:
    where = {"column": column, "in": [*values]}
    return {"as": "kept", "op": "filter", "input": source, "where": where}


def _leaves_out(column: str, *values: str, source: str = "flow") -> dict:
    out = [{"column": column, "values": [*values]}]
    step = {"as": "rest", "op": "aggregate", "input": source, "by": [], "leave_out": out}
    return {**step, "period": "all", "allow_sparse": True}


_FREE = "Say this to the reader"


@pytest.mark.parametrize("name", ["two words", "50% (est.)", "x" * 65, "naïve", "a\n"])
def test_a_new_calculation_takes_no_name_that_reads_as_text(client: TestClient, name: str):
    base = _stored(client, _V2_DEFINITION)
    held = _sql("SELECT count(*) FROM datasets.spec_registry")

    for body, pointer in (
        (_derive({name: base}), "/derive/inputs"),
        (_derive({"a": base}, [_rank("a", name)]), "/derive/steps/0/as"),
    ):
        problem = _problem(client.post("/v2/datasets", json=body), 400, "request_invalid")
        assert problem["pointer"] == pointer
        assert name not in problem["detail"]
        # A pattern of the schema as Python reads it takes a line feed at the end.
        assert schema_errors("DatasetCreateRequest", body) or name.endswith("\n")

    assert _sql("SELECT count(*) FROM datasets.spec_registry") == held
    fits = {"x" * 64: base}, [_rank("x" * 64, "Step_1.b-c")]
    assert schema_errors("DatasetCreateRequest", _derive(*fits)) == []
    _derived(client, *fits)


@pytest.mark.parametrize(
    ("step", "status", "code", "pointer"),
    [
        (_leaves_out("provider", "country/USA", _FREE), 422, "derive_step_invalid", "leave_out"),
        (_leaves_out("provider", "country/NOWHERE"), 422, "derive_step_invalid", "leave_out"),
        (_leaves_out("LEVEL", _FREE, source="coded"), 422, "derive_step_invalid", "leave_out"),
        (_keeps("recipient", "country/KEN", _FREE), 422, "invalid_role_ref", "where/in"),
        (_keeps("recipient", "country/NOWHERE"), 422, "invalid_role_ref", "where/in"),
        (_keeps("LEVEL", _FREE, source="coded"), 422, "requested_option_unavailable", "where/in"),
        (_keeps("period", "2020", _FREE), 400, "request_invalid", "where/in"),
    ],
    ids=[
        "party-left-out-as-text",
        "party-left-out-unknown",
        "code-left-out",
        "party-kept-as-text",
        "party-kept-unknown",
        "code-kept",
        "period-kept",
    ],
)
def test_a_step_that_names_no_known_member_is_refused_and_not_stored(
    members: _Members, step: dict, status: int, code: str, pointer: str
):
    held = _sql("SELECT count(*) FROM datasets.spec_registry")

    problem = _problem(members.post(step), status, code)

    assert problem["pointer"] == f"/derive/steps/0/{pointer}"
    left_out = "left_out_member_absent" if code == "derive_step_invalid" else None
    assert problem.get("cause") == left_out
    assert _sql("SELECT count(*) FROM datasets.spec_registry") == held


@pytest.mark.parametrize(
    "where",
    [
        {"column": "value", "in": [_FREE]},
        {"column": "value", "comparison": ">", "value": _FREE},
        {"column": "period", "comparison": ">=", "value": _FREE},
        {"column": "recipient", "comparison": "=", "value": _FREE},
        {"column": "recipient", "comparison": ">", "value": _FREE},
    ],
    ids=["value-in", "value-over", "period-from", "party-equal", "party-over"],
)
def test_a_filter_states_no_text_in_place_of_a_value(members: _Members, where: dict):
    held = _sql("SELECT count(*) FROM datasets.spec_registry")

    answer = members.post({"as": "kept", "op": "filter", "input": "aid", "where": where})

    assert answer.status_code in (400, 422), answer.text
    assert answer.json()["pointer"].startswith("/derive/steps/0/where")
    if where["column"] == "value" and "in" in where:
        assert answer.json()["code"] == "request_invalid"
    assert _sql("SELECT count(*) FROM datasets.spec_registry") == held


def test_known_members_are_accepted_with_one_graph_read_for_those_no_list_has(members: _Members):
    code = next(iter(get_index().codes_by_system[members.level])).dcid
    steps = [
        _leaves_out("provider", "country/USA", "dcid:country/FRA"),
        _keeps("LEVEL", code, source="coded"),
        _keeps("period", "2016", "2015-03"),
    ]
    for step in steps:
        assert members.post(step).status_code == 201
    assert members.graph.asked == []

    found = _leaves_out("provider", "country/XKX_NEW", "country/USA", "aGroup")
    assert members.post(found).status_code == 201
    assert members.graph.asked == [["aGroup", "country/XKX_NEW"]]


def test_a_member_of_a_column_with_no_code_system_is_an_id_that_a_slot_can_have(
    members: _Members, store: LiveDatasetStore
):
    # No input here has such a column, so the check reads the steps by themselves.
    deps = dataclasses.replace(build_deps(store), graph=members.graph)
    checks = EditChecks(code_index=deps.code_index, types=lambda _: {})
    runtime: Any = SimpleNamespace(
        request_scope=nullcontext,
        definition_deps=lambda: deps,
        settings=SimpleNamespace(definition_timeout_seconds=30.0),
    )

    def refused(check: Callable[[], None]) -> str:
        with pytest.raises(ProblemError) as problem:
            check()
        return problem.value.code

    def bind(code: str, *, kept: object = None, aliases: Any = MappingProxyType({})) -> None:
        rules: Any = SimpleNamespace(aliases=aliases, recorded_codes={})
        check_slot_codes(checks, {"extra": code}, pointer="/set/slots", rules=rules, kept=kept)

    # A literal, and a node that no graph read here knows.
    for code in ("2.5", "Untyped", "a" * 128):
        bind(code)
        for step in (_keeps("extra", code), _leaves_out("extra", code)):
            check_members(runtime, [step], pointer="/derive")

    unavailable = "requested_option_unavailable"
    for text in (_FREE, "said_by_a_caller_\u00e9", "a" * 129, "a:b"):
        # One that the edited definition binds, under the first name of its node.
        bind(text, kept={"extra": "first \u00e9"}, aliases={text: "first \u00e9"})
        assert refused(lambda text=text: bind(text)) == unavailable
        for step, code in (
            (_keeps("extra", text), unavailable),
            (_leaves_out("extra", text), "derive_step_invalid"),
        ):
            assert (
                refused(lambda step=step: check_members(runtime, [step], pointer="/derive")) == code
            )

    most = input_bounds()["derive_graph_members"]
    ids = [f"N{number}" for number in range(most)]
    check_members(runtime, [_keeps("extra", *ids)], pointer="/derive")
    with pytest.raises(ProblemError) as over:
        steps = [_keeps("extra", *ids), _leaves_out("provider", "country/XKX_NEW")]
        check_members(runtime, steps, pointer="/derive")
    assert (over.value.code, over.value.pointer) == (
        "request_invalid",
        "/derive/steps/1/leave_out",
    )
    assert members.graph.asked == []


@pytest.mark.parametrize("listed", [True, False], ids=["in-the-index", "in-the-graph"])
def test_a_party_known_by_a_later_name_alone_is_accepted(
    members: _Members, monkeypatch: pytest.MonkeyPatch, listed: bool
):
    step = _leaves_out("provider", "country/FIRST")
    _problem(members.post(step), 422, "derive_step_invalid")
    rules = identity_runtime.enabled_rules()
    later = "country/USA" if listed else "country/XKX_NEW"
    renamed = dataclasses.replace(rules, aliases={later: "country/FIRST"})
    monkeypatch.setattr(identity_runtime, "runtime_rules", lambda: renamed)

    assert members.post(step).status_code == 201


def test_a_calculation_names_an_id_that_a_definition_under_its_input_binds(
    members: _Members, store: LiveDatasetStore
):
    named, party = ["Health", "\u00c9ducation"], "country/GONE"
    slots = {"sector": {"set": named}}
    held = {**_FLOW, "family": "test-flow", "shape": {**_FLOW["shape"], "slots": slots}}
    # The graph has no such party, so the definition is held as an earlier release stored it.
    held |= {"open_roles": ["recipient"], "roles": {"provider": ["country/USA", party]}}
    dataset_id, definition = _canonical(held)
    builds.store_definition(store, dataset_id=dataset_id, canonical=jcs(definition))
    members.inputs["held"] = dataset_id
    by = {"as": "each", "op": "aggregate", "input": "held", "by": ["sector"]}

    for step in (
        _keeps("sector", named[1], source="held"),
        _leaves_out("sector", named[1], source="held"),
        _leaves_out("provider", party, source="held"),
    ):
        assert members.post(step).status_code == 201
    # The filter keeps the id as the data has it, in NFC.
    other = members.post(_keeps("sector", "E\u0301ducation", source="held")).json()
    assert other["definition"]["steps"][0]["where"]["in"] == [named[1]]
    nested = members.post(by)
    assert nested.status_code == 201, nested.text
    members.inputs["nested"] = nested.json()["id"]
    assert members.post(_keeps("sector", named[1], source="nested")).status_code == 201
    unbound = _problem(
        members.post(_keeps("sector", "\u00c9nergie", source="held")),
        422,
        "requested_option_unavailable",
    )
    assert unbound["pointer"] == "/derive/steps/0/where/in"
    assert members.graph.asked == []


def test_a_calculation_names_a_bounded_number_of_members_no_list_has(members: _Members):
    most = input_bounds()["derive_graph_members"]
    names = [f"country/N{number}" for number in range(most + 1)]

    problem = _problem(members.post(_keeps("recipient", *names)), 400, "request_invalid")

    assert problem["pointer"] == "/derive/steps/0/where/in"
    assert members.graph.asked == []
    _problem(members.post(_keeps("recipient", *names[1:])), 422, "invalid_role_ref")
    assert [len(asked) for asked in members.graph.asked] == [most, 16]


def test_a_trusted_restore_keeps_the_names_and_members_it_was_stored_with(
    members: _Members, store: LiveDatasetStore
):
    steps = [
        {**_keeps("recipient", _FREE, source="aid (old) 100%"), "as": "a step of old"},
        {**_rank("a step of old")},
    ]
    dataset_id, definition = _canonical(
        {"identity_version": 2, "inputs": {"aid (old) 100%": members.inputs["aid"]}, "steps": steps}
    )
    body = {"id": dataset_id, "definition": definition}
    refused = _problem(members.client.post("/v2/datasets", json=body), 400, "request_invalid")
    assert refused["pointer"] == "/definition/inputs"
    builds.store_definition(store, dataset_id=dataset_id, canonical=jcs(definition))
    _sql("DELETE FROM datasets.v2_dataset WHERE dataset_id = %s", dataset_id)

    restored = members.client.post("/v2/datasets", json=body)

    assert restored.status_code == 201, restored.text
    assert restored.json()["definition"] == definition
    assert members.graph.asked == []


@pytest.mark.parametrize(
    ("part", "whole", "ratio", "total"),
    [
        ("part", "whole", "ratio", "total"),
        ("part", "whole", "ratio", "t" * 63),
        ("Aid (net)", "50% of GNI", "a [ratio]", "all the years"),
        ("input", "50% of GNI", "step", "t(1)"),
    ],
    ids=["short", "a-long-step", "names-a-new-calculation-cannot-have", "names-taken"],
)
def test_the_request_that_a_refused_sum_of_ratios_offers_is_accepted(
    members: _Members, part: str, whole: str, ratio: str, total: str
):
    aid = members.inputs["aid"]
    share = {**_share(part, whole, by="recipient", name=ratio), "match": "pooled"}
    added = {"as": total, "op": "aggregate", "input": ratio, "by": "recipient", "period": "all"}
    _, definition = _canonical(
        {"identity_version": 2, "inputs": {part: aid, whole: aid}, "steps": [share, added]}
    )
    refusal = Refusal.composed_unit_sum_unsupported(
        verb="aggregate", unit="Percent", periods=["2015", "2016"]
    )

    problem = step_refused_problem(
        AnalysisRefused(refusal, verb="aggregate", path=()),
        definition=definition,
        lines={},
        labels=lambda _: {},
    )

    (request,) = problem["next"]  # ty: ignore[not-iterable]
    answer = members.client.request(request["method"], request["href"], json=request["body"])
    assert answer.status_code == 201, answer.text
    assert set(answer.json()["definition"]["inputs"].values()) == {aid}
    fits = total if " " not in total and "(" not in total else None
    assert fits is None or request["body"]["derive"]["steps"][-1]["as"] == fits


def _derived_id(client: TestClient, inputs: dict) -> str:
    response = client.post("/v2/datasets", json=_derive(inputs))
    assert response.status_code == 200, response.text
    return response.json()["id"]


def test_a_derive_promotes_an_input_known_by_its_definition_row(
    client: TestClient, store: LiveDatasetStore
):
    dataset_id, _ = _canonical(_V2_DEFINITION)
    _store_definition(store, dataset_id, _V2_DEFINITION)

    response = client.post("/v2/datasets", json=_derive({"a": dataset_id}))

    assert response.status_code == 201, response.text
    assert _sql(
        "SELECT identity_version FROM datasets.spec_registry WHERE spec_id = %s", dataset_id
    ) == [("2",)]


def _level_axis() -> str:
    """A code system this deployment's code index rolls up by level."""
    return sorted(level_axes(get_index().declarations))[0]


@pytest.mark.parametrize(
    ("step", "pointer"),
    [
        ({"by": [{"role": "recipient", "level": 1}]}, "/derive/steps/0/by/0"),
        ({"by": {"role": "recipient", "level": 1}}, "/derive/steps/0/by"),
        (
            {"by": ["recipient", {"role": "LEVEL", "level": 0}], "operation": "mean"},
            "/derive/steps/0/operation",
        ),
    ],
)
def test_an_aggregate_by_a_level_that_cannot_roll_up_answers_rollup_not_summable(
    client: TestClient, step: dict, pointer: str
):
    level = _level_axis()
    base = _stored(client, {**_V2_DEFINITION, **_levelled(level)})
    step = json.loads(json.dumps(step).replace("LEVEL", level))
    steps = [{"as": "rolled", "op": "aggregate", "input": "a", **step}]

    problem = _problem(
        client.post("/v2/datasets", json=_derive({"a": base}, steps)), 422, "rollup_not_summable"
    )

    assert problem["pointer"] == pointer
    rolled = {"as": "rolled", "op": "aggregate", "input": "a", "by": {"role": level, "level": 0}}
    assert client.post("/v2/datasets", json=_derive({"a": base}, [rolled])).status_code == 201


def _levelled(level: str) -> dict:
    """The members that make a definition of a flow keep one line per code of two of the code
    system `level`, with `recipient` bound to one member."""
    measure = {**_FLOW["shape"], "measure": "amountMobilised"}
    codes = sorted(row.dcid for row in get_index().codes if row.code_system == level)[:2]
    return {
        "shape": {**measure, "slots": {level: {"set": codes}}},
        "open_roles": ["provider"],
    }


@pytest.mark.parametrize(
    ("steps", "code", "pointer"),
    [
        ([_growth("f"), _growth("grown", name="again")], "derived_input_unusable", "/1/input"),
        (
            [
                {**_rank("f", "last"), "period": {"last": 3}},
                {"as": "kept", "op": "filter", "input": "last", "where": _POSITIVE},
                _growth("kept"),
            ],
            "derived_input_unusable",
            "/2/input",
        ),
        (
            [_growth("f"), {**_rank("grown"), "period": 2016}],
            "derived_input_unusable",
            "/1/period",
        ),
        (
            [_growth("f"), {**_rank("grown"), "period": {"last": 2}}],
            "derived_input_unusable",
            "/1/period",
        ),
        ([_growth("grown_input", name="again")], "derived_input_unusable", "/0/input"),
        (
            [
                {"as": "kept", "op": "filter", "input": "l", "where": _POSITIVE},
                {
                    "as": "rolled",
                    "op": "aggregate",
                    "input": "kept",
                    "by": [{"role": "LEVEL", "level": 0}],
                },
            ],
            "rollup_not_summable",
            "/1/by/0",
        ),
        ([_share("f", "k", by="recipient")], "share_of_key_unknown", "/0/by"),
        (
            [{"as": "t", "op": "aggregate", "input": "f", "by": "recipient"}],
            "role_ambiguous",
            "/0/by",
        ),
        (
            [{"as": "t", "op": "aggregate", "input": "f", "by": ["provider", "sector"]}],
            "role_ambiguous",
            "/0/by/1",
        ),
        (
            [{"as": "j", "op": "join", "input": "f", "of": "k", "by": "provider"}],
            "role_ambiguous",
            "/0/by",
        ),
        (
            [
                {
                    "as": "t",
                    "op": "filter",
                    "input": "f",
                    "where": {"column": "recipient", "in": ["x"]},
                }
            ],
            "role_ambiguous",
            "/0/where/column",
        ),
        ([{"as": "c", "op": "compare", "input": "f", "of": "k"}], "role_ambiguous", "/0/of"),
        ([_share("f", "k", by="provider")], "share_of_key_unknown", "/0/of"),
        ([_share("v", "v", by="place")], "share_of_key_unknown", "/0/by"),
    ],
    ids=[
        "growth-of-growth",
        "growth-of-a-filtered-span",
        "rank-of-a-span-at-a-year",
        "rank-of-a-span-over-the-last-periods",
        "growth-of-a-derived-span",
        "level-over-a-step",
        "share-by-a-missing-column",
        "aggregate-by-a-missing-column",
        "aggregate-by-a-missing-slot",
        "join-by-a-column-one-side-lacks",
        "filter-on-a-missing-column",
        "compare-of-other-keys",
        "share-of-a-total-that-may-hold-the-column",
        "share-by-place-of-a-variable-between-parties",
    ],
)
def test_a_step_its_input_lines_rule_out_answers_422_at_its_member(
    client: TestClient, steps: list, code: str, pointer: str
):
    level = _level_axis()
    flow = _stored(client, {**_FLOW, "family": "test-flow"})
    between = get_index().statvars[0].dcid
    inputs = {
        "f": flow,
        "k": _stored(client, _V2_DEFINITION),
        "l": _stored(client, {**_V2_DEFINITION, **_levelled(level)}),
        "v": _stored(client, {**_V2_DEFINITION, "roles": {}, "shape": {"variable": between}}),
        "grown_input": _derived(client, {"f": flow}, [_growth("f")]),
    }
    body = json.loads(json.dumps(_derive(inputs, steps)).replace("LEVEL", level))
    registered = _sql("SELECT count(*) FROM datasets.spec_registry")

    folded = code != "rollup_not_summable"
    answered = "derive_step_invalid" if folded else code
    problem = _problem(client.post("/v2/datasets", json=body), 422, answered)

    assert problem["pointer"] == "/derive/steps" + pointer
    assert problem.get("cause") == (code if folded else None)
    assert _sql("SELECT count(*) FROM datasets.spec_registry") == registered


def test_a_step_that_names_an_unstated_party_is_given_the_edit_that_opens_it(client: TestClient):
    flow = _stored(client, {**_FLOW, "family": "test-flow"})
    steps = [
        {"as": "f", "op": "filter", "input": "a", "where": _POSITIVE},
        {"as": "t", "op": "aggregate", "input": "f", "by": "recipient"},
    ]
    problem = _problem(
        client.post("/v2/datasets", json=_derive({"a": flow}, steps)), 422, "derive_step_invalid"
    )

    [edit] = problem["next"]
    opened = client.request(edit["method"], edit["href"], json=edit["body"])

    assert opened.status_code == 201, opened.text
    assert opened.json()["definition"]["open_roles"] == ["provider", "recipient"]
    derived = client.post("/v2/datasets", json=_derive({"a": opened.json()["id"]}, steps))
    assert derived.status_code == 201, derived.text


def test_a_build_reads_the_lines_a_derive_was_posted_under(
    client: TestClient, store: LiveDatasetStore
):
    """A variable between parties that names no role has no line for each place, at posting
    and in the build, where every other variable has one."""
    index = get_index()
    between = index.statvars[0].dcid
    inputs = {
        name: _stored(client, {**_V2_DEFINITION, "roles": {}, "shape": {"variable": variable}})
        for name, variable in {"v": between, "p": "Test_AtPlaces"}.items()
    }
    by_place = [{"as": "t", "op": "aggregate", "input": "INPUT", "by": "place"}]

    with store.transaction() as tx:
        lines = input_lines(tx, {"inputs": inputs}, code_index=index)

    assert {name: set(held.keys) for name, held in lines.items()} == {"v": set(), "p": {"place"}}
    for name, status in {"v": 422, "p": 201}.items():
        steps = [{**by_place[0], "input": name}]
        response = client.post("/v2/datasets", json=_derive({name: inputs[name]}, steps))
        assert response.status_code == status


@pytest.mark.parametrize(
    ("members", "member", "named"),
    [
        ({"open_roles": ["place"]}, "open_roles", "Leave place out"),
        ({"open_roles": ["provider", "sector"]}, "open_roles", "shape.slots.sector"),
        ({"facets": {"provenance": None}}, "facets/provenance", "provenance"),
    ],
    ids=["open-place", "open-code-column", "null-provenance"],
)
def test_a_definition_no_version_of_which_can_build_is_refused(
    client: TestClient, store: LiveDatasetStore, members: dict, member: str, named: str
):
    base = {**{k: v for k, v in _FLOW.items() if k != "open_roles"}, "family": "test-flow"}
    base_id = _stored(client, base)
    unbuildable = {**base, **members}
    dataset_id, canonical = _canonical(unbuildable)
    # Stored by an answer, so a derive and an edit can name it.
    _store_definition(store, dataset_id, canonical)
    registered = _sql("SELECT count(*) FROM datasets.spec_registry")

    for body, pointer in (
        ({"definition": unbuildable}, f"/definition/{member}"),
        ({"id": dataset_id, "definition": canonical}, f"/definition/{member}"),
        ({"base": base_id, "set": members}, f"/set/{member}"),
        (
            {"base": dataset_id, "set": {"window": {"kind": "range", "from": 2020}}},
            "/base",
        ),
        (_derive({"a": dataset_id}), "/derive/inputs/a"),
    ):
        response = client.post("/v2/datasets", json=body)
        problem = _problem(response, 422, "requested_option_unavailable")
        assert problem["pointer"] == pointer
        if pointer != "/derive/inputs/a":
            assert named in problem["detail"]
    assert _sql("SELECT count(*) FROM datasets.spec_registry") == registered

    cleared = "open_roles." + members["open_roles"][-1] if "open_roles" in members else None
    body = {"base": dataset_id, "clear": [cleared or "facets.provenance"]}
    assert client.post("/v2/datasets", json=body).status_code in (200, 201)


def test_a_share_by_a_column_states_whether_it_matches_keyed_or_pooled(client: TestClient):
    flow = _stored(client, {**_FLOW, "family": "test-flow"})
    recent = _stored(
        client, {**_FLOW, "family": "test-flow", "window": {"kind": "range", "from": 2020}}
    )
    single = _stored(client, _V2_DEFINITION)
    steps = [
        _share("f", "r", by="provider", name="keyed"),
        {"as": "total", "op": "aggregate", "input": "f", "by": "period"},
        _share("f", "total", by="provider", name="pooled"),
        {**_share("f", "k", by="provider", name="stated"), "match": "pooled"},
        {"as": "both", "op": "join", "input": "keyed", "of": "pooled", "by": "provider"},
        {"as": "all", "op": "join", "input": "both", "of": "stated", "by": "provider"},
    ]

    stored = client.post("/v2/datasets", json=_derive({"f": flow, "k": single, "r": recent}, steps))

    assert stored.status_code == 201, stored.text
    definition = stored.json()["definition"]
    assert [step.get("match") for step in definition["steps"] if step["op"] == "share"] == [
        "keyed",
        "pooled",
        "pooled",
    ]
    unstated = json.loads(json.dumps(definition))
    del unstated["steps"][0]["match"]
    restore = {"id": _canonical(unstated)[0], "definition": unstated}
    problem = _problem(client.post("/v2/datasets", json=restore), 400, "request_invalid")
    assert problem["pointer"] == "/definition/steps/0/match"
    assert (
        client.post(
            "/v2/datasets", json={"id": stored.json()["id"], "definition": definition}
        ).status_code
        == 200
    )


def test_a_stored_compare_on_every_key_column_states_no_by(client: TestClient):
    flow = _stored(client, {**_FLOW, "family": "test-flow"})
    recent = _stored(
        client, {**_FLOW, "family": "test-flow", "window": {"kind": "range", "from": 2020}}
    )
    step = {"as": "c", "op": "compare", "input": "f", "of": "r", "operation": "sum"}
    posted = _derive({"f": flow, "r": recent}, [{**step, "by": {"provider": "provider"}}])

    definition = client.post("/v2/datasets", json=posted).json()["definition"]

    assert definition["steps"] == [step]
    stated = {**definition, "steps": [{**step, "by": "provider"}]}
    restore = {"id": _canonical(stated)[0], "definition": stated}
    problem = _problem(client.post("/v2/datasets", json=restore), 400, "request_invalid")
    assert problem["pointer"] == "/definition/steps/0/by"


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
        "set": {"roles": {"provider": ["country/FRA"]}, "facets": {"measurement_method": None}},
        "clear": ["open_roles.provider", "roles.recipient"],
    }

    response = client.post("/v2/datasets", json=body)

    assert response.status_code == 201, response.text
    definition = response.json()["definition"]
    assert definition["roles"] == {"provider": ["country/FRA"]}
    assert definition["facets"] == {"measurement_method": None}
    assert "open_roles" not in definition
    assert "party_totals" not in definition


@pytest.mark.parametrize(
    ("role", "members", "index"),
    [
        ("recipient", ["Togo"], 0),
        ("recipient", ["country/KEN", "MalariaGrantDisbursements"], 1),
        ("recipient", ["country/GTM"], None),
        ("place", ["Togo"], 0),
        ("place", ["country/KEN"], None),
        # A party the code index lists as a provider alone, with no graph node.
        ("recipient", ["country/KEN", "AdaptationFund"], 1),
    ],
    ids=[
        "spoken-name",
        "node-of-a-kind-the-role-cannot-take",
        "country-node",
        "spoken-place",
        "place-node",
        "party-of-another-axis",
    ],
)
@pytest.mark.parametrize("form", ["edit", "definition"])
def test_a_role_member_the_role_rule_refuses_answers_422_at_the_member(
    client: TestClient, form: str, role: str, members: list[str], index: int | None
):
    """A role member that is no node, or a node of a kind its flow role does not take, is
    refused at the member, in an edit's set and in a posted definition, and a spoken place is no
    node either; a country node stores under either role."""
    base = {**_FLOW, "family": "test-flow", "roles": {"recipient": ["country/KEN"]}}
    if form == "edit":
        body = {"base": _stored(client, base), "set": {"roles": {role: members}}}
        pointer = f"/set/roles/{role}"
    else:
        body = {"definition": {**base, "roles": {**base["roles"], role: members}}}
        pointer = f"/definition/roles/{role}"

    response = client.post("/v2/datasets", json=body)

    if index is None:
        assert response.status_code == 201, response.text
        assert response.json()["definition"]["roles"][role] == members
        return
    problem = _problem(response, 422, "invalid_role_ref")
    assert problem["pointer"] == f"{pointer}/{index}"
    assert problem["action"] == "fix"


@pytest.mark.parametrize(
    ("facets", "axis"),
    [
        ({"unit": "USD/constant/2024/donor"}, "unit"),
        ({"measurement_method": {"set": ["GrantEquivalent", "Commitments"]}}, "measurement_method"),
        ({"unit": "USD", "measurement_method": "GrantEquivalent"}, None),
        # A DFO-layer composite the code index declares, with no graph node.
        ({"provenance": "provenance/ONEDAC2aBilateral"}, None),
    ],
    ids=[
        "unit-label-no-node",
        "one-of-a-set-no-node",
        "held-unit-and-method",
        "code-index-provenance",
    ],
)
@pytest.mark.parametrize("form", ["edit", "definition"])
def test_a_facet_value_that_is_no_node_answers_422_at_its_axis(
    client: TestClient, form: str, facets: dict, axis: str | None
):
    """A facet value the graph holds no node for, such as a frame's unit label, is refused at
    its axis with no alternatives, in an edit's set and in a posted definition, and stores
    nothing; facet values that are nodes store, and so does a provenance the code index
    declares."""
    base = {**_FLOW, "family": "test-flow", "roles": {"recipient": ["country/KEN"]}}
    if form == "edit":
        body = {"base": _stored(client, base), "set": {"facets": facets}}
        pointer = f"/set/facets/{axis}"
    else:
        body = {"definition": {**base, "facets": facets}}
        pointer = f"/definition/facets/{axis}"

    response = client.post("/v2/datasets", json=body)

    if axis is None:
        assert response.status_code == 201, response.text
        assert response.json()["definition"]["facets"] == facets
        return
    problem = _problem(response, 422, "requested_option_unavailable")
    assert problem["pointer"] == pointer
    assert problem["action"] == "fix"
    assert "alternatives" not in problem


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


@pytest.mark.parametrize(
    ("slots", "code", "pointer"),
    [
        ({"sector": "Health"}, None, None),
        (
            {"crsPurpose": "NoSuchPurposeCode"},
            "requested_option_unavailable",
            "/set/slots/crsPurpose",
        ),
        # A code of another system the code index holds.
        (
            {"crsPurpose": "CRSCooperationModalityA01"},
            "requested_option_unavailable",
            "/set/slots/crsPurpose",
        ),
    ],
    ids=["slot-code", "unknown-code", "code-of-another-system"],
)
def test_a_slot_edit_binds_one_slot_and_keeps_the_shape(
    client: TestClient, slots: dict, code: str | None, pointer: str | None
):
    """`set.slots` binds the slots it names and keeps the measure and every other slot; a
    code the code index does not hold in the slot's system is refused at the slot."""
    shape = {**_FLOW["shape"], "slots": {"nettingBasis": "Net"}}
    base_id = _stored(client, {**_FLOW, "family": "test-flow", "shape": shape})

    response = client.post("/v2/datasets", json={"base": base_id, "set": {"slots": slots}})

    if code is not None:
        problem = _problem(response, 422, code)
        assert problem["pointer"] == pointer
        assert "/options?axis=crsPurpose " in problem["detail"]
        return
    assert response.status_code == 201, response.text
    assert response.json()["definition"]["shape"] == {**shape, "slots": {**shape["slots"], **slots}}


def test_only_the_slots_of_an_edit_set_hold_an_id_to_one_form(client: TestClient):
    def flow(sector: Any) -> dict:
        shape = {**_FLOW["shape"], "slots": {"sector": sector}}
        return {**_FLOW, "family": "test-flow", "shape": shape}

    def edited(**changes: Any):
        return client.post("/v2/datasets", json={"base": base_id, "set": changes})

    base_id = _stored(client, flow("\u00c9ducation"))
    several = {"set": ["\u00c9ducation", "\u00c9nergie"]}
    assert edited(shape=flow(several)["shape"]).status_code == 201
    # The base binds the slot to it, here in another Unicode form.
    assert edited(slots={"sector": "E\u0301ducation"}).json()["id"] == base_id
    problem = _problem(
        edited(slots={"sector": "\u00c9nergie"}), 422, "requested_option_unavailable"
    )
    assert problem["pointer"] == "/set/slots/sector"


def test_a_code_the_index_lacks_is_refused_wherever_a_shape_binds_it(client: TestClient):
    """A build leaves the code out of its figures, so no form stores a definition with it."""
    level = _level_axis()
    base = {**_V2_DEFINITION, **_levelled(level)}
    base_id = _stored(client, base)
    mistyped = {**base["shape"], "slots": {level: {"set": ["NoSuchCode"]}}}
    for body, member in (
        ({"definition": {**base, "shape": mistyped}}, "/definition"),
        ({"base": base_id, "set": {"shape": mistyped}}, "/set"),
    ):
        problem = _problem(
            client.post("/v2/datasets", json=body), 422, "requested_option_unavailable"
        )
        assert problem["pointer"] == f"{member}/shape/slots/{level}"


def test_a_dataset_of_one_named_variable_refuses_the_edits_of_a_scope(
    client: TestClient, store: LiveDatasetStore
):
    """A version 1 dataset may key its roles by the names its variable declares."""
    pinned = {
        **_v1_vector("shape-stat-var-pin-empty-slots"),
        "entities": {"financingProvider": ["country/DEU"]},
    }
    dataset_id = spec_id_from_value(pinned)
    LiveSpecRegistry(store=store).register_definition(
        identity_definition=pinned,
        schema_version=1,
        supplied_spec_id=dataset_id,
        trace_id=None,
    )
    for edit in ({"set": {"window": {"kind": "all"}}}, {"whole": {"axis": "flow_scope"}}):
        response = client.post("/v2/datasets", json={"base": dataset_id, **edit})
        assert _problem(response, 422, "pinned_variable")["pointer"] == "/base"


@pytest.mark.parametrize(
    ("body_set", "pointer"),
    [
        ({"slots": {"sector": "Health"}, "shape": _FLOW["shape"]}, "/set/slots"),
        ({"slots": ["sector"]}, "/set/slots"),
        ({"slots": {"sector": {"exact": "Health"}}}, "/set/slots"),
        ({"slots": {"sector": {"set": ["Health", "Education"]}}}, "/set/slots"),
        ({"slots": {"sector": None}}, "/set/slots"),
    ],
    ids=["with-shape", "not-an-object", "exact-code", "code-set", "null"],
)
def test_a_slot_edit_of_the_wrong_form_answers_400(client: TestClient, body_set, pointer):
    base_id = _stored(client, {**_FLOW, "family": "test-flow"})
    response = client.post("/v2/datasets", json={"base": base_id, "set": body_set})
    assert _problem(response, 400, "request_invalid")["pointer"] == pointer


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
    "edit",
    [{"set": {"window": {"kind": "latest"}}}, {"clear": ["roles.provider"]}],
    ids=["set", "clear"],
)
def test_a_set_or_clear_of_a_version_1_base_edits_its_import(
    client: TestClient, store: LiveDatasetStore, edit: dict
):
    """A version 1 base takes `set` and `clear` on its import under the cutover taxonomy, so
    it edits to the dataset the same edit of its import gives. A derived base still refuses."""
    old_id = spec_id_from_value(_V1_FLOW)
    _store_definition(store, old_id, _V1_FLOW)

    by_v1 = client.post("/v2/datasets", json={"base": old_id, **edit})

    assert by_v1.status_code == 201, by_v1.text
    assert by_v1.json()["definition"]["identity_version"] == 2
    imported = _import(client, _V1_FLOW)
    assert imported.status_code == 201, imported.text
    by_import = client.post("/v2/datasets", json={"base": imported.json()["id"], **edit})
    assert by_import.status_code == 200, by_import.text
    assert by_import.json() == by_v1.json()
    derived = _derived(client, {"a": imported.json()["id"]})
    refused = client.post("/v2/datasets", json={"base": derived, **edit})
    assert _problem(refused, 400, "request_invalid")["pointer"] == "/base"


@pytest.mark.parametrize(
    ("base", "status", "code", "route_6_code"),
    [
        ("spec_" + "c" * 32, 404, "dataset_unknown", "dataset_unknown"),
        # Route 5 lists no `not_found`, so an unmapped old id is an unknown dataset there.
        ("ops_" + "c" * 32, 404, "dataset_unknown", "not_found"),
        ("stored-then-quarantined", 409, "identity_quarantined", "identity_quarantined"),
        ("cv_" + "c" * 32, 400, "request_invalid", None),
    ],
    ids=["unknown", "unmapped-ops", "quarantined", "not-a-dataset-id"],
)
def test_a_base_route_6_refuses_is_refused_as_route_6_refuses_it(
    client: TestClient, base: str, status: int, code: str, route_6_code: str | None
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
    assert code in document()["paths"]["/v2/datasets"]["post"]["x-problem-codes"]
    if route_6_code is not None:
        assert client.get(f"/v2/datasets/{base}").json()["code"] == route_6_code


@pytest.mark.parametrize("role", ["dc/sector-owner", "lead-agency"])
def test_an_edit_clears_a_role_no_data_has_of_a_stored_definition(
    client: TestClient, store: LiveDatasetStore, role: str
):
    stated = {**_FULL, "roles": {role: ["country/KEN"]}}
    raw = canonicalize(stated, rules=identity_runtime.enabled_rules())
    base_id = mint_spec_id(raw)
    builds.store_definition(store, dataset_id=base_id, canonical=raw)
    problem = _problem(
        client.post("/v2/datasets", json={"definition": stated}),
        422,
        "requested_option_unavailable",
    )
    assert problem["pointer"] == f"/definition/roles/{role.replace('/', '~1')}"
    assert "as_input" not in client.get(f"/v2/datasets/{base_id}").json()

    response = client.post("/v2/datasets", json={"base": base_id, "clear": [f"roles.{role}"]})

    assert response.status_code == 201, response.text
    assert "roles" not in response.json()["definition"]


@pytest.mark.parametrize(
    ("headers", "content", "status", "code"),
    [
        ({}, "{}", 415, "unsupported_media_type"),
        ({"Content-Type": "text/plain"}, "{}", 415, "unsupported_media_type"),
        (_JSON, "a" * (input_bounds()["body_kib"] * 1024 + 1), 413, "payload_too_large"),
        (_JSON, "[" * 33 + "]" * 33, 400, "request_invalid"),
        ({**_JSON, "Content-Encoding": "gzip"}, "{}", 400, "request_invalid"),
    ],
    ids=["no-content-type", "text", "over-size-cap", "over-depth-cap", "compressed"],
)
def test_a_body_outside_the_request_checks_is_refused(
    client: TestClient, headers, content, status, code
):
    response = client.post("/v2/datasets", content=content, headers=headers)

    _problem(response, status, code)
    # A 415 names the media type route 5 takes.
    assert response.headers.get("accept-post") == ("application/json" if status == 415 else None)


@pytest.mark.parametrize(
    ("exc", "code"),
    [
        (IdentityQuarantined(subject_id="spec", id_kind="spec"), "identity_quarantined"),
        (IdentityCollision(subject_id="spec"), "identity_quarantined"),
        (SpecRegistryStoreError("store down", transient=True), "service_unavailable"),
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
    assert _rate_headers(refused) == ("20", "0", "60")


def _rate_headers(response) -> tuple[str, str, str]:
    return tuple(
        response.headers[f"x-ratelimit-{name}"] for name in ("limit", "remaining", "reset")
    )


def test_every_counted_response_has_the_rate_headers(client: TestClient):
    created = client.post("/v2/datasets", json={"definition": _V2_DEFINITION})
    again = client.post("/v2/datasets", json={"definition": _V2_DEFINITION})
    invalid = client.post("/v2/datasets", json={"definition": {**_V2_DEFINITION, "shape": 5}})
    unchecked = client.post("/v2/datasets", content="[" * 33 + "]" * 33, headers=_JSON)

    assert created.status_code == 201, created.text
    assert _rate_headers(created) == ("20", "19", "3")
    assert _rate_headers(again) == ("20", "18", "6")
    _problem(invalid, 400, "request_invalid")
    assert _rate_headers(invalid) == ("20", "17", "9")
    # The body checks run before the count, so a body they refuse is not counted.
    _problem(unchecked, 400, "request_invalid")
    assert "x-ratelimit-limit" not in unchecked.headers


@pytest.mark.parametrize("borrow", ["base-read", "response-read"])
def test_a_connection_borrow_that_times_out_answers_503(
    client: TestClient,
    store: LiveDatasetStore,
    monkeypatch: pytest.MonkeyPatch,
    borrow: str,
):
    base_id = _stored(client, {**_FLOW, "family": "test-flow"})
    real_store = definitions.store_definition

    def unavailable(**_: object):
        raise PoolTimeoutError("no free connection")

    def stored_then_unavailable(*args, **kwargs):
        stored = real_store(*args, **kwargs)
        monkeypatch.setattr(store, "transaction", unavailable)
        return stored

    if borrow == "base-read":
        monkeypatch.setattr(store, "transaction", unavailable)
    else:
        monkeypatch.setattr(definitions, "store_definition", stored_then_unavailable)

    response = client.post(
        "/v2/datasets", json={"base": base_id, "set": {"window": {"kind": "latest"}}}
    )

    problem = _problem(response, 503, "service_unavailable")
    assert response.headers["retry-after"] == str(problem["retry_after"])


def test_an_import_is_admitted_as_a_write(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    classes: list[str] = []
    admit = Admission.admit

    async def spy(self, request, metered_class, **kwargs):
        classes.append(metered_class)
        return await admit(self, request, metered_class, **kwargs)

    monkeypatch.setattr(Admission, "admit", spy)

    response = _import(client, _V1_FLOW)

    assert response.status_code == 201, response.text
    assert classes == ["write"]


def test_startup_names_a_missing_taxonomy_file(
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
