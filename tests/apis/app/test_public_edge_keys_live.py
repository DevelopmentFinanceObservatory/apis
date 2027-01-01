"""The service with a public address (`DFO_PUBLIC_EDGE`) and API keys, composed by `create_app`
over a migrated Postgres clone: what it refuses a stranger, what a key may use, and what its log
keeps."""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import asynccontextmanager
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

import dfo_apis.app as service
import dfo_apis.datasets.doors.surface as datasets
import dfo_apis.presentation.app as presentation
import dfo_apis.v2.limits.spend as spend
import dfo_apis.v2.mount as mount
from dfo_apis.datasets.admission.principals import Principals
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.search.retrieval.units.conversion_catalogue import ConversionCatalogueService
from dfo_apis.v2.api_keys import ApiKeyVerifier, KeyedAccount, key_hash
from dfo_apis.v2.component_accounts import KEY_USAGE
from dfo_apis.v2.limits.ledger import key_count_key
from dfo_data_tools.assembler.testing.fakes import FakeRevisionStore
from dfo_data_tools.platform.generation.fake import FakeGeneration
from search.engine.app import search_surface
from tests.apis.app import test_public_edge as public_edge
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import member_walk_reader
from tests.apis.stores.database.live_database import SERVER_DSN, live_database  # noqa: F401
from tests.apis.v2 import test_versions_live as versions
from tests.apis.v2.answer import recorded_questions
from tests.apis.v2.answer import test_question_privacy as privacy
from tests.apis.v2.answer.recorded_questions import QuestionLLM
from tests.apis.v2.test_api_keys import SECRET, SITE_KEY, Issuer
from tests.apis.v2.test_components_routes import Store
from tests.fixtures import FakeGraph, FakeLLM, make_resolver

pytestmark = [
    pytest.mark.live,
    pytest.mark.usefixtures("live_database"),
    pytest.mark.skipif(not SERVER_DSN, reason="set DFO_DATASET_STORE_LIVE_DSN to run live tests"),
]

composed = public_edge.composed
verify_accounts = public_edge.verify_accounts
store = versions.store
stored_log = privacy.stored_log

_KEY_CAP = 2
_ACCOUNT = KeyedAccount(key_id="key-1", account="website-user", key_daily_limit=_KEY_CAP)
_KEYED = {"x-api-key": SITE_KEY}
_OUTSIDE = public_edge._OUTSIDE
_FORGED = {"x-dfo-caller-principal": public_edge._RELAY, "x-dfo-caller": public_edge._NAMED}
_JSON = {"content-type": "application/json"}
_RESOLVE = "/v2/search/resolve"


@pytest.fixture
def issuer() -> Issuer:
    return Issuer(_ACCOUNT)


@pytest.fixture
def rig(store, tmp_path):
    return versions._rig(store, tmp_path)


@pytest.fixture
def component_store() -> object:
    return Store()


@pytest.fixture
def model() -> FakeLLM:
    return QuestionLLM()


@pytest.fixture
def client(
    composed,
    rig,
    issuer,
    component_store,
    model,
    serve_catalogue,
    monkeypatch,
    request,
    _shared_resolvekit_pack,
) -> Iterator[TestClient]:
    """The composed service with its key issuer, models, graph and storage replaced. Its callers,
    limits, counts and logs are its own."""
    versions._enable_v2_identity(monkeypatch, request)
    accounts = {"component_accounts": [public_edge.identities._ACCOUNT]}
    monkeypatch.setenv("DATASETS_PRINCIPAL_ACCOUNTS", json.dumps(accounts))
    for surface, value in (("DATASETS", "true"), ("PRESENTATION", "true"), ("GRAPH", "false")):
        monkeypatch.setenv(f"DFO_{surface}_SURFACE", value)

    reader = FakeGraph()

    def search(**kwargs):
        return search_surface(
            **kwargs,
            graph=reader,
            resolver=make_resolver(reader),
            llm=model,
            sdmx=FakeSdmxClient(observations={}, availability={}),
            conversion_catalogue=ConversionCatalogueService(),
            materialise_graph=member_walk_reader(reader),
            generation=FakeGeneration(token="edge"),
        )

    @asynccontextmanager
    async def open_deps(**_kwargs):
        yield rig.deps

    @asynccontextmanager
    async def open_runtime(cell, *, datasets):
        settings = DatasetsBuildSettings.from_env()
        cell.set(
            replace(
                rig.runtime,
                settings=settings,
                principals=Principals.resolve(settings=settings),
                buckets=cell.buckets,
            )
        )
        try:
            yield
        finally:
            cell.set(None)

    # Over a revision store and no share store the surface opens no live database.
    present = presentation.presentation_surface
    monkeypatch.setattr(
        presentation,
        "presentation_surface",
        lambda **kw: present(**kw, revision_store=FakeRevisionStore()),
    )
    build = mount.build_v2_app
    monkeypatch.setattr(service, "search_surface", search)
    monkeypatch.setattr(datasets, "open_deps", open_deps)
    monkeypatch.setattr(mount, "open_live_runtime", open_runtime)
    monkeypatch.setattr(
        mount, "build_v2_app", lambda *a, **kw: build(*a, **kw, component_store=component_store)
    )
    monkeypatch.setattr(mount, "api_key_verifier", lambda: ApiKeyVerifier((SECRET,), issuer))
    # A test before this one can leave a ledger over its own database, which is gone.
    monkeypatch.setattr(spend, "_live", None)
    monkeypatch.setattr(spend, "shared_pool", lambda: rig.store.connections)
    monkeypatch.setattr(spend, "close_shared_pool", lambda: None)
    with TestClient(
        service.create_app(), raise_server_exceptions=False, follow_redirects=False
    ) as running:
        yield running


def _counts(store) -> dict[tuple[str, str], int]:
    with store.transaction() as tx:
        rows = tx.fetch_all("SELECT caller_key, class, count FROM datasets.daily_count")
    return {(row["caller_key"], row["class"]): row["count"] for row in rows if row["count"]}


def _key_usage(client: TestClient) -> dict[str, dict[str, int]]:
    asked = {"accounts": [_ACCOUNT.account], "keys": [_ACCOUNT.key_id]}
    answered = client.post(KEY_USAGE, json=asked, headers=public_edge._SITE)
    assert answered.status_code == 200, answered.text
    return answered.json()


def test_a_stranger_cannot_name_a_caller_with_a_leaked_relay_secret(client, store, rig) -> None:
    built = client.post(f"/v2/datasets/{rig.dataset}/versions", json={}, headers=_OUTSIDE | _FORGED)
    assert built.status_code == 201, built.text
    question = {"question": next(iter(recorded_questions.READINGS))}
    asked = client.post(_RESOLVE, json=question, headers=_OUTSIDE | _FORGED)
    assert asked.status_code == 200, asked.text
    callers = {key: metered for key, metered in _counts(store) if metered != "spend"}
    assert callers.keys() == {public_edge._CLIENT, f"visitor {public_edge._CLIENT}"}
    refused = client.post(KEY_USAGE, json={"accounts": [_ACCOUNT.account]}, headers=_FORGED)
    assert (refused.status_code, refused.json()["code"]) == (404, "not_found")


@pytest.mark.parametrize(
    ("sent", "status", "code"),
    [
        (_JSON | {"origin": "https://elsewhere.example.com"}, 403, "forbidden"),
        ({"content-type": "text/plain"}, 415, "unsupported_media_type"),
    ],
    ids=["cross-site", "not-json"],
)
@pytest.mark.parametrize("credential", [{}, _KEYED], ids=["anonymous", "key"])
def test_a_question_or_build_another_site_can_send_is_refused(
    client, store, rig, sent, status, code, credential
) -> None:
    question = {"question": next(iter(recorded_questions.READINGS))}
    for path, body in ((_RESOLVE, question), (f"/v2/datasets/{rig.dataset}/versions", {})):
        refused = client.post(path, content=json.dumps(body), headers=_OUTSIDE | credential | sent)
        assert (refused.status_code, refused.json()["code"]) == (status, code), path
    assert not [counted for counted in _counts(store) if counted[1] in ("answer", "build")]


def test_a_key_stops_at_its_cap_and_the_website_reads_the_same_count(client, store) -> None:
    path = "/v2/datasets/spec2_none/options?axis=unit"
    assert _key_usage(client) == {"accounts": {"website-user": 0}, "keys": {"key-1": 0}}
    for _ in range(_KEY_CAP):
        assert client.get(path, headers=_OUTSIDE | _KEYED).status_code == 404
    refused = client.get(path, headers=_OUTSIDE | _KEYED)
    assert (refused.status_code, refused.json()["code"]) == (429, "allowance_exhausted")
    assert refused.headers["x-ratelimit-limit"] == str(_KEY_CAP)
    counts = _counts(store)
    used = {
        "accounts": {"website-user": counts["website-user", "call"]},
        "keys": {"key-1": counts[key_count_key("key-1"), "call"]},
    }
    assert used == {"accounts": {"website-user": _KEY_CAP}, "keys": {"key-1": _KEY_CAP}}
    assert _key_usage(client) == used


@pytest.mark.parametrize(
    ("method", "path", "headers", "body", "status"),
    privacy.MARKED_REQUESTS.values(),
    ids=privacy.MARKED_REQUESTS,
)
def test_the_service_logs_neither_an_accepted_key_nor_what_it_sends(
    client, issuer, stored_log, monkeypatch, method, path, headers, body, status
) -> None:
    question = f"{privacy._MARK} rate in Kenya"
    monkeypatch.setitem(recorded_questions.READINGS, question, privacy._READINGS[question])
    answered = client.request(
        method,
        path,
        content=None if body is None else json.dumps(body),
        headers=_OUTSIDE | _KEYED | _JSON | headers,
    )
    assert answered.status_code == status, answered.text
    assert issuer.asked == [key_hash(SITE_KEY)]
    lines = stored_log.getvalue().splitlines()
    assert any(json.loads(line)["message"] == "request" for line in lines)
    for secret in (privacy._MARK, SITE_KEY, key_hash(SITE_KEY)):
        assert [line for line in lines if secret.casefold() in line.casefold()] == []
