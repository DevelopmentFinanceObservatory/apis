"""Component mutations over both migrated stores and the real intent ledger."""

import os

import pytest
from fastapi.testclient import TestClient

from dfo_apis.v2.mount import RouteGroup, build_v2_app
from dfo_data_tools.platform.web.compression import BufferedGzipMiddleware
from dfo_data_tools.platform.web.static_response import strong_etag
from tests.apis.presentation.components import test_component_write_crash_live as write_fixtures
from tests.apis.stores.database.live_database import SERVER_DSN, live_database  # noqa: F401
from tests.apis.v2 import test_versions_live as version_fixtures
from tests.apis.v2.test_versions_live import _rig, _sql
from tests.apis.v2.token_support import ADDRESS, install_signer

presentation = write_fixtures.presentation
store = version_fixtures.store

pytestmark = [
    pytest.mark.live,
    pytest.mark.usefixtures("live_database"),
    pytest.mark.skipif(
        not SERVER_DSN or not os.environ.get("DFO_PRESENTATION_STORE_LIVE_DSN"),
        reason="set both local database DSNs",
    ),
]
_PATH = "/v2/components"


def _writer_client(store, presentation, tmp_path, *, writes=True):
    rig = _rig(store, tmp_path)
    app = build_v2_app(
        [RouteGroup.COMPONENTS],
        datasets=rig.runtime,
        component_store=presentation,
        component_writes=writes,
        allowed_origins=["https://site.test"],
    )
    app.add_middleware(BufferedGzipMiddleware)
    return TestClient(app), rig


def test_a_create_replays_by_owner_and_body_and_can_be_read_while_writes_are_off(
    store, presentation, tmp_path, monkeypatch
):
    headers = install_signer(tmp_path, monkeypatch)()
    client, _ = _writer_client(store, presentation, tmp_path)
    first = client.post(_PATH, json={"kind": "note", "title": "Saved"}, headers=headers)
    assert first.status_code == 201, first.text
    replay = client.post(
        _PATH, json={"kind": "note", "published": True, "title": "Saved"}, headers=headers
    )
    assert replay.status_code == 200 and replay.json()["id"] == first.json()["id"]
    assert _sql("SELECT count FROM datasets.daily_count WHERE class = 'component'") == [(1,)]
    assert first.headers["x-ratelimit-limit"] == "60"
    frozen, _ = _writer_client(store, presentation, tmp_path, writes=False)
    assert frozen.post(_PATH, json={"kind": "note"}, headers=headers).status_code == 405
    assert frozen.get(first.headers["location"]).json()["title"] == "Saved"


def test_relayed_tokenless_create_is_published_ownerless_and_counted_by_address(
    store, presentation, tmp_path
):
    client, _ = _writer_client(store, presentation, tmp_path)
    forwarded = {"x-dfo-caller-principal": "caller-secret", "x-dfo-caller": ADDRESS}
    first = client.post(_PATH, json={"kind": "note", "title": "Relay"}, headers=forwarded)
    assert first.status_code == 201, first.text
    assert first.json()["published"] and first.json()["warnings"][0]["code"] == "not_kept"
    with presentation.transaction() as tx:
        row = tx.fetch_one("SELECT owner, address_key FROM presentation.v2_component")
    assert row == {"owner": None, "address_key": ADDRESS}
    assert _sql("SELECT caller_key, class, count FROM datasets.daily_count") == [
        (ADDRESS, "component-tokenless", 1)
    ]


def test_owner_delete_validates_then_commits_a_durable_withdrawal(
    store, presentation, tmp_path, monkeypatch
):
    headers = install_signer(tmp_path, monkeypatch)()
    client, _ = _writer_client(store, presentation, tmp_path)
    headers["Accept-Encoding"] = "gzip"
    created = client.post(
        _PATH, json={"kind": "note", "text": "A long note. " * 75}, headers=headers
    )
    assert created.status_code == 201, created.text
    path, etag = created.headers["location"], created.headers["etag"]
    assert len(created.content) > 1024
    assert etag == strong_etag(created.content)
    assert client.get(path, headers=headers).headers["etag"] == etag
    weak = client.delete(path, headers={**headers, "If-Match": f"W/{etag}"})
    assert (weak.status_code, weak.json()["code"]) == (412, "edit_conflict")
    assert client.delete(path, headers=headers).status_code == 428
    stale = client.delete(path, headers={**headers, "If-Match": '"bad"'})
    assert (stale.status_code, stale.json()["current"], stale.headers["etag"]) == (412, etag, etag)
    expected = {**headers, "If-Match": etag}
    assert client.delete(path, headers=expected).status_code == 204
    assert client.delete(path, headers=expected).status_code == 204
    assert client.get(path).status_code == 410
    with presentation.transaction() as tx:
        row = tx.fetch_one("SELECT cause, released_at FROM presentation.component_withdrawal")
    assert row and row["released_at"] is not None
    assert _sql("SELECT count FROM datasets.daily_count WHERE class = 'component'") == [(1,)]


def test_notes_accept_multilingual_text_but_refuse_control_characters(
    store, presentation, tmp_path, monkeypatch
):
    owner = install_signer(tmp_path, monkeypatch)()
    client, _ = _writer_client(store, presentation, tmp_path)
    original = {"kind": "note", "title": "«Afrique\u00a0»", "text": "First.\n\nSecond. 👨‍👩‍👧‍👦"}
    created = client.post(_PATH, json=original, headers=owner)
    assert created.status_code == 201, created.text
    assert {key: created.json()[key] for key in original} == original
    denied = client.post(_PATH, json={"kind": "note", "text": "Invalid\x1b"}, headers=owner)
    assert (denied.status_code, denied.json()["code"], denied.json()["pointer"]) == (
        400,
        "request_invalid",
        "/text",
    )
