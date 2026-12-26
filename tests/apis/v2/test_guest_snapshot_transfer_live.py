"""A guest page retains its frozen frame when the account takes it over."""

from __future__ import annotations

import pytest

from dfo_apis.presentation.components.accounts import AccountMove, move_guest
from tests.apis.datasets import test_component_retention_live as dataset_fixtures
from tests.apis.datasets.test_component_retention_live import _DATASET, _counts, _holders
from tests.apis.presentation.components import _pass_support as pass_fixtures
from tests.apis.stores.database.live_database import live_database  # noqa: F401 (fixture)
from tests.apis.v2 import test_component_write_routes_live as write_fixtures
from tests.apis.v2.test_component_write_routes_live import _PATH, _fix, _patch, _writer_client
from tests.apis.v2.token_support import ADDRESS, GUEST, install_signer

copies = dataset_fixtures.copies
presentation = write_fixtures.presentation
store = write_fixtures.store
pytestmark = write_fixtures.pytestmark


@pytest.mark.parametrize("operation", ["create", "revise", "fix"])
def test_guest_snapshot_keeps_its_own_saved_frame_on_account_move(
    store, presentation, copies, tmp_path, monkeypatch, operation
):
    monkeypatch.setenv("DFO_V2_COMPONENT_WRITES", "true")
    mint = install_signer(tmp_path, monkeypatch)
    guest = {
        **mint(tier="guest", sub=GUEST, scope="components", adr=ADDRESS),
        "x-dfo-caller-principal": "caller-secret",
    }
    client, rig = _writer_client(store, presentation, tmp_path)
    artifacts = rig.runtime.build_services.copies
    assert artifacts is not None
    jobs = rig.runtime.job_store
    original, next_version = ("cv_" + letter * 32 for letter in "ab")
    pass_fixtures._publish(store, artifacts, jobs, original)
    card = client.post(
        _PATH,
        headers=guest,
        json={"kind": "line", "source": {"dataset": _DATASET}, "select": {"series": "region"}},
    )
    assert card.status_code == 201, card.text
    card_id = card.json()["id"]
    saved_item = {"from": card_id, "revision": 1, "saved": True}
    item = card_id if operation == "fix" else saved_item
    body = {"kind": "page", "published": False, "items": [item]}
    page = client.post(_PATH, json=body, headers=guest)
    assert page.status_code == 201, page.text
    path = page.headers["location"]
    if operation != "create":
        etag = page.headers["etag"]
        revised = (
            _fix(client, path, guest, etag=etag)
            if operation == "fix"
            else _patch(client, path, {"title": "Saved drawing"}, guest, etag=etag)
        )
        assert revised.status_code == 200, revised.text
    page_id = page.json()["id"]

    chart_version = original
    if operation != "fix":
        published = pass_fixtures._publish(store, artifacts, jobs, next_version, groups=2, step=1)
        pass_fixtures._run(presentation, store, artifacts, jobs, published)
        chart_version = next_version
        assert client.get(card.headers["location"]).json()["drawn_on"]["version"] == chart_version

    before_move = _counts(store)
    assert ("component", page_id) not in _holders(store, original)
    assert ("component", card_id) in _holders(store, chart_version)
    assert move_guest(
        presentation=presentation, datasets=store, copies=artifacts, guest=GUEST, user="account"
    ) == AccountMove(moved=2, cancelled=0)
    assert _counts(store) == before_move
    late = client.post(_PATH, json={"kind": "note"}, headers=guest)
    assert (late.status_code, late.json()["code"]) == (410, "subject_inactive")
    with store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.v2_version SET expires_at = now() - interval '1 day' "
            "WHERE id = %s AND kept_at IS NULL",
            (original,),
        )
    read = client.get(path, params={"expand": "items"}, headers=mint(sub="account"))
    assert read.status_code == 200, read.text
    (saved,) = read.json()["items"]
    assert isinstance(saved, dict), read.text
    assert saved["drawn_on"]["version"] == original
    assert ("component", page_id) in _holders(store, original)
    assert ("component", card_id) in _holders(store, chart_version)
