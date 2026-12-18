"""The v1 share create and snapshot conversion with `DFO_V2_ANSWER_SHARES` off and on."""

from __future__ import annotations

import os

import pytest

from dfo_apis.presentation.app import presentation_surface
from dfo_apis.presentation.store.shares import LiveShareStore
from dfo_data_tools.assembler.testing.fakes import (
    FakeFrameStore,
    FakeReleaseRegistry,
    FakeRevisionStore,
)
from dfo_data_tools.platform.web.app import create_app
from tests.apis.presentation.shares.test_shares_door import (
    _ANSWER_DATASETS,
    _HEADERS,
    _NEWER,
    _TOKEN_HEADER,
    _answer_body,
    _answer_door,
    _assert_refused,
    _install_answer_reads,
    _no_outbound_http,
    _post_answer,
)
from tests.apis.presentation.store.conftest import FakePresentationStore

# The members of the share create body today's service documents and accepts.
_V1_CREATE_MEMBERS = {"cards", "latest", "title", "kind", "payload", "write_token"}


def _unset_v2_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in list(os.environ):
        if name.startswith("DFO_V2_"):
            monkeypatch.delenv(name)


@pytest.mark.parametrize("latest", [True, False], ids=["live", "snapshot"])
def test_a_create_naming_an_answer_refuses_and_reads_nothing_while_answer_shares_are_off(
    release_registry: FakeReleaseRegistry,
    frame_store: FakeFrameStore,
    monkeypatch: pytest.MonkeyPatch,
    latest: bool,
):
    _unset_v2_settings(monkeypatch)
    _install_answer_reads(monkeypatch, latest={_ANSWER_DATASETS[0]: _NEWER[_ANSWER_DATASETS[0]]})
    _no_outbound_http(monkeypatch)
    with _answer_door(release_registry, frame_store, limit=5, answer_shares=False) as (
        door,
        datasets,
        pins,
    ):
        resp = _post_answer(door, _answer_body(latest=latest, versions={}))

    _assert_refused(resp, status=400, code="request_invalid")
    assert (datasets.transactions, pins.kept, door.allowances.spent) == (0, [], [])


def _create_body_schema(monkeypatch: pytest.MonkeyPatch, release_registry, *, on: bool) -> dict:
    """The share create's request body schema in the OpenAPI document, `$ref` resolved,
    with every v2 setting unset but `DFO_V2_ANSWER_SHARES` when `on`."""
    _unset_v2_settings(monkeypatch)
    if on:
        monkeypatch.setenv("DFO_V2_ANSWER_SHARES", "1")
    surface = presentation_surface(
        frame_store=FakeFrameStore(),
        revision_store=FakeRevisionStore(),
        release_registry=release_registry,
        share_store=LiveShareStore(store=FakePresentationStore()),
    )
    # The document is built without the lifespan, which opens the live pools.
    document = create_app([surface]).openapi()
    content = document["paths"]["/api/presentation/shares"]["post"]["requestBody"]["content"]
    ref = content["application/json"]["schema"]["$ref"]
    return document["components"]["schemas"][ref.rsplit("/", 1)[-1]]


def test_the_share_create_documents_answer_only_while_answer_shares_are_on(
    monkeypatch: pytest.MonkeyPatch, release_registry: FakeReleaseRegistry
):
    off = _create_body_schema(monkeypatch, release_registry, on=False)
    on = _create_body_schema(monkeypatch, release_registry, on=True)

    assert (off["title"], set(off["properties"])) == ("CreateShareBody", _V1_CREATE_MEMBERS)
    assert off["additionalProperties"] is False
    assert (on["title"], set(on["properties"])) == (
        "CreateAnswerShareBody",
        _V1_CREATE_MEMBERS | {"answer"},
    )


@pytest.mark.parametrize(
    "payload",
    [
        {"query": "aid to Kenya", "parts": [{"stat_var": "dcid:Aid", "place": "country/KEN"}]},
        {
            "identity_version": 2,
            "query": "aid to Kenya",
            "parts": [],
            "version_parts": [{"part_index": 0, "dataset": _ANSWER_DATASETS[0], "version": None}],
        },
    ],
    ids=["website-search", "answer-shaped"],
)
def test_a_live_search_share_converts_to_a_snapshot_while_answer_shares_are_off(
    release_registry: FakeReleaseRegistry,
    frame_store: FakeFrameStore,
    monkeypatch: pytest.MonkeyPatch,
    payload: dict[str, object],
):
    _unset_v2_settings(monkeypatch)
    with _answer_door(release_registry, frame_store, limit=5, answer_shares=False) as (
        door,
        _datasets,
        _pins,
    ):
        created = door.client.post(
            "/api/presentation/shares",
            json={"kind": "search", "latest": True, "payload": payload},
            headers=_HEADERS,
        )
        assert created.status_code == 201, created.json()
        share = created.json()
        resp = door.client.post(
            f"/api/presentation/shares/{share['id']}/snapshot",
            headers={**_HEADERS, _TOKEN_HEADER: share["write_token"]},
        )
        shown = door.read(share["id"]).json()

    assert resp.status_code == 200, resp.json()
    assert (shown["mode"], shown["kind"], shown["payload"]) == ("snapshot", "search", payload)
